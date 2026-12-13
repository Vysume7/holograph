"""P3: few-shot fine-tuning of SDT Chinese on one sheet user's own characters (GPU).

SDT conditions on 15 small style images only, which carries little more than overall slant and
weight: generated characters do not look like the person's own way of writing them. The sheet gives
real pen trajectories for ~45 Chinese characters (15 boxes + the recogniser-accepted characters of
the two natural lines), which is SDT's own training format, so the decoders are fine-tuned on them.

  train  boxes + kit-line Chinese characters (random small affine jitter each step)
  test   the Chinese characters of the two held-out lines (never trained on)
  frozen style/content encoders; trained: writer and glyph decoders, SeqtoEmb, EmbtoSeq
  loss   SDT's pen loss (mixture density + pen state); the NCE terms are dropped

Reports chamfer distance (b1_cross points/chamfer, box-normalised) between generated and real
characters, base vs fine-tuned, on train and test characters, with another writer's style as a
reference, and writes a comparison sheet.

  FN_SDT=... python -m p3.finetune --user me --steps 400   # -> runs/p3/sdt_ft_<user>.pt, ft_<user>.json/png
"""
import argparse
import copy
import json
import os
import pickle
import sys

import numpy as np
import torch

from bench.b1_cross import SDT, chamfer, points, render
from bench.b2_consistency import reliable
from p2.generate import ZH_CONTENT, load_sdt, run


def is_cjk(c):
    return "一" <= c <= "鿿"


def resample(s, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))] if len(s) > 1 else np.zeros(1)
    if d[-1] < step:
        return s[[0, -1]] if len(s) > 1 else s
    t = np.arange(0, d[-1] + 1e-9, step)
    if d[-1] - t[-1] > 0.3 * step:
        t = np.r_[t, d[-1]]
    return np.stack([np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], 1)


def to_seq(strokes, step_frac):
    """strokes (y down) -> SDT training sequence (L, 5): relative dx, dy, pen states, normalised."""
    sys.path.insert(0, SDT)
    from utils.util import normalize_xys
    P = np.concatenate(strokes)
    size = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1e-6)
    rows = []
    for s in strokes:
        q = resample(np.asarray(s, np.float64), step_frac * size)
        for i, (x, y) in enumerate(q):
            rows.append([x, y, 0, 1, 0] if i == len(q) - 1 else [x, y, 1, 0, 0])
    xys = np.array(rows, np.float64)
    xys = normalize_xys(xys)
    xys[1:, :2] = xys[1:, :2] - xys[:-1, :2]
    return xys


def jitter(strokes, rng):
    a = np.radians(rng.uniform(-3, 3))
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array(
        [[rng.uniform(0.95, 1.05), rng.uniform(-0.05, 0.05)], [0, rng.uniform(0.95, 1.05)]])
    return [np.asarray(s, np.float64) @ M.T for s in strokes]


def sdt_step_frac(gen_cjk):
    """Median point spacing of SDT's own output relative to the character's size."""
    r = []
    for vs in list(gen_cjk.values())[:200]:
        for g in vs[:1]:
            P = np.concatenate(g)
            size = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1e-6)
            for s in g:
                if len(s) > 2:
                    r.append(np.median(np.hypot(*np.diff(s, axis=0).T)) / size)
    return float(np.median(r))


def _get_mixture_coef(z):
    z_pen_logits = z[:, 0:3]
    z_pi, z_mu1, z_mu2, z_sigma1, z_sigma2, z_corr = torch.split(z[:, 3:], 20, 1)
    z_pi = torch.softmax(z_pi, -1)
    cap = z.new_tensor(500.0)
    z_sigma1 = torch.minimum(torch.exp(z_sigma1), cap)
    z_sigma2 = torch.minimum(torch.exp(z_sigma2), cap)
    z_corr = torch.tanh(z_corr)
    return [z_pi, z_mu1, z_mu2, z_sigma1, z_sigma2, z_corr, z_pen_logits]


def pen_loss(model, style, seqs, contents, dev):
    sys.path.insert(0, SDT)
    from models.loss import get_pen_loss
    B = len(seqs)
    L = max(len(s) for s in seqs) + 1
    coords = torch.zeros(B, L, 5)
    coords[:, :, -1] = 1
    lens = torch.zeros(B)
    for i, s in enumerate(seqs):
        coords[i, :len(s)] = torch.tensor(s, dtype=torch.float32)
        coords[i, 0, :2] = 0
        lens[i] = len(s)
    coords, lens = coords.to(dev), lens.to(dev)
    imgs = style.repeat(B, 1, 1, 1, 1)
    preds, _, _ = model(imgs, coords[:, 1:-1], contents)
    gt = coords[:, 1:, :].reshape(-1, 5)
    o = _get_mixture_coef(preds.reshape(-1, 123))
    moving, state = get_pen_loss(*o, gt[:, 0:1], gt[:, 1:2], gt[:, 2:])
    return torch.sum(moving) / torch.sum(lens) + 2 * state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="me")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--other", default="C010", help="another sheet user's style, as a reference")
    ap.add_argument("--n-gen", type=int, default=4)
    args = ap.parse_args()
    from p2.generate import best_device
    dev = best_device()
    users = pickle.load(open("data/p3/users.pkl", "rb"))
    gen = pickle.load(open("data/p3/gen.pkl", "rb"))
    u = users[args.user]
    zh_content = pickle.load(open(ZH_CONTENT, "rb"))
    train = [(c, s) for c, s in u["kit_zh"] if c in zh_content]
    train += [(r["ch"], r["stroke_list"]) for r in u["kit_rows"] if r["kind"] == "cjk" and reliable(r) and r["ch"] in zh_content]
    test = [(r["ch"], r["stroke_list"]) for r in u["held_rows"] if r["kind"] == "cjk" and reliable(r) and r["ch"] in zh_content]
    print(f"train {len(train)} characters ({len({c for c, _ in train})} distinct), test {len(test)}", flush=True)
    step_frac = sdt_step_frac(gen[args.user]["cjk"])
    rng = np.random.default_rng(0)
    model = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    base = copy.deepcopy(model).eval()
    style15 = torch.tensor(u["zh_style"][:, None] / 255.0, dtype=torch.float32, device=dev)          # (15, 1, 64, 64)

    def style_pair():
        perm = torch.randperm(15, device=dev)
        return torch.cat([style15, style15[perm]], 0)[None]                                       # (1, 30, 1, 64, 64)
    for p in model.parameters():
        p.requires_grad = False
    train_mods = [model.wri_decoder, model.gly_decoder, model.SeqtoEmb, model.EmbtoSeq]
    params = [p for m in train_mods for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    opt = torch.optim.Adam(params, lr=args.lr)
    content = {c: torch.tensor(zh_content[c][None] / 255.0, dtype=torch.float32) for c, _ in train}

    def eval_loss(m, data):
        m.eval()
        with torch.no_grad():
            seqs = [to_seq(s, step_frac) for _, s in data]
            cont = torch.stack([torch.tensor(zh_content[c][None] / 255.0, dtype=torch.float32) for c, _ in data]).to(dev)
            return float(pen_loss(m, style_pair(), seqs, cont, dev))
    log = {"base_test_loss": eval_loss(model, test), "base_train_loss": eval_loss(model, train)}
    print("before:", log, flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        for mod in (model.Feat_Encoder, model.content_encoder, model.base_encoder):
            mod.eval()
        idx = rng.choice(len(train), min(args.batch, len(train)), replace=False)
        seqs = [to_seq(jitter(train[i][1], rng), step_frac) for i in idx]
        cont = torch.stack([content[train[i][0]] for i in idx]).to(dev)
        loss = pen_loss(model, style_pair(), seqs, cont, dev)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0:
            tl = eval_loss(model, test)
            log.setdefault("curve", []).append([step, float(loss), tl])
            print(f"step {step} train {float(loss):.3f} test {tl:.3f}", flush=True)
    model.eval()
    os.makedirs("runs/p3", exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"runs/p3/sdt_ft_{args.user}.pt")

    # chamfer: generated vs the real character, base / fine-tuned / another writer's style
    def gen_chars(m, style_u8, chars, seed):
        out = {}
        for a in range(0, len(chars), 64):
            out.update(run(m, style_u8, zh_content, chars[a:a + 64], 0.45, 120, seed=seed))
        return out
    prng = np.random.default_rng(1)
    res = {}
    for name, data in (("test", test), ("train", train)):
        chars = sorted({c for c, _ in data})
        real = {}
        for c, s in data:
            real.setdefault(c, []).append(torch.tensor(points(render(s), prng)))
        for cond, m, st in (("base", base, u["zh_style"]), ("finetuned", model, u["zh_style"]),
                            ("other_style", base, users[args.other]["zh_style"])):
            d = []
            for seed in range(args.n_gen):
                g = gen_chars(m, st, chars, seed)
                for c in chars:
                    if not g.get(c):
                        continue
                    pg = torch.tensor(points(render(g[c]), prng))
                    d += [float(chamfer(pg[None], r[None])) for r in real[c]]
            res[f"{name}_{cond}"] = float(np.mean(d))
    log["chamfer"] = res
    print(json.dumps(res, indent=1), flush=True)
    # comparison sheet for the test characters: real | base x2 | fine-tuned x2
    from PIL import Image
    rows = []
    chars = sorted({c for c, _ in test})
    gb = [gen_chars(base, u["zh_style"], chars, s) for s in range(2)]
    gf = [gen_chars(model, u["zh_style"], chars, s) for s in range(2)]
    for c in chars:
        s = [s for cc, s in test if cc == c][0]
        tiles = [render(s, size=96, width=3)] + [render(g[c], size=96, width=3) if g.get(c) else np.full((96, 96), 255, np.uint8) for g in gb + gf]
        rows.append(np.concatenate([np.pad(t, 4, constant_values=255) for t in tiles], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(f"runs/p3/ft_{args.user}.png")
    json.dump(log, open(f"runs/p3/ft_{args.user}.json", "w"), indent=1)
    print(f"wrote runs/p3/sdt_ft_{args.user}.pt, ft_{args.user}.json, ft_{args.user}.png")


if __name__ == "__main__":
    main()
