"""P2 glyph generation for each simulated user (GPU).

  Chinese: SDT Chinese model, style = the user's 15 isolated Chinese characters.
  Letters and digits: SDT English model, style = the user's own kit digits (rendered like SDT's
           English style images: 64 px, 1 px strokes), repeated to 15 if fewer.

Each character is generated --variants times; the character recogniser (bench.b2_pot) then keeps
the variants it reads as that character (p >= --keep-p), at least the best --min-keep, so SDT
artefacts (stray dots, malformed glyphs) do not reach the page.

Output data/p2/gen.pkl: {user: {"cjk": {ch: [strokes, ...]}, "en": {ch: [strokes, ...]}}}, y down.

  python -m p2.generate
"""
import argparse
import contextlib
import inspect
import os
import pickle
import sys

import numpy as np
import torch

from bench.b1_cross import EN, SDT, render, sdt_strokes
from p1.content_a32 import characters
from p1.paths import sdt_data

ZH_CONTENT = sdt_data("CASIA_CHINESE") + "/Chinese_content.pkl"   # p1.paths: data/sdt/CASIA_CHINESE or the SDT archive layout
USERS = "data/p2/users.pkl"
OUT = "data/p2/gen.pkl"


def best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_sdt(cfg_file, ckpt):
    sys.path.insert(0, SDT)
    from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
    from models.model import SDT_Generator
    cfg_from_file(os.path.join(SDT, cfg_file))
    assert_and_infer_cfg()
    m = SDT_Generator(num_encoder_layers=cfg.MODEL.ENCODER_LAYERS, num_head_layers=cfg.MODEL.NUM_HEAD_LAYERS,
                      wri_dec_layers=cfg.MODEL.WRI_DEC_LAYERS, gly_dec_layers=cfg.MODEL.GLY_DEC_LAYERS)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    return m.to(best_device()).eval()


def _sample_gmm(gmm_pred, temp):
    """Sample next (dx, dy, p1, p2, p3) step from SDT's 123-dim MDN prediction."""
    z = gmm_pred.reshape(-1, 123)
    z_pen_logits = z[:, 0:3]
    z_pi, z_mu1, z_mu2, z_sigma1, z_sigma2, z_corr = torch.split(z[:, 3:], 20, 1)
    bsz = z.shape[0]
    ar = torch.arange(bsz, device=z.device)
    pen_idx = torch.argmax(z_pen_logits, dim=-1)
    pen_state = torch.nn.functional.one_hot(pen_idx, num_classes=3).to(z)
    if temp is None or temp <= 0:
        pi = torch.softmax(z_pi, dim=-1)
        idx = torch.argmax(pi, dim=-1)
        dx = z_mu1[ar, idx]
        dy = z_mu2[ar, idx]
        return torch.cat([dx.unsqueeze(1), dy.unsqueeze(1), pen_state], dim=-1)

    pi = torch.softmax(z_pi / temp, dim=-1)
    idx = torch.multinomial(pi, 1).squeeze(-1)
    m1 = z_mu1[ar, idx]
    m2 = z_mu2[ar, idx]
    scale = float(temp)
    s1 = torch.minimum(torch.exp(z_sigma1[ar, idx]), z.new_tensor(500.0)) * scale
    s2 = torch.minimum(torch.exp(z_sigma2[ar, idx]), z.new_tensor(500.0)) * scale
    rho = torch.tanh(z_corr[ar, idx]).clamp(-0.999, 0.999)
    e1 = torch.randn_like(m1)
    e2 = torch.randn_like(m2)
    dx = m1 + s1 * e1
    dy = m2 + s2 * (rho * e1 + torch.sqrt(1.0 - rho * rho) * e2)
    return torch.cat([dx.unsqueeze(1), dy.unsqueeze(1), pen_state], dim=-1)


def _sdt_inference(model, style_imgs, char_img, max_len, temp):
    """Temperature-aware decoding loop compatible with stock dailenson/SDT."""
    sys.path.insert(0, SDT)
    from einops import rearrange
    from models.model import generate_square_subsequent_mask

    amp = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if style_imgs.is_cuda
        else contextlib.nullcontext()
    )
    batch_size, num_imgs, in_planes, h, w = style_imgs.shape
    style_flat = style_imgs.view(-1, in_planes, h, w)
    with amp:
        style_embe = model.Feat_Encoder(style_flat)
        feat_st = style_embe.reshape(batch_size * num_imgs, 512, -1).permute(2, 0, 1)
        feat_st_enc = model.add_position(feat_st)
        memory = model.base_encoder(feat_st_enc)
        memory_writer = rearrange(model.writer_head(memory), "t (b n) c -> (t n) b c", b=batch_size)
        memory_glyph = rearrange(model.glyph_head(memory), "t (b n) c -> (t n) b c", b=batch_size)
        char_emb = torch.mean(model.content_encoder(char_img), 0).float()

    src_tensor = torch.zeros(max_len + 1, batch_size, 512, dtype=torch.float32, device=char_emb.device)
    pred_sequence = torch.zeros(max_len, batch_size, 5, dtype=torch.float32, device=char_emb.device)
    src_tensor[0] = char_emb
    tgt_mask = generate_square_subsequent_mask(sz=max_len + 1).to(device=char_emb.device, dtype=torch.float32)
    for i in range(max_len):
        src_tensor[i] = model.add_position(src_tensor[i], step=i).float()
        cur_src = src_tensor[: i + 1]
        cur_mask = tgt_mask[: i + 1, : i + 1]
        with amp:
            wri_hs = model.wri_decoder(cur_src, memory_writer, tgt_mask=cur_mask)
            hs = model.gly_decoder(wri_hs[-1], memory_glyph, tgt_mask=cur_mask)
            gmm_pred = model.EmbtoSeq(hs[-1][i]).float()
        pred_sequence[i] = _sample_gmm(gmm_pred, temp)
        pen_state = pred_sequence[i, :, 2:]
        with amp:
            src_tensor[i + 1] = model.SeqtoEmb(pred_sequence[i]).float()
        if int(pen_state[:, -1].sum().item()) == batch_size:
            break
    return pred_sequence.transpose(0, 1)


@torch.no_grad()
def run(model, style, content, chars, temp, max_len, seed):
    """style (15, 64, 64) uint8 -> {char: strokes}"""
    if not chars:
        return {}
    dev = next(model.parameters()).device
    s = torch.tensor(style[None, :, None] / 255.0, dtype=torch.float32, device=dev).repeat(len(chars), 1, 1, 1, 1)
    c = torch.tensor(np.stack([content[ch] for ch in chars])[:, None] / 255.0, dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    if len(inspect.signature(model.inference).parameters) >= 4:
        pred = model.inference(s, c, max_len, temp).cpu().numpy()
    else:
        pred = _sdt_inference(model, s, c, max_len, temp).cpu().numpy()
    return {ch: sdt_strokes(p) for ch, p in zip(chars, pred)}


def filter_variants(out, recog, keep_p=0.1, min_keep=2, top1=False):
    """Keep the variants the recogniser reads as the intended character (p >= keep_p), at least
    the best min_keep, so SDT artefacts do not reach the page. In place on {user: {part: {ch: [...]}}}."""
    from bench.b2_pot import Recog
    dev = best_device()
    ck = torch.load(recog, map_location=dev, weights_only=False)
    cls = {c: i for i, c in enumerate(ck["classes"])}
    rec = Recog(len(cls)).to(dev)
    rec.load_state_dict(ck["model"])
    rec.eval()
    kept = tot = 0
    for w in out:
        for part in ("cjk", "en"):
            for ch, vs in out[w][part].items():
                if ch not in cls or not vs:
                    continue
                imgs = torch.tensor(
                    np.stack([render(v) if v else np.full((64, 64), 255, np.uint8) for v in vs]),
                    device=dev,
                )
                with torch.no_grad():
                    P = torch.softmax(rec(imgs).float(), 1)
                    p = P[:, cls[ch]].cpu().numpy()
                    is_top = (P.argmax(1) == cls[ch]).cpu().numpy()
                order = np.argsort(-p)
                keep = [i for i in order if p[i] >= keep_p and vs[i] and (is_top[i] or not top1)]
                if len(keep) < min_keep:
                    keep = [i for i in order if vs[i]][:min_keep]
                out[w][part][ch] = [vs[i] for i in keep]
                kept += len(keep)
                tot += len(vs)
    print(f"kept {kept}/{tot} variants after the recogniser check", flush=True)


def warp_pool(users, recog, amp=0.06, n=24, tries=8, keep_p=0.5, seed=0):
    """For every kit digit, n smooth warps (p2.page.warp, amplitude amp), each redrawn up to
    tries times until the filtering recogniser still reads it as its class with p >= keep_p.
    Unguarded, amplitude 0.06 drops digit legibility (independent recogniser) from 95% to 83%;
    guarded at p >= 0.1 it is 91%, the level of real handwriting (p2.warp_legibility). On the page
    a further 3-4 points are lost, so the guard is set at p >= 0.5.
    -> {user: {digit: [strokes, ...]}}"""
    from bench.b2_pot import load_recog
    from p2.page import warp
    dev = best_device()
    rec, cls = load_recog(recog, dev=dev)
    rng = np.random.default_rng(seed)
    out = {}
    for w, u in sorted(users.items()):
        pool = {}
        for ch, st in u["kit_digits"]:
            st = [np.asarray(x, np.float64) for x in st]
            for _ in range(n):
                cand = [warp(st, rng, amp) for _ in range(tries)]
                x = torch.tensor(np.stack([render(g) for g in cand]), device=dev)
                with torch.no_grad():
                    p = torch.softmax(rec(x).float(), 1)[:, cls[ch]].cpu().numpy()
                ok = np.flatnonzero(p >= keep_p)
                pool.setdefault(ch, []).append(cand[ok[0]] if len(ok) else cand[int(p.argmax())])
        out[w] = pool
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=6)
    ap.add_argument("--keep-p", type=float, default=0.1)
    ap.add_argument("--min-keep", type=int, default=2)
    ap.add_argument("--recog", default="runs/b2/recog.pt")
    ap.add_argument("--temp-zh", type=float, default=0.45)
    ap.add_argument("--temp-en", type=float, default=0.45)
    ap.add_argument("--warp-only", action="store_true", help="only (re)build the guarded warp pool of the kit digits in OUT")
    args = ap.parse_args()
    users = pickle.load(open(USERS, "rb"))
    if args.warp_only:
        out = pickle.load(open(OUT, "rb"))
        for w, pool in warp_pool(users, args.recog).items():
            out[w]["own_warp"] = pool
        pickle.dump(out, open(OUT, "wb"))
        print("added own_warp to", OUT)
        return
    zh_content = pickle.load(open(ZH_CONTENT, "rb"))
    en_content = pickle.load(open(f"{EN}/English_content.pkl", "rb"))
    need = characters()
    zh_chars = sorted(c for c in need if c in zh_content and "一" <= c <= "鿿")
    en_chars = sorted(c for c in need if c in en_content and c.isascii() and c.isalnum())
    print(f"{len(zh_chars)} Chinese: {''.join(zh_chars)}\n{len(en_chars)} letters/digits: {''.join(en_chars)}", flush=True)
    zh = load_sdt("configs/CHINESE_CASIA.yml", os.path.join(SDT, "model_zoo/Chinese/checkpoint-iter199999.pth"))
    out = {}
    for n, (w, u) in enumerate(sorted(users.items())):
        out[w] = {"cjk": {c: [] for c in zh_chars}, "en": {c: [] for c in en_chars}}
        for v in range(args.variants):
            for c, s in run(zh, u["zh_style"], zh_content, zh_chars, args.temp_zh, 120, seed=v).items():
                out[w]["cjk"][c].append(s)
        print(f"{n + 1}/{len(users)} {w} Chinese done", flush=True)
    del zh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    en = load_sdt("configs/English_CASIA.yml", "data/sdt_en/checkpoint-iter91999.pth")
    for n, (w, u) in enumerate(sorted(users.items())):
        dg = [render(s, width=1) for _, s in u["kit_digits"]]
        if not dg:
            dg = [render(s, width=1) for s in u["held_zh"][:15]]       # no digits at all: fall back to Chinese
        style = np.stack([dg[i % len(dg)] for i in range(15)]).astype(np.uint8)
        for v in range(args.variants):
            for c, s in run(en, style, en_content, en_chars, args.temp_en, 120, seed=v).items():
                out[w]["en"][c].append(s)
    filter_variants(out, args.recog, args.keep_p, args.min_keep)
    for w, pool in warp_pool(users, args.recog).items():
        out[w]["own_warp"] = pool
    pickle.dump(out, open(OUT, "wb"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
