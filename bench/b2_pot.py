"""CASIA-OLHWDB1.0-1.2 isolated online characters (*.pot), the same writers as the text pages.

  python -m bench.b2_pot parse        # -> data/casia_pot/chars.pkl  {writer: [(char, strokes), ...]}, split
  python -m bench.b2_pot train        # character recogniser on rendered trajectories -> runs/b2/recog.pt

The recogniser is a tool for B2 (aligning text-line strokes to the transcript) and the Chinese
legibility metric P0 was missing. It trains on the official Train files only; the Test files'
writers stay unseen.
"""
import argparse
import glob
import json
import os
import pickle
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW = "data/casia_pot/raw"
CHARS = "data/casia_pot/chars.pkl"
RECOG = "runs/b2/recog.pt"


def decode_tag(t):
    """The first two bytes hold the code with its bytes swapped: '啊' (GB 0xB0A1) is stored as A1 B0,
    and an ASCII character c as 00 c."""
    b0, b1 = t[0], t[1]
    if b0 == 0:
        return chr(b1)
    try:
        return bytes([b1, b0]).decode("gbk")
    except UnicodeDecodeError:
        return "\ufffd"


def read_pot(path):
    b = open(path, "rb").read()
    o, out = 0, []
    while o < len(b):
        size = struct.unpack_from("<H", b, o)[0]
        tag = b[o + 2:o + 6]
        n_strk = struct.unpack_from("<H", b, o + 6)[0]
        pts = np.frombuffer(b, "<i2", (size - 8) // 2, o + 8).reshape(-1, 2)
        strokes, cur = [], []
        ends = np.flatnonzero((pts[:, 0] == -1))
        start = 0
        for e in ends:
            if e > start:
                strokes.append(pts[start:e].astype(np.float32))
            start = e + 1
        out.append((decode_tag(tag), strokes, n_strk))
        o += size
    return out


def parse(args):
    data, split = {}, {}
    bad = 0
    for path in sorted(glob.glob(f"{RAW}/*/*.pot")):
        w = int(os.path.basename(path).split(".")[0].split("-")[0])
        rows = read_pot(path)
        bad += sum(len(s) != n for _, s, n in rows)
        data[w] = [(c, s) for c, s, _ in rows]
        split[w] = "test" if "Test" in path else "train"
    pickle.dump({"chars": data, "split": split}, open(CHARS, "wb"))
    save_flat(data, split)
    n = sum(len(v) for v in data.values())
    print(f"{len(data)} writers, {n} samples, {bad} with stroke-count mismatch -> {CHARS}")
    w0 = sorted(data)[0]
    print("example writer", w0, "".join(c for c, _ in data[w0][:200]), "writer ids", sorted(data)[:5], sorted(data)[-5:])


FLAT = "data/casia_pot/flat"


def save_flat(data, split):
    """The same samples as flat .npy arrays, so training workers can memory-map them instead of each
    holding a copy (the server caps each user at 64 GB)."""
    os.makedirs(FLAT, exist_ok=True)
    xy, s_off, n_off, labels, writers = [], [0], [0], [], []
    n_pts = 0
    for w in sorted(data):
        for c, strokes in data[w]:
            for st in strokes:
                xy.append(st.astype(np.int16))
                n_pts += len(st)
                s_off.append(n_pts)
            n_off.append(len(s_off) - 1)
            labels.append(c)
            writers.append(w)
    np.save(f"{FLAT}/xy.npy", np.concatenate(xy))
    np.save(f"{FLAT}/stroke_off.npy", np.array(s_off, np.int64))
    np.save(f"{FLAT}/sample_off.npy", np.array(n_off, np.int64))
    np.save(f"{FLAT}/writer.npy", np.array(writers, np.int32))
    json.dump({"labels": labels, "split": {str(k): v for k, v in split.items()}}, open(f"{FLAT}/meta.json", "w"))


class Flat:
    def __init__(self):
        self.xy = np.load(f"{FLAT}/xy.npy", mmap_mode="r")
        self.s_off = np.load(f"{FLAT}/stroke_off.npy", mmap_mode="r")
        self.n_off = np.load(f"{FLAT}/sample_off.npy", mmap_mode="r")
        self.writer = np.load(f"{FLAT}/writer.npy")
        meta = json.load(open(f"{FLAT}/meta.json"))
        self.labels = meta["labels"]
        self.split = {int(k): v for k, v in meta["split"].items()}

    def strokes(self, i):
        a, b = self.n_off[i], self.n_off[i + 1]
        return [np.asarray(self.xy[self.s_off[t]:self.s_off[t + 1]], np.float32) for t in range(a, b)]


# ---------- recogniser ----------

def render_np(strokes, size=64, board=4, width=2):
    from .b1_cross import render
    return render(strokes, size, board, width)


class Recog(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 64), block(64, 128), block(128, 256), block(256, 384),
                               nn.Flatten(), nn.Dropout(0.3), nn.Linear(384 * 16, 1024), nn.ReLU(), nn.Dropout(0.3))
        self.out = nn.Linear(1024, n_cls)

    def forward(self, x):                      # x (B, 64, 64) uint8, white background
        return self.out(self.f(1.0 - x.float()[:, None] / 255.0))


class Recog2(nn.Module):
    """Independent recogniser for evaluation: a ResNet-18 (3x3 stem, no max-pool for 64 px input),
    trained on the writers Recog never saw (train --swap)."""
    def __init__(self, n_cls):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(weights=None, num_classes=n_cls)
        m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        self.m = m

    def forward(self, x):
        return self.m(1.0 - x.float()[:, None] / 255.0)


def load_recog(path, dev=None):
    if dev is None:
        from p2.generate import best_device
        dev = best_device()
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = (Recog2 if ck.get("arch") == "resnet18" else Recog)(len(ck["classes"])).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), {c: i for i, c in enumerate(ck["classes"])}


class PotSet(torch.utils.data.Dataset):
    """Samples by index into the memory-mapped flat arrays (opened lazily in each worker)."""
    def __init__(self, idx, y, aug):
        self.idx, self.y, self.aug, self.f = idx, y, aug, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.f is None:
            self.f = Flat()
        strokes = self.f.strokes(int(self.idx[i]))
        if self.aug:
            rng = np.random.default_rng()
            A = np.array([[1, rng.uniform(-0.25, 0.25)], [0, 1]]) @ np.diag(rng.uniform(0.85, 1.15, 2))
            strokes = [s @ A.T for s in strokes]
            img = render_np(strokes, width=int(rng.integers(1, 4)))
        else:
            img = render_np(strokes)
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.y[i])


def train(args):
    fl = Flat()
    text_chars = set()
    if os.path.exists("data/casia_text/pages.pkl"):
        for p in pickle.load(open("data/casia_text/pages.pkl", "rb")):
            for ln in p["lines"]:
                text_chars.update(ln["text"])
    classes = sorted(set(fl.labels) | text_chars)
    cls = {c: i for i, c in enumerate(classes)}
    y_all = np.array([cls[c] for c in fl.labels], np.int64)
    is_tr = np.array([fl.split[int(w)] == "train" for w in fl.writer])
    if args.swap:                         # independent recogniser: train on the other writers
        is_tr = ~is_tr
    tr_idx = np.flatnonzero(is_tr)
    rng = np.random.default_rng(0)
    te_idx = rng.choice(np.flatnonzero(~is_tr), 20000, replace=False)
    te_w = sorted({int(w) for w in fl.writer[~is_tr]})
    tr, te = tr_idx, te_idx
    print(f"{len(classes)} classes, {len(tr)} train samples, {len(te_w)} test writers", flush=True)
    torch.set_num_threads(4)              # the server is shared and heavily loaded; avoid thread oversubscription
    dl = torch.utils.data.DataLoader(PotSet(tr, y_all[tr], True), batch_size=512, shuffle=True, num_workers=args.workers,
                                     drop_last=True, persistent_workers=True, timeout=600,
                                     worker_init_fn=lambda _: torch.set_num_threads(1))
    dl_te = torch.utils.data.DataLoader(PotSet(te, y_all[te], False), batch_size=1024, num_workers=8)
    dev = "cuda"
    model = (Recog2 if args.arch == "resnet18" else Recog)(len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.03)
    step, t0, hist = 0, time.time(), []
    for ep in range(args.epochs):
        model.train()
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 500 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        model.eval()
        right = n = 0
        with torch.no_grad():
            for x, y in dl_te:
                p = model(x.to(dev)).argmax(1).cpu()
                right += (p == y).sum().item()
                n += len(y)
        hist.append({"epoch": ep, "test_acc": right / n})
        print(f"epoch {ep}: unseen-writer accuracy {right / n:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "classes": classes, "hist": hist, "arch": args.arch,
                    "swap": args.swap}, args.out)
    json.dump(hist, open(args.out + ".hist.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "train"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default=RECOG)
    ap.add_argument("--arch", default="cnn", choices=["cnn", "resnet18"])
    ap.add_argument("--swap", action="store_true", help="train on the test writers (evaluation recogniser)")
    args = ap.parse_args()
    {"parse": parse, "train": train}[args.cmd](args)


if __name__ == "__main__":
    main()
