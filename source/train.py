"""Trains the small network behind the header image.  python source/train.py

It gets a pixel position and predicts whether that spot is ink in my name.
Fourier features, three hidden layers, Adam, written in plain NumPy.
Snapshots of its output go to source/data and build.py draws them.
"""
import io, json
from pathlib import Path
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
STEPS = [0, 7, 12, 17, 23, 32, 60, 1200]

def target(lines, w, h, size, tops, x0):
    f = TTFont(HERE / "fonts/latin-800.woff2"); f.flavor = None
    b = io.BytesIO(); f.save(b); b.seek(0)
    img = Image.new("L", (w, h)); d = ImageDraw.Draw(img); font = ImageFont.truetype(b, size)
    for s, y in zip(lines, tops):
        d.text((x0, y), s, font=font, fill=255, anchor="ls")
    return np.asarray(img, np.float32) / 255

def train(name, img, scale, seed=3):
    rng = np.random.default_rng(seed)
    h, w = img.shape
    B = rng.normal(0, scale, (2, 128)).astype(np.float32)
    def feats(xy):
        p = 2 * np.pi * xy @ B
        return np.concatenate([np.sin(p), np.cos(p)], 1)
    sizes = [256, 160, 160, 160, 1]
    W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
    W[-1] *= .3
    b = [np.zeros(n, np.float32) for n in sizes[1:]]
    P = W + b; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    def forward(x):
        acts = [x]
        for i in range(4):
            x = x @ W[i] + b[i]
            if i < 3: x = np.maximum(x, 0)
            acts.append(x)
        return acts, 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    gy, gx = np.mgrid[0:h:2, 0:w:2]
    grid = feats(np.stack([gx.ravel() / h, gy.ravel() / h], 1).astype(np.float32))
    snaps, losses = [], []
    for t in range(STEPS[-1] + 1):
        if t in STEPS:
            out = np.concatenate([forward(c)[1] for c in np.array_split(grid, 12)]).reshape(gx.shape)
            snaps.append(np.round(out * 99).astype(int).tolist())
        ys, xs = rng.integers(0, h, 3000), rng.integers(0, w, 3000)
        y = img[ys, xs][:, None]
        acts, p = forward(feats(np.stack([xs / h, ys / h], 1).astype(np.float32)))
        losses.append(float(np.mean((p - y) ** 2)))
        g = (p - y) / len(y); gW, gb = [0] * 4, [0] * 4
        for i in range(3, -1, -1):
            gW[i], gb[i] = acts[i].T @ g, g.sum(0)
            if i: g = (g @ W[i].T) * (acts[i] > 0)
        lr = 2e-3 * (.1 ** (t / STEPS[-1]))
        for k, gr in enumerate(gW + gb):
            m[k] = .9 * m[k] + .1 * gr; v[k] = .999 * v[k] + .001 * gr * gr
            P[k] -= (lr * (m[k] / (1 - .9 ** (t + 1))) / (np.sqrt(v[k] / (1 - .999 ** (t + 1))) + 1e-8)).astype(np.float32)
    smooth = [float(np.mean(losses[max(0, i - 10):i + 11])) for i in range(len(losses))]
    pts = sorted({int(x) for x in np.geomspace(1, STEPS[-1], 70)})
    (HERE / "data" / f"{name}.json").write_text(json.dumps(
        {"steps": STEPS, "frames": snaps, "loss_at": [smooth[s] for s in STEPS], "curve": [[i, smooth[i]] for i in pts]}, separators=(",", ":")))
    print(name, [round(smooth[s], 4) for s in STEPS])

train("name", target(["Umer Iftikhar"], 880, 200, 128, [138], 36), 2.6)
train("name-mobile", target(["Umer", "Iftikhar"], 400, 220, 92, [90, 184], 18), 2.6)
