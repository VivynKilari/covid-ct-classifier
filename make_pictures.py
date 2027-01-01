"""Make the LinkedIn pictures in assets/linkedin/ from the already trained model. Nothing is trained here.

    python make_pictures.py --data "CT Scans"                 # all pictures
    python make_pictures.py --data "CT Scans" --only 1 5      # some of them

The model runs on the test split once. Its predictions are kept in assets/linkedin/predictions.csv,
so the pictures can be restyled without running it again (delete the file to force a new run).
The split, preprocessing and model loading are copied from classifier.ipynb.
"""
import argparse
import csv
import json
import random
import re
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "linkedin"
CSV = OUT / "predictions.csv"
SEED = 42

NAMES = {"nCT": "Normal", "pCT": "COVID-19 positive", "NiCT": "Non-informative"}
ORDER = ["nCT", "pCT", "NiCT"]
SHORT = {"nCT": "Normal", "pCT": "COVID-19\npositive", "NiCT": "Non-\ninformative"}
COLOR = {"nCT": "#338ced", "pCT": "#e76624", "NiCT": "#00a888"}
BG, PANEL, GRID = "#14181d", "#20262d", "#37404a"
INK, MUTED = "#f2f4f5", "#b3bbc3"
GOOD, BAD = "#0aac23", "#eb6263"
W, H, M = 1080, 1350, 72   # picture size and side margin in pixels

plt.rcParams["font.family"] = "Lato"   # Ubuntu: fonts-lato. Without it, matplotlib uses its default font.


# ---------------------------------------------------------------- copied from classifier.ipynb

IMG_SHAPE = 224
valid_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SHAPE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

target = {
    "pCT":  {"train": 2800, "valid": 600,  "test": 601},
    "NiCT": {"train": 3993, "valid": 855,  "test": 857},
    "nCT":  {"train": 6985, "valid": 1496, "test": 1498},
}


def original_split(base):
    classes = base.classes
    rng = random.Random(42)
    idx_by_class = {c: [] for c in classes}
    for i, (_, y) in enumerate(base.samples):
        idx_by_class[classes[y]].append(i)

    train_idx, val_idx, test_idx = [], [], []
    for c in classes:
        idxs = idx_by_class[c]
        rng.shuffle(idxs)
        t = target[c]["train"]; v = target[c]["valid"]; s = target[c]["test"]
        need = t + v + s
        if len(idxs) != need:
            raise ValueError(f"{c}: found {len(idxs)} images, need {need}.")
        train_idx += idxs[:t]
        val_idx   += idxs[t:t+v]
        test_idx  += idxs[t+v:t+v+s]
    return train_idx, val_idx, test_idx


class Classifier(nn.Module):
    def __init__(self, input_size, output_size, hidden_layers=(1280,), drop_p=0.2, use_log_softmax=True):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(p=drop_p))
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.net = nn.Sequential(*layers)
        self.use_log_softmax = use_log_softmax

    def forward(self, x):
        x = self.net(x)
        return F.log_softmax(x, dim=1) if self.use_log_softmax else x


def load_checkpoint(filepath, device):
    ckpt = torch.load(filepath, map_location=device)
    assert ckpt["arch"] == "mobilenet_v3_large", f"Unexpected architecture: {ckpt['arch']}"
    model = models.mobilenet_v3_large(weights=None)
    model.classifier = Classifier(
        input_size=ckpt["input_size"],
        output_size=ckpt["output_size"],
        hidden_layers=ckpt["hidden_layers"],
        drop_p=ckpt["drop_p"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.class_to_idx = ckpt["class_to_idx"]
    model.classes = ckpt["classes"]
    return model.to(device).eval()


# ---------------------------------------------------------------- real results

def load_model():
    return load_checkpoint(HERE / "outputs/checkpoints/mobilenet_v3_large.pth", torch.device("cpu"))


def read_history():
    """Validation loss and accuracy of every epoch, from the notebook's saved output."""
    cells = json.loads((HERE / "classifier.ipynb").read_text())["cells"]
    text = "\n".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
    rows = re.findall(r"Epoch (\d+)/25 done\s+ValLoss ([\d.]+)\s+ValAcc ([\d.]+)", text)
    assert [int(r[0]) for r in rows] == list(range(1, 26)), "expected 25 epochs in the notebook"
    return np.array([float(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])


def predictions(data):
    """One dict per test slice. Runs the model only if the CSV does not exist yet."""
    if not CSV.exists():
        ds = datasets.ImageFolder(data, transform=valid_transform)
        test_idx = original_split(ds)[2]
        loader = DataLoader(Subset(ds, test_idx), batch_size=16, shuffle=False, num_workers=4)
        model = load_model()
        assert model.class_to_idx == ds.class_to_idx
        with torch.no_grad():
            probs = torch.cat([torch.softmax(model(x), dim=1) for x, _ in loader]).numpy()
        OUT.mkdir(parents=True, exist_ok=True)
        with CSV.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "true", "predicted", *(f"p_{c}" for c in ds.classes)])
            for i, p in zip(test_idx, probs):
                path, y = ds.samples[i]
                w.writerow([Path(path).relative_to(data).as_posix(), ds.classes[y], ds.classes[p.argmax()],
                            *(f"{v:.8f}" for v in p)])
    rows = list(csv.DictReader(CSV.open()))
    for r in rows:
        r["conf"] = float(r["p_" + r["predicted"]])
        r["ok"] = r["true"] == r["predicted"]
    acc = np.mean([r["ok"] for r in rows])
    assert len(rows) == 2956 and abs(acc - 0.9976) < 0.002, f"{acc:.4f} on {len(rows)} slices: check the split"
    return rows


def picks(rows):
    """Random test slices per class with a fixed seed: 3 for the grid, 2 for Grad-CAM, 1 as the sample."""
    rng = random.Random(SEED)
    chosen = {c: rng.sample([r for r in rows if r["true"] == c], 6) for c in ORDER}
    return {c: {"grid": v[:3], "cam": v[3:5], "sample": v[5]} for c, v in chosen.items()}


def model_view(path, fast=False):
    """The part of a slice the model sees (Resize 256 + CenterCrop 224), at full resolution."""
    img = Image.open(path)
    if fast:
        img.draft("L", (150, 150))   # decodes the JPEG at a smaller size, enough for thumbnails
    img = img.convert("RGB")
    s = round(min(img.size) * IMG_SHAPE / 256)
    x, y = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((x, y, x + s, y + s))


def grad_cam(model, path):
    """Heatmap (0 to 1) of the areas that support the predicted class, from the last feature map."""
    kept = {}

    def hook(_module, _inputs, output):
        output.retain_grad()
        kept["maps"] = output

    handle = model.features[-1].register_forward_hook(hook)
    out = model(valid_transform(Image.open(path).convert("RGB")).unsqueeze(0))
    handle.remove()
    model.zero_grad()
    # The model returns log-probabilities. Undo the normalisation by using the raw class score instead.
    model.classifier.use_log_softmax = False
    score = model.classifier(torch.flatten(model.avgpool(kept["maps"]), 1))[0, out.argmax()]
    model.classifier.use_log_softmax = True
    score.backward()
    maps = kept["maps"]
    cam = (maps.grad.mean((2, 3), keepdim=True) * maps).sum(1, keepdim=True).relu().detach()
    cam = F.interpolate(cam, (IMG_SHAPE, IMG_SHAPE), mode="bicubic", align_corners=False)[0, 0].clamp(min=0).numpy()
    return cam / max(cam.max(), 1e-12)


def thumb(path):
    return np.asarray(model_view(path, fast=True).convert("L").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)


def closest_training(data, files):
    """For each test file, the training slice with the smallest pixel difference. Saved, because it is slow."""
    cache = HERE / "outputs" / "closest_training.json"
    if cache.exists():
        found = json.loads(cache.read_text())
        if set(files) <= set(found):
            return [data / found[f] for f in files]
    base = datasets.ImageFolder(data)
    train = [base.samples[i][0] for i in original_split(base)[0]]
    with ProcessPoolExecutor() as pool:
        thumbs = np.stack(list(pool.map(thumb, train, chunksize=64)))
    twins = [Path(train[int(((thumbs - thumb(data / f)) ** 2).mean((1, 2)).argmin())]) for f in files]
    cache.write_text(json.dumps({f: t.relative_to(data).as_posix() for f, t in zip(files, twins)}, indent=1))
    return twins


# ---------------------------------------------------------------- drawing, in pixels from the top left

class Page:
    def __init__(self, title, subtitle=""):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.axis("off")
        self.limits()
        if title:
            self.text(M, 112, title, 62, weight="heavy")
        for i, line in enumerate(subtitle.split("\n") if subtitle else []):
            self.text(M, 168 + 42 * i, line, 32, MUTED)
        self.line([M, W - M], [1264, 1264], GRID, 2)
        self.text(M, 1305, "Learning project, not for medical use", 26, MUTED)
        self.text(W - M, 1305, "Model: chrispathway", 26, MUTED, ha="right")

    def limits(self):
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.set_aspect("auto")

    def text(self, x, y, s, size, color=INK, **kw):
        kw.setdefault("va", "baseline")
        return self.ax.text(x, y, s, fontsize=size * 0.72, color=color, **kw)

    def line(self, xs, ys, color, width, **kw):
        self.ax.plot(xs, ys, color=color, lw=width * 0.72, solid_capstyle="round", solid_joinstyle="round", **kw)

    def box(self, x, y, w, h, color, r=10):
        r = min(r, w / 2, h / 2)
        self.ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, fc=color, ec="none",
                                         boxstyle=f"round,pad={r},rounding_size={r}"))

    def image(self, img, x, y, size, frame=None):
        if frame:
            self.box(x - 7, y - 7, size + 14, size + 14, frame, 8)
        img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        img = img.resize((round(size), round(size)), Image.Resampling.LANCZOS)
        self.ax.imshow(np.asarray(img), extent=(x, x + size, y + size, y), interpolation="nearest", zorder=2)
        self.limits()

    def mark(self, x, y, ok, s=22):
        """A tick or a cross, so right and wrong never depend on colour alone."""
        if ok:
            self.line([x, x + s * 0.38, x + s], [y - s * 0.4, y, y - s * 0.8], GOOD, 6)
        else:
            self.line([x, x + s * 0.8], [y - s * 0.8, y], BAD, 6)
            self.line([x, x + s * 0.8], [y, y - s * 0.8], BAD, 6)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / name, dpi=100, facecolor=BG)
        plt.close(self.fig)
        assert Image.open(OUT / name).size == (W, H)
        print("saved", (OUT / name).relative_to(HERE))


def percent(p):
    """Never rounds up to a perfect score."""
    return ">99.99%" if 0.9999 < p else f"{p:.2%}"


def training(ctx):
    loss, acc = read_history()
    best = int(acc.argmax())
    p = Page("25 epochs of training",
             f"Best validation accuracy: {acc[best]:.2%} in epoch {best + 1}.\nRead from the original notebook's saved output.")
    epochs = np.arange(1, 26)
    panels = [("Validation accuracy", acc * 100, (98, 100), [98, 98.5, 99, 99.5, 100], "{:g}%", 300, "{:.2f}%"),
              ("Validation loss", loss, (0, 0.05), [0, 0.01, 0.02, 0.03, 0.04, 0.05], "{:g}", 770, "{:.4f}")]
    x0, x1 = M + 110, W - M - 20
    label = dict(fc=BG, ec="none", pad=3)   # keeps gridlines from running through the numbers
    for name, values, (lo, hi), ticks, fmt, top, end in panels:
        height = 330
        X = lambda e: x0 + (e - 1) / 24 * (x1 - x0)
        Y = lambda v: top + height - (v - lo) / (hi - lo) * height
        p.text(M, top - 30, name, 34, weight="bold")
        for t in ticks:
            p.line([x0, x1], [Y(t)] * 2, GRID, 1.5, zorder=1)
            p.text(x0 - 18, Y(t), fmt.format(t), 28, MUTED, ha="right", va="center_baseline")
        p.line(X(epochs), Y(values), COLOR["nCT"], 5, zorder=3)
        for e, dy in ((1, 0), (25, 0)):
            p.ax.plot(X(e), Y(values[e - 1]), "o", ms=13, mfc=COLOR["nCT"], mec=BG, mew=2.5, zorder=4)
        p.text(X(1) + 24, Y(values[0]) + 10, end.format(values[0]), 30, weight="bold", zorder=5, bbox=label)
        below = name.endswith("accuracy")
        p.text(X(25), Y(values[-1]) + (52 if below else -28), end.format(values[-1]), 30, weight="bold", ha="right",
               zorder=5, bbox=label)
        for e in (1, 5, 10, 15, 20, 25):
            p.text(X(e), top + height + 44, str(e), 28, MUTED, ha="center")
    p.text((x0 + x1) / 2, 1190, "Epoch", 28, MUTED, ha="center")
    p.text(M, 1240, "The accuracy axis starts at 98%.", 26, MUTED)
    p.save("01_training.png")


def results(ctx):
    rows = ctx["rows"]
    right = sum(r["ok"] for r in rows)
    p = Page("Test results")
    p.text(M - 4, 250, f"{right / len(rows):.2%}", 118, weight="black")
    p.text(M + 440, 205, "accuracy on held-out slices", 34, weight="bold")
    p.text(M + 440, 250, f"{right:,} of {len(rows):,} correct", 34, MUTED)
    x0, y0, cell, gap = W - M - 3 * 244 + 3, 420, 244, 6
    ramp = LinearSegmentedColormap.from_list("blue", [PANEL, "#1f5c9e", "#2a78cc"])
    p.text(x0 + 1.5 * cell, 330, "Predicted class", 30, MUTED, ha="center")
    for j, c in enumerate(ORDER):
        p.text(x0 + (j + 0.5) * cell, y0 - 40, SHORT[c], 30, weight="bold", ha="center", va="center", linespacing=1.15)
    for i, t in enumerate(ORDER):
        total = sum(r["true"] == t for r in rows)
        p.text(M, y0 + (i + 0.5) * cell, SHORT[t], 30, weight="bold", va="center", linespacing=1.15)
        for j, c in enumerate(ORDER):
            n = sum(r["true"] == t and r["predicted"] == c for r in rows)
            x, y = x0 + j * cell, y0 + i * cell
            p.box(x + gap / 2, y + gap / 2, cell - gap, cell - gap, ramp(n / total), 12)
            p.text(x + cell / 2, y + cell / 2 + 10, f"{n:,}", 62, INK if n else MUTED, weight="heavy", ha="center")
            p.text(x + cell / 2, y + cell / 2 + 62, f"{n / total:.2%}", 30, INK if n else MUTED, ha="center")
    p.text(M, 1212, "Rows are the true class. Percentages are shares of each row.", 28, MUTED)
    p.save("02_test_results.png")


def prediction_grid(ctx):
    p = Page("What the model predicted", "9 random test slices, 3 per class.\nUnder each one: predicted class and confidence.")
    size, step = 226, 250
    for i, c in enumerate(ORDER):
        y = 262 + i * 334
        p.text(M, y + 84, "True class", 26, MUTED)
        p.text(M, y + 100, SHORT[c], 32, weight="bold", va="top", linespacing=1.15)
        for j, r in enumerate(ctx["picks"][c]["grid"]):
            x = W - M - 7 - size - (2 - j) * step
            p.image(model_view(ctx["data"] / r["file"]), x, y, size, GOOD if r["ok"] else BAD)
            p.text(x - 5, y + size + 42, NAMES[r["predicted"]], 26, weight="bold")
            p.mark(x - 3, y + size + 76, r["ok"])
            p.text(x + 30, y + size + 76, percent(r["conf"]), 26, MUTED)
    p.save("03_predictions.png")


def heatmaps(ctx):
    p = Page("What the model looks at", "Grad-CAM on 6 random test slices. Brighter areas\ncounted more towards the prediction.")
    model, cmap = load_model(), plt.get_cmap("inferno")
    size = 222
    xs = [M, M + size + 6, W - M - 2 * size - 6, W - M - size]
    for i, c in enumerate(ORDER):
        y = 304 + i * 304
        p.text(M, y - 16, f"True class: {NAMES[c]}", 30, weight="bold")
        for j, r in enumerate(ctx["picks"][c]["cam"]):
            path = ctx["data"] / r["file"]
            img = model_view(path)
            cam = np.asarray(Image.fromarray(grad_cam(model, path)).resize(img.size, Image.Resampling.BICUBIC)).clip(0, 1)
            grey = np.asarray(img, dtype=np.float32) / 255
            a = (0.65 * cam ** 0.7)[..., None]
            p.image(img, xs[2 * j], y, size)
            p.image(((grey * (1 - a) + cmap(cam)[..., :3] * a) * 255).astype(np.uint8), xs[2 * j + 1], y, size)
            if not r["ok"]:
                p.text(xs[2 * j], y + size + 30, f"Predicted: {NAMES[r['predicted']]}", 26, BAD)
    bar = np.repeat((cmap(np.linspace(0, 1, 256))[None, :, :3] * 255).astype(np.uint8), 2, 0)
    p.ax.imshow(bar, extent=(W / 2 - 130, W / 2 + 130, 1220, 1200), zorder=2)
    p.limits()
    p.text(W / 2 - 150, 1220, "counted less", 28, MUTED, ha="right")
    p.text(W / 2 + 150, 1220, "counted more", 28, MUTED)
    p.save("04_heatmaps.png")


def cover(ctx):
    rows = ctx["rows"]
    p = Page("")
    p.text(M - 4, 180, "COVID-19 CT scan", 104, weight="black")
    p.text(M - 4, 290, "classifier", 104, weight="black")
    p.text(M, 360, "A neural network that sorts chest CT slices", 36, MUTED)
    size, gap = 300, 18
    for j, c in enumerate(ORDER):
        x = M + j * (size + gap)
        p.image(model_view(ctx["data"] / ctx["picks"][c]["sample"]["file"]), x, 430, size)
        p.box(x, 754, size, 8, COLOR[c], 4)
        p.text(x, 806, NAMES[c], 33, weight="bold")
    p.text(M - 8, 1020, f"{np.mean([r['ok'] for r in rows]):.2%}", 176, weight="black")
    p.text(M, 1085, "accuracy on held-out slices", 42, weight="bold")
    p.text(M, 1185, "19,685 CT slices, 3 classes, MobileNetV3", 38, MUTED)
    p.save("05_cover.png")


def per_class(ctx):
    p = Page("Results for each class", "Share of each class the model got right,\non held-out slices.")
    for i, c in enumerate(ORDER):
        rows = [r for r in ctx["rows"] if r["true"] == c]
        right = sum(r["ok"] for r in rows)
        missed = len(rows) - right
        y = 300 + i * 316
        p.box(M, y, W - 2 * M, 286, PANEL, 18)
        p.box(M + 36, y + 42, 24, 24, COLOR[c], 6)
        p.text(M + 76, y + 66, NAMES[c], 36, weight="bold")
        p.text(M + 36, y + 176, f"{right / len(rows):.2%}", 88, weight="black")
        p.text(W - M - 36, y + 134, f"{right:,} of {len(rows):,}", 36, weight="bold", ha="right")
        p.text(W - M - 36, y + 176, f"{missed} {'mistake' if missed == 1 else 'mistakes'}" if missed else "no mistakes",
               32, MUTED, ha="right")
        full = W - 2 * M - 72
        p.box(M + 36, y + 218, full, 22, GRID, 6)
        p.box(M + 36, y + 218, full * right / len(rows), 22, COLOR[c], 6)
    p.save("06_per_class.png")


def mistakes(ctx):
    wrong = sorted((r for r in ctx["rows"] if not r["ok"]), key=lambda r: -r["conf"])
    assert len(wrong) <= 9
    p = Page("Every mistake it made", f"All {len(wrong)} wrong answers out of {len(ctx['rows']):,} held-out slices,\nmost confident first.")
    size = 200
    for k, r in enumerate(wrong):
        x = M + 7 + (k % 3) * 322
        y = 262 + (k // 3) * 334
        p.image(model_view(ctx["data"] / r["file"]), x, y, size, BAD)
        p.text(x - 5, y + size + 40, f"True: {NAMES[r['true']]}", 26, weight="bold")
        p.text(x - 5, y + size + 72, f"Said: {NAMES[r['predicted']]}", 26)
        p.text(x - 5, y + size + 104, f"Confidence: {percent(r['conf'])}", 26, MUTED)
    if all("NiCT" in (r["true"], r["predicted"]) for r in wrong) and len(wrong) == 7:
        x, y = M + 322, 262 + 2 * 334 - 7
        p.box(x, y, W - M - x, 214, PANEL, 18)
        for i, line in enumerate(["All 7 mix-ups involve the", "Non-informative class. None", "confused Normal with", "COVID-19 positive."]):
            p.text(x + 32, y + 56 + i * 44, line, 34)
    p.save("07_mistakes.png")


def dataset(ctx):
    counts = {c: sum(target[c].values()) for c in ORDER}
    p = Page("The data: 19,685 CT slices", "Each picture is one slice from a chest CT scan.")
    about = {"nCT": "Lungs visible, no signs of COVID-19",
             "pCT": "Changes typical of COVID-19 pneumonia",
             "NiCT": "Too little lung visible to judge"}
    for i, c in enumerate(ORDER):
        y = 210 + i * 284
        p.image(model_view(ctx["data"] / ctx["picks"][c]["sample"]["file"]), M, y, 260)
        x, full = M + 296, W - 2 * M - 296
        p.text(x, y + 44, NAMES[c], 40, weight="bold")
        p.text(x, y + 88, about[c], 32, MUTED)
        p.text(x, y + 184, f"{counts[c]:,}", 72, weight="black")
        p.box(x, y + 216, full * counts[c] / max(counts.values()), 24, COLOR[c], 6)
    parts = [sum(t[k] for t in target.values()) for k in ("train", "valid", "test")]
    for j, (n, name) in enumerate(zip(parts, ("training", "validation", "held-out test"))):
        x = M + j * 330
        p.text(x, 1118, f"{n:,}", 44, weight="heavy")
        p.text(x, 1158, name, 30, MUTED)
    p.text(M, 1226, "Data: Ning et al. 2020, via Kaggle (CC BY 4.0)", 26, MUTED)
    p.save("08_dataset.png")


def confidence(ctx):
    bands = [("Above 99.9%", 0.999, 1.01), ("99% to 99.9%", 0.99, 0.999), ("90% to 99%", 0.9, 0.99), ("Below 90%", 0, 0.9)]
    rows = ctx["rows"]
    groups = [[r for r in rows if lo <= r["conf"] < hi] for _, lo, hi in bands]
    assert sum(map(len, groups)) == len(rows)
    p = Page("How sure was the model?", "Held-out test slices, grouped by the confidence\nof the model's answer.")
    full, top = W - 2 * M - 150, max(map(len, groups))
    for i, ((name, _, _), g) in enumerate(zip(bands, groups)):
        y = 316 + i * 196
        wrong = sum(not r["ok"] for r in g)
        p.text(M, y, name, 38, weight="bold")
        p.text(W - M, y, f"{wrong} wrong" if wrong else "none wrong", 32, MUTED, ha="right")
        w = max(full * len(g) / top, 6)
        p.box(M, y + 28, w, 40, COLOR["nCT"], 6)
        p.text(M + w + 18, y + 62, f"{len(g):,}", 40, weight="heavy")
    sure = [r for r in rows if not r["ok"] and r["conf"] >= 0.99]
    note = (f"{len(sure)} of the {sum(not r['ok'] for r in rows)} mistakes came with at least 99% confidence. "
            "A confident answer can still be wrong.") if sure else \
        (f"All {sum(not r['ok'] for r in rows)} mistakes came with less than 99% confidence. "
         f"Below 90%, {sum(not r['ok'] for r in groups[3])} of {len(groups[3])} answers were wrong.")
    p.box(M, 1072, W - 2 * M, 150, PANEL, 18)
    for i, line in enumerate(textwrap.wrap(note, 52)):
        p.text(M + 36, 1134 + i * 48, line, 34)
    p.save("09_confidence.png")


def caution(ctx):
    tests = [ctx["picks"][c]["sample"]["file"] for c in ORDER]
    p = Page("Why the score is likely too high", "Test slices can have near-twins in the training data,\nbecause the split is per slice, not per patient.")
    size, x1, x2 = 262, W - M - 2 * 262 - 60, W - M - 262
    p.text(x1, 284, "Test slice", 28, weight="bold")
    p.text(x2, 284, "Closest training slice", 28, weight="bold")
    for i, (c, f, twin) in enumerate(zip(ORDER, tests, closest_training(ctx["data"], tests))):
        y = 306 + i * 274
        p.text(M, y + size / 2, SHORT[c], 32, weight="bold", va="center", linespacing=1.15)
        p.image(model_view(ctx["data"] / f), x1, y, size)
        p.image(model_view(twin), x2, y, size)
        print("  ", f, "->", Path(twin).parent.name + "/" + Path(twin).name)
    p.text(M, 1168, "The same patient may be in both training and test, so expect", 30)
    p.text(M, 1210, "a lower score on new patients.", 30)
    p.save("10_limitation.png")


PICTURES = [training, results, prediction_grid, heatmaps, cover, per_class, mistakes, dataset, confidence, caution]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "CT Scans", help="folder with nCT, NiCT and pCT")
    ap.add_argument("--only", type=int, nargs="+", default=range(1, 11), help="picture numbers, 1 to 10")
    args = ap.parse_args()
    ctx = {"data": args.data}
    if set(args.only) - {1}:   # picture 1 needs neither the images nor the model
        ctx["rows"] = predictions(args.data)
        ctx["picks"] = picks(ctx["rows"])
    for n in args.only:
        PICTURES[n - 1](ctx)


if __name__ == "__main__":
    main()
