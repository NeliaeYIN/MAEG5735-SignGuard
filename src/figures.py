"""Generate every figure used in the PPT report (16:9, 200 dpi, white background)."""
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import torch

from config import (CLASS_NAMES, CORRUPTIONS, DATA_DIR, FIG_DIR, IMG_SIZE, NUM_CLASSES,
                    RESULT_DIR, MODEL_DIR)
from data import load_data
from degrade import apply_corruption

C_NAVY = "#12263A"
C_TEAL = "#1B7F79"
C_AMBER = "#E0A458"
C_RED = "#C44536"
C_GRAY = "#6B7280"
C_LIGHT = "#EAF0F4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#B9C3CC",
    "axes.labelcolor": C_NAVY,
    "text.color": C_NAVY,
    "xtick.color": C_GRAY,
    "ytick.color": C_GRAY,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", path.name)


def to_tensor(img_uint8):
    return torch.from_numpy(img_uint8).permute(2, 0, 1)[None].float() / 127.5 - 1


def to_img(x):
    return ((x[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()


# --------------------------------------------------------------------------- 1
def fig_problem(data):
    x, y = data["x_test"], data["y_test"]
    picks = []
    rng = np.random.default_rng(3)

    def find(cls):
        idx = np.where(y == cls)[0]
        return idx[rng.integers(len(idx) * 3 // 4, len(idx))]

    cases = [
        (find(14), "motion", 3, "Motion blur: edges of the sign are smeared"),
        (find(1), "fog", 3, "Fog / rain: contrast collapses"),
        (find(13), "dark", 3, "Night: dark image, low signal"),
        (find(2), "jpeg", 4, "JPEG compression artefacts at low bit-rate"),
        (find(25), "blur", 3, "Out of focus at long range"),
        (find(3), "noise", 3, "Sensor noise in low light"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    for ax, (i, kind, sev, cap) in zip(axes.ravel(), cases):
        img = to_img(apply_corruption(to_tensor(x[i]), kind, sev, angle=25))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_title(cap, fontsize=10.5, color=C_NAVY, pad=6)
        for s in ax.spines.values():
            s.set_edgecolor("#CBD5DC")
    fig.suptitle("The real problem: the same sign looks very different on the road",
                 fontsize=15, fontweight="bold", y=1.03)
    fig.text(0.5, 0.955, "GTSRB test images with physically motivated degradations "
             "(blur, fog, night, compression, noise)",
             ha="center", fontsize=10.5, color=C_GRAY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig01_problem_examples.png")


# --------------------------------------------------------------------------- 2
def fig_dataset(data):
    y = data["y_train"]
    counts = np.bincount(y, minlength=NUM_CLASSES)
    fig = plt.figure(figsize=(13, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0])
    colors = [C_TEAL if c >= 500 else C_AMBER for c in counts]
    ax.bar(np.arange(NUM_CLASSES), counts, color=colors, width=0.78)
    ax.set_xlabel("Class ID (43 German sign types)")
    ax.set_ylabel("Training images")
    ax.set_title("Strong class imbalance: 191 to 2,049 images per class")
    ax.set_xlim(-0.8, NUM_CLASSES - 0.2)
    ax.grid(axis="y", color="#E6EBEF")
    ax.set_axisbelow(True)
    ax.annotate(f"min {counts.min()}", xy=(int(counts.argmin()), counts.min()),
                xytext=(int(counts.argmin()) + 4, 1350), fontsize=9, color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1))
    ax.annotate(f"max {counts.max()}", xy=(int(counts.argmax()), counts.max()),
                xytext=(int(counts.argmax()) - 7, 2120), fontsize=9, color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax.set_ylim(0, 2300)

    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    show = [14, 13, 17, 1, 2, 5, 12, 25, 33, 38, 40, 7]
    ax2.set_title("43 classes, many visually similar pairs", fontsize=12)
    for k, cls in enumerate(show):
        r, c = divmod(k, 4)
        sub = ax2.inset_axes([0.02 + c * 0.245, 0.72 - r * 0.235, 0.22, 0.20])
        idx = np.where(y == cls)[0][0]
        sub.imshow(data["x_train"][idx])
        sub.set_xticks([]); sub.set_yticks([])
        sub.set_aspect("equal")
        sub.set_title(CLASS_NAMES[cls], fontsize=7.5, color=C_NAVY, pad=2)
        for s in sub.spines.values():
            s.set_edgecolor("#CBD5DC")
    fig.suptitle("Dataset: German Traffic Sign Recognition Benchmark (GTSRB)",
                 fontsize=15, fontweight="bold", y=1.04)
    fig.text(0.5, 0.945, "39,209 training / 12,630 test images, 43 classes, "
             "real road scenes with bounding boxes", ha="center", fontsize=10.5, color=C_GRAY)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "fig02_dataset_overview.png")


# --------------------------------------------------------------------------- 3
def fig_degradation(data):
    x = data["x_test"]
    idx = np.where(data["y_test"] == 14)[0][5]
    base = x[idx]
    fig, axes = plt.subplots(6, 6, figsize=(11.5, 11))
    for r, kind in enumerate(CORRUPTIONS):
        axes[r, 0].imshow(base)
        axes[r, 0].set_ylabel(kind.upper(), fontsize=11, fontweight="bold", color=C_NAVY)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for s in range(5):
            img = to_img(apply_corruption(to_tensor(base), kind, s + 1, angle=30))
            ax = axes[r, s + 1]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"severity {s + 1}", fontsize=10, color=C_GRAY)
    for ax, lab in zip(axes[:, 0], ["clean"] * 6):
        pass
    fig.suptitle("A controlled test bench: six corruption families, five severity levels",
                 fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    save(fig, "fig05_degradation_gallery.png")


# --------------------------------------------------------------------------- 4
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 140); ax.set_ylim(0, 60); ax.axis("off")

    def box(x, y, w, h, title, sub="", color=C_TEAL, txt="white", fs=10.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4",
                           fc=color, ec="none", alpha=0.96)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                color=txt, fontsize=fs, fontweight="bold")
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                    color=txt, fontsize=8.2, alpha=0.93)

    def arrow(x1, y1, x2, y2, color=C_GRAY, style="-|>", lw=1.8, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=14, color=color, lw=lw, linestyle=ls))

    y0, hgt = 33, 13
    box(2, y0, 17, hgt, "Camera frame", "1280 x 720, 30 FPS", C_NAVY)
    box(24, y0, 18, hgt, "ROI proposal", "HSV colour + shape\n(upstream detector)", "#2E6F95")
    box(47, y0, 16, hgt, "Pre-process", "crop, 48 x 48,\nnormalise", "#2E6F95")
    box(68, y0, 19, hgt, "SGNet CNN", "4 conv stages\n0.20 M params", C_TEAL)
    box(92, y0, 17, hgt, "Decision", "confidence threshold\n+ temporal vote", C_AMBER)
    box(114, y0, 22, hgt, "ADAS output", "speed limit, warning,\nor 'human check'", C_RED)

    box(68, 11, 19, 11, "Grad-CAM", "why did it fire?", "#6C5B7B", fs=9.5)
    box(92, 11, 17, 11, "Calibration", "ECE, threshold", "#6C5B7B", fs=9.5)
    box(114, 11, 22, 11, "Logger", "confidence, latency", C_GRAY, fs=9.5)

    for x in (19.6, 42.6, 63.6, 87.6, 109.6):
        arrow(x, y0 + hgt / 2, x + 4.0, y0 + hgt / 2)
    arrow(100.5, 33, 100.5, 22.6, ls="--")
    arrow(100.5, 16.5, 92, 16.5, ls="--")

    ax.text(70, 55, "SignGuard system architecture", ha="center", fontsize=16,
            fontweight="bold", color=C_NAVY)
    ax.text(70, 50.5, "one frame in, one safety-checked sign decision out",
            ha="center", fontsize=10.5, color=C_GRAY)
    ax.text(70, 4, "train offline once  ->  deploy on a CPU  ->  60+ FPS, no GPU required",
            ha="center", fontsize=9.5, color=C_GRAY, style="italic")
    save(fig, "fig03_pipeline.png")


# --------------------------------------------------------------------------- 5
def fig_sgnet():
    layers = [
        ("Input 3x48x48", "", "#EAF0F4"),
        ("Conv 3x3, 24  + BN, ReLU", "48x48x24", "#CFE3E1"),
        ("MaxPool 2x2", "24x24x24", "#EAF0F4"),
        ("Conv 3x3, 48  + BN, ReLU", "24x24x48", "#CFE3E1"),
        ("MaxPool 2x2", "12x12x48", "#EAF0F4"),
        ("Conv 3x3, 96  + BN, ReLU", "12x12x96", "#A8CDC9"),
        ("MaxPool 2x2", "6x6x96", "#EAF0F4"),
        ("Conv 3x3, 160 + BN, ReLU", "6x6x160", "#A8CDC9"),
        ("Global average pool", "160", "#EAF0F4"),
        ("Dropout 0.2 -> FC 160->43", "43 logits", "#F3D9B1"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    y = 90
    for i, (name, shape, col) in enumerate(layers):
        h = 7.2
        ax.add_patch(FancyBboxPatch((16, y - h), 52, h, boxstyle="round,pad=0.3,rounding_size=0.9",
                                    fc=col, ec="#D5DEE5", lw=1))
        ax.text(21, y - h / 2, name, va="center", fontsize=10.2, color=C_NAVY,
                fontweight="bold" if "Conv" in name or "FC" in name else "normal")
        ax.text(64, y - h / 2, shape, va="center", ha="right", fontsize=9, color=C_GRAY)
        if i < len(layers) - 1:
            ax.annotate("", xy=(42, y - h - 2.0), xytext=(42, y - h - 0.3),
                        arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.2))
        y -= h + 2.6
    ax.text(42, 98.5, "SGNet: a small network for a small input", ha="center",
            fontsize=15, fontweight="bold", color=C_NAVY)
    ax.text(84, 60, "0.198 M\nparameters\n\n0.79 MB\n(fp32)\n\n37 MFLOPs\nper image",
            ha="center", va="center", fontsize=11, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.8", fc="#F4F8FA", ec=C_TEAL, lw=1.2))
    ax.text(84, 22, "Receptive field\ncovers the whole\nsign at 48x48", ha="center",
            fontsize=9, color=C_GRAY, style="italic")
    save(fig, "fig04_sgnet_architecture.png")


# --------------------------------------------------------------------------- 6
def fig_training(tags=("sgnet_degrade", "sgnet_none", "mlp_basic")):
    import csv
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = [C_TEAL, C_AMBER, C_GRAY]
    labels = {"sgnet_degrade": "SGNet + degradation-aware aug.",
              "sgnet_none": "SGNet, no aug.",
              "mlp_basic": "MLP baseline + basic aug."}
    for tag, col in zip(tags, colors):
        path = RESULT_DIR / f"train_{tag}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path)))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["train_loss"]) for r in rows], color=col, lw=2,
                     label=labels.get(tag, tag))
        axes[1].plot(ep, [float(r["val_acc"]) * 100 for r in rows], color=col, lw=2,
                     label=labels.get(tag, tag))
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Training loss")
    axes[0].set_title("Cross-entropy loss (label smoothing 0.05)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation accuracy (%)")
    axes[1].set_title("Validation accuracy on the 10 % hold-out split")
    for ax in axes:
        ax.grid(color="#EDF1F4"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9.5)
    fig.suptitle("Training behaviour: a 0.2 M-parameter network converges in ~15 epochs",
                 fontsize=14.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig06_training_curves.png")


# --------------------------------------------------------------------------- 7
def fig_confusion(tag="sgnet_degrade"):
    import json
    res = json.load(open(RESULT_DIR / f"eval_{tag}.json"))
    cm = np.array(res["confusion"], dtype=float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig = plt.figure(figsize=(13, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(cmn, cmap="BuGn", vmin=0, vmax=1)
    ax.set_xticks(range(0, NUM_CLASSES, 5)); ax.set_yticks(range(0, NUM_CLASSES, 5))
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title("Normalised confusion matrix (test set)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("fraction of true class")
    ax2 = fig.add_subplot(gs[1]); ax2.axis("off")
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j] / cm[i].sum(), i, j, int(cm[i, j])))
    pairs.sort(reverse=True)
    ax2.set_title("Where the remaining errors go", fontsize=12)
    lines = [f"{k + 1}. {CLASS_NAMES[i]}  ->  {CLASS_NAMES[j]}   ({n} imgs, {p * 100:.1f} %)" for k, (p, i, j, n) in enumerate(pairs[:7])]
    y = 0.80
    for line in lines:
        ax2.text(0.0, y, line, fontsize=9.6, color=C_NAVY, transform=ax2.transAxes)
        y -= 0.085
    ax2.text(0.0, y - 0.03,
             f"Test accuracy {res['test_acc'] * 100:.2f} %   |   macro-F1 {res['macro_f1'] * 100:.1f} %\n"
             f"top-3 accuracy {res['top3'] * 100:.2f} %",
             fontsize=10, color=C_TEAL, fontweight="bold", transform=ax2.transAxes)
    fig.suptitle("Almost all confusions are between look-alike sign families",
                 fontsize=14.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig07_confusion_matrix.png")


# --------------------------------------------------------------------------- 8
def fig_robustness(tags=("sgnet_degrade", "sgnet_none", "mlp_basic"),
                   names=("SGNet + degradation aug. (ours)", "SGNet without aug.",
                          "MLP baseline")):
    import json
    colors = [C_TEAL, C_AMBER, C_GRAY]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharey=True)
    titles = {"blur": "Defocus blur", "motion": "Motion blur", "fog": "Fog / rain",
              "dark": "Low light (night)", "noise": "Sensor noise", "jpeg": "JPEG compression"}
    for ax, kind in zip(axes.ravel(), CORRUPTIONS):
        for tag, col, nm in zip(tags, colors, names):
            path = RESULT_DIR / f"eval_{tag}.json"
            if not path.exists():
                continue
            res = json.load(open(path))
            ys = [res["clean_acc"] * 100] + [v * 100 for v in res["robustness"][kind]]
            ax.plot(range(0, 6), ys, "-o", color=col, lw=2, ms=5, label=nm)
        ax.set_title(titles[kind])
        ax.set_xticks(range(6))
        ax.set_xticklabels(["clean", "1", "2", "3", "4", "5"])
        ax.set_xlabel("severity level")
        ax.grid(color="#EDF1F4"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("Accuracy (%)"); axes[1, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].set_ylim(40, 101)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Robustness: degradation-aware training keeps accuracy high when the weather turns bad",
                 fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "fig08_robustness_curves.png")


# --------------------------------------------------------------------------- 9
def fig_tradeoff():
    import json
    rows = []
    for tag in ("mlp_basic", "sgnet_none", "sgnet_degrade", "wide_degrade"):
        path = RESULT_DIR / f"eval_{tag}.json"
        if path.exists():
            rows.append(json.load(open(path)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    offsets = {"mlp_basic": (-96, 18), "sgnet_none": (16, -30),
               "sgnet_degrade": (16, 16), "wide_degrade": (14, -34)}
    names = {"mlp_basic": "MLP baseline", "sgnet_none": "SGNet, no aug.",
             "sgnet_degrade": "SignGuard (SGNet + aug.)", "wide_degrade": "Wide SGNet + aug."}
    for r in rows:
        x, y = r["params"], r["test_acc"] * 100
        col = C_TEAL if "sgnet" in r["tag"] else C_AMBER
        if r["tag"] == "wide_degrade":
            col = "#7FB3C8"
        ax.scatter(x, y, s=150, color=col, edgecolor="white", lw=1.8, zorder=3)
        ax.annotate(f"{names[r['tag']]}\n{r['params'] / 1000:.0f}k params, "
                    f"{r['latency']['single_ms']:.2f} ms",
                    (x, y), textcoords="offset points", xytext=offsets.get(r["tag"], (12, 12)),
                    fontsize=8.8, color=C_NAVY)
    ax.set_xscale("log")
    ax.set_xlim(1.4e5, 8e6)
    ax.set_ylim(89, 100.4)
    ticks = [2e5, 5e5, 1e6, 4e6]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.2 M", "0.5 M", "1 M", "4 M"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy is not bought with size: 0.2 M parameters are enough")
    ax.grid(color="#EDF1F4", which="both")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig09_tradeoff.png")


# --------------------------------------------------------------------------- 10
def fig_risk(tag="sgnet_degrade"):
    import json
    res = json.load(open(RESULT_DIR / f"eval_{tag}.json"))
    d = np.load(RESULT_DIR / f"probs_{tag}.npz")
    probs, y = d["probs_stress"], d["y"]
    conf = probs.max(1)
    pred = probs.argmax(1)
    order = np.argsort(-conf)
    correct = (pred[order] == y[order])
    cov = np.arange(1, len(y) + 1) / len(y)
    risk = 1 - np.cumsum(correct) / np.arange(1, len(y) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    axes[0].plot(cov * 100, risk * 100, color=C_TEAL, lw=2.2)
    axes[0].axhline(res["risk_budget"] * 100, color=C_RED, ls="--", lw=1.2,
                    label=f"{res['risk_budget'] * 100:.0f} % risk budget")
    c = res["coverage"] * 100
    axes[0].axvline(c, color=C_RED, ls=":", lw=1.2)
    axes[0].annotate(f"answer {c:.0f} % of frames\nat <= {res['risk_budget'] * 100:.0f} % error",
                     xy=(c, res["risk_budget"] * 100), xytext=(max(8, c - 46), 1.55),
                     fontsize=9.5, color=C_RED,
                     arrowprops=dict(arrowstyle="->", color=C_RED))
    axes[0].set_xlabel("Coverage (% of frames answered)")
    axes[0].set_ylabel("Selective error rate (%)")
    axes[0].set_title("Risk-coverage under bad weather (severity 3)")
    axes[0].grid(color="#EDF1F4"); axes[0].set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")

    bins = np.linspace(0.2, 1.0, 33)
    axes[1].hist(conf[correct], bins=bins, color=C_TEAL, alpha=0.75, label="correct")
    axes[1].hist(conf[~correct], bins=bins, color=C_RED, alpha=0.75, label="wrong")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("calibrated confidence")
    axes[1].set_ylabel("number of test images (log)")
    axes[1].set_title(f"Confidence separates right from wrong (ECE {res['ece'] * 100:.2f} %)")
    axes[1].grid(color="#EDF1F4"); axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig10_risk_coverage.png")


# --------------------------------------------------------------------------- 11
def fig_gradcam():
    path = RESULT_DIR / "gradcam_samples.npz"
    if not path.exists():
        return
    d = np.load(path)
    imgs, cams = d["imgs"], d["cams"]
    import matplotlib.cm as cm
    n = min(8, len(imgs))
    fig, axes = plt.subplots(2, n, figsize=(13, 3.6))
    for k in range(n):
        axes[0, k].imshow(imgs[k]); axes[0, k].set_xticks([]); axes[0, k].set_yticks([])
        if k == 0:
            axes[0, k].set_ylabel("input", fontsize=10)
        heat = cm.jet(cams[k])[..., :3]
        base = imgs[k].astype(np.float32) / 255.0
        axes[1, k].imshow(np.clip(0.55 * base + 0.45 * heat, 0, 1))
        axes[1, k].set_xticks([]); axes[1, k].set_yticks([])
        if k == 0:
            axes[1, k].set_ylabel("Grad-CAM", fontsize=10)
        for ax in (axes[0, k], axes[1, k]):
            for s in ax.spines.values():
                s.set_edgecolor("#CBD5DC")
    fig.suptitle("Grad-CAM: the network looks at the sign, not at the background",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig11_gradcam.png")


# --------------------------------------------------------------------------- 12
def fig_demo_frames(video=None):
    from pathlib import Path
    import imageio.v2 as imageio
    video = Path(video) if video else None
    if video is None or not video.exists():
        return
    rd = imageio.get_reader(str(video))
    n = rd.count_frames()
    picks = [int(n * f) for f in (0.18, 0.42, 0.63, 0.86)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.0))
    for ax, k in zip(axes.ravel(), picks):
        ax.imshow(rd.get_data(k))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("The demo runs the full pipeline on road scenes, including rain and dusk",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig12_demo_frames.png")
    rd.close()


# --------------------------------------------------------------------------- 13
def fig_temporal():
    import json
    p = RESULT_DIR / "temporal.json"
    if not p.exists():
        return
    res = json.load(open(p))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    labels = ["single frame", "3-frame vote", "5-frame vote"]
    keys = ["single", "vote3", "vote5"]
    vals = [res[k]["acc"] * 100 for k in keys]
    axes[0].bar(labels, vals, color=[C_GRAY, C_AMBER, C_TEAL], width=0.6)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.35, f"{v:.1f} %", ha="center", fontsize=10.5,
                     color=C_NAVY, fontweight="bold")
    axes[0].set_ylim(min(vals) - 6, 102)
    axes[0].set_ylabel("Decision accuracy (%)")
    axes[0].set_title("Temporal voting under frame-to-frame flicker")
    axes[0].grid(axis="y", color="#EDF1F4"); axes[0].set_axisbelow(True)

    vals2 = [res[k]["flicker"] * 100 for k in keys]
    top2 = max(vals2) * 1.30
    axes[1].bar(labels, vals2, color=[C_RED, C_AMBER, C_TEAL], width=0.6)
    for i, v in enumerate(vals2):
        axes[1].text(i, v + top2 * 0.05, f"{v:.1f} %", ha="center", fontsize=10.5,
                     color=C_NAVY, fontweight="bold")
    axes[1].set_ylim(0, top2)
    axes[1].set_ylabel("Frames with a changed decision (%)")
    axes[1].set_title("Output instability (flicker) drops with voting")
    axes[1].grid(axis="y", color="#EDF1F4"); axes[1].set_axisbelow(True)
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig13_temporal_voting.png")


# --------------------------------------------------------------------------- 14
def fig_impact():
    import json
    keys = [("sgnet_degrade", "SignGuard (SGNet + aug.)", C_TEAL),
            ("mlp_basic", "MLP baseline", C_GRAY),
            ("sgnet_none", "SGNet, no aug.", C_AMBER)]
    res = {k: json.load(open(RESULT_DIR / f"eval_{k}.json"))
           for k, _, _ in keys if (RESULT_DIR / f"eval_{k}.json").exists()}
    if not res:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 0.9, 1.0]})
    names = ["SignGuard", "MLP", "SGNet no aug."]
    short = {"sgnet_degrade": "SignGuard", "mlp_basic": "MLP baseline",
             "sgnet_none": "SGNet, no aug."}
    ys = np.arange(len(keys))[::-1]
    for i, (k, nm, col) in enumerate(keys):
        if k not in res:
            continue
        r = res[k]
        y = ys[i]
        axes[0].barh(y + 0.18, r["test_acc"] * 100, height=0.34, color=col,
                     label="clean" if i == 0 else None)
        axes[0].barh(y - 0.18, r["mean_severity_acc"] * 100, height=0.34,
                     color=col, alpha=0.45,
                     label="corrupted" if i == 0 else None)
        axes[0].text(r["test_acc"] * 100 + 0.8, y + 0.18, f"{r['test_acc'] * 100:.0f}",
                     va="center", fontsize=8.5, color=C_NAVY)
        axes[0].text(r["mean_severity_acc"] * 100 + 0.8, y - 0.18,
                     f"{r['mean_severity_acc'] * 100:.0f}", va="center", fontsize=8.5,
                     color=C_NAVY)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([short[k] for k, _, _ in keys], fontsize=9)
    axes[0].set_xlabel("Accuracy (%)")
    axes[0].set_xlim(60, 132)
    axes[0].set_title("Accuracy: clean vs corrupted")
    axes[0].legend(frameon=False, fontsize=8.5, loc="center right", ncol=1,
                   bbox_to_anchor=(1.0, 0.55))

    r = res.get("sgnet_degrade")
    if r:
        axes[1].axis("off")
        axes[1].set_title("Edge budget")
        rows = [(f"{r['size_mb']:.2f} MB", "model size (fp32)"),
                (f"{r['latency']['single_ms']:.2f} ms", "per sign, 1 CPU thread"),
                (f"{r['latency']['fps_single']:.0f}", "signs per second")]
        for i, (big, small) in enumerate(rows):
            y = 0.78 - i * 0.28
            axes[1].text(0.5, y, big, ha="center", va="center", fontsize=20,
                         color=C_TEAL, fontweight="bold", transform=axes[1].transAxes)
            axes[1].text(0.5, y - 0.075, small, ha="center", va="center", fontsize=9,
                         color=C_GRAY, transform=axes[1].transAxes)

    if r:
        vals = [r["critical_recall"] * 100, r["stop_recall"] * 100,
                (1 - r["coverage"]) * 100]
        labs = ["critical-class\nrecall", "stop-sign\nrecall", "sent to\nhuman check"]
        axes[2].bar(labs, vals, color=[C_TEAL, C_TEAL, C_AMBER], width=0.58)
        for i, v in enumerate(vals):
            axes[2].text(i, v + 1.6, f"{v:.1f} %", ha="center", fontsize=9.5,
                         fontweight="bold", color=C_NAVY)
        axes[2].set_ylim(0, 116)
        axes[2].set_title(f"Safety at {r['risk_budget'] * 100:.0f} % risk budget")

    for ax in (axes[0], axes[2]):
        ax.grid(axis="y", color="#EDF1F4")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Core impact: safer decisions, smaller model, real time on a CPU",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig14_impact.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    args = ap.parse_args()
    data = load_data()
    if args.part in ("all", "static"):
        fig_problem(data)
        fig_dataset(data)
        fig_degradation(data)
        fig_pipeline()
        fig_sgnet()
    if args.part in ("all", "results"):
        fig_training()
        fig_confusion()
        fig_robustness()
        fig_tradeoff()
        fig_risk()
        fig_gradcam()
        fig_demo_frames(FIG_DIR.parent / "demo" / "signguard_demo.mp4")
        fig_temporal()
        fig_impact()
