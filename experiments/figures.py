"""Report figures: the architecture diagram, the feature maps and the combined confusion matrices.

Run after the two experiments and evaluate.py:  python -m experiments.figures          Output: results/figures/
The feature maps use a validation image; no test image is shown.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from cnnhunt.config import RESULTS
from cnnhunt.dataset import load_tiny
from cnnhunt.models import build_model
from experiments.evaluate import tiny_class_names

OUT = os.path.join(RESULTS, "figures")
RES_COLOR = {64: "#c6dbef", 32: "#9ecae1", 16: "#6baed6", 8: "#3182bd"}


def architecture(names, filename, height):
    """One row per network: every 3x3 convolution as a box (colored by feature-map size), pooling and shortcuts."""
    rows = [
        ("CNN-A", 32, [("c", 256, 32), ("p",), ("c", 512, 16), ("p",)], None),
        ("CNN-B", 32, [("c", 64, 32), ("c", 64, 32), ("p",), ("c", 128, 16), ("c", 128, 16), ("p",),
                       ("c", 256, 8), ("c", 256, 8)], None),
        ("CNN-C8", 64, [("c", w, s, d) for w, s in ((32, 64), (64, 32), (128, 16), (256, 8))
                        for d in (s != 64, False)], None),
        ("CNN-C16", 64, [("c", w, s, d) for w, s in ((32, 64), (64, 32), (128, 16), (256, 8))
                         for b in range(2) for d in (b == 0 and s != 64, False)], None),
        ("ResNet-R16", 64, [("c", w, s, d) for w, s in ((32, 64), (64, 32), (128, 16), (256, 8))
                            for b in range(2) for d in (b == 0 and s != 64, False)], "res"),
    ]
    rows = [r for r in rows if r[0] in names]
    fig, ax = plt.subplots(figsize=(13, height))
    y = 0
    for name, size, items, kind in rows:
        x = 0.0
        ax.text(-0.25, y, f"{name}\n{size}x{size} input", ha="right", va="center", fontsize=9, fontweight="bold")
        conv_x = []
        for it in items:
            if it[0] == "p":
                ax.add_patch(Rectangle((x, y - 0.25), 0.18, 0.5, fc="0.85", ec="0.4"))
                ax.text(x + 0.09, y - 0.42, "pool", ha="center", va="top", fontsize=6.5)
                x += 0.3
                continue
            w, s = it[1], it[2]
            down = len(it) > 3 and it[3]
            ax.add_patch(Rectangle((x, y - 0.3), 0.62, 0.6, fc=RES_COLOR[s], ec="0.25"))
            ax.text(x + 0.31, y, str(w), ha="center", va="center", fontsize=7.5)
            if down:
                ax.text(x + 0.31, y - 0.42, "stride 2", ha="center", va="top", fontsize=6.5)
            conv_x.append(x)
            x += 0.74
        ax.add_patch(Rectangle((x, y - 0.3), 1.05, 0.6, fc="#fdd0a2", ec="0.25"))
        ax.text(x + 0.525, y, f"avg pool\n+ linear {10 if size == 32 else 200}", ha="center", va="center", fontsize=6.5)
        if kind == "res":
            for b in range(8):
                x0, x1 = conv_x[2 * b] - 0.02, conv_x[2 * b + 1] + 0.64
                proj = b in (0, 2, 4, 6)
                ax.add_patch(FancyArrowPatch((x0, y + 0.32), (x1, y + 0.32), connectionstyle="arc3,rad=-0.55",
                                             arrowstyle="-|>", mutation_scale=8, lw=1.2, color="C3",
                                             ls="--" if proj else "-"))
        y -= 1.45
    sizes = [s for s in RES_COLOR if s <= max(r[1] for r in rows)]
    handles = [Rectangle((0, 0), 1, 1, fc=RES_COLOR[s], ec="0.25") for s in sizes]
    labels = [f"3x3 conv + BN + ReLU, {s}x{s} map" for s in sizes]
    if not any(r[3] for r in rows):
        handles, labels = handles + [Rectangle((0, 0), 1, 1, fc="0.85", ec="0.4")], labels + ["2x2 max pool"]
    else:
        handles += [plt.Line2D([], [], color="C3", lw=1.4), plt.Line2D([], [], color="C3", lw=1.4, ls="--")]
        labels += ["identity shortcut", "projection shortcut (1x1 conv + BN)"]
    ax.legend(handles, labels, loc="upper center", fontsize=7.5, ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    ax.text(0, 0.75, "Number in a box = output channels.", fontsize=8, color="0.3")
    ax.set_xlim(-2.2, 13.6 if len(rows) > 2 else 7.6)
    ax.set_ylim(y + 0.3, 1.1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200)
    plt.close(fig)


def feature_maps(data):
    """Channel-mean ReLU activation after each stage, for one validation image, in the three Tiny ImageNet networks."""
    names = tiny_class_names(data["classes"])
    cls = names.index("school bus")
    mean = torch.tensor(data["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(data["std"]).view(1, 3, 1, 1)
    models = ("CNN-C8", "CNN-C16", "ResNet-R16")
    nets = {}
    for name in models:
        nets[name] = build_model(name)
        state = torch.load(os.path.join(RESULTS, "tiny_depth_residual", name, "checkpoint.pt"), map_location="cpu", weights_only=False)
        nets[name].load_state_dict(state["model"])
        nets[name].eval()
    candidates = np.flatnonzero(data["val_y"] == cls)
    batch = ((torch.from_numpy(data["val_x"][candidates]).float() / 255.0) - mean) / std
    with torch.no_grad():
        right = np.all([(nets[n](batch).argmax(dim=1).numpy() == cls) for n in models], axis=0)
    idx = int(candidates[np.flatnonzero(right)[0]])        # first validation image that all three classify correctly
    image = data["val_x"][idx]
    x = ((torch.from_numpy(image[None]).float() / 255.0) - mean) / std
    fig, axes = plt.subplots(len(models), 5, figsize=(10, 6.3))
    for r, name in enumerate(models):
        model = nets[name]
        per_stage = len(model.blocks) // 4
        maps = []
        with torch.no_grad():
            h = x
            for b, block in enumerate(model.blocks):
                h = block(h)
                if (b + 1) % per_stage == 0:
                    maps.append(h[0].mean(dim=0).numpy())
            probs = torch.softmax(model.fc(h.mean(dim=(2, 3))), dim=1)[0]
        axes[r, 0].imshow(image.transpose(1, 2, 0))
        top = int(probs.argmax())
        axes[r, 0].set_title(f"{name}\npredicts '{names[top]}' ({probs[top]:.2f})", fontsize=8)
        for s, m in enumerate(maps):
            axes[r, s + 1].imshow(m, cmap="magma")
            if r == 0:
                axes[r, s + 1].set_title(f"after stage {s + 1}: {m.shape[0]}x{m.shape[1]}", fontsize=8.5)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_feature_maps.png"), dpi=170)
    plt.close(fig)
    return names[cls], idx


def confusion(names):
    """CIFAR-10 (CNN-B) in full, Tiny ImageNet (ResNet-R16) in full and zoomed on its most-confused classes."""
    c10 = np.load(os.path.join(RESULTS, "test_evaluation", "confusion_cifar10_CNN-B.npy"))
    c200 = np.load(os.path.join(RESULTS, "test_evaluation", "confusion_tiny_ResNet-R16.npy"))
    cifar = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw=dict(width_ratios=[1, 0.9, 1.05]))
    ax = axes[0]
    ax.imshow(c10 / c10.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, c10[i, j], ha="center", va="center", fontsize=6.5, color="white" if c10[i, j] > 500 else "black")
    ax.set_xticks(range(10), cifar, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(10), cifar, fontsize=7.5)
    ax.set_title("(a) CIFAR-10, CNN-B (1,000 test images per class)", fontsize=9.5)
    ax = axes[1]
    ax.imshow(c200, cmap="Blues", vmin=0, vmax=30)
    ax.set_xticks([0, 50, 100, 150, 199])
    ax.set_yticks([0, 50, 100, 150, 199])
    ax.set_title("(b) Tiny ImageNet-200, ResNet-R16 (all 200 classes)", fontsize=9.5)
    off = c200.copy()
    np.fill_diagonal(off, 0)
    chosen = []
    for k in np.argsort(off, axis=None)[::-1]:
        for i in np.unravel_index(k, off.shape):
            if i not in chosen:
                chosen.append(int(i))
        if len(chosen) >= 12:
            break
    chosen = sorted(chosen[:12])
    sub = c200[np.ix_(chosen, chosen)]
    ax = axes[2]
    ax.imshow(sub, cmap="Blues", vmin=0, vmax=50)
    for i in range(len(chosen)):
        for j in range(len(chosen)):
            if sub[i, j]:
                ax.text(j, i, sub[i, j], ha="center", va="center", fontsize=6.5, color="white" if sub[i, j] > 25 else "black")
    labels = [names[i] for i in chosen]
    ax.set_xticks(range(len(chosen)), labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(chosen)), labels, fontsize=7)
    ax.set_title("(c) Tiny ImageNet, 12 most-confused classes", fontsize=9.5)
    for a in axes:
        a.set_xlabel("predicted class", fontsize=8.5)
        a.set_ylabel("true class", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=170)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    architecture(("CNN-A", "CNN-B"), "fig_architecture_cifar.png", 2.4)
    architecture(("CNN-C8", "CNN-C16", "ResNet-R16"), "fig_architecture_tiny.png", 3.3)
    data = load_tiny()
    names = tiny_class_names(data["classes"])
    cls, idx = feature_maps(data)
    confusion(names)
    print(f"Saved the figures in {OUT} (feature maps: validation image {idx}, class '{cls}')")


if __name__ == "__main__":
    main()
