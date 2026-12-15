"""Experiment 2: does a 16-layer plain CNN degrade, and what do shortcut connections change?
Plain networks of 8 and 16 convolutional layers (CNN-C8, CNN-C16) and the 16-layer residual network
(ResNet-R16) on Tiny ImageNet-200.

The three networks use the same data, preprocessing, augmentation, optimizer, schedule, batch size and
epoch budget. CNN-C16 and ResNet-R16 start from the same convolution weights and see the same batches.
Gradient norms of every 3x3 convolution are recorded at initialization and after every epoch, on the same
four fixed training batches. The test set is not used here.

Run:  python -m experiments.depth_vs_residual_tiny          Output: results/tiny_depth_residual/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnnhunt.config import RESULTS
from cnnhunt.dataset import load_tiny
from cnnhunt.models import describe_text
from cnnhunt.train import train_model, training_minutes

OUT = os.path.join(RESULTS, "tiny_depth_residual")
MODELS = ("CNN-C8", "CNN-C16", "ResNet-R16")
COLOR = {"CNN-C8": "C0", "CNN-C16": "C3", "ResNet-R16": "C2"}
EARLY, LATE = 2, 15            # convolution numbers (1 to 16) used as the early and the late layer


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_tiny()
    print(f"Tiny ImageNet-200: {len(data['train_x'])} training and {len(data['val_x'])} validation images")
    lines = [describe_text(name, 64) for name in MODELS]
    hists = {name: train_model(name, data, os.path.join(OUT, name), record_gradients=True)[0] for name in MODELS}

    lines.append("\nFinal epoch (training loss and accuracy on a fixed 10,000-image training subset, evaluation mode):")
    for name, h in hists.items():
        lines.append(f"  {name}: running train loss {h['running_loss'][-1]:.4f}, train loss {h['train_loss'][-1]:.4f}, "
                     f"train acc {h['train_acc'][-1]:.4f}, val loss {h['val_loss'][-1]:.4f}, val acc {h['val_acc'][-1]:.4f}, "
                     f"training time {training_minutes(h):.1f} min")
    lines.append("\nTraining loss per epoch (fixed training subset, evaluation mode):")
    lines.append("  epoch " + " ".join(f"{name:>11}" for name in MODELS))
    for e in range(len(hists[MODELS[0]]["train_loss"])):
        lines.append(f"  {e + 1:>5} " + " ".join(f"{hists[name]['train_loss'][e]:11.4f}" for name in MODELS))
    lines.append(f"\nGradient norms of convolution {EARLY} (early) and convolution {LATE} (late); epoch 0 is the initialization:")
    lines.append("  epoch " + " ".join(f"{name + ' early':>17} {name + ' late':>17}" for name in MODELS[1:]))
    for e in range(len(hists["CNN-C16"]["grad_norms"])):
        lines.append(f"  {e:>5} " + " ".join(f"{hists[name]['grad_norms'][e][EARLY - 1]:17.5f} "
                                             f"{hists[name]['grad_norms'][e][LATE - 1]:17.5f}" for name in MODELS[1:]))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(text + "\n")

    # (a) and (b): training losses on the same axes.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, pair, title in ((axes[0], ("CNN-C8", "CNN-C16"), "(a) Plain networks: 8 against 16 layers"),
                            (axes[1], ("CNN-C16", "ResNet-R16"), "(b) 16 layers: plain against residual")):
        for name in pair:
            h = hists[name]
            epochs = range(1, len(h["train_loss"]) + 1)
            ax.plot(epochs, h["train_loss"], color=COLOR[name], label=f"{name} training")
            ax.plot(epochs, h["val_loss"], color=COLOR[name], ls="--", label=f"{name} validation")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("cross-entropy loss")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "training_loss.png"), dpi=170)
    plt.close(fig)

    # (c): gradient norms of an early and a late convolution, and the profile over depth.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, layer, title in ((axes[0], EARLY, f"(a) Early layer (convolution {EARLY})"),
                             (axes[1], LATE, f"(b) Late layer (convolution {LATE})")):
        for name in ("CNN-C16", "ResNet-R16"):
            g = np.array(hists[name]["grad_norms"])
            ax.plot(range(len(g)), g[:, layer - 1], color=COLOR[name], marker="o", ms=3, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch (0 = initialization)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("gradient norm of the layer weights")
    ax = axes[2]
    for name in ("CNN-C16", "ResNet-R16"):
        g = np.array(hists[name]["grad_norms"])
        for e, ls in ((0, ":"), (1, "--"), (len(g) - 1, "-")):
            ax.plot(range(1, g.shape[1] + 1), g[e], color=COLOR[name], ls=ls, marker="o", ms=3,
                    label=f"{name}, {'initialization' if e == 0 else 'epoch ' + str(e)}")
    ax.set_title("(c) All 16 convolutions", fontsize=10)
    ax.set_xlabel("convolution number (1 = nearest the input)")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gradient_norms.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
