"""Experiment 1: does depth help a plain CNN? A 2-layer CNN (CNN-A) against a 6-layer CNN (CNN-B) on CIFAR-10,
with almost the same number of parameters.

Both networks use the same data split, preprocessing, augmentation, optimizer, schedule, batch size
and epoch budget (see CONFIG in cnnhunt/config.py). The test set is not used here.

Run:  python -m experiments.depth_cifar10          Output: results/cifar10_depth/
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnnhunt.config import RESULTS
from cnnhunt.dataset import load_cifar10
from cnnhunt.models import describe_text
from cnnhunt.train import train_model, training_minutes

OUT = os.path.join(RESULTS, "cifar10_depth")
MODELS = ("CNN-A", "CNN-B")


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_cifar10()
    print(f"CIFAR-10: {len(data['train_x'])} training and {len(data['val_x'])} validation images")
    lines = [describe_text(name, 32) for name in MODELS]
    hists = {name: train_model(name, data, os.path.join(OUT, name))[0] for name in MODELS}

    lines.append("\nFinal epoch (training loss and accuracy on a fixed 5,000-image training subset, evaluation mode):")
    for name, h in hists.items():
        lines.append(f"  {name}: train loss {h['train_loss'][-1]:.4f}, train acc {h['train_acc'][-1]:.4f}, "
                     f"val loss {h['val_loss'][-1]:.4f}, val acc {h['val_acc'][-1]:.4f}, "
                     f"lowest val loss {min(h['val_loss']):.4f} at epoch {h['val_loss'].index(min(h['val_loss'])) + 1}, "
                     f"training time {training_minutes(h):.1f} min")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(text + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (name, h) in enumerate(hists.items()):
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["train_loss"], color=f"C{k}", label=f"{name} training")
        axes[0].plot(epochs, h["val_loss"], color=f"C{k}", ls="--", label=f"{name} validation")
        axes[1].plot(epochs, h["train_acc"], color=f"C{k}", label=f"{name} training")
        axes[1].plot(epochs, h["val_acc"], color=f"C{k}", ls="--", label=f"{name} validation")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "curves.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
