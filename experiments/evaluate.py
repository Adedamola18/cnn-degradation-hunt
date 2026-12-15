"""Final test evaluation: the two result tables and the confusion matrices.

This is the only script that reads the test data. It loads the networks trained by depth_cifar10.py and
depth_vs_residual_tiny.py (final epoch of the fixed epoch budget) and evaluates each one once.
The best model of a dataset, for the confusion matrix, is chosen by validation accuracy.

Run:  python -m experiments.evaluate          Output: results/test_evaluation/
"""
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnnhunt.config import DATA, RESULTS, get_device
from cnnhunt.dataset import load_cifar10, load_tiny
from cnnhunt.metrics import confusion_matrix, evaluate, per_class_scores
from cnnhunt.models import build_model
from cnnhunt.train import load_history, training_minutes

OUT = os.path.join(RESULTS, "test_evaluation")
PLAN = (("CIFAR-10", load_cifar10, "cifar10_depth", ("CNN-A", "CNN-B")),
        ("Tiny ImageNet-200", load_tiny, "tiny_depth_residual", ("CNN-C8", "CNN-C16", "ResNet-R16")))


def tiny_class_names(wnids: list[str]) -> list[str]:
    """Readable names of the Tiny ImageNet classes (first name listed in words.txt)."""
    path = os.path.join(DATA, "tiny-imagenet-200", "words.txt")
    if not os.path.exists(path):
        return list(wnids)
    with open(path) as f:
        words = dict(line.rstrip("\n").split("\t", 1) for line in f)
    return [words.get(w, w).split(",")[0] for w in wnids]


def test_models(data: dict, experiment: str, names: tuple, device: torch.device) -> tuple[list[dict], dict]:
    """Evaluate every trained network of one dataset once on the test set. Returns the table rows and the confusion matrices."""
    mean = torch.tensor(data["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(data["std"], device=device).view(1, 3, 1, 1)
    rows, matrices = [], {}
    for name in names:
        hist = load_history(experiment, name)
        assert hist["epoch"] == hist["config"]["epochs"], f"{name} is not fully trained"
        model = build_model(name).to(device)
        state = torch.load(os.path.join(RESULTS, experiment, name, "checkpoint.pt"), map_location=device,
                           weights_only=False)                                   # our own checkpoint file
        model.load_state_dict(state["model"])
        test_loss, test_acc, preds = evaluate(model, data["test_x"], data["test_y"], device, mean, std)
        matrices[name] = confusion_matrix(data["test_y"], preds, len(data["classes"]))
        precision, recall, f1 = per_class_scores(matrices[name])
        rows.append(dict(model=name, parameters=hist["parameters"], train_loss=hist["train_loss"][-1],
                         train_acc=hist["train_acc"][-1], val_loss=hist["val_loss"][-1], val_acc=hist["val_acc"][-1],
                         test_loss=test_loss, test_acc=test_acc, macro_precision=float(precision.mean()),
                         macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                         minutes=training_minutes(hist), seconds_per_epoch=float(np.mean(hist["epoch_seconds"]))))
    return rows, matrices


def results_table(title: str, n_test: int, rows: list[dict]) -> list[str]:
    lines = [f"\n{title} (test set: {n_test} images, used once)",
             "| Model | Parameters | Final training loss | Final validation loss | Validation accuracy | "
             "Test accuracy | Macro precision | Macro recall | Macro F1 | Training time (min) | Seconds per epoch |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['parameters']:,} | {r['train_loss']:.4f} | {r['val_loss']:.4f} | "
                     f"{r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | "
                     f"{r['macro_f1']:.4f} | {r['minutes']:.1f} | "
                     f"{r['seconds_per_epoch']:.0f} |")
    return lines


def class_summary(c: np.ndarray, labels: list[str]) -> list[str]:
    """Per-class table for a small number of classes. For 200 classes: lowest and highest recall, top confusions."""
    precision, recall, f1 = per_class_scores(c)
    if len(labels) <= 20:
        lines = ["| Class | Precision | Recall | F1 |", "|---|---|---|---|"]
        lines += [f"| {label} | {p:.3f} | {r:.3f} | {f:.3f} |" for label, p, r, f in zip(labels, precision, recall, f1)]
        return lines
    order = np.argsort(recall)
    off = c.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape))[0]
    return ["Lowest recall: " + ", ".join(f"{labels[i]} {recall[i]:.2f}" for i in order[:5]),
            "Highest recall: " + ", ".join(f"{labels[i]} {recall[i]:.2f}" for i in order[-5:][::-1]),
            "Most frequent confusions (true -> predicted, count of 50): "
            + "; ".join(f"{labels[i]} -> {labels[j]} ({off[i, j]})" for i, j in pairs)]


def plot_confusion(c: np.ndarray, labels: list[str], title: str, path: str) -> None:
    """Annotated matrix with class names for a small number of classes. For 200 classes: the matrix only."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    if n <= 20:
        im = ax.imshow(c, cmap="Blues")
        ax.set_xticks(range(n), labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n), labels, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, c[i, j], ha="center", va="center", fontsize=6.5,
                        color="white" if c[i, j] > c.max() / 2 else "black")
    else:
        im = ax.imshow(c, cmap="Blues", vmax=max(10, np.percentile(np.diag(c), 50)))
        ax.set_xticks([0, 50, 100, 150, 199])
        ax.set_yticks([0, 50, 100, 150, 199])
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    device = get_device()
    lines, summary = [], {}
    for title, loader, experiment, names in PLAN:
        data = loader(with_test=True)
        rows, matrices = test_models(data, experiment, names, device)
        summary[title] = rows
        lines += results_table(title, len(data["test_y"]), rows)

        best = max(rows, key=lambda r: r["val_acc"])["model"]              # chosen with validation data
        c = matrices[best]
        labels = data["classes"] if len(c) <= 20 else tiny_class_names(data["classes"])
        lines.append(f"Best model by validation accuracy: {best}")
        lines += class_summary(c, labels)
        plot_confusion(c, labels, f"{best} on the {title} test set", os.path.join(OUT, f"confusion_{data['name']}.png"))
        np.save(os.path.join(OUT, f"confusion_{data['name']}_{best}.npy"), c)

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "results.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
