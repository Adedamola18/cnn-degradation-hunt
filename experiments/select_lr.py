"""Choose the learning rate with validation data.

For each dataset, the deeper plain network is trained for a short budget with three learning rates.
The learning rate with the lowest final validation loss is then used for every model of that dataset
(the value is stored in results/lr_selection.json). The test set is not used.

Run:  python -m experiments.select_lr          Output: results/lr_selection.json
(python -m experiments.select_lr tiny  or  python -m experiments.select_lr cifar10  runs one dataset only.)
"""
import json
import os
import sys

from cnnhunt.config import RESULTS
from cnnhunt.dataset import load_cifar10, load_tiny
from cnnhunt.train import train_model

RATES = (0.02, 0.05, 0.1)
PLAN = (("cifar10", load_cifar10, "CNN-B", 5), ("tiny", load_tiny, "CNN-C16", 3))   # dataset, loader, model, epochs


def main():
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "lr_selection.json")
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    for dataset, loader, name, epochs in PLAN:
        if sys.argv[1:] and dataset not in sys.argv[1:]:
            continue
        data = loader()
        rows = []
        for lr in RATES:
            hist, _ = train_model(name, data, None, epochs=epochs, lr=lr, save=False)
            rows.append(dict(lr=lr, epochs=epochs, train_loss=hist["train_loss"][-1],
                             val_loss=hist["val_loss"][-1], val_acc=hist["val_acc"][-1]))
        best = min(rows, key=lambda r: r["val_loss"])
        results[dataset] = dict(model=name, runs=rows, selected_lr=best["lr"])
        print(f"{dataset} ({name}, {epochs} epochs):")
        for r in rows:
            print(f"  lr {r['lr']:<5} train loss {r['train_loss']:.4f}  val loss {r['val_loss']:.4f}  val acc {r['val_acc']:.4f}")
        print(f"  selected learning rate: {best['lr']}")
        with open(path, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
