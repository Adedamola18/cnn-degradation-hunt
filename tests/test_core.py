"""Small self-checks of the data split, the augmentation, the metrics and the paired initialization.

Run:  python -m tests.test_core   or   python -m pytest tests          (a few seconds on the CPU, no dataset download)
"""
import numpy as np
import torch

from cnnhunt.dataset import augment, split_per_class
from cnnhunt.metrics import confusion_matrix, macro_f1, per_class_scores
from cnnhunt.models import build_model, conv_layers


def test_split_per_class():
    labels = np.repeat(np.arange(3), 10)
    train, val = split_per_class(labels, 2, seed=0)
    assert np.bincount(labels[val]).tolist() == [2, 2, 2]
    assert len(np.intersect1d(train, val)) == 0 and len(train) + len(val) == len(labels)
    assert np.array_equal(val, split_per_class(labels, 2, seed=0)[1])      # same seed, same split


def test_augment():
    x = torch.randint(0, 256, (16, 3, 8, 8), dtype=torch.uint8)
    out = augment(x, torch.Generator().manual_seed(0), padding=0)          # no padding: only flips are possible
    assert all(torch.equal(o, i) or torch.equal(o, i.flip(-1)) for o, i in zip(out, x))
    out = augment(x, torch.Generator().manual_seed(0), padding=4)
    assert out.shape == x.shape and out.dtype == torch.uint8
    assert torch.equal(out, augment(x, torch.Generator().manual_seed(0), padding=4))   # same seed, same crops


def test_metrics():
    c = confusion_matrix(np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1]), 2)
    assert c.tolist() == [[3, 1], [2, 4]]
    precision, recall, f1 = per_class_scores(c)
    assert np.allclose(precision, [3 / 5, 4 / 5]) and np.allclose(recall, [3 / 4, 4 / 6])
    assert np.allclose(f1, 2 * precision * recall / (precision + recall))
    assert np.isclose(macro_f1(c), f1.mean())


def test_paired_initialization():
    plain, residual = build_model("CNN-C16"), build_model("ResNet-R16")
    assert len(conv_layers(plain)) == len(conv_layers(residual)) == 16
    assert all(torch.equal(a.weight, b.weight) for a, b in zip(conv_layers(plain), conv_layers(residual)))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"passed  {name}")
