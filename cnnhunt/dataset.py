"""Data: loading CIFAR-10 and Tiny ImageNet-200, the train/validation splits, normalization and augmentation.

Every loader returns a dict of uint8 arrays (N, 3, H, W) with the keys train_x, train_y, val_x, val_y,
train_eval_x, train_eval_y, mean, std, name and classes. Only with_test=True adds test_x and test_y.
"""
import hashlib
import os
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from .config import DATA, SEED

TINY_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_SHA256 = "6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821"


def split_per_class(labels: np.ndarray, n_val_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reserve n_val_per_class images of every class for validation. Returns (train_idx, val_idx)."""
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:n_val_per_class] for c in np.unique(labels)])
    mask = np.ones(len(labels), dtype=bool)
    mask[val] = False
    return np.flatnonzero(mask), np.sort(val)


def load_cifar10(with_test: bool = False) -> dict:
    """CIFAR-10 as uint8 arrays (N, 3, 32, 32). 45,000 training and 5,000 validation images (500 per class)."""
    import torchvision
    train = torchvision.datasets.CIFAR10(DATA, train=True, download=True)
    x = np.ascontiguousarray(train.data.transpose(0, 3, 1, 2))
    y = np.array(train.targets, dtype=np.int64)
    tr, va = split_per_class(y, 500, SEED)
    data = dict(name="cifar10", classes=train.classes, train_x=x[tr], train_y=y[tr], val_x=x[va], val_y=y[va])
    if with_test:
        test = torchvision.datasets.CIFAR10(DATA, train=False, download=True)
        data["test_x"] = np.ascontiguousarray(test.data.transpose(0, 3, 1, 2))
        data["test_y"] = np.array(test.targets, dtype=np.int64)
    return finish(data)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_tiny_cache() -> None:
    """Download Tiny ImageNet-200 if needed and store it once as uint8 arrays (decoding 110,000 JPEG files is slow)."""
    from PIL import Image
    root = os.path.join(DATA, "tiny-imagenet-200")
    if not os.path.isdir(root):
        archive = os.path.join(DATA, "tiny-imagenet-200.zip")
        if not os.path.exists(archive):
            os.makedirs(DATA, exist_ok=True)
            print("Downloading Tiny ImageNet-200 (237 MB) ...", flush=True)
            urllib.request.urlretrieve(TINY_URL, archive)
        if sha256(archive) != TINY_SHA256:
            raise SystemExit(f"{archive} is incomplete or changed (SHA-256 mismatch). Delete it and run again.")
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA)
    with open(os.path.join(root, "wnids.txt")) as f:
        wnids = sorted(f.read().split())
    index = {w: i for i, w in enumerate(wnids)}

    def read(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)

    print("Decoding Tiny ImageNet-200 images (one time) ...", flush=True)
    train_x, train_y = [], []
    for w in wnids:
        folder = os.path.join(root, "train", w, "images")
        for name in sorted(os.listdir(folder)):
            train_x.append(read(os.path.join(folder, name)))
            train_y.append(index[w])
    official_val_x, official_val_y = [], []
    with open(os.path.join(root, "val", "val_annotations.txt")) as f:
        for line in f:
            name, w = line.split("\t")[:2]
            official_val_x.append(read(os.path.join(root, "val", "images", name)))
            official_val_y.append(index[w])
    np.savez(os.path.join(DATA, "tiny_imagenet_64.npz"), wnids=np.array(wnids),
             train_x=np.stack(train_x), train_y=np.array(train_y, dtype=np.int64),
             official_val_x=np.stack(official_val_x), official_val_y=np.array(official_val_y, dtype=np.int64))


def load_tiny(with_test: bool = False) -> dict:
    """Tiny ImageNet-200 as uint8 arrays (N, 3, 64, 64).

    90,000 training and 10,000 validation images (50 per class) come from the official training partition.
    The official labeled validation partition (10,000 images) is the held-out test set.
    """
    cache = os.path.join(DATA, "tiny_imagenet_64.npz")
    if not os.path.exists(cache):
        build_tiny_cache()
    z = np.load(cache)
    x, y = z["train_x"], z["train_y"]
    tr, va = split_per_class(y, 50, SEED)
    data = dict(name="tiny", classes=[str(w) for w in z["wnids"]], train_x=x[tr], train_y=y[tr], val_x=x[va], val_y=y[va])
    if with_test:
        data["test_x"], data["test_y"] = z["official_val_x"], z["official_val_y"]
    return finish(data)


def finish(data: dict) -> dict:
    """Channel mean and standard deviation from the training images only, and a fixed training subset for evaluation."""
    x = data["train_x"]
    sample = x[:: max(1, len(x) // 10000)].astype(np.float32) / 255.0
    data["mean"] = sample.mean(axis=(0, 2, 3)).tolist()
    data["std"] = sample.std(axis=(0, 2, 3)).tolist()
    n_eval = min(10000, len(data["val_x"]))                       # as many training images as validation images
    subset = np.sort(np.random.default_rng(SEED).permutation(len(x))[:n_eval])
    data["train_eval_x"], data["train_eval_y"] = x[subset], data["train_y"][subset]
    return data


def augment(x: torch.Tensor, generator: torch.Generator, padding: int) -> torch.Tensor:
    """Random crop (after zero padding) and random horizontal flip of a uint8 batch (B, C, H, W) on the CPU."""
    b, _, h, w = x.shape
    x = F.pad(x, (padding, padding, padding, padding))
    dy = torch.randint(0, 2 * padding + 1, (b,), generator=generator)
    dx = torch.randint(0, 2 * padding + 1, (b,), generator=generator)
    flip = torch.rand(b, generator=generator) < 0.5
    rows = (torch.arange(h)[None, :] + dy[:, None])[:, :, None]                          # (B, H, 1)
    cols = torch.arange(w)[None, :] + dx[:, None]                                        # (B, W)
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, :]                    # (B, 1, W)
    return x[torch.arange(b)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)          # back to (B, C, H, W)


def to_input(x: torch.Tensor, device: torch.device | str, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """uint8 batch -> normalized float batch on the device."""
    x = x.to(device).float().div_(255.0)
    return (x - mean) / std
