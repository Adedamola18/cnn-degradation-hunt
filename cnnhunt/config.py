"""Settings shared by every script: the random seed, the folders, the training configuration and the device."""
import os

import torch

SEED = 42
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")

# One training configuration per dataset, shared by every model trained on that dataset.
# "lr" is only the default upper value; the learning rate actually used comes from experiments/select_lr.py.
CONFIG = {
    "cifar10": dict(epochs=25, batch_size=128, lr=0.1, momentum=0.9, weight_decay=5e-4, crop_padding=4),
    "tiny": dict(epochs=25, batch_size=128, lr=0.1, momentum=0.9, weight_decay=5e-4, crop_padding=4),
}


def get_device() -> torch.device:
    """An NVIDIA GPU if PyTorch can see one, then the Apple GPU, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
