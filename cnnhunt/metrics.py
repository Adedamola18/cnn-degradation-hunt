"""Measurements: loss and accuracy, confusion matrix, precision, recall and F1, and per-layer gradient norms."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import to_input
from .models import conv_layers


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device | str,
             mean: torch.Tensor, std: torch.Tensor, batch_size: int = 500) -> tuple[float, float, np.ndarray]:
    """Mean cross-entropy loss, accuracy and predictions, in evaluation mode and without augmentation."""
    model.eval()
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    loss_sum, preds = torch.zeros((), device=device), []
    for s in range(0, len(x), batch_size):
        out = model(to_input(x[s:s + batch_size], device, mean, std))
        loss_sum += F.cross_entropy(out, y[s:s + batch_size].to(device), reduction="sum")
        preds.append(out.argmax(dim=1).cpu())
    preds = torch.cat(preds).numpy()
    return loss_sum.item() / len(x), float((preds == y.numpy()).mean()), preds


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    c = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(c, (y_true, y_pred), 1)
    return c


def per_class_scores(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and F1 of every class from a confusion matrix (rows: true class, columns: predicted class)."""
    tp = np.diag(c).astype(float)
    precision = np.divide(tp, c.sum(axis=0), out=np.zeros_like(tp), where=c.sum(axis=0) > 0)
    recall = np.divide(tp, c.sum(axis=1), out=np.zeros_like(tp), where=c.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=precision + recall > 0)
    return precision, recall, f1


def macro_f1(c: np.ndarray) -> float:
    """Macro-averaged F1: the mean of the per-class F1 scores, every class counted equally."""
    return float(per_class_scores(c)[2].mean())


def gradient_norms(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device | str,
                   mean: torch.Tensor, std: torch.Tensor, batch_size: int = 128, n_batches: int = 4) -> list[float]:
    """L2 norm of dLoss/dWeight for every 3x3 convolution, averaged over the same fixed training batches.

    The model is in training mode, as during an update, but the BatchNorm running statistics are frozen
    (momentum 0) so the measurement does not change the model. No augmentation, no parameter update.
    """
    layers = conv_layers(model)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    model.train()
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    total = np.zeros(len(layers))
    for b in range(n_batches):
        s = slice(b * batch_size, (b + 1) * batch_size)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(to_input(x[s], device, mean, std)), y[s].to(device)).backward()
        total += np.array([layer.weight.grad.norm().item() for layer in layers])
    model.zero_grad(set_to_none=True)
    for m, momentum in zip(bns, saved):
        m.momentum = momentum
    return (total / n_batches).tolist()
