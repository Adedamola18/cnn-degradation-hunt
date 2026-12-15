"""The training loop shared by every model, with a checkpoint after every epoch so that a stopped run resumes.

Every model is trained with the same loop and the same settings (see CONFIG in cnnhunt/config.py).
Only the training and validation data are used here. The test data is read by experiments/evaluate.py only.
"""
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CONFIG, RESULTS, SEED, get_device
from .dataset import augment, to_input
from .metrics import evaluate, gradient_norms
from .models import build_model, count_parameters


def selected_lr(dataset: str) -> float:
    """The learning rate chosen with validation data by experiments/select_lr.py (stored in results/lr_selection.json)."""
    path = os.path.join(RESULTS, "lr_selection.json")
    chosen = {}
    if os.path.exists(path):
        with open(path) as f:
            chosen = json.load(f)
    if dataset not in chosen:
        raise SystemExit(f"No learning rate selected for {dataset}: run  python -m experiments.select_lr {dataset}  first.")
    return chosen[dataset]["selected_lr"]


def train_model(name: str, data: dict, out_dir: str | None, epochs: int | None = None, lr: float | None = None,
                record_gradients: bool = False, save: bool = True) -> tuple[dict, nn.Module]:
    """Train one network for a fixed number of epochs with SGD, momentum and a cosine learning-rate schedule.

    After every epoch the function records the loss and accuracy on a fixed training subset and on the
    validation set (evaluation mode, no augmentation). A checkpoint is written after every epoch, so an
    interrupted run continues from the last finished epoch. Returns (history dict, trained model).
    """
    cfg = dict(CONFIG[data["name"]])
    cfg["epochs"] = epochs or cfg["epochs"]
    cfg["lr"] = lr or selected_lr(data["name"])
    device = get_device()
    if save:
        os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "checkpoint.pt") if save else None
    model = build_model(name).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"], nesterov=True)
    mean = torch.tensor(data["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(data["std"], device=device).view(1, 3, 1, 1)
    train_x, train_y = torch.from_numpy(data["train_x"]), torch.from_numpy(data["train_y"])
    n, bs = len(train_x), cfg["batch_size"]
    steps_per_epoch = math.ceil(n / bs)
    total_steps = cfg["epochs"] * steps_per_epoch

    hist = dict(name=name, dataset=data["name"], config=cfg, parameters=count_parameters(model), device=str(device),
                torch=str(torch.__version__), epoch=0, running_loss=[], running_acc=[], train_loss=[], train_acc=[],
                val_loss=[], val_acc=[], epoch_seconds=[], grad_norms=[])
    if save and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)   # our own checkpoint file
        if state["hist"]["config"] == cfg:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            hist = state["hist"]
            if hist["epoch"] >= cfg["epochs"]:
                print(f"{name}: already trained for {hist['epoch']} epochs, loading the saved result", flush=True)
                return hist, model
            print(f"{name}: continuing after epoch {hist['epoch']}", flush=True)

    def measure():
        tl, ta, _ = evaluate(model, data["train_eval_x"], data["train_eval_y"], device, mean, std)
        vl, va, _ = evaluate(model, data["val_x"], data["val_y"], device, mean, std)
        g = gradient_norms(model, data["train_eval_x"], data["train_eval_y"], device, mean, std) if record_gradients else None
        return tl, ta, vl, va, g

    if hist["epoch"] == 0 and record_gradients:                   # gradient norms at initialization (epoch 0)
        hist["grad_norms"].append(measure()[4])

    print(f"{name}: {hist['parameters']:,} parameters, {cfg['epochs']} epochs on {device}", flush=True)
    for epoch in range(hist["epoch"] + 1, cfg["epochs"] + 1):
        generator = torch.Generator().manual_seed(SEED * 1000 + epoch)   # same batches for every model
        order = torch.randperm(n, generator=generator)
        model.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        start = time.perf_counter()
        for step in range(steps_per_epoch):
            idx = order[step * bs:(step + 1) * bs]
            done = (epoch - 1) * steps_per_epoch + step
            for group in optimizer.param_groups:                  # cosine schedule, one value per update
                group["lr"] = 0.5 * cfg["lr"] * (1.0 + math.cos(math.pi * done / total_steps))
            xb = to_input(augment(train_x[idx], generator, cfg["crop_padding"]), device, mean, std)
            yb = train_y[idx].to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(idx)
            correct += (out.detach().argmax(dim=1) == yb).sum()
        running_loss, running_acc = loss_sum.item() / n, correct.item() / n      # .item() also waits for the device
        seconds = time.perf_counter() - start
        tl, ta, vl, va, g = measure()
        hist["epoch"] = epoch
        for key, value in (("running_loss", running_loss), ("running_acc", running_acc), ("train_loss", tl),
                           ("train_acc", ta), ("val_loss", vl), ("val_acc", va), ("epoch_seconds", seconds)):
            hist[key].append(value)
        if g is not None:
            hist["grad_norms"].append(g)
        print(f"  {name} epoch {epoch:2d}/{cfg['epochs']}  train loss {tl:.4f} acc {ta:.4f} | "
              f"val loss {vl:.4f} acc {va:.4f} | {seconds:.0f} s", flush=True)
        if not math.isfinite(running_loss):
            print(f"  {name}: the loss is not finite, stopping", flush=True)
            break
        if save:
            # Write to a temporary file, then rename: a run stopped during the write keeps the previous checkpoint.
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), hist=hist), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            history_path = os.path.join(out_dir, "history.json")
            with open(history_path + ".tmp", "w") as f:
                json.dump(hist, f, indent=1)
            os.replace(history_path + ".tmp", history_path)
    return hist, model


def training_minutes(hist: dict) -> float:
    """Time spent in the training updates (the evaluation after each epoch is not counted)."""
    return sum(hist["epoch_seconds"]) / 60.0


def load_history(experiment: str, name: str) -> dict:
    with open(os.path.join(RESULTS, experiment, name, "history.json")) as f:
        return json.load(f)
