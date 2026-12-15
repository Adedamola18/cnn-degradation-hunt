"""Check that pausing and resuming a training run gives the same model as an uninterrupted run.

CNN-B is trained for 3 epochs on a 6,400-image CIFAR-10 subset, twice:
  1. without interruption;
  2. in a separate process that is stopped (killed) after its first checkpoint, then restarted.
The script compares the per-epoch losses and the final weights of the two runs.

Run:  python -m tests.check_resume          Output: results/check_resume.txt
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from cnnhunt.config import HERE, RESULTS
from cnnhunt.dataset import load_cifar10
from cnnhunt.train import train_model

EPOCHS = 3


def subset():
    data = load_cifar10()
    keep = np.random.default_rng(0).permutation(len(data["train_x"]))[:6400]
    data["train_x"], data["train_y"] = data["train_x"][keep], data["train_y"][keep]
    data["val_x"], data["val_y"] = data["val_x"][:1000], data["val_y"][:1000]
    data["train_eval_x"], data["train_eval_y"] = data["train_eval_x"][:1000], data["train_eval_y"][:1000]
    return data


def run(out_dir):
    hist, model = train_model("CNN-B", subset(), out_dir, epochs=EPOCHS, lr=0.1)
    return hist, model


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        run(sys.argv[2])
        return
    work = tempfile.mkdtemp()
    try:
        full_hist, full_model = run(os.path.join(work, "uninterrupted"))

        resumed_dir = os.path.join(work, "resumed")
        worker = subprocess.Popen([sys.executable, "-m", "tests.check_resume", "worker", resumed_dir], cwd=HERE)
        history = os.path.join(resumed_dir, "history.json")
        deadline = time.monotonic() + 600
        while not os.path.exists(history):                       # wait for the first checkpoint
            if worker.poll() is not None:
                raise SystemExit(f"The training process stopped before its first checkpoint (exit code {worker.returncode}).")
            if time.monotonic() > deadline:
                worker.kill()
                raise SystemExit("No checkpoint after 10 minutes: the training process is stuck.")
            time.sleep(0.2)
        time.sleep(0.5)
        worker.kill()                                            # the pause: the process is stopped
        worker.wait()
        stopped_at = torch.load(os.path.join(resumed_dir, "checkpoint.pt"), weights_only=False)["hist"]["epoch"]
        res_hist, res_model = run(resumed_dir)                   # the resume: the same command again

        loss_gap = max(abs(a - b) for a, b in zip(full_hist["train_loss"], res_hist["train_loss"]))
        val_gap = max(abs(a - b) for a, b in zip(full_hist["val_loss"], res_hist["val_loss"]))
        w_gap = max((a - b).abs().max().item() for a, b in
                    zip(full_model.state_dict().values(), res_model.state_dict().values()) if a.is_floating_point())
        lines = [f"Pause and resume check (CNN-B, {EPOCHS} epochs, 6,400 CIFAR-10 training images):",
                 f"  the second run was stopped after epoch {stopped_at} and restarted with the same command",
                 f"  epochs completed: uninterrupted {full_hist['epoch']}, paused and resumed {res_hist['epoch']}",
                 f"  training loss per epoch, uninterrupted: {np.round(full_hist['train_loss'], 4).tolist()}",
                 f"  training loss per epoch, resumed:       {np.round(res_hist['train_loss'], 4).tolist()}",
                 f"  largest difference: training loss {loss_gap:.2e}, validation loss {val_gap:.2e}, weights {w_gap:.2e}"]
        text = "\n".join(lines)
        print(text)
        with open(os.path.join(RESULTS, "check_resume.txt"), "w") as f:
            f.write(text + "\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
