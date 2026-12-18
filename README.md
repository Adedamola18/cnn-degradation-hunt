# CNN degradation hunt

Deeper plain networks are supposed to get worse. At 16 layers, mine did not. This repository looks for the depth where they do, and measures what residual connections change before that point.

All networks are trained from scratch in PyTorch. No pretrained weights and no ready-made architectures are used.

---

## The challenge

He et al. (2016) reported that a deeper plain network can reach a higher training error than a shallower one. The deeper network can copy the shallower one, so this result is an optimization failure. They called it the degradation problem. Residual connections, `H(x) = F(x) + x`, removed it.

Degradation is an optimization failure, not overfitting. The signature is a higher training loss, not only a higher validation loss.

This study asks two questions:

1. At almost the same number of parameters, does depth help a plain CNN?
2. Does a 16-layer plain CNN degrade? If it does not, do shortcut connections still help?

---

## Findings so far

- Depth helped a plain CNN. On CIFAR-10, 6 convolutions beat 2 by 18.1 points of test accuracy (90.98% against 72.84%), with 4% fewer parameters.
- The 16-layer plain network did not degrade. On Tiny ImageNet-200, it ended with a lower training loss than the 8-layer network (0.782 against 1.307) and 2.2 points higher test accuracy.
- The shortcuts helped anyway. The residual network started from identical weights and saw identical batches. It had a lower training loss at all 25 epochs and 2.8 points higher test accuracy (59.90% against 57.10%). It cost 1.6% more parameters and 16% more time per epoch.
- The gradients suggest a reason. At initialization, the gradient norm of the plain network fell by a factor of 3.2 from the first convolution to the last ones. The profile of the residual network was flatter, with a factor of 1.3.

At 16 layers with BatchNorm, degradation did not appear. The hunt continues at greater depth (see [Next steps](#next-steps)).

---

## Results

### CIFAR-10: depth at equal size

| Model | Convolutions | Parameters | Final training loss | Test accuracy | Macro F1 | Training time |
|---|---|---|---|---|---|---|
| CNN-A | 2 | 1,193,226 | 0.739 | 72.84% | 0.727 | 17.9 min |
| CNN-B | 6 | 1,148,874 | 0.057 | **90.98%** | **0.910** | 9.3 min |

![CIFAR-10 learning curves](results/cifar10_depth/curves.png)

A unit after the last convolution of CNN-A sees an 8x8 pixel patch. A unit of CNN-B sees the whole 32x32 image. The training and validation losses of CNN-A stay almost equal, so its limit is capacity, not overfitting.

### Tiny ImageNet-200: plain depth and shortcuts

| Model | Convolutions | Parameters | Final training loss | Final validation loss | Test accuracy | Macro F1 | Training time |
|---|---|---|---|---|---|---|---|
| CNN-C8 | 8 | 1,224,616 | 1.307 | 1.899 | 54.90% | 0.546 | 35.5 min |
| CNN-C16 | 16 | 2,793,256 | 0.782 | 1.771 | 57.10% | 0.569 | 68.7 min |
| ResNet-R16 | 16 + shortcuts | 2,837,320 | **0.632** | **1.683** | **59.90%** | **0.598** | 79.7 min |

![Tiny ImageNet loss curves](results/tiny_depth_residual/training_loss.png)

The 16-layer plain network started slower. Its training loss was higher than that of the 8-layer network for the first six epochs, and the curves crossed until epoch 14. After that, it was lower at every epoch. This is a mild sign of harder optimization, but not degradation.

The residual network led the plain network of the same depth at every epoch:

| Epoch | 1 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| CNN-C16 training loss | 5.116 | 3.755 | 2.833 | 2.058 | 1.162 | 0.782 |
| ResNet-R16 training loss | 4.433 | 2.943 | 2.306 | 1.699 | 0.987 | **0.632** |

The gap was largest early in training (0.82 at epoch 6) and narrowed as the learning rate decayed. The gap between validation and training loss was similar for both networks (1.05 against 0.99). The shortcuts improved optimization. They did not act as a regularizer.

### Gradient flow

![Gradient norms](results/tiny_depth_residual/gradient_norms.png)

The gradient norm of every convolution was measured at initialization and after every epoch. Each measurement uses the same four fixed training batches, with frozen BatchNorm statistics and no parameter update. In a plain network, every path from the loss to an early layer passes through all later layers. A residual block adds an identity path, so the gradient reaches early layers more directly. In the first three epochs, the residual network had 4% to 40% larger gradients at the early layer. Its training loss dropped fastest in the same epochs.

### Errors and features

![Confusion matrices](results/figures/fig_confusion.png)

On CIFAR-10, the largest error was cat against dog. On Tiny ImageNet, the confusions were between visually close classes: tabby cat against Egyptian cat, pop bottle against beer bottle, sports car against convertible. Thin objects such as plunger (recall 0.16) and syringe (0.22) were hardest at 64x64 pixels.

![Feature maps](results/figures/fig_feature_maps.png)

The mean activation after each stage shows the expected hierarchy. The first stage responds to edges and outlines. At 8x8, the activation concentrates on the object.

---

## Setup

### Networks

![CIFAR-10 networks](results/figures/fig_architecture_cifar.png)

![Tiny ImageNet networks](results/figures/fig_architecture_tiny.png)

Every convolution is 3x3 and is followed by BatchNorm and ReLU. Every network ends with global average pooling and one linear layer.

- CNN-A and CNN-B have almost the same number of parameters, so the comparison isolates depth.
- CNN-C8 and CNN-C16 use four stages of 32, 64, 128 and 256 channels, with one or two blocks of two convolutions per stage.
- ResNet-R16 is CNN-C16 with a shortcut around each of its eight blocks. Four shortcuts are the identity. The other four change the shape, so they use a 1x1 convolution with BatchNorm (44,064 parameters in total).

### Controls

- ResNet-R16 starts from the exact initial weights of CNN-C16. Only the four projection shortcuts are new.
- Every model of a dataset sees the same batches in the same order, with the same crops and flips.
- The learning rate was chosen on validation data, with the deeper plain network of each dataset. If this choice favors one network, it favors the plain one.
- The test sets were used only for the final evaluation, by `experiments/evaluate.py`, after all models and settings were fixed.

### Training configuration

| Item | Value |
|---|---|
| Optimizer | SGD, Nesterov momentum 0.9, weight decay 0.0005 |
| Learning rate | 0.1 for both datasets, chosen from 0.02, 0.05 and 0.1 on validation data |
| Schedule | Cosine decay to 0, updated after every batch |
| Batch size and budget | 128 images, 25 epochs for every model, no early stopping |
| Augmentation | Random crop after 4 pixels of zero padding, random horizontal flip (training only) |
| Initialization | He normal for convolutions |
| Seed | 42 for the validation split, the initial weights and the batch order. Epoch `e` uses seed `42 * 1000 + e`. |

| Dataset | Training | Validation | Test |
|---|---|---|---|
| CIFAR-10 | 45,000 images | 5,000 images (500 per class) | Official test set, 10,000 images |
| Tiny ImageNet-200 | 90,000 images | 10,000 images (50 per class) | Official labeled validation set, 10,000 images |

Training and validation images both come from the official training set of each dataset.

---

## Limitations

- One seed per model. Differences of 2 to 3 points are of a size that seed-to-seed variation can change.
- One depth pair. Degradation is known to appear at greater depths than 16 layers.
- A short budget of 25 epochs. Longer training can narrow the gap between plain and residual networks.
- BatchNorm in every network. BatchNorm makes plain networks easier to train, which can hide degradation at this depth.

---

## Next steps

These experiments are planned. They are not done yet.

- Plain and residual networks at 32 and 56 layers, where degradation is expected.
- Three or more seeds per model, with confidence intervals.
- The 16-layer pair without BatchNorm.
- Longer training, 100 epochs or more.

---

## Reproduce

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_all.sh
```

The first run downloads both datasets into `data/` (about 400 MB). `run_all.sh` runs these steps in order:

| Step | Command | What it does | Time on an M1 Pro |
|---|---|---|---|
| 1 | `python -m experiments.select_lr tiny` | Chooses the Tiny ImageNet learning rate on validation data | 26 min |
| 2 | `python -m experiments.select_lr cifar10` | Chooses the CIFAR-10 learning rate on validation data | 6 min |
| 3 | `python -m experiments.depth_cifar10` | Trains CNN-A and CNN-B | 30 min |
| 4 | `python -m experiments.depth_vs_residual_tiny` | Trains CNN-C8, CNN-C16 and ResNet-R16, and records gradient norms | 3 h 12 min |
| 5 | `python -m experiments.evaluate` | Evaluates every model once on its test set | 2 min |
| 6 | `python -m experiments.figures` | Draws the architecture diagrams, feature maps and confusion matrices | 1 min |

Run the commands from the repository root. Training saves a checkpoint after every epoch. If a run stops, run the same command again, and each model continues from its last finished epoch.

The repository includes two checks:

- `python -m tests.test_core` runs quick checks of the data split, the augmentation, the metrics and the paired initialization. It needs no dataset.
- `python -m tests.check_resume` stops a short training run, restarts it, and makes sure that the result matches an uninterrupted run exactly.

The code selects the device automatically: an NVIDIA GPU (CUDA), then the Apple GPU (MPS), then the CPU. For an NVIDIA GPU, first install a CUDA build of PyTorch. Use the command from [pytorch.org](https://pytorch.org/get-started/locally/). RTX 50-series cards need a build for CUDA 12.8 or newer. On Windows, the Python inside the environment is `.venv\Scripts\python`.

The trained checkpoints (70 MB) are not in the repository. Steps 1 to 4 recreate them.

---

## Repository layout

```
cnn-degradation-hunt/
├── cnnhunt/                       Library code
│   ├── config.py                  Seed, folders, training configuration, device selection
│   ├── dataset.py                 Data loading, splits, normalization, augmentation
│   ├── models.py                  The five networks and their initialization
│   ├── train.py                   Training loop with a checkpoint after every epoch
│   └── metrics.py                 Loss, accuracy, confusion matrix, precision, recall, F1, gradient norms
├── experiments/
│   ├── select_lr.py               Learning-rate selection on validation data
│   ├── depth_cifar10.py           CNN-A against CNN-B on CIFAR-10
│   ├── depth_vs_residual_tiny.py  CNN-C8, CNN-C16 and ResNet-R16 on Tiny ImageNet-200
│   ├── evaluate.py                Test evaluation, result tables, confusion matrices
│   └── figures.py                 Architecture diagrams, feature maps, combined confusion matrices
├── tests/
│   ├── test_core.py               Quick checks of the library code
│   └── check_resume.py            Pause-and-resume check
├── results/                       Histories, tables and figures of the reported run
├── run_all.sh                     Runs every step in order
└── requirements.txt               Minimum package versions
```

---

## Hardware

The reported run used an Apple MacBook Pro with an M1 Pro processor and 16 GB of memory, on macOS 15.7.2. It used Python 3.14.8, PyTorch 2.15.0 and torchvision 0.29.2 on the Apple GPU (MPS). The five models took 3 hours 31 minutes of training updates, and the full run took 4 hours 16 minutes. Results on other hardware differ slightly, because floating-point arithmetic differs between devices.

---

## Reference

He, K., Zhang, X., Ren, S. and Sun, J. Deep Residual Learning for Image Recognition. CVPR 2016.

## License

MIT. See [LICENSE](LICENSE).
