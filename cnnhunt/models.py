"""The five networks of the study, their initialization and the layer tables in the README.

No pretrained weights and no ready-made architectures: every network is built here from PyTorch layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SEED


class PlainCNN(nn.Module):
    """A stack of conv3x3 - BatchNorm - ReLU layers. "M" in the layout is a 2x2 max pooling layer.
    Global average pooling and one linear layer give the class scores."""

    def __init__(self, layout: list, num_classes: int, in_channels: int = 3):
        super().__init__()
        layers, c = [], in_channels
        for item in layout:
            if item == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(c, item, 3, padding=1, bias=False), nn.BatchNorm2d(item), nn.ReLU(inplace=True)]
                c = item
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x).mean(dim=(2, 3)))


class Block(nn.Module):
    """Two conv3x3 - BatchNorm layers. With residual=True the block computes H(x) = F(x) + x.

    The shortcut is the identity. A 1x1 convolution with BatchNorm (a projection) replaces it only
    when the block changes the number of channels or the resolution.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int, residual: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.residual = residual
        self.shortcut = None
        if residual and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + (x if self.shortcut is None else self.shortcut(x))
        return F.relu(out)


class BlockNet(nn.Module):
    """Plain or residual network made of two-convolution blocks.

    The first block of stages 2, 3 and 4 halves the resolution with a stride-2 convolution.
    Global average pooling and one linear layer give the class scores.
    """

    def __init__(self, blocks_per_stage: tuple, residual: bool, widths: tuple = (32, 64, 128, 256), num_classes: int = 200):
        super().__init__()
        blocks, c = [], 3
        for stage, (width, n) in enumerate(zip(widths, blocks_per_stage)):
            for b in range(n):
                blocks.append(Block(c, width, stride=2 if (b == 0 and stage > 0) else 1, residual=residual))
                c = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.blocks(x).mean(dim=(2, 3)))


def initialize(model: nn.Module, seed: int) -> nn.Module:
    """He (Kaiming) normal initialization for every convolution, from a fixed seed."""
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.zeros_(m.bias)
    return model


def build_model(name: str) -> nn.Module:
    """The five networks of the study. Corresponding layers of CNN-C16 and ResNet-R16 start from the same values."""
    if name == "CNN-A":                                           # 2 convolutional layers
        return initialize(PlainCNN([256, "M", 512, "M"], 10), SEED)
    if name == "CNN-B":                                           # 6 convolutional layers
        return initialize(PlainCNN([64, 64, "M", 128, 128, "M", 256, 256], 10), SEED)
    if name == "CNN-C8":                                          # 4 blocks = 8 convolutional layers
        return initialize(BlockNet((1, 1, 1, 1), residual=False), SEED)
    if name == "CNN-C16":                                         # 8 blocks = 16 convolutional layers
        return initialize(BlockNet((2, 2, 2, 2), residual=False), SEED)
    if name == "ResNet-R16":                                      # CNN-C16 plus shortcuts
        plain = build_model("CNN-C16")
        model = initialize(BlockNet((2, 2, 2, 2), residual=True), SEED + 1)   # seed + 1 only sets the projections
        missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
        assert not unexpected and all(".shortcut." in k for k in missing), (missing, unexpected)
        return model
    raise ValueError(name)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def conv_layers(model: nn.Module) -> list[nn.Conv2d]:
    """The 3x3 convolutions in forward order (the 1x1 projection shortcuts are not counted as layers)."""
    return [m for m in model.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)]


def describe(model: nn.Module, input_size: int) -> list[tuple]:
    """One row per layer: (layer, kernel and stride, channels, output feature map, parameters)."""
    rows, hooks = [], []

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            kind = "conv" if module.kernel_size == (3, 3) else "projection"
            k = f"{module.kernel_size[0]}x{module.kernel_size[1]}, stride {module.stride[0]}"
            rows.append((kind, k, f"{module.in_channels} -> {module.out_channels}",
                         f"{output.shape[2]}x{output.shape[3]}", module.weight.numel()))
        elif isinstance(module, nn.MaxPool2d):
            rows.append(("max pool", "2x2, stride 2", "", f"{output.shape[2]}x{output.shape[3]}", 0))
        elif isinstance(module, nn.Linear):
            rows.append(("global average pool + linear", "", f"{module.in_features} -> {module.out_features}", "1x1",
                         module.weight.numel() + module.bias.numel()))

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, input_size, input_size))
    for h in hooks:
        h.remove()
    bn = sum(p.numel() for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in m.parameters())
    rows.append(("all BatchNorm layers", "", "", "", bn))
    return rows


def describe_text(name: str, input_size: int) -> str:
    model = build_model(name)
    lines = [f"{name}: {count_parameters(model):,} trainable parameters, input 3x{input_size}x{input_size}",
             f"  {'layer':<30} {'kernel':<16} {'channels':<12} {'output':<8} {'parameters':>10}"]
    for kind, k, ch, out, p in describe(model, input_size):
        lines.append(f"  {kind:<30} {k:<16} {ch:<12} {out:<8} {p:>10,}")
    return "\n".join(lines)
