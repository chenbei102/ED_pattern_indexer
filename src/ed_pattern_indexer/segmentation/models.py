"""Segmentation networks and checkpoint loading (needs torch; torchvision for DeepLabV3)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Compact U-Net: `depth` down/up levels, two Conv-BN-ReLU per block, one output logit per pixel."""

    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]             # e.g. 16, 32, 64, 128, 256
        self.enc = nn.ModuleList([block(in_ch if i == 0 else chs[i - 1], chs[i]) for i in range(depth)])
        self.bottleneck = block(chs[depth - 1], chs[depth])
        self.dec = nn.ModuleList([block(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for dec, skip in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], 1))
        return self.head(x)


class DeepLabV3R50(nn.Module):
    """torchvision DeepLabV3-ResNet50, random init, 1 input channel, 1 output class, auxiliary head.

    Returns full-resolution logits; in training mode also the auxiliary logits.
    """

    def __init__(self):
        super().__init__()
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.net = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=1, aux_loss=True)
        self.net.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        out = self.net(x)                     # logits already upsampled to the input size
        return (out["out"], out["aux"]) if self.training else out["out"]


def n_params(model):
    """Number of parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def select_device(gpu: int) -> torch.device:
    """CUDA device by index; -1 = CPU. Stops with a clear message if the index does not exist."""
    if gpu < 0:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        sys.exit(f"error: --gpu {gpu} requested but CUDA is not available (use --gpu -1 for CPU)")
    n = torch.cuda.device_count()
    if gpu >= n:
        names = ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(n))
        sys.exit(f"error: --gpu {gpu} does not exist. Available GPUs: {names} (or --gpu -1 for CPU)")
    torch.cuda.set_device(gpu)
    return torch.device("cuda", gpu)


def load_model(ckpt_path, device):
    """Checkpoint written by the training commands -> (model in eval mode, kind, checkpoint dict).

    `kind` is "unet" or "resnet50". Architecture settings come from the checkpoint's config."""
    ckpt = torch.load(Path(ckpt_path), map_location=device)
    cfg = ckpt["config"]
    if cfg.get("arch") == "deeplabv3_resnet50":
        model, kind = DeepLabV3R50(), "resnet50"
    elif "base" in cfg:
        model, kind = UNet(base=cfg["base"], depth=cfg["depth"]), "unet"
    else:
        raise ValueError(f"{ckpt_path}: unknown checkpoint type (config keys {sorted(cfg)})")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), kind, ckpt
