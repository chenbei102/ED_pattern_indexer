"""Input normalisation, augmentation and dataset loading for the segmentation models."""
from __future__ import annotations

import numpy as np


def to_gray(img, max_counts=1e5):
    """Counts -> [0, 1] grayscale via log1p (fixed scale, so it also applies to experimental frames)."""
    return np.clip(np.log1p(np.maximum(img, 0)) / np.log1p(max_counts), 0, 1).astype(np.float32)


def augment(x, y):
    """Random flips and 90° rotations, applied jointly to a batch of images and masks."""
    import torch
    if torch.rand(()) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(()) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, ()))
    return torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))


def load_dataset(path, max_counts, val_fraction, seed):
    """Image-mask .npz -> (images, X, Y, train_idx, val_idx) with a fixed, seeded split."""
    import torch
    d = np.load(path)
    images = d["images"]
    X = torch.from_numpy(to_gray(images, max_counts))[:, None]          # (N, 1, H, W) float32
    Y = torch.from_numpy(d["masks"].astype(np.float32))[:, None]        # (N, 1, H, W) {0, 1}
    perm = np.random.default_rng(seed).permutation(len(X))
    n_val = int(round(val_fraction * len(X)))
    return images, X, Y, np.sort(perm[n_val:]), np.sort(perm[:n_val])
