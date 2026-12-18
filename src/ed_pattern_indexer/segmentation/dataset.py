"""Step 1a: simulated image-mask pairs for training the segmentation models
(command `edpi simulate-dataset`). Needs numpy and scipy; gemmi only for a full structure.

image : simulated pattern at a random orientation with realism switched on (diffuse background,
        Poisson noise, detector cross, shifted beam centre), in detector counts.
mask  : binary, from the clean pattern at the same orientation and beam centre. Foreground =
        Bragg spots and the direct beam, where the clean signal is at least `mask_snr` x the
        expected Poisson noise of the background (and at least `mask_min_counts`).

    edpi simulate-dataset --cif structure.cif --out-dir sim/ -n 256          # with structure factors
    edpi simulate-dataset --cell 11.429 6.597 11.395 90 95.75 90 --out-dir sim/   # unit cell only
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..simulation import Crystal, analytic_background, render, simulate_spots


@dataclass
class DatasetConfig:
    """Per-sample random ranges (uniform unless noted) and the mask definition."""
    shape: tuple = (512, 512)
    pix: float = 0.00583                 # Å⁻¹ per pixel
    thickness_A: tuple = (100.0, 600.0)  # crystal thickness, Å
    peak_counts: tuple = (300.0, 1500.0) # peak height of the strongest spot (log-uniform)
    spot_sigma: tuple = (2.2, 4.4)       # spot width, px
    bg_scale: tuple = (0.5, 2.0)         # multiplier on the diffuse background (log-uniform)
    beam_counts: tuple = (2e4, 8e4)      # direct-beam peak height (log-uniform)
    beam_sigma: tuple = (3.0, 4.5)       # direct-beam width, px
    center_sigma: float = 50.0           # Gaussian std of the beam-centre offset, px
    mask_snr: float = 3.0                # clean signal must exceed mask_snr * sqrt(background)
    mask_min_counts: float = 5.0         # ... and this absolute floor


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def make_pair(crystal, i, seed=0, cfg: DatasetConfig | None = None):
    """Sample i -> (image float32 counts, mask uint8 {0,1}, R 3x3, params dict).
    Depends only on (seed, i), so a larger dataset extends a smaller one."""
    cfg = cfg or DatasetConfig()
    rng = np.random.default_rng([seed, i])
    q = rng.normal(size=4)
    R = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()          # uniform on SO(3)
    p = dict(
        thickness=rng.uniform(*cfg.thickness_A),
        peak_counts=_loguniform(rng, *cfg.peak_counts),
        spot_sigma=rng.uniform(*cfg.spot_sigma),
        bg_scale=_loguniform(rng, *cfg.bg_scale),
        beam_counts=_loguniform(rng, *cfg.beam_counts),
        beam_sigma=rng.uniform(*cfg.beam_sigma),
    )
    center = (np.array(cfg.shape[::-1]) - 1) / 2 + rng.normal(0, cfg.center_sigma, 2)   # (x, y)
    p["center_x"], p["center_y"] = center

    spots = simulate_spots(crystal, R, thickness_A=p["thickness"])
    common = dict(shape=cfg.shape, pix=cfg.pix, center=tuple(center), spot_sigma_px=p["spot_sigma"],
                  peak_counts=p["peak_counts"], direct_beam=True,
                  beam_counts=p["beam_counts"], beam_sigma_px=p["beam_sigma"])
    bg = lambda r: p["bg_scale"] * analytic_background(r)

    image = render(spots, background=bg, poisson=True, detector_cross=True,
                   seed=int(rng.integers(2**31)), **common)
    clean = render(spots, **common)                                    # same geometry, no bg / noise

    yy, xx = np.indices(cfg.shape)
    bg_map = bg(np.hypot(xx - center[0], yy - center[1]))
    mask = (clean >= np.maximum(cfg.mask_min_counts, cfg.mask_snr * np.sqrt(bg_map))).astype(np.uint8)
    return image, mask, R, p


def generate_dataset(crystal, n, seed=0, cfg: DatasetConfig | None = None, progress=None):
    """n image-mask pairs -> dict of arrays (images, masks, rotations, centers, per-sample parameters)."""
    cfg = cfg or DatasetConfig()
    images = np.empty((n, *cfg.shape), np.float32)
    masks = np.empty((n, *cfg.shape), np.uint8)
    rotations = np.empty((n, 3, 3))
    params = []
    for i in range(n):
        images[i], masks[i], rotations[i], p = make_pair(crystal, i, seed, cfg)
        params.append(p)
        if progress:
            progress(i + 1, n)
    params = {k: np.array([p[k] for p in params], np.float32) for k in params[0]}
    centers = np.stack([params.pop("center_x"), params.pop("center_y")], axis=1)
    return dict(images=images, masks=masks, rotations=rotations, centers=centers, seed=seed,
                pix_size=cfg.pix, mask_snr=cfg.mask_snr, mask_min_counts=cfg.mask_min_counts, **params)


def parse_args(argv=None):
    d = DatasetConfig()
    p = argparse.ArgumentParser(prog="edpi simulate-dataset", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--cif", help="CIF file; full structure unless --cell-only (needs the `sim` extra)")
    g.add_argument("--cell", type=float, nargs=6, metavar=("A", "B", "C", "ALPHA", "BETA", "GAMMA"),
                   help="unit cell in Å and degrees: lattice-only simulation, every lattice point "
                        "is a reflection of unit strength")
    p.add_argument("--cell-only", action="store_true", help="with --cif: read only the six _cell_* tags")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default="seg", help="file name prefix: <name>_N<n>_seed<seed>.npz")
    p.add_argument("-n", "--n-samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shape", type=int, nargs=2, default=list(d.shape), metavar=("H", "W"))
    p.add_argument("--pix-size", type=float, default=d.pix, help=f"Å⁻¹ per pixel (default {d.pix})")
    for name, val in (("thickness", d.thickness_A), ("peak-counts", d.peak_counts), ("spot-sigma", d.spot_sigma),
                      ("bg-scale", d.bg_scale), ("beam-counts", d.beam_counts), ("beam-sigma", d.beam_sigma)):
        p.add_argument(f"--{name}", type=float, nargs=2, default=list(val), metavar=("MIN", "MAX"),
                       help=f"random range per sample (default {val[0]:g} {val[1]:g})")
    p.add_argument("--center-sigma", type=float, default=d.center_sigma,
                   help=f"std of the beam-centre offset in px (default {d.center_sigma:g})")
    p.add_argument("--mask-snr", type=float, default=d.mask_snr)
    p.add_argument("--mask-min-counts", type=float, default=d.mask_min_counts)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.cell:
        crystal = Crystal.from_cell(*a.cell)
    elif a.cell_only:
        crystal = Crystal.from_cif(a.cif, cell_only=True)
    else:
        from .._extras import require
        require("gemmi")
        crystal = Crystal.from_cif(a.cif)
    cfg = DatasetConfig(shape=tuple(a.shape), pix=a.pix_size, thickness_A=tuple(a.thickness),
                        peak_counts=tuple(a.peak_counts), spot_sigma=tuple(a.spot_sigma),
                        bg_scale=tuple(a.bg_scale), beam_counts=tuple(a.beam_counts),
                        beam_sigma=tuple(a.beam_sigma), center_sigma=a.center_sigma,
                        mask_snr=a.mask_snr, mask_min_counts=a.mask_min_counts)
    mode = "unit cell only" if crystal.cell_only else f"full structure ({crystal.spacegroup})"
    print(f"crystal   {np.round(crystal.cell, 3).tolist()} | {mode}")
    t0 = time.time()

    def progress(i, n):
        if i % 64 == 0 or i == n:
            print(f"  {i}/{n}  ({time.time() - t0:.0f} s)", flush=True)
    data = generate_dataset(crystal, a.n_samples, a.seed, cfg, progress)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.name}_N{a.n_samples}_seed{a.seed}.npz"
    np.savez_compressed(out, cell=np.array(crystal.cell), cell_only=crystal.cell_only, **data)
    print(f"pairs     {a.n_samples} | foreground fraction {data['masks'].mean():.3%}")
    print(f"wrote     {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
