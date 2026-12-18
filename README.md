# ED_pattern_indexer

Index serial electron-diffraction (ED) frames using only the six unit-cell parameters—no atomic positions, structure factors, space group, or systematic absences required. This package covers the full workflow, from training a spot-segmentation model to outputting a list of `(h, k, l)` indices and intensities per frame.
This repository was created for "Microscopy Hackathon 3."

## Prerequisites

Before running the steps below, download the required data and model checkpoints:

1. **Dataset:** Download from [OneDrive](https://onedrive.live.com/?id=%2Fpersonal%2Fba639cd8e887b925%2FDocuments%2FDocuments%2FHackathon%202026%20%2DNM%2DData&listurl=%2Fpersonal%2Fba639cd8e887b925%2FDocuments&ithint=folder&e=ihzXDK&migratedtospo=true&redeem=aHR0cHM6Ly8xZHJ2Lm1zL2YvYy9iYTYzOWNkOGU4ODdiOTI1L0lnQ2NEVGEyWTBSRFJwbWZQZmZZSTlfSkFYY25EZHJSalVtcEwwTndWekFpdjBFP2U9aWh6WERL&ga=1) and extract the `AspirinData` folder into `data/`.
2. **Trained checkpoints:** Download from [Google Drive](https://drive.google.com/drive/folders/1OmJKn8mtcURzW-3dj41pDt3RLG1ZKOjf?usp=drive_link) and save the files under `trained_models/`.

## Workflow

| Step | Command | Needs |
|---|---|---|
| 1. Simulate a training set, train a segmentation model | `edpi simulate-dataset`, `edpi train-unet`, `edpi train-deeplab` | `seg` extra (`sim` for a full structure) |
| 2. Segment raw frames, turn masks into spots (blobs) | `edpi extract` | `seg` extra |
| 3. Centre the spots on the direct beam | `edpi center` | core |
| 4. Index the frames | `edpi index` | core |

A plain install depends on numpy and scipy only, which is enough for steps 3 and 4 and for
unit-cell-only simulation. PyTorch, gemmi and matplotlib are optional extras and are imported
only by the functions that need them.

## Install

From this folder (Python 3.10 or newer):

```bash
pip install .                 # core: centring + indexing
pip install ".[seg]"          # + torch, torchvision, pillow: training and spot extraction
pip install ".[all]"          # everything, including what the notebooks need
```

or with uv:

```bash
uv pip install .              # same extras syntax: uv pip install ".[seg]"
```

| Extra | Adds | For |
|---|---|---|
| `seg` | torch, torchvision, pillow | `train-unet`, `train-deeplab`, `extract` |
| `sim` | gemmi | simulation with atoms and structure factors (`--cif` without `--cell-only`) |
| `plot` | matplotlib, pillow | `--save-figures` of the training commands |
| `notebooks` | jupyter, ipykernel, matplotlib, pillow | the example notebooks |
| `all` | all of the above except `test` | |

Install the PyTorch build that matches your GPU first if the default one from PyPI does not.
A command that needs a missing extra stops with a one-line message naming the extra.

## The four steps

Paths are examples. Every command has `--help`.

```bash
# 1. training data and model
edpi simulate-dataset --cif structure.cif --out-dir sim/ -n 256
edpi train-unet    --data sim/seg_N256_seed0.npz --out-dir runs/unet --epochs 80 --gpu 0
edpi train-deeplab --data sim/seg_N256_seed0.npz --out-dir runs/r50  --epochs 80 --gpu 0

# 2. raw frames -> blobs (position, intensity, background-subtracted intensity)
edpi extract --raw-dir raw/ --checkpoint runs/r50/deeplabv3_r50_best.pt --out-dir blobs/ --gpu 0

# 3. centre on the direct beam
edpi center blobs/blobs_resnet50.json --pix-size 0.00583

# 4. index from the unit cell
edpi index --blobs blobs/blobs_resnet50_centered.json \
           --cell 11.429 6.597 11.395 90 95.75 90 --workers 8 --out-dir indexing/
edpi index --blobs blobs/blobs_resnet50_centered.json --cell ... --scale-search   # retry unindexed frames at their own scale
edpi index --blobs blobs/blobs_resnet50_centered.json --cell ... --scramble 0     # false-positive control
```

The dataset is written as `<name>_N<n>_seed<seed>.npz` (`--name`, default `seg`) and the best
checkpoint as `<run-name>_best.pt` (`--run-name`, defaults `unet` and `deeplabv3_r50`).

`edpi index` writes `indexed_<tag>.json` and `.csv`. Each frame has a `status` (`indexed`,
`unindexed`, `skipped_not_centred`, `skipped_few_spots`), up to three `lattices` (orientation
matrix, rms residual, `ambiguous` flag) and `reflections` as rows of
`h, k, l, intensity_net, intensity, dx, dy, resid_px, lattice`. Frames that were not centred or
have fewer than `--min-spots` (default 4) spots are skipped but keep their entry, so the output
stays one-to-one with the input frames.

## Python

```python
from ed_pattern_indexer import UnitCell, Indexer, load_blobs, frame_spots
from ed_pattern_indexer.indexing.run import make_config

cell = UnitCell(11.429, 6.597, 11.395, 90.0, 95.75, 90.0)
indexer = Indexer(cell, make_config(voltage_kv=200.0, pix_size=0.00583))

meta, frames = load_blobs("blobs/blobs_resnet50_centered.json")
spots = frame_spots(frames["some_frame"])          # (n, 5): dx, dy, r, intensity, intensity_net
for sol in indexer.index_multi(spots[:, :2], intensity=spots[:, 4]):
    if sol.accepted:
        print(sol.n_matched, sol.rms_px, sol.ambiguous)
        print(sol.hkl)                              # Miller indices of spots[sol.obs]
```

Other entry points: `ed_pattern_indexer.blobs` (`extract_blobs`, `find_beam`, `center_frame`,
`center_blobs`), `ed_pattern_indexer.simulation` (`Crystal.from_cell`, `Crystal.from_cif`,
`simulate_spots`, `render`), `ed_pattern_indexer.segmentation` (`models`, `data`, `train`,
`dataset`).

## Notebooks

`notebooks/` holds the six workflow notebooks (dataset generation, U-Net training, DeepLabV3
training, blob extraction, centring, indexing) with figures and checks. They are examples and are
not installed with the package. Set `DATA_DIR` and the checkpoint paths in the first code cell.

## What to keep in mind

- **Similar cell axes are flagged** When two axes are nearly equal (aspirin:
  a = 11.429 Å, c = 11.395 Å) a pattern often fits two index assignments equally well. Such
  lattices carry `ambiguous: true` and the alternative mapping in `alt`; the reported indices are
  one of the two choices, not a decision between them.
- **The acceptance threshold is calibrated against a scrambled control** (`--scramble`), which
  measures random matches only. It is a lower bound on the error rate, not the error rate.
- **Frames recovered by `--scale-search` are less reliable** than the rest (`frame_scale` ≠ 1 marks
  them); on the aspirin data roughly a quarter of them looked wrong in a check against absences.
- **Unit-cell-only training sets are much denser** than full-structure ones because every lattice
  point is a reflection (about 17 % foreground against 1 % in a small test). A model trained on
  them has not been evaluated on real frames.
- The accelerating voltage defaults to 200 kV and the precession angle to 1°; set `--voltage` and
  `--precession-deg` for other data. Raw frames are read as TIFF and sorted by file name.
