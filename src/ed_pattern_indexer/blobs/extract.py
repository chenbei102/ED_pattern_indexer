"""Step 2: apply a trained segmentation model to raw frames and turn masks into blobs.

Command `edpi extract`. Per blob: mask centroid (x, y), summed raw counts, and intensity with the
local background removed (median of a ring around the blob x blob area). The direct beam is kept
and flagged. Per frame the result is (n_blobs, [(x, y, intensity, intensity_net), ...]).

    edpi extract --raw-dir raw/ --checkpoint unet_e80_best.pt --out-dir blobs/ --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)      # 8-connectivity


def find_beam(image, box=7):
    """Direct-beam position (x, y): brightest pixel of the box-smoothed frame."""
    sm = ndimage.uniform_filter(np.asarray(image, dtype=np.float32), size=box, mode="nearest")
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    return int(cx), int(cy)


def extract_blobs(image, mask, min_area=4, bg_gap=2, bg_width=3):
    """Blobs of a binary mask, measured on the raw image.

    Returns (blobs, beam_index, kept_mask). `blobs` is a list of dicts with x, y (mask centroid, px;
    x = column, y = row), intensity (raw sum over the mask), intensity_net (local background
    removed), area, background (counts per pixel) and x_weighted, y_weighted (intensity-weighted
    centroid, more precise than the mask centroid), sorted by intensity, strongest first.
    `beam_index` is the position in that list of the blob containing the direct beam, or None.
    `kept_mask` is the mask without the blobs dropped by `min_area`.

    The background ring starts `bg_gap` pixels outside the blob and is `bg_width` pixels wide.
    """
    image = np.asarray(image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(mask, structure=EIGHT)
    pad = bg_gap + bg_width
    bx, by = find_beam(image)
    beam_label = labels[by, bx]
    blobs, kept = [], np.zeros_like(mask)
    for lab, sl in enumerate(ndimage.find_objects(labels), start=1):
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, mask.shape[0])
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, mask.shape[1])
        blob = labels[y0:y1, x0:x1] == lab
        area = int(blob.sum())
        if area < min_area:
            continue
        sub = image[y0:y1, x0:x1]
        ys, xs = np.nonzero(blob)
        raw = float(sub[blob].sum())
        ring = ndimage.binary_dilation(blob, EIGHT, iterations=pad) \
            & ~ndimage.binary_dilation(blob, EIGHT, iterations=bg_gap) & ~mask[y0:y1, x0:x1]
        bg = float(np.median(sub[ring])) if ring.sum() >= 5 else float("nan")
        kept[y0:y1, x0:x1] |= blob
        w = np.clip(sub[blob] - (bg if bg == bg else 0.0), 0, None)     # background-subtracted weights
        xw, yw = ((xs * w).sum() / w.sum(), (ys * w).sum() / w.sum()) if w.sum() > 0 else (xs.mean(), ys.mean())
        blobs.append(dict(x=float(xs.mean() + x0), y=float(ys.mean() + y0), intensity=raw,
                          intensity_net=raw - area * bg, area=area, background=bg,
                          x_weighted=float(xw + x0), y_weighted=float(yw + y0), is_beam=bool(lab == beam_label)))
    blobs.sort(key=lambda b: -b["intensity"])
    beam_index = next((i for i, b in enumerate(blobs) if b["is_beam"]), None)
    return blobs, beam_index, kept


def frame_files(raw_dir):
    """TIFF frames of a folder, sorted by name; frame name = file name up to the first dot."""
    files = sorted(Path(raw_dir).glob("*.tif*"))
    return files, [p.name.split(".")[0] for p in files]


def extract_frames(files, model, device, max_counts=1e5, threshold=0.5, min_area=4, bg_gap=2, bg_width=3,
                   chunk=32, progress=None):
    """Run the model over the frames. Returns (results, details, masks):
    results[i] = (n_blobs, [(x, y, intensity, intensity_net), ...]), details[i] = full blob records and
    beam index, masks = bool array (n_frames, H, W) of the kept blobs. Needs torch and Pillow."""
    import torch
    from PIL import Image
    from ..segmentation.data import to_gray
    from ..segmentation.train import predict

    amp = device.type == "cuda"
    results, details, masks = [], [], None
    for c in range(0, len(files), chunk):
        raw = np.stack([np.asarray(Image.open(p), dtype=np.float32) for p in files[c:c + chunk]])
        if masks is None:
            masks = np.zeros((len(files), *raw.shape[1:]), dtype=bool)
        prob = predict(model, torch.from_numpy(to_gray(raw, max_counts))[:, None], device, amp)[:, 0].numpy()
        for k, (im, pr) in enumerate(zip(raw, prob)):
            blobs, beam_index, kept = extract_blobs(im, pr > threshold, min_area, bg_gap, bg_width)
            masks[c + k] = kept
            details.append(dict(blobs=blobs, beam_index=beam_index))
            results.append((len(blobs), [(round(b["x"], 2), round(b["y"], 2), round(b["intensity"], 1),
                                          round(b["intensity_net"], 1)) for b in blobs]))
        if progress:
            progress(min(c + chunk, len(files)), len(files))
    return results, details, masks


def _num(v):            # NaN (no background ring available) -> null in JSON
    return None if v != v else v


def save_blobs(out_dir, tag, names, results, details, masks=None, meta=None):
    """Write blobs_<tag>.json (per frame), blobs_<tag>.csv (one row per blob) and, if given,
    masks_<tag>.npz. Returns the list of written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, csv_path, mask_path = (out_dir / f"blobs_{tag}.json", out_dir / f"blobs_{tag}.csv",
                                      out_dir / f"masks_{tag}.npz")
    payload = dict(
        meta=dict(meta or {}, n_frames=len(names), blob_fields=["x", "y", "intensity", "intensity_net"],
                  note="x = column, y = row (px, 0-based); blobs sorted by intensity, strongest first"),
        frames={name: dict(n_blobs=res[0], blobs=[[_num(v) for v in t] for t in res[1]],
                           beam_index=det["beam_index"]) for name, res, det in zip(names, results, details)})
    json_path.write_text(json.dumps(payload))
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "blob", "x", "y", "intensity", "intensity_net", "area", "background",
                    "x_weighted", "y_weighted", "is_beam"])
        for name, det in zip(names, details):
            for i, b in enumerate(det["blobs"]):
                w.writerow([name, i, f"{b['x']:.2f}", f"{b['y']:.2f}", f"{b['intensity']:.1f}",
                            f"{b['intensity_net']:.1f}", b["area"], f"{b['background']:.2f}",
                            f"{b['x_weighted']:.2f}", f"{b['y_weighted']:.2f}", int(b["is_beam"])])
    written = [json_path, csv_path]
    if masks is not None:
        np.savez_compressed(mask_path, masks=masks, names=np.array(names))
        written.append(mask_path)
    return written


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="edpi extract", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True, help="folder with the raw TIFF frames")
    p.add_argument("--checkpoint", required=True, help="trained model (*_best.pt from the training commands)")
    p.add_argument("--out-dir", required=True, help="output folder")
    p.add_argument("--tag", default=None, help="output name blobs_<tag>.*; default: unet or resnet50")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index; -1 = CPU (default 0)")
    p.add_argument("--threshold", type=float, default=None,
                   help="mask threshold on the predicted probability (default: value stored in the checkpoint)")
    p.add_argument("--min-area", type=int, default=4, help="drop blobs smaller than this many pixels (default 4)")
    p.add_argument("--bg-gap", type=int, default=2, help="background ring starts this many px outside the blob")
    p.add_argument("--bg-width", type=int, default=3, help="width of the background ring in px")
    p.add_argument("--limit", type=int, default=None, help="only the first N frames (testing)")
    p.add_argument("--no-masks", action="store_true", help="do not save the masks (.npz)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    from .._extras import require
    require("torch", "PIL")
    from ..segmentation.models import load_model, n_params, select_device

    files, names = frame_files(a.raw_dir)
    if not files:
        sys.exit(f"error: no TIFF frames in {a.raw_dir}")
    if a.limit:
        files, names = files[: a.limit], names[: a.limit]
    device = select_device(a.gpu)
    model, kind, ckpt = load_model(a.checkpoint, device)
    cfg = ckpt["config"]
    max_counts = cfg.get("max_counts", 1e5)
    threshold = a.threshold if a.threshold is not None else cfg.get("threshold", 0.5)
    print(f"model     {kind}: {a.checkpoint} (epoch {ckpt.get('epoch')}, {n_params(model):.2f} M parameters) on {device}")
    print(f"frames    {len(files)} in {a.raw_dir} | threshold {threshold} | min area {a.min_area} px")

    t0 = time.time()

    def progress(i, n):
        if i % 160 == 0 or i == n:
            print(f"  {i}/{n} frames  {time.time() - t0:.0f} s", flush=True)
    results, details, masks = extract_frames(files, model, device, max_counts, threshold, a.min_area,
                                             a.bg_gap, a.bg_width, progress=progress)
    meta = dict(model=kind, checkpoint=str(a.checkpoint), threshold=threshold, min_area=a.min_area,
                bg_gap=a.bg_gap, bg_width=a.bg_width, max_counts=max_counts)
    written = save_blobs(a.out_dir, a.tag or kind, names, results, details, None if a.no_masks else masks, meta)
    n = sum(r[0] for r in results)
    no_beam = sum(d["beam_index"] is None for d in details)
    print(f"blobs     {n} in {len(names)} frames | frames where no blob contains the beam: {no_beam}")
    for p in written:
        print(f"wrote     {p}")


if __name__ == "__main__":
    main()
