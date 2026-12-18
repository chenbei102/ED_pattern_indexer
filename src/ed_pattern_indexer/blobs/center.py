"""Step 3: centre blob coordinates on the direct beam (command `edpi center`).

For every frame the blob flagged as the direct beam becomes the origin; positions become offsets
(dx, dy) in pixels and the blobs are sorted by their distance r from the beam (the beam itself is
entry 0 with r = 0). Frames without a flagged beam cannot be centred; they get an empty
placeholder entry ("skipped": true), so the output has one entry per input frame, in input order.

    edpi center blobs/blobs_resnet50.json --pix-size 0.00583
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CENTERED_FIELDS = ["dx", "dy", "r", "intensity", "intensity_net"]


def center_frame(entry):
    """Blob list of one frame -> (beam_xy, [(dx, dy, r, intensity, intensity_net), ...]) sorted by r.

    Returns None if the frame has no flagged beam.
    """
    if entry["beam_index"] is None:
        return None
    bx, by = entry["blobs"][entry["beam_index"]][:2]
    out = [(round(x - bx, 2), round(y - by, 2), round(float(np.hypot(x - bx, y - by)), 2), inten, net)
           for x, y, inten, net in entry["blobs"]]
    out.sort(key=lambda t: t[2])
    return (bx, by), out


def center_blobs(data, pix_size, source=""):
    """Blob file content ({"meta", "frames"} from `edpi extract`) -> centred payload (same layout,
    blob fields dx, dy, r, intensity, intensity_net). `pix_size` in Å⁻¹ per pixel is stored in the
    meta block for the indexing step."""
    meta, frames = data["meta"], data["frames"]
    if meta.get("blob_fields") != ["x", "y", "intensity", "intensity_net"]:
        raise ValueError(f"not a blob file from the extraction step (blob_fields = {meta.get('blob_fields')})")
    out, skipped = {}, []
    for name, src in frames.items():                       # every input frame, in input order
        res = center_frame(src)
        if res is None:                                    # placeholder: keeps one entry per frame
            skipped.append(name)
            out[name] = dict(n_blobs=0, beam_xy=None, blobs=[], skipped=True, n_blobs_uncentered=src["n_blobs"])
        else:
            beam, lst = res
            out[name] = dict(n_blobs=len(lst), beam_xy=list(beam), blobs=[list(t) for t in lst], skipped=False)
    return dict(
        meta=dict(source=source, source_meta=meta, pix_size=pix_size, blob_fields=CENTERED_FIELDS,
                  note="dx, dy = offset from the direct beam in px (dx = columns, dy = rows, down positive); "
                       "r = distance in px; blobs sorted by r, entry 0 is the beam; multiply by pix_size for 1/Å",
                  placeholders="one entry per input frame, in input order; frames without a flagged beam have "
                               "skipped = true, n_blobs = 0, blobs = [], beam_xy = null, and "
                               "n_blobs_uncentered = number of blobs in the source file",
                  skipped_frames=skipped),
        frames=out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="edpi center", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("blobs", help="blob JSON from `edpi extract` (blobs_<tag>.json)")
    p.add_argument("--pix-size", type=float, required=True, help="detector calibration in Å⁻¹ per pixel")
    p.add_argument("--out", default=None, help="output file (default: <input>_centered.json next to the input)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    src = Path(a.blobs)
    payload = center_blobs(json.loads(src.read_text()), a.pix_size, source=src.name)
    out = Path(a.out) if a.out else src.with_name(src.stem + "_centered.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    skipped = payload["meta"]["skipped_frames"]
    n = sum(f["n_blobs"] for f in payload["frames"].values())
    print(f"centred   {len(payload['frames']) - len(skipped)} of {len(payload['frames'])} frames, {n} blobs")
    for name in skipped:
        print(f"  skipped (no flagged beam): {name}")
    print(f"wrote     {out}")


if __name__ == "__main__":
    main()
