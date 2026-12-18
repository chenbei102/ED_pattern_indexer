"""Read centred blob lists, write indexing results (JSON + CSV)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RESULT_FIELDS = ["h", "k", "l", "intensity_net", "intensity", "dx", "dy", "resid_px", "lattice"]


def load_blobs(path):
    """Centred blob JSON (from `edpi center`) -> (meta, frames)."""
    with open(path) as fh:
        d = json.load(fh)
    fields = d["meta"].get("blob_fields")
    if fields != ["dx", "dy", "r", "intensity", "intensity_net"]:
        raise ValueError(f"{path}: not a centred blob file (blob_fields = {fields})")
    return d["meta"], d["frames"]


def frame_spots(entry):
    """Spots of one frame without the direct beam: (n, 5) dx, dy, r, intensity, intensity_net.
    Returns None for frames that were not centred."""
    if entry.get("skipped") or entry.get("beam_xy") is None:
        return None
    b = np.asarray(entry["blobs"], float).reshape(-1, 5)
    return b[b[:, 2] > 0]            # the beam is the entry with r = 0


def write_results(out_json, meta, results):
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump({"meta": meta, "frames": results}, fh)
    out_csv = out_json.with_suffix(".csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame"] + RESULT_FIELDS + ["ambiguous"])
        for name, e in results.items():
            if e["status"] != "indexed":
                continue
            for row in e["reflections"]:
                w.writerow([name] + row + [int(e["lattices"][row[8]]["ambiguous"])])
    return out_json, out_csv


def load_results(path):
    with open(path) as fh:
        d = json.load(fh)
    return d["meta"], d["frames"]
