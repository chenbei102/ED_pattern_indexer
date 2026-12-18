"""Index a whole dataset of frames; global scale estimate; scrambled control."""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from .cell import UnitCell
from .geometry import electron_wavelength
from .indexer import Indexer, IndexerConfig
from .io import frame_spots

_IDX = None


def _init(cell, cfg):
    global _IDX
    _IDX = Indexer(cell, cfg)


def _one(args):
    name, spots, min_spots = args
    return name, _entry(_IDX, spots, min_spots)


def _entry(indexer, spots, min_spots):
    e = {"status": None, "n_spots": 0, "n_indexed": 0, "n_lattices": 0, "lattices": [], "reflections": []}
    if spots is None:
        e["status"] = "skipped_not_centred"
        return e
    e["n_spots"] = int(len(spots))
    if len(spots) < min_spots:
        e["status"] = "skipped_few_spots"
        return e
    sols = indexer.index_multi(spots[:, :2], intensity=spots[:, 4])
    factor = 1.0
    if (not sols or not sols[0].accepted) and indexer.cfg.scale_search:
        found, factor = indexer.index_scaled(spots[:, :2], intensity=spots[:, 4])
        if found:
            sols = found
    if not sols or not sols[0].accepted:
        e["status"] = "unindexed"
        if sols:
            e["best_rejected"] = {"n_matched": sols[0].n_matched, "rms_px": round(sols[0].rms_px, 3),
                                  "needed": indexer.threshold(len(spots))}
        return e
    e["status"] = "indexed"
    e["frame_scale"] = round(factor, 5)      # extra factor on the pixel size found for this frame
    for k, sol in enumerate(sols):
        lat = {"n_indexed": sol.n_matched, "rms_px": round(sol.rms_px, 3), "ambiguous": bool(sol.ambiguous),
               "orientation": np.round(sol.R, 6).tolist(),
               "center_shift_px": np.round(sol.shift_px, 3).tolist(), "n_predicted": sol.n_predicted}
        if sol.ambiguous:
            lat["alt"] = sol.alt
        e["lattices"].append(lat)
        order = np.lexsort((sol.hkl[:, 2], sol.hkl[:, 1], sol.hkl[:, 0]))
        for i in order:
            s = spots[sol.obs[i]]
            h, kk, l = (int(v) for v in sol.hkl[i])
            e["reflections"].append([h, kk, l, round(float(s[4]), 1), round(float(s[3]), 1),
                                     round(float(s[0]), 2), round(float(s[1]), 2),
                                     round(float(sol.resid_px[i]), 3), k])
    e["n_lattices"] = len(sols)
    e["n_indexed"] = len(e["reflections"])
    return e


def index_dataset(frames, cell: UnitCell, cfg: IndexerConfig, min_spots=4, workers=1, progress=None):
    """frames: {name: blob entry} from load_blobs. Returns {name: result entry}, same order."""
    jobs = [(name, frame_spots(e), min_spots) for name, e in frames.items()]
    out = {}
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(cell, cfg)) as pool:
            for i, (name, e) in enumerate(pool.imap(_one, jobs, chunksize=4)):
                out[name] = e
                if progress:
                    progress(i + 1, len(jobs))
    else:
        indexer = Indexer(cell, cfg)
        for i, (name, spots, ms) in enumerate(jobs):
            out[name] = _entry(indexer, spots, ms)
            if progress:
                progress(i + 1, len(jobs))
    return out


def estimate_scale(results, cell: UnitCell, pix_nominal: float, min_indexed=12):
    """Dataset-wide scale and linear distortion from indexed frames.

    Compares observed positions d (px, beam-centre shift applied) with the positions p
    predicted from the cell and each frame's orientation (px at the nominal calibration):
    scale = least-squares s in p = s d;  distortion = 2x2 matrix A in p = A d."""
    B = cell.reciprocal_basis()
    D, P = [], []
    for e in results.values():
        if e["status"] != "indexed" or e.get("frame_scale", 1.0) != 1.0:
            continue
        r = np.asarray(e["reflections"], float)
        for k, lat in enumerate(e["lattices"]):
            m = r[:, 8] == k
            if m.sum() < min_indexed:
                continue
            R = np.asarray(lat["orientation"])
            P.append(((r[m, :3] @ B) @ R.T)[:, :2] / pix_nominal)
            D.append(r[m, 5:7] - np.asarray(lat["center_shift_px"]))
    if not D:
        return None
    Dc, Pc = np.concatenate(D), np.concatenate(P)
    scale = float((Dc * Pc).sum() / (Dc * Dc).sum())
    A = np.linalg.lstsq(Dc, Pc, rcond=None)[0].T
    sv = np.linalg.svd(A, compute_uv=False)
    return {"scale": scale, "n_lattices": len(D), "n_reflections": int(len(Dc)), "matrix": A.tolist(),
            "principal_scales": [float(sv[0]), float(sv[1])],
            "ellipticity": float(sv[0] / sv[1])}


def scramble_frames(frames, seed=0):
    """Control data: every spot keeps its radius and intensity but gets an independent
    random azimuth, which destroys the lattice. Frames indexed from this are false positives."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, e in frames.items():
        e2 = dict(e)
        if not e.get("skipped") and e.get("blobs"):
            b = np.asarray(e["blobs"], float).reshape(-1, 5).copy()
            phi = rng.uniform(0, 2 * np.pi, len(b))
            b[:, 0], b[:, 1] = b[:, 2] * np.cos(phi), b[:, 2] * np.sin(phi)
            e2["blobs"] = b.tolist()
        out[name] = e2
    return out


def make_config(voltage_kv=200.0, pix_size=0.00583, scale=1.0, **kw) -> IndexerConfig:
    return IndexerConfig(wavelength=electron_wavelength(voltage_kv), pix_size=pix_size * scale, **kw)
