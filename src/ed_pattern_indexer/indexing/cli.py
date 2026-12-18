"""Index all diffraction frames from the unit-cell parameters alone (command `edpi index`).

Reads the centred blob lists (`edpi center`), finds each frame's crystal orientation and
writes, per frame, the Miller indices (h, k, l) of the spots with their intensities.
No atomic positions and no space-group information are used.

    edpi index --blobs blobs_resnet50_centered.json --cell 11.429 6.597 11.395 90 95.75 90 --workers 8
    edpi index --blobs blobs_resnet50_centered.json --cif cell.cif --scale-search
    edpi index --blobs blobs_resnet50_centered.json --cif cell.cif --scramble 0     # false-positive control
"""
import argparse
import sys
import time
from pathlib import Path

from . import (UnitCell, cell_from_cif, load_blobs, write_results, index_dataset,
               estimate_scale, scramble_frames, RESULT_FIELDS)
from .run import make_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="edpi index", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blobs", required=True, help="centred blob JSON (from `edpi center`)")
    p.add_argument("--raw-dir", default="",
                   help="raw frames; if given, checks that frames and blob lists correspond one-to-one")
    p.add_argument("--out-dir", default=None, help="output directory (default: directory of --blobs)")
    p.add_argument("--run-name", default=None, help="output file stem (default: indexed_<blob file tag>)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--cell", type=float, nargs=6, metavar=("A", "B", "C", "ALPHA", "BETA", "GAMMA"),
                   help="unit cell in Å and degrees")
    g.add_argument("--cif", default=None, help="read only the six _cell_* tags from this CIF")
    p.add_argument("--voltage", type=float, default=200.0, help="accelerating voltage in kV (default 200)")
    p.add_argument("--pix-size", type=float, default=None, help="Å⁻¹ per pixel (default: from the blob file)")
    p.add_argument("--scale", type=float, default=None,
                   help="fixed factor on the pixel size (disables the scale refinement)")
    p.add_argument("--no-refine-scale", action="store_true", help="single pass at scale 1")
    p.add_argument("--precession-deg", type=float, default=1.0)
    p.add_argument("--thickness", type=float, default=200.0, help="Å; excitation tolerance is 1/thickness")
    p.add_argument("--min-spots", type=int, default=4, help="spots per frame, direct beam not counted")
    p.add_argument("--tol-px", type=float, default=1.5, help="match tolerance in pixels")
    p.add_argument("--accept", type=float, nargs=2, default=[1.0, 2.2], metavar=("A", "B"),
                   help="a lattice is accepted if it indexes >= A + B*ln(n_spots) spots (default 1 2.2, "
                        "just above what scrambled spot lists reach; check with --scramble)")
    p.add_argument("--min-fraction", type=float, default=0.0,
                   help="additionally require this fraction of the spots to be indexed (default 0)")
    p.add_argument("--max-lattices", type=int, default=3, help="crystals indexed per frame")
    p.add_argument("--base", choices=["nearest", "brightest", "mixed"], default="nearest",
                   help="spots used to propose orientations: nearest to the beam (default), the brightest, "
                        "or half of each")
    p.add_argument("--weighted", action="store_true",
                   help="weight spots by brightness (rank) when ranking orientations")
    p.add_argument("--scale-search", action="store_true",
                   help="frames that find no lattice at the common calibration are searched again with "
                        "the pixel size varied per frame")
    p.add_argument("--scale-range", type=float, default=0.07, help="half-width of that search (default 0.07)")
    p.add_argument("--scale-step", type=float, default=0.01)
    p.add_argument("--scale-penalty", type=float, default=3.0,
                   help="extra indexed spots required for a lattice found by the scale search")
    p.add_argument("--no-refine-center", action="store_true", help="do not refine the beam centre")
    p.add_argument("--g-max", type=float, default=None, help="Å⁻¹; default: from the spots of each frame")
    p.add_argument("--limit", type=int, default=None, help="only the first N frames (testing)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scramble", type=int, default=None, metavar="SEED",
                   help="control run: randomise every spot's azimuth first (output gets '_scrambled')")
    return p.parse_args(argv)


def summary(results):
    c = {}
    for e in results.values():
        c[e["status"]] = c.get(e["status"], 0) + 1
    return c


def main(argv=None):
    a = parse_args(argv)
    if a.cell:
        cell = UnitCell(*a.cell)
    else:
        cell = cell_from_cif(a.cif)
    blob_meta, frames = load_blobs(a.blobs)
    pix = a.pix_size or blob_meta["pix_size"]
    print(f"cell      a={cell.a} b={cell.b} c={cell.c} alpha={cell.alpha} beta={cell.beta} gamma={cell.gamma}"
          f"  V={cell.volume:.1f} Å³")
    print(f"blobs     {a.blobs}: {len(frames)} frames")

    if a.raw_dir:
        stems = sorted(p.stem for p in Path(a.raw_dir).glob("*.tif*"))
        if stems != sorted(frames):
            sys.exit(f"error: frames in {a.raw_dir} ({len(stems)}) and in the blob file ({len(frames)}) differ")
        print(f"raw       {len(stems)} frames, one-to-one with the blob file")

    if a.limit:
        frames = dict(list(frames.items())[: a.limit])
    if a.scramble is not None:
        frames = scramble_frames(frames, a.scramble)
        print(f"CONTROL   spot azimuths randomised (seed {a.scramble})")

    kw = dict(tol_px=a.tol_px, precession_deg=a.precession_deg, thickness=a.thickness,
              min_fraction=a.min_fraction, g_max=a.g_max,
              accept_a=a.accept[0], accept_b=a.accept[1], max_lattices=a.max_lattices,
              base=a.base, weighted=a.weighted, scale_range=a.scale_range, scale_step=a.scale_step,
              scale_penalty=a.scale_penalty,
              refine_center=not a.no_refine_center)

    def run(scale, label, search=False):
        cfg = make_config(a.voltage, pix, scale, scale_search=search, **kw)
        t0 = time.time()

        def progress(i, n):
            if i % 50 == 0 or i == n:
                print(f"  {label}: {i}/{n} frames  {time.time() - t0:.0f} s", flush=True)
        res = index_dataset(frames, cell, cfg, a.min_spots, a.workers, progress)
        print(f"  {label}: scale {scale:.5f} -> {summary(res)}")
        return res, cfg

    scale = a.scale or 1.0
    passes = []
    two_pass = not a.no_refine_scale and a.scale is None and a.scramble is None
    # the per-frame scale search runs in the last pass only, after the common scale is known
    results, cfg = run(scale, "pass 1", search=a.scale_search and not two_pass)
    est = estimate_scale(results, cell, pix * scale)
    passes.append({"scale": scale, "status": summary(results), "estimate": est})
    if two_pass and not est and a.scale_search:
        results, cfg = run(scale, "pass 2", search=True)
        passes.append({"scale": scale, "status": summary(results), "estimate": None})
    if est and two_pass:
        print(f"  scale estimate from {est['n_lattices']} lattices / {est['n_reflections']} reflections: "
              f"{est['scale']:.5f}, ellipticity {est['ellipticity']:.4f}")
        scale = est["scale"]
        results, cfg = run(scale, "pass 2", search=a.scale_search)
        est = estimate_scale(results, cell, pix * scale)
        passes.append({"scale": scale, "status": summary(results), "estimate": est})
    if est:
        print(f"  residual scale {est['scale']:.5f}, principal scales {est['principal_scales'][0]:.4f} / "
              f"{est['principal_scales'][1]:.4f} (ellipticity {est['ellipticity']:.4f}; reported, not corrected)")

    tag = Path(a.blobs).stem.replace("blobs_", "").replace("_centered", "")
    name = a.run_name or f"indexed_{tag}"
    if a.scramble is not None:
        name += "_scrambled"
    n_amb = sum(l["ambiguous"] for e in results.values() for l in e["lattices"])
    n_lat = sum(e["n_lattices"] for e in results.values())
    fs = [e["frame_scale"] for e in results.values() if e.get("frame_scale", 1.0) != 1.0]
    meta = {
        "source": str(a.blobs), "control_scramble_seed": a.scramble,
        "cell": dict(zip(["a", "b", "c", "alpha", "beta", "gamma"], cell.parameters)),
        "information_used": "unit-cell parameters only (no atoms, no space group, no absences)",
        "voltage_kv": a.voltage, "wavelength_A": cfg.wavelength,
        "pix_size_nominal": pix, "scale": scale, "pix_size_used": cfg.pix_size, "passes": passes,
        "tol_px": a.tol_px, "min_spots": a.min_spots, "min_fraction": a.min_fraction,
        "accept": "n_indexed >= %g + %g * ln(n_spots), per lattice" % tuple(a.accept), "max_lattices": a.max_lattices,
        "precession_deg": a.precession_deg, "thickness_A": a.thickness, "refine_center": cfg.refine_center,
        "base_spots": a.base, "weighted_score": a.weighted,
        "scale_search": {"enabled": a.scale_search, "range": a.scale_range, "step": a.scale_step,
                         "penalty_spots": a.scale_penalty, "n_frames_recovered": len(fs),
                         "note": "frame_scale = extra per-frame factor on pix_size_used"},
        "reflection_fields": RESULT_FIELDS,
        "orientation": "3x3 R, g_lab = R @ (hkl @ B); lab x = columns (right), y = rows (down), z = beam",
        "status_counts": summary(results), "n_lattices": int(n_lat), "n_ambiguous_lattices": int(n_amb),
        "lattice_fields": "per crystal found in the frame: orientation, n_indexed, rms_px, center_shift_px, "
                          "ambiguous (+ alt); the last reflection field points into this list",
        "n_reflections": int(sum(e["n_indexed"] for e in results.values())),
        "note": "spots are not counted with the direct beam; 'ambiguous' = another, non-equivalent "
                "assignment (usually the a~c pseudo-symmetric one, see 'alt') fits nearly as well",
    }
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.blobs).resolve().parent
    out_json, out_csv = write_results(out_dir / f"{name}.json", meta, results)
    print(f"indexed   {meta['status_counts'].get('indexed', 0)} of {len(results)} frames, "
          f"{n_lat} lattices, {meta['n_reflections']} reflections, {n_amb} lattices flagged ambiguous")
    if a.scale_search:
        print(f"scale search recovered {len(fs)} frames"
              + (f" (frame scale {min(fs):.3f} to {max(fs):.3f})" if fs else ""))
    print(f"wrote     {out_json}\n          {out_csv}")


if __name__ == "__main__":
    main()
