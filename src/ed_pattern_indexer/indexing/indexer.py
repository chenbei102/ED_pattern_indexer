"""Orientation search and spot indexing for one frame, from the lattice alone.

1. candidate orientations from pairs of observed spots matched to pairs of
   reciprocal-lattice vectors (lengths and enclosed angle),
2. fast scoring of every candidate, 3. exact matching + least-squares refinement
   of the best ones, 4. acceptance test and ambiguity flag."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .cell import UnitCell
from .geometry import ewald_z, excitation_error, max_excitation


@dataclass
class IndexerConfig:
    wavelength: float                 # Å
    pix_size: float                   # Å⁻¹ per pixel actually used (nominal x scale)
    tol_px: float = 1.5               # final match tolerance
    coarse_tol_px: float = 3.0        # tolerance before refinement
    precession_deg: float = 1.0
    thickness: float = 200.0          # Å, sets the extra excitation tolerance 1/t
    search_tilt_deg: float = 3.0      # extra tilt allowed while searching (pair candidates
                                      # assume both spots lie exactly in the zero plane)
    n_base: int = 12                  # spots used to make candidate orientations
    base: str = "nearest"             # which ones: "nearest" (to the beam), "brightest", "mixed"
    weighted: bool = False            # weight each spot's contribution to the score by brightness
    n_refine: int = 24                # distinct candidates refined exactly
    min_matched: int = 4
    # a lattice is accepted if it indexes at least accept_a + accept_b * ln(n_spots) spots.
    # The defaults sit just above the largest count reached on scrambled spot lists
    # (random azimuths) of the aspirin data at the default tolerances: see --scramble.
    accept_a: float = 1.0
    accept_b: float = 2.2
    min_fraction: float = 0.0         # optional extra condition on n_matched / n_spots
    max_lattices: int = 3             # crystals per frame (matched spots removed, then repeat)
    # per-frame scale search for frames that find no lattice at the common calibration:
    # the pixel size is varied by +-scale_range in steps of scale_step (camera length, and
    # with it the scale of the pattern, can differ by a few per cent between frames)
    scale_search: bool = False
    scale_range: float = 0.07
    scale_step: float = 0.01
    scale_penalty: float = 3.0        # extra spots required for a lattice found this way
                                      # (more trials -> higher chance level)
    refine_center: bool = True        # also refine a small shift of the beam centre
    max_center_shift_px: float = 3.0
    g_max: float | None = None        # lattice limit; None = from the spots of each frame
    pseudo_tol: float = 0.02          # metric tolerance for pseudo-symmetry of the lattice
    n_pseudo: int = 3                 # best solutions whose pseudo-symmetric twins are tried


@dataclass
class Solution:
    R: np.ndarray                     # lab = R @ crystal
    obs: np.ndarray                   # indices of the matched observed spots
    hkl: np.ndarray                   # (n, 3) their Miller indices
    resid_px: np.ndarray              # (n,) distance observed - predicted
    shift_px: np.ndarray              # (2,) refined beam-centre correction
    n_spots: int
    n_predicted: int                  # excited lattice points inside the spots' radius range
    ambiguous: bool = False
    accepted: bool = False
    alt: dict = field(default_factory=dict)
    score: float = 0.0

    @property
    def n_matched(self):
        return len(self.obs)

    @property
    def rms_px(self):
        return float(np.sqrt(np.mean(self.resid_px ** 2))) if len(self.obs) else float("nan")


class Indexer:
    def __init__(self, cell: UnitCell, cfg: IndexerConfig, g_max: float = 2.4):
        self.cell, self.cfg = cell, cfg
        self.B = cell.reciprocal_basis()
        self.Binv = np.linalg.inv(self.B)
        self.hkl, self.g, self.norm = cell.lattice_points(g_max)
        self.g_max = g_max
        self.smax = max_excitation(self.norm, cfg.precession_deg, cfg.thickness)
        ops = cell.lattice_symmetry()
        self.sym_M = np.array([M for M, _ in ops])
        self.sym_Q_proper = np.array([Q for _, Q in ops if np.linalg.det(Q) > 0])
        # pseudo-symmetry (e.g. a ~ c): operations that map the lattice onto itself only
        # approximately. As rotations (nearest orthogonal matrix, -Q for improper ones).
        strict = {M.tobytes() for M in self.sym_M}
        self.pseudo_M, rots = [], []
        for M, Q in cell.lattice_symmetry(tol=cfg.pseudo_tol):
            U, _, Vt = np.linalg.svd(Q)
            Q = U @ Vt
            rots.append(Q if np.linalg.det(Q) > 0 else -Q)
            if M.tobytes() not in strict:
                self.pseudo_M.append(M)
        self.pseudo_Q_proper = np.array(rots)
        # one representative per coset of the strict rotations: the "twin" orientations
        self.twin_Q = []
        seen = [Q for Q in self.sym_Q_proper]
        for Q in rots:
            if not any(np.abs(Q - (S @ T)).max() < 0.05 for S in self.sym_Q_proper for T in seen):
                self.twin_Q.append(Q)
                seen.append(Q)

    # ------------------------------------------------------------------ candidates
    def candidates(self, q: np.ndarray, w=None) -> np.ndarray:
        """Rotations (C, 3, 3) from pairs of base spots. q in Å⁻¹, w = spot weights."""
        cfg = self.cfg
        tol = cfg.coarse_tol_px * cfg.pix_size
        r = np.linalg.norm(q, axis=1)
        near = np.argsort(r, kind="stable")
        if w is None or cfg.base == "nearest":
            base = near[: cfg.n_base]
        else:
            bright = np.argsort(-w, kind="stable")
            if cfg.base == "brightest":
                base = bright[: cfg.n_base]
            else:                                  # half nearest, filled up with the brightest
                base = list(near[: cfg.n_base // 2])
                base += [i for i in bright if i not in base][: cfg.n_base - len(base)]
                base = np.array(base)
        shells = {}
        for i in base:
            lo, hi = np.searchsorted(self.norm, [r[i] - tol, r[i] + tol])
            shells[i] = np.arange(lo, hi)
        out = []
        for a in range(len(base)):
            for b in range(a + 1, len(base)):
                i, j = base[a], base[b]
                cross = q[i, 0] * q[j, 1] - q[i, 1] * q[j, 0]
                if abs(cross) < 0.2 * r[i] * r[j] or not len(shells[i]) or not len(shells[j]):
                    continue                                       # (nearly) collinear pair
                g1, g2 = self.g[shells[i]], self.g[shells[j]]
                dot = g1 @ g2.T
                ok = np.abs(dot - q[i] @ q[j]) <= tol * (r[i] + r[j])
                ia, ib = np.nonzero(ok)
                if not len(ia):
                    continue
                g1, g2 = g1[ia], g2[ib]
                f1 = g1 / np.linalg.norm(g1, axis=1, keepdims=True)
                f3 = np.cross(g1, g2)
                n3 = np.linalg.norm(f3, axis=1, keepdims=True)
                good = n3[:, 0] > 1e-9
                f1, f3 = f1[good], f3[good] / n3[good]
                f2 = np.cross(f3, f1)
                e1 = np.array([q[i, 0], q[i, 1], 0.0]) / r[i]
                e3 = np.array([0.0, 0.0, np.sign(cross)])
                e2 = np.cross(e3, e1)
                E = np.stack([e1, e2, e3], axis=1)                  # columns
                F = np.stack([f1, f2, f3], axis=2)                  # (n, 3, 3) columns
                out.append(E[None] @ np.transpose(F, (0, 2, 1)))
        return np.concatenate(out) if out else np.zeros((0, 3, 3))

    def coarse_score(self, Rs: np.ndarray, q: np.ndarray):
        """Matched-spot count per candidate, by rounding to the nearest lattice point."""
        cfg = self.cfg
        tol = cfg.coarse_tol_px * cfg.pix_size
        r = np.linalg.norm(q, axis=1)
        sm = max_excitation(r, cfg.precession_deg + cfg.search_tilt_deg, cfg.thickness)
        z0 = ewald_z(q, cfg.wavelength)
        hit = np.zeros((len(Rs), len(q)), bool)
        best = np.full((len(Rs), len(q)), np.inf)
        for shift in (-0.8, -0.4, 0.0, 0.4, 0.8):
            v = np.column_stack([q, z0 + shift * sm])               # (n, 3) lab
            vc = np.einsum("cji,nj->cni", Rs, v)                    # R^T v
            h = np.rint(vc @ self.Binv)
            gl = np.einsum("cij,cnj->cni", Rs, h @ self.B)
            d = np.linalg.norm(gl[..., :2] - q[None], axis=2)
            s = excitation_error(gl, cfg.wavelength)
            ok = (d <= tol) & (np.abs(s) <= sm[None]) & (np.abs(h).sum(2) > 0)
            hit |= ok
            best = np.where(ok, np.minimum(best, d), best)
        score = hit.sum(1)
        resid = np.where(hit, best, 0.0).sum(1)
        return score, resid

    def distinct(self, Rs, order, n_keep):
        """Greedy selection of orientations that differ by > 1 deg, modulo lattice rotations."""
        kept = []
        cos_lim = np.cos(np.radians(1.0))
        for c in order:
            R = Rs[c]
            if kept:
                K = Rs[kept]                                         # (k, 3, 3)
                # misorientation between R Q and K, over proper lattice rotations Q
                tr = np.einsum("kij,ijq->kq", K, np.einsum("il,qlj->ijq", R, self.pseudo_Q_proper))
                if ((tr - 1.0) / 2.0).max() > cos_lim:
                    continue
            kept.append(c)
            if len(kept) >= n_keep:
                break
        return kept

    # ------------------------------------------------------------------ exact stage
    def predict(self, R: np.ndarray, g_max: float, extra_tilt_deg: float = 0.0):
        """Excited lattice points for orientation R: indices into the lattice, xy in Å⁻¹."""
        n = np.searchsorted(self.norm, g_max)
        gl = self.g[:n] @ R.T
        s = excitation_error(gl, self.cfg.wavelength)
        lim = self.smax[:n] + self.norm[:n] * np.sin(np.radians(extra_tilt_deg))
        idx = np.nonzero(np.abs(s) <= lim)[0]
        return idx, gl[idx, :2]

    def assign(self, R, q, tol, g_max, extra_tilt_deg: float = 0.0):
        """One-to-one nearest-neighbour assignment of observed spots to predicted points."""
        idx, xy = self.predict(R, g_max, extra_tilt_deg)
        if not len(idx):
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        d, j = cKDTree(xy).query(q)
        ok = np.nonzero(d <= tol)[0]
        ok = ok[np.argsort(d[ok])]
        _, first = np.unique(j[ok], return_index=True)               # closest spot wins
        ok = np.sort(ok[first])
        return ok, idx[j[ok]], d[ok]

    def refine(self, R, q, g_max, fixed_center=False):
        """Iterate assignment and least squares on the rotation (and beam-centre shift).

        Spot positions hardly depend on a small tilt of the crystal about an in-plane axis;
        what the tilt changes is which lattice points are excited. The residuals therefore
        contain, besides the position misfit, the amount by which a matched lattice point
        lies outside the excited range. The first rounds accept points from a thicker slab."""
        cfg = self.cfg
        pix = cfg.pix_size
        shift = np.zeros(2)
        prev = None
        for it in range(10):
            wide = it < 2
            tol = (cfg.coarse_tol_px if wide else cfg.tol_px) * pix
            obs, lat, _ = self.assign(R, q - shift, tol, g_max, cfg.search_tilt_deg if wide else 0.0)
            key = (tuple(obs), tuple(lat))
            if len(obs) < 3 or (key == prev and not wide):
                break
            prev = key
            g, sm = self.g[lat], self.smax[lat]
            use_c = cfg.refine_center and not fixed_center and len(obs) >= 6

            def fun(p, R=R, g=g, sm=sm, qo=q[obs], use_c=use_c, shift=shift):
                Rn = Rotation.from_rotvec(p[:3]).as_matrix() @ R
                sh = p[3:5] * pix if use_c else shift
                gl = g @ Rn.T
                s = excitation_error(gl, cfg.wavelength)
                excess = np.sign(s) * np.clip(np.abs(s) - sm, 0.0, None)
                return np.concatenate([((gl[:, :2] - (qo - sh)) / pix).ravel(), excess / pix])

            p0 = np.concatenate([np.zeros(3), shift / pix]) if use_c else np.zeros(3)
            if use_c:
                m = cfg.max_center_shift_px
                bounds = ([-0.2] * 3 + [-m, -m], [0.2] * 3 + [m, m])
            else:
                bounds = ([-0.2] * 3, [0.2] * 3)
            sol = least_squares(fun, p0, bounds=bounds, x_scale=[0.01] * 3 + ([1.0, 1.0] if use_c else []))
            R = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R
            if use_c:
                shift = sol.x[3:5] * pix
        obs, lat, d = self.assign(R, q - shift, cfg.tol_px * pix, g_max)
        return R, shift, obs, lat, d

    # ------------------------------------------------------------------ frame
    def threshold(self, n_spots: int) -> int:
        """Smallest number of indexed spots for which a lattice is accepted."""
        cfg = self.cfg
        t = cfg.accept_a + cfg.accept_b * np.log(max(n_spots, 1))
        return int(max(cfg.min_matched, np.ceil(t - 1e-9), np.ceil(cfg.min_fraction * n_spots - 1e-9)))

    def with_scale(self, factor: float, extra_spots: float = 0.0) -> "Indexer":
        """Same indexer (lattice shared) with the pixel size multiplied by `factor` and the
        acceptance threshold raised by `extra_spots`."""
        other = copy.copy(self)
        other.cfg = replace(self.cfg, pix_size=self.cfg.pix_size * factor,
                            accept_a=self.cfg.accept_a + extra_spots)
        return other

    def index_scaled(self, xy_px: np.ndarray, intensity=None):
        """Per-frame scale search. Scans the scale grid with a quick single-lattice search,
        indexes fully at the two most promising scales, refines the scale on the result and
        returns (solutions, scale factor) of the best accepted one, else (None, 1.0).
        The factor multiplies the pixel size of this indexer."""
        cfg = self.cfg
        k = int(round(cfg.scale_range / cfg.scale_step))
        grid = [1.0 + i * cfg.scale_step for i in range(-k, k + 1) if i != 0]
        quick = []
        for f in grid:
            sol = self.with_scale(f).index_frame(xy_px, intensity=intensity, quick=True)
            quick.append((sol.score if sol is not None else 0.0, f))
        best = (None, 1.0, -1.0)
        for _, f in sorted(quick, reverse=True)[:2]:
            for _ in range(2):                                   # second round: refined scale
                sols = self.with_scale(f, cfg.scale_penalty).index_multi(xy_px, intensity)
                if not sols or not sols[0].accepted:
                    break
                total = sum(s.score for s in sols)
                if total > best[2]:
                    best = (sols, f, total)
                f2 = f * self._fit_scale(sols[0], np.asarray(xy_px, float), cfg.pix_size * f)
                if abs(f2 / f - 1.0) < 0.002 or abs(f2 - 1.0) > cfg.scale_range + cfg.scale_step:
                    break
                f = f2
        return best[0], best[1]

    def _fit_scale(self, sol, xy, pix) -> float:
        """Least-squares factor on the pixel size from one lattice's matched spots."""
        p = ((sol.hkl @ self.B) @ sol.R.T)[:, :2] / pix            # predicted, px
        d = xy[sol.obs] - sol.shift_px
        return float((d * p).sum() / (d * d).sum())

    def index_multi(self, xy_px: np.ndarray, intensity=None) -> list:
        """Index up to cfg.max_lattices crystals in one frame: find the best lattice, take
        its spots out, repeat on the rest. Returns the accepted solutions (first = the one
        with most spots); `obs` always refers to rows of xy_px. If nothing is accepted the
        list holds the single rejected best solution (accepted = False)."""
        xy = np.asarray(xy_px, float)
        left = np.arange(len(xy))
        out, shift = [], None
        while len(left) >= max(self.cfg.min_matched, 2) and len(out) < self.cfg.max_lattices:
            sol = self.index_frame(xy[left], shift_px=shift,
                                   intensity=None if intensity is None else np.asarray(intensity)[left])
            if sol is None:
                break
            sol.obs = left[sol.obs]
            if not sol.accepted:
                if not out:
                    out.append(sol)
                break
            out.append(sol)
            shift = out[0].shift_px          # one beam centre per frame
            left = np.setdiff1d(left, sol.obs)
        return out

    def index_frame(self, xy_px: np.ndarray, shift_px=None, intensity=None, quick=False) -> Solution | None:
        """Index one lattice. xy_px: (n, 2) spot positions relative to the beam, pixels
        (x = columns to the right, y = rows down), direct beam not included.
        shift_px: known beam-centre correction (then it is not refined).
        quick: refine only a few candidates, no tilt search and no pseudo-symmetric twins
        (for the scale scan, where only a rough score is needed)."""
        cfg = self.cfg
        fixed = shift_px is not None
        shift0 = np.asarray(shift_px, float) if fixed else np.zeros(2)
        q = (np.asarray(xy_px, float) - shift0) * cfg.pix_size
        n = len(q)
        if n < 2:
            return None
        r = np.linalg.norm(q, axis=1)
        g_max = min(cfg.g_max or (r.max() + 3 * cfg.coarse_tol_px * cfg.pix_size), self.g_max)
        # spot weights from brightness: ranks mapped to 0.5 .. 1.5 (mean 1), so that the scale
        # of the intensities does not matter
        w = None
        if intensity is not None and n > 1:
            w = 0.5 + np.argsort(np.argsort(np.asarray(intensity, float), kind="stable")) / (n - 1)
        Rs = self.candidates(q, w)
        if not len(Rs):
            return None
        score, resid = [], []
        for k in range(0, len(Rs), 4000):
            s, e = self.coarse_score(Rs[k:k + 4000], q)
            score.append(s); resid.append(e)
        score, resid = np.concatenate(score), np.concatenate(resid)
        order = np.lexsort((resid, -score))
        order = order[score[order] >= max(3, score[order[0]] - 3)]
        tol = cfg.tol_px

        def pack(R, shift, obs, lat, d):
            d = d / cfg.pix_size
            wt = w[obs] if (w is not None and cfg.weighted) else 1.0
            return dict(R=R, shift=shift, obs=obs, lat=lat, d=d,
                        score=float((wt * (1.0 - 0.5 * (d / tol) ** 2)).sum()))

        def solve(R0, polish=False):
            s = pack(*self.refine(R0, q, g_max, fixed))
            if polish:
                # tilt search: least squares cannot leave a tilt at which too few of the
                # right lattice points are excited, so scan it and keep the best
                for span, step in ((cfg.search_tilt_deg, 1.0), (0.67, 0.33)):
                    t = np.radians(np.arange(-span, span + 1e-9, step))
                    for tx in t:
                        for ty in t:
                            if tx == 0 and ty == 0:
                                continue
                            Rt = Rotation.from_rotvec([tx, ty, 0.0]).as_matrix() @ s["R"]
                            c = pack(Rt, s["shift"], *self.assign(Rt, q - s["shift"], tol * cfg.pix_size, g_max))
                            if c["score"] > s["score"] + 1e-9:
                                s = c
                    s2 = pack(*self.refine(s["R"], q, g_max, fixed))
                    if s2["score"] >= s["score"]:
                        s = s2
            return s

        sols = [solve(Rs[c]) for c in self.distinct(Rs, order, 4 if quick else cfg.n_refine)]
        sols = sorted((s for s in sols if len(s["obs"])), key=lambda s: -s["score"])
        if not sols:
            return None
        # pseudo-symmetric twins of the best solutions (nearly the same orientation,
        # different indices) are refined too, so that the better of the two is reported
        top = sols[:1] if quick else [solve(s["R"], polish=True) for s in sols[: cfg.n_pseudo]]
        twins = [] if quick else [solve(s["R"] @ Q, polish=True) for s in top for Q in self.twin_Q]
        sols = sorted(top + sols[len(top):] + [s for s in twins if len(s["obs"])],
                      key=lambda s: -s["score"])
        best = sols[0]
        R, obs, lat, d = best["R"], best["obs"], best["lat"], best["d"]
        idx, pxy = self.predict(R, g_max)
        pr = np.linalg.norm(pxy, axis=1)
        sol = Solution(R=R, obs=obs, hkl=self.hkl[lat], resid_px=d, shift_px=shift0 + best["shift"] / cfg.pix_size,
                       n_spots=n, score=best["score"],
                       n_predicted=int(((pr >= r.min() * 0.95) & (pr <= r.max() * 1.05)).sum()))
        sol.accepted = bool(sol.n_matched >= self.threshold(n) and sol.rms_px <= cfg.tol_px)
        # another, non-equivalent assignment that explains the spots (almost) as well?
        margin = max(1.0, 0.05 * sol.score)
        for s2 in sols[1:]:
            if s2["score"] < sol.score - margin:
                break
            rel = self._relation(obs, self.hkl[lat], s2["obs"], self.hkl[s2["lat"]])
            if isinstance(rel, str):
                continue
            sol.ambiguous = True
            sol.alt = {"n_matched": int(len(s2["obs"])), "rms_px": round(float(np.sqrt(np.mean(s2["d"] ** 2))), 3),
                       "relation": "pseudo-symmetric" if rel is not None else "unrelated",
                       "hkl_map": rel.tolist() if rel is not None else None}
            break
        return sol

    def _relation(self, obs1, hkl1, obs2, hkl2):
        """'same' if two assignments agree up to a symmetry operation of the lattice;
        an integer matrix M (hkl2 = hkl1 @ M) if they are related by a pseudo-symmetry
        operation; None if unrelated."""
        common, i1, i2 = np.intersect1d(obs1, obs2, return_indices=True)
        if len(common) < 0.8 * min(len(obs1), len(obs2)):
            return None
        a, b = hkl1[i1], hkl2[i2]
        if any(np.array_equal(a @ M, b) for M in self.sym_M):
            return "same"
        for M in self.pseudo_M:
            if np.array_equal(a @ M, b):
                return M
        return None
