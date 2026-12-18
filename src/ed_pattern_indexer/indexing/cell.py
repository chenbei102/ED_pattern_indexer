"""Unit cell -> reciprocal lattice. Only the six cell parameters are used."""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnitCell:
    a: float
    b: float
    c: float
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0

    @property
    def parameters(self):
        return (self.a, self.b, self.c, self.alpha, self.beta, self.gamma)

    def direct_basis(self) -> np.ndarray:
        """Rows = a, b, c in Å. a along x, b in the xy plane (so c* is along z)."""
        ca, cb, cg = np.cos(np.radians([self.alpha, self.beta, self.gamma]))
        sg = np.sin(np.radians(self.gamma))
        cx = self.c * cb
        cy = self.c * (ca - cb * cg) / sg
        cz = np.sqrt(max(self.c ** 2 - cx ** 2 - cy ** 2, 0.0))
        return np.array([[self.a, 0.0, 0.0],
                         [self.b * cg, self.b * sg, 0.0],
                         [cx, cy, cz]])

    def reciprocal_basis(self) -> np.ndarray:
        """Rows = a*, b*, c* in Å⁻¹ (no 2π); g = hkl @ reciprocal_basis()."""
        return np.linalg.inv(self.direct_basis()).T

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.direct_basis())))

    def g_vectors(self, hkl) -> np.ndarray:
        return np.asarray(hkl, dtype=float) @ self.reciprocal_basis()

    def lattice_points(self, g_max: float):
        """All integer (h, k, l) != 0 with |g| <= g_max, sorted by |g|.

        Every lattice point is returned: no systematic absences are removed.
        Returns hkl (N, 3) int, g (N, 3) Å⁻¹, |g| (N,).
        """
        A = self.direct_basis()
        B = self.reciprocal_basis()
        lim = [int(np.floor(g_max * np.linalg.norm(A[i]))) for i in range(3)]   # |h| = |g.a| <= |g||a|
        axes = [np.arange(-m, m + 1) for m in lim]
        hkl = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        g = hkl @ B
        norm = np.linalg.norm(g, axis=1)
        keep = (norm <= g_max) & (norm > 0)
        order = np.argsort(norm[keep], kind="stable")
        return hkl[keep][order], g[keep][order], norm[keep][order]

    def lattice_symmetry(self, tol: float = 1e-6):
        """Integer matrices M (hkl' = hkl @ M) that map the lattice onto itself
        isometrically, with their Cartesian form Q (g' = Q @ g). Derived from the
        metric of the cell only (this is the lattice point group, not a space group)."""
        B = self.reciprocal_basis()
        Binv = np.linalg.inv(B)
        ops = []
        for vals in itertools.product((-1, 0, 1), repeat=9):
            M = np.array(vals, dtype=float).reshape(3, 3)
            Q = (Binv @ M @ B).T
            if np.abs(Q @ Q.T - np.eye(3)).max() < tol:
                ops.append((M.astype(int), Q))
        return ops


_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)")


def cell_from_cif(path) -> UnitCell:
    """Read only the six `_cell_length_*` / `_cell_angle_*` tags from a CIF.

    Plain text parsing: nothing else in the file (atoms, symmetry) is looked at."""
    tags = {"_cell_length_a": "a", "_cell_length_b": "b", "_cell_length_c": "c",
            "_cell_angle_alpha": "alpha", "_cell_angle_beta": "beta", "_cell_angle_gamma": "gamma"}
    found = {}
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in tags and tags[parts[0]] not in found:
                m = _NUM.match(parts[1])          # "11.429(4)" -> 11.429
                if m:
                    found[tags[parts[0]]] = float(m.group(0))
    missing = [k for k in tags.values() if k not in found]
    if missing:
        raise ValueError(f"cell parameters missing in {path}: {missing}")
    return UnitCell(**found)
