"""Crystal structure: CIF loading, reciprocal lattice and electron structure factors.

A crystal can also be built from the six unit-cell parameters alone (`Crystal.from_cell`,
or `Crystal.from_cif(path, cell_only=True)`). Such a crystal has no atoms and no space group:
every lattice point counts as a reflection of unit strength."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path

import numpy as np

_CELL_TAGS = ("_cell_length_a", "_cell_length_b", "_cell_length_c",
              "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)")


def electron_wavelength(voltage_kv: float) -> float:
    """Relativistic electron wavelength in Å (200 kV -> 0.02508 Å)."""
    v = voltage_kv * 1e3
    return 12.2643 / np.sqrt(v * (1.0 + 0.97845e-6 * v))


@dataclass
class Crystal:
    """Unit cell of a crystal, with its full contents unless `cell_only` is set.

    Cartesian frame (gemmi convention): a along x, b in the xy-plane, c* along z.
    Lengths in Å, reciprocal vectors in Å⁻¹ (crystallographic convention, |g| = 1/d).
    """

    cell: tuple                  # a, b, c, alpha, beta, gamma
    spacegroup: str | None
    orth: np.ndarray             # 3x3, fractional -> Cartesian (columns = a, b, c)
    frac: np.ndarray             # 3x3, Cartesian -> fractional (rows = a*, b*, c*)
    elements: list = field(default_factory=list)                        # element symbol per atom
    xyz_frac: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # (N, 3) fractional
    occ: np.ndarray = field(default_factory=lambda: np.zeros(0))        # (N,)
    u_iso: np.ndarray = field(default_factory=lambda: np.zeros(0))      # (N,) isotropic U in Å²
    cell_only: bool = False      # True: lattice only, no atoms / space group / structure factors
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_cell(cls, a, b, c, alpha=90.0, beta=90.0, gamma=90.0) -> "Crystal":
        """Lattice-only crystal from the six unit-cell parameters (Å, degrees).

        Nothing but these six numbers is used: no atoms, no space group. Every lattice
        point is then a reflection of unit strength (see `reflections`)."""
        ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
        sg = np.sin(np.radians(gamma))
        cx, cy = c * cb, c * (ca - cb * cg) / sg
        cz = np.sqrt(c * c - cx * cx - cy * cy)
        orth = np.array([[a, b * cg, cx],
                         [0.0, b * sg, cy],
                         [0.0, 0.0, cz]])                 # columns = a, b, c
        return cls(cell=tuple(float(v) for v in (a, b, c, alpha, beta, gamma)), spacegroup=None,
                   orth=orth, frac=np.linalg.inv(orth), cell_only=True)

    @classmethod
    def from_cif(cls, path, cell_only: bool = False) -> "Crystal":
        """Read a CIF. With `cell_only=True` only the six `_cell_length_*` / `_cell_angle_*`
        tags are read (plain text); atoms and symmetry in the file are never parsed."""
        if cell_only:
            found = {}
            with open(Path(path), "r", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0] in _CELL_TAGS and parts[0] not in found:
                        m = _NUMBER.match(parts[1])       # "11.429(4)" -> 11.429
                        if m:
                            found[parts[0]] = float(m.group(0))
            missing = [t for t in _CELL_TAGS if t not in found]
            if missing:
                raise ValueError(f"cell parameters missing in {path}: {missing}")
            return cls.from_cell(*(found[t] for t in _CELL_TAGS))
        import gemmi
        st = gemmi.read_small_structure(str(Path(path)))
        sites = st.get_all_unit_cell_sites()
        u = [s.u_iso if s.u_iso > 0 else (s.aniso.u11 + s.aniso.u22 + s.aniso.u33) / 3 for s in sites]
        c = st.cell
        return cls(
            cell=(c.a, c.b, c.c, c.alpha, c.beta, c.gamma),
            spacegroup=st.spacegroup.hm if st.spacegroup else "?",
            orth=np.array(c.orth.mat.tolist()),
            frac=np.array(c.frac.mat.tolist()),
            elements=[s.element.name for s in sites],
            xyz_frac=np.array([s.fract.tolist() for s in sites]) % 1.0,
            occ=np.array([s.occ for s in sites]),
            u_iso=np.array(u),
        )

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.orth)))

    def g_vectors(self, hkl) -> np.ndarray:
        """Reciprocal-lattice vectors (Å⁻¹, crystal Cartesian frame) for Miller indices (..., 3)."""
        return np.asarray(hkl, dtype=float) @ self.frac

    def direction(self, uvw) -> np.ndarray:
        """Direct-lattice direction [uvw] as a Cartesian vector (Å)."""
        return self.orth @ np.asarray(uvw, dtype=float)

    def structure_factors(self, hkl) -> np.ndarray:
        """Complex electron structure factors F_hkl (Å, Peng-1996 scattering factors).

        F = sum_j occ_j f_j(s) exp(-8 pi^2 U_j s^2) exp(2 pi i h.x_j),  s = |g| / 2.
        """
        if self.cell_only:
            raise ValueError("structure factors need atoms: this crystal holds the unit cell only")
        import gemmi
        hkl = np.atleast_2d(np.asarray(hkl, dtype=float))
        s2 = (np.linalg.norm(self.g_vectors(hkl), axis=1) / 2.0) ** 2
        F = np.zeros(len(hkl), dtype=complex)
        for el in sorted(set(self.elements)):
            sel = np.array([e == el for e in self.elements])
            coef = gemmi.Element(el).c4322
            f = sum(a * np.exp(-b * s2) for a, b in zip(coef.a, coef.b))          # (M,)
            dw = np.exp(-8 * np.pi**2 * np.outer(s2, self.u_iso[sel]))            # (M, n)
            phase = np.exp(2j * np.pi * hkl @ self.xyz_frac[sel].T)               # (M, n)
            F += f * ((dw * phase) @ self.occ[sel])
        return F

    def lattice_points(self, g_max: float = 1.5):
        """All lattice points with 0 < |g| <= g_max (Å⁻¹): hkl int (M, 3), g Cartesian (M, 3).
        Depends on the unit cell only."""
        key = ("lattice", round(g_max, 6))
        if key not in self._cache:
            a, b, c = self.cell[:3]
            hm, km, lm = (int(np.ceil(g_max * x)) for x in (a, b, c))
            grid = np.mgrid[-hm:hm + 1, -km:km + 1, -lm:lm + 1].reshape(3, -1).T
            g = self.g_vectors(grid)
            gn = np.linalg.norm(g, axis=1)
            keep = (gn > 0) & (gn <= g_max)
            self._cache[key] = (grid[keep], g[keep])
        return self._cache[key]

    def reflections(self, g_max: float = 1.5, f_tol: float = 1e-6, cell_only: bool | None = None):
        """All reflections with 0 < |g| <= g_max (Å⁻¹).

        Returns (hkl int array (M,3), g Cartesian (M,3), F complex (M,)).

        Full structure (default): F are the structure factors; reflections with vanishing F
        (systematic absences) are dropped.
        Cell only (`cell_only=True`, or a crystal made by `from_cell`): every lattice point
        is returned with F = 1. No atoms, structure factors, space group or absences are
        involved. Results are cached per g_max and mode.
        """
        cell_only = self.cell_only if cell_only is None else (cell_only or self.cell_only)
        key = (round(g_max, 6), f_tol, cell_only)
        if key not in self._cache:
            hkl, g = self.lattice_points(g_max)
            if cell_only:
                self._cache[key] = (hkl, g, np.ones(len(hkl), dtype=complex))
            else:
                F = self.structure_factors(hkl)
                ok = np.abs(F) > f_tol * np.abs(F).max()
                self._cache[key] = (hkl[ok], g[ok], F[ok])
        return self._cache[key]
