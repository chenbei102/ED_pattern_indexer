"""Kinematic diffraction-spot simulation with beam precession.

Limitation: kinematic (single-scattering) intensities only. Dynamical scattering is not
modelled, so relative intensities are approximate; precession reduces the discrepancy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crystal import Crystal, electron_wavelength


@dataclass
class Spots:
    """Simulated diffraction spots (direct beam not included)."""
    xy: np.ndarray          # (M, 2) detector-plane coordinates in Å⁻¹ (x right, y down)
    intensity: np.ndarray   # (M,) relative intensity, strongest = 1
    hkl: np.ndarray         # (M, 3) Miller indices
    excitation: np.ndarray  # (M,) excitation error s_g (Å⁻¹) for the un-precessed beam

    def __len__(self):
        return len(self.intensity)


def simulate_spots(
    crystal: Crystal,
    R=None,
    voltage_kv: float = 200.0,
    precession_deg: float = 1.0,
    thickness_A: float = 500.0,
    n_phi: int = 72,
    g_max: float = 1.5,
    min_rel_intensity: float = 1e-4,
    cell_only: bool = False,
) -> Spots:
    """Spots for a crystal with orientation R (lab = R @ crystal, beam along lab +z).

    For each beam direction on the precession cone the excitation error is taken from the
    Ewald sphere, s_g = -(2 k0.g + g^2) / (2K), and the intensity |F|^2 sinc^2(pi s_g t)
    is averaged over the cone (the pattern is assumed de-scanned, so spots stay at (gx, gy)).
    `precession_deg=0` gives a still pattern.

    cell_only=True (implied by a crystal from `Crystal.from_cell`): the calculation uses the
    six unit-cell parameters only. Every lattice point has |F| = 1, so the intensity is just
    the shape factor sinc^2(pi s_g t) averaged over the cone, i.e. how close the point comes
    to the Ewald sphere. Atomic positions, structure factors, the space group and systematic
    absences play no part: forbidden reflections appear like any other, and the intensities
    carry no structural information.
    """
    R = np.eye(3) if R is None else np.asarray(R, dtype=float)
    hkl, g, F = crystal.reflections(g_max, cell_only=cell_only or crystal.cell_only)
    g = g @ R.T
    K = 1.0 / electron_wavelength(voltage_kv)
    g2 = np.einsum("ij,ij->i", g, g)

    def sg(k0):
        return -(2.0 * g @ k0 + g2) / (2.0 * K)

    s0 = sg(np.array([0.0, 0.0, K]))
    alpha = np.deg2rad(precession_deg)
    if alpha > 0:
        phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        k0 = K * np.stack([np.sin(alpha) * np.cos(phi), np.sin(alpha) * np.sin(phi),
                           np.full_like(phi, np.cos(alpha))], axis=1)            # (n_phi, 3)
        s = -(2.0 * g @ k0.T + g2[:, None]) / (2.0 * K)                          # (M, n_phi)
        shape = (np.sinc(s * thickness_A) ** 2).mean(axis=1)
    else:
        shape = np.sinc(s0 * thickness_A) ** 2

    inten = np.abs(F) ** 2 * shape
    if inten.max() <= 0:
        e = np.zeros(0)
        return Spots(np.zeros((0, 2)), e, np.zeros((0, 3), int), e)
    inten = inten / inten.max()
    keep = inten >= min_rel_intensity
    order = np.argsort(-inten[keep])
    return Spots(xy=g[keep][order][:, :2], intensity=inten[keep][order],
                 hkl=hkl[keep][order], excitation=s0[keep][order])
