"""Diffraction geometry: wavelength, Ewald sphere, excitation error.

Lab frame: detector x to the right, detector y down, beam along +z.
Reciprocal-space lengths in Å⁻¹ (1/d, no 2π)."""
from __future__ import annotations

import numpy as np


def electron_wavelength(voltage_kv: float) -> float:
    """Relativistic electron wavelength in Å."""
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    V = voltage_kv * 1e3
    return float(h / np.sqrt(2 * m0 * e * V * (1 + e * V / (2 * m0 * c ** 2))) * 1e10)


def excitation_error(g_lab: np.ndarray, wavelength: float) -> np.ndarray:
    """s_g = -(2 k0.g + g^2) / (2K) for the beam along +z; zero on the Ewald sphere."""
    K = 1.0 / wavelength
    g2 = np.einsum("...i,...i->...", g_lab, g_lab)
    return -(2.0 * K * g_lab[..., 2] + g2) / (2.0 * K)


def ewald_z(q: np.ndarray, wavelength: float) -> np.ndarray:
    """z component of the point on the Ewald sphere above the detector position q (Å⁻¹)."""
    K = 1.0 / wavelength
    q2 = np.einsum("...i,...i->...", q, q)
    return -(K - np.sqrt(np.maximum(K * K - q2, 0.0)))


def max_excitation(g_norm, precession_deg: float, thickness: float) -> np.ndarray:
    """Largest |s_g| at which a reflection is still treated as excited: the range swept
    by the precessing beam (|g| sin(phi)) plus the shape-function width 1/thickness."""
    return np.asarray(g_norm) * np.sin(np.radians(precession_deg)) + 1.0 / thickness
