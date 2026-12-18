"""Crystal orientations as 3x3 rotation matrices R (lab = R @ crystal). Beam along lab +z;
the detector shows the lab x (right) / y (down in image rows) plane."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def inplane_rotation(deg: float) -> np.ndarray:
    """Rotation about the beam (z) axis."""
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def from_zone_axis(crystal, uvw, inplane_deg: float = 0.0) -> np.ndarray:
    """Rotation that puts the direct-lattice direction [uvw] along the beam (lab z).

    The in-plane reference (lab x) is the projection of a*, or of b* if a* is
    (nearly) parallel to the zone axis; `inplane_deg` rotates the pattern further.
    """
    z = crystal.direction(uvw)
    z = z / np.linalg.norm(z)
    for ref in (crystal.frac[0], crystal.frac[1], crystal.frac[2]):
        x = ref - (ref @ z) * z
        if np.linalg.norm(x) > 1e-3 * np.linalg.norm(ref):
            break
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return inplane_rotation(inplane_deg) @ np.stack([x, y, z])


def random_rotations(n: int, seed=None) -> np.ndarray:
    """n rotation matrices drawn uniformly from SO(3), shape (n, 3, 3)."""
    return Rotation.random(n, random_state=seed).as_matrix()
