"""Render spot lists to detector images, with optional experimental realism."""
from __future__ import annotations

import numpy as np

from .simulator import Spots, simulate_spots

PIX_SIZE = 0.00583  # Å⁻¹ per pixel (experimental calibration)


def _stamp(img, cx, cy, amp, sigma):
    """Add a Gaussian of peak height `amp` at sub-pixel position (cx, cy)."""
    h, w = img.shape
    r = int(np.ceil(4 * sigma))
    x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 2, w)
    y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 2, h)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))


def analytic_background(r_px, amplitude=600.0, r0=10.0, power=0.65, cutoff=300.0, floor=1.0):
    """Fallback diffuse background (counts) vs radius in px.

    amplitude / (1 + (r/r0)^2)^power * exp(-(r/cutoff)^2) + floor; the defaults roughly follow
    the median radial profile of the experimental aspirin frames (outside the direct beam).
    """
    r = np.asarray(r_px, dtype=float)
    return amplitude / (1.0 + (r / r0) ** 2) ** power * np.exp(-((r / cutoff) ** 2)) + floor


def radial_background(images, centers=None, r_max=400):
    """Estimate a radial diffuse-background profile (counts vs integer px radius) from frames.

    Uses the azimuthal median about each frame's beam centre (robust against Bragg spots),
    averaged over frames. Pass the result as `background=` to `render`. The profile
    includes the direct beam at small radius, so combine it with `direct_beam=False`.
    """
    prof, cnt = np.zeros(r_max), np.zeros(r_max)
    for k, im in enumerate(images):
        im = np.asarray(im, dtype=np.float32)
        if centers is None:
            box = np.ones(7) / 7
            sm = np.apply_along_axis(np.convolve, 0, im, box, mode="same")
            sm = np.apply_along_axis(np.convolve, 1, sm, box, mode="same")
            cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
        else:
            cx, cy = centers[k]
        yy, xx = np.indices(im.shape)
        r = np.hypot(xx - cx, yy - cy).astype(int).ravel()
        v = im.ravel()
        order = np.argsort(r, kind="stable")
        r, v = r[order], v[order]
        edges = np.searchsorted(r, np.arange(r_max + 1))
        for i in range(r_max):
            if edges[i + 1] - edges[i] >= 8:
                prof[i] += np.median(v[edges[i]:edges[i + 1]]); cnt[i] += 1
    good = cnt > 0
    return np.interp(np.arange(r_max), np.nonzero(good)[0], prof[good] / cnt[good])


def render(
    spots: Spots,
    shape=(512, 512),
    pix: float = PIX_SIZE,
    center=None,
    spot_sigma_px: float = 1.5,
    peak_counts: float = 1000.0,
    direct_beam: bool = True,
    beam_counts: float = 5e4,
    beam_sigma_px: float = 3.5,
    background=None,
    poisson: bool = False,
    detector_cross: bool = False,
    cross_gain: float = 1.6,
    center_jitter_px: float = 0.0,
    seed=None,
) -> np.ndarray:
    """Spot list -> float32 image in detector counts.

    Clean by default. Realism options (all off by default):
      background      : True -> analytic_background(); 1-D array -> counts vs px radius
                        (e.g. from radial_background()); callable -> f(r_px).
      poisson         : apply Poisson counting noise.
      detector_cross  : brighten the two central rows/columns by `cross_gain`
                        (the wide inter-chip pixels visible in the raw frames).
      center_jitter_px: random Gaussian shift of the beam centre.
    `center` is (x, y) in px; default is the image centre.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    cx, cy = ((w - 1) / 2.0, (h - 1) / 2.0) if center is None else center
    if center_jitter_px > 0:
        cx, cy = cx + rng.normal(0, center_jitter_px), cy + rng.normal(0, center_jitter_px)

    img = np.zeros(shape, dtype=np.float64)
    px = spots.xy / pix + (cx, cy)
    for (x, y), a in zip(px, spots.intensity):
        if -5 < x < w + 5 and -5 < y < h + 5:
            _stamp(img, x, y, a * peak_counts, spot_sigma_px)
    if direct_beam:
        _stamp(img, cx, cy, beam_counts, beam_sigma_px)

    if background is not None and background is not False:
        yy, xx = np.indices(shape)
        r = np.hypot(xx - cx, yy - cy)
        if background is True:
            img += analytic_background(r)
        elif callable(background):
            img += background(r)
        else:
            prof = np.asarray(background, dtype=float)
            img += np.interp(r, np.arange(len(prof)), prof)
    if detector_cross:
        img[h // 2 - 1:h // 2 + 1, :] *= cross_gain
        img[:, w // 2 - 1:w // 2 + 1] *= cross_gain
    if poisson:
        img = rng.poisson(np.clip(img, 0, None)).astype(np.float64)
    return img.astype(np.float32)


_SIM_KEYS = ("voltage_kv", "precession_deg", "thickness_A", "n_phi", "g_max", "min_rel_intensity", "cell_only")


def simulate_pattern(crystal, R=None, **kw) -> np.ndarray:
    """Convenience: simulate_spots + render. Keyword arguments are routed to either."""
    sim_kw = {k: kw.pop(k) for k in _SIM_KEYS if k in kw}
    return render(simulate_spots(crystal, R, **sim_kw), **kw)
