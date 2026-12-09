"""Pinhole distance from box diagonal + assumed diagonal FOV + car diagonal.

Reporting / band-membership only — not used as an inference feature.
See docs/distance-estimation.md (store) for derivation and assumptions.

Locked:
  D_FOV = 70°  (diagonal field of view — works for landscape and portrait)
  W_car = 1.8 m, L_car = 4.5 m
  D_car = sqrt(W_car² + L_car²)
  f_px  = (diag_img / 2) / tan(D_FOV / 2)
  d     = (D_car * f_px) / diag_box_px
  diag_img     = sqrt(W_img² + H_img²)
  diag_box_px  = sqrt(box_w² + box_h²)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

# Locked assumptions (disclose in README / Eval setup).
DEFAULT_FOV_DIAG_DEG = 70.0
DEFAULT_FOV_H_DEG = DEFAULT_FOV_DIAG_DEG  # back-compat alias → diagonal FOV
DEFAULT_W_CAR_M = 1.8
DEFAULT_L_CAR_M = 4.5
DEFAULT_D_CAR_M = math.hypot(DEFAULT_W_CAR_M, DEFAULT_L_CAR_M)  # ≈ 4.8477 m
BOX_SIZE_RULE: Literal["diagonal"] = "diagonal"

# Eval banding: 100 m bins inside the brief's 0–400 m reporting scope.
DEFAULT_BAND_WIDTH_M = 100.0
DEFAULT_MAX_BAND_M = 400.0

Band = str  # e.g. "0-100", "100-200", …, "out_of_scope"
CoarseBand = Literal["0-200", "200-400", "out_of_scope"]


@dataclass(frozen=True)
class DistanceResult:
    """One box → meters + band."""

    d_meters: float | None
    band: Band
    diag_box_px: float
    diag_img_px: float
    f_px: float
    d_car_m: float
    box_size_rule: str

    # Back-compat aliases used by older overlay logs / callers.
    @property
    def w_box_px(self) -> float:
        return self.diag_box_px

    @property
    def box_side_rule(self) -> str:
        return self.box_size_rule

    @property
    def coarse_band(self) -> CoarseBand:
        return coarse_band_for_distance(self.d_meters)


def image_diag_px(image_width_px: float, image_height_px: float) -> float:
    """Frame diagonal in pixels: sqrt(W² + H²)."""
    if image_width_px <= 0 or image_height_px <= 0:
        raise ValueError(
            f"image size must be > 0, got {image_width_px}x{image_height_px}"
        )
    return math.hypot(float(image_width_px), float(image_height_px))


def focal_length_px(
    image_width_px: float,
    image_height_px: float,
    fov_diag_deg: float = DEFAULT_FOV_DIAG_DEG,
) -> float:
    """f_px = (diag_img / 2) / tan(D_FOV / 2)  [= diag_img / (2 * tan(D_FOV / 2))]."""
    diag = image_diag_px(image_width_px, image_height_px)
    fov = math.radians(fov_diag_deg)
    return (diag / 2.0) / math.tan(fov / 2.0)


def car_diagonal_m(
    w_car_m: float = DEFAULT_W_CAR_M,
    l_car_m: float = DEFAULT_L_CAR_M,
) -> float:
    """Average car plan-view diagonal: sqrt(W_car² + L_car²)."""
    if w_car_m <= 0 or l_car_m <= 0:
        raise ValueError(f"car size must be > 0, got w={w_car_m}, l={l_car_m}")
    return math.hypot(w_car_m, l_car_m)


def box_diag_px(w_px: float, h_px: float) -> float:
    """AABB diagonal in pixels: sqrt(w² + h²)."""
    return math.hypot(float(w_px), float(h_px))


def _box_wh_px(box: Sequence[float]) -> tuple[float, float]:
    """Accept ``(w, h)`` or ``(x1, y1, x2, y2)`` → pixel width/height."""
    if len(box) == 2:
        return float(box[0]), float(box[1])
    if len(box) == 4:
        x1, y1, x2, y2 = (float(v) for v in box)
        return abs(x2 - x1), abs(y2 - y1)
    raise ValueError(
        f"box must be (w, h) or (x1, y1, x2, y2); got length {len(box)}"
    )


def distance_meters(
    size_box_px: float,
    image_width_px: float,
    image_height_px: float,
    *,
    fov_diag_deg: float = DEFAULT_FOV_DIAG_DEG,
    size_car_m: float = DEFAULT_D_CAR_M,
) -> float | None:
    """d = (size_car_m * f_px) / size_box_px. None for invalid / zero sizes."""
    if size_box_px <= 0 or image_width_px <= 0 or image_height_px <= 0 or size_car_m <= 0:
        return None
    f_px = focal_length_px(image_width_px, image_height_px, fov_diag_deg)
    return (size_car_m * f_px) / size_box_px


def iter_distance_bands(
    *,
    band_width_m: float = DEFAULT_BAND_WIDTH_M,
    max_m: float = DEFAULT_MAX_BAND_M,
) -> list[str]:
    """Ordered in-scope band labels, e.g. ``["0-100", "100-200", "200-300", "300-400"]``."""
    if band_width_m <= 0 or max_m <= 0:
        raise ValueError("band_width_m and max_m must be > 0")
    bands: list[str] = []
    lo = 0.0
    while lo < max_m - 1e-9:
        hi = min(lo + band_width_m, max_m)
        bands.append(f"{int(lo)}-{int(hi)}")
        lo = hi
    return bands


def band_for_distance(
    d_meters: float | None,
    *,
    band_width_m: float = DEFAULT_BAND_WIDTH_M,
    max_m: float = DEFAULT_MAX_BAND_M,
) -> Band:
    """Map meters → 100 m band label (default) or ``out_of_scope``.

    Bins are ``[0, 100)``, ``[100, 200)``, …; the final in-scope bin is closed on
    the right so ``d == max_m`` stays in ``{max_m-width}-{max_m}`` (brief: ≤400 m).
    """
    if d_meters is None or not math.isfinite(d_meters) or d_meters < 0:
        return "out_of_scope"
    if d_meters > max_m:
        return "out_of_scope"
    if band_width_m <= 0:
        raise ValueError("band_width_m must be > 0")
    if d_meters == max_m:
        lo = max(0.0, max_m - band_width_m)
        return f"{int(lo)}-{int(max_m)}"
    idx = int(d_meters // band_width_m)
    lo = idx * band_width_m
    hi = min(lo + band_width_m, max_m)
    if lo >= max_m:
        return "out_of_scope"
    return f"{int(lo)}-{int(hi)}"


def coarse_band_for_distance(d_meters: float | None) -> CoarseBand:
    """Brief table bands: 0–200 m / 200–400 m (aggregates of 100 m bins)."""
    if d_meters is None or not math.isfinite(d_meters) or d_meters < 0:
        return "out_of_scope"
    if d_meters < 200.0:
        return "0-200"
    if d_meters <= 400.0:
        return "200-400"
    return "out_of_scope"


def estimate_distance(
    image_size: Sequence[float],
    box: Sequence[float],
    *,
    fov_diag_deg: float = DEFAULT_FOV_DIAG_DEG,
    w_car_m: float = DEFAULT_W_CAR_M,
    l_car_m: float = DEFAULT_L_CAR_M,
    d_car_m: float | None = None,
) -> DistanceResult:
    """Public API: image size + box → distance meters + band.

    Parameters
    ----------
    image_size :
        ``(W_img, H_img)`` in pixels. Diagonal FOV uses ``sqrt(W²+H²)``.
    box :
        ``(w_px, h_px)`` or ``(x1, y1, x2, y2)``. Pixel size is the AABB
        diagonal ``sqrt(w² + h²)``.
    d_car_m :
        Optional override of the car diagonal in meters. Default is
        ``sqrt(w_car_m² + l_car_m²)`` with locked 1.8 × 4.5 m.

    Formula (locked defaults D_FOV=70°, W_car=1.8 m, L_car=4.5 m)::

        D_car     = sqrt(W_car² + L_car²)
        diag_img  = sqrt(W_img² + H_img²)
        f_px      = (diag_img / 2) / tan(D_FOV / 2)
        d         = (D_car * f_px) / sqrt(box_w² + box_h²)
    """
    if len(image_size) < 2:
        raise ValueError("image_size must be (W_img, H_img)")
    image_width_px = float(image_size[0])
    image_height_px = float(image_size[1])
    w_px, h_px = _box_wh_px(box)
    return estimate_box_distance(
        w_px,
        h_px,
        image_width_px,
        image_height_px,
        fov_diag_deg=fov_diag_deg,
        w_car_m=w_car_m,
        l_car_m=l_car_m,
        d_car_m=d_car_m,
    )


def estimate_box_distance(
    w_px: float,
    h_px: float,
    image_width_px: float,
    image_height_px: float,
    *,
    fov_diag_deg: float = DEFAULT_FOV_DIAG_DEG,
    w_car_m: float = DEFAULT_W_CAR_M,
    l_car_m: float = DEFAULT_L_CAR_M,
    d_car_m: float | None = None,
) -> DistanceResult:
    """Convenience: explicit box ``(w, h)`` + image W×H → distance + band.

    Prefer :func:`estimate_distance` for the ``(image_size, box)`` call shape.
    """
    diag_px = box_diag_px(w_px, h_px)
    diag_img = image_diag_px(image_width_px, image_height_px)
    size_car_m = float(d_car_m) if d_car_m is not None else car_diagonal_m(w_car_m, l_car_m)
    f_px = focal_length_px(image_width_px, image_height_px, fov_diag_deg)
    d = distance_meters(
        diag_px,
        image_width_px,
        image_height_px,
        fov_diag_deg=fov_diag_deg,
        size_car_m=size_car_m,
    )
    return DistanceResult(
        d_meters=d,
        band=band_for_distance(d),
        diag_box_px=diag_px,
        diag_img_px=diag_img,
        f_px=f_px,
        d_car_m=size_car_m,
        box_size_rule=BOX_SIZE_RULE,
    )
