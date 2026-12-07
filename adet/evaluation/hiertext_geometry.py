"""Geometry post-processing for HierText text-boundary predictions.

HierText training targets in :mod:`adet.data.datasets.text` are 25 samples from
two cubic Bezier curves.  With very little labelled data the unconstrained point
head can emit locally looping sides.  Projecting an invalid side back onto the
same cubic family is therefore a target-consistent repair; valid raw polygons
are left unchanged.
"""

from typing import Optional, Tuple

import numpy as np
from shapely.geometry import LinearRing, Polygon


POLYGON_MODES = ("legacy", "float", "bezier_float")


def _as_polygon_points(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("Polygon points must have shape [N, 2]")
    if array.shape[0] < 6 or array.shape[0] % 2:
        raise ValueError("HierText polygons need an even number of at least six points")
    if not np.isfinite(array).all():
        raise ValueError("Polygon points contain NaN or infinity")
    return array


def is_usable_polygon(points: np.ndarray) -> bool:
    """Return whether points define one non-empty, positive-area polygon."""

    try:
        polygon = Polygon(points)
    except Exception:
        return False
    return bool(polygon.is_valid and not polygon.is_empty and polygon.area > 0)


def _fit_cubic_side(side: np.ndarray) -> np.ndarray:
    """Least-squares cubic fit with the two predicted endpoints held fixed."""

    count = side.shape[0]
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)
    basis = np.column_stack(
        (
            (1.0 - t) ** 3,
            3.0 * (1.0 - t) ** 2 * t,
            3.0 * (1.0 - t) * t**2,
            t**3,
        )
    )
    start = side[0]
    end = side[-1]
    residual = side - basis[:, :1] * start - basis[:, 3:] * end
    middle, _, _, _ = np.linalg.lstsq(basis[:, 1:3], residual, rcond=None)
    control = np.vstack((start, middle, end))
    return basis @ control


def project_polygon_sides_to_cubic(points: np.ndarray) -> np.ndarray:
    """Project each ordered half of a polygon onto a cubic Bezier curve."""

    array = _as_polygon_points(points)
    half = array.shape[0] // 2
    first = _fit_cubic_side(array[:half])
    second = _fit_cubic_side(array[half:])
    return np.vstack((first, second))


def clockwise(points: np.ndarray) -> np.ndarray:
    """Return the same ring in the evaluator's required clockwise order."""

    array = np.asarray(points, dtype=np.float64)
    if LinearRing(array).is_ccw:
        return array[::-1].copy()
    return array


def sanitize_hiertext_polygon(
    points: np.ndarray, mode: str = "bezier_float"
) -> Tuple[Optional[np.ndarray], str]:
    """Validate and optionally repair one HierText prediction.

    Returns ``(points, status)``.  ``points`` is ``None`` only when the polygon
    must be dropped.  The status is one of ``raw_valid``, ``bezier_repaired`` or
    ``dropped_invalid`` and is suitable for persistent evaluation counters.
    """

    if mode not in POLYGON_MODES:
        raise ValueError(f"Unknown HierText polygon mode {mode!r}; expected {POLYGON_MODES}")
    array = _as_polygon_points(points)
    if mode == "legacy":
        array = np.trunc(array)

    if is_usable_polygon(array):
        return clockwise(array), "raw_valid"

    if mode == "bezier_float":
        projected = project_polygon_sides_to_cubic(array)
        if is_usable_polygon(projected):
            return clockwise(projected), "bezier_repaired"

    return None, "dropped_invalid"
