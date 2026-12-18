"""Normalized gaze features from face landmarks.

Each eye contributes an iris position relative to the eye's bounding corners,
divided by eye size — this cancels head position and camera distance to first
order.
"""

import numpy as np

from .landmarks import LEFT_EYE, RIGHT_EYE, LEFT_IRIS, RIGHT_IRIS

FEATURES = 4  # (fx_left, fy_left, fx_right, fy_right)


def _iris_center(landmarks, indices) -> tuple[float, float]:
    xs = [landmarks[i].x for i in indices]
    ys = [landmarks[i].y for i in indices]
    return float(np.mean(xs)), float(np.mean(ys))


def _eye_region(landmarks, eye: dict) -> tuple[float, float, float, float]:
    """cx, cy, width, height of the eye opening, in normalized coords."""
    outer, inner = landmarks[eye["outer"]], landmarks[eye["inner"]]
    top, bottom = landmarks[eye["top"]], landmarks[eye["bottom"]]
    cx = (outer.x + inner.x) / 2
    cy = (outer.y + inner.y) / 2
    width = abs(inner.x - outer.x)
    height = abs(bottom.y - top.y)
    return cx, cy, max(width, 1e-6), max(height, 1e-6)


def extract(landmarks) -> np.ndarray:
    """478 landmarks -> feature vector of shape (4,)."""
    features = []
    for iris_idx, eye in ((LEFT_IRIS, LEFT_EYE), (RIGHT_IRIS, RIGHT_EYE)):
        ix, iy = _iris_center(landmarks, iris_idx)
        cx, cy, w, h = _eye_region(landmarks, eye)
        features.append((ix - cx) / w)
        features.append((iy - cy) / h)
    return np.array(features, dtype=np.float64)
