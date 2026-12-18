"""Gaze features -> screen coordinates.

Ridge regression over centered/scaled features. Coefficients are fitted once
during calibration and stored in config.json.
"""

import numpy as np

from ..config import load, save


class GazeModel:
    def __init__(self, cfg: dict):
        m = cfg["mapping"]
        self.screen = cfg["screen"]
        self._coef_x = np.array(m["coef_x"], dtype=np.float64) if m["coef_x"] else None
        self._coef_y = np.array(m["coef_y"], dtype=np.float64) if m["coef_y"] else None
        self._center = np.array(m["feature_center"], dtype=np.float64) if m["feature_center"] else None
        self._scale = np.array(m["feature_scale"], dtype=np.float64) if m["feature_scale"] else None

    def ready(self) -> bool:
        return self._coef_x is not None

    def predict(self, features) -> tuple[int, int]:
        """Feature vector -> (px, py) inside screen bounds."""
        z = (np.asarray(features, dtype=np.float64) - self._center) / self._scale
        z = np.append(z, 1.0)  # intercept
        x = float(z @ self._coef_x)
        y = float(z @ self._coef_y)
        px = int(np.clip(x, 0, self.screen["width"] - 1))
        py = int(np.clip(y, 0, self.screen["height"] - 1))
        return px, py


def fit(features: np.ndarray, targets: np.ndarray, lam: float = 1e-4) -> dict:
    """Fit ridge mapping. features: (n, d), targets: (n,) -> coefficient dict."""
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-9] = 1.0
    z = (features - center) / scale
    z = np.column_stack([z, np.ones(len(z))])  # intercept
    d = z.shape[1]
    reg = lam * np.eye(d)
    reg[-1, -1] = 0.0  # don't penalize intercept
    coef = np.linalg.solve(z.T @ z + reg, z.T @ targets)
    return {
        "coef": coef.tolist(),  # includes intercept as last element
        "feature_center": center.tolist(),
        "feature_scale": scale.tolist(),
    }


def fit_from_samples(samples: list[tuple[np.ndarray, int, int]], screen: dict) -> dict:
    """samples: list of (features, px, py). Returns mapping section for config."""
    feats = np.array([s[0] for s in samples])
    xs = np.array([s[1] for s in samples], dtype=np.float64)
    ys = np.array([s[2] for s in samples], dtype=np.float64)
    fx = fit(feats, xs)
    fy = fit(feats, ys)
    return {
        "coef_x": fx["coef"],
        "coef_y": fy["coef"],
        "feature_center": fx["feature_center"],
        "feature_scale": fx["feature_scale"],
        "screen": screen,
    }


def store_mapping(cfg: dict, mapping: dict) -> dict:
    cfg["mapping"] = mapping
    cfg["screen"] = mapping["screen"]
    save(cfg)
    return cfg
