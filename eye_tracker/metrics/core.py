"""Quantitative scoring for eye tracker performance.

Two phases, per gaze-research conventions (Salvucci & Goldberg 2000 for
accuracy/precision definitions; ISO 9241-411 for pointing throughput):

Calibration phase — fit quality:
  loo_error_px / _deg   leave-one-target-out cross-validated error
  coverage              fraction of requested samples passing quality gates
  rejection breakdown   why samples were rejected (blink, head turn, ...)

Demo phase — interaction quality (ground truth = target positions):
  accuracy              mean gaze-to-target distance at dwell scoring
  precision             RMS of consecutive gaze-point distances while
                        fixating (stability / jitter)
  time_to_target        seconds from target appearing to dwell scoring
  hit_rate              targets scored / targets shown

Angular units use screen diagonal + assumed viewing distance, so numbers
compare across devices.
"""

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from ..config import CONFIG_DIR

HISTORY_PATH = CONFIG_DIR / "metrics_history.json"

VIEWING_DISTANCE_CM = 60  # assumed; override per run if measured
DIAGONAL_IN = 15.6        # typical laptop; matches screen size detection loosely


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, cwd=Path(__file__).parents[2]
                              ).stdout.strip()
    except Exception:
        return "unknown"


def pixels_to_degrees(err_px: float, screen_px_diag: float) -> float:
    """Angular error given screen diagonal in pixels and nominal viewing distance."""
    diag_cm = math.hypot(DIAGONAL_IN, DIAGONAL_IN * 0.625) * 2.54  # 16:10-ish estimate
    px_per_cm = screen_px_diag / diag_cm
    dist_px = VIEWING_DISTANCE_CM * px_per_cm
    return math.degrees(2 * math.atan(err_px / (2 * dist_px)))


def calibration_metrics(samples, screen: dict) -> dict:
    """samples: list of (features, px, py). Leave-one-target-out error + coverage."""
    from ..mapping.model import fit_from_samples, GazeModel

    # group by target
    targets = {}
    for f, px, py in samples:
        targets.setdefault((px, py), []).append(f)
    if len(targets) < 3:
        return {"loo_mean_px": None}

    errs = []
    for point, feats in targets.items():
        others = [(f, px, py) for (px, py), fs in targets.items() if (px, py) != point
                  for f in fs]
        mapping = fit_from_samples(others, screen)
        model = GazeModel({"mapping": {k: mapping[k] for k in
                          ("coef_x", "coef_y", "feature_center", "feature_scale")},
                          "screen": mapping["screen"]})
        target = np.array(point)
        for f in feats:
            pred = np.array(model.predict(f))
            errs.append(float(np.hypot(*(pred - target))))

    n_req = 13 * 30
    return {
        "loo_mean_px": float(np.mean(errs)),
        "loo_max_px": float(np.max(errs)),
        "n_points": len(targets),
        "samples_total": len(samples),
        "coverage": len(samples) / n_req,
        "loo_mean_deg": pixels_to_degrees(float(np.mean(errs)),
                                          math.hypot(screen["width"], screen["height"])),
    }


def demo_metrics(events: list[dict], screen: dict) -> dict:
    """events: per-target dicts from the demo page (see stage_demo)."""
    diag = math.hypot(screen["width"], screen["height"])
    hits = [e for e in events if e["hit"]]
    if not hits:
        return {"hit_rate": 0.0, "n_targets": len(events)}

    acc_px = float(np.mean([e["final_err_px"] for e in hits]))

    # precision: RMS of consecutive within-dwell gaze displacements, averaged
    precs = []
    for e in hits:
        pts = np.array(e["gaze_path_px"])
        if len(pts) < 2:
            continue
        d = np.hypot(*np.diff(pts, axis=0).T)
        precs.append(float(np.sqrt(np.mean(d**2))))
    precision_px = float(np.mean(precs)) if precs else None

    ttts = [e["ttt_s"] for e in hits]
    return {
        "n_targets": len(events),
        "hit_rate": len(hits) / len(events),
        "accuracy_px": acc_px,
        "accuracy_deg": pixels_to_degrees(acc_px, diag),
        "precision_px": precision_px,
        "precision_deg": pixels_to_degrees(precision_px, diag) if precision_px else None,
        "time_to_target_s": float(np.median(ttts)),
        "time_to_target_p90_s": float(np.percentile(ttts, 90)),
    }


def save_run(phase: str, metrics: dict) -> None:
    """Append one scored run to the history file."""
    history = []
    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text())
    history.append({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": _git_hash(),
        "phase": phase,
        **metrics,
    })
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(history, indent=2))
    print(f"Metrics saved ({phase}) -> {HISTORY_PATH}")


def latest(phase: str | None = None) -> dict | None:
    if not HISTORY_PATH.exists():
        return None
    history = json.loads(HISTORY_PATH.read_text())
    for entry in reversed(history):
        if phase is None or entry["phase"] == phase:
            return entry
    return None
