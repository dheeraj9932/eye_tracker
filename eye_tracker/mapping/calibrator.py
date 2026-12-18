"""Calibration session logic: point sets, sample collection, fitting, validation.

Deliberately UI-free: the demo shell owns screens and pumps events; this
module owns what makes calibration *rigorous*:

- 13 randomized target points (randomized order defeats gaze anticipation)
- quality-gated samples (blinks, squints, head turns never enter the fit)
- per-point coverage check (a point that can't get enough good samples is
  retried, not silently fitted on too little data)
- validation pass against the fitted model, reporting error in pixels
"""

import random
import time

import numpy as np

from ..gaze.features import extract
from ..gaze.quality import check

# 13-point layout: screen frame + center + inner diamond
POINTS = [
    (0.06, 0.06), (0.5, 0.06), (0.94, 0.06),
    (0.06, 0.5), (0.94, 0.5),
    (0.06, 0.94), (0.5, 0.94), (0.94, 0.94),
    (0.5, 0.5),
    (0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7),
]

SETTLE_S = 0.5        # ignore samples right after the dot appears
SAMPLE_TIMEOUT_S = 8.0  # give up on a point and re-queue it
MAX_PASSES_PER_POINT = 3


class Calibrator:
    def __init__(self, camera, landmarker, screen: dict, n_samples: int = 30):
        self.camera = camera
        self.landmarker = landmarker
        self.screen = screen
        self.n_samples = n_samples

    def _next_feature(self, ui):
        """Read one frame -> (features, ts) for a quality-passing frame, else None.
        Pumps the UI while waiting."""
        frame = self.camera.read()
        if frame is None:
            return None
        ts = time.time()
        landmarks = self.landmarker.detect(frame, int(ts * 1000) % (2**31))
        if landmarks is None:
            ui.set_message("No face seen — sit centered in front of the camera")
            ui.pump()
            return None
        reason = check(landmarks)
        if reason is not None:
            ui.set_message(f"Quality: {reason} — hold still, eyes open")
            ui.pump()
            return None
        ui.set_message("")
        return extract(landmarks), ts

    def collect_at(self, fx: float, fy: float, ui, deadline_s: float = SAMPLE_TIMEOUT_S):
        """Collect good samples at one screen point. Returns list of feature
        vectors (possibly fewer than requested on persistent failure)."""
        ui.show_point(fx, fy, "Look at the dot")
        t0 = time.time()
        samples = []
        while time.time() - t0 < deadline_s:
            if not ui.open:
                return samples
            got = self._next_feature(ui)
            if got is None:
                continue
            feats, ts = got
            if ts - t0 >= SETTLE_S:
                samples.append(feats)
                ui.show_point(fx, fy, f"Sampling {len(samples)}/{self.n_samples}")
            if len(samples) >= self.n_samples:
                break
        return samples

    def run(self, ui, progress=lambda i, n, msg: None) -> list[tuple[np.ndarray, int, int]] | None:
        """Calibrate over all 13 points with coverage retry. Returns samples
        or None if the UI was closed."""
        queue = POINTS[:]
        random.shuffle(queue)
        samples = []
        total = len(POINTS)
        failures: dict[tuple, int] = {}
        while queue:
            point = queue.pop(0)
            progress(total - len(queue), total, f"point {total - len(queue)}/{total}")
            got = self.collect_at(*point, ui)
            if not ui.open:
                return None
            if len(got) >= int(0.8 * self.n_samples):
                target = (int(point[0] * self.screen["width"]), int(point[1] * self.screen["height"]))
                samples.extend((f, *target) for f in got)
            else:
                failures[point] = failures.get(point, 0) + 1
                if failures[point] >= MAX_PASSES_PER_POINT:
                    print(f"Giving up on point {point} after {failures[point]} tries")
                    continue
                queue.append(point)  # retry later
        return samples

    def validate(self, model, ui) -> dict:
        """Second pass at random points: predict with the fitted model and
        measure error in pixels."""
        points = POINTS[:]
        random.shuffle(points)
        errors = []
        for i, (fx, fy) in enumerate(points):
            ui.show_point(fx, fy, f"Validation {i + 1}/{len(points)} — keep looking")
            t0 = time.time()
            while time.time() - t0 < SETTLE_S + 0.4:
                if not ui.open:
                    return {"errors_px": errors}
                ui.pump()
            target = np.array([fx * self.screen["width"], fy * self.screen["height"]])
            got = self._next_feature(ui)
            if got is None:
                continue
            feats, _ = got
            gx, gy = model.predict(feats)
            errors.append(float(np.hypot(gx - target[0], gy - target[1])))
        return {"errors_px": errors}

    @staticmethod
    def stats(errors_px: list[float]) -> dict:
        if not errors_px:
            return {"mean_px": None, "max_px": None, "n": 0}
        a = np.array(errors_px)
        return {
            "mean_px": float(a.mean()),
            "max_px": float(a.max()),
            "n": len(a),
        }
