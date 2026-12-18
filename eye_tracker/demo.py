"""The demo app: readiness check -> rigorous calibration -> validation -> demo page.

Run:  python -m eye_tracker.demo      (full flow)
      python -m eye_tracker.demo --no-demo-page   (stop after validation)
"""

import argparse
import random
import time

import numpy as np

from eye_tracker.capture.camera import Camera
from eye_tracker.config import load, save
from eye_tracker.gaze.landmarks import Landmarker
from eye_tracker.gaze.quality import check
from eye_tracker.mapping.calibrator import Calibrator
from eye_tracker.mapping.model import GazeModel, fit_from_samples, store_mapping
from eye_tracker.output.cursor import screen_size
from eye_tracker.ui.calibration_ui import CalibrationUI

ACCURACY_WARN_PX = 100  # above this mean validation error, offer recalibration
DEMO_RADIUS_PX = 60
DWELL_S = 0.8


def stage_ready(camera, landmarker, ui) -> bool:
    """Stage 0: instructions + live readiness check (10 good frames in a row)."""
    ui.show_info("eye_tracker — calibration", [
        "Sit 40–70 cm from the webcam, head roughly upright.",
        "Keep both eyes open. Don't move your head while sampling.",
        "You will look at 13 dots, one at a time.",
        "",
        "Checking camera + face…",
    ])
    good = 0
    t0 = time.time()
    while ui.open and time.time() - t0 < 20:
        frame = camera.read()
        if frame is None:
            ui.set_message("Camera not responding")
            ui.show_info("Camera problem", ["Close apps using the webcam (e.g. browser)", "and run again."])
            return False
        ts = time.time()
        landmarks = landmarker.detect(frame, int(ts * 1000) % (2**31))
        reason = check(landmarks) if landmarks else "no face"
        if reason is None:
            good += 1
            ui.set_message("Ready — starting calibration…")
        else:
            good = 0
            ui.set_message(f"Not ready: {reason}")
        ui.show_info("eye_tracker — calibration", [
            "Sit 40–70 cm from the webcam, head roughly upright.",
            "Keep both eyes open. Don't move your head while sampling.",
            "You will look at 13 dots, one at a time.",
            "",
            "Checking camera + face…",
        ])
        if good >= 10:
            return True
    return False


def stage_calibrate(calibrator, ui, cfg):
    samples = calibrator.run(ui)
    if samples is None:
        return None, None
    mapping = fit_from_samples(samples, cfg["screen"])
    store_mapping(cfg, mapping)
    from eye_tracker.metrics import core as metrics_core
    try:
        cal_metrics = metrics_core.calibration_metrics(samples, cfg["screen"])
        metrics_core.save_run("calibration", cal_metrics)
    except Exception as e:
        print(f"metric scoring skipped: {e}")
    return GazeModel(cfg), samples


def stage_validate(calibrator, model, ui) -> dict:
    result = calibrator.validate(model, ui)
    return calibrator.stats(result["errors_px"])


def stage_demo(camera, landmarker, model, control, smoother, ui, cfg):
    """Demo page: dwell on random targets to score. Esc ends, shows summary."""
    random.seed()
    score = 0
    errors: list[float] = []
    events: list[dict] = []
    target = None
    shown_t = None
    dwell_t0 = None
    path: list[tuple[int, int]] = []
    t0 = time.time()

    def new_target():
        x = random.randint(int(0.1 * ui.w), int(0.9 * ui.w))
        y = random.randint(int(0.1 * ui.h), int(0.9 * ui.h))
        return (x, y)

    def close_event(hit: bool, final_err_px: float | None = None):
        nonlocal score, dwell_t0, path
        if target is None:
            return
        events.append({
            "hit": hit,
            "ttt_s": (dwell_t0 - shown_t) if hit and dwell_t0 else None,
            "final_err_px": final_err_px,
            "gaze_path_px": path[:],
        })
        if hit:
            score += 1
        dwell_t0 = None
        path = []

    target = new_target()
    shown_t = time.time()
    while ui.open:
        frame = camera.read()
        if frame is None:
            continue
        ts = time.time()
        if ts - t0 > 120:  # demo ends by itself after 2 minutes
            break
        landmarks = landmarker.detect(frame, int(ts * 1000) % (2**31))
        gaze = None
        if landmarks is not None:
            from eye_tracker.gaze.features import extract

            feats = extract(landmarks)
            smoothed = smoother.filter(feats, ts)
            gx, gy = model.predict(smoothed)
            px, py = control.update(gx, gy, ts) or (gx, gy)
            gaze = (px, py)

            dist = float(np.hypot(px - target[0], py - target[1]))
            if dist <= DEMO_RADIUS_PX:
                errors.append(dist)
                path.append((px, py))
                if dwell_t0 is None:
                    dwell_t0 = ts
                if ts - dwell_t0 >= DWELL_S:
                    close_event(True, dist)
                    target = new_target()
                    shown_t = ts
            else:
                dwell_t0 = None

        dwell_frac = 0.0
        if dwell_t0 is not None:
            dwell_frac = (ts - dwell_t0) / DWELL_S
        mean_err = float(np.mean(errors)) if errors else None
        ui.show_demo(target, DEMO_RADIUS_PX, gaze, dwell_frac, score, mean_err)

    close_event(False, None)  # pending target counts as a miss

    # summary
    mean_err = float(np.mean(errors)) if errors else None
    lines = [f"Targets hit: {score}"]
    if mean_err is not None:
        lines.append(f"Average error inside targets: {mean_err:.0f} px")
    lines.append("Esc to close")
    ui.show_result("Demo finished", lines)
    ui.wait_for_keys({"Escape"}, timeout_s=15)

    from eye_tracker.metrics import core as metrics_core
    try:
        demo_stats = metrics_core.demo_metrics(events, cfg["screen"])
        metrics_core.save_run("demo", demo_stats)
    except Exception as e:
        print(f"metric scoring skipped: {e}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-demo-page", action="store_true", help="stop after validation")
    args = parser.parse_args(argv)

    cfg = load()
    cfg["screen"] = screen_size()

    camera = Camera(cfg["camera_index"], cfg["camera_width"], cfg["camera_height"])
    landmarker = Landmarker()
    ui = CalibrationUI(cfg["screen"]["width"], cfg["screen"]["height"])
    calibrator = Calibrator(camera, landmarker, cfg["screen"], cfg["samples_per_point"])

    try:
        if not stage_ready(camera, landmarker, ui):
            print("Readiness check failed.")
            return 1

        model, samples = stage_calibrate(calibrator, ui, cfg)
        if model is None:
            print("Calibration aborted.")
            return 1

        for attempt in range(2):
            stats = stage_validate(calibrator, model, ui)
            if not ui.open:
                return 1
            if stats["mean_px"] is None:
                break
            title = f"Accuracy: mean {stats['mean_px']:.0f} px, worst {stats['max_px']:.0f} px"
            if stats["mean_px"] > ACCURACY_WARN_PX and attempt == 0:
                ui.show_result(title, [
                    "Error is high. Press R to recalibrate,",
                    "or Enter to continue anyway.",
                ])
                key = ui.wait_for_keys({"r", "R", "Return", "KP_Enter"}, timeout_s=None)
                if not ui.open:
                    return 1
                if key in ("r", "R"):
                    model, samples = stage_calibrate(calibrator, ui, cfg)
                    if model is None:
                        return 1
                    continue
            else:
                ui.show_result(title, ["Press Enter to continue."])
                ui.wait_for_keys({"Return", "KP_Enter"}, timeout_s=20)
            break

        if not args.no_demo_page:
            from eye_tracker.gaze.smoothing import GazeSmoother
            from eye_tracker.mapping.control import GazeCursorControl

            smoother = GazeSmoother(4, min_cutoff=cfg["smoothing_min_cutoff"],
                                    beta=cfg["smoothing_beta"])
            control = GazeCursorControl(cfg)
            stage_demo(camera, landmarker, model, control, smoother, ui, cfg)
        # regenerate the metric map with any newly scored runs
        try:
            from eye_tracker.metrics.plot_gaze_map import plot
            plot()
        except Exception as e:
            print(f"metric map skipped: {e}")
        return 0
    finally:
        camera.release()
        if ui.open:
            ui.close()


if __name__ == "__main__":
    raise SystemExit(main())
