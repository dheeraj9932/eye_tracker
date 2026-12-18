"""Run 9-point gaze calibration and save the mapping to config.json."""

import argparse
import time

from eye_tracker.capture.camera import Camera
from eye_tracker.config import load, save
from eye_tracker.gaze.features import extract
from eye_tracker.gaze.landmarks import Landmarker
from eye_tracker.gaze.smoothing import GazeSmoother
from eye_tracker.mapping.model import fit_from_samples, store_mapping
from eye_tracker.output.cursor import screen_size
from eye_tracker.ui.calibration_ui import CalibrationUI, GRID

COUNTDOWN_S = 1.5  # time to find and fixate each dot before sampling
SETTLE_S = 0.4  # samples ignored after the dot appears (saccade in flight)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=None, help="samples per dot (default from config)")
    args = parser.parse_args()

    cfg = load()
    n_samples = args.samples or cfg["samples_per_point"]
    if args.samples:
        cfg["samples_per_point"] = args.samples
        save(cfg)

    cfg["screen"] = screen_size()
    print(f"Screen: {cfg['screen']['width']}x{cfg['screen']['height']}")

    camera = Camera(cfg["camera_index"], cfg["camera_width"], cfg["camera_height"])
    landmarker = Landmarker()
    ui = CalibrationUI(cfg["screen"]["width"], cfg["screen"]["height"])
    samples: list[tuple] = []

    try:
        for i, (fx, fy) in enumerate(GRID):
            ui.show_point(fx, fy, f"Look at the dot ({i + 1}/9)")
            t0 = time.time()
            while time.time() - t0 < COUNTDOWN_S:
                ui.pump()
                camera.read()
                if not ui.open:
                    return 1

            target_px = (int(fx * cfg["screen"]["width"]), int(fy * cfg["screen"]["height"]))
            got = 0
            while got < n_samples:
                if not ui.open:
                    return 1
                frame = camera.read()
                if frame is None:
                    continue
                ts = time.time()
                landmarks = landmarker.detect(frame, int(ts * 1000) % (2**31))
                if landmarks is None:
                    ui.show_point(fx, fy, "No face seen — stay in front of the camera")
                    continue
                feats = extract(landmarks)
                if ts - t0 >= SETTLE_S:
                    samples.append((feats, *target_px))
                    got += 1
                label = f"Sampling {got}/{n_samples}"
                if got % 5 == 0:
                    ui.show_point(fx, fy, label)
                ui.pump()

        mapping = fit_from_samples(samples, cfg["screen"])
        store_mapping(cfg, mapping)
        ui.close()
        print("Calibration saved.")
        return 0
    finally:
        camera.release()
        if ui.open:
            ui.close()


if __name__ == "__main__":
    raise SystemExit(main())
