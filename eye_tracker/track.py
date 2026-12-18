"""Main loop: gaze -> smoothed prediction -> move the Hyprland cursor.

Relative mode: gaze clamped to a centered scaled-down box, cursor covers the
whole screen. Trackpad keeps priority: moving it suspends eye control briefly.

Run calibration first:  python -m eye_tracker.calibrate
Then track:             python -m eye_tracker.track

Keys in the preview window:  q = quit, p = panic (pause cursor control)
"""

import argparse
import time

import cv2

from eye_tracker.capture.camera import Camera
from eye_tracker.config import calibrated, load
from eye_tracker.gaze.features import extract
from eye_tracker.gaze.landmarks import Landmarker, LEFT_IRIS, RIGHT_IRIS
from eye_tracker.gaze.smoothing import GazeSmoother
from eye_tracker.mapping.control import GazeCursorControl
from eye_tracker.mapping.model import GazeModel
from eye_tracker.output import cursor

PANIC_KEYS = (ord("p"), ord("P"), 27)  # p / P / Esc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", default=True, help="show camera preview")
    parser.add_argument("--no-preview", dest="preview", action="store_false")
    parser.add_argument("--no-move", action="store_true", help="do not move the real cursor (dry run)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after N seconds (for testing)")
    args = parser.parse_args()

    cfg = load()
    if not calibrated(cfg):
        print("No calibration found. Run first:  .venv/bin/python -m eye_tracker.calibrate")
        return 1

    camera = Camera(cfg["camera_index"], cfg["camera_width"], cfg["camera_height"])
    landmarker = Landmarker()
    model = GazeModel(cfg)
    control = GazeCursorControl(cfg)
    smoother = GazeSmoother(len(cfg["mapping"]["coef_x"]),
                            min_cutoff=cfg["smoothing_min_cutoff"],
                            beta=cfg["smoothing_beta"])

    window = "eye_tracker (q quit, p pause)"
    paused = False
    start = time.time()
    frames, hits, fps_t = 0, 0, time.time()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            ts = time.time()
            frames += 1

            landmarks = landmarker.detect(frame, int(ts * 1000) % (2**31))
            if landmarks is None:
                if args.preview:
                    cv2.putText(frame, "PAUSED - face lost", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow(window, frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                continue

            feats = extract(landmarks)
            smoothed = smoother.filter(feats, ts)
            gx, gy = model.predict(smoothed)

            target = None if paused else control.update(gx, gy, ts)
            if target is not None:
                px, py = target
                if not args.no_move:
                    cursor.move(px, py)
                hits += 1
            else:
                # trackpad active or user pause: don't warp; show where gaze points
                px, py = gx, gy

            if args.preview:
                fw, fh = frame.shape[1], frame.shape[0]
                for iris in (LEFT_IRIS, RIGHT_IRIS):
                    for i in iris:
                        p = landmarks[i]
                        cv2.circle(frame, (int(p.x * fw), int(p.y * fh)), 2, (0, 255, 0), -1)
                # draw gaze box (scaled-down screen, centered) on preview
                bw, bh = control.box_w, control.box_h
                bx0, by0 = control.box_x0, control.box_y0
                cv2.rectangle(frame, (int(bx0 / cfg["screen"]["width"] * fw),
                                      int(by0 / cfg["screen"]["height"] * fh)),
                              (int((bx0 + bw) / cfg["screen"]["width"] * fw),
                               int((by0 + bh) / cfg["screen"]["height"] * fh)),
                              (255, 200, 0), 1)
                cv2.circle(frame, (int(px / cfg["screen"]["width"] * fw),
                                   int(py / cfg["screen"]["height"] * fh)), 6, (0, 0, 255), -1)
                mode = "PAUSED" if paused else ("trackpad" if target is None else "gaze")
                cv2.putText(frame, f"{mode}  cursor ({px},{py})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in PANIC_KEYS:
                    paused = not paused

            if args.seconds and time.time() - start > args.seconds:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    dt = time.time() - fps_t
    if dt > 0:
        print(f"frames={frames} cursor_updates={hits} fps={frames / dt:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
