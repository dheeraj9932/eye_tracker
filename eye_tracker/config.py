"""Load/save user configuration (calibration, screen size).

Config lives in ~/.config/eye_tracker/config.json (XDG Base Directory spec),
never in the repository.
"""

import json
import os
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "eye_tracker"
CONFIG_PATH = CONFIG_DIR / "config.json"

DEFAULTS = {
    "camera_index": 0,
    "camera_width": 640,
    "camera_height": 480,
    "samples_per_point": 30,
    "smoothing_min_cutoff": 1.0,
    "smoothing_beta": 0.007,
    "screen": {"width": 1920, "height": 1080},
    "control": {
        # Gaze drives the cursor in "relative mode": predicted gaze is clamped
        # into a centered box (scale down of the screen, same aspect ratio),
        # and position inside the box maps proportionally to the whole screen.
        "box_scale": 0.35,
        # After an external cursor movement (trackpad/mouse), eye control
        # stays suspended this many seconds so the trackpad keeps priority.
        "trackpad_cooldown_s": 1.5,
        # Pixels of unexpected cursor movement that count as external input.
        "external_move_threshold_px": 6,
    },
    # Ridge coefficients for x and y; fitted during calibration.
    "mapping": {"coef_x": None, "coef_y": None, "feature_center": None, "feature_scale": None},
}


def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_PATH.exists():
        user = json.loads(CONFIG_PATH.read_text())
        cfg.update(user)
    return cfg


def save(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def calibrated(cfg: dict) -> bool:
    m = cfg["mapping"]
    return all(m.get(k) is not None for k in ("coef_x", "coef_y", "feature_center", "feature_scale"))
