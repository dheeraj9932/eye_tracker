"""Calibrate and save the mapping, without the demo page.

Thin wrapper over the demo flow:  python -m eye_tracker.calibrate
"""

import sys

from eye_tracker.demo import main

if __name__ == "__main__":
    raise SystemExit(main(["--no-demo-page"]))
