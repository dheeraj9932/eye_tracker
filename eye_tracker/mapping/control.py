"""Relative-mode gaze cursor control.

Two behaviors, per the design:
1. Trackpad priority — if the cursor moved since our last warp, something
   else (trackpad/mouse) moved it, so eye control suspends for a cooldown.
2. Gaze box — predicted gaze on the full screen is clamped into a centered,
   scaled-down box (same aspect ratio). Position inside the box maps
   proportionally onto the whole screen: small comfortable eye movements
   cover the entire screen.
"""

from dataclasses import dataclass

from ..output.cursor import cursor_pos


@dataclass
class ControlState:
    last_warped: tuple[int, int] | None = None
    last_external: float = 0.0


class GazeCursorControl:
    def __init__(self, cfg: dict):
        c = cfg["control"]
        self.box_scale = c["box_scale"]
        self.cooldown_s = c["trackpad_cooldown_s"]
        self.threshold = c["external_move_threshold_px"]
        self.screen = cfg["screen"]
        w, h = self.screen["width"], self.screen["height"]
        self.box_w = int(w * self.box_scale)
        self.box_h = int(h * self.box_scale)
        self.box_x0 = (w - self.box_w) // 2
        self.box_y0 = (h - self.box_h) // 2
        self.state = ControlState()

    def trackpad_active(self, now_s: float) -> bool:
        """True while external input has the cursor (within cooldown)."""
        return (now_s - self.state.last_external) < self.cooldown_s

    def update(self, gaze_px: int, gaze_py: int, now_s: float) -> tuple[int, int] | None:
        """Feed one predicted gaze point. Returns cursor target to warp to,
        or None when eye control is suspended (trackpad active)."""
        actual = cursor_pos()
        st = self.state
        if st.last_warped is not None:
            dx = actual[0] - st.last_warped[0]
            dy = actual[1] - st.last_warped[1]
            if abs(dx) > self.threshold or abs(dy) > self.threshold:
                st.last_external = now_s
        if self.trackpad_active(now_s):
            return None

        u = (gaze_px - self.box_x0) / self.box_w
        v = (gaze_py - self.box_y0) / self.box_h
        u = min(max(u, 0.0), 1.0)
        v = min(max(v, 0.0), 1.0)
        target = (int(u * (self.screen["width"] - 1)), int(v * (self.screen["height"] - 1)))
        st.last_warped = target
        return target
