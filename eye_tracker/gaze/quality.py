"""Sample quality gates — reject landmark frames not fit for calibration.

A calibration sample is only usable when:
- both eyes are open (no mid-blink frame)
- the face is close enough and not too far
- the head is not strongly turned (yaw), which shifts iris geometry
"""

from ..gaze.landmarks import LEFT_EYE, RIGHT_EYE, LEFT_IRIS, RIGHT_IRIS

EYE_OPEN_MIN = 0.06        # lid height / eye width; ~0.2 open, ~0 blink
EYE_DIST_MIN = 0.05        # inter-eye distance / frame width (too far away)
EYE_DIST_MAX = 0.35        # too close
YAW_MAX = 0.30             # |left eye width - right| / mean (head turn)


def _eye_metrics(landmarks, eye):
    outer, inner = landmarks[eye["outer"]], landmarks[eye["inner"]]
    top, bottom = landmarks[eye["top"]], landmarks[eye["bottom"]]
    width = abs(inner.x - outer.x)
    openness = abs(bottom.y - top.y) / max(width, 1e-6)
    return width, openness


def check(landmarks) -> str | None:
    """Return None if usable, else a short rejection reason."""
    lw, l_open = _eye_metrics(landmarks, LEFT_EYE)
    rw, r_open = _eye_metrics(landmarks, RIGHT_EYE)

    if min(l_open, r_open) < EYE_OPEN_MIN:
        return "blink/squint"
    if abs(l_open - r_open) > max(EYE_OPEN_MIN, 0.5 * min(l_open, r_open)):
        return "one eye closing"

    eye_dist = abs(landmarks[LEFT_IRIS[1]].x - landmarks[RIGHT_IRIS[1]].x)
    if eye_dist < EYE_DIST_MIN:
        return "too far from camera"
    if eye_dist > EYE_DIST_MAX:
        return "too close to camera"

    yaw = abs(lw - rw) / max((lw + rw) / 2, 1e-6)
    if yaw > YAW_MAX:
        return "head turned"
    return None
