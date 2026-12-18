"""Cursor movement on Hyprland/Wayland via hyprctl.

Hyprland >= 0.55 uses Lua-based dispatching: the argument to
`hyprctl dispatch` is evaluated as `hl.dispatch(<lua expr>)`.
"""

import json
import subprocess


def move(px: int, py: int) -> None:
    subprocess.run(
        ["hyprctl", "dispatch", f"hl.dsp.cursor.move({{ x = {px}, y = {py} }})"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def cursor_pos() -> tuple[int, int]:
    """Current pointer position, e.g. '610, 540'."""
    out = subprocess.run(
        ["hyprctl", "cursorpos"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    x, y = out.replace(" ", "").split(",")
    return int(x), int(y)


def screen_size() -> dict:
    """Active monitor resolution from hyprctl."""
    out = subprocess.run(["hyprctl", "monitors", "-j"], check=True, capture_output=True, text=True)
    monitors = json.loads(out.stdout)
    m = monitors[0]
    return {"width": int(m["width"]), "height": int(m["height"])}
