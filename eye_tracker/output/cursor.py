"""Cursor movement on Hyprland/Wayland via hyprctl."""

import subprocess


def move(px: int, py: int) -> None:
    subprocess.run(
        ["hyprctl", "dispatch", "movecursor", str(px), str(py)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def screen_size() -> dict:
    """Active monitor resolution from hyprctl."""
    out = subprocess.run(["hyprctl", "monitors", "-j"], check=True, capture_output=True, text=True)
    import json

    monitors = json.loads(out.stdout)
    m = monitors[0]
    return {"width": int(m["width"]), "height": int(m["height"])}
