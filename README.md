# eye_tracker

Webcam-based eye tracking for Linux — control your mouse cursor with your gaze. Built for Hyprland on Wayland.

## What it does

- Moves the mouse cursor to wherever you look, using a standard webcam
- Triggers clicks with a keyboard key (e.g. Caps Lock) while your gaze aims — most reliable click method
- No special hardware required: just a webcam

## How it works

1. **Gaze estimation** — MediaPipe FaceMesh with refined iris landmarks extracts iris position relative to eye corners from the webcam feed
2. **Calibration** — a one-time 9-point calibration screen (you look at dots); a regression maps iris features to screen coordinates, saved to `config.json`
3. **Smoothing** — a One Euro filter removes jitter so the cursor stays stable
4. **Cursor control** — `hyprctl dispatch movecursor x y` moves the pointer natively on Hyprland, no X11 dependency
5. **Clicks** — a Hyprland keybind calls a small click command backed by `ydotool`

## Project layout

```
eye_tracker/
  gaze/            # capture, landmarks, feature extraction, mapping, smoothing
  calibrate.py     # fullscreen 9-dot calibration
  track.py         # main loop: gaze -> cursor position
  click.sh         # ydotool click wrapper, called by keybind
  config.json      # calibration coefficients
```

## Tech stack

Python 3, OpenCV, MediaPipe, NumPy, scikit-learn, tkinter

## Limitations

Webcam gaze accuracy is roughly ±1–2 cm on screen. Good for clicking buttons, links, and large targets — not for pixel-precise work. Smoothing trades speed for stability.

## Setup (planned)

- `ydotool` installed with uinput permission
- One Hyprland keybind line for clicks

## Roadmap

- [x] Repository setup
- [ ] Gaze estimation via MediaPipe FaceMesh + iris landmarks
- [ ] 9-point calibration
- [ ] Cursor control via `hyprctl dispatch movecursor`
- [ ] Click support via Hyprland keybind + ydotool
