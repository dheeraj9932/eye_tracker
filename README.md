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
  eye_tracker/
    capture/         # camera frames
    gaze/            # landmarks, iris features, quality gates, smoothing
    mapping/         # calibration, regression model, cursor control logic
    output/          # hyprctl cursor/click actions
    ui/              # fullscreen tkinter screens
    metrics/         # scoring, reference data, t-SNE metric map
    demo.py          # readiness -> calibration -> validation -> demo page
    track.py         # main loop: gaze -> cursor position
    calibrate.py     # calibration without the demo page
  docs/              # generated metric map
  models/            # MediaPipe model file (gitignored)
```

## Tech stack

Python 3, OpenCV, MediaPipe, NumPy, scikit-learn, tkinter

## Limitations

Webcam gaze accuracy is roughly ±1–2 cm on screen. Good for clicking buttons, links, and large targets — not for pixel-precise work. Smoothing trades speed for stability.

## Measuring performance — the metrics

Eye tracker quality is **not one number**. This project scores itself on these, and every scored run is stored in `~/.config/eye_tracker/metrics_history.json` with the git commit hash — so after any change, rerun the demo and compare.

### Calibration phase (is the fit any good?)

| Metric | Definition | What it tells you |
|---|---|---|
| **LOO error** | leave-one-target-out cross-validation: refit the mapping without one target's samples, predict that target, measure the error; repeat for all 13 targets | The real calibration score. Unlike plain residuals, it catches overfitting |
| **LOO max error** | worst LOO error | Localized failures (e.g. corners systematically wrong) |
| **Coverage** | good samples collected / samples requested | Data quality: gates reject blinks, squints, head turns |
| **Validation error** | second pass on unseen random targets: predicted vs true position | The honest end-to-end accuracy of the calibration |

### Demo phase (can you actually control things?)

| Metric | Definition | What it tells you |
|---|---|---|
| **Accuracy** | mean gaze-to-target distance (px and °) at the moment of scoring | Where the cursor lands vs where you look |
| **Precision** | RMS of consecutive gaze-point displacements while fixating (px and °) | Stability/jitter. Good accuracy + bad precision = "right place, wobbling" |
| **Time-to-target** | seconds from target appearing to dwell scoring (median, p90) | Speed |
| **Hit rate** | targets scored / targets shown | Capture-ability |
| **Throughput** | ISO 9241-411 effective index of difficulty / movement time | Planned at level 3; lets gaze be compared with mouse/trackpad in one number |
| **End-to-end latency** | eye movement → cursor reaction time | Planned; measured with a target-step paradigm. Bounded below by camera fps + inference |

Angular units (°) normalize across devices: `deg = 2·atan(err_px / (2·viewing_distance_px))`, assuming 60 cm viewing distance and a ~15.6″ screen.

### The quality bar

A remote webcam tracker is *respectable* for mouse-replacement duty when roughly:

```
accuracy ≤ 3.0°   precision ≤ 1.5°   latency ≤ 150 ms
```

### Metric map — how we compare with other trackers

After every scored run, `python -m eye_tracker.metrics.plot_gaze_map` regenerates `docs/gaze_metric_map.png`: all trackers (published references + our scored runs) projected into 2D with t-SNE over the metric vector `[accuracy, precision, latency]`.

- **Green dots** — reference trackers meeting the quality bar (the "respectable cloud")
- **Gray dots** — reference trackers below the bar
- **Red star** — our latest scored run
- **Orange squares** — our older runs: future modifications show as movement on this map

![Gaze tracker metric map](docs/gaze_metric_map.png)

**Honest caveats:** reference values are *as reported* by vendors/papers on their hardware and protocols — they are a comparison map, not a controlled benchmark. With ~10 reference points the t-SNE layout is illustrative, not statistically rigorous. Latency is log-scaled before projection.

Sources for reference numbers: [SR Research EyeLink](https://www.sr-research.com/eyelink-1000-plus/), [Tobii](https://www.tobii.com/), [Pupil Labs](https://pupil-labs.com/products/core), [WebGazer.js](https://webgazer.cs.brown.edu/) (Zhang et al. 2017), [OpenGazer](https://github.com/opengazer/opengazer), [MediaPipe IRIS](https://arxiv.org/abs/2007.13137), [GazeCapture/iTracker](https://gazecapture.csail.mit.edu/). Canonical metric definitions: Salvucci & Goldberg 2000 (accuracy/precision), ISO 9241-411 (throughput).

## Setup (planned)

- `ydotool` installed with uinput permission
- One Hyprland keybind line for clicks

## Roadmap

- [x] Repository setup
- [x] Gaze estimation via MediaPipe FaceLandmarker + iris landmarks
- [x] 13-point randomized, quality-gated calibration + validation pass
- [x] Cursor control via `hyprctl` Lua dispatch (relative-mode gaze box, trackpad priority)
- [x] Quantitative metrics + metric map vs published trackers
- [ ] Click support via Hyprland keybind + ydotool
- [ ] Throughput (ISO 9241-411) and end-to-end latency measurement
