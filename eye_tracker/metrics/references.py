"""Reference data: published performance of other eye trackers.

Values are *as reported* by vendors or papers, on their hardware and
protocols — not measured under one protocol. Treat as a comparison map,
not a controlled benchmark. Degrees assume each source's nominal setup.

Quality bar for the "respectable cloud" in the metric map:
  accuracy <= 3.0 deg, precision <= 1.5 deg, latency <= 150 ms
(what a remote webcam tracker must roughly achieve to be usable as a
mouse replacement; much stricter bars exist for research-grade IR systems)
"""

REFERENCE_BAR = {"accuracy_deg": 3.0, "precision_deg": 1.5, "latency_ms": 150}

REFERENCES = [
    {
        "name": "EyeLink 1000 Plus",
        "kind": "research IR tower, 2000 Hz",
        "accuracy_deg": 0.4, "precision_deg": 0.01, "latency_ms": 4,
        "source": "https://www.sr-research.com/eyelink-1000-plus/",
        "note": "best-in-class lab system; not webcam-comparable, included as the ceiling",
    },
    {
        "name": "Tobii Pro Spectrum",
        "kind": "research IR screen-mounted, 600 Hz",
        "accuracy_deg": 0.5, "precision_deg": 0.03, "latency_ms": 10,
        "source": "https://www.tobii.com/",
        "note": "high-end screen tracker",
    },
    {
        "name": "Tobii EyeX (consumer bar)",
        "kind": "consumer IR bar, ~90 Hz",
        "accuracy_deg": 1.0, "precision_deg": 0.5, "latency_ms": 30,
        "source": "https://web.archive.org/web/2016/tobii.com/eyeex/",
        "note": "archived consumer product; specs from vendor marketing",
    },
    {
        "name": "Pupil Core (webcam headset)",
        "kind": "head-mounted webcam + IR, 200 Hz",
        "accuracy_deg": 0.6, "precision_deg": 0.1, "latency_ms": 60,
        "source": "https://pupil-labs.com/products/core",
        "note": "head-mounted, so immune to head pose — not directly comparable to remote",
    },
    {
        "name": "WebGazer.js",
        "kind": "browser webcam remote",
        "accuracy_deg": 3.0, "precision_deg": 1.8, "latency_ms": 33,
        "source": "https://webgazer.cs.brown.edu/",
        "note": "~3 deg median error reported after calibration (Zhang et al. 2017); browser, 30 fps",
    },
    {
        "name": "OpenGazer",
        "kind": "linux webcam remote",
        "accuracy_deg": 2.5, "precision_deg": 1.5, "latency_ms": 66,
        "source": "https://github.com/opengazer/opengazer",
        "note": "classic open-source remote tracker; community-reported figures",
    },
    {
        "name": "MediaPipe IRIS (landmarks)",
        "kind": "webcam remote, landmark-based",
        "accuracy_deg": 5.0, "precision_deg": 2.0, "latency_ms": 33,
        "source": "https://arxiv.org/abs/2007.13137",
        "note": "iris landmark accuracy stated within ~5 deg; the raw ingredients we build on",
    },
    {
        "name": "iTracker / GazeCapture",
        "kind": "mobile front camera, CNN",
        "accuracy_deg": 3.2, "precision_deg": 2.5, "latency_ms": 100,
        "source": "https://gazecapture.csail.mit.edu/",
        "note": "CVPR 2016; error ~1.5 cm on phone, converted to approximate degrees",
    },
]
