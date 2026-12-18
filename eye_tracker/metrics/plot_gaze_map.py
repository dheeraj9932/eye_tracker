"""Metric map: project all trackers (ours + references) into 2D with t-SNE.

Green dots = reference trackers meeting the quality bar (accuracy <= 3 deg,
precision <= 1.5 deg, latency <= 150 ms) — the "respectable cloud".
Gray dots = reference trackers below the bar.
Red star  = our tracker's latest scored run.
Orange    = our tracker's history trail, so future changes show movement.

Honest caveat, printed and shown on the plot: with ~10 reference points,
t-SNE layout is illustrative — it shows who clusters with whom, not
statistically rigorous distances. Values come from heterogeneous sources
(see references.py).
"""

import argparse
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).parents[2]
OUT_PATH = REPO_ROOT / "docs" / "gaze_metric_map.png"

FEATURES = ["accuracy_deg", "precision_deg", "latency_ms"]


def _vector(entry: dict) -> list[float] | None:
    vals = [entry.get(f) for f in FEATURES]
    return vals if all(v is not None for v in vals) else None


def build_matrix():
    """Returns (names, kinds, matrix, roles) where roles[i] is one of
    'cloud' (reference, meets bar), 'off' (reference, below bar),
    'ours' (latest run), 'history' (older scored runs)."""
    from .references import REFERENCES, REFERENCE_BAR
    from . import core
    import json

    def role_for(v):
        return "cloud" if (v[0] <= REFERENCE_BAR["accuracy_deg"]
                           and v[1] <= REFERENCE_BAR["precision_deg"]
                           and v[2] <= REFERENCE_BAR["latency_ms"]) else "off"

    names, kinds, rows, roles = [], [], [], []
    for ref in REFERENCES:
        v = _vector(ref)
        if v is None:
            continue
        names.append(ref["name"])
        kinds.append(ref["kind"])
        rows.append(v)
        roles.append(role_for(v))

    if core.HISTORY_PATH.exists():
        history = [e for e in json.loads(core.HISTORY_PATH.read_text())
                   if _vector(e) is not None]
        # older runs first, latest last
        for i, e in enumerate(history):
            is_latest = i == len(history) - 1
            names.append("eye_tracker (latest)" if is_latest else "eye_tracker (older run)")
            kinds.append("webcam remote, Hyprland")
            rows.append(_vector(e))
            roles.append("ours" if is_latest else "history")

    return names, kinds, np.array(rows, dtype=float), roles


def plot(out_path: Path = OUT_PATH, show: bool = False):
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, kinds, X, roles = build_matrix()
    n = len(X)
    if n < 5:
        print("Not enough reference points for a meaningful map.")
        return None

    # log-scale latency (spans 4 ms .. 100 ms), then min-max normalize
    Xs = X.copy()
    Xs[:, 2] = np.log10(Xs[:, 2] + 1)
    Xs = (Xs - Xs.min(axis=0)) / (Xs.max(axis=0) - Xs.min(axis=0) + 1e-9)

    perplexity = min(5, n - 1)
    emb = TSNE(n_components=2, perplexity=perplexity, random_state=0,
               init="pca", learning_rate="auto").fit_transform(Xs)

    STYLE = {
        "cloud": ("#2ca02c", "o", 90, "#1a6b1a"),
        "off": ("#aaaaaa", "o", 60, "#666666"),
        "ours": ("#d62728", "*", 350, "#d62728"),
        "history": ("#ff7f0e", "s", 40, "#ff7f0e"),
    }
    fig, ax = plt.subplots(figsize=(10, 7))
    for i in range(n):
        color, marker, size, tcolor = STYLE[roles[i]]
        ax.scatter(*emb[i], c=color, marker=marker, s=size, zorder=3)
        ax.annotate(names[i], emb[i], textcoords="offset points", xytext=(8, 5),
                    fontsize=9, color=tcolor)

    n_green = sum(1 for r in roles if r == "cloud")
    ax.set_title(
        "Gaze tracker metric map (t-SNE of accuracy, precision, latency)\n"
        f"green = meets quality bar ({n_green}/{n}) · red star = latest run here · "
        "orange squares = older runs · layout illustrative, sources differ in hardware",
        fontsize=10,
    )
    ax.set_xlabel("metric-space direction 1 (t-SNE)")
    ax.set_ylabel("metric-space direction 2 (t-SNE)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print(f"Metric map saved -> {out_path}")
    if show:
        plt.show()
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.parse_args()
    plot()
