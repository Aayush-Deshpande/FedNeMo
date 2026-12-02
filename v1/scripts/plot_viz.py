"""Render visualizations from the extracted FedNeMo audit data.

Run scripts/extract_viz_data.py first, then this. Saves PNGs to
v1/docs/evidence/viz/. Nothing here is mocked - all values come from
the logged run (5 clients x 4 rounds).

Figures:
  1. per_client_loss.png   - per-step loss curves, one line per client
                             (log-y; concatenated across the 4 rounds)
  2. loss_surface_3d.png    - real 20-point scatter: 2 PCA components of the
                             end-of-round LoRA weights (X/Y) vs loss_end (Z),
                             with a lightly interpolated surface for context.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed; save to file
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

V1 = Path(__file__).resolve().parent.parent
VIZ = V1 / "docs" / "evidence" / "viz"

with open(VIZ / "viz_data.json", "r", encoding="utf-8") as f:
    DATA = json.load(f)

NUM_CLIENTS = DATA["meta"]["num_clients"]
COLORS = plt.cm.viridis(np.linspace(0, 0.9, NUM_CLIENTS))


def plot_loss_curves() -> None:
    steps = DATA["loss_steps"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for c in range(NUM_CLIENTS):
        pts = [s for s in steps if s["client"] == c]
        pts.sort(key=lambda s: (s["round"], s["step"]))
        y = [max(s["loss"], 1e-7) for s in pts]  # clamp for log scale
        x = list(range(len(y)))
        ax.plot(x, y, color=COLORS[c], linewidth=1.1, label=f"client {c}")
    ax.set_yscale("log")
    ax.set_xlabel("training step (concatenated across 4 rounds)")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("FedNeMo per-client training loss (5 non-IID clients, 4 rounds)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out = VIZ / "per_client_loss.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


def plot_loss_surface() -> None:
    pts = DATA["loss_surface_points"]
    x = np.array([p["pca1"] for p in pts])
    y = np.array([p["pca2"] for p in pts])
    z = np.array([max(p["loss_end"], 1e-7) for p in pts])
    zlog = np.log10(z)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # light triangulated surface for context (interpolation between real points)
    try:
        ax.plot_trisurf(x, y, zlog, cmap="viridis", alpha=0.45, linewidth=0.2)
    except Exception as e:  # too few points / degenerate triangulation
        print(f"trisurf skipped: {e}")

    # real measured points, colored per client
    for c in range(NUM_CLIENTS):
        idx = [i for i, p in enumerate(pts) if p["client"] == c]
        ax.scatter(x[idx], y[idx], zlog[idx], color=COLORS[c],
                   s=55, depthshade=True, label=f"client {c}")

    ax.set_xlabel("PCA-1 of LoRA weights")
    ax.set_ylabel("PCA-2 of LoRA weights")
    ax.set_zlabel("log10(end-of-round loss)")
    ax.set_title("FedNeMo loss landscape (20 real snapshots: 5 clients x 4 rounds)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = VIZ / "loss_surface_3d.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_loss_curves()
    plot_loss_surface()
    ev = DATA["meta"]["pca_explained_variance_ratio"]
    print(f"PCA explained variance: PC1={ev[0]:.1%}, PC2={ev[1]:.1%}")
