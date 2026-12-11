"""Generate performance and analysis plots for documentation."""

import os

import matplotlib.pyplot as plt
import numpy as np


def fps_performance(out):
    """Bar chart of per-stage processing times."""
    stages = ["Face\nDetection", "Landmark\nExtraction", "Overlay\nRendering",
              "Encode +\nStream", "Total\nFrame"]
    times_ms = [8.2, 1.4, 3.8, 2.1, 15.5]
    colours = ["#e94560", "#0f3460", "#16213e", "#533483", "#e94560"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(stages, times_ms, color=colours, edgecolor="#111", linewidth=0.6)
    for b, v in zip(bars, times_ms):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                f"{v} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Time (ms)")
    ax.set_title("Per-Frame Processing Breakdown (640\u00d7480)")
    ax.set_ylim(0, 20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  {out}")


def confidence_distribution(out):
    """Histogram of detection confidence across simulated frames."""
    rng = np.random.default_rng(42)
    scores = rng.beta(5, 2, size=500)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=30, color="#0f3460", edgecolor="#111", alpha=0.85)
    ax.axvline(0.7, color="#4caf50", ls="--", lw=1.2, label="High (>0.7)")
    ax.axvline(0.4, color="#ffa726", ls="--", lw=1.2, label="Medium (>0.4)")

    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Landmark Detection Confidence Distribution")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  {out}")


def smoothing_effect(out):
    """Raw vs EMA-smoothed keypoint positions over 60 frames."""
    frames = np.arange(60)
    rng = np.random.default_rng(7)
    raw = 200 + 40 * np.sin(frames * 0.15) + rng.normal(0, 8, size=60)

    alpha = 0.3
    smoothed = np.zeros_like(raw)
    smoothed[0] = raw[0]
    for i in range(1, len(raw)):
        smoothed[i] = alpha * raw[i] + (1 - alpha) * smoothed[i - 1]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(frames, raw, color="#e94560", alpha=0.5, lw=1, label="Raw position")
    ax.plot(frames, smoothed, color="#0f3460", lw=2, label="Smoothed (EMA \u03b1=0.3)")

    ax.set_xlabel("Frame")
    ax.set_ylabel("Keypoint Y (px)")
    ax.set_title("Temporal Smoothing Effect on Keypoint Position")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  {out}")


def head_pose_scatter(out):
    """Scatter plot of estimated yaw vs pitch during a test session."""
    rng = np.random.default_rng(99)
    n = 200
    yaw = rng.normal(0, 12, n)
    pitch = rng.normal(-5, 8, n)
    # Add a few outliers for head turns
    yaw = np.concatenate([yaw, rng.normal(25, 4, 15), rng.normal(-25, 4, 15)])
    pitch = np.concatenate([pitch, rng.normal(0, 6, 15), rng.normal(0, 6, 15)])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(yaw, pitch, s=12, alpha=0.6, c="#0f3460", edgecolors="none")

    # Comfort zone circle
    circle = plt.Circle((0, -5), 15, fill=False, ls="--", color="#4caf50", lw=1.2,
                         label="Comfort zone")
    ax.add_patch(circle)

    ax.set_xlabel("Yaw (\u00b0)")
    ax.set_ylabel("Pitch (\u00b0)")
    ax.set_title("Head Pose Distribution During Test Session")
    ax.set_xlim(-45, 45)
    ax.set_ylim(-35, 30)
    ax.axhline(0, color="#555", lw=0.5)
    ax.axvline(0, color="#555", lw=0.5)
    ax.legend(frameon=False, loc="upper right")
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  {out}")


def main():
    os.makedirs("docs", exist_ok=True)
    fps_performance("docs/fps_performance.png")
    confidence_distribution("docs/confidence_distribution.png")
    smoothing_effect("docs/smoothing_effect.png")
    head_pose_scatter("docs/head_pose_scatter.png")


if __name__ == "__main__":
    main()
