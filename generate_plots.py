"""Generate performance and analysis plots for documentation."""

import os

import matplotlib.pyplot as plt
import numpy as np


def fps_comparison(output_path):
    """Bar chart comparing FPS across accessory configurations."""
    configs = ["No Overlay", "Hat", "Glasses", "Necklace", "All Three"]
    fps = [30, 24, 25, 26, 18]
    colours = ["#4fc3f7", "#66bb6a", "#ffa726", "#ab47bc", "#ef5350"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(configs, fps, color=colours, edgecolor="#222", linewidth=0.6)

    for bar, val in zip(bars, fps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_ylabel("Frames Per Second")
    ax.set_xlabel("Accessory Configuration")
    ax.set_title("FPS by Accessory Configuration")
    ax.set_ylim(0, 35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Created {output_path}")


def confidence_distribution(output_path):
    """Histogram of simulated keypoint confidence scores."""
    rng = np.random.default_rng(42)
    scores = rng.beta(5, 2, size=500)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=30, color="#4fc3f7", edgecolor="#222", linewidth=0.5,
            alpha=0.85)

    ax.axvline(x=0.7, color="#66bb6a", linestyle="--", linewidth=1.2, label="High (>0.7)")
    ax.axvline(x=0.4, color="#ffa726", linestyle="--", linewidth=1.2, label="Medium (>0.4)")

    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Keypoint Confidence Distribution")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Created {output_path}")


def smoothing_effect(output_path):
    """Line chart: raw noisy sine vs EMA-smoothed positions over 60 frames."""
    frames = np.arange(60)
    rng = np.random.default_rng(7)
    raw = 200 + 40 * np.sin(frames * 0.15) + rng.normal(0, 8, size=60)

    alpha = 0.3
    smoothed = np.zeros_like(raw)
    smoothed[0] = raw[0]
    for i in range(1, len(raw)):
        smoothed[i] = alpha * raw[i] + (1 - alpha) * smoothed[i - 1]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(frames, raw, color="#ef5350", alpha=0.55, linewidth=1, label="Raw position")
    ax.plot(frames, smoothed, color="#4fc3f7", linewidth=2, label="Smoothed (EMA α=0.3)")

    ax.set_xlabel("Frame")
    ax.set_ylabel("Keypoint Y Position (px)")
    ax.set_title("Temporal Smoothing Effect on Keypoint Position")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Created {output_path}")


def main():
    os.makedirs("docs", exist_ok=True)
    fps_comparison("docs/fps_comparison.png")
    confidence_distribution("docs/confidence_distribution.png")
    smoothing_effect("docs/smoothing_effect.png")


if __name__ == "__main__":
    main()
