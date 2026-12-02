"""Plot how many validation predictions change at each stage of as-of repair."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter


FINAL = Path(__file__).resolve().parent / "final"


def plot(output):
    with gzip.open(FINAL / "version_repair.json.gz", "rt", encoding="utf-8") as stream:
        receipt = json.load(stream)
    with np.load(FINAL / receipt["row_artifact"]["file"], allow_pickle=False) as rows:
        natural, repaired = rows["natural_raw"], rows["repaired_raw"]
        bounds = receipt["prediction_clamp"]
        score_change = np.abs(np.clip(natural, *bounds) - np.clip(repaired, *bounds))
        masks = [
            rows["seed_exposed"] | rows["neighbor_exposed"],
            rows["embedding_changed"],
            natural != repaired,
            score_change > 0,
            score_change > 1e-4,
        ]
        counts = [np.count_nonzero(mask) for mask in masks]
        percentages = 100 * np.asarray(counts) / len(natural)
    labels = ["Recorded overwrite in sampled posts", "Encoded input changes (>10⁻⁵)",
              "Raw prediction changes", "Clamped prediction changes", "Clamped change exceeds 0.0001 votes"]
    fig, ax = plt.subplots(figsize=(8.6, 3.2), layout="constrained")
    positions = np.arange(len(labels))
    ax.barh(positions, percentages, color=["#627988", "#426A83", "#28776F", "#206A63", "#17554F"], height=0.6)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(percentages) * 1.34)
    for y, pct, count in zip(positions, percentages, counts, strict=True):
        ax.annotate(f"{count:,}  ({pct:.2f}%)", (pct, y), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel(f"Share of all {len(natural):,} validation questions")
    ax.set_title("Restoring historical titles and tags in frozen GraphSAGE inputs", loc="left", pad=10)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    plot(parser.parse_args().out)
