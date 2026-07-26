#!/usr/bin/env python
"""Create summary plots from the run_stability.py CSV outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def matches(row: dict[str, str], target: dict[str, Any]) -> bool:
    return (
        row["protocol"] == str(target["protocol"])
        and int(row["sample_size"]) == int(target["sample_size"])
        and int(row["top_k"]) == int(target["top_k"])
    )


def plot_curves(results_dir: Path, summary_rows: list[dict[str, str]]) -> None:
    protocols = sorted({row["protocol"] for row in summary_rows})
    top_ks = sorted({int(row["top_k"]) for row in summary_rows})
    metrics = [
        ("channels_jaccard_mean", "Channel Jaccard stability", (0.0, 1.0)),
        ("ssv_cosine_full_mean", "Sparse SSV cosine", (-1.0, 1.0)),
        (
            "ssv_cosine_intersection_mean",
            "Intersection SSV cosine",
            (-1.0, 1.0),
        ),
        (
            "ssv_sign_agreement_intersection_mean",
            "Intersection sign agreement",
            (0.0, 1.0),
        ),
    ]
    figure, axes = plt.subplots(
        len(metrics),
        len(protocols),
        figsize=(5.2 * len(protocols), 3.3 * len(metrics)),
        squeeze=False,
        sharex="col",
    )

    for column, protocol in enumerate(protocols):
        protocol_rows = [row for row in summary_rows if row["protocol"] == protocol]
        for row_index, (metric, label, limits) in enumerate(metrics):
            axis = axes[row_index][column]
            for top_k in top_ks:
                selected = sorted(
                    (
                        row
                        for row in protocol_rows
                        if int(row["top_k"]) == top_k and row[metric]
                    ),
                    key=lambda row: int(row["sample_size"]),
                )
                axis.plot(
                    [int(row["sample_size"]) for row in selected],
                    [float(row[metric]) for row in selected],
                    marker="o",
                    linewidth=1.8,
                    label=f"k={top_k}",
                )
            axis.set_ylim(*limits)
            axis.grid(alpha=0.25)
            axis.set_ylabel(label)
            if row_index == 0:
                axis.set_title(protocol.replace("_", " "))
            if row_index == len(metrics) - 1:
                axis.set_xlabel("Prompts per subset")
            if row_index == 0 and column == len(protocols) - 1:
                axis.legend(frameon=False)

    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(
            results_dir / f"stability_curves.{suffix}",
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(figure)


def plot_primary_heatmaps(
    results_dir: Path,
    pairwise_rows: list[dict[str, str]],
    primary: dict[str, Any],
) -> None:
    selected = [row for row in pairwise_rows if matches(row, primary)]
    subset_count = (
        max(max(int(row["subset_a"]), int(row["subset_b"])) for row in selected) + 1
    )
    metrics = [
        ("channels_jaccard", "Channel Jaccard", (0.0, 1.0)),
        ("ssv_cosine_full", "Sparse SSV cosine", (-1.0, 1.0)),
    ]
    figure, axes = plt.subplots(1, len(metrics), figsize=(10.5, 4.5))
    for axis, (metric, title, limits) in zip(axes, metrics):
        matrix = np.eye(subset_count)
        for row in selected:
            left = int(row["subset_a"])
            right = int(row["subset_b"])
            value = float(row[metric])
            matrix[left, right] = value
            matrix[right, left] = value
        image = axis.imshow(matrix, vmin=limits[0], vmax=limits[1], cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("Subset")
        axis.set_ylabel("Subset")
        axis.set_xticks(range(subset_count))
        axis.set_yticks(range(subset_count))
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        f"{primary['protocol']}, n={primary['sample_size']}, k={primary['top_k']}"
    )
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(
            results_dir / f"primary_pairwise_heatmaps.{suffix}",
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(figure)


def plot_channel_frequency(
    results_dir: Path,
    frequency_rows: list[dict[str, str]],
    primary: dict[str, Any],
) -> None:
    selected = [row for row in frequency_rows if matches(row, primary)]
    selected.sort(
        key=lambda row: (-float(row["selection_frequency"]), int(row["channel"]))
    )
    selected = selected[:20]

    figure, axis = plt.subplots(figsize=(9.0, 4.5))
    axis.bar(
        [str(row["channel"]) for row in selected],
        [float(row["selection_frequency"]) for row in selected],
        color="#2878B5",
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Selection frequency")
    axis.set_xlabel("Channel index")
    axis.set_title(
        f"Primary Top-k channel frequency "
        f"({primary['protocol']}, n={primary['sample_size']}, k={primary['top_k']})"
    )
    axis.tick_params(axis="x", rotation=45)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(
            results_dir / f"primary_channel_frequency.{suffix}",
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    summary_rows = read_csv(results_dir / "stability_summary.csv")
    pairwise_rows = read_csv(results_dir / "pairwise_metrics.csv")
    frequency_rows = read_csv(results_dir / "channel_frequency.csv")
    with (results_dir / "summary.json").open("r", encoding="utf-8") as handle:
        primary = json.load(handle)["primary_result"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    plot_curves(results_dir, summary_rows)
    plot_primary_heatmaps(results_dir, pairwise_rows, primary)
    plot_channel_frequency(results_dir, frequency_rows, primary)
    print(f"Saved plots to {results_dir}")


if __name__ == "__main__":
    main()
