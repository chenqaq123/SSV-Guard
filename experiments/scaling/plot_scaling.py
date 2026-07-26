#!/usr/bin/env python
"""Figures for the SSV scaling experiment.

``scaling_overlap.pdf``
    How the channel budget is consumed as concepts accumulate: union growth,
    collision rate against a layer-preserving random baseline, the pairwise
    view (which is the one that matters for interference), and neuron load.

``scaling_erasure.pdf``
    Erasure rate and off-target preservation against the number of concepts
    erased simultaneously, for both intervention variants.

The erasure figure is skipped when ``evaluate.py`` has not run yet.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import load_config, resolve_output_dir  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

VIEW_STYLE = {
    "best_layer": {"label": "per-concept best layer", "color": "#1f77b4", "marker": "o"},
    "single_layer": {"label": "single layer (up_blocks.1.0)", "color": "#d62728", "marker": "s"},
    "external_998": {"label": "ImageNet-1K reference", "color": "#2ca02c", "marker": "^"},
}
VARIANT_STYLE = {
    "multiplicative": {"label": "multiplicative (sign-flip rescale)", "color": "#1f77b4", "marker": "o"},
    "subtractive": {"label": "subtractive (additive steering)", "color": "#ff7f0e", "marker": "s"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def save(figure: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(base.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)
    print(f"  wrote {base.with_suffix('.pdf')}")


def plot_overlap(output_dir: Path, primary_k: int) -> None:
    rows = read_csv(output_dir / "overlap" / "overlap_by_size.csv")
    external_path = output_dir / "overlap" / "overlap_external_998.csv"
    external = read_csv(external_path) if external_path.exists() else []

    figure, axes = plt.subplots(1, 4, figsize=(19.0, 3.9))

    def series(view: str, key: str) -> tuple[list[float], list[float]]:
        selected = sorted(
            (r for r in rows if r["view"] == view and int(r["top_k"]) == primary_k),
            key=lambda r: int(r["num_concepts"]),
        )
        return ([int(r["num_concepts"]) for r in selected], [number(r[key]) for r in selected])

    # (a) union growth
    axis = axes[0]
    for view in ("best_layer", "single_layer"):
        x, y = series(view, "union_neurons")
        axis.plot(x, y, **VIEW_STYLE[view], linewidth=1.8)
    if external:
        x = [int(r["num_concepts"]) for r in external]
        y = [number(r["union_neurons"]) for r in external]
        axis.plot(x, y, **VIEW_STYLE["external_998"], linewidth=1.8, linestyle="--")
    x_all = sorted({int(r["num_concepts"]) for r in rows} | {int(r["num_concepts"]) for r in external})
    axis.plot(x_all, [n * primary_k for n in x_all], color="0.5", linestyle=":", label="no reuse ($N\\cdot k$)")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Concepts erased simultaneously $N$")
    axis.set_ylabel(f"Distinct neurons used (k={primary_k})")
    axis.set_title("(a) Channel budget")
    axis.legend(frameon=False, fontsize=8)

    # (b) collision rate vs random baseline
    axis = axes[1]
    for view in ("best_layer", "single_layer"):
        x, y = series(view, "collision_rate")
        axis.plot(x, y, **VIEW_STYLE[view], linewidth=1.8)
        _, r = series(view, "random_collision_rate_mean")
        axis.plot(x, r, color=VIEW_STYLE[view]["color"], linestyle=":", linewidth=1.2, alpha=0.7)
    if external:
        axis.plot(
            [int(r["num_concepts"]) for r in external],
            [number(r["collision_rate"]) for r in external],
            **VIEW_STYLE["external_998"], linewidth=1.8, linestyle="--",
        )
    axis.set_xscale("log")
    axis.set_xlabel("Concepts erased simultaneously $N$")
    axis.set_ylabel("Collision rate")
    axis.set_title("(b) Collisions (dotted = random)")
    axis.legend(frameon=False, fontsize=8)

    # (c) pairwise interference
    axis = axes[2]
    for view in ("best_layer", "single_layer"):
        x, y = series(view, "pair_intersection_mean")
        axis.plot(x, y, **VIEW_STYLE[view], linewidth=1.8)
    if external:
        axis.plot(
            [int(r["num_concepts"]) for r in external],
            [number(r["pair_intersection_mean"]) for r in external],
            **VIEW_STYLE["external_998"], linewidth=1.8, linestyle="--",
        )
    axis.set_xscale("log")
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Concepts erased simultaneously $N$")
    axis.set_ylabel("Mean shared channels per concept pair")
    axis.set_title("(c) Pairwise interference")
    axis.legend(frameon=False, fontsize=8)

    # (d) load concentration and sign conflicts
    axis = axes[3]
    for view in ("best_layer", "single_layer"):
        x, y = series(view, "neuron_load_max")
        axis.plot(x, y, **VIEW_STYLE[view], linewidth=1.8)
    axis.set_xscale("log")
    axis.set_xlabel("Concepts erased simultaneously $N$")
    axis.set_ylabel("Concepts sharing the busiest neuron")
    axis.set_title("(d) Hub load and sign conflict")
    twin = axis.twinx()
    twin.grid(False)
    for view in ("best_layer", "single_layer"):
        x, y = series(view, "sign_conflict_rate")
        twin.plot(x, [100 * v for v in y], color=VIEW_STYLE[view]["color"], linestyle="--", alpha=0.6)
    twin.set_ylabel("Sign-conflicting shared neurons (%)")
    twin.set_ylim(bottom=0)
    axis.legend(frameon=False, fontsize=8, loc="upper left")

    figure.tight_layout()
    save(figure, output_dir / "figures" / "scaling_overlap")


def plot_erasure(output_dir: Path, cohort_size: int) -> None:
    path = output_dir / "eval" / "scaling_summary.csv"
    if not path.exists():
        print("  eval/scaling_summary.csv not found; skipping the erasure figure")
        return
    rows = read_csv(path)

    figure, axes = plt.subplots(1, 4, figsize=(19.0, 3.9))
    metrics: Sequence[tuple[Any, str, str, str]] = (
        (axes[0], "erase_erase_rate_relative", "(a) Erasure rate (all targets)", "Erasure rate"),
        (axes[1], f"cohort{cohort_size}_erase_rate_relative",
         f"(b) Erasure rate (fixed first-{cohort_size} cohort)", "Erasure rate"),
        (axes[2], "retain_retention_ratio_top1", "(c) Held-out concept preservation", "Retained top-1 ratio"),
        (axes[3], "retain_untouched_frac", "(d) Held-out images left untouched",
         "Fraction bit-identical to baseline"),
    )
    # The sweep is six discrete conditions including the N=0 control, which a log
    # axis cannot show, so the x axis is categorical.
    control = next((r for r in rows if r["variant"] == "none"), None)
    sizes = sorted({int(r["size"]) for r in rows if r["variant"] != "none"})
    positions = list(range(len(sizes) + 1))
    labels = ["0\n(none)"] + [str(size) for size in sizes]

    for axis, key, title, ylabel in metrics:
        for variant, style in VARIANT_STYLE.items():
            selected = sorted(
                (r for r in rows if r["variant"] == variant), key=lambda r: int(r["size"])
            )
            if not selected:
                continue
            by_size = {int(r["size"]): number(r.get(key)) for r in selected}
            start = [number(control.get(key))] if control else []
            axis.plot(
                positions[len(positions) - len(start) - len(sizes):],
                start + [by_size.get(size, float("nan")) for size in sizes],
                **style, linewidth=1.8,
            )
        if control:
            axis.axhline(number(control.get(key)), color="0.45", linestyle=":", linewidth=1.2)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels)
        axis.set_xlabel("Concepts erased simultaneously $N$")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.set_ylim(-0.02, 1.05)

    figure.tight_layout()
    save(figure, output_dir / "figures" / "scaling_erasure")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    primary_k = int(config["extraction"]["top_k_final"])
    sizes = sorted(int(n) for n in config["erasure"]["subset_sizes"])
    cohort_size = sizes[1] if len(sizes) > 1 else sizes[0]

    print("Rendering figures:")
    plot_overlap(output_dir, primary_k)
    plot_erasure(output_dir, cohort_size)


if __name__ == "__main__":
    main()
