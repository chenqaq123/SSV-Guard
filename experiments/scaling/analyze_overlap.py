#!/usr/bin/env python
"""Channel-overlap analysis for the SSV scaling experiment (CPU only).

The question this answers is how much of the FFN channel budget a growing set of
concepts consumes, and how often two concepts have to share a channel.  A neuron
is identified by ``(layer, channel)``, because two concepts that pick channel 42
on different layers do not actually collide.

For every subset size ``N`` and SSV width ``k`` the script reports:

* ``collision_rate`` -- ``1 - |union| / (N * k)``, the fraction of channel slots
  that land on an already-claimed neuron;
* pairwise intersection size and Jaccard, exactly over all ``N(N-1)/2`` pairs;
* neuron load, i.e. how many concepts share the most contested neuron;
* ``sign_conflict_rate`` -- among shared neurons, how often two concepts want to
  steer the same neuron in opposite directions, which is the mechanism by which
  simultaneous erasure can degrade;
* a layer-preserving random baseline, so "low overlap" is measured against what
  random channel choices on the same layers would give.

Three views are produced: the per-concept best layer (the deployed setting), the
same concepts forced onto the single canonical layer, and -- if available -- a
larger ImageNet-1K extraction supplied through ``analysis.external_reference``
as an extrapolation towards N=1000.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    load_config,
    load_ssv_table,
    resolve_output_dir,
    resolve_repo_path,
    truncate_ssv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RANDOM_REPLICATES = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--random-replicates", type=int, default=RANDOM_REPLICATES)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument(
        "--skip-external",
        action="store_true",
        help="Skip the 998-concept reference curve even if the file exists.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------

def overlap_statistics(
    layers: Sequence[str],
    channels: Sequence[Sequence[int]],
    values: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Overlap statistics for one collection of concept SSVs."""

    n = len(layers)
    width = len(channels[0])
    neuron_sets = [
        {(layer, int(channel)) for channel in concept_channels}
        for layer, concept_channels in zip(layers, channels)
    ]

    load: dict[tuple[str, int], int] = {}
    signs: dict[tuple[str, int], set[int]] = {}
    for layer, concept_channels, concept_values in zip(layers, channels, values):
        for channel, value in zip(concept_channels, concept_values):
            key = (layer, int(channel))
            load[key] = load.get(key, 0) + 1
            signs.setdefault(key, set()).add(1 if value >= 0 else -1)

    slots = n * width
    union = len(load)
    counts = np.array(sorted(load.values()), dtype=np.int64)

    shared = [key for key, count in load.items() if count > 1]
    conflicting = [key for key in shared if len(signs[key]) > 1]

    intersections = np.array(
        [len(a & b) for a, b in combinations(neuron_sets, 2)], dtype=np.float64
    ) if n > 1 else np.zeros(0)
    jaccards = (
        intersections / (2 * width - intersections) if n > 1 else np.zeros(0)
    )

    return {
        "num_concepts": n,
        "top_k": width,
        "slots": slots,
        "union_neurons": union,
        "collision_rate": 1.0 - union / slots,
        "neuron_load_mean": float(counts.mean()),
        "neuron_load_max": int(counts.max()),
        "neurons_shared": len(shared),
        "neurons_shared_frac": len(shared) / union,
        "sign_conflict_neurons": len(conflicting),
        "sign_conflict_rate": (len(conflicting) / len(shared)) if shared else 0.0,
        "pair_count": int(intersections.size),
        "pair_intersection_mean": float(intersections.mean()) if intersections.size else 0.0,
        "pair_intersection_max": int(intersections.max()) if intersections.size else 0,
        "pair_jaccard_mean": float(jaccards.mean()) if jaccards.size else 0.0,
        "pair_zero_overlap_frac": float((intersections == 0).mean()) if intersections.size else 1.0,
    }


def random_baseline(
    layers: Sequence[str],
    width: int,
    d_ff: int,
    *,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Layer-preserving null model: same layer assignment, random channels."""

    collision = np.empty(replicates)
    intersection = np.empty(replicates)
    for r in range(replicates):
        draws = [
            [(layer, int(c)) for c in rng.choice(d_ff, size=width, replace=False)]
            for layer in layers
        ]
        load: dict[tuple[str, int], int] = {}
        for entries in draws:
            for key in entries:
                load[key] = load.get(key, 0) + 1
        collision[r] = 1.0 - len(load) / (len(layers) * width)
        sets = [set(entries) for entries in draws]
        pairs = [len(a & b) for a, b in combinations(sets, 2)]
        intersection[r] = float(np.mean(pairs)) if pairs else 0.0
    return {
        "random_collision_rate_mean": float(collision.mean()),
        "random_collision_rate_std": float(collision.std()),
        "random_pair_intersection_mean": float(intersection.mean()),
    }


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def sweep_view(
    view: str,
    order: Sequence[str],
    records: dict[str, dict[str, Any]],
    sizes: Sequence[int],
    top_ks: Sequence[int],
    *,
    d_ff: int,
    replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for size in sizes:
        names = list(order[:size])
        for k in top_ks:
            layers, channels, values = [], [], []
            for name in names:
                record = records[name]
                ch, va = truncate_ssv(record["channels"], record["values"], k)
                if len(ch) < k:
                    raise ValueError(f"{name} has fewer than {k} channels in view {view}")
                layers.append(record["layer"])
                channels.append(ch)
                values.append(va)
            stats = overlap_statistics(layers, channels, values)
            rng = np.random.default_rng(seed + 1000 * size + k)
            stats.update(random_baseline(layers, k, d_ff, replicates=replicates, rng=rng))
            stats["overlap_ratio_vs_random"] = (
                stats["collision_rate"] / stats["random_collision_rate_mean"]
                if stats["random_collision_rate_mean"] > 0
                else float("nan")
            )
            stats["view"] = view
            stats["distinct_layers"] = len(set(layers))
            rows.append(stats)
    return rows


def load_external_records(path: Path, layers: Sequence[str], top_k_layer: int) -> dict[str, dict[str, Any]]:
    """Re-derive best-layer SSVs from the 998-concept ImageNet-1K extraction."""

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    records: dict[str, dict[str, Any]] = {}
    for name, info in raw.items():
        best_key, best_ratio = None, -1.0
        for layer_key, payload in info["layers"].items():
            vals = payload["topk_values"]
            ratio = abs(vals[0]) / max(abs(vals[-1]), 1e-12)
            if ratio > best_ratio:
                best_key, best_ratio = layer_key, ratio
        index = int(best_key.split("_")[1])
        payload = info["layers"][best_key]
        records[name] = {
            "layer": layers[index],
            "channels": payload["topk_indices"][:top_k_layer],
            "values": payload["topk_values"][:top_k_layer],
        }
    return records


def external_sweep(
    records: dict[str, dict[str, Any]],
    sizes: Sequence[int],
    top_k: int,
    *,
    d_ff: int,
    seed: int,
    subsets: int = 20,
) -> list[dict[str, Any]]:
    """Average the overlap curve over random subsets, so N is not confounded
    with the ImageNet class ordering (which groups semantically similar classes).
    """

    names = sorted(records)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for size in sizes:
        size = min(size, len(names))
        draws = 1 if size == len(names) else subsets
        collected: list[dict[str, Any]] = []
        for _ in range(draws):
            chosen = (
                names if size == len(names)
                else [names[i] for i in rng.choice(len(names), size=size, replace=False)]
            )
            layers = [records[n]["layer"] for n in chosen]
            channels, values = zip(
                *(truncate_ssv(records[n]["channels"], records[n]["values"], top_k) for n in chosen)
            )
            collected.append(overlap_statistics(layers, list(channels), list(values)))
        aggregated = {"view": "external_998", "num_concepts": size, "top_k": top_k, "draws": draws}
        for key in (
            "union_neurons", "collision_rate", "neuron_load_max", "neurons_shared_frac",
            "sign_conflict_rate", "pair_intersection_mean", "pair_jaccard_mean",
            "pair_zero_overlap_frac",
        ):
            aggregated[key] = float(np.mean([item[key] for item in collected]))
        rows.append(aggregated)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    table = load_ssv_table(output_dir)

    layers = list(table["layers"])
    canonical_layer = config.get("analysis", {}).get(
        "canonical_layer", "up_blocks.1.attentions.0.transformer_blocks.0.ff.net.0"
    )
    sizes = sorted({int(n) for n in config["erasure"]["subset_sizes"]})
    top_ks = sorted({int(k) for k in config["analysis"]["overlap_top_k"]})
    d_ff = int(config.get("analysis", {}).get("d_ff", 5120))
    order = list(table["erase_order"])
    concepts = table["concepts"]

    best_layer_records = {
        name: {
            "layer": record["layer"],
            "channels": record["per_layer"][record["layer"]]["channels"],
            "values": record["per_layer"][record["layer"]]["values"],
        }
        for name, record in concepts.items()
    }
    single_layer_records = {
        name: {
            "layer": canonical_layer,
            "channels": record["per_layer"][canonical_layer]["channels"],
            "values": record["per_layer"][canonical_layer]["values"],
        }
        for name, record in concepts.items()
    }

    rows: list[dict[str, Any]] = []
    rows += sweep_view(
        "best_layer", order, best_layer_records, sizes, top_ks,
        d_ff=d_ff, replicates=args.random_replicates, seed=args.seed,
    )
    rows += sweep_view(
        "single_layer", order, single_layer_records, sizes, top_ks,
        d_ff=d_ff, replicates=args.random_replicates, seed=args.seed,
    )
    atomic_write_csv(output_dir / "overlap" / "overlap_by_size.csv", rows)

    external_rows: list[dict[str, Any]] = []
    reference = config["analysis"].get("external_reference", "")
    external_path = resolve_repo_path(reference) if reference else Path("")
    if not args.skip_external and external_path.exists():
        external_records = load_external_records(external_path, layers, int(table["top_k_layer"]))
        external_rows = external_sweep(
            external_records,
            [int(n) for n in config["analysis"]["external_sizes"]],
            int(table["top_k_final"]),
            d_ff=d_ff,
            seed=args.seed,
        )
        atomic_write_csv(output_dir / "overlap" / "overlap_external_998.csv", external_rows)
        print(f"External reference: {len(external_records)} concepts from {external_path}")

    # Per-neuron detail at the primary setting, used by the summary figure.
    primary_k = int(table["top_k_final"])
    load: dict[str, dict[str, Any]] = {}
    for name in order:
        record = best_layer_records[name]
        channels, values = truncate_ssv(record["channels"], record["values"], primary_k)
        for channel, value in zip(channels, values):
            key = f"{record['layer']}|{channel}"
            slot = load.setdefault(key, {"layer": record["layer"], "channel": channel, "concepts": [], "values": []})
            slot["concepts"].append(name)
            slot["values"].append(value)
    neuron_rows = sorted(
        (
            {
                "layer": slot["layer"],
                "channel": slot["channel"],
                "num_concepts": len(slot["concepts"]),
                "sign_conflict": int(len({1 if v >= 0 else -1 for v in slot["values"]}) > 1),
                "mean_value": float(np.mean(slot["values"])),
                "concepts": ";".join(slot["concepts"][:8]),
            }
            for slot in load.values()
        ),
        key=lambda row: (-row["num_concepts"], row["layer"], row["channel"]),
    )
    atomic_write_csv(output_dir / "overlap" / "neuron_load.csv", neuron_rows)

    primary = next(
        row for row in rows
        if row["view"] == "best_layer" and row["num_concepts"] == max(sizes) and row["top_k"] == primary_k
    )
    atomic_write_json(
        output_dir / "overlap" / "overlap_summary.json",
        {
            "primary": primary,
            "best_layer_counts": table["best_layer_counts"],
            "canonical_layer": canonical_layer,
            "external_available": bool(external_rows),
        },
    )

    print(f"\nPrimary setting: N={primary['num_concepts']}, k={primary_k}, best-layer view")
    print(f"  union neurons        : {primary['union_neurons']} / {primary['slots']} slots")
    print(f"  collision rate       : {primary['collision_rate']:.4f} "
          f"(random {primary['random_collision_rate_mean']:.4f})")
    print(f"  shared neurons       : {primary['neurons_shared']} "
          f"({100 * primary['neurons_shared_frac']:.1f}% of union), max load {primary['neuron_load_max']}")
    print(f"  sign conflicts       : {primary['sign_conflict_neurons']} "
          f"({100 * primary['sign_conflict_rate']:.1f}% of shared)")
    print(f"  pairwise intersection: {primary['pair_intersection_mean']:.3f} channels, "
          f"{100 * primary['pair_zero_overlap_frac']:.1f}% of pairs disjoint")
    print(f"\nWrote {output_dir / 'overlap'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
