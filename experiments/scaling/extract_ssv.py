#!/usr/bin/env python
"""Extract one SSV per ImageNet concept for the scaling experiment.

Every concept is contrasted against a single shared control object, so the
control activations are generated once and reused.  All four candidate FFN
layers are hooked in the same forward pass; the per-concept best layer is chosen
afterwards from the saved statistics, which means the layer-selection rule can be
changed without regenerating a single image.

Typical use, sharded over four GPUs::

    PY=python
    $PY experiments/scaling/extract_ssv.py --config <cfg> --mode plan
    $PY experiments/scaling/extract_ssv.py --config <cfg> --mode extract \
        --concept-ids 0-24 --device cuda:0
    ...
    $PY experiments/scaling/extract_ssv.py --config <cfg> --mode build
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import (  # noqa: E402
    Concept,
    atomic_torch_save,
    atomic_write_json,
    build_concept_sets,
    collect_concept_activations,
    config_hash,
    load_config,
    load_pipeline,
    pick_best_layer,
    resolve_module,
    resolve_output_dir,
    select_layer_ssv,
    subset_sizes,
    truncate_ssv,
    write_config_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTROL_KEY = "__control__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("plan", "extract", "build", "all"), default="plan")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--concept-ids",
        default=None,
        help="Concept range for this shard, e.g. '0-24' or '0,3,7'. Default: all.",
    )
    return parser.parse_args()


def extraction_hash(config: dict[str, Any]) -> str:
    """Hash only the fields that affect the stored activations."""

    return config_hash(
        {
            "model": config["model"],
            "generation": config["generation"],
            "concepts": config["concepts"],
            "extraction": {
                key: config["extraction"][key]
                for key in ("layers", "prompt_template", "num_images", "seed_start")
            },
        }
    )


def parse_ids(raw: str | None, total: int) -> list[int]:
    if raw is None:
        return list(range(total))
    ids: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, end = token.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(token))
    unknown = [i for i in ids if not 0 <= i < total]
    if unknown:
        raise ValueError(f"Concept ids out of range [0, {total - 1}]: {unknown}")
    return sorted(set(ids))


def activation_path(output_dir: Path, key: str) -> Path:
    return output_dir / "ssv" / "activations" / f"{key}.pt"


def load_activation(path: Path, expected_hash: str) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("extraction_hash") != expected_hash:
        raise RuntimeError(
            f"{path} was produced by a different extraction config "
            f"({payload.get('extraction_hash')} != {expected_hash}). Use a new output_dir."
        )
    return payload


def extract_one(
    pipeline: Any,
    modules: Sequence[torch.nn.Module],
    concept: Concept,
    config: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    extraction = config["extraction"]
    generation = config["generation"]
    num_images = int(extraction["num_images"])
    seed_start = int(extraction["seed_start"])
    prompt = extraction["prompt_template"].format(name=concept.name)

    sums, counts = collect_concept_activations(
        pipeline,
        modules,
        [prompt] * num_images,
        seeds=[seed_start + i for i in range(num_images)],
        device=device,
        num_inference_steps=int(generation["num_inference_steps"]),
        guidance_scale=float(generation["guidance_scale"]),
    )
    return {
        "concept": concept.name,
        "class_index": concept.class_index,
        "prompt": prompt,
        "layers": list(extraction["layers"]),
        "sums": sums,
        "counts": counts,
        "extraction_hash": extraction_hash(config),
    }


def run_extract(config: dict[str, Any], output_dir: Path, args: argparse.Namespace) -> None:
    sets = build_concept_sets(config)
    digest = extraction_hash(config)
    ids = parse_ids(args.concept_ids, len(sets.erase))

    targets: list[tuple[str, Concept]] = []
    control_path = activation_path(output_dir, CONTROL_KEY)
    if not control_path.exists():
        targets.append((CONTROL_KEY, sets.control))
    for i in ids:
        concept = sets.erase[i]
        if not activation_path(output_dir, concept.slug).exists():
            targets.append((concept.slug, concept))

    if not targets:
        print("Nothing to extract; all activation artifacts already exist.")
        return

    print(f"Extracting {len(targets)} concept(s) on {args.device}", flush=True)
    pipeline = load_pipeline(config, args.device)
    modules = [resolve_module(pipeline.unet, path) for path in config["extraction"]["layers"]]

    try:
        started = time.time()
        for position, (key, concept) in enumerate(targets, start=1):
            path = activation_path(output_dir, key)
            if path.exists():
                continue
            payload = extract_one(pipeline, modules, concept, config, device=args.device)
            payload["is_control"] = key == CONTROL_KEY
            atomic_torch_save(path, payload)
            elapsed = time.time() - started
            print(
                f"[{position}/{len(targets)}] {concept.name} "
                f"({elapsed / position:.1f}s/concept)",
                flush=True,
            )
    finally:
        del pipeline
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    if digest:  # keep the hash referenced for readers of the artifacts
        print(f"Extraction hash: {digest}")


def run_build(config: dict[str, Any], output_dir: Path) -> None:
    sets = build_concept_sets(config)
    extraction = config["extraction"]
    digest = extraction_hash(config)
    layers = list(extraction["layers"])

    control = load_activation(activation_path(output_dir, CONTROL_KEY), digest)
    retain_scores = control["sums"] / control["counts"].unsqueeze(1)

    missing = [c.name for c in sets.erase if not activation_path(output_dir, c.slug).exists()]
    if missing:
        raise RuntimeError(
            f"{len(missing)} concept(s) have no activations yet, e.g. {missing[:5]}. "
            "Finish --mode extract first."
        )

    concepts: dict[str, Any] = {}
    layer_counts: dict[str, int] = {layer: 0 for layer in layers}

    for concept in sets.erase:
        payload = load_activation(activation_path(output_dir, concept.slug), digest)
        forget_scores = payload["sums"] / payload["counts"].unsqueeze(1)

        per_layer = {}
        for index, layer in enumerate(layers):
            per_layer[layer] = select_layer_ssv(
                forget_scores[index],
                retain_scores[index],
                candidate_k=int(extraction["candidate_k"]),
                denominator_floor=float(extraction["denominator_floor"]),
                top_k=int(extraction["top_k_layer"]),
                denominator=str(extraction.get("denominator", "legacy_signed_clamp")),
            )

        best_layer = pick_best_layer(per_layer, str(extraction.get("layer_selection", "peak_ratio")))
        layer_counts[best_layer] += 1
        best = per_layer[best_layer]
        final_channels, final_values = truncate_ssv(
            best.channels, best.values, int(extraction["top_k_final"])
        )

        concepts[concept.name] = {
            "class_index": concept.class_index,
            "slug": concept.slug,
            "layer": best_layer,
            "layer_index": layers.index(best_layer),
            "peak_ratio": best.peak_ratio,
            "channels": final_channels,
            "values": final_values,
            "per_layer": {
                layer: {
                    "channels": list(selection.channels),
                    "values": list(selection.values),
                    "peak_ratio": selection.peak_ratio,
                }
                for layer, selection in per_layer.items()
            },
        }

    table = {
        "schema_version": 1,
        "experiment_name": config["experiment_name"],
        "extraction_hash": digest,
        "layers": layers,
        "control": {"name": sets.control.name, "class_index": sets.control.class_index},
        "top_k_final": int(extraction["top_k_final"]),
        "top_k_layer": int(extraction["top_k_layer"]),
        "erase_order": [c.name for c in sets.erase],
        "best_layer_counts": layer_counts,
        "concepts": concepts,
    }
    atomic_write_json(output_dir / "ssv" / "ssv_all.json", table)
    atomic_torch_save(
        output_dir / "ssv" / "ssv_all.pt",
        {
            "layers": layers,
            "erase_order": table["erase_order"],
            "channels": {n: torch.tensor(v["channels"]) for n, v in concepts.items()},
            "values": {n: torch.tensor(v["values"]) for n, v in concepts.items()},
            "layer_of": {n: v["layer"] for n, v in concepts.items()},
        },
    )

    print(f"Built SSVs for {len(concepts)} concepts -> {output_dir / 'ssv' / 'ssv_all.json'}")
    print("Best-layer distribution:")
    for layer, count in layer_counts.items():
        print(f"  {layer}: {count} ({100 * count / len(concepts):.1f}%)")


def run_plan(config: dict[str, Any], output_dir: Path) -> None:
    sets = build_concept_sets(config)
    sizes = subset_sizes(config, len(sets.erase))
    extraction = config["extraction"]
    erasure = config["erasure"]

    concepts_path = output_dir / "concepts.json"
    atomic_write_json(
        concepts_path,
        {
            "erase_order": [{"name": c.name, "class_index": c.class_index} for c in sets.erase],
            "retain": [{"name": c.name, "class_index": c.class_index} for c in sets.retain],
            "control": {"name": sets.control.name, "class_index": sets.control.class_index},
            "subset_sizes": sizes,
        },
    )

    extraction_images = (len(sets.erase) + 1) * int(extraction["num_images"])
    per_variant = sum(sizes) * int(erasure["num_images"]) + len(sizes) * len(sets.retain) * int(
        erasure["num_images"]
    )
    baseline_images = (len(sets.erase) + len(sets.retain)) * int(erasure["num_images"])
    total = extraction_images + baseline_images + per_variant * len(erasure["variants"])

    print(f"Experiment      : {config['experiment_name']}")
    print(f"Output          : {output_dir}")
    print(f"Erase concepts  : {len(sets.erase)} (nesting order seed {config['concepts']['order_seed']})")
    print(f"  first 10      : {[c.name for c in sets.erase[:10]]}")
    print(f"Retain concepts : {len(sets.retain)} -> {[c.name for c in sets.retain]}")
    print(f"Control object  : {sets.control.name} (class {sets.control.class_index})")
    print(f"Subset sizes    : {sizes}")
    print(f"Layers          : {len(extraction['layers'])} candidates, per-concept best layer")
    print(f"Variants        : {erasure['variants']} (alpha={erasure['alpha']}, tau={erasure['tau']})")
    print("Image budget    :")
    print(f"  extraction    : {extraction_images}")
    print(f"  baseline      : {baseline_images}")
    print(f"  erasure sweep : {per_variant * len(erasure['variants'])}")
    print(f"  total         : {total}")
    print(f"Concept manifest -> {concepts_path}")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(output_dir, config)

    if args.mode in {"plan", "all"}:
        run_plan(config, output_dir)
    if args.mode in {"extract", "all"}:
        run_extract(config, output_dir, args)
    if args.mode in {"build", "all"}:
        run_build(config, output_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
