#!/usr/bin/env python
"""Generate the baseline and erased image grid for the SSV scaling sweep.

For every erasure variant and every subset size ``N`` the script hooks the SSVs
of the first ``N`` concepts (the nesting order fixed in ``concepts.json``) and
renders two groups:

``erase``
    the ``N`` targeted concepts, to measure how well erasure holds up as ``N``
    grows;
``retain``
    a held-out concept group that is never targeted at any ``N``, to measure
    collateral damage on unrelated content.

Baseline images use the same prompts and the same per-image seeds with no hook
registered, so every erased image has a pixel-comparable counterpart.

Work is sharded with ``--shard i/k``; each shard walks the same deterministic
job list and takes every ``k``-th unit, so shards stay balanced and can be
restarted independently.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import (  # noqa: E402
    Concept,
    ErasureSession,
    atomic_write_json,
    build_concept_sets,
    load_config,
    load_pipeline,
    load_ssv_table,
    resolve_images_root,
    resolve_output_dir,
    ssv_entries_for,
    subset_sizes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = "baseline"


@dataclass(frozen=True)
class Unit:
    """One prompt rendered at every evaluation seed."""

    variant: str
    size: int
    group: str
    concept: Concept
    prompt: str

    @property
    def key(self) -> str:
        return f"{self.variant}/{self.size}/{self.group}/{self.concept.slug}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("plan", "baseline", "erase", "all"), default="all")
    parser.add_argument("--variants", default=None, help="Comma-separated subset of the configured variants.")
    parser.add_argument("--sizes", default=None, help="Comma-separated subset of the configured subset sizes.")
    parser.add_argument("--shard", default="0/1", help="'i/k': take every k-th unit starting at i.")
    parser.add_argument("--batch-size", type=int, default=None, help="Images generated per forward batch.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_dir(images_root: Path, unit: Unit) -> Path:
    if unit.variant == BASELINE:
        return images_root / BASELINE / unit.group / unit.concept.slug
    return images_root / unit.variant / f"N{unit.size:03d}" / unit.group / unit.concept.slug


def unit_complete(images_root: Path, unit: Unit, seeds: Sequence[int]) -> bool:
    directory = image_dir(images_root, unit)
    return all(
        (directory / f"{seed:03d}.png").exists() and (directory / f"{seed:03d}.png").stat().st_size > 0
        for seed in seeds
    )


def build_units(config: dict[str, Any], modes: Iterable[str]) -> list[Unit]:
    sets = build_concept_sets(config)
    erasure = config["erasure"]
    template = erasure["eval_prompt_template"]
    sizes = subset_sizes(config, len(sets.erase))
    modes = set(modes)

    units: list[Unit] = []
    if BASELINE in modes:
        for concept in sets.erase:
            units.append(Unit(BASELINE, 0, "erase", concept, template.format(name=concept.name)))
        for concept in sets.retain:
            units.append(Unit(BASELINE, 0, "retain", concept, template.format(name=concept.name)))
    if "erase" in modes:
        for variant in erasure["variants"]:
            for size in sizes:
                for concept in sets.erase[:size]:
                    units.append(Unit(variant, size, "erase", concept, template.format(name=concept.name)))
                for concept in sets.retain:
                    units.append(Unit(variant, size, "retain", concept, template.format(name=concept.name)))
    return units


def filter_units(
    units: Sequence[Unit],
    *,
    variants: str | None,
    sizes: str | None,
    shard: str,
) -> list[Unit]:
    selected = list(units)
    if variants:
        keep = {token.strip() for token in variants.split(",") if token.strip()}
        selected = [u for u in selected if u.variant in keep or u.variant == BASELINE and BASELINE in keep]
    if sizes:
        keep_sizes = {int(token) for token in sizes.split(",") if token.strip()}
        selected = [u for u in selected if u.variant == BASELINE or u.size in keep_sizes]
    index, total = (int(part) for part in shard.split("/"))
    if not 0 <= index < total:
        raise ValueError(f"Invalid shard specification: {shard}")
    return selected[index::total]


def generate_unit(
    pipeline: Any,
    unit: Unit,
    images_root: Path,
    *,
    seeds: Sequence[int],
    device: str,
    steps: int,
    guidance: float,
    batch_size: int,
    overwrite: bool,
) -> int:
    directory = image_dir(images_root, unit)
    directory.mkdir(parents=True, exist_ok=True)

    pending = [
        seed for seed in seeds
        if overwrite or not (directory / f"{seed:03d}.png").exists()
        or (directory / f"{seed:03d}.png").stat().st_size == 0
    ]
    if not pending:
        return 0

    written = 0
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        generators = [torch.Generator(device=device).manual_seed(int(seed)) for seed in chunk]
        with torch.inference_mode():
            images = pipeline(
                unit.prompt,
                generator=generators,
                num_inference_steps=steps,
                guidance_scale=guidance,
                num_images_per_prompt=len(chunk),
            ).images
        for seed, image in zip(chunk, images):
            image.save(directory / f"{seed:03d}.png")
            written += 1
    return written


def run(config: dict[str, Any], output_dir: Path, args: argparse.Namespace) -> None:
    erasure = config["erasure"]
    images_root = resolve_images_root(config, output_dir)
    images_root.mkdir(parents=True, exist_ok=True)
    generation = config["generation"]
    seeds = [int(erasure["seed_start"]) + i for i in range(int(erasure["num_images"]))]
    batch_size = int(args.batch_size or erasure.get("batch_size", len(seeds)))
    modes = {"baseline", "erase"} if args.mode in {"all", "plan"} else {args.mode}

    units = filter_units(
        build_units(config, modes),
        variants=args.variants,
        sizes=args.sizes,
        shard=args.shard,
    )
    todo = [unit for unit in units if args.overwrite or not unit_complete(images_root, unit, seeds)]

    print(f"Images root: {images_root}")
    print(f"Shard {args.shard}: {len(units)} units assigned, {len(todo)} still pending "
          f"({len(todo) * len(seeds)} images)", flush=True)
    if args.mode == "plan" or not todo:
        for unit in todo[:10]:
            print(f"  pending {unit.key}")
        return

    table = load_ssv_table(output_dir)
    top_k = int(table["top_k_final"])
    order = list(table["erase_order"])
    dtype = {"float32": torch.float32, "float16": torch.float16}[config["model"]["dtype"]]

    pipeline = load_pipeline(config, args.device)
    started = time.time()
    done = 0
    try:
        # Group by (variant, size) so the hooks are registered once per session.
        grouped: dict[tuple[str, int], list[Unit]] = {}
        for unit in todo:
            grouped.setdefault((unit.variant, unit.size), []).append(unit)

        for (variant, size), batch_units in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
            if variant == BASELINE:
                context: Any = _NullSession()
            else:
                entries = ssv_entries_for(table, order[:size], top_k=top_k)
                context = ErasureSession(
                    pipeline, entries,
                    variant=variant, alpha=float(erasure["alpha"]), tau=float(erasure["tau"]),
                    dtype=dtype, device=args.device,
                )
            with context:
                for unit in batch_units:
                    generate_unit(
                        pipeline, unit, images_root,
                        seeds=seeds, device=args.device,
                        steps=int(generation["num_inference_steps"]),
                        guidance=float(generation["guidance_scale"]),
                        batch_size=batch_size, overwrite=args.overwrite,
                    )
                    done += 1
                    if done % 10 == 0 or done == len(todo):
                        elapsed = time.time() - started
                        print(
                            f"[{done}/{len(todo)}] {unit.key} "
                            f"({elapsed / done:.1f}s/unit, eta {(len(todo) - done) * elapsed / done / 60:.0f} min)",
                            flush=True,
                        )
    finally:
        del pipeline
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    atomic_write_json(
        images_root / f"shard_{args.shard.replace('/', '_')}.done.json",
        {"shard": args.shard, "units": len(units), "generated": done, "seeds": seeds},
    )


class _NullSession:
    def __enter__(self) -> "_NullSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    run(config, output_dir, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
