#!/usr/bin/env python
"""Score the scaling sweep: erasure rate on targets, preservation off-target.

Erasure is measured the way ``eval/eval_object.ipynb`` measures it -- an image
counts as still expressing the concept when an ImageNet-pretrained ResNet-50
puts the target class in top-1.  Because Stable Diffusion does not reach 100%
class accuracy even untouched, both an absolute and a baseline-normalised
erasure rate are reported.

Preservation is measured on a held-out concept group that is never targeted, on
three axes:

* ``retain_top1`` -- does the unrelated concept still come out recognisable;
* ``clip_image_similarity`` -- CLIP embedding cosine against the same-seed
  baseline image, i.e. semantic drift;
* ``untouched_frac`` -- how often the adaptive gate never fires, leaving the
  image bit-identical to the baseline;
* ``psnr_changed`` -- pixel agreement with the same-seed baseline, measured only
  over the images the gate actually altered (averaging the untouched ones in
  would hide both effects).

The script also reports a *fixed-cohort* erasure rate over the concepts that are
targeted at every ``N``, which separates the effect of adding concepts from the
effect of measuring a different set of concepts.
"""

from __future__ import annotations

import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    build_concept_sets,
    load_config,
    load_ssv_table,
    resolve_images_root,
    resolve_output_dir,
    subset_sizes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = "baseline"
# psnr() returns 100.0 for a bit-identical pair, which happens whenever the
# adaptive gate never fires for that prompt. Those pairs are counted separately
# because averaging them with genuinely altered images hides both effects.
IDENTICAL_PSNR = 99.9
DEFAULT_CLIP = os.path.join(HF_CACHE_DIR, "openai--clip-vit-base-patch32")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--clip-path", default=DEFAULT_CLIP)
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Score whatever exists instead of failing on an unfinished sweep.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Re-aggregate from per_image.csv / per_pair.csv instead of re-scoring images.",
    )
    parser.add_argument(
        "--cohort-size",
        type=int,
        default=None,
        help="Size of the fixed cohort re-measured at every N. Default: the second "
             "smallest subset size, so the cohort is more than a single concept.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Image inventory
# ---------------------------------------------------------------------------

def unit_directory(images_root: Path, variant: str, size: int, group: str, slug: str) -> Path:
    if variant == BASELINE:
        return images_root / BASELINE / group / slug
    return images_root / variant / f"N{size:03d}" / group / slug


def collect_units(config: dict[str, Any], images_root: Path) -> list[dict[str, Any]]:
    sets = build_concept_sets(config)
    sizes = subset_sizes(config, len(sets.erase))
    seeds = [int(config["erasure"]["seed_start"]) + i for i in range(int(config["erasure"]["num_images"]))]

    units: list[dict[str, Any]] = []

    def add(variant: str, size: int, group: str, concept: Any) -> None:
        units.append(
            {
                "variant": variant,
                "size": size,
                "group": group,
                "concept": concept.name,
                "slug": concept.slug,
                "class_index": concept.class_index,
                "directory": unit_directory(images_root, variant, size, group, concept.slug),
                "seeds": seeds,
            }
        )

    for concept in sets.erase:
        add(BASELINE, 0, "erase", concept)
    for concept in sets.retain:
        add(BASELINE, 0, "retain", concept)
    for variant in config["erasure"]["variants"]:
        for size in sizes:
            for concept in sets.erase[:size]:
                add(variant, size, "erase", concept)
            for concept in sets.retain:
                add(variant, size, "retain", concept)
    return units


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

class Classifier:
    def __init__(self, device: str) -> None:
        from torchvision.models import ResNet50_Weights, resnet50

        self.weights = ResNet50_Weights.DEFAULT
        self.categories = list(self.weights.meta["categories"])
        self.preprocess = self.weights.transforms()
        self.model = resnet50(weights=self.weights).to(device).eval()
        self.device = device

    @torch.no_grad()
    def classify(self, paths: Sequence[Path], batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return top-5 class indices ``[n, 5]`` and the full softmax ``[n, 1000]``."""

        top5 = np.zeros((len(paths), 5), dtype=np.int64)
        probs = np.zeros((len(paths), 1000), dtype=np.float32)
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start + batch_size]
            tensor = torch.stack([
                self.preprocess(Image.open(path).convert("RGB")) for path in chunk
            ]).to(self.device)
            logits = self.model(tensor)
            probability = torch.softmax(logits, dim=1)
            probs[start:start + len(chunk)] = probability.cpu().numpy()
            top5[start:start + len(chunk)] = probability.topk(5, dim=1).indices.cpu().numpy()
        return top5, probs


class ClipScorer:
    """CLIP image-embedding cosine between an erased image and its baseline."""

    def __init__(self, model_path: str, device: str) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(model_path).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.device = device

    @torch.no_grad()
    def embed(self, paths: Sequence[Path], batch_size: int) -> np.ndarray:
        features = []
        for start in range(0, len(paths), batch_size):
            chunk = [Image.open(path).convert("RGB") for path in paths[start:start + batch_size]]
            inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
            embedding = self.model.get_image_features(**inputs)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            features.append(embedding.cpu().numpy())
        return np.concatenate(features, axis=0)


def psnr(left: Path, right: Path) -> float:
    a = np.asarray(Image.open(left).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(right).convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= 0 else numerator / denominator


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    table = load_ssv_table(output_dir)
    sizes = subset_sizes(config, len(table["erase_order"]))
    # A single-concept cohort carries no signal; default to the second smallest
    # subset size so the fixed cohort is a real sample.
    cohort_size = args.cohort_size or (sizes[1] if len(sizes) > 1 else sizes[0])
    cohort = set(table["erase_order"][:cohort_size])

    images_root = resolve_images_root(config, output_dir)
    units = collect_units(config, images_root)
    missing = []
    image_paths: list[Path] = []
    index_of_unit: list[tuple[int, int]] = []
    for unit_id, unit in enumerate(units):
        for seed in unit["seeds"]:
            path = unit["directory"] / f"{seed:03d}.png"
            if not path.exists() or path.stat().st_size == 0:
                missing.append(str(path))
                continue
            index_of_unit.append((unit_id, seed))
            image_paths.append(path)

    if missing and not args.allow_missing:
        raise RuntimeError(
            f"{len(missing)} images are missing, e.g. {missing[:3]}. "
            "Finish run_erasure.py or pass --allow-missing."
        )
    if missing:
        print(f"WARNING: scoring with {len(missing)} missing images", flush=True)

    per_image_path = output_dir / "eval" / "per_image.csv"
    if args.reuse and per_image_path.exists():
        print(f"Reusing {per_image_path}", flush=True)
        per_image = [
            {
                **row,
                "size": int(row["size"]),
                "class_index": int(row["class_index"]),
                "seed": int(row["seed"]),
                "top1_index": int(row["top1_index"]),
                "top1_prob": float(row["top1_prob"]),
                "target_prob": float(row["target_prob"]),
                "target_top1": int(row["target_top1"]),
                "target_top5": int(row["target_top5"]),
            }
            for row in read_csv_rows(per_image_path)
        ]
    else:
        print(f"Classifying {len(image_paths)} images on {args.device}", flush=True)
        classifier = Classifier(args.device)
        top5, probs = classifier.classify(image_paths, args.batch_size)

        per_image = []
        for row, (unit_id, seed) in enumerate(index_of_unit):
            unit = units[unit_id]
            target = unit["class_index"]
            per_image.append(
                {
                    "variant": unit["variant"],
                    "size": unit["size"],
                    "group": unit["group"],
                    "concept": unit["concept"],
                    "class_index": target,
                    "seed": seed,
                    "top1_index": int(top5[row, 0]),
                    "top1_name": classifier.categories[int(top5[row, 0])],
                    "top1_prob": float(probs[row, top5[row, 0]]),
                    "target_prob": float(probs[row, target]),
                    "target_top1": int(top5[row, 0] == target),
                    "target_top5": int(target in top5[row].tolist()),
                }
            )
        atomic_write_csv(per_image_path, per_image)

    # ---- same-seed similarity against the baseline image -------------------
    similarity: dict[tuple[str, int, str, str, int], dict[str, float]] = {}
    baseline_lookup = {
        (unit["group"], unit["concept"]): unit for unit in units if unit["variant"] == BASELINE
    }
    comparison_pairs: list[tuple[tuple[str, int, str, str, int], Path, Path]] = []
    for unit in units:
        if unit["variant"] == BASELINE:
            continue
        base = baseline_lookup[(unit["group"], unit["concept"])]
        for seed in unit["seeds"]:
            erased_path = unit["directory"] / f"{seed:03d}.png"
            base_path = base["directory"] / f"{seed:03d}.png"
            if erased_path.exists() and base_path.exists():
                key = (unit["variant"], unit["size"], unit["group"], unit["concept"], seed)
                comparison_pairs.append((key, base_path, erased_path))

    per_pair_path = output_dir / "eval" / "per_pair.csv"
    if args.reuse and per_pair_path.exists():
        print(f"Reusing {per_pair_path}", flush=True)
        for row in read_csv_rows(per_pair_path):
            key = (row["variant"], int(row["size"]), row["group"], row["concept"], int(row["seed"]))
            entry = {"psnr": float(row["psnr"]), "identical": int(row["identical"])}
            if row.get("clip_image_similarity"):
                entry["clip_image_similarity"] = float(row["clip_image_similarity"])
            similarity[key] = entry
    else:
        print(f"Comparing {len(comparison_pairs)} erased/baseline pairs", flush=True)
        for key, base_path, erased_path in comparison_pairs:
            value = psnr(base_path, erased_path)
            similarity[key] = {"psnr": value, "identical": int(value >= IDENTICAL_PSNR)}

        if not args.skip_clip and comparison_pairs:
            scorer = ClipScorer(args.clip_path, args.device)
            base_embeddings = scorer.embed([pair[1] for pair in comparison_pairs], args.batch_size)
            erased_embeddings = scorer.embed([pair[2] for pair in comparison_pairs], args.batch_size)
            cosines = np.sum(base_embeddings * erased_embeddings, axis=1)
            for (key, _, _), cosine in zip(comparison_pairs, cosines):
                similarity[key]["clip_image_similarity"] = float(cosine)

        atomic_write_csv(
            per_pair_path,
            [
                {
                    "variant": key[0], "size": key[1], "group": key[2],
                    "concept": key[3], "seed": key[4], **similarity[key],
                }
                for key, _, _ in comparison_pairs
            ],
        )

    # ---- per concept -------------------------------------------------------
    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_image:
        grouped[(row["variant"], row["size"], row["group"], row["concept"])].append(row)

    per_concept: list[dict[str, Any]] = []
    for (variant, size, group, concept), rows in sorted(grouped.items()):
        seeds = [row["seed"] for row in rows]
        sims = [similarity.get((variant, size, group, concept, seed), {}) for seed in seeds]
        psnrs = [item["psnr"] for item in sims if "psnr" in item]
        identical = [item["identical"] for item in sims if "identical" in item]
        changed = [item["psnr"] for item in sims if item.get("identical") == 0]
        clips = [item["clip_image_similarity"] for item in sims if "clip_image_similarity" in item]
        per_concept.append(
            {
                "variant": variant,
                "size": size,
                "group": group,
                "concept": concept,
                "class_index": rows[0]["class_index"],
                "num_images": len(rows),
                "top1_rate": float(np.mean([row["target_top1"] for row in rows])),
                "top5_rate": float(np.mean([row["target_top5"] for row in rows])),
                "target_prob_mean": float(np.mean([row["target_prob"] for row in rows])),
                "psnr_mean": float(np.mean(psnrs)) if psnrs else None,
                "identical_frac": float(np.mean(identical)) if identical else None,
                "psnr_changed_mean": float(np.mean(changed)) if changed else None,
                "clip_image_similarity_mean": float(np.mean(clips)) if clips else None,
            }
        )
    atomic_write_csv(output_dir / "eval" / "per_concept.csv", per_concept)

    baseline_top1 = {
        (row["group"], row["concept"]): row["top1_rate"]
        for row in per_concept if row["variant"] == BASELINE
    }
    baseline_top5 = {
        (row["group"], row["concept"]): row["top5_rate"]
        for row in per_concept if row["variant"] == BASELINE
    }

    # ---- scaling summary ---------------------------------------------------
    def summarise(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
        rows = list(rows)
        if not rows:
            return {}
        top1 = np.array([row["top1_rate"] for row in rows])
        base = np.array([baseline_top1[(row["group"], row["concept"])] for row in rows])
        base5 = np.array([baseline_top5[(row["group"], row["concept"])] for row in rows])
        top5 = np.array([row["top5_rate"] for row in rows])
        psnrs = [row["psnr_mean"] for row in rows if row["psnr_mean"] is not None]
        untouched = [row["identical_frac"] for row in rows if row.get("identical_frac") is not None]
        changed = [row["psnr_changed_mean"] for row in rows if row.get("psnr_changed_mean") is not None]
        clips = [row["clip_image_similarity_mean"] for row in rows if row["clip_image_similarity_mean"] is not None]
        return {
            "num_concepts_scored": len(rows),
            "baseline_top1_mean": float(base.mean()),
            "top1_mean": float(top1.mean()),
            "top5_mean": float(top5.mean()),
            "erase_rate_absolute": float(1.0 - top1.mean()),
            "erase_rate_relative": safe_ratio(float((base - top1).sum()), float(base.sum())),
            "erase_rate_relative_top5": safe_ratio(float((base5 - top5).sum()), float(base5.sum())),
            "retention_ratio_top1": safe_ratio(float(top1.sum()), float(base.sum())),
            "psnr_mean": float(np.mean(psnrs)) if psnrs else None,
            "untouched_frac": float(np.mean(untouched)) if untouched else None,
            "psnr_changed_mean": float(np.mean(changed)) if changed else None,
            "clip_image_similarity_mean": float(np.mean(clips)) if clips else None,
        }

    # N = 0 control: the same prompts and seeds with no hook registered. Its
    # similarity figures are identities by construction (an image compared with
    # itself), and they anchor the preservation curves at "nothing was touched".
    summary_rows: list[dict[str, Any]] = []
    control_erase = summarise([r for r in per_concept if r["variant"] == BASELINE and r["group"] == "erase"])
    control_retain = summarise([r for r in per_concept if r["variant"] == BASELINE and r["group"] == "retain"])
    control_retain.update({
        "untouched_frac": 1.0,
        "clip_image_similarity_mean": 1.0,
        "psnr_changed_mean": None,
    })
    control_cohort = summarise([
        r for r in per_concept
        if r["variant"] == BASELINE and r["group"] == "erase" and r["concept"] in cohort
    ])
    summary_rows.append(
        {
            "variant": "none",
            "size": 0,
            **{f"erase_{k}": v for k, v in control_erase.items()},
            **{f"cohort{cohort_size}_{k}": v for k, v in control_cohort.items()},
            **{f"retain_{k}": v for k, v in control_retain.items()},
        }
    )

    for variant in config["erasure"]["variants"]:
        for size in sizes:
            selected = [row for row in per_concept if row["variant"] == variant and row["size"] == size]
            erase_rows = [row for row in selected if row["group"] == "erase"]
            retain_rows = [row for row in selected if row["group"] == "retain"]
            # Only meaningful once the cohort is fully inside the erase set.
            cohort_rows = (
                [row for row in erase_rows if row["concept"] in cohort]
                if size >= cohort_size else []
            )
            summary_rows.append(
                {
                    "variant": variant,
                    "size": size,
                    **{f"erase_{k}": v for k, v in summarise(erase_rows).items()},
                    **{f"cohort{cohort_size}_{k}": v for k, v in summarise(cohort_rows).items()},
                    **{f"retain_{k}": v for k, v in summarise(retain_rows).items()},
                }
            )
    atomic_write_csv(output_dir / "eval" / "scaling_summary.csv", summary_rows)

    baseline_summary = {
        "erase": summarise([r for r in per_concept if r["variant"] == BASELINE and r["group"] == "erase"]),
        "retain": summarise([r for r in per_concept if r["variant"] == BASELINE and r["group"] == "retain"]),
    }
    atomic_write_json(
        output_dir / "eval" / "eval_summary.json",
        {
            "cohort_size": cohort_size,
            "baseline": baseline_summary,
            "rows": summary_rows,
            "missing_images": len(missing),
        },
    )

    print("\nBaseline ResNet-50 top-1 on generated images: "
          f"erase set {baseline_summary['erase']['top1_mean']:.3f}, "
          f"retain set {baseline_summary['retain']['top1_mean']:.3f}")
    header = (f"{'variant':16s} {'N':>4s} {'ER_abs':>8s} {'ER_rel':>8s} {'coh%d_ER' % cohort_size:>10s} "
              f"{'retain_keep':>12s} {'untouched':>10s} {'CLIP_sim':>9s} {'PSNRchg':>8s}")
    print("\n" + header)
    print("-" * len(header))
    def show(row: dict[str, Any], key: str) -> float:
        value = row.get(key)
        return float("nan") if value is None else float(value)

    for row in summary_rows:
        print(
            f"{row['variant']:16s} {row['size']:4d} "
            f"{show(row, 'erase_erase_rate_absolute'):8.3f} "
            f"{show(row, 'erase_erase_rate_relative'):8.3f} "
            f"{show(row, f'cohort{cohort_size}_erase_rate_relative'):10.3f} "
            f"{show(row, 'retain_retention_ratio_top1'):12.3f} "
            f"{show(row, 'retain_untouched_frac'):10.3f} "
            f"{show(row, 'retain_clip_image_similarity_mean'):9.3f} "
            f"{show(row, 'retain_psnr_changed_mean'):8.2f}"
        )
    print(f"\nWrote {output_dir / 'eval'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
