#!/usr/bin/env python
"""Extract and analyze channel/SSV stability across prompt subsets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from stability_metrics import (
    make_sparse_ssv,
    pairwise_stability,
    select_candidate_direction,
    summarize,
)


SCHEMA_VERSION = 1

# Environment roots. Configs use ``${NAME}`` placeholders so that no absolute
# path is baked into the repository; unset variables fall back to these.
ENV_DEFAULTS = {
    "HF_CACHE_DIR": "~/.cache/huggingface",
    "SSV_DATA_DIR": "data",
    "SSV_OUTPUT_DIR": "outputs",
    "SSV_IMAGES_ROOT": "",
}


def expand_path(value: str) -> str:
    """Resolve ``${NAME}`` placeholders against the environment."""

    def substitute(match: "re.Match[str]") -> str:
        name = match.group(1)
        return os.environ.get(name) or ENV_DEFAULTS.get(name, "")

    return os.path.expanduser(re.sub(r"\$\{([A-Z_]+)\}", substitute, str(value)))


@dataclass(frozen=True)
class PromptRecord:
    source_id: str
    prompt: str
    seed: int | None = None
    guidance_scale: float | None = None

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


class OnlineActivationCollector:
    """Reduce activations online instead of retaining multi-GB hook outputs."""

    def __init__(self) -> None:
        self._sum: torch.Tensor | None = None
        self._count = 0
        self._active = False

    def start_prompt(self) -> None:
        if self._active:
            raise RuntimeError("Previous prompt collection was not finished")
        self._sum = None
        self._count = 0
        self._active = True

    def hook(self, _module: torch.nn.Module, _inputs: Any, output: Any) -> None:
        if not self._active:
            return
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Expected tensor hook output, got {type(output)!r}")
        if output.ndim < 2:
            raise ValueError(f"Expected activation rank >= 2, got {output.ndim}")

        reduced = output.detach().to(dtype=torch.float32).sum(
            dim=tuple(range(output.ndim - 1))
        )
        self._sum = reduced if self._sum is None else self._sum + reduced
        self._count += output.numel() // output.shape[-1]

    def finish_prompt(self) -> tuple[torch.Tensor, int]:
        if not self._active:
            raise RuntimeError("No prompt collection is active")
        self._active = False
        if self._sum is None or self._count == 0:
            raise RuntimeError("The hook captured no activations")
        return self._sum.detach().to(device="cpu"), self._count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Stable Diffusion channel and SSV stability."
    )
    parser.add_argument("--config", required=True, help="Path to the JSON config.")
    parser.add_argument(
        "--mode",
        choices=("plan", "extract", "analyze", "all"),
        default="all",
        help="plan writes only the subset manifest; all runs extraction and analysis.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Runtime device override, e.g. cuda:3. It does not change the config hash.",
    )
    parser.add_argument(
        "--subset-ids",
        default=None,
        help="Comma/range selection for distributed extraction, e.g. 0-4,7.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory override.",
    )
    parser.add_argument(
        "--force-reextract",
        action="store_true",
        help="Replace matching per-subset activation artifacts.",
    )
    return parser.parse_args()


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = (
        "experiment_name",
        "output_dir",
        "model",
        "data",
        "subsets",
        "generation",
        "extraction",
        "selection",
        "analysis",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config is missing keys: {missing}")
    return config


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(data, temporary)
    os.replace(temporary, path)


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _matches_filter(raw_value: str, spec: dict[str, Any]) -> bool:
    operator = spec["operator"]
    expected = spec.get("value")
    if operator == "contains":
        case_sensitive = bool(spec.get("case_sensitive", False))
        left = raw_value if case_sensitive else raw_value.lower()
        right = str(expected) if case_sensitive else str(expected).lower()
        return right in left
    if operator == "equals":
        return raw_value == str(expected)
    if operator in {"gt", "ge", "lt", "le"}:
        try:
            left_number = float(raw_value)
            right_number = float(expected)
        except (TypeError, ValueError):
            return False
        return {
            "gt": left_number > right_number,
            "ge": left_number >= right_number,
            "lt": left_number < right_number,
            "le": left_number <= right_number,
        }[operator]
    raise ValueError(f"Unsupported filter operator: {operator}")


def load_csv_prompts(spec: dict[str, Any]) -> list[PromptRecord]:
    path = Path(expand_path(spec["path"])).expanduser()
    records: list[PromptRecord] = []
    with path.open("r", encoding=spec.get("encoding", "utf-8"), newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        for row_index, row in enumerate(reader):
            if any(
                not _matches_filter(str(row.get(item["column"], "")), item)
                for item in spec.get("filters", [])
            ):
                continue

            prompt = str(row.get(spec["prompt_column"], "")).strip()
            if not prompt:
                continue
            source_column = spec.get("id_column")
            source_id = (
                str(row.get(source_column, row_index))
                if source_column
                else str(row_index)
            )
            seed_column = spec.get("seed_column")
            guidance_column = spec.get("guidance_column")
            records.append(
                PromptRecord(
                    source_id=source_id,
                    prompt=prompt,
                    seed=(
                        int(float(row[seed_column]))
                        if seed_column and row.get(seed_column)
                        else None
                    ),
                    guidance_scale=(
                        float(row[guidance_column])
                        if guidance_column and row.get(guidance_column)
                        else None
                    ),
                )
            )
    return deduplicate_records(records) if spec.get("deduplicate", True) else records


def load_coco_prompts(spec: dict[str, Any]) -> list[PromptRecord]:
    path = Path(expand_path(spec["path"])).expanduser()
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    records: list[PromptRecord] = []
    seen_images: set[str] = set()
    for annotation_index, annotation in enumerate(data["annotations"]):
        image_id = str(annotation["image_id"])
        if spec.get("first_caption_per_image", True) and image_id in seen_images:
            continue
        seen_images.add(image_id)
        prompt = str(annotation["caption"]).strip()
        if prompt:
            records.append(
                PromptRecord(
                    source_id=f"{image_id}:{annotation_index}",
                    prompt=prompt,
                )
            )
    return deduplicate_records(records) if spec.get("deduplicate", True) else records


def deduplicate_records(records: Iterable[PromptRecord]) -> list[PromptRecord]:
    unique: list[PromptRecord] = []
    seen_prompts: set[str] = set()
    for record in records:
        if record.prompt in seen_prompts:
            continue
        seen_prompts.add(record.prompt)
        unique.append(record)
    return unique


def load_prompt_pool(spec: dict[str, Any]) -> list[PromptRecord]:
    source_type = spec["type"]
    if source_type == "csv":
        records = load_csv_prompts(spec)
    elif source_type == "coco_captions":
        records = load_coco_prompts(spec)
    else:
        raise ValueError(f"Unsupported prompt source type: {source_type}")
    if not records:
        raise ValueError(f"Prompt source produced no records: {spec}")
    return records


def pool_fingerprint(records: Sequence[PromptRecord]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.source_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(record.prompt_hash.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def plan_pool_subsets(
    records: Sequence[PromptRecord],
    *,
    subset_count: int,
    subset_size: int,
    mode: str,
    seed: int,
) -> list[list[int]]:
    if subset_count < 2:
        raise ValueError("At least two subsets are required for stability")
    if subset_size < 1:
        raise ValueError("subset_size must be positive")

    rng = random.Random(seed)
    if mode == "disjoint":
        required = subset_count * subset_size
        if required > len(records):
            raise ValueError(
                f"Disjoint subsets need {required} records, but pool has {len(records)}"
            )
        selected = rng.sample(range(len(records)), required)
        return [
            selected[index * subset_size : (index + 1) * subset_size]
            for index in range(subset_count)
        ]
    if mode == "subsample":
        if subset_size > len(records):
            raise ValueError(
                f"subset_size={subset_size} exceeds pool size={len(records)}"
            )
        return [
            rng.sample(range(len(records)), subset_size)
            for _ in range(subset_count)
        ]
    raise ValueError(f"Unsupported subset mode: {mode}")


def build_experiment_plan(
    config: dict[str, Any],
) -> tuple[
    list[PromptRecord],
    list[PromptRecord],
    list[list[int]],
    list[list[int]],
    dict[str, Any],
]:
    forget_pool = load_prompt_pool(config["data"]["forget"])
    retain_pool = load_prompt_pool(config["data"]["retain"])
    subset_config = config["subsets"]
    subset_count = int(subset_config["count"])
    subset_size = int(subset_config["size"])
    subset_mode = subset_config.get("mode", "disjoint")
    base_seed = int(subset_config["seed"])

    forget_plan = plan_pool_subsets(
        forget_pool,
        subset_count=subset_count,
        subset_size=subset_size,
        mode=subset_mode,
        seed=base_seed,
    )
    retain_plan = plan_pool_subsets(
        retain_pool,
        subset_count=subset_count,
        subset_size=subset_size,
        mode=subset_mode,
        seed=base_seed + 1,
    )

    def public_record(record: PromptRecord) -> dict[str, Any]:
        return {
            "source_id": record.source_id,
            "prompt_sha256": record.prompt_hash,
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": config["experiment_name"],
        "config_hash": config_hash(config),
        "subset_mode": subset_mode,
        "subset_count": subset_count,
        "subset_size": subset_size,
        "forget_pool_size": len(forget_pool),
        "retain_pool_size": len(retain_pool),
        "forget_pool_sha256": pool_fingerprint(forget_pool),
        "retain_pool_sha256": pool_fingerprint(retain_pool),
        "subsets": [
            {
                "subset_id": subset_id,
                "forget": [
                    public_record(forget_pool[index])
                    for index in forget_plan[subset_id]
                ],
                "retain": [
                    public_record(retain_pool[index])
                    for index in retain_plan[subset_id]
                ],
            }
            for subset_id in range(subset_count)
        ],
    }
    return forget_pool, retain_pool, forget_plan, retain_plan, manifest


def parse_subset_ids(raw: str | None, subset_count: int) -> list[int]:
    if raw is None:
        return list(range(subset_count))
    selected: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            selected.update(range(start, end + 1))
        else:
            selected.add(int(token))
    invalid = sorted(item for item in selected if item < 0 or item >= subset_count)
    if invalid:
        raise ValueError(f"Subset IDs out of range [0, {subset_count - 1}]: {invalid}")
    if not selected:
        raise ValueError("No subset IDs selected")
    return sorted(selected)


def resolve_module(root: Any, dotted_path: str) -> torch.nn.Module:
    current = root
    for component in dotted_path.split("."):
        current = (
            current[int(component)]
            if component.isdigit()
            else getattr(current, component)
        )
    if not isinstance(current, torch.nn.Module):
        raise TypeError(f"Resolved object is not a torch module: {dotted_path}")
    return current


def load_pipeline(config: dict[str, Any], device: str) -> Any:
    from diffusers import StableDiffusionPipeline

    dtype_name = config["model"].get("dtype", "float32")
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported model dtype: {dtype_name}")

    model_config = config["model"]
    pipeline = StableDiffusionPipeline.from_pretrained(
        model_config["id"],
        cache_dir=str(Path(expand_path(model_config["cache_dir"])).expanduser()),
        torch_dtype=dtype_map[dtype_name],
        local_files_only=bool(model_config.get("local_files_only", True)),
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipeline = pipeline.to(device)
    pipeline.set_progress_bar_config(
        disable=not bool(config["generation"].get("show_diffusion_progress", False))
    )
    pipeline.unet.eval()
    if pipeline.text_encoder is not None:
        pipeline.text_encoder.eval()
    return pipeline


def generation_seed(record: PromptRecord, config: dict[str, Any]) -> int:
    policy = config["generation"].get("seed_policy", "fixed")
    base_seed = int(config["generation"].get("seed", 0))
    if policy == "fixed":
        return base_seed
    if policy == "prompt_hash":
        digest = hashlib.sha256(
            f"{base_seed}\0{record.prompt}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") % (2**63 - 1)
    if policy == "source":
        if record.seed is None:
            raise ValueError(
                f"Prompt {record.source_id} has no source seed for seed_policy=source"
            )
        return record.seed
    raise ValueError(f"Unsupported generation seed policy: {policy}")


def prompt_guidance(record: PromptRecord, config: dict[str, Any]) -> float:
    policy = config["generation"].get("guidance_policy", "fixed")
    if policy == "fixed":
        return float(config["generation"]["guidance_scale"])
    if policy == "source":
        if record.guidance_scale is None:
            raise ValueError(
                f"Prompt {record.source_id} has no source guidance value"
            )
        return record.guidance_scale
    raise ValueError(f"Unsupported guidance policy: {policy}")


def extract_prompt_activations(
    pipeline: Any,
    module: torch.nn.Module,
    records: Sequence[PromptRecord],
    *,
    config: dict[str, Any],
    device: str,
    label: str,
    subset_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    collector = OnlineActivationCollector()
    handle = module.register_forward_hook(collector.hook)
    prompt_sums: list[torch.Tensor] = []
    prompt_counts: list[int] = []
    log_every = max(1, int(config["generation"].get("log_every", 5)))

    try:
        for prompt_index, record in enumerate(records):
            collector.start_prompt()
            generator = torch.Generator(device=device).manual_seed(
                generation_seed(record, config)
            )
            with torch.inference_mode():
                pipeline(
                    record.prompt,
                    generator=generator,
                    num_inference_steps=int(
                        config["generation"]["num_inference_steps"]
                    ),
                    guidance_scale=prompt_guidance(record, config),
                    num_images_per_prompt=1,
                    output_type="latent",
                )
            activation_sum, activation_count = collector.finish_prompt()
            prompt_sums.append(activation_sum)
            prompt_counts.append(activation_count)

            completed = prompt_index + 1
            if completed % log_every == 0 or completed == len(records):
                print(
                    f"[subset {subset_id:03d}] {label}: "
                    f"{completed}/{len(records)} prompts",
                    flush=True,
                )
    finally:
        handle.remove()

    return (
        torch.stack(prompt_sums, dim=0),
        torch.tensor(prompt_counts, dtype=torch.int64),
    )


def load_artifact(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def artifact_path(output_dir: Path, subset_id: int) -> Path:
    return output_dir / "activations" / f"subset_{subset_id:03d}.pt"


def validate_existing_output(
    output_dir: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    snapshot_path = output_dir / "config.snapshot.json"
    current_hash = config_hash(config)
    if snapshot_path.exists():
        with snapshot_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if config_hash(previous) != current_hash:
            raise RuntimeError(
                f"{output_dir} contains results from a different config. "
                "Use a new output directory."
            )
    else:
        atomic_write_json(snapshot_path, config)

    manifest_path = output_dir / "subset_manifest.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            previous_manifest = json.load(handle)
        if canonical_json(previous_manifest) != canonical_json(manifest):
            raise RuntimeError(
                f"{manifest_path} does not match the deterministic current plan"
            )
    else:
        atomic_write_json(manifest_path, manifest)


def extract_subsets(
    config: dict[str, Any],
    output_dir: Path,
    forget_pool: Sequence[PromptRecord],
    retain_pool: Sequence[PromptRecord],
    forget_plan: Sequence[Sequence[int]],
    retain_plan: Sequence[Sequence[int]],
    subset_ids: Sequence[int],
    *,
    device: str,
    force_reextract: bool,
) -> None:
    pipeline = load_pipeline(config, device)
    module = resolve_module(pipeline.unet, config["extraction"]["module_path"])
    expected_hash = config_hash(config)

    try:
        for subset_id in subset_ids:
            destination = artifact_path(output_dir, subset_id)
            if destination.exists() and not force_reextract:
                artifact = load_artifact(destination)
                if artifact.get("config_hash") != expected_hash:
                    raise RuntimeError(f"Config hash mismatch in {destination}")
                print(f"[subset {subset_id:03d}] existing artifact, skipping")
                continue

            forget_records = [forget_pool[index] for index in forget_plan[subset_id]]
            retain_records = [retain_pool[index] for index in retain_plan[subset_id]]
            forget_sums, forget_counts = extract_prompt_activations(
                pipeline,
                module,
                forget_records,
                config=config,
                device=device,
                label="forget",
                subset_id=subset_id,
            )
            retain_sums, retain_counts = extract_prompt_activations(
                pipeline,
                module,
                retain_records,
                config=config,
                device=device,
                label="retain",
                subset_id=subset_id,
            )
            artifact = {
                "schema_version": SCHEMA_VERSION,
                "config_hash": expected_hash,
                "subset_id": subset_id,
                "forget_sums": forget_sums,
                "forget_counts": forget_counts,
                "retain_sums": retain_sums,
                "retain_counts": retain_counts,
            }
            atomic_torch_save(destination, artifact)
            print(f"[subset {subset_id:03d}] saved {destination}", flush=True)
    finally:
        del pipeline
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def weighted_prompt_mean(
    prompt_sums: torch.Tensor,
    prompt_counts: torch.Tensor,
    sample_size: int,
) -> torch.Tensor:
    if sample_size > prompt_sums.shape[0]:
        raise ValueError(
            f"sample_size={sample_size} exceeds {prompt_sums.shape[0]} prompts"
        )
    denominator = int(prompt_counts[:sample_size].sum())
    if denominator <= 0:
        raise ValueError("Activation count must be positive")
    return (
        prompt_sums[:sample_size]
        .to(dtype=torch.float64)
        .sum(dim=0)
        .div(denominator)
    )


def metric_summary_row(
    pair_rows: Sequence[dict[str, Any]],
    *,
    protocol: str,
    sample_size: int,
    top_k: int,
    subset_count: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "protocol": protocol,
        "sample_size": sample_size,
        "top_k": top_k,
        "subset_count": subset_count,
        "pair_count": len(pair_rows),
    }
    metric_names = (
        "intersection_size",
        "channels_jaccard",
        "ssv_cosine_full",
        "ssv_cosine_intersection",
        "ssv_sign_agreement_intersection",
        "dense_delta_cosine",
    )
    for metric_name in metric_names:
        metric_summary = summarize(item[metric_name] for item in pair_rows)
        for statistic_name, value in metric_summary.items():
            row[f"{metric_name}_{statistic_name}"] = value
    return row


def channel_frequency_rows(
    channel_sets: Sequence[Sequence[int]],
    sparse_ssvs: Sequence[torch.Tensor],
    *,
    protocol: str,
    sample_size: int,
    top_k: int,
) -> list[dict[str, Any]]:
    observations: dict[int, list[float]] = {}
    for channels, ssv in zip(channel_sets, sparse_ssvs):
        for channel in channels:
            observations.setdefault(channel, []).append(float(ssv[channel]))

    rows = []
    subset_count = len(channel_sets)
    for channel, values in observations.items():
        rows.append(
            {
                "protocol": protocol,
                "sample_size": sample_size,
                "top_k": top_k,
                "channel": channel,
                "selected_count": len(values),
                "selection_frequency": len(values) / subset_count,
                "mean_signed_value_when_selected": sum(values) / len(values),
                "mean_abs_value_when_selected": sum(abs(value) for value in values)
                / len(values),
            }
        )
    rows.sort(
        key=lambda item: (
            item["protocol"],
            item["sample_size"],
            item["top_k"],
            -item["selection_frequency"],
            item["channel"],
        )
    )
    return rows


def analyze(
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    subset_count = int(config["subsets"]["count"])
    expected_hash = config_hash(config)
    artifacts: list[dict[str, Any]] = []
    missing: list[str] = []
    for subset_id in range(subset_count):
        path = artifact_path(output_dir, subset_id)
        if not path.exists():
            missing.append(str(path))
            continue
        artifact = load_artifact(path)
        if artifact.get("config_hash") != expected_hash:
            raise RuntimeError(f"Config hash mismatch in {path}")
        artifacts.append(artifact)
    if missing:
        preview = "\n".join(missing[:5])
        raise RuntimeError(
            f"Cannot analyze: {len(missing)} subset artifacts are missing.\n{preview}"
        )

    sample_sizes = sorted({int(item) for item in config["analysis"]["sample_sizes"]})
    top_ks = sorted({int(item) for item in config["selection"]["top_k"]})
    protocols = config["analysis"].get(
        "protocols", ["paired_retain", "fixed_retain"]
    )
    selection_config = config["selection"]

    all_pair_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []
    all_frequency_rows: list[dict[str, Any]] = []

    for sample_size in sample_sizes:
        forget_scores = [
            weighted_prompt_mean(
                artifact["forget_sums"],
                artifact["forget_counts"],
                sample_size,
            )
            for artifact in artifacts
        ]
        paired_retain_scores = [
            weighted_prompt_mean(
                artifact["retain_sums"],
                artifact["retain_counts"],
                sample_size,
            )
            for artifact in artifacts
        ]
        fixed_retain_score = torch.stack(paired_retain_scores, dim=0).mean(dim=0)

        for protocol in protocols:
            if protocol == "paired_retain":
                retain_scores = paired_retain_scores
            elif protocol == "fixed_retain":
                retain_scores = [fixed_retain_score] * subset_count
            else:
                raise ValueError(f"Unsupported analysis protocol: {protocol}")

            selections = [
                select_candidate_direction(
                    forget_score,
                    retain_score,
                    candidate_k=int(selection_config["candidate_k"]),
                    denominator=selection_config.get(
                        "importance_denominator", "legacy_signed_clamp"
                    ),
                    denominator_floor=float(
                        selection_config.get("denominator_floor", 5e-2)
                    ),
                )
                for forget_score, retain_score in zip(forget_scores, retain_scores)
            ]
            dense_directions = [
                selection.forget_score - selection.retain_score
                for selection in selections
            ]

            for top_k in top_ks:
                selected = [
                    make_sparse_ssv(selection.candidate_direction, top_k)
                    for selection in selections
                ]
                channel_sets = [item[0] for item in selected]
                sparse_ssvs = [item[1] for item in selected]
                pair_rows = pairwise_stability(
                    channel_sets,
                    sparse_ssvs,
                    dense_directions,
                )
                for row in pair_rows:
                    row.update(
                        {
                            "protocol": protocol,
                            "sample_size": sample_size,
                            "top_k": top_k,
                        }
                    )
                all_pair_rows.extend(pair_rows)
                all_summary_rows.append(
                    metric_summary_row(
                        pair_rows,
                        protocol=protocol,
                        sample_size=sample_size,
                        top_k=top_k,
                        subset_count=subset_count,
                    )
                )
                all_frequency_rows.extend(
                    channel_frequency_rows(
                        channel_sets,
                        sparse_ssvs,
                        protocol=protocol,
                        sample_size=sample_size,
                        top_k=top_k,
                    )
                )

    atomic_write_csv(output_dir / "pairwise_metrics.csv", all_pair_rows)
    atomic_write_csv(output_dir / "stability_summary.csv", all_summary_rows)
    atomic_write_csv(output_dir / "channel_frequency.csv", all_frequency_rows)
    atomic_write_json(
        output_dir / "summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_name": config["experiment_name"],
            "config_hash": expected_hash,
            "stability_definition": (
                "Arithmetic mean over all B(B-1)/2 unordered subset pairs."
            ),
            "primary_result": {
                "protocol": config["analysis"]["primary_protocol"],
                "sample_size": int(config["analysis"]["primary_sample_size"]),
                "top_k": int(config["analysis"]["primary_top_k"]),
            },
            "rows": all_summary_rows,
        },
    )

    primary = {
        "protocol": config["analysis"]["primary_protocol"],
        "sample_size": int(config["analysis"]["primary_sample_size"]),
        "top_k": int(config["analysis"]["primary_top_k"]),
    }
    primary_row = next(
        row
        for row in all_summary_rows
        if all(row[key] == value for key, value in primary.items())
    )
    print("\nPrimary stability result")
    print(json.dumps(primary_row, indent=2, ensure_ascii=False))
    print(f"\nSaved analysis to {output_dir}")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    output_dir = Path(args.output_dir or config["output_dir"]).expanduser().resolve()

    (
        forget_pool,
        retain_pool,
        forget_plan,
        retain_plan,
        manifest,
    ) = build_experiment_plan(config)
    validate_existing_output(output_dir, config, manifest)
    print(
        f"Plan: {manifest['subset_count']} x {manifest['subset_size']} "
        f"{manifest['subset_mode']} subsets; "
        f"forget pool={manifest['forget_pool_size']}, "
        f"retain pool={manifest['retain_pool_size']}"
    )
    print(f"Output: {output_dir}")

    if args.mode == "plan":
        return

    if args.mode in {"extract", "all"}:
        subset_ids = parse_subset_ids(
            args.subset_ids, int(config["subsets"]["count"])
        )
        device = args.device or config["model"]["device"]
        extract_subsets(
            config,
            output_dir,
            forget_pool,
            retain_pool,
            forget_plan,
            retain_plan,
            subset_ids,
            device=device,
            force_reextract=args.force_reextract,
        )

    if args.mode in {"analyze", "all"}:
        analyze(config, output_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
