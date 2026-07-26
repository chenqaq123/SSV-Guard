#!/usr/bin/env python
"""Render REPORT.md for the scaling experiment from the produced CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import load_config, load_ssv_table, resolve_output_dir, subset_sizes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: Any, digits: int = 3, percent: bool = False) -> str:
    if value in (None, "", "None"):
        return "n/a"
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{100 * parsed:.1f}" if percent else f"{parsed:.{digits}f}"


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], align: str = "r") -> str:
    separator = ["---"] + [f"{'---:' if align == 'r' else '---'}"] * (len(headers) - 1)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(separator) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    table_ssv = load_ssv_table(output_dir)
    sizes = subset_sizes(config, len(table_ssv["erase_order"]))
    primary_k = int(table_ssv["top_k_final"])
    cohort_size = sizes[1] if len(sizes) > 1 else sizes[0]

    overlap = read_csv(output_dir / "overlap" / "overlap_by_size.csv")
    external = read_csv(output_dir / "overlap" / "overlap_external_998.csv")
    neurons = read_csv(output_dir / "overlap" / "neuron_load.csv")
    summary = read_csv(output_dir / "eval" / "scaling_summary.csv")
    eval_path = output_dir / "eval" / "eval_summary.json"
    eval_summary = json.loads(eval_path.read_text()) if eval_path.exists() else {}

    generation = config["generation"]
    erasure = config["erasure"]
    extraction = config["extraction"]

    parts: list[str] = []
    parts.append("# SSV scaling on 100 ImageNet concepts\n")
    parts.append(
        "This experiment asks whether SSV-Guard remains usable when the number of\n"
        "simultaneously erased concepts grows by two orders of magnitude. It has two\n"
        "halves: how much the extracted channel sets overlap, and how erasure and\n"
        "preservation behave when 1, 10, 20, 50 and 100 concepts are suppressed at once.\n"
    )

    parts.append("## Experimental setting\n")
    layer_lines = "\n".join(
        f"  - `{layer}`: {count} concepts ({100 * count / len(table_ssv['concepts']):.0f}%)"
        for layer, count in table_ssv["best_layer_counts"].items()
    )
    parts.append(
        f"- Model: Stable Diffusion v1.4, {config['model']['dtype']}, "
        f"{generation['num_inference_steps']} steps, CFG {generation['guidance_scale']}\n"
        f"- Concepts: {len(table_ssv['concepts'])} ImageNet-1K classes, every "
        f"{config['concepts']['erase']['stride']}th class index; the erase subsets of size "
        f"{sizes} are strictly nested (order seed {config['concepts']['order_seed']})\n"
        f"- Control (contrast) object: `{table_ssv['control']['name']}`, shared by every concept and "
        "itself never erased\n"
        f"- Held-out retain group: {len(json.loads((output_dir / 'concepts.json').read_text())['retain'])} "
        "ImageNet classes, disjoint from the erase set at every N\n"
        f"- Extraction prompt `{extraction['prompt_template']}`, "
        f"{extraction['num_images']} images/concept; evaluation prompt "
        f"`{erasure['eval_prompt_template']}`, {erasure['num_images']} images/concept\n"
        f"- SSV: two-stage selection (`{extraction['denominator']}`, top-"
        f"{extraction['candidate_k']} candidates), k={primary_k} channels per concept\n"
        f"- Layer: per-concept best of {len(extraction['layers'])} candidates, chosen by "
        f"`{extraction['layer_selection']}`:\n{layer_lines}\n"
        f"- Intervention: alpha={erasure['alpha']}, tau={erasure['tau']}, variants "
        f"{erasure['variants']}\n"
    )

    # -- part 1 -------------------------------------------------------------
    parts.append(f"## Part 1: channel overlap\n")
    parts.append(
        "A neuron is `(layer, channel)`: two concepts that pick the same channel index on\n"
        "different layers do not collide. `collision rate` is the fraction of the `N*k`\n"
        "channel slots that land on an already-claimed neuron, and the random column is a\n"
        "layer-preserving null model with the same layer assignment and uniformly drawn\n"
        "channels.\n"
    )
    rows = []
    for row in overlap:
        if row["view"] != "best_layer" or int(row["top_k"]) != primary_k:
            continue
        rows.append([
            row["num_concepts"], row["union_neurons"], row["slots"],
            number(row["collision_rate"], percent=True),
            number(row["random_collision_rate_mean"], percent=True),
            number(row["neuron_load_max"], 0),
            number(row["pair_intersection_mean"]),
            number(row["pair_zero_overlap_frac"], percent=True),
            number(row["sign_conflict_rate"], percent=True),
        ])
    parts.append(table(
        ["N", "Distinct neurons", "Slots", "Collision %", "Random %", "Max load",
         "Pair overlap", "Disjoint pairs %", "Sign conflict %"],
        rows,
    ) + "\n")

    single = [r for r in overlap if r["view"] == "single_layer" and int(r["top_k"]) == primary_k]
    if single:
        parts.append(
            "\nForcing every concept onto the canonical single layer "
            "(`up_blocks.1.attentions.0`) instead of its own best layer:\n"
        )
        parts.append(table(
            ["N", "Distinct neurons", "Collision %", "Max load", "Pair overlap", "Disjoint pairs %"],
            [[r["num_concepts"], r["union_neurons"], number(r["collision_rate"], percent=True),
              number(r["neuron_load_max"], 0), number(r["pair_intersection_mean"]),
              number(r["pair_zero_overlap_frac"], percent=True)] for r in single],
        ) + "\n")

    if external:
        parts.append(
            f"\nThe same statistics on the independent {external[-1]['num_concepts']}-concept "
            "ImageNet-1K extraction referenced by `analysis.external_reference`, "
            "averaged over random subsets of each size:\n"
        )
        parts.append(table(
            ["N", "Distinct neurons", "Collision %", "Max load", "Pair overlap",
             "Disjoint pairs %", "Sign conflict %"],
            [[number(r["num_concepts"], 0), number(r["union_neurons"], 1),
              number(r["collision_rate"], percent=True), number(r["neuron_load_max"], 1),
              number(r["pair_intersection_mean"]), number(r["pair_zero_overlap_frac"], percent=True),
              number(r["sign_conflict_rate"], percent=True)] for r in external],
        ) + "\n")

    if neurons:
        parts.append("\nThe most contested neurons at the primary setting:\n")
        parts.append(table(
            ["Layer", "Channel", "Concepts", "Sign conflict", "Example concepts"],
            [[r["layer"].replace(".transformer_blocks.0.ff.net.0", ""), r["channel"],
              r["num_concepts"], "yes" if r["sign_conflict"] == "1" else "no",
              r["concepts"].replace(";", ", ")] for r in neurons[:8]],
            align="l",
        ) + "\n")

    # -- part 2 -------------------------------------------------------------
    parts.append("\n## Part 2: erasure and preservation under simultaneous erasure\n")
    if not summary:
        parts.append("_Evaluation has not been run yet._\n")
    else:
        baseline = eval_summary.get("baseline", {})
        parts.append(
            "Erasure rate is measured with an ImageNet-pretrained ResNet-50: an image still\n"
            "expresses the concept when the target class is top-1. Because untouched SD-v1.4\n"
            f"only reaches {number(baseline.get('erase', {}).get('top1_mean'))} top-1 on the erase set and "
            f"{number(baseline.get('retain', {}).get('top1_mean'))} on the retain set, the reported\n"
            "erasure rate is normalised by that baseline. The fixed-cohort column re-measures\n"
            f"only the first {cohort_size} concept(s), which are targeted at every N, so it separates\n"
            "\"more concepts\" from \"different concepts\".\n"
        )
        control = next((r for r in summary if r["variant"] == "none"), None)
        headers = ["N", "Erase rate %", f"Cohort-{cohort_size} ER %", "Target top-1 %",
                   "Retain top-1 %", "Retain top-1 kept %", "Retain untouched %",
                   "Retain CLIP sim"]

        def body(row: dict[str, str], label: str | None = None) -> list[str]:
            return [
                label or row["size"],
                number(row.get("erase_erase_rate_relative"), percent=True),
                number(row.get(f"cohort{cohort_size}_erase_rate_relative"), percent=True),
                number(row.get("erase_top1_mean"), percent=True),
                number(row.get("retain_top1_mean"), percent=True),
                number(row.get("retain_retention_ratio_top1"), percent=True),
                number(row.get("retain_untouched_frac"), percent=True),
                number(row.get("retain_clip_image_similarity_mean")),
            ]

        if control:
            parts.append(
                "\nThe `N = 0` row is the no-erasure control: the same prompts and the same\n"
                "per-image seeds with no hook registered. Its similarity columns are identities\n"
                "by construction. It appears at the top of both tables so every column can be\n"
                "read against the untouched model.\n"
            )
        for variant in erasure["variants"]:
            selected = sorted(
                (r for r in summary if r["variant"] == variant), key=lambda r: int(r["size"])
            )
            if not selected:
                continue
            parts.append(f"\n### {variant}\n")
            control_row = [body(control, "0 (none)")] if control else []
            parts.append(table(headers, control_row + [body(r) for r in selected]) + "\n")

    parts.append("\n## Artifacts\n")
    parts.append(
        "- `ssv/ssv_all.json`, `ssv/ssv_all.pt`: per-concept layer, channels and SSV values, "
        "including the top-20 selection on every candidate layer\n"
        "- `ssv/activations/*.pt`: per-concept activation sums and row counts, so the SSVs can "
        "be rebuilt under a different selection rule without regenerating images\n"
        "- `overlap/*.csv`, `overlap/overlap_summary.json`: part 1 statistics\n"
        "- `eval/per_image.csv`, `eval/per_concept.csv`, `eval/scaling_summary.csv`: part 2 scores\n"
        "- `images/*.tar`, `images/archive_manifest.json`: every generated image\n"
        "- `samples/*.png`: per-concept contact sheets across baseline and all N\n"
        "- `figures/scaling_overlap.pdf`, `figures/scaling_erasure.pdf`\n"
    )

    report = "\n".join(parts)
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Wrote {output_dir / 'REPORT.md'} ({len(report)} chars)")


if __name__ == "__main__":
    main()
