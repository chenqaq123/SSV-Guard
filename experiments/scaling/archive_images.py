#!/usr/bin/env python
"""Archive the locally staged sweep images back into the project directory.

The sweep writes PNGs to a local disk because the project tree is on an NFS
mount that costs ~1.9 s per small file.  This script moves the result back as a
handful of sequential streams instead of ~7k individual writes: one uncompressed
tar per ``(variant, N)`` group, plus a small set of qualitative contact sheets
that stay browsable without unpacking anything.

Verify or unpack an archive with::

    tar -tf outputs/scaling/<exp>/images/multiplicative_N100.tar | head
    tar -xf outputs/scaling/<exp>/images/multiplicative_N100.tar -C /somewhere
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssv_lib import (  # noqa: E402
    atomic_write_json,
    load_config,
    load_ssv_table,
    resolve_images_root,
    resolve_output_dir,
    slugify,
    subset_sizes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = "baseline"
THUMBNAIL = 224
LABEL_HEIGHT = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("all", "tar", "samples"), default="all")
    parser.add_argument("--sample-concepts", type=int, default=8)
    parser.add_argument("--sample-seed-count", type=int, default=2)
    parser.add_argument("--skip-hash", action="store_true")
    return parser.parse_args()


def group_directories(images_root: Path) -> list[tuple[str, Path]]:
    """Every ``(archive_name, directory)`` pair worth its own tar."""

    groups: list[tuple[str, Path]] = []
    baseline = images_root / BASELINE
    if baseline.is_dir():
        groups.append((BASELINE, baseline))
    for variant_dir in sorted(images_root.iterdir()):
        if not variant_dir.is_dir() or variant_dir.name == BASELINE:
            continue
        for size_dir in sorted(variant_dir.iterdir()):
            if size_dir.is_dir():
                groups.append((f"{variant_dir.name}_{size_dir.name}", size_dir))
    return groups


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tar(name: str, directory: Path, destination: Path, *, skip_hash: bool) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{name}.tar"
    temporary = target.with_suffix(".tar.partial")
    files = sorted(directory.rglob("*.png"))

    started = time.time()
    with tarfile.open(temporary, "w") as archive:
        for path in files:
            archive.add(path, arcname=str(Path(name) / path.relative_to(directory)))
    temporary.replace(target)

    size = target.stat().st_size
    record = {
        "archive": target.name,
        "source": str(directory),
        "num_images": len(files),
        "bytes": size,
        "seconds": round(time.time() - started, 1),
    }
    if not skip_hash:
        record["sha256"] = sha256_of(target)
    print(f"  {target.name}: {len(files)} images, {size / 2**20:.0f} MiB, {record['seconds']}s", flush=True)
    return record


def load_thumbnail(path: Path) -> Image.Image | None:
    if not path.exists():
        return None
    image = Image.open(path).convert("RGB")
    return image.resize((THUMBNAIL, THUMBNAIL), Image.LANCZOS)


def contact_sheet(
    images_root: Path,
    concept_slug: str,
    group: str,
    *,
    variants: Sequence[str],
    sizes: Sequence[int],
    seeds: Sequence[int],
    title: str,
) -> Image.Image:
    """One row per (variant, seed); columns are baseline followed by each N."""

    columns = ["baseline"] + [f"N={n}" for n in sizes]
    rows = [(variant, seed) for variant in variants for seed in seeds]
    width = THUMBNAIL * len(columns)
    height = LABEL_HEIGHT * 2 + (THUMBNAIL + LABEL_HEIGHT) * len(rows)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title, fill="black")

    for column, label in enumerate(columns):
        draw.text((column * THUMBNAIL + 4, LABEL_HEIGHT + 4), label, fill="black")

    for row_index, (variant, seed) in enumerate(rows):
        top = LABEL_HEIGHT * 2 + row_index * (THUMBNAIL + LABEL_HEIGHT)
        draw.text((4, top), f"{variant}  seed {seed}", fill="black")
        cells = [images_root / BASELINE / group / concept_slug / f"{seed:03d}.png"]
        cells += [
            images_root / variant / f"N{size:03d}" / group / concept_slug / f"{seed:03d}.png"
            for size in sizes
        ]
        for column, path in enumerate(cells):
            thumbnail = load_thumbnail(path)
            if thumbnail is not None:
                sheet.paste(thumbnail, (column * THUMBNAIL, top + LABEL_HEIGHT))
    return sheet


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, REPO_ROOT)
    images_root = resolve_images_root(config, output_dir)
    if not images_root.exists():
        raise FileNotFoundError(f"No staged images at {images_root}")

    table = load_ssv_table(output_dir)
    sizes = subset_sizes(config, len(table["erase_order"]))
    variants = list(config["erasure"]["variants"])
    seeds = [int(config["erasure"]["seed_start"]) + i for i in range(args.sample_seed_count)]
    destination = output_dir / "images"

    manifest: dict[str, Any] = {"images_root": str(images_root), "archives": []}

    if args.mode in {"all", "tar"}:
        print(f"Archiving {images_root} -> {destination}")
        for name, directory in group_directories(images_root):
            manifest["archives"].append(
                write_tar(name, directory, destination, skip_hash=args.skip_hash)
            )
        manifest["total_images"] = sum(item["num_images"] for item in manifest["archives"])
        manifest["total_bytes"] = sum(item["bytes"] for item in manifest["archives"])
        atomic_write_json(destination / "archive_manifest.json", manifest)
        print(f"Archived {manifest['total_images']} images "
              f"({manifest['total_bytes'] / 2**30:.2f} GiB)")

    if args.mode in {"all", "samples"}:
        sample_dir = output_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        erase_concepts = table["erase_order"][:args.sample_concepts]
        retain_concepts = [
            item["name"] for item in
            __import__("json").loads((output_dir / "concepts.json").read_text())["retain"]
        ][:max(2, args.sample_concepts // 4)]

        print(f"Writing contact sheets for {len(erase_concepts)} erased and "
              f"{len(retain_concepts)} retained concepts")
        for group, names in (("erase", erase_concepts), ("retain", retain_concepts)):
            for name in names:
                sheet = contact_sheet(
                    images_root, slugify(name), group,
                    variants=variants, sizes=sizes, seeds=seeds,
                    title=f"{group}: {name}",
                )
                sheet.save(sample_dir / f"{group}_{slugify(name)}.png")
        print(f"  wrote {sample_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
