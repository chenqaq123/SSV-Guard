"""Shared CLI for localization, extraction and generation on Diffusers backbones."""
import argparse
import csv
import json
import os
from contextlib import nullcontext
from pathlib import Path

from .core import SSV, intervene, select
from .pipeline import MODELS, Runner, measure, trace

SD14_NUDITY = Path(__file__).resolve().parents[1] / "sd1x/vectors/nudity.json"


def read_vectors(paths, backbone):
    vectors = []
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("backbone") != backbone:
            raise ValueError(f"Backbone mismatch in {path}, expected {backbone}")
        if data.get("method") not in {"paper", "provided"}:
            raise ValueError(f"{path} has an unsupported SSV source.")
        vectors.extend(SSV(**v) for v in data["vectors"])
    if not vectors:
        raise ValueError("No SSVs in selected files")
    return vectors


def generation_requests(args):
    if args.csv:
        with args.csv.open(newline="", encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                seed = int(row.get("evaluation_seed") or row.get("seed") or args.seed + i - 1)
                yield i, row[args.prompt_column], seed, row.get("evaluation_guidance")
    else:
        for i in range(args.count):
            yield i + 1, args.prompt, args.seed + i, None


def add_options(p, action):
    p.add_argument("--backbone", choices=MODELS, default="sd14")
    p.add_argument("--model", help="Diffusers checkpoint directory or model id")
    p.add_argument("--variant", help="For example, fp16 when loading variant filenames")
    p.add_argument("--device", default="cuda")
    p.add_argument("--offload", action="store_true", help="Enable Diffusers model CPU offload")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path(os.getenv("SSV_OUTPUT_DIR", "outputs")))
    if action in ("extract", "trace"):
        p.add_argument("--layer", action="append", help="Denoiser FFN path, repeat to inspect more layers")
        p.add_argument("--target", action="append", required=True)
        p.add_argument("--control", action="append", required=True)
        p.add_argument("--count", type=int, default=10 if action == "extract" else 1)
        if action == "extract":
            p.add_argument("--k", type=int, default=5)
            p.add_argument("--batch-size", type=int, default=2)
    if action in ("erase", "baseline"):
        group = p.add_mutually_exclusive_group(required=True)
        group.add_argument("--prompt")
        group.add_argument("--csv", type=Path, help="Prompt CSV, with optional evaluation_seed and evaluation_guidance")
        p.add_argument("--prompt-column", default="prompt")
        p.add_argument("--count", type=int, default=1, help="Number of seeds in single-prompt mode")
        if action == "erase":
            p.add_argument("--ssv", nargs="+", type=Path,
                           help="SSV file(s). SD1.4 defaults to the supplied nudity vector. Required for other backbones.")
            p.add_argument("--alpha", type=float, default=2.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("layers", "trace", "extract", "erase", "baseline"):
        add_options(commands.add_parser(name), name)
    args = p.parse_args(argv)
    backbone, action = args.backbone, args.action
    if args.steps < 1 or getattr(args, "count", 1) < 1:
        p.error("Steps and count must be positive")
    if action in ("trace", "extract") and len(args.target) != len(args.control):
        p.error("One matched control is required per target")
    vectors = []
    if action == "erase":
        if not args.ssv and backbone != "sd14":
            p.error(f"--ssv is required for {backbone}")
        vectors = read_vectors(args.ssv or [SD14_NUDITY], backbone)
    runner = Runner(backbone, args.model, args.device, args.dtype, args.steps, args.variant, args.offload)
    available = runner.layers()
    if action == "layers":
        print(*available, sep="\n")
        return
    layers = getattr(args, "layer", None) or available
    unknown = (set(layers) | {v.layer for v in vectors}) - set(available)
    if unknown or not layers:
        p.error(f"Invalid FFN paths {unknown}. Available layers: {available}")
    seeds = list(range(args.seed, args.seed + args.count))
    args.output.mkdir(parents=True, exist_ok=True)
    if action == "trace":
        for i, (target, control) in enumerate(zip(args.target, args.control)):
            for seed in seeds:
                for name, img in trace(runner, layers, target, control, seed):
                    img.save(args.output / f"{i}_{seed}_{name}.png")
    elif action == "extract":
        f, _ = measure(runner, layers, args.target, seeds, args.batch_size)
        r, _ = measure(runner, layers, args.control, seeds, args.batch_size)
        for layer in layers:
            v = select(layer, f[layer], r[layer], args.k)
            doc = dict(backbone=backbone, model=runner.model, method="paper", vectors=[v.to_dict()],
                       targets=args.target, controls=args.control, seeds=seeds, steps=runner.steps,
                       cfg_branch="conditional" if runner.cfg else "all", guidance=runner.guidance)
            path = args.output / f"{layer}.json"
            path.write_text(json.dumps(doc, indent=2) + "\n")
            print(path)
    else:
        default_guidance = runner.guidance
        for i, prompt, seed, guidance in generation_requests(args):
            runner.guidance = float(guidance or default_guidance)
            cfg = runner.cfg and runner.guidance > 1.0
            context = intervene(runner.denoiser, vectors, args.alpha, cfg) if vectors else nullcontext()
            with context:
                image = runner.run([prompt], [seed])[0]
            image.save(args.output / f"{i}.png")


if __name__ == "__main__":
    main()
