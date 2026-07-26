"""Shared utilities for the ImageNet-100 SSV scaling experiment.

The module covers four concerns that the driver scripts share:

* configuration loading, hashing and atomic artifact writing;
* concept-set construction (erase / retain / control) from ImageNet-1K;
* SSV extraction (online activation reduction, two-stage channel selection,
  per-concept best-layer choice);
* the two erasure hooks whose equivalence this experiment is meant to test.

Both hooks gate on the cosine similarity between the current activation on the
concept channels and the concept SSV, but they differ in the update they apply:

``multiplicative``
    The variant implemented in ``sd1x/notebooks/erase_objects.ipynb``.  With
    ``coefficient = (gamma - tau) * alpha`` it rescales the conditional branch
    by ``-coefficient`` and the unconditional branch by ``+coefficient``.

``subtractive``
    Additive steering, ``h_top <- h_top - alpha * gamma * v_top``, applied to the
    conditional branch only.

Both are applied from the unmodified activation of the current step, so the
result does not depend on the order in which concepts are listed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch


# ---------------------------------------------------------------------------
# Configuration and artifact IO
# ---------------------------------------------------------------------------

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


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for key in ("experiment_name", "output_dir", "model", "generation", "concepts",
                "extraction", "erasure"):
        if key not in config:
            raise ValueError(f"Config is missing the required key: {key}")
    return config


def resolve_repo_path(value: str) -> Path:
    """Expand placeholders and anchor relative paths at the repository root."""

    path = Path(expand_path(value))
    return path if path.is_absolute() else (Path(__file__).resolve().parents[2] / path)


def resolve_output_dir(config: dict[str, Any], repo_root: Path) -> Path:
    output_dir = Path(expand_path(config["output_dir"]))
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    return output_dir.resolve()


def resolve_images_root(config: dict[str, Any], output_dir: Path) -> Path:
    """Where the generated PNGs live while the sweep runs.

    The project directory is on an NFS mount whose small-file write cost is
    ~1.9 s per file, which would dominate the ~3.3 s it takes to sample an
    image.  ``erasure.images_root`` points the sweep at a local disk; the tree
    is archived back into ``output_dir`` afterwards by ``archive_images.py``.
    """

    root = expand_path(config.get("erasure", {}).get("images_root") or "")
    formatted = root.format(experiment_name=config["experiment_name"]) if root else ""
    if not formatted.strip("/"):
        return output_dir / "images"
    return Path(formatted).expanduser().resolve()


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(data, temporary)
    os.replace(temporary, path)


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def write_config_snapshot(output_dir: Path, config: dict[str, Any]) -> str:
    """Persist the config once and refuse to mix runs of different configs."""

    digest = config_hash(config)
    snapshot_path = output_dir / "config.snapshot.json"
    payload = {"config_hash": digest, "config": config}
    if snapshot_path.exists():
        with snapshot_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if previous.get("config_hash") != digest:
            raise RuntimeError(
                f"{output_dir} was produced by a different configuration "
                f"({previous.get('config_hash')} != {digest}). Use a new output_dir."
            )
    else:
        atomic_write_json(snapshot_path, payload)
    return digest


_SLUG_RE = re.compile(r"[^0-9a-zA-Z]+")


def slugify(name: str) -> str:
    slug = _SLUG_RE.sub("_", name).strip("_")
    if not slug:
        raise ValueError(f"Concept name slugifies to an empty string: {name!r}")
    return slug


# ---------------------------------------------------------------------------
# Concept sets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Concept:
    class_index: int
    name: str

    @property
    def slug(self) -> str:
        return slugify(self.name)


@dataclass(frozen=True)
class ConceptSets:
    erase: tuple[Concept, ...]
    retain: tuple[Concept, ...]
    control: Concept

    def all_extraction_concepts(self) -> tuple[Concept, ...]:
        return self.erase


def load_imagenet_classes(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        classes = [line.strip() for line in handle if line.strip()]
    if len(classes) != 1000:
        raise ValueError(f"Expected 1000 ImageNet classes, got {len(classes)}")
    return classes


def _stride_indices(spec: dict[str, Any]) -> list[int]:
    if spec.get("mode") != "stride":
        raise ValueError(f"Unsupported concept selection mode: {spec.get('mode')}")
    start = int(spec["start"])
    stride = int(spec["stride"])
    count = int(spec["count"])
    indices = [start + stride * i for i in range(count)]
    if indices[-1] >= 1000:
        raise ValueError(f"Concept indices leave the ImageNet range: {indices[-1]}")
    return indices


def build_concept_sets(config: dict[str, Any]) -> ConceptSets:
    """Erase / retain / control concepts, deterministically derived from config.

    ``erase`` is returned in the *nesting order* used by the scaling sweep: the
    first ``N`` entries form the erase set of size ``N``, so the subsets are
    strictly nested and a concept keeps its identity across all sweep points.
    """

    spec = config["concepts"]
    classes = load_imagenet_classes(resolve_repo_path(spec["class_list"]))

    erase_indices = _stride_indices(spec["erase"])
    retain_indices = _stride_indices(spec["retain"])
    control_index = int(spec["control_index"])

    overlap = set(erase_indices) & set(retain_indices)
    if overlap:
        raise ValueError(f"Erase and retain concept sets overlap: {sorted(overlap)}")
    if control_index in erase_indices:
        raise ValueError("The control concept must not be an erased concept")

    order = list(range(len(erase_indices)))
    generator = torch.Generator().manual_seed(int(spec["order_seed"]))
    permutation = torch.randperm(len(order), generator=generator).tolist()
    ordered_erase = [erase_indices[i] for i in permutation]

    return ConceptSets(
        erase=tuple(Concept(i, classes[i]) for i in ordered_erase),
        retain=tuple(Concept(i, classes[i]) for i in retain_indices),
        control=Concept(control_index, classes[control_index]),
    )


def subset_sizes(config: dict[str, Any], num_erase: int) -> list[int]:
    sizes = sorted({int(n) for n in config["erasure"]["subset_sizes"]})
    if sizes[-1] > num_erase:
        raise ValueError(f"subset_sizes asks for {sizes[-1]} of {num_erase} concepts")
    return sizes


# ---------------------------------------------------------------------------
# Pipeline and activation collection
# ---------------------------------------------------------------------------

def resolve_module(root: Any, dotted_path: str) -> torch.nn.Module:
    current = root
    for component in dotted_path.split("."):
        current = current[int(component)] if component.isdigit() else getattr(current, component)
    return current


def load_pipeline(config: dict[str, Any], device: str):
    from diffusers import StableDiffusionPipeline

    model = config["model"]
    dtype = {"float32": torch.float32, "float16": torch.float16}[model["dtype"]]
    pipeline = StableDiffusionPipeline.from_pretrained(
        model["id"],
        cache_dir=str(Path(expand_path(model["cache_dir"])).expanduser()),
        torch_dtype=dtype,
        local_files_only=bool(model.get("local_files_only", True)),
        safety_checker=None,
        requires_safety_checker=False,
    )

    scheduler = config["generation"].get("scheduler", "default")
    if scheduler == "ddim":
        from diffusers import DDIMScheduler

        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    elif scheduler != "default":
        raise ValueError(f"Unsupported scheduler: {scheduler}")

    pipeline = pipeline.to(device)
    pipeline.unet.eval()
    if pipeline.text_encoder is not None:
        pipeline.text_encoder.eval()
    pipeline.set_progress_bar_config(
        disable=not config["generation"].get("show_diffusion_progress", False)
    )
    return pipeline


class OnlineActivationCollector:
    """Accumulate per-channel activation sums without retaining the tensors.

    ``[steps, 2, tokens, d_ff]`` activations are several hundred megabytes per
    prompt per layer.  Summing over every axis except the channel axis, exactly
    as ``select_features_official.ipynb`` does after flattening, gives the same
    mean while keeping only ``d_ff`` floats per layer.
    """

    def __init__(self, num_layers: int) -> None:
        self._sums: list[torch.Tensor | None] = [None] * num_layers
        self._counts: list[int] = [0] * num_layers
        self._active = False

    def start(self) -> None:
        self._active = True

    def stop(self) -> None:
        self._active = False

    def make_hook(self, layer_index: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            if not self._active:
                return
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Expected a tensor activation, got {type(output)!r}")
            if output.ndim < 2:
                raise ValueError(f"Expected activation rank >= 2, got {output.ndim}")
            reduced = output.detach().to(dtype=torch.float32).sum(
                dim=tuple(range(output.ndim - 1))
            )
            current = self._sums[layer_index]
            self._sums[layer_index] = reduced if current is None else current + reduced
            self._counts[layer_index] += output.numel() // output.shape[-1]

        return hook

    def result(self) -> tuple[list[torch.Tensor], list[int]]:
        if any(item is None for item in self._sums):
            raise RuntimeError("At least one layer captured no activations")
        return [item.detach().to("cpu") for item in self._sums], list(self._counts)


def collect_concept_activations(
    pipeline: Any,
    modules: Sequence[torch.nn.Module],
    prompts: Sequence[str],
    *,
    seeds: Sequence[int],
    device: str,
    num_inference_steps: int,
    guidance_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-layer activation sums ``[L, d_ff]`` and row counts ``[L]``."""

    if len(prompts) != len(seeds):
        raise ValueError("prompts and seeds must have the same length")

    collector = OnlineActivationCollector(len(modules))
    handles = [
        module.register_forward_hook(collector.make_hook(index))
        for index, module in enumerate(modules)
    ]
    try:
        collector.start()
        for prompt, seed in zip(prompts, seeds):
            generator = torch.Generator(device=device).manual_seed(int(seed))
            with torch.inference_mode():
                pipeline(
                    prompt,
                    generator=generator,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=1,
                )
        collector.stop()
    finally:
        for handle in handles:
            handle.remove()

    sums, counts = collector.result()
    return torch.stack(sums, dim=0), torch.tensor(counts, dtype=torch.long)


# ---------------------------------------------------------------------------
# SSV selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LayerSelection:
    channels: tuple[int, ...]
    values: tuple[float, ...]
    peak_ratio: float


def select_layer_ssv(
    forget_score: torch.Tensor,
    retain_score: torch.Tensor,
    *,
    candidate_k: int,
    denominator_floor: float,
    top_k: int,
    denominator: str = "legacy_signed_clamp",
) -> LayerSelection:
    """Two-stage channel selection, reproducing ``select_features_official.ipynb``.

    ``legacy_signed_clamp`` is the shipped rule, ``|f| / max(r, floor)``.
    ``abs_delta`` is the alternative ``|f - r| / max(|r|, floor)``, kept available
    for an ablation.
    """

    forget = forget_score.detach().to("cpu", torch.float64)
    retain = retain_score.detach().to("cpu", torch.float64)
    if forget.shape != retain.shape:
        raise ValueError(f"Score shapes differ: {tuple(forget.shape)} vs {tuple(retain.shape)}")
    if denominator_floor <= 0:
        raise ValueError("denominator_floor must be positive")

    floor = torch.full_like(retain, denominator_floor)
    if denominator == "legacy_signed_clamp":
        importance = forget.abs() / torch.maximum(retain, floor)
    elif denominator == "abs_delta":
        importance = (forget - retain).abs() / torch.maximum(retain.abs(), floor)
    else:
        raise ValueError(f"Unsupported denominator: {denominator}")

    candidate_k = min(candidate_k, forget.numel())
    candidates = _stable_topk(importance, candidate_k, use_abs=False)

    direction = torch.zeros_like(forget)
    candidate_index = torch.tensor(candidates, dtype=torch.long)
    direction[candidate_index] = forget[candidate_index] - retain[candidate_index]

    channels = _stable_topk(direction, top_k, use_abs=True)
    values = tuple(float(direction[i]) for i in channels)
    peak_ratio = abs(values[0]) / max(abs(values[-1]), 1e-12)
    return LayerSelection(channels=channels, values=values, peak_ratio=peak_ratio)


def _stable_topk(values: torch.Tensor, k: int, *, use_abs: bool) -> tuple[int, ...]:
    """Deterministic Top-k; ties resolve to the lower channel index."""

    vector = values.detach().to("cpu", torch.float64)
    if not 1 <= k <= vector.numel():
        raise ValueError(f"k must be in [1, {vector.numel()}], got {k}")
    scores = vector.abs() if use_abs else vector
    order = sorted(range(scores.numel()), key=lambda i: (-float(scores[i]), i))
    return tuple(order[:k])


def truncate_ssv(channels: Sequence[int], values: Sequence[float], k: int) -> tuple[list[int], list[float]]:
    """Keep the ``k`` largest-magnitude entries of an already ranked SSV."""

    paired = sorted(zip(channels, values), key=lambda item: (-abs(item[1]), item[0]))[:k]
    return [int(c) for c, _ in paired], [float(v) for _, v in paired]


def pick_best_layer(per_layer: dict[str, LayerSelection], rule: str = "peak_ratio") -> str:
    """Choose the layer that represents a concept most sharply.

    ``peak_ratio`` matches ``analysis_channels_1k.py``: the ratio between the
    largest and the smallest retained |value|, i.e. how peaked the layer's
    concept direction is.  ``max_abs`` is a simpler magnitude rule.
    """

    if rule == "peak_ratio":
        key = lambda item: (item[1].peak_ratio, item[0])  # noqa: E731
    elif rule == "max_abs":
        key = lambda item: (abs(item[1].values[0]), item[0])  # noqa: E731
    else:
        raise ValueError(f"Unsupported layer_selection rule: {rule}")
    return max(per_layer.items(), key=key)[0]


# ---------------------------------------------------------------------------
# Erasure hooks
# ---------------------------------------------------------------------------

@dataclass
class LayerPlan:
    """All concepts that intervene on one FFN layer."""

    layer: str
    names: list[str] = field(default_factory=list)
    channel_matrix: torch.Tensor | None = None   # [n_concepts, k] long
    vector_matrix: torch.Tensor | None = None    # [n_concepts, k] float
    entry_channel: torch.Tensor | None = None    # [n_concepts * k] long
    entry_concept: torch.Tensor | None = None    # [n_concepts * k] long

    def to(self, device: str, dtype: torch.dtype) -> "LayerPlan":
        return LayerPlan(
            layer=self.layer,
            names=list(self.names),
            channel_matrix=self.channel_matrix.to(device),
            vector_matrix=self.vector_matrix.to(device=device, dtype=dtype),
            entry_channel=self.entry_channel.to(device),
            entry_concept=self.entry_concept.to(device),
        )


def build_layer_plans(concept_ssvs: Sequence[dict[str, Any]]) -> dict[str, LayerPlan]:
    """Group per-concept SSVs by the layer they act on.

    Every concept must contribute the same number of channels so the plan can be
    represented as a dense ``[n_concepts, k]`` matrix.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in concept_ssvs:
        grouped.setdefault(entry["layer"], []).append(entry)

    plans: dict[str, LayerPlan] = {}
    for layer, entries in grouped.items():
        widths = {len(entry["channels"]) for entry in entries}
        if len(widths) != 1:
            raise ValueError(f"Layer {layer} mixes SSV widths {sorted(widths)}")
        channel_matrix = torch.tensor([entry["channels"] for entry in entries], dtype=torch.long)
        vector_matrix = torch.tensor([entry["values"] for entry in entries], dtype=torch.float32)
        n_concepts, width = channel_matrix.shape
        entry_concept = torch.arange(n_concepts).repeat_interleave(width)
        plans[layer] = LayerPlan(
            layer=layer,
            names=[entry["name"] for entry in entries],
            channel_matrix=channel_matrix,
            vector_matrix=vector_matrix,
            entry_channel=channel_matrix.reshape(-1),
            entry_concept=entry_concept,
        )
    return plans


def _split_cfg(output: torch.Tensor) -> int:
    """Return the per-branch batch size of a ``[2B, tokens, d_ff]`` CFG batch.

    ``diffusers`` concatenates the unconditional and conditional halves, so the
    first ``B`` rows are unconditional and the last ``B`` are conditional.  With
    ``B = 1`` this is exactly the ``[uncond, cond]`` layout the notebooks assume.
    """

    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected a tensor activation, got {type(output)!r}")
    if output.ndim != 3 or output.shape[0] % 2 != 0:
        raise ValueError(
            "The erasure hook expects a CFG batch [uncond, cond] of even size, got "
            f"shape={tuple(output.shape)}"
        )
    return output.shape[0] // 2


def _cosine_gamma(output: torch.Tensor, plan: LayerPlan, batch: int) -> torch.Tensor:
    """Cosine similarity between the token-mean conditional activation and each SSV.

    Returns ``[batch, n_concepts]``; each generated image is gated on its own
    activation, so batching is equivalent to generating the images one by one.
    """

    token_mean = output.narrow(0, batch, batch).mean(dim=1)      # [B, d_ff]
    activations = token_mean[:, plan.channel_matrix]             # [B, n_concepts, k]
    return torch.nn.functional.cosine_similarity(
        activations, plan.vector_matrix.unsqueeze(0), dim=2, eps=1e-12
    )


def _resolve_channel_owner(
    plan: LayerPlan, gamma: torch.Tensor, d_ff: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign every claimed channel to the concept with the largest gamma.

    Returns the claimed channel indices ``[m]`` and, per sample, the winning
    concept id ``[batch, m]``.  Ties break towards the lower concept id so the
    result stays deterministic.
    """

    batch = gamma.shape[0]
    num_concepts = plan.vector_matrix.shape[0]
    entry_channel = plan.entry_channel.unsqueeze(0).expand(batch, -1)
    entry_gamma = gamma[:, plan.entry_concept]                   # [B, E]

    best = torch.full((batch, d_ff), float("-inf"), device=gamma.device, dtype=gamma.dtype)
    best.scatter_reduce_(1, entry_channel, entry_gamma, reduce="amax")
    winners = entry_gamma >= best.gather(1, entry_channel)

    candidate = torch.where(
        winners,
        plan.entry_concept.unsqueeze(0).expand(batch, -1),
        torch.full_like(entry_channel, num_concepts),
    )
    owner = torch.full((batch, d_ff), num_concepts, device=gamma.device, dtype=torch.long)
    owner.scatter_reduce_(1, entry_channel, candidate, reduce="amin")

    channels = torch.unique(plan.entry_channel)
    return channels, owner[:, channels].clamp_(max=num_concepts - 1)


def make_multiplicative_hook(plan: LayerPlan, *, alpha: float, tau: float) -> Callable[..., Any]:
    """The ``object_infer.ipynb`` sign-flipping rescale, generalised to N concepts.

    Per concept, ``coefficient = (gamma - tau) * alpha`` scales the conditional
    branch by ``-coefficient`` and the unconditional branch by ``+coefficient``
    whenever ``gamma > tau``.  Channels claimed by several concepts are driven by
    the most strongly aligned concept, which keeps the intervention bounded --
    compounding the factors instead would grow like ``alpha^m``.
    """

    def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        batch = _split_cfg(output)
        d_ff = output.shape[-1]
        gamma = _cosine_gamma(output, plan, batch)
        active = gamma > tau
        if not bool(active.any()):
            return output

        magnitude = (gamma - tau) * alpha
        coefficient_cond = torch.where(active, -magnitude, torch.ones_like(magnitude))
        coefficient_uncond = torch.where(active, magnitude, torch.ones_like(magnitude))

        channels, owner = _resolve_channel_owner(plan, gamma, d_ff)
        factor_cond = coefficient_cond.gather(1, owner).unsqueeze(1)      # [B, 1, m]
        factor_uncond = coefficient_uncond.gather(1, owner).unsqueeze(1)

        modified = output.clone()
        modified.narrow(0, batch, batch)[:, :, channels] = (
            output.narrow(0, batch, batch)[:, :, channels] * factor_cond.to(output.dtype)
        )
        modified.narrow(0, 0, batch)[:, :, channels] = (
            output.narrow(0, 0, batch)[:, :, channels] * factor_uncond.to(output.dtype)
        )
        return modified

    return hook


def make_subtractive_hook(plan: LayerPlan, *, alpha: float, tau: float) -> Callable[..., Any]:
    """Additive steering: ``h_top <- h_top - alpha * gamma * v_top``.

    Concept updates are summed, so overlapping channels accumulate their
    respective corrections and the result is independent of concept order.
    """

    def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        batch = _split_cfg(output)
        d_ff = output.shape[-1]
        gamma = _cosine_gamma(output, plan, batch)
        active = gamma > tau
        if not bool(active.any()):
            return output

        scale = torch.where(active, gamma, torch.zeros_like(gamma)) * alpha   # [B, n_c]
        contributions = (scale.unsqueeze(2) * plan.vector_matrix.unsqueeze(0)).reshape(batch, -1)
        delta = torch.zeros(batch, d_ff, device=output.device, dtype=output.dtype)
        delta.index_add_(1, plan.entry_channel, contributions.to(output.dtype))

        modified = output.clone()
        modified.narrow(0, batch, batch).sub_(delta.unsqueeze(1))
        return modified

    return hook


HOOK_FACTORIES: dict[str, Callable[..., Callable[..., Any]]] = {
    "multiplicative": make_multiplicative_hook,
    "subtractive": make_subtractive_hook,
}


class ErasureSession:
    """Register the erasure hooks for one concept subset, then remove them."""

    def __init__(
        self,
        pipeline: Any,
        concept_ssvs: Sequence[dict[str, Any]],
        *,
        variant: str,
        alpha: float,
        tau: float,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if variant not in HOOK_FACTORIES:
            raise ValueError(f"Unknown erasure variant: {variant}")
        self._pipeline = pipeline
        self._plans = {
            layer: plan.to(device, dtype)
            for layer, plan in build_layer_plans(concept_ssvs).items()
        }
        self._variant = variant
        self._alpha = alpha
        self._tau = tau
        self._handles: list[Any] = []

    def __enter__(self) -> "ErasureSession":
        factory = HOOK_FACTORIES[self._variant]
        for layer, plan in self._plans.items():
            module = resolve_module(self._pipeline.unet, layer)
            hook = factory(plan, alpha=self._alpha, tau=self._tau)
            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @property
    def layers(self) -> list[str]:
        return sorted(self._plans)


# ---------------------------------------------------------------------------
# SSV artifact loading
# ---------------------------------------------------------------------------

def load_ssv_table(output_dir: Path) -> dict[str, Any]:
    path = Path(output_dir) / "ssv" / "ssv_all.json"
    if not path.exists():
        raise FileNotFoundError(f"SSV table not found: {path}. Run extract_ssv.py first.")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ssv_entries_for(
    table: dict[str, Any],
    names: Iterable[str],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Materialise the ``k``-channel SSV of each requested concept."""

    entries = []
    for name in names:
        record = table["concepts"][name]
        channels, values = truncate_ssv(record["channels"], record["values"], top_k)
        entries.append({"name": name, "layer": record["layer"], "channels": channels, "values": values})
    return entries
