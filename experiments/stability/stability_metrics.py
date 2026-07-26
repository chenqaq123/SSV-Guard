"""Metrics and channel/SSV selection for concept stability experiments."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class SelectionResult:
    """Intermediate scores used to construct a sparse semantic vector (SSV)."""

    forget_score: torch.Tensor
    retain_score: torch.Tensor
    importance_score: torch.Tensor
    candidate_direction: torch.Tensor
    candidate_channels: tuple[int, ...]


def _as_cpu_float64(vector: torch.Tensor) -> torch.Tensor:
    if vector.ndim != 1:
        raise ValueError(f"Expected a 1-D tensor, got shape={tuple(vector.shape)}")
    return vector.detach().to(device="cpu", dtype=torch.float64)


def _stable_topk(values: torch.Tensor, k: int, *, use_abs: bool) -> tuple[int, ...]:
    """Return a deterministic Top-k, resolving ties by the lower channel index."""

    vector = _as_cpu_float64(values)
    if not 1 <= k <= vector.numel():
        raise ValueError(f"k must be in [1, {vector.numel()}], got {k}")

    scores = vector.abs() if use_abs else vector
    ordered = sorted(
        range(scores.numel()),
        key=lambda index: (-float(scores[index]), index),
    )
    return tuple(ordered[:k])


def select_candidate_direction(
    forget_score: torch.Tensor,
    retain_score: torch.Tensor,
    *,
    candidate_k: int,
    denominator: str = "legacy_signed_clamp",
    denominator_floor: float = 5e-2,
) -> SelectionResult:
    """Reproduce the project's two-stage channel selection.

    ``legacy_signed_clamp`` exactly follows ``select_features_official.ipynb``:

        abs(forget) / maximum(retain, floor)

    ``absolute_retain_clamp`` is also available for an ablation:

        abs(forget) / maximum(abs(retain), floor)
    """

    forget = _as_cpu_float64(forget_score)
    retain = _as_cpu_float64(retain_score)
    if forget.shape != retain.shape:
        raise ValueError(
            f"forget/retain shapes differ: {tuple(forget.shape)} vs {tuple(retain.shape)}"
        )
    if denominator_floor <= 0:
        raise ValueError("denominator_floor must be positive")

    floor = torch.full_like(retain, denominator_floor)
    if denominator == "legacy_signed_clamp":
        importance_denominator = torch.maximum(retain, floor)
    elif denominator == "absolute_retain_clamp":
        importance_denominator = torch.maximum(retain.abs(), floor)
    else:
        raise ValueError(f"Unsupported denominator: {denominator}")

    importance = forget.abs() / importance_denominator
    candidate_k = min(candidate_k, forget.numel())
    candidate_channels = _stable_topk(importance, candidate_k, use_abs=False)

    direction = torch.zeros_like(forget)
    candidate_index = torch.tensor(candidate_channels, dtype=torch.long)
    direction[candidate_index] = forget[candidate_index] - retain[candidate_index]

    return SelectionResult(
        forget_score=forget,
        retain_score=retain,
        importance_score=importance,
        candidate_direction=direction,
        candidate_channels=candidate_channels,
    )


def make_sparse_ssv(
    candidate_direction: torch.Tensor,
    top_k: int,
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Keep the Top-k absolute entries of a candidate direction."""

    direction = _as_cpu_float64(candidate_direction)
    channels = _stable_topk(direction, top_k, use_abs=True)
    sparse = torch.zeros_like(direction)
    channel_index = torch.tensor(channels, dtype=torch.long)
    sparse[channel_index] = direction[channel_index]
    return channels, sparse


def jaccard(left: Iterable[int], right: Iterable[int]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 1.0
    return len(left_set & right_set) / len(union)


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left_vector = _as_cpu_float64(left)
    right_vector = _as_cpu_float64(right)
    if left_vector.shape != right_vector.shape:
        raise ValueError(
            f"Cosine inputs differ: {tuple(left_vector.shape)} vs "
            f"{tuple(right_vector.shape)}"
        )
    denominator = float(left_vector.norm() * right_vector.norm())
    if denominator == 0:
        return None
    return float(torch.dot(left_vector, right_vector) / denominator)


def intersection_direction_metrics(
    left_channels: Sequence[int],
    right_channels: Sequence[int],
    left_ssv: torch.Tensor,
    right_ssv: torch.Tensor,
) -> tuple[int, float | None, float | None]:
    """Compare SSV values only on channels selected by both replicates."""

    intersection = sorted(set(left_channels) & set(right_channels))
    if not intersection:
        return 0, None, None

    indices = torch.tensor(intersection, dtype=torch.long)
    left_values = _as_cpu_float64(left_ssv)[indices]
    right_values = _as_cpu_float64(right_ssv)[indices]
    cosine = cosine_similarity(left_values, right_values)
    sign_agreement = float(
        (torch.sign(left_values) == torch.sign(right_values))
        .to(dtype=torch.float64)
        .mean()
    )
    return len(intersection), cosine, sign_agreement


def summarize(values: Iterable[float | None]) -> dict[str, float | int | None]:
    finite_values = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not finite_values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": len(finite_values),
        "mean": statistics.fmean(finite_values),
        "std": statistics.stdev(finite_values) if len(finite_values) > 1 else 0.0,
        "min": min(finite_values),
        "max": max(finite_values),
    }


def pairwise_stability(
    channel_sets: Sequence[Sequence[int]],
    sparse_ssvs: Sequence[torch.Tensor],
    dense_directions: Sequence[torch.Tensor],
) -> list[dict[str, float | int | None]]:
    """Compute every pair used by the stability estimators."""

    if not (len(channel_sets) == len(sparse_ssvs) == len(dense_directions)):
        raise ValueError("All replicate collections must have the same length")
    if len(channel_sets) < 2:
        raise ValueError("At least two replicates are required")

    rows: list[dict[str, float | int | None]] = []
    for left_index in range(len(channel_sets)):
        for right_index in range(left_index + 1, len(channel_sets)):
            intersection_size, intersection_cosine, sign_agreement = (
                intersection_direction_metrics(
                    channel_sets[left_index],
                    channel_sets[right_index],
                    sparse_ssvs[left_index],
                    sparse_ssvs[right_index],
                )
            )
            rows.append(
                {
                    "subset_a": left_index,
                    "subset_b": right_index,
                    "intersection_size": intersection_size,
                    "channels_jaccard": jaccard(
                        channel_sets[left_index], channel_sets[right_index]
                    ),
                    "ssv_cosine_full": cosine_similarity(
                        sparse_ssvs[left_index], sparse_ssvs[right_index]
                    ),
                    "ssv_cosine_intersection": intersection_cosine,
                    "ssv_sign_agreement_intersection": sign_agreement,
                    "dense_delta_cosine": cosine_similarity(
                        dense_directions[left_index],
                        dense_directions[right_index],
                    ),
                }
            )
    return rows

