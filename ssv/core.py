"""Channel selection and minimum-change projection (paper Sections 3 and 4)."""
import math
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class SSV:
    layer: str
    indices: list[int]
    values: list[float]

    def __post_init__(self):
        if not self.layer or not self.indices or len(self.indices) != len(self.values):
            raise ValueError("Expected a layer and paired channel indices and weights")
        if len(set(self.indices)) != len(self.indices) or any(
            type(i) is not int or i < 0 for i in self.indices
        ):
            raise ValueError("Channel indices must be unique non-negative integers")
        if not all(math.isfinite(x) for x in self.values):
            raise ValueError("Non-finite SSV coefficients")

    def to_dict(self):
        return asdict(self)


def select(layer, f, r, k=5):
    """Direct top-k by relative activation shift, retaining the signed delta."""
    if f.ndim != 1 or f.shape != r.shape or not 1 <= k <= f.numel():
        raise ValueError("Expected matching channel means and a valid k")
    delta = f.float() - r.float()
    scores = delta.abs() / r.float().abs().clamp_min(1e-6)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite FFN statistics")
    idx = scores.topk(k).indices
    return SSV(layer, idx.tolist(), delta[idx].tolist())


def _project(h, directions, gram, independent):
    # Unit columns preserve half-spaces. Zero vectors impose no constraint.
    b = h @ directions
    if independent:
        return b.relu() @ directions.T

    # Solve the dual NNLS problem by cyclic coordinate descent. Each row is
    # a distinct token. Test the projected gradient (KKT) before accepting.
    multipliers = torch.zeros_like(b)
    tolerance = 1e-6 * (1 + b.abs().amax(dim=-1, keepdim=True))
    for sweep in range(512):
        for j in range(b.shape[-1]):
            residual = b[..., j] - multipliers @ gram[:, j]
            multipliers[..., j] = (multipliers[..., j] + residual).relu()
        if sweep % 8 == 7:
            update = (multipliers + b - multipliers @ gram).relu() - multipliers
            if torch.all(update.abs() <= tolerance):
                return multipliers @ directions.T
    raise RuntimeError("Joint projection did not converge. Check nearly collinear SSVs.")


def conditional(output, cfg):
    if output.ndim != 3 or (cfg and output.shape[0] % 2):
        raise ValueError("Expected FFN output [batch, tokens, channels] with valid CFG layout")
    return output[output.shape[0] // 2:] if cfg else output


class Projection:
    """One hook per layer, with a single update on the union of its channels."""

    def __init__(self, vectors, alpha=2.0, cfg=True):
        if not vectors or len({v.layer for v in vectors}) != 1:
            raise ValueError("Projection expects one or more SSVs for the same layer")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected finite nonnegative alpha")
        self.alpha, self.cfg = alpha, cfg
        union = sorted({i for v in vectors for i in v.indices})
        positions = {idx: pos for pos, idx in enumerate(union)}
        matrix = torch.zeros(len(union), len(vectors), dtype=torch.float32)
        for j, v in enumerate(vectors):
            matrix[[positions[i] for i in v.indices], j] = torch.tensor(v.values, dtype=torch.float32)
        norms = matrix.norm(dim=0)
        matrix /= torch.where(norms > 0, norms, 1)
        self.indices = torch.tensor(union)
        self.max_index = union[-1]
        self.directions = matrix
        self.gram = matrix.T @ matrix
        self.independent = bool((self.gram.triu(1) == 0).all())

    def __call__(self, module, inputs, output):
        if not self.alpha:
            return output
        if self.max_index >= output.shape[-1]:
            raise ValueError("SSV channel exceeds the current layer width")
        if self.indices.device != output.device:
            self.indices = self.indices.to(output.device)
            self.directions = self.directions.to(output.device)
            self.gram = self.gram.to(output.device)
        h = conditional(output, self.cfg).index_select(-1, self.indices).float()
        correction = _project(h, self.directions, self.gram, self.independent)
        result = output.clone()
        conditional(result, self.cfg).index_copy_(
            -1, self.indices, (h - self.alpha * correction).to(output.dtype)
        )
        return result


@contextmanager
def hooks(model, callbacks):
    with ExitStack() as stack:
        for layer, callback in callbacks.items():
            handle = model.get_submodule(layer).register_forward_hook(callback)
            stack.callback(handle.remove)
        yield


def intervene(model, vectors, alpha=2.0, cfg=True):
    grouped = {}
    for v in vectors:
        grouped.setdefault(v.layer, []).append(v)
    if not grouped:
        raise ValueError("No steering vectors supplied")
    return hooks(model, {key: Projection(group, alpha, cfg) for key, group in grouped.items()})
