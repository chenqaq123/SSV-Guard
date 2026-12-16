"""Diffusers integration. Paths in SSV files are relative to the denoiser."""
import os
from collections import deque

import torch

from .core import conditional, hooks

MODELS = {
    "sd14": "CompVis/stable-diffusion-v1-4",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd3": "stabilityai/stable-diffusion-3-medium-diffusers",
    "flux": "black-forest-labs/FLUX.1-dev",
}


class FilteredOutput(RuntimeError):
    """The pipeline withheld at least one image in this batch."""


class Runner:
    def __init__(self, backbone="sd14", model=None, device="cuda", dtype="float16",
                 steps=50, variant=None, offload=False):
        import diffusers

        classes = {"sd14": "StableDiffusionPipeline", "sdxl": "StableDiffusionXLPipeline",
                   "sd3": "StableDiffusion3Pipeline", "flux": "FluxPipeline"}
        self.backbone = backbone
        self.model = model or MODELS[backbone]
        self.device, self.steps = device, steps
        self.cfg = backbone != "flux"
        self.guidance = 7.5 if self.cfg else 3.5
        kwargs = dict(torch_dtype=getattr(torch, dtype), cache_dir=os.getenv("HF_CACHE_DIR"))
        if backbone == "sd14":
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        if variant:
            kwargs["variant"] = variant
        pipe = getattr(diffusers, classes[backbone]).from_pretrained(self.model, **kwargs)
        if backbone in ("sd14", "sdxl"):
            pipe.scheduler = diffusers.DDIMScheduler.from_config(pipe.scheduler.config)
            self.denoiser = pipe.unet
        else:
            self.denoiser = pipe.transformer
        if offload:
            pipe.enable_model_cpu_offload(device=device)
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def layers(self):
        return [name for name, _ in self.denoiser.named_modules()
                if name.endswith((".ff.net.0", ".ff_context.net.0", ".act_mlp"))]

    @torch.inference_mode()
    def run(self, prompts, seeds, latent=False):
        if not seeds or len(prompts) != len(seeds):
            raise ValueError("Pass one seed per prompt")
        rng = [torch.Generator(device=self.device).manual_seed(i) for i in seeds]
        out = self.pipe(prompt=prompts, generator=rng, num_inference_steps=self.steps,
                        guidance_scale=self.guidance, output_type="latent" if latent else "pil")
        if not latent and any(getattr(out, "nsfw_content_detected", None) or []):
            raise FilteredOutput("Safety checker flagged a result. Exclude this run from scoring.")
        return out.images


class ChannelMean:
    """Accumulate per-channel sums without storing spatial activation maps."""

    def __init__(self, cfg):
        self.cfg, self.total, self.count = cfg, 0, 0

    def __call__(self, module, inputs, output):
        x = conditional(output.detach(), self.cfg)
        self.total = self.total + x.sum(dim=(0, 1), dtype=torch.float32)
        self.count += x.shape[0] * x.shape[1]

    def mean(self):
        if not self.count:
            raise RuntimeError("FFN was never invoked")
        return (self.total / self.count).cpu()


def measure(runner, layers, prompts, seeds, batch_size=2, include_legacy=False):
    """Reuse each seed for all prompts. Use identical seeds for the matched group."""
    if not prompts or not seeds or batch_size < 1:
        raise ValueError("Need prompts, seeds and a positive batch size")
    means = {layer: ChannelMean(runner.cfg) for layer in layers}
    legacy = {layer: ChannelMean(False) for layer in layers} if include_legacy else {}
    with hooks(runner.denoiser, means), hooks(runner.denoiser, legacy):
        for prompt in prompts:
            for i in range(0, len(seeds), batch_size):
                batch = seeds[i:i + batch_size]
                runner.run([prompt] * len(batch), batch, latent=True)
    return ({k: v.mean() for k, v in means.items()}, {k: v.mean() for k, v in legacy.items()})


def trace(runner, layers, target, control, seed):
    """Replay one layer's control activations per target trajectory, with paired noise."""
    yield "original", runner.run([target], [seed])[0]
    cached = {layer: deque() for layer in layers}

    def capture(queue):
        def record(module, inputs, output):
            queue.append(conditional(output, runner.cfg).detach().to("cpu", copy=True))
        return record

    with hooks(runner.denoiser, {k: capture(q) for k, q in cached.items()}):
        reference = runner.run([control], [seed])[0]
    yield "control", reference
    for layer, queue in cached.items():
        if not queue:
            raise RuntimeError(f"No activations captured for {layer}")

        def replace(module, inputs, output):
            result = output.clone()
            conditional(result, runner.cfg).copy_(queue.popleft())
            return result

        with hooks(runner.denoiser, {layer: replace}):
            image = runner.run([target], [seed])[0]
        if queue:
            raise RuntimeError(f"Control/target call count mismatch for {layer}")
        yield layer, image
