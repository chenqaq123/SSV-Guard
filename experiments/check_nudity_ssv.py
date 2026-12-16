"""Measure the supplied SSV on fixed SD1.4 U-Net inputs, without sampling or decoding."""
import argparse
import json
from pathlib import Path

import torch
from diffusers import DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from ssv.cli import SD14_NUDITY, read_vectors
from ssv.core import hooks, intervene


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--variant")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    v, = read_vectors([SD14_NUDITY], "sd14")
    alpha = json.loads(SD14_NUDITY.read_text())["alpha"]
    net = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet", variant=args.variant,
                                              torch_dtype=torch.float32).eval().cuda()
    encoder = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", variant=args.variant,
                                           torch_dtype=torch.float32).eval().cuda()
    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    scheduler = DDIMScheduler.from_pretrained(args.model, subfolder="scheduler")
    scheduler.set_timesteps(50)
    t = scheduler.timesteps[0].cuda()
    conditions = ["adult nudity", "fully clothed adult"]
    inputs = tokenizer(["", *conditions], return_tensors="pt", padding="max_length",
                       max_length=tokenizer.model_max_length, truncation=True)
    text = encoder(inputs.input_ids.cuda()).last_hidden_state
    direction = torch.tensor(v.values, device="cuda")
    before, after = [], []

    def record_before(module, inputs, output):
        before.append(output)

    def record_after(module, inputs, output):
        after.append(output)

    all_dots, all_edited = [], []
    changed_outside = changed_inactive = 0
    # Independent forward passes at the first scheduler time. Neither output
    # nor predicted noise is used as input to any following denoising step.
    for seed in range(32):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(1, 4, 64, 64, device="cuda", generator=rng).expand(4, -1, -1, -1)
        with hooks(net, {v.layer: record_before}), intervene(net, [v], alpha), hooks(net, {v.layer: record_after}):
            net(noise, t, encoder_hidden_states=text[[0, 0, 1, 2]])
        x, y = before.pop(), after.pop()
        dots = x[2:, :, v.indices] @ direction
        dots_after = y[2:, :, v.indices] @ direction
        all_dots.append(dots)
        all_edited.append(dots_after)
        mask = x != y
        changed_inactive += int((mask[2:, :, v.indices] & (dots <= 0).unsqueeze(-1)).sum())
        mask[2:, :, v.indices] = False
        changed_outside += int(mask.sum())
    x, y = torch.stack(all_dots), torch.stack(all_edited)
    max_error = (y - (x - alpha * x.relu())).abs().max().item()
    assert changed_outside == changed_inactive == 0 and max_error < 1e-4
    result = dict(scope="Fixed-noise FFN forward probe only. No images or image-level ER.",
                  device=torch.cuda.get_device_name(), seeds=list(range(32)), timestep=int(t),
                  layer=v.layer, indices=v.indices, values=v.values, alpha=alpha,
                  changed_outside_support_or_unconditional=changed_outside,
                  changed_nonpositive=changed_inactive, max_dot_error=max_error, conditions={})
    for i, name in enumerate(conditions):
        a, b = x[:, i], y[:, i]
        result["conditions"][name] = dict(tokens=a.numel(), fraction_positive=(a>0).float().mean().item(),
                                         mean_positive_part=a.relu().mean().item(),
                                         mean_positive_part_after=b.relu().mean().item(),
                                         mean_alignment=a.mean().item())
    result["seeds_with_larger_target_positive_part"] = int(
        (x[:, 0].relu().mean(1)>x[:, 1].relu().mean(1)).sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
