"""
Run SSV channel selection on ImageNet-1K concepts across 4 GPUs.
Each GPU processes 250 concepts (one shard). All 4 FFN layers are
hooked simultaneously in a single forward pass for efficiency.

Usage:
    python run_channel_selection.py --gpu_id 1 --shard_id 0
    python run_channel_selection.py --gpu_id 3 --shard_id 1
    python run_channel_selection.py --gpu_id 5 --shard_id 2
    python run_channel_selection.py --gpu_id 7 --shard_id 3
"""

import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")

import argparse
import json
import os
import torch
from diffusers import StableDiffusionPipeline


# ============================================================
# Config
# ============================================================
CACHE_DIR = HF_CACHE_DIR
MODEL_ID = "CompVis/stable-diffusion-v1-4"
NUM_INFERENCE_STEPS = 28
NUM_IMAGES_PER_CONCEPT = 5
TOP_K_FILTER = 512
TOP_K_FINAL = 20
TOTAL_CONCEPTS = 1000
CONCEPTS_PER_GPU = 250
OUTPUT_DIR = "./channel_selection_results"

IMAGENET_CLASSES_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"


# ============================================================
# Helpers
# ============================================================
def load_imagenet_classes(path="imagenet_classes.txt"):
    if not os.path.exists(path):
        import urllib.request
        print(f"Downloading ImageNet classes to {path}...")
        urllib.request.urlretrieve(IMAGENET_CLASSES_URL, path)
    with open(path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    assert len(classes) == 1000, f"Expected 1000 classes, got {len(classes)}"
    return classes


def build_prompts(class_name, num_images):
    forget_prompts = [f"a photo of a {class_name}"] * num_images
    retain_prompts = [f"a photo"] * num_images
    return forget_prompts, retain_prompts


def get_modules(pipe):
    return [
        pipe.unet.mid_block.attentions[0].transformer_blocks[0].ff.net[0],
        pipe.unet.up_blocks[1].attentions[0].transformer_blocks[0].ff.net[0],
        pipe.unet.up_blocks[1].attentions[1].transformer_blocks[0].ff.net[0],
        pipe.unet.up_blocks[1].attentions[2].transformer_blocks[0].ff.net[0],
    ]


def collect_activations_all_layers(pipe, prompts, modules, device):
    """Run inference once, hook all layers simultaneously."""
    layer_tensors = [[] for _ in range(len(modules))]

    def make_hook(layer_idx):
        def hook_fn(mod, inp, out):
            layer_tensors[layer_idx].append(out.cpu().detach())
        return hook_fn

    handles = []
    for idx, module in enumerate(modules):
        handles.append(module.register_forward_hook(make_hook(idx)))

    try:
        for i, prompt in enumerate(prompts):
            with torch.no_grad():
                generator = torch.Generator(device=device).manual_seed(i)
                _ = pipe(prompt, generator=generator, num_inference_steps=NUM_INFERENCE_STEPS).images[0]
    finally:
        for h in handles:
            h.remove()

    return [torch.stack(t, dim=0) for t in layer_tensors]


def compute_topk_channels(forget_tensors, retain_tensors):
    forget_flat = forget_tensors.reshape(-1, forget_tensors.shape[-1])
    retain_flat = retain_tensors.reshape(-1, retain_tensors.shape[-1])

    forget_score = forget_flat.mean(dim=0)
    retain_score = retain_flat.mean(dim=0)

    importance = torch.abs(forget_score) / torch.maximum(
        retain_score, torch.tensor(5e-2, device=retain_score.device)
    )

    filter_indices = torch.topk(importance, k=TOP_K_FILTER).indices
    mask = torch.zeros(forget_score.shape, dtype=torch.bool)
    mask[filter_indices] = True

    masked_forget = torch.where(mask, forget_score, torch.tensor(0.0))
    masked_retain = torch.where(mask, retain_score, torch.tensor(0.0))
    vector = masked_forget - masked_retain

    topk_indices = torch.topk(torch.abs(vector), k=TOP_K_FINAL).indices
    topk_values = vector[topk_indices]

    return topk_indices.tolist(), topk_values.tolist()


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, required=True, help="CUDA device id")
    parser.add_argument("--shard_id", type=int, required=True, choices=[0, 1, 2, 3],
                        help="Concept shard (0-3), each processes 250 concepts")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}"
    os.makedirs(args.output_dir, exist_ok=True)

    start_idx = args.shard_id * CONCEPTS_PER_GPU
    end_idx = start_idx + CONCEPTS_PER_GPU
    print(f"[Shard {args.shard_id} | GPU {args.gpu_id}] Concepts {start_idx}-{end_idx - 1}")

    print(f"[Shard {args.shard_id}] Loading model...")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, cache_dir=CACHE_DIR, torch_dtype=torch.float32
    )
    pipe = pipe.to(device)
    pipe.safety_checker = None

    classes = load_imagenet_classes()
    modules = get_modules(pipe)

    results = {}
    for concept_idx in range(start_idx, end_idx):
        class_name = classes[concept_idx]
        progress = concept_idx - start_idx + 1
        print(f"[Shard {args.shard_id}] [{progress}/{CONCEPTS_PER_GPU}] "
              f"Concept {concept_idx}: {class_name}")

        forget_prompts, retain_prompts = build_prompts(class_name, NUM_IMAGES_PER_CONCEPT)

        # One forward pass hooks all 4 layers simultaneously
        forget_all_layers = collect_activations_all_layers(pipe, forget_prompts, modules, device)
        retain_all_layers = collect_activations_all_layers(pipe, retain_prompts, modules, device)

        concept_result = {}
        for layer_idx in range(len(modules)):
            topk_indices, topk_values = compute_topk_channels(
                forget_all_layers[layer_idx], retain_all_layers[layer_idx]
            )
            concept_result[f"layer_{layer_idx}"] = {
                "topk_indices": topk_indices,
                "topk_values": topk_values,
            }

        results[class_name] = {
            "concept_idx": concept_idx,
            "layers": concept_result,
        }

        if progress % 10 == 0:
            output_path = os.path.join(args.output_dir, f"results_shard{args.shard_id}.json")
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"[Shard {args.shard_id}] Saved intermediate ({len(results)} concepts)")

    output_path = os.path.join(args.output_dir, f"results_shard{args.shard_id}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Shard {args.shard_id}] Done. {len(results)} concepts -> {output_path}")


if __name__ == "__main__":
    main()