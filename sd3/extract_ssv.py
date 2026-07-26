
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
from diffusers import StableDiffusion3Pipeline
import os
import torch
import json

device = "cuda:2"

cache_dir = HF_CACHE_DIR
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers",
    cache_dir=cache_dir,
    torch_dtype=torch.float16,
).to(device)

pipe.safety_checker = None

# --- 定义所有要 hook 的模块 ---
modules = []
module_names = []
for i in range(24):
    modules.append(pipe.transformer.transformer_blocks[i].ff.net[0])
    module_names.append(f"ff.{i}")
for i in range(23):  # ff_context 只有 0~22
    modules.append(pipe.transformer.transformer_blocks[i].ff_context.net[0])
    module_names.append(f"ff_context.{i}")

D_forget = [
    "an airliner flying in the sky",
] * 10

D_retain = [
    "a bird flying in the sky",
] * 10


def collect_activations_efficient(pipe, prompts, modules):
    """在 hook 内部直接做累加，不存原始 tensor，避免内存爆炸"""
    sum_cache = {idx: None for idx in range(len(modules))}
    count_cache = {idx: 0 for idx in range(len(modules))}

    def make_hook(idx):
        def hook_fn(module, input, output):
            val = output.cpu().detach().float()
            val_mean = val.reshape(-1, val.shape[-1]).mean(dim=0)
            if sum_cache[idx] is None:
                sum_cache[idx] = val_mean
            else:
                sum_cache[idx] += val_mean
            count_cache[idx] += 1
        return hook_fn

    handles = []
    for idx, module in enumerate(modules):
        handles.append(module.register_forward_hook(make_hook(idx)))

    try:
        for i, p in enumerate(prompts):
            print(f"  Processing prompt {i+1}/{len(prompts)}: {p[:50]}...")
            with torch.no_grad():
                generator = torch.Generator().manual_seed(i)
                pipe(p, generator=generator)
            torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()

    # 返回每个 module 的 mean activation（一个 1D 向量）
    scores = {}
    for idx in range(len(modules)):
        scores[idx] = sum_cache[idx] / count_cache[idx]
    return scores


# --- 收集 forget 和 retain 的激活 ---
print("Collecting forget activations...")
forget_scores = collect_activations_efficient(pipe, D_forget, modules)

print("Collecting retain activations...")
retain_scores = collect_activations_efficient(pipe, D_retain, modules)

# --- 对每个 module 计算 importance score 和 topk ---
topk_indices_list = []
topk_values_list = []

for idx in range(len(modules)):
    forget_score = forget_scores[idx]
    retain_score = retain_scores[idx]

    importance_score = torch.abs(forget_score) / torch.maximum(
        retain_score, torch.tensor(5e-2, device=retain_score.device)
    )
    topk_indices = torch.topk(importance_score, k=512).indices
    mask = torch.zeros(forget_score.shape, dtype=torch.bool)
    mask[topk_indices] = 1

    masked_forget_score = torch.where(mask, forget_score, torch.tensor(0.0))
    masked_retain_score = torch.where(mask, retain_score, torch.tensor(0.0))

    vector = masked_forget_score - masked_retain_score
    k = 200
    topk_idx = torch.topk(torch.abs(vector), k=k).indices
    topk_val = vector[topk_idx]

    topk_indices_list.append(topk_idx.numpy().tolist())
    topk_values_list.append(topk_val.float().numpy().tolist())

data = {
    "indices": topk_indices_list,
    "values": topk_values_list,
}
with open(os.environ.get("SSV_TABLE", "sd3_ssv_airliner.json"), "w") as f:
    json.dump(data, f, indent=2)

print("Done!")