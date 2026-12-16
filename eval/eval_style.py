"""Artist style erasure (CLIP style similarity) and COCO FID evaluation utilities."""

import argparse
import os
from typing import List

import torch
from PIL import Image

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")

def resolve_clip_path(hf_cache_dir: str) -> str:
    local_path = os.path.join(hf_cache_dir, "openai--clip-vit-base-patch32")
    return local_path if os.path.isdir(local_path) else "openai/clip-vit-base-patch32"

def collect_images(root_dir: str) -> List[str]:
    paths: List[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(dirpath, fname))
    return paths

def eval_style_clip(image_dirs: List[str], style: str, hf_cache_dir: str, device: str) -> None:
    from transformers import CLIPModel, CLIPProcessor

    model_path = resolve_clip_path(hf_cache_dir)
    model = CLIPModel.from_pretrained(model_path).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_path)
    logit_scale = model.logit_scale.exp().item()

    scores = []
    for img_dir in image_dirs:
        img_paths = collect_images(img_dir)
        if not img_paths:
            print(f"[style-clip] {img_dir}: no images found")
            continue

        total_cos = 0.0
        for img_path in img_paths:
            image = Image.open(img_path).convert("RGB")
            inputs = processor(text=[style], images=[image], return_tensors="pt").to(device)
            with torch.no_grad():
                similarity = model(**inputs).logits_per_image.item()
            total_cos += similarity / logit_scale

        avg_cos = total_cos / len(img_paths)
        scores.append(avg_cos)
        print(f"[style-clip] '{style}' | {img_dir}: {avg_cos:.4f} ({len(img_paths)} images)")

    if len(scores) > 1:
        print(f"[style-clip] Mean across {len(scores)} dirs: {sum(scores) / len(scores):.4f}")

def eval_fid(image_dirs: List[str], data_dir: str, batch_size: int) -> None:
    from cleanfid import fid

    ref_dir = os.path.join(data_dir, "coco2017", "val2017")
    for img_dir in image_dirs:
        score = fid.compute_fid(fdir1=ref_dir, fdir2=img_dir, batch_size=batch_size)
        print(f"[fid] {img_dir}: {score:.4f}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate artist style erasure via CLIP similarity or COCO FID.")
    parser.add_argument("--mode", choices=["style-clip", "fid"], default="style-clip")
    parser.add_argument("--image-dir", nargs="+", required=True, help="One or more generated image directories.")
    parser.add_argument("--style", default="Van Gogh", help="Target artist style prompt (e.g., 'Van Gogh', 'Monet', 'Picasso').")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--hf-cache-dir", default=HF_CACHE_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.mode == "style-clip":
        eval_style_clip(args.image_dir, args.style, args.hf_cache_dir, args.device)
    elif args.mode == "fid":
        eval_fid(args.image_dir, args.data_dir, args.batch_size)

if __name__ == "__main__":
    main()
