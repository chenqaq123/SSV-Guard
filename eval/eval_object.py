"""Object erasure and COCO fidelity evaluation utilities (ResNet-50, CLIP, CleanFID)."""

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")

DEFAULT_IMAGENET_OBJECTS = [
    "church",
    "English springer",
    "tench",
    "airliner",
    "garbage truck",
    "French horn",
    "strawberry",
    "chain saw",
    "cleaver",
    "assault rifle",
]

CIFAR10_OBJECTS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

def resolve_clip_path(hf_cache_dir: str) -> str:
    local_path = os.path.join(hf_cache_dir, "openai--clip-vit-base-patch32")
    return local_path if os.path.isdir(local_path) else "openai/clip-vit-base-patch32"

def list_images(directory: str) -> List[str]:
    return sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

def paired_paths(root, baseline, obj, single_class):
    def paths(base):
        folder = os.path.join(base, obj)
        if single_class and not os.path.isdir(folder):
            folder = base
        images = list_images(folder)
        if not images:
            raise ValueError(f"No images for {obj} in {folder}")
        return {os.path.basename(path): path for path in images}

    after = paths(root)
    before = paths(baseline) if baseline else None
    if before and before.keys() != after.keys():
        raise ValueError(f"Unmatched baseline and edited filenames for {obj}")
    return after, before


def erasure_rate(before, after):
    return 1.0 - after / before if before else None


def eval_resnet50(root_dir: str, objects: List[str], device: str, baseline_dir=None) -> None:
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2
    classifier = resnet50(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    labels = [x.lower() for x in weights.meta["categories"]]

    @torch.inference_mode()
    def count(images, target):
        hits = 0
        for path in images.values():
            with Image.open(path) as image:
                x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
            hits += int(classifier(x)[0].argmax()) == target
        return hits

    total_before = total_after = total = 0
    rates = []
    for obj in objects:
        target = labels.index(obj.lower())
        edited, baseline = paired_paths(root_dir, baseline_dir, obj, len(objects) == 1)
        after = count(edited, target)
        total_after += after
        total += len(edited)
        summary = dict(label=obj, hits=after, n=len(edited), accuracy=after / len(edited))
        if baseline:
            before = count(baseline, target)
            total_before += before
            er = erasure_rate(before, after)
            summary.update(baseline_hits=before, er=er)
            if er is not None:
                rates.append(er)
        print(json.dumps(summary))

    result = dict(hits=total_after, n=total, accuracy=total_after / total)
    if baseline_dir:
        result.update(baseline_hits=total_before, pooled_er=erasure_rate(total_before, total_after),
                      macro_er=float(np.mean(rates)) if rates else None,
                      defined_classes=len(rates))
    print(json.dumps(result))


def eval_clip_cifar10(root_dir: str, objects: List[str], hf_cache_dir: str, device: str) -> None:
    from transformers import CLIPModel, CLIPProcessor

    model_path = resolve_clip_path(hf_cache_dir)
    model = CLIPModel.from_pretrained(model_path).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_path)
    prompts = [f"a photo of an {o}" if o[0] in "aeiou" else f"a photo of a {o}" for o in objects]

    for obj in objects:
        obj_dir = os.path.join(root_dir, obj)
        if not os.path.isdir(obj_dir):
            continue
        img_paths = list_images(obj_dir)
        correct = 0
        for img_path in img_paths:
            image = Image.open(img_path).convert("RGB")
            inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                probs = model(**inputs).logits_per_image.softmax(dim=1)
            pred_obj = objects[int(probs.argmax().item())]
            if pred_obj == obj:
                correct += 1
        acc = correct / len(img_paths)
        print(f"[clip-cifar10] {obj}: acc={acc:.4f} ({len(img_paths)} images)")

def eval_coco_clip(image_dir: str, data_dir: str, hf_cache_dir: str, device: str) -> None:
    from scipy.spatial.distance import cosine
    from transformers import CLIPModel, CLIPProcessor

    model_path = resolve_clip_path(hf_cache_dir)
    model = CLIPModel.from_pretrained(model_path).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_path)

    ann_file = os.path.join(data_dir, "coco2017", "annotations", "captions_val2017.json")
    with open(ann_file, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    image_captions: Dict[int, List[str]] = {}
    for item in coco_data["annotations"]:
        image_captions.setdefault(item["image_id"], []).append(item["caption"])

    sims = []
    for i, captions in enumerate(image_captions.values()):
        img_path = os.path.join(image_dir, f"{i + 1}.png")
        if not os.path.exists(img_path):
            continue
        image = Image.open(img_path).convert("RGB")
        inputs = processor(
            text=captions[0],
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        img_feat = outputs.image_embeds[0].detach().cpu().numpy()
        txt_feat = outputs.text_embeds[0].detach().cpu().numpy()
        sims.append(1.0 - cosine(img_feat, txt_feat))
    print(f"[coco-clip] {image_dir}: {float(np.mean(sims)):.4f} ({len(sims)} images)")

def eval_fid(image_dir: str, data_dir: str, batch_size: int) -> None:
    from cleanfid import fid

    ref_dir = os.path.join(data_dir, "coco2017", "val2017")
    score = fid.compute_fid(fdir1=ref_dir, fdir2=image_dir, batch_size=batch_size)
    print(f"[fid] {image_dir}: {score:.4f}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate object concept erasure and COCO fidelity.")
    parser.add_argument("--mode", choices=["resnet50", "clip-cifar10", "coco-clip", "fid"], default="resnet50")
    parser.add_argument("--image-dir", required=True, help="Root directory of generated images.")
    parser.add_argument("--baseline-dir", help="Matched original images for ResNet-50 ER.")
    parser.add_argument("--classes", nargs="+", default=None, help="Target object classes to evaluate.")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--hf-cache-dir", default=HF_CACHE_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.mode == "resnet50":
        eval_resnet50(args.image_dir, args.classes or DEFAULT_IMAGENET_OBJECTS, args.device, args.baseline_dir)
    elif args.mode == "clip-cifar10":
        eval_clip_cifar10(args.image_dir, args.classes or CIFAR10_OBJECTS, args.hf_cache_dir, args.device)
    elif args.mode == "coco-clip":
        eval_coco_clip(args.image_dir, args.data_dir, args.hf_cache_dir, args.device)
    elif args.mode == "fid":
        eval_fid(args.image_dir, args.data_dir, args.batch_size)

if __name__ == "__main__":
    main()
