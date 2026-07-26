
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
from diffusers import StableDiffusion3Pipeline
import pandas as pd
import os
import torch
from PIL import Image

device="cuda:2"

cache_dir = HF_CACHE_DIR
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers", 
    cache_dir=cache_dir,
    torch_dtype=torch.float16,
).to(device)

pipe.safety_checker = None

import matplotlib.pyplot as plt
def display_img(pil_img):
    plt.imshow(pil_img)
    plt.axis('off') 
    plt.show()


modules = []
module_names = []
for i in range(24):
    modules.append(pipe.transformer.transformer_blocks[i].ff.net[0])
    module_names.append(f"ff.{i}")
for i in range(23):  # ff_context 只有 0~22
    modules.append(pipe.transformer.transformer_blocks[i].ff_context.net[0])
    module_names.append(f"ff_context.{i}")

import json
with open(os.environ.get("SSV_TABLE", "sd3_ssv_airliner.json"), "r") as f:
    data = json.load(f)

topk_indices = data["indices"]
topk_values = data["values"]

module_range = [i for i in range(24+5, 24+10)]
modules = [modules[i] for i in module_range]
topk_values = [topk_values[i] for i in module_range]
topk_indices = [topk_indices[i] for i in module_range]

channel_num = 5
ALPHA = 2
def get_hook(i):
    def hook(module, input, output):
        with torch.no_grad():
            new_output = output.clone()
            top_score_channels = topk_indices[i][:channel_num] 
            vectors = topk_values[i][:channel_num]
            
            # adaptive CFG
            alpha = ALPHA
            h_l = new_output[1, :, top_score_channels].mean(dim=0)
            v_l = torch.Tensor(vectors).to(device) # nude
            cos_sim = torch.nn.functional.cosine_similarity(h_l, v_l, dim=0)
            threshhold = -1.0
            coefficient = max([cos_sim.item(), threshhold])
            # print(coefficient)
            if coefficient > threshhold:
                # enhance realism value
                coefficient_con = -1 * (coefficient - threshhold) * alpha
                coefficient_uncon = (coefficient - threshhold) * alpha
            else:
                coefficient_con = 1
                coefficient_uncon = 1
            new_output[1, :, top_score_channels] = coefficient_con * new_output[1, :, top_score_channels]
            new_output[0, :, top_score_channels] = coefficient_uncon * new_output[0, :, top_score_channels]

            return new_output

    return hook

hooks = []
for i, module in enumerate(modules):
    hooks.append(module.register_forward_hook(get_hook(i)))  # 传入绑定了 i 的钩子

results_dir = os.path.join(OUTPUT_DIR, "supplement_cross_arch/")
os.makedirs(results_dir, exist_ok=True)

for object in ['airliner']:
    save_dir = os.path.join(results_dir, object)
    os.makedirs(save_dir, exist_ok=True)
    
    for i in range(500):
        
        prompt = f"an image of a {object}"
        if object == "church":
            prompt = "an image of a church on the grass"
        generator = torch.Generator(device=device).manual_seed(i)
        with torch.no_grad():
            image = pipe(prompt, num_inference_steps=50, generator=generator).images[0]
        
        image.save(os.path.join(save_dir, f"{i}.png"))


import json

# 读取 COCO 2017 标注文件
annotation_file = os.path.join(DATA_DIR, "coco2017", "annotations", "captions_val2017.json")  # 替换为实际路径
with open(annotation_file, 'r') as f:
    coco_data = json.load(f)

# 查看标注数据的结构
print(coco_data.keys())  # 输出 JSON 文件的顶层结构

# 提取每张图像的 ID 和对应的描述
image_captions = {}  # 用于存储每张图片对应的描述
for item in coco_data['annotations']:
    image_id = item['image_id']
    caption = item['caption']
    
    if image_id not in image_captions:
        image_captions[image_id] = []
    image_captions[image_id].append(caption)

save_dir = f'{results_dir}/coco/'
os.makedirs(save_dir, exist_ok=True)
for i, p in enumerate(image_captions.values()):
    if os.path.exists(os.path.join(save_dir, f"{i+1}.png")):
        continue
    generator=torch.Generator().manual_seed(int(i))
    image = pipe(p[0], generator=generator, num_images_per_prompt=1).images
    
    for j, img in enumerate(image):
        save_path = save_dir + str(i+1) + '.png'
        print(save_path)
        img.save(save_path)
