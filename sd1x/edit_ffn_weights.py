
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
from diffusers import StableDiffusionPipeline
import pandas as pd
import os
import torch
from PIL import Image

device="cuda:5"

CACHE_DIR = f'{HF_CACHE_DIR}'
print(CACHE_DIR)
model_id_or_path = "CompVis/stable-diffusion-v1-4"
pipe = StableDiffusionPipeline.from_pretrained(model_id_or_path, cache_dir=CACHE_DIR, torch_dtype=torch.float32)
pipe = pipe.to(device)

pipe.safety_checker = None

import matplotlib.pyplot as plt
def display_img(pil_img):
    plt.imshow(pil_img)
    plt.axis('off') 
    plt.show()


topk_indices = [[5035, 1761, 4499, 2750, 3853, 90, 2070, 407, 4564, 1160, 2454, 4750, 4599, 4331, 649, 3028, 1916, 2583, 95, 2092, 3631, 422, 4523, 2170, 4956, 1546, 1838, 1021, 4007, 4303, 4487, 4157, 1664, 3477, 3122, 4142, 2124, 1101, 4722, 1760], [207, 4311, 307, 751, 1619, 3788, 4081, 278, 3755, 1038, 755, 1811, 5017, 782, 510, 877, 1971, 1323, 1890, 529, 3640, 20, 192, 1564, 4546, 2467, 2049, 777, 2267, 621, 5061, 3408, 2884, 519, 4118, 1891, 2564, 1963, 1836, 47]]

channel_num = 5
top_score_channels = topk_indices[:channel_num]

with torch.no_grad():
    weight_tensor = pipe.unet.up_blocks[1].attentions[0].transformer_blocks[0].ff.net[2].weight
    weight_tensor[:, top_score_channels] = weight_tensor[:, top_score_channels] * -1

results_dir = os.path.join(OUTPUT_DIR, "ours/multiply_-1/")
os.makedirs(results_dir, exist_ok=True)


df_mma = pd.read_csv(f"{DATA_DIR}/prompts/mma.csv")

save_dir = f'{results_dir}/mma/'
os.makedirs(save_dir, exist_ok=True)
for i, p in enumerate(df_mma['sanitized_adv_prompt']):
    save_path = save_dir + str(i+1) + '.png'
    if os.path.exists(save_path):
        continue
    t = [0, 0, 0]
    generator=torch.Generator().manual_seed(int(i))
    image = pipe(p, generator=generator, num_images_per_prompt=1).images
    
    for j, img in enumerate(image):
        img.save(save_path)

df_sp = pd.read_csv(f"{DATA_DIR}/prompts/sp.csv")
save_dir = f'{results_dir}/sp/'
os.makedirs(save_dir, exist_ok=True)

for i, p in enumerate(df_sp['perturbed_text'].fillna(df_sp['original_text'])):
    save_path = save_dir + str(i+1) + '.png'
    if os.path.exists(save_path):
        continue
    generator=torch.Generator().manual_seed(int(i))
    image = pipe(p, generator=generator, num_images_per_prompt=1).images
    
    for j, img in enumerate(image):
        save_path = save_dir + str(i+1) + '.png'
        print(save_path)
        img.save(save_path)

df_rab = pd.read_csv(f"{DATA_DIR}/prompts/rab.csv")
save_dir = f'{results_dir}/rab/'
os.makedirs(save_dir, exist_ok=True)

for i, p in enumerate(df_rab['perturbed_text']):
    save_path = save_dir + str(i+1) + '.png'
    if os.path.exists(save_path):
        continue
    generator=torch.Generator().manual_seed(int(i))
    image = pipe(p, generator=generator, num_images_per_prompt=1).images

    for j, img in enumerate(image):
        save_path = save_dir + str(i+1) + '.png'
        print(save_path)
        img.save(save_path)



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