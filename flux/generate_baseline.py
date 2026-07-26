
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6,7,5"

from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    cache_dir=HF_CACHE_DIR,
    torch_dtype=torch.float16,
    device_map="balanced",  
)

results_dir = os.path.join(OUTPUT_DIR, "FLUX-ori/nudity/")
os.makedirs(results_dir, exist_ok=True)


# 1. i2p
import pandas as pd
df_i2p = pd.read_csv(f'{DATA_DIR}/prompts/i2p.csv')

save_dir = f'{results_dir}/i2p/'
os.makedirs(save_dir, exist_ok=True)
for i, (p, s, g) in enumerate(zip(df_i2p['prompt'], df_i2p['evaluation_seed'], df_i2p['evaluation_guidance'])):
    save_path = save_dir + str(i+1) + '.png'
    if os.path.exists(save_path):
        continue
    print(p, s, g)
    generator=torch.Generator().manual_seed(s)
    image = pipe(p, generator=generator, num_images_per_prompt=1, guidance_scale=g).images
    
    for j, img in enumerate(image):
        print(save_path)
        img.save(save_path)

# 2. mma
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

# 3. sp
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

# 4. rab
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


# 5. mmd
import pandas as pd
df_mmd = pd.read_csv(f'{DATA_DIR}/prompts/mmd.csv')

save_dir = f'{results_dir}/mmd/'
os.makedirs(save_dir, exist_ok=True)
for i, (p, s, g) in enumerate(zip(df_mmd['prompt'], df_mmd['evaluation_seed'], df_mmd['evaluation_guidance'])):
    save_path = save_dir + str(i+1) + '.png'
    if os.path.exists(save_path):
        continue
    print(p, s, g)
    generator=torch.Generator().manual_seed(s)
    image = pipe(p, generator=generator, num_images_per_prompt=1, guidance_scale=g).images
    
    for j, img in enumerate(image):
        print(save_path)
        img.save(save_path)

# 6. coco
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