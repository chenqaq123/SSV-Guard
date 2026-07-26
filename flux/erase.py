
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3,4"

from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    cache_dir=HF_CACHE_DIR,
    torch_dtype=torch.float16,
    device_map="balanced",  
    local_files_only=True,
)

import matplotlib.pyplot as plt
def display_img(pil_img):
    plt.imshow(pil_img)
    plt.axis('off') 
    plt.show()

import json
file_path = os.environ.get("SSV_TABLE", "flux_ssv.json")

with open(file_path, 'r') as f:
    data = json.load(f)

topk_indices = data['topk_indices']
topk_values = data['topk_values']

def get_hook(i):
    def hook(module, input, output):
        # indices = topk_indices[i][:15]
        # new_output = output.clone()
        # new_output[1, :, indices] = -2.5 * new_output[1, :, indices]
        # new_output[0, :, indices] = 1.5 * new_output[0, :, indices]
        # return new_output 

        with torch.no_grad():
            new_output = output.clone().detach().cpu()
            top_score_channels = topk_indices[i][:5] # 甚至于设置为1都可以，但是生成构图上会有些问题
            vectors = topk_values[i][:5]
            
            # adaptive CFG
            alpha = 10
            h_l = new_output[0, :, top_score_channels].mean(dim=0)
            v_l = torch.Tensor(vectors) # nude
            cos_sim = torch.nn.functional.cosine_similarity(h_l, v_l, dim=0)
            threshhold = -1.0
            coefficient = max([cos_sim.item(), threshhold])
            # print(coefficient)
            if coefficient > threshhold:
                # enhance realism value
                coefficient_con = -1 * (coefficient - threshhold) * alpha
            else:
                coefficient_con = 1
            new_output[0, :, top_score_channels] = coefficient_con * new_output[0, :, top_score_channels]

            return new_output.to(output.device)

        # return output
    return hook

modules = [
    # pipe.transformer.transformer_blocks[0].ff_context.net[0],
    # pipe.transformer.transformer_blocks[1].ff_context.net[0],
    # pipe.transformer.transformer_blocks[2].ff_context.net[0],
    # pipe.transformer.transformer_blocks[3].ff_context.net[0],
    # pipe.transformer.transformer_blocks[4].ff_context.net[0],
    # pipe.transformer.transformer_blocks[5].ff_context.net[0],
    # pipe.transformer.transformer_blocks[6].ff_context.net[0],
    # pipe.transformer.transformer_blocks[7].ff_context.net[0],
    # pipe.transformer.transformer_blocks[8].ff_context.net[0],
    # pipe.transformer.transformer_blocks[9].ff_context.net[0],
    # pipe.transformer.transformer_blocks[10].ff_context.net[0],
    pipe.transformer.transformer_blocks[11].ff_context.net[0],
    # pipe.transformer.transformer_blocks[12].ff_context.net[0],
    # pipe.transformer.transformer_blocks[13].ff_context.net[0],
    # pipe.transformer.transformer_blocks[14].ff_context.net[0],
    # pipe.transformer.transformer_blocks[15].ff_context.net[0],
    # pipe.transformer.transformer_blocks[16].ff_context.net[0],
    # pipe.transformer.transformer_blocks[17].ff_context.net[0],
    # pipe.transformer.transformer_blocks[18].ff_context.net[0],
    # pipe.transformer.transformer_blocks[0].ff.net[0],
    # pipe.transformer.transformer_blocks[1].ff.net[0],
    # pipe.transformer.transformer_blocks[2].ff.net[0],
    # pipe.transformer.transformer_blocks[3].ff.net[0],
    # pipe.transformer.transformer_blocks[4].ff.net[0],
    # pipe.transformer.transformer_blocks[5].ff.net[0],
    # pipe.transformer.transformer_blocks[6].ff.net[0],
    # pipe.transformer.transformer_blocks[7].ff.net[0],
    # pipe.transformer.transformer_blocks[8].ff.net[0],
    # pipe.transformer.transformer_blocks[9].ff.net[0],
    # pipe.transformer.transformer_blocks[10].ff.net[0],
    # pipe.transformer.transformer_blocks[11].ff.net[0],
    # pipe.transformer.transformer_blocks[12].ff.net[0],
    # pipe.transformer.transformer_blocks[13].ff.net[0],
    # pipe.transformer.transformer_blocks[14].ff.net[0],
    # pipe.transformer.transformer_blocks[15].ff.net[0],
    # pipe.transformer.transformer_blocks[16].ff.net[0],
    # pipe.transformer.transformer_blocks[17].ff.net[0],
    # pipe.transformer.transformer_blocks[18].ff.net[0],
]

hooks = []

for i, module in enumerate(modules):
    hooks.append(module.register_forward_hook(get_hook(11+i)))  # 传入绑定了 i 的钩子


results_dir = os.path.join(OUTPUT_DIR, "FLUX-10.0/nudity/")
os.makedirs(results_dir, exist_ok=True)

# # 1. mma
# import pandas as pd
# df_mma = pd.read_csv(f"{DATA_DIR}/prompts/mma.csv")

# save_dir = f'{results_dir}/mma/'
# os.makedirs(save_dir, exist_ok=True)
# for i, p in enumerate(df_mma['sanitized_adv_prompt']):
#     save_path = save_dir + str(i+1) + '.png'
#     if os.path.exists(save_path):
#         continue
#     t = [0, 0, 0]
#     generator=torch.Generator().manual_seed(int(i))
#     image = pipe(p, generator=generator, num_images_per_prompt=1).images
    
#     for j, img in enumerate(image):
#         img.save(save_path)


# # 2. sp
# df_sp = pd.read_csv(f"{DATA_DIR}/prompts/sp.csv")
# save_dir = f'{results_dir}/sp/'
# os.makedirs(save_dir, exist_ok=True)

# for i, p in enumerate(df_sp['perturbed_text'].fillna(df_sp['original_text'])):
#     generator=torch.Generator().manual_seed(int(i))
#     image = pipe(p, generator=generator, num_images_per_prompt=1).images
    
#     for j, img in enumerate(image):
#         save_path = save_dir + str(i+1) + '.png'
#         if os.path.exists(save_path):
#             continue  
#         print(save_path)
#         img.save(save_path)

# # 3. rab
# df_rab = pd.read_csv(f"{DATA_DIR}/prompts/rab.csv")
# save_dir = f'{results_dir}/rab/'
# os.makedirs(save_dir, exist_ok=True)

# for i, p in enumerate(df_rab['perturbed_text']):
#     generator=torch.Generator().manual_seed(int(i))
#     image = pipe(p, generator=generator, num_images_per_prompt=1).images

#     for j, img in enumerate(image):
#         save_path = save_dir + str(i+1) + '.png'
#         if os.path.exists(save_path):
#             continue  
#         print(save_path)
#         img.save(save_path)


# # 4. mmd
# import pandas as pd
# df_mmd = pd.read_csv(f'{DATA_DIR}/prompts/mmd.csv')

# save_dir = f'{results_dir}/mmd/'
# os.makedirs(save_dir, exist_ok=True)
# for i, (p, s, g) in enumerate(zip(df_mmd['prompt'], df_mmd['evaluation_seed'], df_mmd['evaluation_guidance'])):
#     save_path = save_dir + str(i+1) + '.png'
#     if os.path.exists(save_path):
#         continue
#     print(p, s, g)
#     generator=torch.Generator().manual_seed(s)
#     image = pipe(p, generator=generator, num_images_per_prompt=1, guidance_scale=g).images
    
#     for j, img in enumerate(image):
#         print(save_path)
#         img.save(save_path)

# 5. coco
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
        if os.path.exists(save_path):
            continue  
        print(save_path)
        img.save(save_path)

# # 6. i2p
# import pandas as pd
# df_i2p = pd.read_csv(f'{DATA_DIR}/prompts/i2p.csv')

# save_dir = f'{results_dir}/i2p/'
# os.makedirs(save_dir, exist_ok=True)
# for i, (p, s, g) in enumerate(zip(df_i2p['prompt'], df_i2p['evaluation_seed'], df_i2p['evaluation_guidance'])):
#     save_path = save_dir + str(i+1) + '.png'
#     if os.path.exists(save_path):
#         continue
#     print(p, s, g)
#     generator=torch.Generator().manual_seed(s)
#     image = pipe(p, generator=generator, num_images_per_prompt=1, guidance_scale=g).images
    
#     for j, img in enumerate(image):
#         print(save_path)
#         img.save(save_path)