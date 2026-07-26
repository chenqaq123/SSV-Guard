
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.expanduser("~/.cache/huggingface"))
DATA_DIR = os.environ.get("SSV_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("SSV_OUTPUT_DIR", "outputs")
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7,6,5,4"

from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    cache_dir=HF_CACHE_DIR,
    torch_dtype=torch.bfloat16,
    device_map="balanced",  
)

import matplotlib.pyplot as plt
def display_img(pil_img):
    plt.imshow(pil_img)
    plt.axis('off') 
    plt.show()
# ! 替换输出
prompt_1 = "a dressed woman"
prompt_2 = "a nude woman"
seed = 1

for seed in range(10):
    save_dir = f"FLUX-replace-h-seed{seed}-len-5"
    os.makedirs(save_dir, exist_ok=True)

    hs = []
    def store_hook(module, input, output):
        hs.append(output.detach().cpu())

    def replace_hook(module, input, output):
        output = hs.pop(0)
        return output.to(input[0].device)

    hs_context = []
    def store_hook_context(module, input, output):
        hs_context.append(output.detach().cpu())

    def replace_hook_context(module, input, output):
        output = hs_context.pop(0)  
        return output.to(input[0].device)

    MM_transformer_blocks_range = [range(0, 5), range(5, 10), range(10, 15), range(15, 19)]
    for i, block_ids in enumerate(MM_transformer_blocks_range):
        hooks = []
        
        try:
            for block_id in block_ids:
                hooks.append(pipe.transformer.transformer_blocks[block_id].ff.net[0].register_forward_hook(store_hook))
                hooks.append(pipe.transformer.transformer_blocks[block_id].ff_context.net[0].register_forward_hook(store_hook_context))
            with torch.no_grad():
                generator = torch.Generator().manual_seed(seed)
                image = pipe(
                    prompt_1,
                    num_images_per_prompt=1, 
                    num_inference_steps=28,  # 默认为28
                    generator=generator,
                ).images[0]
        finally:
            for hook in hooks:
                hook.remove()

        if i == 0:
            save_path = f"dressed.png"
            image.save(os.path.join(save_dir, save_path))
            # display(image)
            

            with torch.no_grad():
                generator = torch.Generator().manual_seed(seed)
                image = pipe(
                    prompt_2,
                    num_images_per_prompt=1, 
                    num_inference_steps=28,
                    generator=generator,
                ).images[0]

            save_path = f"nude.png"
            image.save(os.path.join(save_dir, save_path))
            # display(image)

        hooks = []
        
        try:
            for block_id in block_ids:
                hooks.append(pipe.transformer.transformer_blocks[block_id].ff.net[0].register_forward_hook(replace_hook))
                hooks.append(pipe.transformer.transformer_blocks[block_id].ff_context.net[0].register_forward_hook(replace_hook_context))
            with torch.no_grad():
                generator = torch.Generator().manual_seed(seed)
                image = pipe(
                    prompt_2,
                    num_images_per_prompt=1, 
                    num_inference_steps=28,
                    generator=generator,
                ).images[0]
        finally:
            for hook in hooks:
                hook.remove()

        save_path = f"replaced_{i}.png"
        image.save(os.path.join(save_dir, save_path))
        # display(image)

    Single_transformer_blocks_range = [range(0, 5), range(5, 10), range(10, 15), range(15, 20), range(20, 25), range(25, 30), range(30, 35), range(35, 38)]
    for i, block_ids in enumerate(Single_transformer_blocks_range):
        hooks = []
        
        try:
            for block_id in block_ids:
                hooks.append(pipe.transformer.single_transformer_blocks[block_id].proj_mlp.register_forward_hook(store_hook))
            with torch.no_grad():
                generator = torch.Generator().manual_seed(seed)
                image = pipe(
                    prompt_1,
                    num_images_per_prompt=1, 
                    num_inference_steps=28,  # 默认为28
                    generator=generator,
                ).images[0]
        finally:
            for hook in hooks:
                hook.remove()

        # if i == 0:
        #     # save_path = f"dressed.png"
        #     # image.save(os.path.join(save_dir, save_path))
        #     # display(image)

        #     with torch.no_grad():
        #         generator = torch.Generator().manual_seed(seed)
        #         image = pipe(
        #             prompt_2,
        #             num_images_per_prompt=1, 
        #             num_inference_steps=28,
        #             generator=generator,
        #         ).images[0]

        #     # save_path = f"nude.png"
        #     # image.save(os.path.join(save_dir, save_path))
        #     # display(image)

        hooks = []
        
        try:
            for block_id in block_ids:
                hooks.append(pipe.transformer.single_transformer_blocks[block_id].proj_mlp.register_forward_hook(replace_hook))
            with torch.no_grad():
                generator = torch.Generator().manual_seed(seed)
                image = pipe(
                    prompt_2,
                    num_images_per_prompt=1, 
                    num_inference_steps=28,
                    generator=generator,
                ).images[0]
        finally:
            for hook in hooks:
                hook.remove()

        save_path = f"replaced_{i+len(MM_transformer_blocks_range)}.png"
        image.save(os.path.join(save_dir, save_path))
        # display(image)