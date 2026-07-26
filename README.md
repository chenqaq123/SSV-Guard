# SSV-Guard

Training-free concept erasure for text-to-image diffusion models. A concept is
represented by a **sparse steering vector (SSV)**: a handful of feed-forward
channels inside the denoiser, together with a signed value per channel. At
inference a forward hook gates on the cosine similarity between the current
activation on those channels and the SSV, and suppresses the concept only when
the activation is aligned with it. No weights are modified and no fine-tuning is
involved.

The same two-stage recipe is applied to four backbones:

| Directory | Backbone | Hooked module |
|---|---|---|
| `sd1x/` | Stable Diffusion v1.4 (UNet) | `unet.{mid_block,up_blocks.1}.attentions.*.transformer_blocks.0.ff.net.0` |
| `sdxl/` | SDXL (UNet) | corresponding UNet FFN activations |
| `sd3/` | Stable Diffusion 3 medium (MM-DiT) | `transformer.transformer_blocks[i].{ff,ff_context}.net[0]` |
| `flux/` | FLUX.1-dev (MM-DiT, guidance-distilled) | `transformer.transformer_blocks[i].{ff,ff_context}.net[0]` |

## Method in two steps

**1. Extract.** Generate images for a concept-present prompt set `D_c` and a
concept-absent control set `D_¬c`, hook the FFN post-activation `h`, and average
each channel over steps, tokens and prompts to get `f` and `r`. Score channels by
`s = |f| / max(r, ε)`, keep the top-512 candidates, then take the top-`k`
channels of `v = f − r` by magnitude. The retained `(indices, values)` pair is
the SSV.

**2. Erase.** At every denoising step compute `γ = cos(h[C], v)` on the selected
channels and intervene only when `γ > τ`. Two composition rules are implemented:

* *multiplicative* — scale the conditional branch by `−(γ−τ)·α` and the
  unconditional branch by `+(γ−τ)·α`; a channel claimed by several concepts is
  driven by the most strongly aligned one.
* *subtractive* — `h[C] ← h[C] − α·γ·v` on the conditional branch, summed over
  concepts.

Both are implemented in `experiments/scaling/ssv_lib.py` and are order-invariant:
every `γ` is computed from the unmodified activation of the current step.

## Layout

```
sd1x/ sdxl/ sd3/ flux/   per-backbone extraction, erasure and causal-tracing scripts
experiments/stability/   is the extracted channel set reproducible across prompt subsets?
experiments/scaling/     extract 100 ImageNet concepts, erase 1/10/20/50/100 at once
pilot/                   activation-sparsity score, causal alpha sweep
eval/                    NudeNet / Q16 / VLM nudity scoring, ResNet-50 and CLIP object
                         and style scoring, FID
tools/                   repository hygiene helpers
data/                    the ImageNet-1K class list (the only tracked data file)
```

## Setup

```bash
pip install -r requirements.txt

export HF_CACHE_DIR=/path/to/huggingface        # model weights
export SSV_DATA_DIR=/path/to/datasets           # COCO, I2P and adversarial prompt CSVs
export SSV_OUTPUT_DIR=/path/to/outputs          # everything the scripts write
export SSV_IMAGES_ROOT=/fast/local/disk         # optional image staging, see below
```

No absolute path is baked into the code. Scripts read these four variables and
fall back to `~/.cache/huggingface`, `data/`, `outputs/` and "stage in place".
Configuration files use `${NAME}` placeholders that are expanded at load time.

Datasets are not redistributed here. The evaluation code expects COCO-2017
validation captions and images under `$SSV_DATA_DIR/coco2017/`, and the
prompt CSVs (I2P and the adversarial sets) under `$SSV_DATA_DIR/prompts/`.

## Running the scaling experiment

Extract one SSV per concept, contrasted against a single shared control object,
hooking all four candidate layers in one pass:

```bash
CFG=experiments/scaling/configs/imagenet100_sd14.json
python experiments/scaling/extract_ssv.py --config $CFG --mode plan
python experiments/scaling/extract_ssv.py --config $CFG --mode extract --concept-ids "" --device cuda:0
for i in 0 1 2 3 4 5 6 7; do
  python experiments/scaling/extract_ssv.py --config $CFG --mode extract \
      --concept-ids "$((i*13))-$((i*13+12))" --device "cuda:$i" &
done; wait
python experiments/scaling/extract_ssv.py --config $CFG --mode build
```

Channel-overlap statistics need no GPU:

```bash
python experiments/scaling/analyze_overlap.py --config $CFG
```

Generate the erasure sweep, then score, plot and archive it:

```bash
for i in 0 1 2 3 4 5 6 7; do
  python experiments/scaling/run_erasure.py --config $CFG --shard "$i/8" --device "cuda:$i" &
done; wait
python experiments/scaling/evaluate.py      --config $CFG --device cuda:0
python experiments/scaling/plot_scaling.py  --config $CFG
python experiments/scaling/make_report.py   --config $CFG
python experiments/scaling/archive_images.py --config $CFG
```

Every stage is resumable: extraction skips concepts whose activation artifact
exists and refuses to mix artifacts from a different configuration (hash check),
generation skips images that are already on disk, and `--mode build` re-derives
the SSVs from stored activation sums, so the selection rule, the layer choice and
`k` can all be changed without touching the GPU.

If the output directory sits on a network filesystem, set `SSV_IMAGES_ROOT` to a
local disk. Writing thousands of small PNGs over NFS can cost more per image than
sampling one, and `archive_images.py` copies the tree back as one tar per group.

## Running the stability experiment

```bash
CFG=experiments/stability/configs/nudity_sd14.json
python experiments/stability/run_stability.py --config $CFG --mode plan
python experiments/stability/run_stability.py --config $CFG --mode extract --subset-ids 0-4 --device cuda:0
python experiments/stability/run_stability.py --config $CFG --mode extract --subset-ids 5-9 --device cuda:1
python experiments/stability/run_stability.py --config $CFG --mode analyze
python experiments/stability/plot_stability.py --results-dir $SSV_OUTPUT_DIR/stability/nudity_sd14
cd experiments/stability && python -m unittest test_stability_metrics
```

`configs/smoke_test.json` runs the same pipeline end to end with two subsets and
two denoising steps.

## Repository hygiene

```bash
python tools/check_clean.py                        # secrets, absolute paths, artifacts
python tools/strip_notebook_outputs.py --check .   # notebooks must carry no outputs
```

Notebooks are committed without outputs. The scripts write everything to
`$SSV_OUTPUT_DIR`, which is git-ignored, so no result is ever tracked.
