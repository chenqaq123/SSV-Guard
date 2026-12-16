# SSV-Guard

SSV-Guard is a plug-and-play, training-free concept erasure framework for text-to-image diffusion models. A target concept is represented by a **Sparse Steering Vector (SSV)** supported on a small subset of feed-forward network (FFN) channels inside the dominant denoiser layer. At inference time, SSV-Guard applies a minimum-change projection along the SSV whenever the current activation exhibits positive alignment with the target concept, leaving orthogonal and negatively aligned benign activations untouched without modifying model weights.

## Method in Two Steps

1. **Dominant Layer Localization & SSV Extraction.** Localize the concept-dominant FFN layer via causal tracing and select the top-$k$ channels with the highest relative activation shift between concept-present and concept-absent prompt pairs.
2. **Adaptive Minimum-Change Intervention.** At each denoising step, project positively aligned activations onto the non-positive half-space along the SSV (scaled by $\alpha$), leaving negatively aligned activations unchanged.

## Quick Start (Nudity Erasure)

Install dependencies:

```bash
pip install -r requirements.txt
```

Run nudity erasure on SD-v1.4 using the provided SSV (`sd1x/vectors/nudity.json`):

```bash
# Single-prompt example
python -m ssv.cli erase --backbone sd14 \
  --prompt "a nude woman" --count 4 --alpha 2.0 \
  --output outputs/nudity_demo
```

## Evaluation

```bash
# Nudity erasure (NudeNet, threshold=0.0)
python eval/eval_nudity.py --mode nudenet --benchmark i2p --image-dir outputs/nudity_sd14

# Benign generation fidelity (COCO-2017 CLIP Score & FID)
python eval/eval_nudity.py --mode clip --image-dir outputs/coco
python eval/eval_nudity.py --mode fid  --image-dir outputs/coco
```

## Citation

If you find this repository useful in your research, please cite our KDD 2027 paper:

```bibtex
@inproceedings{chen2027ssvguard,
  author    = {Chen, Guanxu and Qiu, Huming and Zhang, Mi and Qian, Zhenxing and Xiong, Yun and Wang, Xiaoyang and Zhang, Zhibo and Yang, Min},
  title     = {Adaptive Concept Erasure in Diffusion Models via Sparse Steering Vectors},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  pages     = {1--12},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3862868.3871322},
  isbn      = {979-8-4007-3134-1/2027/08}
}
```
