"""
Merge results from 4 shards and compute per-neuron response statistics.
For each concept:
  1. Select the best layer (highest sum of abs top-k values)
  2. Keep only top-5 channels from that layer
Then analyze per-neuron statistics.

Usage:
    python analyze_results.py --results_dir ./channel_selection_results
"""

import argparse
import json
import os
from collections import defaultdict
import numpy as np


FINAL_TOP_K = 5  # Keep only top-5 channels per concept


def select_best_layer(layers_info):
    """For a concept, select the layer with highest sum of abs top-k values."""
    best_layer = None
    best_score = -1
    for layer_key, layer_data in layers_info.items():
        # score = sum(abs(v) for v in layer_data["topk_values"])
        topk_values = layer_data["topk_values"]
        score = abs(topk_values[0]) / abs(topk_values[-1])
        if score > best_score:
            best_score = score
            best_layer = layer_key
    return best_layer, best_score


def get_final_topk(indices, values, k=FINAL_TOP_K):
    """From top-20 channels, re-select top-k by abs value."""
    paired = list(zip(indices, values))
    paired.sort(key=lambda x: abs(x[1]), reverse=True)
    paired = paired[:k]
    return [p[0] for p in paired], [p[1] for p in paired]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./channel_selection_results")
    parser.add_argument("--final_top_k", type=int, default=FINAL_TOP_K,
                        help="Number of channels to keep per concept (default: 5)")
    args = parser.parse_args()

    final_k = args.final_top_k

    # Merge results from all shards
    all_results = {}
    for shard_id in range(4):
        path = os.path.join(args.results_dir, f"results_shard{shard_id}.json")
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        with open(path, "r") as f:
            data = json.load(f)
        all_results.update(data)
        print(f"Loaded {len(data)} concepts from shard {shard_id}")

    print(f"\nTotal concepts: {len(all_results)}")
    print(f"Final top-k per concept: {final_k}")

    # ================================================================
    # Step 1: Select best layer + top-k channels per concept
    # ================================================================
    print(f"\n{'='*60}")
    print(f"Best layer selection per concept")
    print(f"{'='*60}")

    best_layer_count = defaultdict(int)
    concept_best = {}

    for class_name, info in all_results.items():
        best_layer, best_score = select_best_layer(info["layers"])
        best_layer_count[best_layer] += 1

        raw_indices = info["layers"][best_layer]["topk_indices"]
        raw_values = info["layers"][best_layer]["topk_values"]
        final_indices, final_values = get_final_topk(raw_indices, raw_values, k=final_k)

        concept_best[class_name] = {
            "best_layer": best_layer,
            "topk_indices": final_indices,
            "topk_values": final_values,
            "score": best_score,
        }

    print(f"  Layer distribution:")
    for layer_key in sorted(best_layer_count.keys()):
        count = best_layer_count[layer_key]
        print(f"    {layer_key}: {count} concepts ({100*count/len(all_results):.1f}%)")

    # ================================================================
    # Analysis 1: Per-neuron (best layer, top-k channels)
    #   Neuron ID = (layer, channel) to distinguish across layers
    # ================================================================
    print(f"\n{'='*60}")
    print(f"Per-neuron statistics (best layer, top-{final_k} channels, "
          f"{len(all_results)} concepts)")
    print(f"{'='*60}")
 
    neuron_to_concepts = defaultdict(list)
    for class_name, best_info in concept_best.items():
        layer = best_info["best_layer"]
        for ch_idx in best_info["topk_indices"]:
            neuron_id = f"{layer}_ch{ch_idx}"
            neuron_to_concepts[neuron_id].append(class_name)
 
    counts = np.array([len(v) for v in neuron_to_concepts.values()])
 
    print(f"  Unique neurons activated (>= 1 concept): {len(neuron_to_concepts)}")
    print(f"  Mean:   {counts.mean():.2f}")
    print(f"  Median: {np.median(counts):.1f}")
    print(f"  Max:    {counts.max()}")
    print(f"  Std:    {counts.std():.2f}")
 
    print(f"\n  Distribution:")
    for t in [1, 2, 3, 5, 10, 20, 50]:
        n = (counts <= t).sum()
        print(f"    <= {t:3d} concepts: {n:5d} neurons ({100*n/len(counts):.1f}%)")
 
    # Top-10 most shared neurons
    print(f"\n  Top-10 most shared neurons:")
    sorted_neurons = sorted(neuron_to_concepts.items(),
                            key=lambda x: len(x[1]), reverse=True)
    for neuron_id, concepts in sorted_neurons[:20]:
        print(f"    {neuron_id}: {len(concepts)} concepts "
              f"— e.g., {concepts[:5]}")
 
    # ================================================================
    # Analysis 2: Per-neuron per layer (for comparison)
    # ================================================================
    print(f"\n{'='*60}")
    print(f"Per-neuron statistics (per layer, top-{final_k} channels)")
    print(f"{'='*60}")
 
    num_layers = 4
    for layer_idx in range(num_layers):
        layer_key = f"layer_{layer_idx}"
        neuron_to_concepts_layer = defaultdict(list)
 
        for class_name, info in all_results.items():
            if layer_key not in info["layers"]:
                continue
            raw_indices = info["layers"][layer_key]["topk_indices"]
            raw_values = info["layers"][layer_key]["topk_values"]
            final_indices, _ = get_final_topk(raw_indices, raw_values, k=final_k)
            for ch_idx in final_indices:
                neuron_to_concepts_layer[ch_idx].append(class_name)
 
        if not neuron_to_concepts_layer:
            continue
 
        counts_layer = np.array([len(v) for v in neuron_to_concepts_layer.values()])
 
        print(f"  [{layer_key}] Neurons: {len(neuron_to_concepts_layer)}, "
              f"Mean: {counts_layer.mean():.2f}, "
              f"Median: {np.median(counts_layer):.1f}, "
              f"Max: {counts_layer.max()}")
 
    # ================================================================
    # Analysis 3: Per-concept channel count (verification)
    # ================================================================
    print(f"\n{'='*60}")
    print(f"Per-concept statistics (best layer, top-{final_k})")
    print(f"{'='*60}")
 
    ch_counts = [len(b["topk_indices"]) for b in concept_best.values()]
    arr = np.array(ch_counts)
    print(f"  Channels/concept: mean={arr.mean():.1f}, median={np.median(arr):.1f}")
 
    # ================================================================
    # Analysis 4: Pairwise channel overlap (best layer, top-k)
    #   Use (layer, channel) as neuron ID
    # ================================================================
    print(f"\n{'='*60}")
    print(f"Cross-concept channel overlap (best layer, top-{final_k})")
    print(f"{'='*60}")
 
    channel_sets = []
    for b in concept_best.values():
        layer = b["best_layer"]
        neuron_set = set(f"{layer}_ch{idx}" for idx in b["topk_indices"])
        channel_sets.append(neuron_set)
 
    rng = np.random.RandomState(42)
    n = len(channel_sets)
    num_pairs = min(10000, n * (n - 1) // 2)
    overlaps = []
    for _ in range(num_pairs):
        i, j = rng.choice(n, size=2, replace=False)
        overlaps.append(len(channel_sets[i] & channel_sets[j]))
 
    arr = np.array(overlaps)
    print(f"  {num_pairs} pairs: mean={arr.mean():.2f}, "
          f"median={np.median(arr):.1f}, max={arr.max()}, "
          f"zero_overlap={100*(arr==0).mean():.1f}%")
 
    # ================================================================
    # Save
    # ================================================================
    merged_path = os.path.join(args.results_dir, "results_merged.json")
    with open(merged_path, "w") as f:
        json.dump(all_results, f, indent=2)
 
    best_path = os.path.join(args.results_dir, f"results_best_layer_top{final_k}.json")
    with open(best_path, "w") as f:
        json.dump(concept_best, f, indent=2)
 
    print(f"\nMerged -> {merged_path}")
    print(f"Best layer (top-{final_k}) -> {best_path}")


if __name__ == "__main__":
    main()