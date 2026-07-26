"""Unit tests that do not require loading a diffusion model."""

from __future__ import annotations

import unittest

import torch

from stability_metrics import (
    jaccard,
    make_sparse_ssv,
    pairwise_stability,
    select_candidate_direction,
)


class StabilityMetricsTest(unittest.TestCase):
    def test_jaccard(self) -> None:
        self.assertAlmostEqual(jaccard([1, 2, 3], [2, 3, 4]), 0.5)
        self.assertEqual(jaccard([], []), 1.0)

    def test_selection_matches_two_stage_definition(self) -> None:
        forget = torch.tensor([1.0, 0.1, -2.0, 0.4])
        retain = torch.tensor([0.1, 1.0, -1.0, 0.2])
        result = select_candidate_direction(
            forget,
            retain,
            candidate_k=2,
            denominator="legacy_signed_clamp",
            denominator_floor=0.05,
        )
        self.assertEqual(result.candidate_channels, (2, 0))
        channels, sparse = make_sparse_ssv(result.candidate_direction, top_k=1)
        self.assertEqual(channels, (2,))
        self.assertAlmostEqual(float(sparse[2]), -1.0)

    def test_identical_replicates_have_unit_stability(self) -> None:
        vector = torch.tensor([1.0, 0.0, -2.0])
        rows = pairwise_stability(
            [(0, 2), (0, 2)],
            [vector, vector.clone()],
            [vector, vector.clone()],
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(float(rows[0]["channels_jaccard"]), 1.0)
        self.assertAlmostEqual(float(rows[0]["ssv_cosine_full"]), 1.0)
        self.assertAlmostEqual(
            float(rows[0]["ssv_cosine_intersection"]), 1.0
        )
        self.assertAlmostEqual(
            float(rows[0]["ssv_sign_agreement_intersection"]), 1.0
        )

    def test_disjoint_support_has_zero_joint_stability(self) -> None:
        rows = pairwise_stability(
            [(0,), (1,)],
            [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])],
            [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])],
        )
        self.assertEqual(rows[0]["channels_jaccard"], 0.0)
        self.assertEqual(rows[0]["ssv_cosine_full"], 0.0)
        self.assertIsNone(rows[0]["ssv_cosine_intersection"])


if __name__ == "__main__":
    unittest.main()
