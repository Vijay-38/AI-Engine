"""
Unit Tests for Scout-Guided Dynamic Layer & Depth Selector (ScoutRouter).
"""

import unittest
from core.scout_router import ScoutRouter, ExecutionTier, ScoutDecision


class TestScoutRouter(unittest.TestCase):
    def setUp(self):
        self.router = ScoutRouter(
            shallow_blocks=3,    # 12 layers
            standard_blocks=7,   # 28 layers
            deep_blocks=12,      # 48 layers
            total_model_gb=5.10
        )

    def test_shallow_tier_allocation(self):
        prompts = [
            "hello",
            "add two numbers in python",
            "print reverse a string",
            "simple function to check if even"
        ]
        for p in prompts:
            decision = self.router.select_layers(p)
            self.assertEqual(decision.tier, ExecutionTier.SHALLOW)
            self.assertEqual(decision.active_blocks, 3)
            self.assertEqual(decision.active_layers, 12)
            self.assertGreater(decision.estimated_dram_saved_gb, 3.0)
            self.assertEqual(decision.bandwidth_savings_pct, 75.0)

    def test_standard_tier_allocation(self):
        prompts = [
            "write a quicksort function in python with comments",
            "implement a stack data structure using a list",
            "parse a CSV file and compute the column averages"
        ]
        for p in prompts:
            decision = self.router.select_layers(p)
            self.assertEqual(decision.tier, ExecutionTier.STANDARD)
            self.assertEqual(decision.active_blocks, 7)
            self.assertEqual(decision.active_layers, 28)
            self.assertGreater(decision.estimated_dram_saved_gb, 1.5)
            self.assertAlmostEqual(decision.bandwidth_savings_pct, 41.67, delta=0.1)

    def test_deep_tier_allocation(self):
        prompts = [
            "implement a dynamic programming knapsack solver with memoization",
            "write a lock-free concurrent queue in C++ with memory order acquire release",
            "derive the proof of the singular value decomposition theorem"
        ]
        for p in prompts:
            decision = self.router.select_layers(p)
            self.assertEqual(decision.tier, ExecutionTier.DEEP)
            self.assertEqual(decision.active_blocks, 12)
            self.assertEqual(decision.active_layers, 48)
            self.assertEqual(decision.estimated_dram_saved_gb, 0.0)
            self.assertEqual(decision.bandwidth_savings_pct, 0.0)

    def test_decision_dictionary_format(self):
        decision = self.router.select_layers("write a simple hello world in python")
        d = decision.to_dict()
        self.assertIn("tier", d)
        self.assertIn("complexity_score", d)
        self.assertIn("active_layers", d)
        self.assertIn("active_blocks", d)
        self.assertIn("dram_saved_gb", d)
        self.assertIn("bandwidth_savings_pct", d)
        self.assertIn("reasoning", d)


if __name__ == "__main__":
    unittest.main()
