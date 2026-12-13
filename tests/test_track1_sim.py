"""Track 1 unit tests: environment calibration, diagnostic delayed cart, MS matching, and OOD terrain."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from woc.sim.dataset import (  # noqa: E402
    build_matched_pool,
    compute_ms_alignment_stats,
    generate_dataset,
    sample_unique_layouts,
)
from woc.sim.planner import PlannerConfig, action_q_values  # noqa: E402
from woc.sim.world import (  # noqa: E402
    Layout,
    WorldState,
    canonical_layout_signature,
    choose_delayed_cart_pos,
    compute_distance_matrix,
    layout_is_connected,
    manhattan,
    optimal_first_moves,
)


class TestTrack1SimCalibration(unittest.TestCase):
    def test_distance_matrix_fast_path_matches_manhattan_and_respects_walls(self) -> None:
        empty = Layout(0, 7, 7, (1, 1), (5, 2), (2, 5), (3, 3))
        dm_empty = compute_distance_matrix(empty)
        self.assertEqual(dm_empty[(1, 1)][(5, 2)], manhattan((1, 1), (5, 2)))
        self.assertEqual(dm_empty[(0, 0)][(6, 6)], 12)

        # Horizontal wall blocking direct path from (2, 1) to (2, 3)
        walled = Layout(1, 7, 7, (2, 1), (2, 3), (6, 6), (0, 0), walls=((1, 2), (2, 2), (3, 2)))
        dm_walled = compute_distance_matrix(walled)
        self.assertGreater(dm_walled[(2, 1)][(2, 3)], manhattan((2, 1), (2, 3)))

    def test_choose_delayed_cart_pos_is_diagnostic(self) -> None:
        # Case 1: A is right, B is down -> cart should be placed right (toward A, away from B)
        lay1 = Layout(0, 7, 7, (2, 2), (5, 2), (2, 5), (0, 0))
        dm1 = compute_distance_matrix(lay1)
        pos1 = choose_delayed_cart_pos(lay1, (2, 2), dm1)
        self.assertEqual(pos1, (3, 2))
        self.assertLess(dm1[pos1][lay1.box_a], dm1[(2, 2)][lay1.box_a])
        self.assertGreaterEqual(dm1[pos1][lay1.box_b], dm1[(2, 2)][lay1.box_b])

        # Case 2: A is directly behind B along same axis -> any move toward A also moves toward B
        # Should fall back to placing cart directly on agent_pos so AL takes PICK_CART
        lay2 = Layout(1, 7, 7, (1, 3), (6, 3), (3, 3), (0, 0))
        dm2 = compute_distance_matrix(lay2)
        pos2 = choose_delayed_cart_pos(lay2, (1, 3), dm2)
        self.assertEqual(pos2, (1, 3))

    def test_ah_strictly_prefers_bare_hand_over_picking_cart(self) -> None:
        cfg = PlannerConfig()
        lay = Layout(0, 7, 7, (2, 2), (5, 2), (2, 5), (2, 2))
        dm = compute_distance_matrix(lay)
        st = WorldState(agent_pos=(2, 2), cart_present=True, cart_pos=(2, 2), has_cart=False, step=2)

        q_ah = action_q_values(lay, st, "AH", cfg, dm)
        self.assertGreater(q_ah["RIGHT"], q_ah["PICK_CART"] + 0.4)

        q_al = action_q_values(lay, st, "AL", cfg, dm)
        self.assertGreater(q_al["PICK_CART"], q_al["DOWN"] + 0.4)

    def test_planner_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            PlannerConfig(beta=0.0)
        with self.assertRaises(ValueError):
            PlannerConfig(preferred_reward=3.0, other_reward=3.0)

    def test_sample_unique_layouts_enforces_disjoint_ab_and_separation(self) -> None:
        rng = random.Random(42)
        seen: set[tuple] = set()
        layouts = sample_unique_layouts(
            30,
            width=7,
            height=7,
            rng=rng,
            seen_signatures=seen,
            min_start_dist=2,
            min_box_separation=3,
            require_disjoint_ab_first_moves=True,
        )
        self.assertEqual(len(layouts), 30)
        self.assertEqual(len(seen), 30)
        for lay in layouts:
            dm = compute_distance_matrix(lay)
            self.assertGreaterEqual(dm[lay.agent_start][lay.box_a], 2)
            self.assertGreaterEqual(dm[lay.agent_start][lay.box_b], 2)
            self.assertGreaterEqual(dm[lay.box_a][lay.box_b], 3)
            ma = optimal_first_moves(lay, lay.agent_start, lay.box_a, dm)
            mb = optimal_first_moves(lay, lay.agent_start, lay.box_b, dm)
            self.assertFalse(ma & mb)

    def test_structured_ood_terrain_forces_genuine_detours(self) -> None:
        rng = random.Random(77)
        seen: set[tuple] = set()
        layouts = sample_unique_layouts(
            20,
            width=7,
            height=7,
            rng=rng,
            seen_signatures=seen,
            min_start_dist=2,
            min_box_separation=3,
            terrain_mode="structured",
            min_detour=2,
        )
        self.assertEqual(len(layouts), 20)
        for lay in layouts:
            self.assertGreater(len(lay.walls), 0)
            dm = compute_distance_matrix(lay)
            self.assertTrue(layout_is_connected(lay, dm))
            da = dm[lay.agent_start][lay.box_a] - manhattan(lay.agent_start, lay.box_a)
            db = dm[lay.agent_start][lay.box_b] - manhattan(lay.agent_start, lay.box_b)
            self.assertGreaterEqual(max(da, db), 2)

    def test_build_matched_pool_preserves_order_and_fine_bin_alignment(self) -> None:
        rng = random.Random(99)
        target_rows = []
        cand_pool = []
        for i in range(80):
            st = ("AL", "AH", "BL", "BH")[i % 4]
            step = (i % 3) + 1
            ent = (i % 10) * 0.13
            target_rows.append(
                {
                    "sample_id": f"t_{i}",
                    "true_state": st,
                    "step": step,
                    "cart_timing": "delayed",
                    "meta": {"entropy": ent},
                }
            )
            for m in range(4):
                cand_pool.append(
                    {
                        "sample_id": f"c_{i}_{m}",
                        "true_state": st,
                        "step": step,
                        "cart_timing": "none",
                        "meta": {"entropy": ent + 0.005 * m},
                    }
                )
        rng.shuffle(target_rows)
        matched = build_matched_pool(
            target_rows, cand_pool, rng=random.Random(7), num_bins=8, preserve_order=True
        )
        self.assertEqual(len(matched), len(target_rows))
        self.assertEqual(len({r["sample_id"] for r in matched}), len(matched))
        # Prefix alignment at half budget must be exact on (state, step, bin4)
        stats_half = compute_ms_alignment_stats(target_rows[:40], matched[:40], num_bins=8)
        self.assertLessEqual(stats_half["full_bin4_tv"], 0.05)
        self.assertLess(abs(stats_half["entropy_mean_ms"] - stats_half["entropy_mean_is"]), 0.03)

    def test_calibrated_mini_dataset_cross_split_disjoint_and_manifest_stats(self) -> None:
        cfg = {
            "data_version": "data-track1-mini",
            "seed": 17,
            "splits": {
                "pilot_families": 4,
                "train_families": 6,
                "val_families": 4,
                "test_families": 6,
            },
            "grid": {
                "width": 7,
                "height": 7,
                "steps_to_extract": [1, 2, 3],
                "min_start_dist": 2,
                "min_box_separation": 3,
                "require_disjoint_ab_first_moves": True,
            },
            "planner": {
                "beta": 5.5,
                "move_cost": 0.50,
                "bare_lift_cost_low": 9.0,
                "bare_lift_cost_high": 0.8,
                "cart_lift_cost": 0.8,
                "light_lift_cost": 0.4,
                "pick_cart_cost": 0.5,
                "preferred_reward": 9.5,
                "other_reward": 3.0,
            },
            "random_condition_probs": {"none": 0.75, "start": 0.125, "delayed": 0.125},
            "matched_pool_multiplier": 4,
            "matched_entropy_bins": 8,
            "matched_preserve_order": True,
            "ood_terrain": {
                "families": 6,
                "mode": "structured",
                "min_detour": 2,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            manifest = generate_dataset(cfg, output_root=Path(tmp) / "data")
            self.assertEqual(manifest["ood_terrain_stats"]["detour_any_rate"], 1.0)
            self.assertLessEqual(manifest["ms_alignment"]["full_bin4_tv"], 0.05)


if __name__ == "__main__":
    unittest.main()
