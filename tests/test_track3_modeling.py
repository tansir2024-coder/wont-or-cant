"""CPU contract checks for training batches and four-option inference."""

import unittest
from itertools import permutations

from woc.modeling.infer import predict_unique_texts
from woc.modeling.train import (
    TailWeightAverager,
    _canonical_reorder_indices,
    build_optimizer_param_groups,
    cosine_lr_multiplier,
    micro_batches,
    truncate_by_token_budget,
)
from woc.schema import CANONICAL_STATES, unshuffle_probs


class TestOptimizerBatches(unittest.TestCase):
    def test_uneven_micro_batches_preserve_updates_and_per_sample_weight(self):
        batches = list(micro_batches(13, effective_batch_size=5, micro_batch_size=3))
        self.assertEqual(batches, [(0, 3, 5), (3, 5, 5), (5, 8, 5), (8, 10, 5), (10, 13, 3)])
        for first, last in ((0, 5), (5, 10), (10, 13)):
            weight = sum(
                (end - start) / size for start, end, size in batches if first <= start < last
            )
            self.assertAlmostEqual(weight, 1.0)

    def test_short_tail_and_micro_batch_larger_than_update(self):
        self.assertEqual(list(micro_batches(35, 32, 4))[-1], (32, 35, 3))
        self.assertEqual(list(micro_batches(5, 3, 8)), [(0, 3, 3), (3, 5, 2)])
        for effective, micro in ((0, 4), (4, -1)):
            with self.assertRaises(ValueError):
                list(micro_batches(8, effective, micro))

    def test_budget_is_an_ordered_prefix_and_counts_complete_samples(self):
        rows = [{"id": n} for n in range(3)]
        self.assertEqual(truncate_by_token_budget(rows, [2, 5, 1], 4), (rows[:1], 2))
        self.assertEqual(truncate_by_token_budget(rows, [2, 5, 1], 7), (rows[:2], 7))
        for lengths in ([2, 5], [2, 0, 1]):
            with self.assertRaises(ValueError):
                truncate_by_token_budget(rows, lengths, 10)

    def test_training_gather_matches_schema_for_all_option_orders(self):
        logits = [-0.9, 0.1, 1.3, 0.5]
        for order in permutations(CANONICAL_STATES):
            indices = _canonical_reorder_indices(order)
            self.assertEqual([logits[i] for i in indices], unshuffle_probs(logits, order))
        with self.assertRaises(ValueError):
            _canonical_reorder_indices(["AH"] * 4)


class TestUniqueInference(unittest.TestCase):
    @staticmethod
    def sample(sid, text, timing="none", order=CANONICAL_STATES):
        return {
            "sample_id": sid,
            "family_id": 1,
            "step": 2,
            "text": text,
            "cart_timing": timing,
            "option_order": order,
        }

    def test_repeated_prefix_reuses_option_probabilities_and_preserves_row_order(self):
        rows = [
            self.sample("a", "Shared"),
            self.sample("b", "Another"),
            self.sample("c", "Shared", timing="delayed"),
            self.sample("d", "Shared", order=CANONICAL_STATES[::-1]),
        ]
        seen = []

        def predict(texts):
            seen.extend(texts)
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        preds, count = predict_unique_texts(rows, 1, predict)
        self.assertEqual((seen, count), (["Shared", "Another"], 2))
        self.assertEqual([p["sample_id"] for p in preds], ["a", "b", "c", "d"])
        self.assertEqual(preds[0]["probs"], preds[2]["probs"])
        self.assertEqual(preds[2]["cart_timing"], "delayed")
        self.assertEqual(preds[3]["probs"], [0.4, 0.3, 0.2, 0.1])
        # A second model call must never inherit cached predictions.
        again, _ = predict_unique_texts(rows[:1], 2, lambda _: [[1, 0, 0, 0]])
        self.assertEqual(again[0]["probs"], [1, 0, 0, 0])

    def test_invalid_batch_or_missing_outputs_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_unique_texts([], 0, lambda _: [])
        with self.assertRaises(ValueError):
            predict_unique_texts([self.sample("x", "Prefix")], 2, lambda _: [])

    def test_sort_by_length_batches_similar_lengths_and_restores_input_order(self):
        rows = [
            self.sample("short_1", "Hi"),
            self.sample("long_1", "A much longer prefix description"),
            self.sample("mid_1", "Medium text"),
            self.sample("short_2", "Hi", timing="delayed", order=CANONICAL_STATES[::-1]),
        ]
        batches_seen: list[list[str]] = []

        def predict(texts):
            batches_seen.append(list(texts))
            return [[0.4, 0.3, 0.2, 0.1] for _ in texts]

        preds, count = predict_unique_texts(rows, 2, predict, sort_by_length=True)
        self.assertEqual(count, 3)
        self.assertEqual(
            batches_seen,
            [["A much longer prefix description", "Medium text"], ["Hi"]],
        )
        self.assertEqual([p["sample_id"] for p in preds], ["short_1", "long_1", "mid_1", "short_2"])
        self.assertEqual(preds[0]["probs"], [0.4, 0.3, 0.2, 0.1])
        self.assertEqual(preds[3]["probs"], [0.1, 0.2, 0.3, 0.4])


class _FakeTensor:
    """Minimal torch-free tensor stub for CPU contract testing of LoRA+ and tail averaging."""

    def __init__(self, value: float, requires_grad: bool = True) -> None:
        self.value = float(value)
        self.requires_grad = requires_grad
        self.device = "cpu"
        self.dtype = "float32"

    @property
    def data(self) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(self.value, requires_grad=False)

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.value, requires_grad=False)

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(self.value, requires_grad=False)

    def to(self, *, device: str, dtype: str) -> "_FakeTensor":
        return _FakeTensor(self.value, requires_grad=False)

    def lerp_(self, other: "_FakeTensor", weight: float) -> "_FakeTensor":
        self.value = self.value + weight * (other.value - self.value)
        return self

    def copy_(self, other: "_FakeTensor") -> "_FakeTensor":
        self.value = other.value
        return self


class TestLoRAPlusAndTailAveraging(unittest.TestCase):
    def test_build_optimizer_param_groups_splits_lora_b_with_ratio(self):
        p_a = _FakeTensor(1.0, requires_grad=True)
        p_b = _FakeTensor(2.0, requires_grad=True)
        p_frozen = _FakeTensor(3.0, requires_grad=False)
        named = [
            ("model.layers.0.self_attn.q_proj.lora_A.default.weight", p_a),
            ("model.layers.0.self_attn.q_proj.lora_B.default.weight", p_b),
            ("model.layers.0.self_attn.q_proj.base_layer.weight", p_frozen),
        ]

        same = build_optimizer_param_groups(named, lr=5e-5, weight_decay=0.01, lora_plus_lr_ratio=1.0)
        self.assertEqual(len(same), 1)
        self.assertEqual(same[0]["params"], [p_a, p_b])
        self.assertAlmostEqual(same[0]["lr"], 5e-5)

        split = build_optimizer_param_groups(named, lr=5e-5, weight_decay=0.01, lora_plus_lr_ratio=4.0)
        self.assertEqual(len(split), 2)
        self.assertEqual(split[0]["params"], [p_a])
        self.assertAlmostEqual(split[0]["lr"], 5e-5)
        self.assertEqual(split[1]["params"], [p_b])
        self.assertAlmostEqual(split[1]["lr"], 2e-4)

        with self.assertRaises(ValueError):
            build_optimizer_param_groups(named, lr=5e-5, lora_plus_lr_ratio=0.0)

    def test_cosine_lr_multiplier_warmup_and_floor(self):
        self.assertAlmostEqual(
            cosine_lr_multiplier(0, warmup_steps=10, total_steps=100, min_lr_ratio=0.1), 0.0
        )
        self.assertAlmostEqual(
            cosine_lr_multiplier(5, warmup_steps=10, total_steps=100, min_lr_ratio=0.1), 0.5
        )
        self.assertAlmostEqual(
            cosine_lr_multiplier(10, warmup_steps=10, total_steps=100, min_lr_ratio=0.1), 1.0
        )
        self.assertAlmostEqual(
            cosine_lr_multiplier(100, warmup_steps=10, total_steps=100, min_lr_ratio=0.1), 0.1
        )
        self.assertAlmostEqual(
            cosine_lr_multiplier(100, warmup_steps=10, total_steps=100, min_lr_ratio=0.0), 0.0
        )

    def test_tail_weight_averager_swa_and_ema(self):
        p_a = _FakeTensor(0.0, requires_grad=True)
        p_frozen = _FakeTensor(9.0, requires_grad=False)
        named = [("lora_A", p_a), ("frozen", p_frozen)]

        swa = TailWeightAverager(total_steps=10, start_frac=0.7, ema_decay=None)
        self.assertEqual(swa.start_step, 8)
        for step in range(1, 11):
            p_a.value = float(step)
            recorded = swa.update(step, named)
            self.assertEqual(recorded, step >= 8)
        self.assertEqual(swa.num_snapshots, 3)
        applied = swa.apply_to(named)
        self.assertEqual(applied, 1)
        self.assertAlmostEqual(p_a.value, 9.0)  # mean(8, 9, 10)
        self.assertAlmostEqual(p_frozen.value, 9.0)

        ema = TailWeightAverager(total_steps=10, start_frac=0.7, ema_decay=0.5)
        for step in range(1, 11):
            p_a.value = float(step)
            ema.update(step, named)
        ema.apply_to(named)
        # step 8 -> 8.0, step 9 -> 0.5*8 + 0.5*9 = 8.5, step 10 -> 0.5*8.5 + 0.5*10 = 9.25
        self.assertAlmostEqual(p_a.value, 9.25)

        disabled = TailWeightAverager(total_steps=10, start_frac=1.0)
        self.assertFalse(disabled.enabled)
        self.assertFalse(disabled.update(10, named))
        self.assertEqual(disabled.apply_to(named), 0)
