# Copyright © 2024 Apple Inc.

import threading
import unittest

import mlx.core as mx

from mlx_lm.sample_utils import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    apply_xtc,
    make_frequency_penalty,
    make_logits_processors,
    make_presence_penalty,
    make_sampler,
)


class TestSampleUtils(unittest.TestCase):
    def test_apply_top_p(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)

        new_logits = apply_top_p(logits, 0.3)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        new_logits = apply_top_p(logits, 0.95)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertTrue(mx.allclose(probs.squeeze(), actual_probs))

        probs = mx.array([0.0, 0.5, 0.4, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_top_p(logits, 0.4)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [0.0, 1.0, 0.0, 0.0])

        new_logits = apply_top_p(logits, 0.6)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(
            [round(p, 4) for p in actual_probs.tolist()], [0.0, 0.5556, 0.4444, 0.0]
        )

        new_logits = apply_top_p(logits, 0.95)
        actual_probs = mx.softmax(new_logits.squeeze())
        actual_rounded = [round(p, 4) for p in actual_probs.tolist()]
        expected_rounded = [0.0, 0.5, 0.4, 0.1]
        self.assertEqual(actual_rounded, expected_rounded)
        self.assertAlmostEqual(sum(actual_probs.tolist()), 1.0)

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.1, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_top_p(logits, 0.5)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_apply_top_p_keeps_top_token_at_tiny_thresholds(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        for top_p in (1e-8, 1e-6, 1e-4):
            actual_probs = mx.softmax(apply_top_p(logits, top_p).squeeze())
            self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        mx.random.seed(0)
        logits = mx.random.normal((2, 4096)) * 3
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            x = logprobs.astype(dtype)
            for top_p in (1e-8, 1e-4, 1e-3):
                filtered = apply_top_p(x, top_p)
                kept = (filtered > -float("inf")).sum(axis=-1)
                self.assertTrue((kept > 0).all().item())
                self.assertEqual(
                    filtered.max(axis=-1).tolist(), x.max(axis=-1).tolist()
                )

    def test_apply_min_p(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.8)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.05)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertTrue(mx.allclose(actual_probs, mx.squeeze(probs)))

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.0, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.7)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_apply_min_p_min_tokens_to_keep(self):
        # min_tokens_to_keep > 1 must execute (regression: bare Python
        # False passed to mx.put_along_axis raised TypeError) and must
        # keep exactly that many candidates under an aggressive filter.
        probs = mx.array([0.7, 0.2, 0.05, 0.05])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.9, min_tokens_to_keep=2)
        kept = (new_logits > -float("inf")).sum().item()
        self.assertEqual(kept, 2)

        # Batch mode
        probs = mx.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.3, 0.2, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.99, min_tokens_to_keep=3)
        kept_per_row = (new_logits > -float("inf")).sum(axis=-1).tolist()
        self.assertEqual(kept_per_row, [3, 3])

    def test_apply_top_k(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)

        new_logits = apply_top_k(logits, 1)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        probs = mx.array([0.6, 0.0, 0.1, 0.3])[None]
        logits = mx.log(probs)
        new_logits = apply_top_k(logits, 2)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(
            [round(p, 4) for p in actual_probs.tolist()], [0.6667, 0.0, 0.0, 0.3333]
        )

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.0, 0.1]])
        logits = mx.log(probs)

        new_logits = apply_top_k(logits, 1)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_make_sampler_top_k(self):
        # Hot tokens in many tiles, the last one in the remainder
        logits = mx.full((40000,), -10.0)
        logits[mx.arange(624, 40000, 625)] = 0.0
        sampler = make_sampler(temp=1.0, top_k=64)
        devices = [mx.cpu, mx.gpu] if mx.metal.is_available() else [mx.cpu]
        for d in devices:
            with mx.stream(d):
                tokens = sampler(mx.broadcast_to(logits, (2, 64, 40000)))
                token = sampler(logits)
            self.assertEqual(tokens.shape, (2, 64))
            self.assertTrue(mx.all(tokens % 625 == 624).item())
            self.assertGreater(len(set(tokens.flatten().tolist())), 1)
            self.assertEqual(token.item() % 625, 624)
        self.assertEqual(make_sampler(temp=1.0, top_k=1)(logits).item(), 624)

        with self.assertRaises(ValueError):
            make_sampler(temp=1.0, top_k=4)(mx.zeros((1, 4)))
        with self.assertRaises(ValueError):
            make_sampler(temp=1.0, top_k=True)(mx.zeros((1, 4)))

    def test_make_sampler_top_k_top_p(self):
        probs = mx.array([0.5, 0.3, 0.15] + [0.05 / 2997] * 2997)
        logits = mx.broadcast_to(mx.log(probs), (256, 3000))
        for top_k, top_p, expected in [
            (3, 0.7, {0, 1}),
            (2, 0.99, {0, 1}),
            (3, 0.99, {0, 1, 2}),
        ]:
            sampler = make_sampler(temp=1.0, top_k=top_k, top_p=top_p)
            self.assertEqual(set(sampler(logits).tolist()), expected)

    def test_apply_xtc(self):
        # Test the threshold
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.2, []), -1)
        expected = mx.array([[0, 0.5, 0.25, 0.25]])
        self.assertTrue(mx.allclose(new_probs, expected))
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.1, []), -1)
        expected = mx.array([[0, 0.0, 0.5, 0.5]])
        self.assertTrue(mx.allclose(new_probs, expected))

        # Test the special tokens
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.1, [0]), -1)
        expected = mx.array([[4 / 7, 0.0, 1.5 / 7, 1.5 / 7]])
        self.assertTrue(mx.allclose(new_probs, expected))

        # Test that with probability 0 the probs don't change
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 0, 0.1, [0]), -1)
        self.assertTrue(mx.allclose(new_probs, probs))

        # Test that the threshold is computed per row in a batch
        probs = mx.array([[0.6, 0.25, 0.1, 0.05], [0.9, 0.05, 0.03, 0.02]])
        batched = mx.softmax(apply_xtc(mx.log(probs), 1, 0.2, []), -1)
        for i in range(probs.shape[0]):
            alone = mx.softmax(apply_xtc(mx.log(probs[i : i + 1]), 1, 0.2, []), -1)
            self.assertTrue(mx.allclose(batched[i : i + 1], alone))

        # Test that each row in a batch draws its own probability
        logits = mx.log(mx.array([[0.5, 0.3, 0.2]] * 64))
        masked = mx.isinf(apply_xtc(logits, 0.5, 0.1, [])[:, 0])
        self.assertTrue(0 < masked.sum().item() < 64)

    def test_presence_penalty(self):
        # Token appears multiple times - penalty applied once
        tokens = mx.array([0, 0, 0, 1, 1])
        logits = mx.zeros((1, 4))
        processor = make_presence_penalty(0.5, context_size=5)
        result = processor(tokens, logits)
        # Token 0 appears 3 times, token 1 appears 2 times - both penalized once
        self.assertAlmostEqual(result[0, 0].item(), -0.5)
        self.assertAlmostEqual(result[0, 1].item(), -0.5)
        # Tokens not in context not penalized
        self.assertAlmostEqual(result[0, 2].item(), 0.0)
        self.assertAlmostEqual(result[0, 3].item(), 0.0)

    def test_frequency_penalty(self):
        # Token appears multiple times - penalty applied proportionally
        tokens = mx.array([0, 0, 0, 1, 1])
        logits = mx.zeros((1, 4))
        processor = make_frequency_penalty(0.5, context_size=5)
        result = processor(tokens, logits)
        # Token 0 appears 3 times -> 3 * 0.5 = 1.5 penalty
        self.assertAlmostEqual(result[0, 0].item(), -1.5)
        # Token 1 appears 2 times -> 2 * 0.5 = 1.0 penalty
        self.assertAlmostEqual(result[0, 1].item(), -1.0)
        # Tokens not in context not penalized
        self.assertAlmostEqual(result[0, 2].item(), 0.0)
        self.assertAlmostEqual(result[0, 3].item(), 0.0)

    def test_make_logits_processors(self):
        # Create processors with all three penalty types
        tokens = mx.array([0, 0, 0, 1, 1])
        # Use non-zero logits so repetition penalty has effect
        logits = mx.array([[1.0, 0.5, 0.0, -0.5]])
        processors = make_logits_processors(
            repetition_penalty=1.5,
            repetition_context_size=5,
            presence_penalty=0.5,
            presence_context_size=5,
            frequency_penalty=0.25,
            frequency_context_size=5,
        )
        # Apply all processors
        for processor in processors:
            logits = processor(tokens, logits)
        # Token 0 (appears 3x): 1.0/1.5 - 0.5 - 0.75 = -0.5833
        # Token 1 (appears 2x): 0.5/1.5 - 0.5 - 0.5 = -0.6667
        # Token 2 (not in context): 0.0 (no penalty)
        # Token 3 (not in context): -0.5 (no penalty)
        self.assertAlmostEqual(logits[0, 0].item(), -0.5833, places=4)
        self.assertAlmostEqual(logits[0, 1].item(), -0.6667, places=4)
        self.assertAlmostEqual(logits[0, 2].item(), 0.0, places=4)
        self.assertAlmostEqual(logits[0, 3].item(), -0.5, places=4)

    def test_sampler_prng_across_threads(self):
        sampler = make_sampler(temp=1.0)
        logits = mx.random.normal((1, 128))
        mx.eval(logits)

        results = {}

        def worker():
            tokens = [sampler(logits).item() for _ in range(16)]
            results["tokens_differ"] = len(set(tokens)) > 1

            mx.random.seed(1234)
            a = sampler(logits).item()
            mx.random.seed(1234)
            b = sampler(logits).item()
            results["seed_reproducible"] = a == b

            mx.clear_streams()

        t = threading.Thread(target=worker)
        t.start()
        t.join()

        self.assertTrue(results["tokens_differ"])
        self.assertTrue(results["seed_reproducible"])


if __name__ == "__main__":
    unittest.main()
