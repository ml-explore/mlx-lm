# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx

from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models import llama, qwen3
from mlx_lm.models.cache import make_prompt_cache


def make_llama(tie_word_embeddings=False):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=1000,
        tie_word_embeddings=tie_word_embeddings,
    )
    return llama.Model(args)


def make_qwen3(tie_word_embeddings=True):
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=1000,
        max_position_embeddings=512,
        head_dim=16,
        tie_word_embeddings=tie_word_embeddings,
        rope_theta=10000.0,
    )
    return qwen3.Model(args)


class TestLogitsToKeep(unittest.TestCase):
    def check_model(self, model):
        mx.random.seed(0)
        x = mx.random.randint(0, 1000, (2, 16))
        full = model(x)
        mx.eval(full)
        self.assertEqual(full.shape, (2, 16, 1000))
        for k in (1, 3, 16):
            sliced = model(x, logits_to_keep=k)
            mx.eval(sliced)
            self.assertEqual(sliced.shape, (2, k, 1000))
            self.assertTrue(mx.array_equal(sliced, full[:, -k:, :]).item())

    def test_llama(self):
        self.check_model(make_llama())

    def test_llama_tied(self):
        self.check_model(make_llama(tie_word_embeddings=True))

    def test_qwen3(self):
        self.check_model(make_qwen3())

    def test_qwen3_untied(self):
        self.check_model(make_qwen3(tie_word_embeddings=False))

    def test_chunked_prefill_matches_full(self):
        # The generate_step pattern: intermediate chunks keep one position,
        # the cache state and final logits must match a single full call.
        model = make_qwen3()
        mx.random.seed(1)
        x = mx.random.randint(0, 1000, (1, 11))

        cache = make_prompt_cache(model)
        expected = model(x, cache=cache)
        mx.eval(expected)

        cache = make_prompt_cache(model)
        for chunk in (x[:, :5], x[:, 5:10]):
            model(chunk, cache=cache, logits_to_keep=1)
        last = model(x[:, 10:], cache=cache)
        mx.eval(last)
        self.assertTrue(mx.array_equal(last, expected[:, -1:, :]).item())

    def test_generate_step_matches_manual_greedy(self):
        model = make_llama()
        prompt = mx.array([3, 17, 42, 9, 250, 88, 5, 61, 12, 7])

        tokens = [
            t
            for t, _ in generate_step(prompt, model, max_tokens=5, prefill_step_size=3)
        ]

        # Manual greedy decoding with full model calls.
        cache = make_prompt_cache(model)
        logits = model(prompt[None], cache=cache)
        manual = []
        y = mx.argmax(logits[:, -1, :], axis=-1)
        for _ in range(5):
            manual.append(y.item())
            logits = model(y[None], cache=cache)
            y = mx.argmax(logits[:, -1, :], axis=-1)

        self.assertEqual(tokens, manual)

    def test_batch_generator(self):
        model = make_llama()
        gen = BatchGenerator(model, max_tokens=2, prefill_step_size=4)
        prompts = [[3, 17, 42, 9, 250, 88], [5, 61, 12, 7, 99, 1, 30]]
        uids = gen.insert(prompts)
        responses = {}
        while batch := gen.next_generated():
            for r in batch:
                responses[r.uid] = r.token
        self.assertEqual(sorted(responses), sorted(uids))
        gen.close()


if __name__ == "__main__":
    unittest.main()
