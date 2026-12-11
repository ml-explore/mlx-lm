# Copyright © 2024 Apple Inc.

import concurrent.futures
import functools
import importlib
import os
import random
import tempfile
import unittest
from typing import List
from unittest import mock

import mlx.core as mx

from mlx_lm import cache_prompt
from mlx_lm.cache import DenseTokenStorage, ModelCache, QuantizedEncoding
from mlx_lm.generate import (
    BatchGenerator,
    GenerationResponse,
    StopSequences,
    batch_generate,
    generate,
    generate_step,
    speculative_generate_step,
    stream_generate,
)
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.utils import load
from tests.test_cache import tiny_llama, tiny_qwen3_next


class TestGenerate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.HF_MODEL_PATH = "mlx-community/Qwen1.5-0.5B-Chat-4bit"
        cls.model, cls.tokenizer = load(cls.HF_MODEL_PATH)
        cls.model.set_dtype(mx.float32)

    def test_generate(self):
        # Simple test that generation runs
        generate(self.model, self.tokenizer, "hello", max_tokens=5, verbose=False)

    def test_generate_step_processor_sees_prefilled_prompt(self):
        # prefill_step_size=2 over a 4-token prompt leaves one token for _step,
        # so the processor only sees the whole prompt if prefill contributes.
        prompt = mx.array([2, 5, 7, 9])
        histories = []

        def record_history(tokens, logits):
            histories.append(tokens.tolist())
            return logits

        list(
            generate_step(
                prompt,
                self.model,
                max_tokens=1,
                prefill_step_size=2,
                logits_processors=[record_history],
            )
        )

        self.assertEqual(histories[0], [2, 5, 7, 9])

    def test_generate_with_logit_bias(self):
        logit_bias = {0: 2000.0, 1: -20.0}
        text = generate(
            self.model,
            self.tokenizer,
            "hello",
            max_tokens=5,
            logits_processors=make_logits_processors(logit_bias),
            verbose=False,
        )
        self.assertEqual(text, "!!!!!")

    def test_stream_generate_max_tokens(self):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a story about Einstein"}],
            tokenize=True,
            add_generation_prompt=True,
        )

        tokens = []
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=4,
        ):
            tokens.append(response.token)
        self.assertEqual(len(tokens), 4)

    def test_generate_with_processor(self):
        init_toks = self.tokenizer.encode("hello")

        all_toks = None

        def logits_processor(toks, logits):
            nonlocal all_toks
            all_toks = toks
            return logits

        generate(
            self.model,
            self.tokenizer,
            "hello",
            max_tokens=5,
            verbose=False,
            logits_processors=[logits_processor],
        )
        self.assertEqual(len(all_toks), len(init_toks) + 5)

    def test_stream_generate_speculative(self):
        # Use same model as draft model, this is not a speed test
        draft_model = self.model

        results: List[GenerationResponse] = []
        drafted: List[bool] = []

        # make a determinate sampler
        sampler = make_sampler(temp=0.0)
        messages = [{"role": "user", "content": "hello"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )

        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            draft_model=draft_model,
            num_draft_tokens=2,
            sampler=sampler,
        ):
            drafted.append(generation_result.from_draft)
            results.append(generation_result)

        self.assertEqual(len(results), 5)
        # since num_draft_tokens is 2 and draft model is the same, the
        # first 2 generations should be drafts, the third should come
        # from the target model, and last two should be drafts
        self.assertEqual(drafted, [True, True, False, True, True])

    def test_speculative_processor_history_matches_generate_step(self):
        # The processor boosts a token picked by a hash of the history, so
        # the tokens match generate_step only if every history matches.
        def processor(tokens, logits):
            idx = hash(tuple(tokens.tolist())) % logits.shape[-1]
            return logits.at[:, idx].add(1000.0)

        model = self.model

        # Always proposes token 0, so the target rejects the drafts.
        class RejectedDraft:
            layers = model.layers

            def create_cache(self, *, token_storage=DenseTokenStorage):
                return model.create_cache(token_storage=token_storage)

            def __call__(self, inputs, cache=None):
                return model(inputs, cache=cache).at[..., 0].add(1e4)

        prompt = mx.array(self.tokenizer.encode("Write a story about Einstein"))
        kwargs = {"max_tokens": 16, "logits_processors": [processor]}
        expected = [t for t, _ in generate_step(prompt, model, **kwargs)]
        for draft in [model, RejectedDraft()]:
            for num_draft_tokens in [0, 2]:
                gen = speculative_generate_step(
                    prompt, model, draft, num_draft_tokens=num_draft_tokens, **kwargs
                )
                self.assertEqual([t for t, _, _ in gen], expected)

    def test_generate_step_with_a_model_cache(self):
        # Two turns in one ModelCache give the tokens of two turns in the legacy
        # caches.
        turns = [
            mx.array(self.tokenizer.encode("Write a story about Einstein")),
            mx.array(self.tokenizer.encode(" Now a poem about him.")),
        ]
        model_cache = self.model.create_cache()
        generated = []
        for prompt_cache in (make_prompt_cache(self.model), model_cache):
            tokens = []
            for prompt in turns:
                for token, _ in generate_step(
                    prompt, self.model, max_tokens=8, prompt_cache=prompt_cache
                ):
                    tokens.append(token)
            generated.append(tokens)

        self.assertEqual(generated[0], generated[1])
        # Each turn's prompt and the 8 tokens generated after it.
        expected_length = sum(len(prompt) + 8 for prompt in turns)
        self.assertEqual(model_cache.lengths, (expected_length,))

    def test_speculative_with_model_caches(self):
        model = self.model

        # Always proposes token 0, so the model rejects the drafts and both
        # caches roll back.
        class RejectedDraft:
            def __call__(self, inputs, cache=None):
                return model(inputs, cache=cache).at[..., 0].add(1e4)

        prompt = mx.array(self.tokenizer.encode("Write a story about Einstein"))
        expected = [t for t, _ in generate_step(prompt, model, max_tokens=16)]
        for draft in [model, RejectedDraft()]:
            for num_draft_tokens in [0, 2]:
                token_storage = functools.partial(
                    DenseTokenStorage, max_rollback=num_draft_tokens
                )
                gen = speculative_generate_step(
                    prompt,
                    model,
                    draft,
                    num_draft_tokens=num_draft_tokens,
                    max_tokens=16,
                    prompt_cache=model.create_cache(token_storage=token_storage),
                    draft_cache=model.create_cache(token_storage=token_storage),
                )
                self.assertEqual([t for t, _, _ in gen], expected)

    def test_speculative_refuses_a_cache_that_cannot_roll_back(self):
        # Refused before the first forward: a state can't roll back yet.
        model = tiny_qwen3_next()
        gen = speculative_generate_step(
            mx.array([1, 2, 3]),
            model,
            model,
            num_draft_tokens=2,
            prompt_cache=model.create_cache(),
        )
        with self.assertRaises(ValueError):
            next(gen)

    def test_speculative_draft_rolls_back_one_fewer(self):
        # A drafter whose window holds one draft token fewer still fits.
        mx.random.seed(0)
        model = tiny_llama(sliding_window=4)
        draft = tiny_llama(sliding_window=2)
        mx.eval(model.parameters(), draft.parameters())
        prompt = mx.array([1, 2, 3, 4, 5])

        expected = [t for t, _ in generate_step(prompt, model, max_tokens=8)]
        gen = speculative_generate_step(
            prompt, model, draft, num_draft_tokens=3, max_tokens=8
        )
        self.assertEqual([t for t, _, _ in gen], expected)

    def test_model_cache_refusals(self):
        prompt = mx.array([1, 2, 3])
        two_sequences = self.model.create_cache()
        two_sequences.allocate_sequence()
        two_sequences.allocate_sequence()

        def holding_prompt() -> ModelCache:
            cache = self.model.create_cache()
            cache.allocate_sequence()
            self.model(prompt[None], cache=cache.allocate_tokens(num_tokens=3))
            return cache

        refused = [
            # Options a given cache has from its token storage.
            generate_step(
                prompt, self.model, prompt_cache=self.model.create_cache(), kv_bits=4
            ),
            generate_step(
                prompt,
                self.model,
                prompt_cache=self.model.create_cache(),
                max_kv_size=64,
            ),
            speculative_generate_step(
                prompt,
                self.model,
                self.model,
                draft_cache=self.model.create_cache(),
                kv_bits=4,
            ),
            # Generation continues one sequence.
            generate_step(prompt, self.model, prompt_cache=two_sequences),
            # A legacy list holds both models' caches.
            speculative_generate_step(
                prompt,
                self.model,
                self.model,
                prompt_cache=make_prompt_cache(self.model)
                + make_prompt_cache(self.model),
                draft_cache=self.model.create_cache(),
            ),
            # Both models' caches hold the same tokens.
            speculative_generate_step(
                prompt,
                self.model,
                self.model,
                prompt_cache=holding_prompt(),
                draft_cache=self.model.create_cache(),
            ),
            speculative_generate_step(
                prompt, self.model, self.model, draft_cache=holding_prompt()
            ),
        ]
        for gen in refused:
            with self.assertRaises(ValueError):
                next(gen)

    def test_stream_generate_input_embeddings(self):
        sampler = make_sampler(temp=0.0)  # determinate sampler

        # get prompt embeddings
        messages = [{"role": "user", "content": "Say 'TEST' and nothing else"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        prompt_embeddings = self.model.model.embed_tokens(prompt)

        response = ""
        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            sampler=sampler,
            input_embeddings=prompt_embeddings,
        ):
            response += generation_result.text

        self.assertEqual("TEST", response)

    def test_stream_generate_input_embeddings_prefill(self):
        sampler = make_sampler(temp=0.0)  # determinate sampler

        # get prompt embeddings
        messages = [{"role": "user", "content": "Say 'TEST' and nothing else"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        prompt_embeddings = self.model.model.embed_tokens(prompt)

        # setup prompt progress callback to track batched prefill
        num_prompt_processing_callbacks = 0

        def progress_callback(processed: int, total: int) -> None:
            nonlocal num_prompt_processing_callbacks
            num_prompt_processing_callbacks += 1

        # generate
        prefill_step_size = 5
        response = ""
        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            sampler=sampler,
            input_embeddings=prompt_embeddings,
            prefill_step_size=prefill_step_size,
            prompt_progress_callback=progress_callback,
        ):
            response += generation_result.text

        self.assertEqual("TEST", response)
        num_embeddings = prompt_embeddings.shape[0]
        self.assertTrue(
            num_embeddings / prefill_step_size < num_prompt_processing_callbacks
        )

    def test_batch_matches_single(self):

        prompts = [
            "Write a story about Einstein",
            "Hi",
            "What time is it?",
            "How tall is Mt Everest?",
        ]
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

        gen = BatchGenerator(
            self.model, stop_tokens=self.tokenizer.eos_token_ids, max_tokens=1
        )
        uids = gen.insert(prompts)
        batch_responses = {r.uid: r for r in gen.next_generated()}

        # Do a test for each prompt the logits are close
        for e, prompt in enumerate(prompts):

            for response in stream_generate(
                self.model, self.tokenizer, prompt, max_tokens=1
            ):
                blp = batch_responses[uids[e]].logprobs
                lp = response.logprobs
                self.assertTrue(mx.allclose(blp, lp))
                break

    def test_many_batches(self):

        prompts = [
            "Write a story about Einstein",
            "Hi",
            "What time is it?",
            "How tall is Mt Everest?",
        ]
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

        gen = BatchGenerator(
            self.model,
            stop_tokens=self.tokenizer.eos_token_ids,
            max_tokens=1,
            prefill_batch_size=2,
            prefill_step_size=8,
            completion_batch_size=3,
        )
        uids = gen.insert(prompts)
        batch_responses = {}
        not_in = True
        iters = 0
        while responses := gen.next_generated():
            for r in responses:
                not_in &= r.uid not in batch_responses
                batch_responses[r.uid] = r
            iters += 1
        # only one token per prompt means only one response per prompt
        self.assertTrue(not_in)

        # completion batch size is too small for a single iteration
        self.assertTrue(iters > 1)

        # Do a test for each prompt the logits are close
        for e, prompt in enumerate(prompts):

            for response in stream_generate(
                self.model, self.tokenizer, prompt, max_tokens=1
            ):
                blp = batch_responses[uids[e]].logprobs
                lp = response.logprobs
                self.assertTrue(mx.allclose(blp, lp))
                break

    def test_batch_unique_max_toks(self):
        prompts = [
            "Write a story about Einstein",
            "Hi",
            "What time is it?",
            "How tall is Mt Everest?",
        ]
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

        gen = BatchGenerator(
            self.model,
            stop_tokens=self.tokenizer.eos_token_ids,
            prefill_batch_size=2,
            prefill_step_size=8,
            completion_batch_size=3,
        )
        num_toks = [2, 3, 4, 5]
        uids = gen.insert(prompts, max_tokens=num_toks)
        batch_responses = {uid: [] for uid in uids}
        while responses := gen.next_generated():
            for r in responses:
                batch_responses[r.uid].append(r.token)

        # Do a test for each prompt the logits are close
        for e, prompt in enumerate(prompts):

            tokens = []
            for response in stream_generate(
                self.model,
                self.tokenizer,
                prompt,
                max_tokens=num_toks[e],
            ):
                tokens.append(response.token)

            batch_tokens = batch_responses[uids[e]]
            self.assertEqual(tokens, batch_tokens)

    def test_batch_sliding_window(self):
        prompts = [
            "Write a story about Einstein",
            "Hi",
            "What time is it?",
            "How tall is Mt Everest?",
        ]
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

        self.model.make_cache = lambda: [
            RotatingKVCache(max_size=4) for _ in self.model.layers
        ]
        self.addCleanup(delattr, self.model, "make_cache")
        batch_gen = BatchGenerator(
            self.model,
            stop_tokens=self.tokenizer.eos_token_ids,
            max_tokens=10,
            prefill_batch_size=1,
            prefill_step_size=8,
            completion_batch_size=2,
        )
        uids = batch_gen.insert(prompts)
        batch_responses = {uid: [] for uid in uids}
        while responses := batch_gen.next_generated():
            for r in responses:
                batch_responses[r.uid].append(r.logprobs)

        for e, uid in enumerate(uids):
            for i, response in enumerate(
                stream_generate(
                    self.model,
                    self.tokenizer,
                    prompts[e],
                    max_tokens=10,
                    # The legacy caches, with the window above, like the batch.
                    prompt_cache=make_prompt_cache(self.model),
                )
            ):
                batch_logprobs = batch_responses[uid][i]
                logprobs = response.logprobs
                self.assertTrue(
                    mx.allclose(batch_logprobs, logprobs, rtol=1e-4, atol=1e-4)
                )

    def test_batch_generate_with_logits_processors(self):
        """Test that batch_generate with logits_processors produces correct results."""
        logit_bias = {0: 2000.0, 1: -2000.0}
        processors = make_logits_processors(logit_bias)

        batch_gen = BatchGenerator(
            self.model,
            max_tokens=1,
            logits_processors=processors,
        )
        prompt = self.tokenizer.encode("hello")
        batch_gen.insert([prompt])
        response = batch_gen.next_generated()[0]
        logprobs = response.logprobs
        self.assertEqual(logprobs[0].item(), 0.0)
        self.assertEqual(logprobs.argmin().item(), 1)

        del batch_gen

        logit_bias = {0: 2000.0}
        processors = make_logits_processors(logit_bias)
        batch_gen = BatchGenerator(
            self.model,
            max_tokens=1,
            logits_processors=processors,
        )

        (uid0,) = batch_gen.insert([prompt])

        logit_bias = {1: 2000.0}
        processors = make_logits_processors(logit_bias)
        (uid1,) = batch_gen.insert([prompt], logits_processors=[processors])

        logit_bias = {2: 2000.0}
        processors = make_logits_processors(logit_bias)
        (uid2,) = batch_gen.insert([prompt], logits_processors=[processors])

        responses = batch_gen.next_generated()
        responses = {response.uid: response for response in responses}
        self.assertEqual(responses[uid0].logprobs[0].item(), 0.0)
        self.assertEqual(responses[uid1].logprobs[1].item(), 0.0)
        self.assertEqual(responses[uid2].logprobs[2].item(), 0.0)

    def test_batch_generate_processor_tokens_match_prompt_on_first_step(self):
        prompt = self.tokenizer.encode("hello")
        seen = []

        def processor(tokens, logits):
            seen.append(tokens)
            return logits

        batch_gen = BatchGenerator(
            self.model,
            max_tokens=1,
            logits_processors=[processor],
        )
        batch_gen.insert([prompt])
        batch_gen.next_generated()

        self.assertTrue(hasattr(seen[0], "shape"))
        self.assertEqual(seen[0].tolist(), prompt)

    def test_batch_processor_survive_a_request_without_it(self):
        prompt = self.tokenizer.encode("hello")

        def run(batch_gen, uid):
            n = 0
            while True:
                for r in batch_gen.next_generated():
                    if r.uid == uid:
                        n += 1
                        if r.finish_reason is not None:
                            return n

        batch_gen = BatchGenerator(self.model, max_tokens=3)
        (uid,) = batch_gen.insert([prompt])
        run(batch_gen, uid)

        calls = []

        def processor(tokens, logits):
            calls.append(len(tokens))
            return logits

        (uid,) = batch_gen.insert([prompt], logits_processors=[[processor]])
        n_tokens = run(batch_gen, uid)
        # One call per generated token, plus the step that sampled the token
        # after the last one returned
        self.assertEqual(len(calls), n_tokens + 1)

    def test_batch_generate_function_with_logits_processors(self):
        """Test that batch_generate function with logits_processors produces correct results."""
        logit_bias = {0: 2000.0, 1: -2000.0}
        processors = make_logits_processors(logit_bias)

        prompts = [self.tokenizer.encode("hello")]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=1,
            logits_processors=processors,
        )
        self.assertEqual(len(response.texts), 1)
        generated_token = self.tokenizer.encode(response.texts[0])[0]
        self.assertEqual(generated_token, 0)

    def test_batch_generate_with_samplers(self):
        """Test that batch_generate with logits_processors produces correct results."""
        batch_gen = BatchGenerator(
            self.model,
            max_tokens=1,
            sampler=lambda _: mx.array([1]),
        )
        prompt = self.tokenizer.encode("hello")
        batch_gen.insert([prompt])
        response = batch_gen.next_generated()[0]
        self.assertEqual(response.token, 1)

        del batch_gen

        batch_gen = BatchGenerator(
            self.model,
            max_tokens=1,
            sampler=lambda _: mx.array([1]),
        )

        (uid0,) = batch_gen.insert([prompt])
        uid1, uid2 = batch_gen.insert(
            [prompt, prompt],
            samplers=[lambda _: mx.array([2]), lambda _: mx.array([3])],
        )

        responses = batch_gen.next_generated()
        responses = {response.uid: response for response in responses}
        self.assertEqual(responses[uid0].token, 1)
        self.assertEqual(responses[uid1].token, 2)
        self.assertEqual(responses[uid2].token, 3)

    def test_batch_generate_with_stop_sequences(self):
        """Per-sequence stop_sequences stop on different tokens."""
        batch_gen = BatchGenerator(
            self.model,
            max_tokens=10,
        )
        prompt = self.tokenizer.encode("hello")

        ss_0 = StopSequences([[0]])
        ss_1 = StopSequences([[1]])
        ss_2 = StopSequences([[2]])

        processor_0 = make_logits_processors({0: 2000.0})
        processor_1 = make_logits_processors({1: 2000.0})
        processor_2 = make_logits_processors({2: 2000.0})

        uid0, uid1, uid2 = batch_gen.insert(
            [prompt, prompt, prompt],
            logits_processors=[processor_0, processor_1, processor_2],
            stop_sequences=[ss_0, ss_1, ss_2],
        )

        responses = batch_gen.next_generated()
        responses = {response.uid: response for response in responses}

        self.assertEqual(responses[uid0].token, 0)
        self.assertEqual(responses[uid1].token, 1)
        self.assertEqual(responses[uid2].token, 2)
        self.assertEqual(responses[uid0].finish_reason, "stop")
        self.assertEqual(responses[uid1].finish_reason, "stop")
        self.assertEqual(responses[uid2].finish_reason, "stop")

    def test_batch_continued_generation(self):
        for rotating in [False, True]:
            if rotating:
                self.model.make_cache = lambda: [
                    RotatingKVCache(max_size=4) for _ in self.model.layers
                ]
                self.addCleanup(delattr, self.model, "make_cache")

            # Make the prompts
            prompts_a = [
                "Write a story about Einstein",
                "Hi",
                "What time is it?",
                "How tall is Mt Everest?",
            ]
            prompts_a = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                for p in prompts_a
            ]
            prompts_b = [
                "Another one",
                "sup?",
                "And how about the date?",
                "Mt Olympus?",
            ]
            prompts_b = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                for p in prompts_b
            ]

            # Generate once
            batch_gen = BatchGenerator(
                self.model,
                stop_tokens=self.tokenizer.eos_token_ids,
                max_tokens=10,
                prefill_batch_size=4,
                prefill_step_size=8,
                completion_batch_size=2,
            )
            uids = batch_gen.insert(prompts_a)
            caches = {uid: None for uid in uids}
            while responses := batch_gen.next_generated():
                for r in responses:
                    if r.finish_reason is not None:
                        caches[r.uid] = r.prompt_cache
            caches = [caches[uid] for uid in uids]

            # Generate the 2nd time
            uids = batch_gen.insert(prompts_b, caches=caches)
            batch_responses = {uid: [] for uid in uids}
            while responses := batch_gen.next_generated():
                for r in responses:
                    batch_responses[r.uid].append(r.logprobs)

            for e, uid in enumerate(uids):
                for i, response in enumerate(
                    stream_generate(
                        self.model,
                        self.tokenizer,
                        prompts_b[e],
                        max_tokens=10,
                        prompt_cache=caches[e],
                    )
                ):
                    batch_logprobs = batch_responses[uid][i]
                    logprobs = response.logprobs
                    self.assertTrue(
                        mx.allclose(batch_logprobs, logprobs, rtol=1e-4, atol=1e-4)
                    )

    def _continued_generation_test_helper(self, model):
        def rand_prompt(n):
            return [random.randint(0, 1000) for _ in range(n)]

        # Make the prompts
        prompts_a = [
            rand_prompt(5),
            rand_prompt(3),
            rand_prompt(8),
            rand_prompt(1),
        ]
        prompts_b = [
            rand_prompt(2),
            rand_prompt(7),
            rand_prompt(4),
            rand_prompt(6),
        ]

        # Generate once
        batch_gen = BatchGenerator(
            model,
            stop_tokens={},
            max_tokens=10,
            prefill_batch_size=4,
            prefill_step_size=32,
            completion_batch_size=2,
        )

        uids = batch_gen.insert(prompts_a)
        caches = {uid: None for uid in uids}
        while responses := batch_gen.next_generated():
            for r in responses:
                if r.finish_reason is not None:
                    caches[r.uid] = r.prompt_cache

        caches = [caches[uid] for uid in uids]

        # Generate the 2nd time
        uids = batch_gen.insert(prompts_b, caches=caches)
        batch_responses = {uid: [] for uid in uids}
        while responses := batch_gen.next_generated():
            for r in responses:
                batch_responses[r.uid].append(r.logprobs)

        for e, uid in enumerate(uids):
            for i, (_, logprobs) in enumerate(
                generate_step(
                    mx.array(prompts_b[e]),
                    model,
                    max_tokens=10,
                    prompt_cache=caches[e],
                )
            ):
                batch_logprobs = batch_responses[uid][i]
                self.assertTrue(
                    mx.allclose(batch_logprobs, logprobs, rtol=1e-4, atol=1e-4)
                )

    def test_batch_continued_generation_ssm(self):
        from mlx_lm.models import mamba2

        random.seed(0)
        mx.random.seed(4)

        # Make a small SSM model
        args = mamba2.ModelArgs(
            model_type="mamba2",
            num_heads=8,
            head_dim=16,
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=128,
            state_size=32,
            num_hidden_layers=4,
            layer_norm_epsilon=1e-4,
            conv_kernel=3,
            n_groups=4,
            use_bias=False,
            use_conv_bias=False,
            tie_word_embeddings=True,
            time_step_limit=(0.01, 10),
            time_step_rank="auto",
        )
        model = mamba2.Model(args)
        self._continued_generation_test_helper(model)

    def test_batch_continued_generation_gated_delta(self):
        from mlx_lm.models import qwen3_next

        random.seed(0)
        mx.random.seed(4)
        args = qwen3_next.ModelArgs(
            model_type="qwen3_next",
            hidden_size=128,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=8,
            num_key_value_heads=4,
            vocab_size=1000,
            linear_num_value_heads=4,
            linear_num_key_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=3,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            shared_expert_intermediate_size=128,
            mlp_only_layers=[0],
            moe_intermediate_size=128,
            rms_norm_eps=1e-5,
            head_dim=64,
            rope_theta=1000.0,
            partial_rotary_factor=0.5,
            max_position_embeddings=1000,
        )
        model = qwen3_next.Model(args)
        self._continued_generation_test_helper(model)

    def test_extend_cache_with_empty(self):
        from mlx_lm.generate import _extend_cache
        from mlx_lm.models.cache import make_prompt_cache

        cache_a = make_prompt_cache(self.model)

        prompt = mx.array([[1, 2, 3]])
        self.model(prompt, cache=cache_a)
        mx.eval([c.state for c in cache_a])

        result = _extend_cache(cache_a, [])
        self.assertEqual(len(result), len(cache_a))
        for c in result:
            self.assertGreater(c.offset, 0)

        result = _extend_cache([], cache_a)
        self.assertEqual(len(result), len(cache_a))
        for c in result:
            self.assertGreater(c.offset, 0)

    def test_remove_prompt_batch_updates_currently_processing(self):
        prompt_a = self.tokenizer.encode("Write a long story about a cat")
        prompt_b = self.tokenizer.encode("Write a long story about a dog")

        gen = BatchGenerator(
            self.model,
            max_tokens=5,
            prefill_batch_size=2,
            prefill_step_size=4,
            completion_batch_size=4,
        )
        uid_a, uid_b = gen.insert([prompt_a, prompt_b])

        gen.next()

        found = gen._find_uids([uid_a, uid_b])
        for uid in [uid_a, uid_b]:
            self.assertIn(uid, found)
            self.assertEqual(found[uid][0], 1)

        gen.remove([uid_a])

        self.assertEqual(len(gen._currently_processing), len(gen._prompt_batch))

        found = gen._find_uids([uid_b])
        self.assertIn(uid_b, found)

        while responses := gen.next_generated():
            if all(r.finish_reason is not None for r in responses):
                break

    def test_batch_max_kv_size_creates_rotating_cache(self):
        max_kv_size = 256
        gen = BatchGenerator(
            self.model,
            max_tokens=1,
            max_kv_size=max_kv_size,
        )

        prompt = self.tokenizer.encode("Write a long story about a cat")
        gen.insert([prompt])

        for r in gen.next_generated():
            if r.finish_reason is not None:
                for cache in r.prompt_cache:
                    self.assertIsInstance(cache, RotatingKVCache)
                    self.assertEqual(cache.max_size, max_kv_size)

    def test_batch_max_kv_size_limits_cache_growth(self):
        max_kv_size = 5
        gen = BatchGenerator(
            self.model,
            max_tokens=10,
            max_kv_size=max_kv_size,
            prefill_batch_size=1,
            prefill_step_size=128,
            completion_batch_size=1,
        )

        prompt = self.tokenizer.encode("Write a long story about a cat")
        gen.insert([prompt])

        for r in gen.next_generated():
            if r.finish_reason is not None:
                for cache in r.prompt_cache:
                    self.assertLessEqual(cache.keys.shape[2], max_kv_size)

    def test_batch_max_kv_size_none_creates_regular_cache(self):
        gen = BatchGenerator(
            self.model,
            max_tokens=1,
            max_kv_size=None,
        )

        prompt = self.tokenizer.encode("Write a long story about a cat")
        gen.insert([prompt])

        for r in gen.next_generated():
            if r.finish_reason is not None:
                for cache in r.prompt_cache:
                    self.assertIsInstance(cache, KVCache)

    def test_batch_generate_return_logprobs(self):
        """Test that batch_generate returns per-token logprobs when requested."""
        prompts = [
            self.tokenizer.encode("hello"),
            self.tokenizer.encode("write a poem"),
        ]
        max_tokens = 5
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=max_tokens,
            return_logprobs=True,
            return_token_ids=True,
        )

        # Check that logprobs and token_ids are returned
        self.assertIsNotNone(response.logprobs)
        self.assertIsNotNone(response.token_ids)
        self.assertEqual(len(response.logprobs), len(prompts))
        self.assertEqual(len(response.token_ids), len(prompts))

        for i in range(len(prompts)):
            # token_ids and logprobs should have same length
            self.assertEqual(len(response.token_ids[i]), len(response.logprobs[i]))
            # logprobs should be non-positive (log-probabilities)
            for lp in response.logprobs[i]:
                self.assertLessEqual(lp, 0.0)

    def test_batch_generate_no_logprobs_by_default(self):
        """Test that batch_generate does not return logprobs by default."""
        prompts = [self.tokenizer.encode("hello")]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=3,
        )
        self.assertIsNone(response.logprobs)
        self.assertIsNone(response.token_ids)

    def test_generate_step_worker_thread(self):
        """generate_step must not crash on a non-main thread.

        Servers like vllm-mlx run generation on worker threads.  The decode
        loop in generate_step calls mx.async_eval which needs a valid stream.
        Without the generation_stream context wrapping the decode loop, this
        crashes with ``RuntimeError: There is no Stream(gpu, N) in current
        thread`` because the thread-local default stream doesn't exist on the
        worker.
        """
        import mlx_lm.generate as gen_mod

        prompt = self.tokenizer.encode("hi")
        prompt = mx.array(prompt)

        def run_on_worker():
            new_stream = mx.new_stream(mx.default_device())
            mx.set_default_stream(new_stream)
            gen_mod.generation_stream = new_stream

            tokens = []
            for token, _ in generate_step(prompt, self.model, max_tokens=3):
                tokens.append(token)
            return tokens

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_on_worker)
            tokens = future.result(timeout=30)
        self.assertGreater(len(tokens), 0)

    def test_stream_generate_worker_thread(self):
        """stream_generate must not crash on a non-main thread."""
        import mlx_lm.generate as gen_mod

        def run_on_worker():
            new_stream = mx.new_stream(mx.default_device())
            mx.set_default_stream(new_stream)
            gen_mod.generation_stream = new_stream

            tokens = []
            for response in stream_generate(
                self.model, self.tokenizer, "hello", max_tokens=3
            ):
                tokens.append(response.token)
            return tokens

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_on_worker)
            tokens = future.result(timeout=30)
        self.assertGreater(len(tokens), 0)

    def test_stream_generate_rejects_zero_max_tokens(self):
        with self.assertRaises(ValueError):
            next(stream_generate(self.model, self.tokenizer, "hello", max_tokens=0))

        gen = stream_generate(self.model, self.tokenizer, "hello", max_tokens=-1)
        self.assertIsNotNone(next(gen).token)
        gen.close()

    def test_insert_validates_atomically(self):
        gen = BatchGenerator(self.model, max_tokens=2)
        prompt = self.tokenizer.encode("hello")

        # A short option list must raise, not drop the third prompt.
        with self.assertRaises(ValueError) as ctx:
            gen.insert([prompt, prompt, prompt], max_tokens=[2, 2])
        self.assertIn("max_tokens", str(ctx.exception))

        with self.assertRaises(ValueError):
            gen.insert([prompt, prompt], max_tokens=[2, 0])
        with self.assertRaises(ValueError):
            gen.insert([[]])

        # Nothing was enqueued and the uid counter did not advance.
        self.assertEqual(len(gen._unprocessed_sequences), 0)
        self.assertEqual(gen.insert([prompt]), [0])

    def test_build_trie_ignores_empty_sequences(self):
        matcher = StopSequences([[], [7]]).matcher()

        self.assertFalse(matcher.advance(3))
        self.assertTrue(matcher.advance(7))

    def test_stop_sequences_matchers_are_independent(self):
        stop_sequences = StopSequences([[1, 2]])

        a = stop_sequences.matcher()
        b = stop_sequences.matcher()

        self.assertFalse(a.advance(1))
        # b is untouched, so a lone 2 is not a match for it.
        self.assertFalse(b.advance(2))
        self.assertTrue(a.advance(2))

    def test_stop_sequences_matcher_fails_back(self):
        matcher = StopSequences([[1, 1, 2]]).matcher()

        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertTrue(matcher.advance(2))

    def test_batch_mixes_sequences_with_and_without_processors(self):
        gen = BatchGenerator(self.model, max_tokens=3)
        prompt = self.tokenizer.encode("hello")

        uid_plain, uid_biased = gen.insert(
            [prompt, prompt],
            logits_processors=[None, make_logits_processors({0: 2000.0})],
        )

        tokens = {uid_plain: [], uid_biased: []}
        while responses := gen.next_generated():
            for r in responses:
                tokens[r.uid].append(r.token)

        self.assertEqual(len(tokens[uid_plain]), 3)
        self.assertEqual(tokens[uid_biased], [0, 0, 0])

    def test_batch_stats_empty_window(self):
        gen = BatchGenerator(self.model)
        with gen.stats() as stats:
            pass

        self.assertEqual(stats.prompt_tps, 0.0)
        self.assertEqual(stats.generation_tps, 0.0)
        self.assertEqual(stats.decode_tps, 0.0)

    def test_batch_stats_windows_nest(self):
        gen = BatchGenerator(self.model, max_tokens=2)
        prompt = self.tokenizer.encode("hello world")

        with gen.stats() as outer:
            gen.insert([prompt])
            while gen.next_generated():
                pass

            with gen.stats() as inner:
                gen.insert([prompt])
                while gen.next_generated():
                    pass

        self.assertGreater(inner.generation_tokens, 0)
        self.assertEqual(outer.generation_tokens, 2 * inner.generation_tokens)
        self.assertGreater(inner.prompt_tokens, 0)
        self.assertEqual(outer.prompt_tokens, 2 * inner.prompt_tokens)
        self.assertGreaterEqual(outer.wall_time, inner.wall_time)

    def test_batch_stats_time_partitions(self):
        gen = BatchGenerator(self.model, max_tokens=3)

        with gen.stats() as stats:
            gen.insert([self.tokenizer.encode("hello world")])
            while gen.next_generated():
                pass

        self.assertGreater(stats.prompt_time, 0.0)
        self.assertGreater(stats.decode_time, 0.0)
        self.assertGreaterEqual(stats.overhead_time, 0.0)
        self.assertAlmostEqual(
            stats.prompt_time + stats.decode_time + stats.overhead_time,
            stats.wall_time,
            places=6,
        )

    def test_prompt_cache_file_round_trip(self):
        # The module, which the function mlx_lm.generate hides.
        generate_module = importlib.import_module("mlx_lm.generate")
        loaded = (self.model, self.tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            file_name = os.path.join(directory, "prompt")
            argv = [
                "cache_prompt",
                "--prompt",
                "hello",
                "--prompt-cache-file",
                file_name,
            ]
            with (
                mock.patch.object(cache_prompt, "load", return_value=loaded),
                mock.patch("sys.argv", argv),
                mock.patch("builtins.print"),
            ):
                cache_prompt.main()

            # Rows cache_prompt kept as written load quantized.
            argv = [
                "generate",
                "--prompt-cache-file",
                file_name,
                "--prompt",
                " world",
                "--kv-bits",
                "8",
                "--quantized-kv-start",
                "0",
            ]
            with (
                mock.patch.object(generate_module, "load", return_value=(*loaded, {})),
                mock.patch.object(generate_module, "generate") as generate_text,
                mock.patch("sys.argv", argv),
            ):
                generate_module.main()
            prompt_cache = generate_text.call_args.kwargs["prompt_cache"]
            for part in prompt_cache.read_sequence(0):
                self.assertEqual(
                    part.encoding, QuantizedEncoding(bits=8, group_size=64)
                )

            # A cap keeps other positions than the file holds.
            argv = ["generate", "--prompt-cache-file", file_name, "--max-kv-size", "16"]
            with mock.patch("sys.argv", argv), self.assertRaises(ValueError):
                generate_module.main()


if __name__ == "__main__":
    unittest.main()
