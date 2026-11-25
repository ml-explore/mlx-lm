# Copyright © 2026 Apple Inc.

"""Every model's layer_caches give the logits its legacy cache gives."""

import collections.abc
import pkgutil
import unittest

import mlx.core as mx
import mlx.nn as nn

import mlx_lm.models
from mlx_lm.cache import ModelCache
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import make_prompt_cache
from tests.test_cache import tiny_llama, tiny_qwen3_next

PACKAGES = sorted(
    info.name for info in pkgutil.iter_modules(mlx_lm.models.__path__) if info.ispkg
)
PROMPT_LENGTH = 7
NUM_DECODE_STEPS = 3
ATOL = 1e-4
# Below every tiny model's vocabulary.
NUM_TOKEN_IDS = 32


def tiny_qwen3_5() -> nn.Module:
    text_config = {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 3,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 1000,
        "rope_parameters": {
            "type": "default",
            "rope_theta": 1000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    args = qwen3_5.ModelArgs(model_type="qwen3_5", text_config=text_config)
    return qwen3_5.Model(args)


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, collections.abc.Callable[[], nn.Module]] = {
    "llama": tiny_llama,
    "qwen3_5": tiny_qwen3_5,
    "qwen3_next": tiny_qwen3_next,
}

# Packages whose layer_caches nothing checks yet. A package leaves this set when
# it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED = frozenset(
    {
        "afm7",
        "afmoe",
        "apertus",
        "baichuan_m1",
        "bailing_hybrid",
        "bailing_moe",
        "bailing_moe_linear",
        "bailing_moe_v3",
        "bitnet",
        "cohere",
        "cohere2",
        "dbrx",
        "deepseek",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "deepseek_v41",
        "dots1",
        "ernie4_5",
        "ernie4_5_moe",
        "exaone",
        "exaone4",
        "exaone_moe",
        "falcon_h1",
        "flint",
        "gear",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma3n",
        "gemma4",
        "gemma4_text",
        "glm",
        "glm4",
        "glm4_moe",
        "glm4_moe_lite",
        "glm_moe_dsa",
        "gpt2",
        "gpt_bigcode",
        "gpt_neox",
        "gpt_oss",
        "gptj",
        "granite",
        "granitemoe",
        "granitemoehybrid",
        "helium",
        "hunyuan",
        "hunyuan_v1_dense",
        "internlm2",
        "internlm3",
        "iquestloopcoder",
        "jamba",
        "kimi_k25",
        "kimi_k3",
        "kimi_linear",
        "kimi_vl",
        "klear",
        "laguna",
        "lfm2",
        "lfm2_moe",
        "lfm2_vl",
        "lille_130m",
        "llama4",
        "llama4_text",
        "longcat_flash",
        "longcat_flash_ngram",
        "mamba",
        "mamba2",
        "mellum",
        "mimo",
        "mimo_v2_flash",
        "minicpm",
        "minicpm3",
        "minimax",
        "minimax_m3_vl",
        "ministral3",
        "mistral3",
        "mistral4",
        "mixtral",
        "muse_glimmer",
        "muse_spark",
        "nanbeige",
        "nanochat",
        "nemotron",
        "nemotron_h",
        "nemotron_nas",
        "olmo",
        "olmo2",
        "olmo3",
        "olmo_hybrid",
        "olmoe",
        "openelm",
        "phi",
        "phi3",
        "phi3small",
        "phimoe",
        "phixtral",
        "plamo",
        "plamo2",
        "plamo3",
        "prism_hadamard_qwen35",
        "qwen",
        "qwen2",
        "qwen2_moe",
        "qwen2_vl",
        "qwen3",
        "qwen3_moe",
        "qwen3_vl",
        "qwen4_exp",
        "recurrent_gemma",
        "rwkv7",
        "seed_oss",
        "smollm3",
        "spark2_5",
        "stablelm",
        "starcoder2",
        "step3p5",
        "talkie",
        "telechat3",
        "youtu_llm",
    }
)


def legacy_logits(model: nn.Module, tokens: mx.array) -> list[mx.array]:
    cache = make_prompt_cache(model)

    logits = [model(tokens[:, :PROMPT_LENGTH], cache=cache)[:, -1]]
    for position in range(PROMPT_LENGTH, tokens.shape[1]):
        step = tokens[:, position : position + 1]
        logits.append(model(step, cache=cache)[:, -1])
    return logits


def layer_cache_logits(model: nn.Module, tokens: mx.array) -> list[mx.array]:
    cache = ModelCache(model.layer_caches())
    cache.add_sequence()

    prompt = tokens[:, :PROMPT_LENGTH]
    logits = [model(prompt, cache=cache.begin(PROMPT_LENGTH))[:, -1]]
    for position in range(PROMPT_LENGTH, tokens.shape[1]):
        step = tokens[:, position : position + 1]
        logits.append(model(step, cache=cache.begin(1))[:, -1])
    return logits


class TestModelCaches(unittest.TestCase):
    def test_layer_caches_match_legacy_caches(self) -> None:
        num_tokens = PROMPT_LENGTH + NUM_DECODE_STEPS
        for package, build in TINY_MODELS.items():
            with self.subTest(package=package):
                mx.random.seed(0)
                model = build()
                mx.eval(model.parameters())
                tokens = mx.random.randint(0, NUM_TOKEN_IDS, (1, num_tokens))

                expected = legacy_logits(model, tokens)
                given = layer_cache_logits(model, tokens)

                for step, (want, got) in enumerate(zip(expected, given, strict=True)):
                    close = mx.allclose(want, got, atol=ATOL).item()
                    self.assertTrue(close, f"step {step} differs")

    def test_every_package_is_listed(self) -> None:
        checked = set(TINY_MODELS)
        self.assertEqual(set(PACKAGES) - checked - NOT_YET_CHECKED, set())
        self.assertEqual(checked & NOT_YET_CHECKED, set())
        self.assertEqual(NOT_YET_CHECKED - set(PACKAGES), set())


if __name__ == "__main__":
    unittest.main()
