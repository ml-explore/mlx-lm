# Copyright © 2026 Apple Inc.

__all__ = [
    "sanitize",
]

# Only the language model runs here: the image and audio tokenizers are left out.
_TOKENIZERS = ("model.vision_tokenizer.", "model.audio_tokenizer.")


def sanitize(model, weights):
    weights = {k: v for k, v in weights.items() if not k.startswith(_TOKENIZERS)}
    for k, v in weights.items():
        if k.endswith("alpha_p") or k.endswith("alpha_n"):
            weights[k] = v.squeeze()
    if model.args.text.tie_word_embeddings:
        weights.pop("lm_head.weight", None)
    return weights
