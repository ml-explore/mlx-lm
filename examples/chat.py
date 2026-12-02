# Copyright © 2024 Apple Inc.

"""
An example of a multi-turn chat with prompt caching.
"""

import json

from mlx_lm import generate, load
from mlx_lm.cache import load_sequence, save_sequence

model_path = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
model, tokenizer = load(model_path)

# Make the initial prompt cache for the model
prompt_cache = model.create_cache()

# User turn
prompt = "Hi my name is <Name>."
messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
)

# Assistant response
response = generate(
    model,
    tokenizer,
    prompt=prompt,
    verbose=True,
    prompt_cache=prompt_cache,
)

# User turn
prompt = "What's my name?"
messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
)

# Assistant response
response = generate(
    model,
    tokenizer,
    prompt=prompt,
    verbose=True,
    prompt_cache=prompt_cache,
)

# Save the prompt cache to disk to reuse it at a later time; with this metadata,
# mlx_lm.generate --prompt-cache-file takes the file too
metadata = {
    "model": model_path,
    "tokenizer_config": "{}",
    "token_storage": json.dumps({"max_kv_size": None, "bits": None}),
}
save_sequence(prompt_cache, "mistral_prompt.safetensors", sequence=0, metadata=metadata)

# Load the prompt cache from disk
prompt_cache = model.create_cache()
load_sequence(prompt_cache, "mistral_prompt.safetensors")
