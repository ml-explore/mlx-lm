import re
import statistics
import time

import mlx.core as mx
import mlx_lm.models.switch_layers as SL
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache


class RoutingRecorder:

    def __init__(self):
        self.enabled = False
        self.capture_tensors = False
        self.calls = []

    def take(self):
        calls, self.calls = self.calls, []
        flat = []
        for _, idx, x, y in calls:
            flat.append(idx)
            if x is not None:
                flat += [x, y]
        if flat:
            mx.eval(flat)
        return calls


REC = RoutingRecorder()
# Wrap mlx-lm's MoE layer so routing can be recorded and fused.install() can swap in the kernel
_ORIG_SWITCHGLU_CALL = SL.SwitchGLU.__call__


def _recording_call(self, x, indices):
    y = _ORIG_SWITCHGLU_CALL(self, x, indices)
    layer = getattr(self, "_trace_layer", None)
    if REC.enabled and layer is not None:
        if REC.capture_tensors:
            REC.calls.append((layer, indices, x, y))
        else:
            REC.calls.append((layer, indices, None, None))
    return y


SL.SwitchGLU.__call__ = _recording_call


def find_moe_layers(model):
    found = []
    for name, mod in model.named_modules():
        if isinstance(mod, SL.SwitchGLU):
            m = re.search(r"layers\.(\d+)\.", name + ".")
            found.append((int(m.group(1)), mod))
    found.sort(key=lambda t: t[0])
    return [(i, layer_idx, mod) for i, (layer_idx, mod) in enumerate(found)]


def tag_moe_layers(model):
    layers = find_moe_layers(model)
    for moe_idx, _, mod in layers:
        mod._trace_layer = moe_idx
    return layers


def untag(model):
    for _, _, mod in find_moe_layers(model):
        del mod._trace_layer


def moe_facts(model):
    layers = find_moe_layers(model)
    _, _, first = layers[0]
    gp = first.gate_proj
    num_experts = gp.weight.shape[0]

    def proj_bytes(p):
        return p.weight.nbytes + p.scales.nbytes + p.biases.nbytes

    per_layer = []
    for _, layer_idx, mod in layers:
        total = sum(proj_bytes(p) for p in (mod.gate_proj, mod.up_proj, mod.down_proj))
        per_layer.append(total / num_experts)

    return {
        "num_moe_layers": len(layers),
        "decoder_layer_index": [li for _, li, _ in layers],
        "num_experts": int(num_experts),
        "hidden": int(gp.input_dims),
        "intermediate": int(gp.output_dims),
        "bits": int(gp.bits),
        "group_size": int(gp.group_size),
        "proj_bits": {n: int(getattr(first, f"{n}_proj").bits) for n in ("gate", "up", "down")},
        "proj_group": {n: int(getattr(first, f"{n}_proj").group_size) for n in ("gate", "up", "down")},
        "bytes_per_expert": per_layer,
    }


def top_k_of(model):
    return int(model.args.num_experts_per_tok)


def load_pair(target_path, draft_path):
    from mlx_lm import load

    target, tok = load(target_path)
    draft, _ = load(draft_path)
    return target, draft, tok


def encode_prompt(tok, text, chat=True):
    if chat:
        msgs = [{"role": "user", "content": text}]
        return list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False))
    return tok.encode(text)


PROMPTS = [
    "Write a Python function that merges two sorted linked lists, with comments.",
    "Explain how a CPU cache works to a first-year computer science student.",
    "Solve step by step: a train leaves at 3:15 pm going 80 km/h; a second leaves "
    "the same station at 4:00 pm going 110 km/h. When does the second catch up?",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Summarize the causes and main consequences of the French Revolution.",
    "Translate into French and then Spanish: 'The meeting has been moved to Thursday "
    "afternoon because the projector is broken.'",
    "Write a SQL query that returns, for each department, the employee with the "
    "highest salary, handling ties.",
    "What are the trade-offs between TCP and UDP for a multiplayer game?",
    "Write a haiku sequence (five haiku) about winter in Pittsburgh.",
    "Give a recipe for vegetable biryani with quantities for four people.",
    "Implement a thread-safe bounded queue in C++ using a mutex and two condition variables.",
    "Compare the economic policies of Keynesian and monetarist schools in a table.",
    "Explain what a Mixture-of-Experts language model is and why it is cheaper to run.",
    "Write a cover letter opening paragraph for a software engineering internship.",
    "Prove that the square root of 2 is irrational.",
    "List ten everyday uses of the Fourier transform and explain each in one sentence.",
]


def prefill(model, cache, ids, step=512):
    y = mx.array(ids, mx.uint32)
    while y.size > 1:
        n = min(step, y.size - 1)
        model(y[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        y = y[n:]
    return y


def new_cache(model):
    return make_prompt_cache(model)


def trim(cache, n):
    trim_prompt_cache(cache, n)


def sync_time(fn):
    mx.synchronize()
    t0 = time.perf_counter()
    out = fn()
    mx.eval(out)
    mx.synchronize()
    return time.perf_counter() - t0, out


def median_ms(fn, reps, warmup=3):
    for _ in range(warmup):
        sync_time(fn)
    times = [sync_time(fn)[0] for _ in range(reps)]
    return statistics.median(times) * 1e3
