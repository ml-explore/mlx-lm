"""Bienenelfe-Mini (`bienenelfe1`) — native MLX port for mlx-lm.

Forward pass follows the reference implementation from
``aleph-alpha-inference`` (Apache-2.0): sandwich norms, hybrid
sliding-window/full attention (RoPE only on sliding-window layers), and
sigmoid-logit-add MoE routing with an expert bias applied *before* top-k.
"""

import mlx.core as mx


def sigmoid_logit_add_select(
    gates: mx.array,
    e_score_correction_bias: mx.array,
    top_k: int,
    renormalize: bool = False,
):
    """Bienenelfe-specific ``sigmoid_logit_add`` router score function.

    Expert selection uses ``logits + bias`` (bias pre-top-k); the returned
    weights are ``sigmoid(logits)`` of the selected experts taken from the
    *unbiased* logits, without renormalization (Mini: ``norm_topk_prob=false``).
    Ties resolve to the lowest expert index, matching the reference's
    ``torch.topk`` behaviour.

    Args:
        gates: ``[T, E]`` float32 router logits.
        e_score_correction_bias: ``[E]`` float32 expert bias.
        top_k: number of experts to select per token.
        renormalize: kept for API parity; Mini never renormalizes.

    Returns:
        ``(ids, weights)`` with ``ids`` int32 ``[T, top_k]`` and ``weights``
        float32 ``[T, top_k]``.
    """
    scores = (gates + e_score_correction_bias).astype(mx.float32)
    expert_range = mx.arange(scores.shape[-1])
    ids = []
    for _ in range(top_k):
        idx = mx.argmax(scores, axis=-1)  # ties -> lowest index
        ids.append(idx)
        scores = mx.where(
            expert_range[None, :] == idx[:, None], -mx.inf, scores
        )
    ids = mx.stack(ids, axis=-1).astype(mx.int32)
    weights = mx.sigmoid(
        mx.take_along_axis(gates.astype(mx.float32), ids, axis=-1)
    )
    if renormalize:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return ids, weights