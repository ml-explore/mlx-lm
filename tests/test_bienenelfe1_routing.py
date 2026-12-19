# Copyright © 2026 Apple Inc.
import mlx.core as mx
import numpy as np
import pytest

from mlx_lm.models.bienenelfe1 import sigmoid_logit_add_select


def ref_routing(logits: np.ndarray, bias: np.ndarray, top_k: int):
    T, E = logits.shape
    scores = logits + bias
    ids = np.zeros((T, top_k), dtype=np.int32)
    for k in range(top_k):
        idx = np.argmax(scores, axis=-1)
        ids[:, k] = idx
        scores = scores.copy()
        scores[np.arange(T), idx] = -np.inf
    w = 1.0 / (1.0 + np.exp(-np.take_along_axis(logits, ids, axis=-1)))
    return ids, w


@pytest.mark.parametrize("T,E,top_k", [(1, 384, 6), (17, 384, 6), (256, 64, 4)])
def test_routing_matches_reference_random(T, E, top_k):
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((T, E)).astype(np.float32) * 4
    bias = rng.standard_normal(E).astype(np.float32) * 5
    ids_ref, w_ref = ref_routing(logits, bias, top_k)
    ids, w = sigmoid_logit_add_select(mx.array(logits), mx.array(bias), top_k)
    mx.eval(ids, w)  # mx.eval returns None; this forces evaluation
    np.testing.assert_array_equal(np.asarray(ids), ids_ref)
    np.testing.assert_allclose(np.asarray(w), w_ref, rtol=1e-6, atol=1e-6)


def test_routing_tie_break_lowest_index():
    # Alle Logits gleich -> Auswahl muss 0..top_k-1 sein (kleinster Index zuerst)
    logits = np.zeros((3, 16), dtype=np.float32)
    bias = np.zeros(16, dtype=np.float32)
    ids, w = sigmoid_logit_add_select(mx.array(logits), mx.array(bias), 4)
    np.testing.assert_array_equal(np.asarray(ids), np.arange(4)[None, :].repeat(3, 0))
    np.testing.assert_allclose(np.asarray(w), 0.5, rtol=1e-6)


def test_routing_bias_only_affects_selection_not_weights():
    # Bias verschiebt nur die Auswahl; Gewichte = sigmoid(unbiasige Logits)
    logits = np.zeros((1, 8), dtype=np.float32)
    logits[0, 5] = 2.0  # Expert 5 hat hohes unbiaisiertes Logit
    bias = np.zeros(8, dtype=np.float32)
    bias[:3] = 10.0  # Bias hebt Experts 0-2 in der Auswahl über 5
    ids, w = sigmoid_logit_add_select(mx.array(logits), mx.array(bias), 3)
    ids_np = np.asarray(ids)[0]
    assert set(ids_np.tolist()) == {0, 1, 2}
    # Gewichte der gewählten (Logit 0) = 0.5; Expert 5 NICHT gewählt trotz Logit 2
    np.testing.assert_allclose(np.asarray(w)[0], 0.5, rtol=1e-6)


def test_routing_nonfinite_inputs_stay_finite_and_deterministic():
    # Review-Befund: NaN/±inf in den Router-Logits dürfen keine NaN-Gewichte
    # erzeugen und NaN darf bei der Auswahl nicht gewinnen.
    gates = np.array(
        [[np.nan, 1.0, 2.0, -np.inf, 3.0, 0.5, -1.0, np.inf]], dtype=np.float32
    )
    bias = np.zeros(8, dtype=np.float32)
    ids, w = sigmoid_logit_add_select(mx.array(gates), mx.array(bias), 2)
    mx.eval(ids, w)
    ids_np = np.asarray(ids)[0]
    assert bool(mx.all(mx.isfinite(w)).item()), f"NaN-Gewichte: {np.asarray(w)}"
    assert ids_np.min() >= 0 and ids_np.max() < 8
    assert len(set(ids_np.tolist())) == 2
    # +inf-Expert (7) muss gewählt werden; NaN-Position (0) darf es nicht sein
    assert 7 in ids_np.tolist()
    assert 0 not in ids_np.tolist()


def test_routing_all_nan_row_is_deterministic():
    # Komplett NaN-Zeile -> deterministischer Fallback (niedrigste Indizes),
    # Gewichte sigmoid(0)=0.5 statt NaN.
    gates = mx.full((1, 8), float("nan"), dtype=mx.float32)
    bias = mx.zeros((8,), dtype=mx.float32)
    ids, w = sigmoid_logit_add_select(gates, bias, 2)
    mx.eval(ids, w)
    np.testing.assert_array_equal(np.asarray(ids), [[0, 1]])
    np.testing.assert_allclose(np.asarray(w), 0.5, rtol=1e-6)
