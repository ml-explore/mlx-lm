"""NumPy model of the distinct-expert kernel's indexing (runs anywhere, no GPU).

Mirrors fused.py's Metal code step by step: the in-threadgroup task table
(distinct experts in order of first appearance, pairs per expert), the
packed-weight unpacking (lowest bits first), group indexing, and the
pair -> row mapping. It does not model timing or simdgroup reduction order.

Used by test_logic.py to check the kernel's logic against MLX's own
gather_qmm on CPU before the Metal code ever runs.
"""

import numpy as np


def task_table(idx):
    """idx: flat int array of length P. Returns [(expert, [pairs])] per slot."""
    P = len(idx)
    first = [all(idx[q] != idx[p] for q in range(p)) for p in range(P)]
    slot_e = {}
    for p in range(P):
        if first[p]:
            slot_e[sum(first[:p])] = int(idx[p])
    table = []
    for s in range(sum(first)):
        e = slot_e[s]
        table.append((e, [q for q in range(P) if idx[q] == e]))
    return table


def unpack_row(words, scales, biases, bits, gs):
    """One packed weight row -> float32 values, as the kernel computes them."""
    per = 32 // bits
    mask = (1 << bits) - 1
    n = len(words) * per
    out = np.empty(n, np.float32)
    for w, q in enumerate(words):
        c0 = w * per
        gi = c0 // gs
        for t in range(per):
            out[c0 + t] = np.float32((int(q) >> (t * bits)) & mask) * np.float32(scales[gi]) + np.float32(biases[gi])
    return out


def unpack_expert(wq, s, b, e, bits, gs):
    return np.stack([unpack_row(wq[e, o], s[e, o], b[e, o], bits, gs) for o in range(wq.shape[1])])


def distinct_switch_glu(x, idx, gate, up, down, cache=None):
    """x [R, H] float32; idx [R, K]; gate/up/down = (wq, s, b, bits, gs) numpy.

    Returns y [R, K, H] float32 and the task table.
    """
    R, H = x.shape
    K = idx.shape[1]
    flat = idx.reshape(-1).astype(np.int64)
    P = R * K
    table = task_table(flat)
    cache = {} if cache is None else cache

    def W(name, proj, e):
        key = (name, e)
        if key not in cache:
            wq, s, b, bits, gs = proj
            cache[key] = unpack_expert(wq, s, b, e, bits, gs)
        return cache[key]

    I = gate[0].shape[1]
    h = np.full((P, I), np.nan, np.float32)
    y = np.full((P, H), np.nan, np.float32)
    for e, pairs in table:
        rows = [p // K for p in pairs]
        Wg, Wu, Wd = W("g", gate, e), W("u", up, e), W("d", down, e)
        g = x[rows] @ Wg.T
        u = x[rows] @ Wu.T
        h[pairs] = (g / (1.0 + np.exp(-g))) * u
        y[pairs] = h[pairs] @ Wd.T
    return y.reshape(R, K, H), table


def distinct_switch_glu_v1(x, idx, gate, up, down, KC=64, NSG=4):
    """NumPy model of v1 (simdgroup-matrix tiles, rows <= 8), mirroring its indexing:
    lane -> (output n = lane // 4, quarter = lane % 4) staging of KC-wide weight chunks,
    A = all 8 (padded) activation rows, expert-grouped h layout hg[slot*8 + i]."""
    R, H = x.shape
    K = idx.shape[1]
    assert R <= 8
    flat = idx.reshape(-1).astype(np.int64)
    P = R * K
    table = task_table(flat)
    xa = np.zeros((8, H), np.float32)
    xa[:R] = x

    def stage(proj, e, o0, kc, IN):
        """8 x KC block of dequantized weights, filled the way the 32 lanes fill it."""
        wq, s, b, bits, gs = proj
        per, vpl = 32 // bits, KC // 4
        wpl, mask = vpl // per, (1 << bits) - 1
        Bs = np.full((8, KC), np.nan, np.float32)
        for lane in range(32):
            n, part = lane >> 2, lane & 3
            c0 = kc + part * vpl
            gi = c0 // gs
            sv, bv = np.float32(s[e, o0 + n, gi]), np.float32(b[e, o0 + n, gi])
            for wi in range(wpl):
                q = int(wq[e, o0 + n, c0 // per + wi])
                for t in range(per):
                    Bs[n, part * vpl + wi * per + t] = np.float32((q >> (t * bits)) & mask) * sv + bv
        assert not np.isnan(Bs).any(), "staging left holes"
        return Bs

    def tiles(proj, e, A, IN, OUT):
        C = np.zeros((8, OUT), np.float32)
        for o0 in range(0, OUT, 8):
            acc = np.zeros((8, 8), np.float32)
            for kc in range(0, IN, KC):
                Bs = stage(proj, e, o0, kc, IN)
                acc += A[:, kc:kc + KC] @ Bs.T      # 8 rows x 8 outputs
            C[:, o0:o0 + 8] = acc
        return C

    I = gate[0].shape[1]
    slots = min(P, gate[0].shape[0])
    hg = np.full((slots * 8, I), np.nan, np.float32)
    y = np.full((P, H), np.nan, np.float32)
    for slot, (e, pairs) in enumerate(table):
        Cg = tiles(gate, e, xa, H, I)
        Cu = tiles(up, e, xa, H, I)
        for i, p in enumerate(pairs):        # keep only rows routed to e
            r = p // K
            hg[slot * 8 + i] = (Cg[r] / (1.0 + np.exp(-Cg[r]))) * Cu[r]
        ha = np.nan_to_num(hg[slot * 8: slot * 8 + 8])   # unrouted rows are don't-care
        Cd = tiles(down, e, ha, I, H)
        for i, p in enumerate(pairs):
            y[p] = Cd[i]
    return y.reshape(R, K, H), table


def _mlx_lane_coords(lane):
    """(row, col) of a lane's two elements in an 8x8 simdgroup matrix, per MLX's mma.h.
    The kernel measures this at run time; any layout that covers all 64 elements works."""
    qid = lane // 4
    fm = (qid & 4) + ((lane // 2) % 4)
    fn = (qid & 2) * 2 + (lane % 2) * 2
    return [(fm, fn), (fm, fn + 1)]


def perm64(a):
    r, D = a.shape
    return a.reshape(r, D // 64, 8, 8).swapaxes(2, 3).reshape(r, D)


def distinct_switch_glu_v2(x, idx, gate, up, down):
    """NumPy model of v2: permuted 64-column blocks, lanes filling their own B elements
    from whole packed words, h written in permuted order."""
    R, H = x.shape
    K = idx.shape[1]
    assert R <= 8
    flat = idx.reshape(-1).astype(np.int64)
    P = R * K
    table = task_table(flat)
    xa = np.zeros((8, H), np.float32)
    xa[:R] = x
    xa = perm64(xa)
    coords = [c for lane in range(32) for c in _mlx_lane_coords(lane)]
    assert sorted(coords) == [(r, c) for r in range(8) for c in range(8)], "lane layout must cover 8x8"

    def tiles(proj, e, A, IN, OUT):
        wq, s, b, bits, gs = proj
        per, mask = 32 // bits, (1 << bits) - 1
        C = np.zeros((8, OUT), np.float32)
        for o0 in range(0, OUT, 8):
            acc = np.zeros((8, 8), np.float32)
            for kc in range(0, IN, 64):
                for t in range(8):
                    B = np.full((8, 8), np.nan, np.float32)
                    for lane in range(32):
                        for (k, n) in _mlx_lane_coords(lane):
                            c0 = kc + 8 * k
                            q = int(wq[e, o0 + n, c0 // per + t // per])
                            v = np.float32((q >> ((t % per) * bits)) & mask)
                            B[k, n] = v * np.float32(s[e, o0 + n, c0 // gs]) + np.float32(b[e, o0 + n, c0 // gs])
                    assert not np.isnan(B).any()
                    acc += A[:, kc + t * 8: kc + t * 8 + 8] @ B
            C[:, o0:o0 + 8] = acc
        return C

    I = gate[0].shape[1]
    slots = min(P, gate[0].shape[0])
    hg = np.full((slots * 8, I), np.nan, np.float32)
    y = np.full((P, H), np.nan, np.float32)
    op = np.array([(o & ~63) + (o & 7) * 8 + ((o & 63) >> 3) for o in range(I)])
    for slot, (e, pairs) in enumerate(table):
        Cg, Cu = tiles(gate, e, xa, H, I), tiles(up, e, xa, H, I)
        for i, p in enumerate(pairs):
            r = p // K
            hg[slot * 8 + i, op] = (Cg[r] / (1.0 + np.exp(-Cg[r]))) * Cu[r]
        Cd = tiles(down, e, np.nan_to_num(hg[slot * 8: slot * 8 + 8]), I, H)
        for i, p in enumerate(pairs):
            y[p] = Cd[i]
    return y.reshape(R, K, H), table
