import numpy as np


def task_table(idx):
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
