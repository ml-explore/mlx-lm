# Copyright © 2026 MLX-LM Contributors

"""Host metadata for block-sparse prefill."""

from dataclasses import dataclass
from functools import cached_property

import mlx.core as mx
import numpy as np

_MAX_INDEX = np.iinfo(np.int32).max


def _ceildiv(n, d):
    return (n + d - 1) // d


def _size(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 < value <= _MAX_INDEX
    ):
        raise ValueError(f"{name} must be a positive int32 size")
    return int(value)


def _integers(value, name, low, high, dtype=np.int32):
    array = np.asarray(value)
    if array.size and (
        array.dtype.kind not in "iu" or np.any(array < low) or np.any(array > high)
    ):
        raise ValueError(f"{name} must contain integers in [{low}, {high}]")
    array = array.astype(dtype, copy=False)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class BlockMask:
    """CSR rows in (mask batch, mask head, Q tile) order.

    Size-one mask axes broadcast independently of GQA. Logical lengths are
    scalar or per input batch. Tile kinds are 0 for full and 1 for partial.
    Partial tiles have one bit per key lane, in CSR order, packed LSB first.
    """

    q_tokens: int
    kv_tokens: int
    block_q: int
    block_kv: int
    mask_batches: int
    mask_heads: int
    row_offsets: np.ndarray
    kv_tiles: np.ndarray
    tile_kind: np.ndarray
    q_lengths: np.ndarray
    kv_lengths: np.ndarray
    partial_bits: np.ndarray

    def __post_init__(self):
        for name in (
            "q_tokens",
            "kv_tokens",
            "block_q",
            "block_kv",
            "mask_batches",
            "mask_heads",
        ):
            object.__setattr__(self, name, _size(getattr(self, name), name))

        ids = _integers(self.kv_tiles, "kv_tiles", 0, self.kv_tile_count - 1)
        offsets = _integers(self.row_offsets, "row_offsets", 0, ids.size)
        kinds = _integers(self.tile_kind, "tile_kind", 0, 1)
        partial = _integers(self.partial_bits, "partial_bits", 0, 2**32 - 1, np.uint32)
        rows = self.mask_batches * self.mask_heads * self.q_tile_count
        if (
            offsets.shape != (rows + 1,)
            or offsets[0] != 0
            or offsets[-1] != ids.size
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("row_offsets must delimit all CSR rows")
        if ids.ndim != 1 or kinds.shape != ids.shape:
            raise ValueError("kv_tiles and tile_kind must be matching vectors")
        if partial.shape != (np.count_nonzero(kinds), self.block_q, self.words):
            raise ValueError("partial_bits must supply one bit mask per partial tile")
        row_starts = np.zeros(ids.size + 1, dtype=bool)
        row_starts[offsets] = True
        if np.any((ids[1:] <= ids[:-1]) & ~row_starts[1:-1]):
            raise ValueError("kv_tiles must be sorted and unique within each row")

        fields = dict(
            row_offsets=offsets, kv_tiles=ids, tile_kind=kinds, partial_bits=partial
        )
        for name, size in (
            ("q_lengths", self.q_tokens),
            ("kv_lengths", self.kv_tokens),
        ):
            lengths = _integers(getattr(self, name), name, 0, size)
            if lengths.ndim > 1 or lengths.size == 0:
                raise ValueError(f"{name} must be a scalar or a nonempty vector")
            fields[name] = lengths.reshape(-1)
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    @property
    def q_tile_count(self):
        return _ceildiv(self.q_tokens, self.block_q)

    @property
    def kv_tile_count(self):
        return _ceildiv(self.kv_tokens, self.block_kv)

    @property
    def words(self):
        return _ceildiv(self.block_kv, 32)

    @cached_property
    def _partial_index(self):
        return np.where(self.tile_kind, np.cumsum(self.tile_kind) - 1, -1)

    @cached_property
    def _metal_inputs(self):
        return (
            mx.array(self.row_offsets),
            mx.array(self.kv_tiles),
            mx.array(self._partial_index, dtype=mx.int32),
            mx.array(
                self.partial_bits.ravel() if self.partial_bits.size else [0], mx.uint32
            ),
            mx.array(self.q_lengths),
            mx.array(self.kv_lengths),
        )

    def _check_shape(self, batch, heads):
        if self.mask_batches not in (1, batch) or self.mask_heads not in (1, heads):
            raise ValueError("block mask batch and head axes must broadcast to queries")
        if self.q_lengths.size not in (1, batch) or self.kv_lengths.size not in (
            1,
            batch,
        ):
            raise ValueError("logical lengths must broadcast to the input batch")

    def dense(self, batch, heads, *, max_elements=16_777_216):
        """Expand the mask for a bounded reference or boolean SDPA baseline."""
        self._check_shape(batch, heads)
        if batch * heads * self.q_tokens * self.kv_tokens > max_elements:
            raise ValueError("dense attention exceeds max_elements")
        mb = max(self.mask_batches, self.q_lengths.size, self.kv_lengths.size)
        valid = np.zeros(
            (mb, self.mask_heads, self.q_tokens, self.kv_tokens), dtype=bool
        )
        keys = np.arange(self.block_kv)
        for b in range(mb):
            q_length = self.q_lengths[b % self.q_lengths.size]
            kv_length = self.kv_lengths[b % self.kv_lengths.size]
            for h in range(self.mask_heads):
                group = (b % self.mask_batches) * self.mask_heads + h
                for qt in range(_ceildiv(q_length, self.block_q)):
                    q0 = qt * self.block_q
                    q1 = min(q0 + self.block_q, q_length)
                    row = group * self.q_tile_count + qt
                    for i in range(self.row_offsets[row], self.row_offsets[row + 1]):
                        k0 = self.kv_tiles[i] * self.block_kv
                        k1 = min(k0 + self.block_kv, kv_length)
                        if k0 >= k1:
                            continue
                        tile = valid[b, h, q0:q1, k0:k1]
                        if self.tile_kind[i]:
                            words = self.partial_bits[self._partial_index[i], : q1 - q0]
                            cols = keys[: k1 - k0]
                            tile[:] = (words[:, cols // 32] >> (cols % 32)) & 1
                        else:
                            tile[:] = True
        return mx.array(valid)


def _bool_mask(mask, shape, name):
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or not 2 <= arr.ndim <= 4 or arr.shape[-2:] != shape:
        raise ValueError(
            f"{name} must be a boolean [batch, head, {shape[0]}, {shape[1]}] mask"
        )
    return arr.reshape((1,) * (4 - arr.ndim) + arr.shape)


def _batch_array(value, width, name, low, high):
    if value is None:
        return None
    arr = _integers(value, name, low, high, np.int64)
    if not 1 <= arr.ndim <= 2 or arr.shape[-1] != width:
        raise ValueError(f"{name} must have shape [tokens] or [batch, tokens]")
    return arr.reshape(-1, width)


def _broadcast_axis(sizes):
    size = max(sizes)
    if size < 1 or any(n not in (1, size) for n in sizes):
        raise ValueError("mask batch or head axes cannot broadcast")
    return size


def _classify_tiles(
    candidates,
    q,
    keys,
    live_keys,
    q_pos,
    k_pos,
    q_docs,
    k_docs,
    window_size,
    token_mask,
):
    if q_pos is not None:
        q_abs = q_pos[q]
        k_min = np.where(live_keys, k_pos[keys], np.iinfo(np.int64).max).min(axis=1)
        keep = k_min <= q_abs.max()
        if window_size is not None:
            k_max = np.where(live_keys, k_pos[keys], np.iinfo(np.int64).min).max(axis=1)
            keep &= k_max > q_abs.min() - window_size
        candidates, keys, live_keys = candidates[keep], keys[keep], live_keys[keep]

    valid = None
    if q_pos is not None:
        delta = q_pos[q][None, :, None] - k_pos[keys][:, None, :]
        valid = delta >= 0
        if window_size is not None:
            valid &= delta < window_size
    if q_docs is not None:
        same_doc = q_docs[q][None, :, None] == k_docs[keys][:, None, :]
        valid = same_doc if valid is None else valid & same_doc
    if token_mask is not None:
        accepted = token_mask[q[None, :, None], keys[:, None, :]]
        valid = accepted if valid is None else valid & accepted
    if valid is None:
        return candidates, np.zeros(candidates.size, bool), None

    live_keys = live_keys[:, None, :]
    full = (valid | ~live_keys).all(axis=(1, 2))
    present = (valid & live_keys).any(axis=(1, 2))
    return candidates[present], ~full[present], (valid & live_keys)[present & ~full]


def build_block_mask(
    q_tokens,
    kv_tokens,
    *,
    block_q=32,
    block_kv=64,
    tile_mask=None,
    token_mask=None,
    q_lengths=None,
    kv_lengths=None,
    causal=False,
    window_size=None,
    q_positions=None,
    kv_positions=None,
    q_documents=None,
    kv_documents=None,
):
    """Build a mask by intersecting the supplied rules.

    Mask arrays use the last axes for Q and KV, with optional leading batch
    and head axes. Position and document arrays take an optional batch axis.
    A window is causal and includes the current position. Default Q positions
    align the last logical query with the last logical key.
    """
    q_tokens = _size(q_tokens, "q_tokens")
    kv_tokens = _size(kv_tokens, "kv_tokens")
    block_q = _size(block_q, "block_q")
    block_kv = _size(block_kv, "block_kv")
    if window_size is not None:
        window_size = _size(window_size, "window_size")
    q_tiles = _ceildiv(q_tokens, block_q)
    kv_tiles = _ceildiv(kv_tokens, block_kv)
    tile_mask = _bool_mask(tile_mask, (q_tiles, kv_tiles), "tile_mask")
    token_mask = _bool_mask(token_mask, (q_tokens, kv_tokens), "token_mask")
    masks = [m for m in (tile_mask, token_mask) if m is not None]
    q_lengths = _integers(
        q_tokens if q_lengths is None else q_lengths, "q_lengths", 0, q_tokens
    )
    kv_lengths = _integers(
        kv_tokens if kv_lengths is None else kv_lengths, "kv_lengths", 0, kv_tokens
    )
    if q_lengths.ndim > 1 or kv_lengths.ndim > 1:
        raise ValueError("logical lengths must be scalars or vectors")
    q_lengths, kv_lengths = q_lengths.reshape(-1), kv_lengths.reshape(-1)
    q_positions = _batch_array(
        q_positions, q_tokens, "q_positions", -(2**31), _MAX_INDEX
    )
    kv_positions = _batch_array(
        kv_positions, kv_tokens, "kv_positions", -(2**31), _MAX_INDEX
    )
    q_documents = _batch_array(
        q_documents, q_tokens, "q_documents", -(2**31), _MAX_INDEX
    )
    kv_documents = _batch_array(
        kv_documents, kv_tokens, "kv_documents", -(2**31), _MAX_INDEX
    )
    if (q_documents is None) != (kv_documents is None):
        raise ValueError("document IDs require both q_documents and kv_documents")
    if (q_positions is None) != (kv_positions is None):
        raise ValueError("explicit positions require both q_positions and kv_positions")
    arrays = [
        a
        for a in (q_positions, kv_positions, q_documents, kv_documents)
        if a is not None
    ]
    batch = _broadcast_axis(
        [q_lengths.size, kv_lengths.size] + [a.shape[0] for a in masks + arrays]
    )
    heads = _broadcast_axis([1] + [m.shape[1] for m in masks])
    offsets, ids, kinds, partial = [0], [], [], []
    key_lanes = np.arange(block_kv)
    words = _ceildiv(block_kv, 32)
    for b in range(batch):
        ql, kl = int(q_lengths[b % q_lengths.size]), int(
            kv_lengths[b % kv_lengths.size]
        )
        q_pos = k_pos = q_docs = k_docs = None
        if causal or window_size is not None:
            if q_positions is None:
                q_pos = np.arange(q_tokens) + kl - ql
                k_pos = np.arange(kv_tokens)
            else:
                q_pos = q_positions[b % q_positions.shape[0]]
                k_pos = kv_positions[b % kv_positions.shape[0]]
        if q_documents is not None:
            q_docs = q_documents[b % q_documents.shape[0]]
            k_docs = kv_documents[b % kv_documents.shape[0]]

        tiles = np.arange(_ceildiv(kl, block_kv))
        if k_docs is not None and kl:
            doc_min = np.minimum.reduceat(k_docs[:kl], tiles * block_kv)
            doc_max = np.maximum.reduceat(k_docs[:kl], tiles * block_kv)
        for h in range(heads):
            layout = (
                None
                if tile_mask is None
                else tile_mask[b % tile_mask.shape[0], h % tile_mask.shape[1]]
            )
            tokens = (
                None
                if token_mask is None
                else token_mask[b % token_mask.shape[0], h % token_mask.shape[1]]
            )
            for qt in range(q_tiles):
                q0 = qt * block_q
                if q0 >= ql or not tiles.size:
                    offsets.append(offsets[-1])
                    continue
                selected = tiles if layout is None else tiles[layout[qt, : tiles.size]]
                if q_pos is not None and q_positions is None:
                    q1 = min(q0 + block_q, ql) - 1
                    first = (
                        0
                        if window_size is None
                        else max(0, q_pos[q0] - window_size + 1)
                    )
                    start = selected.searchsorted(first // block_kv)
                    stop = selected.searchsorted(q_pos[q1] // block_kv, side="right")
                    selected = selected[start:stop]
                if q_docs is not None:
                    docs = q_docs[q0 : min(q0 + block_q, ql)]
                    overlap = (doc_min[selected] <= docs.max()) & (
                        doc_max[selected] >= docs.min()
                    )
                    selected = selected[overlap]
                if q_pos is None and q_docs is None and tokens is None:
                    is_partial = np.zeros(selected.size, dtype=bool)
                else:
                    q = np.arange(q0, min(q0 + block_q, ql))
                    keys = selected[:, None] * block_kv + key_lanes
                    selected, is_partial, predicates = _classify_tiles(
                        selected,
                        q,
                        np.minimum(keys, kl - 1),
                        keys < kl,
                        q_pos,
                        k_pos,
                        q_docs,
                        k_docs,
                        window_size,
                        tokens,
                    )
                    if predicates is not None and predicates.size:
                        padded = np.zeros((len(predicates), block_q, words * 32), bool)
                        padded[:, : q.size, :block_kv] = predicates
                        packed = np.packbits(padded, axis=-1, bitorder="little")
                        partial.append(packed.view("<u4"))
                ids.append(selected)
                kinds.append(is_partial)
                offsets.append(offsets[-1] + selected.size)

    return BlockMask(
        q_tokens,
        kv_tokens,
        block_q,
        block_kv,
        batch,
        heads,
        offsets,
        np.concatenate(ids) if ids else np.empty(0, np.int32),
        np.concatenate(kinds).astype(np.int32) if kinds else np.empty(0, np.int32),
        q_lengths,
        kv_lengths,
        (
            np.concatenate(partial)
            if partial
            else np.empty((0, block_q, words), np.uint32)
        ),
    )
