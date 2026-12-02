# Copyright © 2026 Apple Inc.

import collections
import dataclasses
import itertools
from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from mlx_lm.cache.kv.storage import StoredTokens
from mlx_lm.cache.model_cache import ModelCache

__all__ = ["PrefixCache"]

# Stands for no rollback limit when the ranks agree on one.
_NO_ROLLBACK_LIMIT = 2**62


class PrefixCache:
    """Copies of sequences by their tokens, to start a prompt from its longest
    kept prefix. Past ``max_sequences`` or ``max_bytes``, the oldest go first,
    from the earliest kind in ``eviction_order`` that holds at least as many as
    the next. Over ``group`` the ranks agree on sizes and rollback limits, so
    that they keep the same. Use one cache configuration per PrefixCache."""

    def __init__(
        self,
        *,
        max_sequences: int = 10,
        max_bytes: int | None = None,
        eviction_order: Sequence[str] = ("assistant", "user", "system"),
        group: mx.distributed.Group | None = None,
    ):
        if max_sequences < 0:
            raise ValueError(
                f"max_sequences can't be negative, but is {max_sequences}."
            )
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes can't be negative, but is {max_bytes}.")
        self._max_sequences = max_sequences
        self._max_bytes = max_bytes
        self._group = group
        self._trie = TokenTrie()
        self._order = EvictionOrder(eviction_order)
        self._nbytes = 0

    def restore(self, tokens: Sequence[int], *, cache: ModelCache) -> tuple[int, int]:
        """Add a sequence holding the longest kept prefix of ``tokens`` to
        ``cache``, a longer kept sequence's too if ``cache`` rolls back that far;
        return its index and length. Leave out a prompt's last token to forward
        it."""
        if not self or not tokens:
            return cache.allocate_sequence(), 0

        tokens = tuple(tokens)
        limit = _agreed_max_rollback(cache, group=self._group)
        match = self._trie.search(tokens, max_rollback=limit)
        if match is None:
            return cache.allocate_sequence(), 0

        entry, kept, length = match.entry, len(match.tokens), match.length
        if length == kept:
            sequence = cache.add_sequence(
                entry.contents, length=length, longest=entry.longest
            )
            return sequence, length

        # Rolling back freely, the prefix's rows alone make the sequence.
        contents = entry.contents
        if limit is None and all(isinstance(part, StoredTokens) for part in contents):
            prefix = tuple(part.prefix(length) for part in contents)
            return cache.add_sequence(prefix, length=length), length

        sequence = cache.add_sequence(contents, length=kept, longest=entry.longest)
        counts = [0] * cache.num_sequences
        counts[sequence] = kept - length
        cache.rollback(counts)
        return sequence, length

    def keep(
        self,
        tokens: Sequence[int],
        *,
        cache: ModelCache,
        sequence: int,
        kind: str = "assistant",
    ) -> None:
        """Keep a copy of ``sequence``, which holds ``tokens``, as a sequence of
        ``kind``, if it can serve a prompt and fits."""
        tokens = tuple(tokens)
        kinds = self._order.kinds
        if not 0 <= sequence < cache.num_sequences:
            raise ValueError(
                f"The cache holds {cache.num_sequences} sequences, not sequence "
                f"{sequence}."
            )
        if cache.lengths[sequence] != len(tokens):
            raise ValueError(
                f"Sequence {sequence} holds {cache.lengths[sequence]} tokens, not "
                f"{len(tokens)}."
            )
        if kind not in kinds:
            raise ValueError(f"Kinds are {kinds}, not {kind!r}.")
        if not tokens or self._max_sequences == 0:
            return

        contents = cache.read_sequence(sequence)
        nbytes = _agreed_size(contents, group=self._group)
        if self._max_bytes is not None and nbytes > self._max_bytes:
            return

        # Kept again, it keeps the kind that goes later.
        replaced = self._trie.get(tokens)
        if replaced is not None and kinds.index(replaced.kind) > kinds.index(kind):
            kind = replaced.kind
        entry = CacheEntry(
            contents=contents, longest=cache.longest[sequence], nbytes=nbytes, kind=kind
        )

        # What to go back to if the entry is evicted after all.
        order = self._order.copy()
        kept_bytes = self._nbytes

        self._trie.add(tokens, entry)
        superseded = []
        if replaced is not None:
            superseded.append((tokens, replaced))
            self._forget(tokens, replaced)
        self._order.add(tokens, kind=kind)
        self._nbytes += nbytes

        # Rolling back freely, it serves its prefixes: those of kinds that go no
        # later make way before anything is evicted.
        prefixes = self._trie.prefixes(tokens)
        if prefixes and _agreed_max_rollback(cache, group=self._group) is None:
            rank = kinds.index(kind)
            for prefix, prefix_entry in prefixes:
                if kinds.index(prefix_entry.kind) <= rank:
                    superseded.append((prefix, prefix_entry))
                    self._trie.pop(prefix)
                    self._forget(prefix, prefix_entry)

        evicted = self._evict()

        # Evicted after all, it leaves the kept sequences as they were.
        if any(evicted_entry is entry for _, evicted_entry in evicted):
            for removed_tokens, removed_entry in superseded + evicted:
                if removed_entry is not entry:
                    self._trie.add(removed_tokens, removed_entry)
            self._order = order
            self._nbytes = kept_bytes
            return

        # Evaluated, the copies don't hold the cache they came from.
        mx.async_eval(_arrays(contents))

    def __len__(self) -> int:
        return len(self._order)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def _forget(self, tokens: tuple[int, ...], entry: "CacheEntry") -> None:
        self._order.remove(tokens, kind=entry.kind)
        self._nbytes -= entry.nbytes

    def _evict(self) -> list[tuple[tuple[int, ...], "CacheEntry"]]:
        """Evict until within the limits; return what went."""
        evicted = []
        while len(self._order) > self._max_sequences or (
            self._max_bytes is not None and self._nbytes > self._max_bytes
        ):
            tokens = self._order.pop()
            entry = self._trie.pop(tokens)
            self._nbytes -= entry.nbytes
            evicted.append((tokens, entry))
        return evicted


@dataclasses.dataclass(frozen=True)
class CacheEntry:
    """A kept copy: what each storage keeps of the sequence, the longest the
    sequence had been, which bounds its rollbacks, its size and its kind."""

    contents: tuple[Any, ...]
    longest: int
    nbytes: int
    kind: str


class EvictionOrder:
    """The kept token sequences of each kind, oldest first."""

    def __init__(self, kinds: Sequence[str]):
        self._kept: dict[str, collections.OrderedDict[tuple[int, ...], None]] = {
            kind: collections.OrderedDict() for kind in kinds
        }

    def add(self, tokens: tuple[int, ...], *, kind: str) -> None:
        self._kept[kind][tokens] = None

    def remove(self, tokens: tuple[int, ...], *, kind: str) -> None:
        del self._kept[kind][tokens]

    def pop(self) -> tuple[int, ...]:
        """Take out the oldest of the earliest kind that holds at least as many
        as the next, or of the last kind."""
        kinds = list(self._kept.values())
        chosen = kinds[-1]
        for kept, next_kept in itertools.pairwise(kinds):
            if kept and len(kept) >= len(next_kept):
                chosen = kept
                break

        tokens, _ = chosen.popitem(last=False)
        return tokens

    def copy(self) -> "EvictionOrder":
        """The same order, sharing the token tuples, which never change."""
        order = EvictionOrder(())
        order._kept = {kind: kept.copy() for kind, kept in self._kept.items()}
        return order

    def __len__(self) -> int:
        return sum(len(kept) for kept in self._kept.values())

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self._kept)


class TokenTrie:
    """Kept copies by their tokens, a node per token."""

    def __init__(self):
        self._root = TrieNode()

    def get(self, tokens: tuple[int, ...]) -> CacheEntry | None:
        """The copy kept at ``tokens``, if any."""
        node = self._root
        for token in tokens:
            node = node.children.get(token)
            if node is None:
                return None
        return node.entry

    def add(self, tokens: tuple[int, ...], entry: CacheEntry) -> None:
        """Keep ``entry`` at ``tokens``, in place of any kept there."""
        node = self._root
        for token in tokens:
            node = node.children.setdefault(token, TrieNode())
        node.tokens = tokens
        node.entry = entry

    def pop(self, tokens: tuple[int, ...]) -> CacheEntry:
        """Take out the copy at ``tokens``, and the nodes that led only to it."""
        path = [self._root]
        for token in tokens:
            path.append(path[-1].children[token])
        entry = path[-1].entry
        path[-1].tokens = ()
        path[-1].entry = None

        for depth in range(len(tokens), 0, -1):
            node = path[depth]
            if node.entry is not None or node.children:
                break
            del path[depth - 1].children[tokens[depth - 1]]
        return entry

    def prefixes(
        self, tokens: tuple[int, ...]
    ) -> list[tuple[tuple[int, ...], CacheEntry]]:
        """The copies kept at the shorter prefixes of ``tokens``, each with its
        prefix."""
        found = []
        node = self._root
        for token in tokens:
            if node.entry is not None:
                found.append((node.tokens, node.entry))
            node = node.children[token]
        return found

    def search(
        self, tokens: tuple[int, ...], *, max_rollback: int | None
    ) -> "TrieMatch | None":
        """The kept copy that serves the most of ``tokens``: the longest kept
        prefix of them that rolls back far enough, or a longer copy, on the path
        or a branch off it, that rolls back to the tokens it shares within
        ``max_rollback``, any with None."""
        node = self._root
        path = [node]
        match = None
        common = 0
        while True:
            entry = node.entry
            if entry is not None and (
                max_rollback is None or entry.longest - common <= max_rollback
            ):
                match = TrieMatch(tokens=node.tokens, entry=entry, length=common)
            if common == len(tokens) or tokens[common] not in node.children:
                break
            node = node.children[tokens[common]]
            path.append(node)
            common += 1

        # Deepest first; a branch the prompt goes on was searched one deeper.
        served = match.length if match is not None else 0
        if max_rollback is None or max_rollback > 0:
            for depth in range(common, served, -1):
                excluded = path[depth + 1] if depth < common else None
                if excluded is not None and len(path[depth].children) == 1:
                    continue
                longer = _nearest(
                    path[depth],
                    common=depth,
                    max_rollback=max_rollback,
                    exclude=excluded,
                )
                if longer is not None:
                    return longer
        return match


@dataclasses.dataclass
class TrieNode:
    children: dict[int, "TrieNode"] = dataclasses.field(default_factory=dict)
    # With an entry, the tokens that lead here.
    tokens: tuple[int, ...] = ()
    entry: CacheEntry | None = None


@dataclasses.dataclass(frozen=True)
class TrieMatch:
    """A kept copy that serves a prompt: its tokens, the copy, and how many of
    the prompt's tokens it serves."""

    tokens: tuple[int, ...]
    entry: CacheEntry
    length: int


def _agreed_size(
    contents: tuple[Any, ...], *, group: mx.distributed.Group | None
) -> int:
    """The bytes of ``contents``, the most over ``group``: a pipeline rank holds
    only its own layers."""
    nbytes = sum(array.nbytes for array in _arrays(contents))
    if group is None:
        return nbytes

    # On the CPU, so as not to wait for the work queued on the GPU.
    agreed = mx.distributed.all_max(
        mx.array(nbytes, dtype=mx.int64), group=group, stream=mx.cpu
    )
    return agreed.item()


def _agreed_max_rollback(
    cache: ModelCache, *, group: mx.distributed.Group | None
) -> int | None:
    """How far ``cache`` rolls back on the most limited rank of ``group``; None
    for no limit."""
    limit = cache.max_rollback
    if group is None:
        return limit

    offered = _NO_ROLLBACK_LIMIT if limit is None else limit
    # On the CPU, so as not to wait for the work queued on the GPU.
    agreed = mx.distributed.all_min(
        mx.array(offered, dtype=mx.int64), group=group, stream=mx.cpu
    ).item()
    return None if agreed == _NO_ROLLBACK_LIMIT else agreed


def _nearest(
    node: TrieNode,
    *,
    common: int,
    max_rollback: int | None,
    exclude: TrieNode | None = None,
) -> TrieMatch | None:
    """The nearest copy kept below ``node``, ``common`` tokens deep and not under
    ``exclude``, that rolls back to those within ``max_rollback`` tokens, any
    with None."""
    level = [child for child in node.children.values() if child is not exclude]
    depth = 1
    # A copy deeper than the limit rolls back further.
    while level and (max_rollback is None or depth <= max_rollback):
        next_level = []
        for current in level:
            entry = current.entry
            if entry is not None and (
                max_rollback is None or entry.longest - common <= max_rollback
            ):
                return TrieMatch(tokens=current.tokens, entry=entry, length=common)
            next_level.extend(current.children.values())
        level = next_level
        depth += 1
    return None


def _arrays(value: Any) -> list[mx.array]:
    """The arrays in what storages read: in dataclasses, dicts, lists and
    tuples, at any depth."""
    if isinstance(value, mx.array):
        return [value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        parts = [getattr(value, field.name) for field in dataclasses.fields(value)]
    elif isinstance(value, dict):
        parts = list(value.values())
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return []

    return [array for part in parts for array in _arrays(part)]
