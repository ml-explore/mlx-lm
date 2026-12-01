# Copyright © 2026 Apple Inc.

import collections
import dataclasses
import itertools
from typing import Any, Sequence

import mlx.core as mx

from mlx_lm.cache.model_cache import ModelCache

__all__ = ["PrefixCache"]


class PrefixCache:
    """Copies of sequences, by their tokens, to start a prompt from its longest
    kept prefix. Past ``max_sequences`` or ``max_bytes``, the oldest go first,
    from the earliest kind in ``eviction_order`` that holds at least as many as
    the next. A copy counts at its largest size over ``group``, so that every
    rank evicts the same."""

    def __init__(
        self,
        *,
        max_sequences: int = 10,
        max_bytes: int | None = None,
        eviction_order: Sequence[str] = ("assistant", "user", "system"),
        group: mx.distributed.Group | None = None,
    ):
        self._max_sequences = max_sequences
        self._max_bytes = max_bytes
        self._group = group
        self._trie = TokenTrie()
        self._order = EvictionOrder(eviction_order)
        self._nbytes = 0

    def restore(self, tokens: Sequence[int], *, cache: ModelCache) -> tuple[int, int]:
        """Add a sequence holding the longest kept prefix of ``tokens`` to
        ``cache``; return its index and the prefix's length. A longer kept
        sequence serves too, rolled back, if the cache can roll it back that
        far. Leave out a prompt's last token to have one to forward."""
        tokens = tuple(tokens)
        match = self._trie.search(tokens)
        kept, length = match.prefix, len(match.prefix)
        if match.longer is not None:
            longest = self._trie[match.longer].longest
            limit = cache.max_rollback
            if limit is None or longest - match.common <= limit:
                kept, length = match.longer, match.common
        if length == 0:
            return cache.allocate_sequence(), 0

        entry = self._trie[kept]
        sequence = cache.add_sequence(
            entry.contents, length=len(kept), longest=entry.longest
        )
        if length < len(kept):
            counts = [0] * cache.num_sequences
            counts[sequence] = len(kept) - length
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
        ``kind``."""
        tokens = tuple(tokens)
        if cache.lengths[sequence] != len(tokens):
            raise ValueError(
                f"Sequence {sequence} holds {cache.lengths[sequence]} tokens, not "
                f"{len(tokens)}."
            )
        if kind not in self._order.kinds:
            raise ValueError(f"Kinds are {self._order.kinds}, not {kind!r}.")

        contents = cache.read_sequence(sequence)
        entry = CacheEntry(
            contents=contents,
            longest=cache.longest[sequence],
            nbytes=self._agreed_size(contents),
            kind=kind,
        )
        replaced = self._trie.add(tokens, entry)
        if replaced is not None:
            self._forget(tokens, replaced)
        self._order.add(tokens, kind=kind)
        self._nbytes += entry.nbytes

        # A sequence the cache rolls back freely serves all its prefixes.
        if cache.max_rollback is None:
            for prefix, prefix_entry in self._trie.pop_prefixes(tokens):
                self._forget(prefix, prefix_entry)
        self._evict()

        # Evaluated, the copies don't hold the cache they came from.
        mx.async_eval(_arrays(contents))

    def __len__(self) -> int:
        return len(self._order)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def _agreed_size(self, contents: tuple[Any, ...]) -> int:
        """The bytes of ``contents``, the largest over the group: a pipeline rank
        holds only its own layers."""
        nbytes = sum(array.nbytes for array in _arrays(contents))
        if self._group is None:
            return nbytes

        # On the CPU, so as not to wait for the work queued on the GPU.
        agreed = mx.distributed.all_max(
            mx.array(nbytes, dtype=mx.int64), group=self._group, stream=mx.cpu
        )
        return agreed.item()

    def _forget(self, tokens: tuple[int, ...], entry: "CacheEntry") -> None:
        self._order.remove(tokens, kind=entry.kind)
        self._nbytes -= entry.nbytes

    def _evict(self) -> None:
        while len(self._order) > self._max_sequences or (
            self._max_bytes is not None and self._nbytes > self._max_bytes
        ):
            tokens = self._order.pop()
            self._nbytes -= self._trie.pop(tokens).nbytes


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

    def __len__(self) -> int:
        return sum(len(kept) for kept in self._kept.values())

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self._kept)


class TokenTrie:
    """Values kept by token sequences, a node per token."""

    def __init__(self):
        self._root = TrieNode()

    def __getitem__(self, tokens: tuple[int, ...]) -> Any:
        node = self._root
        for token in tokens:
            node = node.children[token]
        return node.value

    def add(self, tokens: tuple[int, ...], value: Any) -> Any | None:
        """Keep ``value`` at ``tokens``; return the value it replaces, if any."""
        node = self._root
        for token in tokens:
            node = node.children.setdefault(token, TrieNode())

        replaced = node.value
        node.value = value
        return replaced

    def pop(self, tokens: tuple[int, ...]) -> Any:
        """Take out the value at ``tokens``, and the nodes that led only to it."""
        path = [self._root]
        for token in tokens:
            path.append(path[-1].children[token])
        value = path[-1].value
        path[-1].value = None

        for depth in range(len(tokens), 0, -1):
            node = path[depth]
            if node.value is not None or node.children:
                break
            del path[depth - 1].children[tokens[depth - 1]]
        return value

    def pop_prefixes(
        self, tokens: tuple[int, ...]
    ) -> list[tuple[tuple[int, ...], Any]]:
        """Take out the values at the shorter prefixes of ``tokens``, each with
        its prefix."""
        popped = []
        node = self._root
        for depth, token in enumerate(tokens):
            if node.value is not None:
                popped.append((tokens[:depth], node.value))
                node.value = None
            node = node.children[token]
        return popped

    def search(self, tokens: tuple[int, ...]) -> "TrieMatch":
        """How ``tokens`` meet the kept sequences."""
        node = self._root
        prefix = 0
        common = 0
        while True:
            if node.value is not None:
                prefix = common
            if common == len(tokens) or tokens[common] not in node.children:
                break
            node = node.children[tokens[common]]
            common += 1

        longer = None
        if common > prefix:
            longer = tokens[:common] + _shortest_extension(node)
        return TrieMatch(prefix=tokens[:prefix], common=common, longer=longer)


@dataclasses.dataclass
class TrieNode:
    children: dict[int, "TrieNode"] = dataclasses.field(default_factory=dict)
    value: Any = None


@dataclasses.dataclass(frozen=True)
class TrieMatch:
    """The longest kept prefix of the tokens, how many of them the trie holds,
    and the shortest kept sequence through those, if it goes past the prefix."""

    prefix: tuple[int, ...]
    common: int
    longer: tuple[int, ...] | None


def _shortest_extension(node: TrieNode) -> tuple[int, ...]:
    """The fewest tokens from ``node`` to a kept value."""
    queue = collections.deque([(node, ())])
    while queue:
        current, extension = queue.popleft()
        if current.value is not None:
            return extension
        for token, child in current.children.items():
            queue.append((child, extension + (token,)))
    raise ValueError("A node that leads to no value.")


def _arrays(value: Any) -> list[mx.array]:
    """The arrays in what storages read: in dataclasses, dicts, lists and
    tuples, at any depth."""
    if isinstance(value, mx.array):
        return [value]
    if dataclasses.is_dataclass(value):
        parts = [getattr(value, field.name) for field in dataclasses.fields(value)]
    elif isinstance(value, dict):
        parts = list(value.values())
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return []

    return [array for part in parts for array in _arrays(part)]
