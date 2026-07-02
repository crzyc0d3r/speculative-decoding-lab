"""Tiny character-level n-gram language models.

These stand in for the "target" (large, slow) and "draft" (small, fast)
models used in speculative decoding. A higher-order model plays the target,
a lower-order model plays the drafter. Both expose a single method,
``probs(seq_ids)``, that returns a full next-token distribution -- which is
all the speculative decoding algorithm needs.
"""

from __future__ import annotations

import numpy as np


class NGramCharLM:
    """Backoff character n-gram model with additive smoothing.

    ``order`` is the maximum context length in characters. When a context has
    never been seen, the model backs off to progressively shorter contexts,
    ending at the unigram distribution.
    """

    def __init__(self, order: int, alpha: float = 0.05):
        self.order = order
        self.alpha = alpha
        self.vocab: list[str] = []
        self.stoi: dict[str, int] = {}
        self._counts: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, text: str) -> "NGramCharLM":
        self.vocab = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        ids = np.array([self.stoi[c] for c in text], dtype=np.int64)
        vocab_size = len(self.vocab)

        self._counts = {}
        for n in range(self.order + 1):  # context lengths 0..order
            for i in range(n, len(ids)):
                key = (n, tuple(ids[i - n : i]))
                arr = self._counts.get(key)
                if arr is None:
                    arr = np.zeros(vocab_size, dtype=np.float64)
                    self._counts[key] = arr
                arr[ids[i]] += 1.0
        return self

    # ---------------------------------------------------------------- probs
    def probs(self, seq_ids) -> np.ndarray:
        """Next-token distribution given a sequence of token ids."""
        max_n = min(self.order, len(seq_ids))
        for n in range(max_n, -1, -1):
            ctx = tuple(seq_ids[len(seq_ids) - n :]) if n > 0 else ()
            arr = self._counts.get((n, ctx))
            if arr is not None and arr.sum() > 0:
                p = arr + self.alpha
                return p / p.sum()
        vocab_size = len(self.vocab)
        return np.full(vocab_size, 1.0 / vocab_size)

    # -------------------------------------------------------------- helpers
    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)
