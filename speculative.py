"""Speculative decoding: draft-and-verify token generation.

The loop implemented here follows the standard rejection-sampling scheme
(Leviathan et al., 2023):

1. A cheap drafter proposes ``k`` candidate tokens.
2. The target model scores every candidate position in one "parallel pass"
   (for our toy models we simply charge one target call per round, which is
   the quantity that dominates real inference latency).
3. Each candidate token ``t`` with draft probability ``q(t)`` and target
   probability ``p(t)`` is accepted with probability ``min(1, p(t)/q(t))``.
   On the first rejection the token is resampled from the residual
   distribution ``max(0, p - q)`` and the round ends.
4. If every candidate is accepted, one bonus token is sampled from the
   target for free.

This procedure is *lossless*: the output distribution is exactly the target
model's distribution, no matter how bad the drafter is.

Two drafters are provided:

- ``ARDrafter`` mimics a classic autoregressive draft model: one draft
  forward pass per proposed token (cost grows linearly with ``k``).
- ``BlockDrafter`` mimics a block-diffusion drafter in the spirit of DFlash:
  it fills the whole k-token block with parallel Jacobi-style refinement
  sweeps, so the drafting cost per round is a small constant regardless of
  how many tokens are speculated.
"""

from __future__ import annotations

import numpy as np


def sample(p: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(p), p=p))


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------
def autoregressive_decode(model, prompt_ids, n_tokens: int, rng) -> tuple[list[int], dict]:
    """Vanilla decoding: one target forward pass per generated token."""
    seq = list(prompt_ids)
    for _ in range(n_tokens):
        seq.append(sample(model.probs(seq), rng))
    return seq, {"target_calls": n_tokens, "draft_calls": 0}


# --------------------------------------------------------------------------
# Drafters
# --------------------------------------------------------------------------
class ARDrafter:
    """Proposes tokens one at a time -- one draft call per token."""

    name = "autoregressive drafter"

    def __init__(self, model):
        self.model = model

    def draft(self, seq, k: int, rng):
        ctx = list(seq)
        tokens, dists, calls = [], [], 0
        for _ in range(k):
            q = self.model.probs(ctx)
            t = sample(q, rng)
            tokens.append(t)
            dists.append(q)
            ctx.append(t)
            calls += 1
        return tokens, dists, calls


class BlockDrafter:
    """Proposes a whole block in parallel refinement sweeps.

    Sweep 0 guesses every position from the prompt context alone. Each later
    sweep re-predicts all positions in parallel, conditioning position ``i``
    on the *previous* sweep's tokens at positions ``< i`` (Jacobi iteration).
    One sweep costs a single draft call no matter how large ``k`` is, which
    is the property that makes diffusion-style drafters cheap.
    """

    name = "block (parallel) drafter"

    def __init__(self, model, sweeps: int = 2):
        self.model = model
        self.sweeps = max(1, sweeps)

    def draft(self, seq, k: int, rng):
        p0 = self.model.probs(seq)
        block = [sample(p0, rng) for _ in range(k)]
        dists = [p0] * k
        calls = 1
        for _ in range(self.sweeps - 1):
            prev = list(block)
            new_block, new_dists = [], []
            for i in range(k):
                q = self.model.probs(list(seq) + prev[:i])
                new_dists.append(q)
                new_block.append(sample(q, rng))
            block, dists = new_block, new_dists
            calls += 1
        return block, dists, calls


# --------------------------------------------------------------------------
# Speculative decoding loop
# --------------------------------------------------------------------------
def speculative_decode(target, drafter, prompt_ids, n_tokens: int, k: int, rng):
    """Generate ``n_tokens`` continuation tokens with draft-and-verify."""
    seq = list(prompt_ids)
    start = len(seq)
    stats = {"target_calls": 0, "draft_calls": 0, "proposed": 0, "accepted": 0, "rounds": 0}
    eps = 1e-12

    while len(seq) - start < n_tokens:
        tokens, dists, dcalls = drafter.draft(seq, k, rng)
        stats["draft_calls"] += dcalls
        stats["proposed"] += len(tokens)
        stats["rounds"] += 1
        stats["target_calls"] += 1  # one parallel verification pass per round

        all_accepted = True
        for t, q in zip(tokens, dists):
            p = target.probs(seq)
            if rng.random() < min(1.0, p[t] / max(q[t], eps)):
                seq.append(t)
                stats["accepted"] += 1
            else:
                residual = np.maximum(p - q, 0.0)
                total = residual.sum()
                seq.append(sample(residual / total if total > 0 else p, rng))
                all_accepted = False
                break

        if all_accepted:
            # every draft token survived -> bonus token from the target pass
            seq.append(sample(target.probs(seq), rng))

    return seq[: start + n_tokens], stats


def modeled_speedup(stats: dict, n_tokens: int, draft_latency_ratio: float = 0.1) -> float:
    """Estimate wall-clock speedup vs. vanilla decoding.

    Assumes a target forward pass costs 1.0 time unit and a draft pass costs
    ``draft_latency_ratio`` units. Vanilla decoding needs one target pass per
    token.
    """
    baseline = float(n_tokens)
    spec = stats["target_calls"] * 1.0 + stats["draft_calls"] * draft_latency_ratio
    return baseline / spec
