# speculative-decoding-lab

A minimal, dependency-light lab for understanding **speculative decoding** — the
draft-and-verify trick behind most modern LLM inference speedups — and why
**block (parallel) drafters** in the style of
[DFlash](https://github.com/z-lab/dflash) beat classic autoregressive drafters.

## What it does

LLM inference is bottlenecked by generating one token per (expensive) forward
pass. Speculative decoding attacks this by letting a small **draft model**
propose several tokens, which the large **target model** then verifies in a
single parallel pass:

- Each proposed token `t` is accepted with probability `min(1, p(t)/q(t))`,
  where `p` is the target's distribution and `q` the drafter's.
- On the first rejection, the token is resampled from `max(0, p − q)` and the
  round restarts from there.
- This is provably **lossless**: outputs follow the target's distribution
  exactly, regardless of drafter quality.

The catch: classic drafters are themselves autoregressive, so drafting `k`
tokens costs `k` draft passes — which caps end-to-end speedups. DFlash
replaces the drafter with a lightweight **block diffusion model** that fills
the whole k-token block in a constant number of parallel refinement sweeps,
so the drafting cost stays flat as `k` grows.

This repo implements both regimes with tiny character-level n-gram models
(order-5 "target" vs. order-2 "draft"), runs the exact accept/resample loop,
and reports acceptance rate, target calls saved, and a modeled wall-clock
speedup under a configurable draft/target latency ratio.

## Code map

| File | Responsibility |
| --- | --- |
| `models.py` | `NGramCharLM`: backoff character n-gram LM exposing `probs(seq)` — stand-ins for target and draft models |
| `speculative.py` | The core algorithm: `speculative_decode` (accept/resample verification loop), `ARDrafter` (one draft call per token), `BlockDrafter` (Jacobi-style parallel sweeps, constant cost per block), vanilla baseline, and the latency model |
| `demo.py` | CLI experiment: trains both models on the corpus, runs vanilla vs. speculative with each drafter, prints stats side by side |
| `corpus.txt` | Small training text for the toy models |
| `requirements.txt` | numpy only |

## Architecture

```mermaid
flowchart LR
    P[Prompt] --> D{Drafter}
    D -->|"AR: k passes"| B[k draft tokens + q distributions]
    D -->|"Block: ~2 parallel sweeps"| B
    B --> V["Target verification pass<br/>accept t with min(1, p/q)"]
    V -->|accepted prefix| S[Committed tokens]
    V -->|first rejection| R["Resample from max(0, p − q)"]
    R --> S
    V -->|all accepted| X[Bonus token from target]
    X --> S
    S -->|loop until n tokens| D
```

## Run it

```bash
pip install -r requirements.txt
python demo.py                 # defaults: 400 chars, k=6, rho=0.1
python demo.py --k 10 --rho 0.05
```

Typical output shows the block drafter matching the AR drafter's acceptance
rate while spending a fraction of the draft calls — which is exactly the
argument for diffusion-based drafting.

## Upstream projects

- [DFlash — Block Diffusion for Flash Speculative Decoding](https://github.com/z-lab/dflash)
  (paper: [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), with ready-made
  draft models on Hugging Face and integrations for vLLM, SGLang, and
  Transformers.
- Speculative decoding: Leviathan et al., *Fast Inference from Transformers
  via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)).
