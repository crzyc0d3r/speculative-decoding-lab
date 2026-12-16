# Comparing sequential and parallel speculative decoding

Compare an autoregressive drafter with a parallel block drafter inspired
by [DFlash](https://github.com/z-lab/dflash). The lab models how proposal
cost and acceptance rate affect speculative decoding speed.

## What it does

LLM inference is bottlenecked by generating one token per (expensive) forward
pass. Speculative decoding attacks this by letting a small **draft model**
propose several tokens, which the large **target model** then verifies in a
single parallel pass:

- For a token $`t`$ proposed by the draft distribution $`q`$, the acceptance
  probability is $`\min(1,p(t)/q(t))`$, where $`p`$ is the target distribution.
- At the first rejection, draw a replacement from the normalized positive
  residual, proportional to $`\max(0,p-q)`$, then begin a new round.
- This correction preserves the target distribution. Draft quality affects
  how much work the decoder saves.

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

![Comparing sequential and parallel speculative decoding · Architecture and data flow](docs/architecture.svg)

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
