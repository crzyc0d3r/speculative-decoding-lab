"""Compare vanilla decoding with speculative decoding (AR vs. block drafter).

Run:  python demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from models import NGramCharLM
from speculative import (
    ARDrafter,
    BlockDrafter,
    autoregressive_decode,
    modeled_speedup,
    speculative_decode,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=400, help="characters to generate")
    parser.add_argument("--k", type=int, default=6, help="draft tokens per round")
    parser.add_argument("--rho", type=float, default=0.1,
                        help="draft pass latency as a fraction of a target pass")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    text = Path(__file__).with_name("corpus.txt").read_text(encoding="utf-8")

    target = NGramCharLM(order=5).fit(text)   # the big, slow model
    draft = NGramCharLM(order=2).fit(text)    # the small, fast model

    prompt = "the model reads the data "
    prompt_ids = target.encode(prompt)
    rng = np.random.default_rng(args.seed)

    print(f"prompt: {prompt!r}")
    print(f"generating {args.tokens} characters, k={args.k}, "
          f"draft/target latency ratio rho={args.rho}\n")

    # ---- baseline -------------------------------------------------------
    seq, base_stats = autoregressive_decode(target, prompt_ids, args.tokens,
                                            np.random.default_rng(args.seed))
    print("=== vanilla autoregressive (target only) ===")
    print(f"target calls : {base_stats['target_calls']}")
    print(f"sample       : {target.decode(seq[-80:])!r}\n")

    # ---- speculative with each drafter ----------------------------------
    for drafter in (ARDrafter(draft), BlockDrafter(draft, sweeps=2)):
        seq, stats = speculative_decode(target, drafter, prompt_ids,
                                        args.tokens, args.k,
                                        np.random.default_rng(args.seed))
        acc = stats["accepted"] / max(stats["proposed"], 1)
        tokens_per_call = args.tokens / stats["target_calls"]
        speedup = modeled_speedup(stats, args.tokens, args.rho)
        print(f"=== speculative decoding with {drafter.name} ===")
        print(f"rounds            : {stats['rounds']}")
        print(f"target calls      : {stats['target_calls']} "
              f"(vs {args.tokens} for vanilla)")
        print(f"draft calls       : {stats['draft_calls']}")
        print(f"acceptance rate   : {acc:.1%}")
        print(f"tokens/target call: {tokens_per_call:.2f}")
        print(f"modeled speedup   : {speedup:.2f}x")
        print(f"sample            : {target.decode(seq[-80:])!r}\n")

    print("Note: verification is lossless -- accepted-or-resampled tokens follow")
    print("the target model's distribution exactly. The drafter only changes speed.")


if __name__ == "__main__":
    main()
