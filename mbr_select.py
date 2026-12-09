"""Pick one answer per item from several runs (minimum Bayes risk selection).

For each item, every distinct candidate is scored by its weighted average BERTScore-F1
against all the other candidates, using the task's own metric settings (mmBERT-base,
layer 17, no idf, no rescaling). The candidate the others agree with most wins.

    python mbr_select.py --inputs g1.cands.jsonl g2.cands.jsonl p_12b.cands.jsonl \
                         --weights 3 1 2 --out p_mbr.jsonl

Inputs may be candidate files ({"id", "cands"}) or plain predictions ({"id", "answer"}).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import read_jsonl


def norm(text):
    return " ".join(text.lower().strip().rstrip(".").split())


def candidates(path):
    return {r["id"]: r["cands"] if "cands" in r else [r["answer"]] for r in read_jsonl(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--weights", nargs="+", type=float, help="one vote weight per input (default 1)")
    p.add_argument("--track", default="sw")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    weights = args.weights or [1.0] * len(args.inputs)
    if len(weights) != len(args.inputs):
        raise SystemExit("give one weight per input")

    sources = [candidates(f) for f in args.inputs]
    ids = list(dict.fromkeys(i for s in sources for i in s))

    # Distinct candidates per item (by normalised text) with their summed vote weight.
    pools = {}
    for item in ids:
        votes, spelling = defaultdict(float), {}
        for src, w in zip(sources, weights):
            for c in src.get(item, []):
                if c.strip():
                    key = norm(c)
                    spelling.setdefault(key, c.strip())
                    votes[key] += w
        pools[item] = [(spelling[k], v) for k, v in votes.items()]

    # BERTScore-F1 is symmetric, so each unordered pair is scored once.
    pairs = [(item, a, b) for item, pool in pools.items()
             for a in range(len(pool)) for b in range(a + 1, len(pool))]
    print(f"{len(ids)} items, {sum(len(v) for v in pools.values())} distinct candidates, "
          f"{len(pairs)} pairs to score")
    f1 = {}
    if pairs:
        from bert_score import BERTScorer
        scorer = BERTScorer(model_type="jhu-clsp/mmBERT-base", num_layers=17, idf=False,
                            rescale_with_baseline=False, batch_size=args.batch_size)
        _, _, F = scorer.score([pools[i][a][0] for i, a, _ in pairs],
                               [pools[i][b][0] for i, _, b in pairs])
        f1 = {key: float(x) for key, x in zip(pairs, F)}

    def sim(item, a, b):
        return 1.0 if a == b else f1[(item, min(a, b), max(a, b))]

    changed = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for item in ids:
            pool = pools[item]
            best = ""
            if pool:
                score = [sum(w * sim(item, a, b) for b, (_, w) in enumerate(pool)) for a in range(len(pool))]
                best = pool[max(range(len(pool)), key=lambda a: (score[a], -a))][0]
            first = next((s[item][0] for s in sources if s.get(item)), "")
            changed += norm(best) != norm(first)
            fh.write(json.dumps({"id": item, "answer": best, "lang": args.track}, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}; {changed}/{len(ids)} answers differ from the first input")


if __name__ == "__main__":
    main()
