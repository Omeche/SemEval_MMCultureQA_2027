"""Rewrite predictions to follow the conventions of the reference answers.

The train answers write counts as digits (918 digit answers vs 2 spelled out) and mostly
start with a capital letter. This script learns those habits from train and applies
them: number words become digits, an answer that matches a train answer up to case or
punctuation takes the most common train spelling, and the first letter follows the
dominant case. On dev it adds 0.002-0.008 F1.

    python normalize_answers.py --stats
    python normalize_answers.py --pred q36img_dev.jsonl --out q36img_dev_norm.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import load_rows


UNITS = {"sifuri": 0, "moja": 1, "mbili": 2, "tatu": 3, "nne": 4, "tano": 5, "sita": 6,
         "saba": 7, "nane": 8, "tisa": 9}
TENS = {"kumi": 10, "ishirini": 20, "thelathini": 30, "arobaini": 40, "hamsini": 50,
        "sitini": 60, "sabini": 70, "themanini": 80, "tisini": 90}
# agreeing forms used for people and animals, e.g. "watu wawili"
AGREE = {"mmoja": 1, "wawili": 2, "watatu": 3, "wanne": 4, "watano": 5}
DIGIT_WORD = {v: k for k, v in {**UNITS, **TENS}.items()}


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def words_to_int(text: str) -> int | None:
    """'tisa' -> 9, 'kumi na mbili' -> 12, 'ishirini na saba' -> 27, 'wawili' -> 2."""
    t = norm(text)
    if t in UNITS:
        return UNITS[t]
    if t in AGREE:
        return AGREE[t]
    if t in TENS:
        return TENS[t]
    m = re.fullmatch(r"(\w+) na (\w+)", t)
    if m and m.group(1) in TENS and (m.group(2) in UNITS or m.group(2) in AGREE):
        return TENS[m.group(1)] + UNITS.get(m.group(2), AGREE.get(m.group(2), 0))
    return None


def int_to_words(n: int) -> str | None:
    if n in DIGIT_WORD:
        return DIGIT_WORD[n]
    tens, unit = divmod(n, 10)
    if 1 <= tens <= 9 and unit and tens * 10 in DIGIT_WORD:
        return f"{DIGIT_WORD[tens * 10]} na {DIGIT_WORD[unit]}"
    return None


def case_of(text: str) -> str | None:
    first = next((c for c in text if c.isalpha()), "")
    if not first or text.isupper():
        return None            # all-caps text read off a sign ("SU") says nothing about style
    return "upper" if first.isupper() else "lower"


def learn(answers: list[str]) -> dict:
    digits = sum(1 for a in answers if re.fullmatch(r"\d+", a.strip()))
    wordnums = sum(1 for a in answers if words_to_int(a) is not None)
    forms: dict[str, Counter] = defaultdict(Counter)
    for a in answers:
        forms[norm(a)][a.strip().rstrip(".")] += 1
    cases = Counter(c for a in answers if (c := case_of(a)))
    return {"numbers": "digits" if digits >= wordnums else "words", "digits": digits,
            "wordnums": wordnums, "forms": {k: v.most_common(1)[0][0] for k, v in forms.items()},
            "case": cases.most_common(1)[0][0] if cases else None, "cases": dict(cases),
            "top": Counter(norm(a) for a in answers).most_common(25)}


def rewrite(pred: str, style: dict) -> tuple[str, str]:
    p = pred.strip().rstrip(".").strip()
    if not p:
        return p, ""
    if style["numbers"] == "digits":
        n = words_to_int(p)
        if n is not None:
            return str(n), "number"
    elif re.fullmatch(r"\d+", p):
        w = int_to_words(int(p))
        if w:
            p2 = w.capitalize() if style["case"] == "upper" else w
            return p2, "number"
    key = norm(p)
    if key in style["forms"] and style["forms"][key] != p:
        return style["forms"][key], "form"
    c = case_of(p)
    if style["case"] and c and c != style["case"]:
        p2 = p[0].upper() + p[1:] if style["case"] == "upper" else p[0].lower() + p[1:]
        return p2, "case"
    return p, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="sw")
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    train = load_rows("qa", args.track, "train")
    style = learn([r["answer"] for r in train if r.get("answer")])
    lens = sorted(len(r["answer"].split()) for r in train if r.get("answer"))
    print(f"train: {len(lens)} answers, median {lens[len(lens) // 2]} words, "
          f"90% <= {lens[int(len(lens) * .9)]} words")
    print(f"numbers as digits {style['digits']} vs words {style['wordnums']} -> {style['numbers']}")
    print(f"first-letter case {style['cases']} -> {style['case']}")
    print("most common answers:", ", ".join(f"{a} ({n})" for a, n in style["top"]))
    if args.stats or not args.pred:
        return

    changed = Counter()
    out = args.out or args.pred.with_name(args.pred.stem + "_norm.jsonl")
    with out.open("w", encoding="utf-8") as fh:
        for line in args.pred.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            new, why = rewrite(r["answer"], style)
            if why:
                changed[why] += 1
                if sum(changed.values()) <= 8:
                    print(f"  {why:6s} {r['answer']!r} -> {new!r}")
            r["answer"] = new or r["answer"]
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out}; changed: {dict(changed) or 'nothing'}")


if __name__ == "__main__":
    main()
