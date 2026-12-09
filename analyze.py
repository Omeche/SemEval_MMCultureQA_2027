"""Break dev results down by question type.

Scores every item with the task's metric settings (BERTScore-F1, mmBERT-base layer 17,
no idf, no rescaling) plus a strict exact match, groups the questions into rough types
by Swahili keywords, and writes a table and a figure.

    python analyze.py --task qa --pred "Gemma-3-12B=p_12b_knn.jsonl" "Gemma 4 31B=qa_dev_norm.jsonl"

Only ids present in every prediction file are compared, so a 100-item run and a
1,000-item run are compared on their 100 shared items. Outputs go to results/ and figures/.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from common import load_rows, read_jsonl

# Checked in this order; the first match wins.
TYPES = [
    ("counting", r"\bngapi\b|wangapi|vingapi|mangapi|zingapi|ingapi|idadi|jumla"),
    ("reading text", r"\bneno\b|maneno|herufi|imeandikwa|iliyoandikwa|lililoandikwa|zilizoandikwa|"
                     r"maandishi|nambari|namba"),
    ("colour", r"\brangi\b"),
    ("left / right", r"kulia|kushoto"),
    ("shape", r"\bumbo\b"),
    ("material", r"nyenzo|imetengenezwa|kimetengenezwa|zimetengenezwa|limetengenezwa"),
]
COLOURS = ["#b3b3b3", "#7fae86", "#1f5a33"]  # grey, light green, dark green: no blue or orange


def qtype(question):
    q = question.lower()
    for name, pattern in TYPES:
        if re.search(pattern, q):
            return name
    return "other"


def norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", nargs="+", required=True, help='"Label=path.jsonl" (up to 3 for the figure)')
    p.add_argument("--task", default="qa", choices=["qa", "sqa"])
    p.add_argument("--track", default="sw")
    p.add_argument("--name", default=None, help="file name stem for the outputs")
    args = p.parse_args()

    systems = []
    for spec in args.pred:
        label, path = spec.split("=", 1)
        systems.append((label, {r["id"]: r["answer"] for r in read_jsonl(path)}))

    gold = {r["id"]: r for r in load_rows(args.task, args.track, "dev")}
    # Task 1 rows carry no written question; take it from the qa config for typing.
    questions = {r["id"]: r["question"] for r in load_rows("qa", args.track, "dev")}
    ids = [i for i in gold if all(i in preds for _, preds in systems) and i in questions]
    print(f"{len(ids)} items shared by all {len(systems)} systems")

    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="jhu-clsp/mmBERT-base", num_layers=17, idf=False,
                        rescale_with_baseline=False, batch_size=128)
    types = {i: qtype(questions[i]) for i in ids}
    per = {}  # (label, id) -> (f1, exact)
    for label, preds in systems:
        hyps = [preds[i] for i in ids]
        refs = [gold[i]["answer"] for i in ids]
        _, _, F = scorer.score([h if h.strip() else "-" for h in hyps], refs)
        for i, h, r, f in zip(ids, hyps, refs, F):
            per[(label, i)] = (float(f) if h.strip() else 0.0, float(norm(h) == norm(r)))

    order = [name for name, _ in TYPES] + ["other"]
    counts = defaultdict(int)
    for i in ids:
        counts[types[i]] += 1
    rows = []
    for t in order + ["all"]:
        members = ids if t == "all" else [i for i in ids if types[i] == t]
        if not members:
            continue
        row = {"type": t, "n": len(members)}
        for label, _ in systems:
            row[f"{label} F1"] = sum(per[(label, i)][0] for i in members) / len(members)
            row[f"{label} exact"] = sum(per[(label, i)][1] for i in members) / len(members)
        rows.append(row)

    stem = args.name or f"breakdown_{args.task}_{args.track}"
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    with open(f"results/{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    header = "| type | n | " + " | ".join(f"{l} F1 | {l} exact" for l, _ in systems) + " |"
    lines = [header, "|" + "---|" * (2 + 2 * len(systems))]
    for row in rows:
        cells = [row["type"], str(row["n"])]
        for label, _ in systems:
            cells += [f"{row[label + ' F1']:.3f}", f"{100 * row[label + ' exact']:.0f}%"]
        lines.append("| " + " | ".join(cells) + " |")
    Path(f"results/{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_rows = [r for r in rows if r["type"] != "all"]
    shown = systems[:3]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    width = 0.8 / len(shown)
    for k, (label, _) in enumerate(shown):
        xs = [j + (k - (len(shown) - 1) / 2) * width for j in range(len(plot_rows))]
        ax.bar(xs, [100 * r[label + " exact"] for r in plot_rows], width=width * 0.9,
               color=COLOURS[k], label=label, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(plot_rows)))
    ax.set_xticklabels([f"{r['type']}\n(n={r['n']})" for r in plot_rows], fontsize=8)
    ax.set_ylabel("exact match (%)", fontsize=9)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="y", labelsize=8, colors="#555555")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.legend(fontsize=8, frameon=False, ncol=len(shown), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(f"figures/{stem}.png", bbox_inches="tight")
    fig.savefig(f"figures/{stem}.pdf", bbox_inches="tight")
    print(f"wrote results/{stem}.csv, results/{stem}.md, figures/{stem}.png/.pdf")


if __name__ == "__main__":
    main()
