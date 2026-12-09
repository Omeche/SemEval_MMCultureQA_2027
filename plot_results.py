"""Draw the paper figures from the result files, sized for one ACL column.

    python plot_results.py
writes figures/progress.{png,pdf}        (results/dev_results.csv, 100-item dev runs)
and    figures/breakdown_qa_sw.{png,pdf} (results/breakdown_qa_sw.csv)
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Greens for open-weight models, grey for the closed reference runs.
OPEN_LOCAL, OPEN_FINAL, CLOSED = "#7fae86", "#1f5a33", "#b3b3b3"
DARK_GREY = "#5c5c5c"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": "#bbbbbb", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.labelcolor": "#222222"})

STEPS = [
    ("Qwen2.5-Omni-3B starter baseline", "Starter baseline"),
    ("Qwen2.5-Omni-3B + short answers + stopping + 8 random examples", "+ stopping, short answers"),
    ("Gemma-3-12B (8 random examples)", "Gemma-3-12B"),
    ("Gemma-3-12B (8 similar-question examples)", "+ retrieved examples"),
    ("MBR over Gemma-12B + Gemma-4B + Qwen-7B", "+ MBR, three open models"),
    ("Gemma 4 31B + image-neighbour examples + normalisation", "Gemma 4 31B (final)"),
    ("Gemini 3.5 Flash-Lite", "Gemini 3.5 Flash-Lite*"),
    ("Gemini 3.6 Flash", "Gemini 3.6 Flash*"),
]


def tidy(ax, grid_axis):
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(f"figures/{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(f"figures/{stem}.pdf", bbox_inches="tight")


def progress():
    with open("results/dev_results.csv", encoding="utf-8") as fh:
        scores = {r["system"]: float(r["bertscore_f1"]) for r in csv.DictReader(fh)
                  if r["task"] == "qa" and r["items"] == "100"}
    labels = [short for _, short in STEPS]
    values = [scores[name] for name, _ in STEPS]
    colours = [CLOSED if "Gemini" in name else OPEN_FINAL if "Gemma 4" in name else OPEN_LOCAL
               for name, _ in STEPS]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ys = list(range(len(values)))[::-1]
    ax.barh(ys, values, height=0.62, color=colours, edgecolor="white", linewidth=0.6)
    for y, v in zip(ys, values):
        ax.text(v + 0.012, y, f"{v:.3f}", va="center", fontsize=6.5, color="#333333")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("BERTScore-F1, first 100 dev items  (*closed, reference only)")
    tidy(ax, "x")
    save(fig, "progress")


def breakdown():
    pct = lambda v: int(float(v) * 100 + 0.5)
    with open("results/breakdown_qa_sw.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["type"] != "all"]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    w = 0.38
    for k, (col, label, colour) in enumerate([("gemma4_exact", "Gemma 4 31B (submitted)", OPEN_FINAL),
                                              ("final_exact", "Gemini 3.6 Flash (closed)", CLOSED)]):
        xs = [j + (k - 0.5) * w for j in range(len(rows))]
        ax.bar(xs, [100 * float(r[col]) for r in rows], width=w * 0.92, color=colour, label=label,
               edgecolor="white", linewidth=0.6)
        for x, r in zip(xs, rows):
            ax.text(x, 100 * float(r[col]) + 1.5, str(pct(r[col])), ha="center", fontsize=5.5, color="#333333")
    ax.set_xticks(range(len(rows)))
    short = {"counting": "count", "reading text": "read\ntext", "left / right": "left/\nright", "material": "mater-\nial"}
    ax.set_xticklabels([short.get(r["type"], r["type"]) for r in rows], fontsize=6.5)
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 100)
    tidy(ax, "y")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=6.5)
    save(fig, "breakdown_qa_sw")


if __name__ == "__main__":
    progress()
    breakdown()
    print("wrote figures/progress.* and figures/breakdown_qa_sw.*")
