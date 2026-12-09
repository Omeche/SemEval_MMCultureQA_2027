"""Shared pieces: data loading, prompts, few-shot example selection, answer cleanup."""

from __future__ import annotations

import json
import random
from pathlib import Path

REPO = "QCRI/MMCQA-SemEval27"

LANGUAGE = {"en": "English", "msa": "Modern Standard Arabic", "arz": "Egyptian Arabic",
            "ajp": "Levantine Arabic", "sw": "Swahili (Kiswahili)", "am": "Amharic",
            "ha": "Hausa"}
REGION_OF = {"en": "mena", "msa": "mena", "arz": "mena", "ajp": "mena",
             "sw": "tanzania", "am": "ethiopia", "ha": "nigeria"}

# The prompts below are the exact strings behind the reported numbers. Edit them and
# the results will move.
INSTRUCTION = ("Look carefully at the image and answer the question in {language} with a short "
               "phrase of one to five words, in the same style as the earlier answers. "
               "Count, read text and tell left from right carefully. "
               "No full sentence, no explanation.")

# "think" variant: translate, answer in English, then give the Swahili answer after "Jibu:".
# It did not help (Gemma 12B 0.699 -> 0.685, Gemini Flash-Lite 0.839 -> 0.827 on dev).
THINK_INSTRUCTION = (
    "Look carefully at the image. Reply in exactly three short lines:\n"
    "Question (English): <the question translated into English>\n"
    "Answer (English): <the answer in one to five words; count, read text and tell left "
    "from right carefully>\n"
    "Jibu: <the same answer in {language}, one to five words, worded like the example answers>\n\n"
    "Example questions and answers from this dataset (for the style of the last line):\n"
    "{examples}\n\n"
    "Question: {question}")

STOP_MARKERS = ("\nHuman:", "\nUser:", "\nAssistant:", "\nmodel", "\n")


def load_rows(task, track, split, region=None):
    from datasets import load_dataset
    region = region or REGION_OF.get(track, "mena")
    return load_dataset(REPO, f"{task}_{region}_{track}", split=split).to_list()


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_transcripts(rows, path):
    """Task 1: replace each row's question with its ASR transcript."""
    asr = {r["id"]: r["question"] for r in read_jsonl(path)}
    missing = [r["id"] for r in rows if r["id"] not in asr]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(rows)} ids have no transcript in {path}; "
                         "transcribe the same split (and --limit) first")
    for r in rows:
        r["question"] = asr[r["id"]]
    return rows


class FewShot:
    """Chooses the worked examples shown before each question, from the train split only.

    mode="knn" takes the train questions closest to the current one (character n-gram
    TF-IDF, so it needs no language-specific tooling); mode="random" uses one fixed random
    set. With an image-neighbour file (retrieve_images.py), the first `image_k` examples
    come from the most similar train photos instead.
    """

    def __init__(self, train, k, mode="knn", image_neighbours=None, image_k=4):
        self.train, self.k, self.mode, self.image_k = train, k, mode, image_k
        self.by_id = {r["id"]: r for r in train}
        self.fixed = random.Random(0).sample(train, k) if k else []
        self.img_nb = {}
        if image_neighbours:
            for r in read_jsonl(image_neighbours):
                self.img_nb[r["id"]] = [n for n in r["neighbours"] if n in self.by_id]
            print(f"image neighbours loaded for {len(self.img_nb)} items")
        if mode == "knn" and k:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.mat = self.vec.fit_transform([r["question"] for r in train])

    def __call__(self, question, item_id=None):
        if not self.k:
            return []
        picked = [self.by_id[n] for n in self.img_nb.get(item_id, [])[:self.image_k]]
        if self.mode == "knn":
            sims = (self.mat @ self.vec.transform([question]).T).toarray().ravel()
            rest = [self.train[i] for i in sims.argsort()[::-1][:self.k + self.image_k]]
        else:
            rest = [r for r in self.fixed if r not in picked]
        seen = {r["id"] + r["question"] for r in picked}
        for r in rest:
            if len(picked) >= self.k:
                break
            key = r["id"] + r["question"]
            if key not in seen:
                picked.append(r)
                seen.add(key)
        # closest example last, right before the real question
        return picked[::-1]


def clean(text):
    """Cut the answer at the first stop marker and strip quotes, markdown and the final dot."""
    text = text.strip()
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx]
    text = text.strip().strip('"').strip("*").strip()
    return text.rstrip(".").strip()


def parse_think(text):
    """Answer from a "think" reply: what follows the last 'Jibu:' (else the last line)."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        if line.lower().lstrip("*# ").startswith("jibu"):
            return clean(line.split(":", 1)[1] if ":" in line else line[4:])
    return clean(lines[-1].split(":", 1)[-1]) if lines else ""


def examples_block(examples):
    return "\n".join(f"- {e['question']} -> {e['answer']}" for e in examples) or "(none)"


def already_done(out_path):
    """Ids already written to an output file, so an interrupted run can pick up again."""
    return {r["id"] for r in read_jsonl(out_path)} if Path(out_path).exists() else set()
