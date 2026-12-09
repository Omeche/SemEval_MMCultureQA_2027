"""Transcribe the Task 1 audio questions with Whisper.

Writes {"id", "question"} lines that api_answer.py / vlm_answer.py read with
--questions-file. On train and dev it also reports the word error rate, using the
written questions of the qa_* config as references (the same item has the same id).

    python asr_transcribe.py --split dev --out asr_dev.jsonl
    python asr_transcribe.py --split devtest --out asr_devtest.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from common import load_rows

WHISPER_LANG = {"sw": "swahili", "en": "english", "msa": "arabic", "arz": "arabic",
                "ajp": "arabic", "am": "amharic", "ha": "hausa"}


def words(text):
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def edit_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--track", default="sw")
    p.add_argument("--split", default="dev", choices=["train", "dev", "devtest"])
    p.add_argument("--media-root", type=Path, default=Path("/tmp/mmcqa"))
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    import torch
    from transformers import pipeline

    rows = load_rows("sqa", args.track, args.split)
    if args.limit:
        rows = rows[:args.limit]
    asr = pipeline("automatic-speech-recognition", model=args.model,
                   torch_dtype=torch.float16, device=0)
    started = time.time()
    outs = asr([str(args.media_root / r["audio"]) for r in rows], batch_size=args.batch_size,
               chunk_length_s=30,
               generate_kwargs={"language": WHISPER_LANG.get(args.track), "task": "transcribe"})
    hyps = {r["id"]: o["text"].strip() for r, o in zip(rows, outs)}
    with args.out.open("w", encoding="utf-8") as fh:
        for item_id, text in hyps.items():
            fh.write(json.dumps({"id": item_id, "question": text}, ensure_ascii=False) + "\n")
    print(f"{len(hyps)} clips in {(time.time() - started) / 60:.1f} min -> {args.out}")

    if args.split == "devtest":
        return
    refs = {r["id"]: r["question"] for r in load_rows("qa", args.track, args.split)}
    errors = total = 0
    for item_id, hyp in hyps.items():
        if item_id in refs:
            ref = words(refs[item_id])
            errors += edit_distance(ref, words(hyp))
            total += len(ref)
    print(f"WER {errors / max(total, 1):.3f} over {total} reference words")


if __name__ == "__main__":
    main()
