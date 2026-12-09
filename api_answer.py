"""Answer MMCultureQA questions with a model served through Google's Gen AI API.

The submitted system uses Gemma 4 31B (gemma-4-31b-it), an open-weight model; the task
rules allow open-weight models behind a hosted API. Gemini models go through the same
endpoint and were used during development only, as a closed-model reference: they are
not allowed at inference time in the shared task.

Uses the same instruction and retrieved examples as vlm_answer.py, and writes the same
output files, so scoring, mbr_select.py and normalize_answers.py work unchanged.

    export GEMINI_API_KEY=...        # a Google AI Studio key; it also serves Gemma
    python api_answer.py --image-neighbours neighbours_sw_dev.jsonl --split dev --out qa_dev.jsonl
    python api_answer.py --task sqa --questions-file asr_dev.jsonl ...     # Task 1 via ASR
    python api_answer.py --model gemini-3.6-flash ...                       # closed reference

Requests run in parallel threads with retries on rate limits. Answers are appended as
they arrive; a re-run only asks for the ids that are still missing.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (INSTRUCTION, LANGUAGE, REGION_OF, THINK_INSTRUCTION, FewShot, already_done,
                    clean, examples_block, load_rows, load_transcripts, parse_think)

DIRECT = (INSTRUCTION + "\n\nExample questions and answers from this dataset "
          "(answer in exactly this style):\n{examples}\n\nQuestion: {question}\nAnswer:")
AUDIO_NOTE = ("The question is in the attached audio clip (spoken {language}). "
              "Listen to it, then answer it.")
RETRYABLE = ("429", "500", "503", "RESOURCE", "UNAVAILABLE", "DEADLINE")


def build_prompt(question, language, examples, route, audio):
    q = AUDIO_NOTE.format(language=language) if audio else question
    template = THINK_INSTRUCTION if route == "think" else DIRECT
    return template.format(language=language, examples=examples_block(examples), question=q)


def ask(client, model, image, prompt, audio=None, n=1, thinking=None, retries=6):
    from google.genai import types
    parts = [types.Part.from_bytes(data=image.read_bytes(), mime_type="image/jpeg")]
    if audio is not None:
        parts.append(types.Part.from_bytes(data=audio.read_bytes(), mime_type="audio/wav"))
    parts.append(prompt)
    config = None
    if thinking:
        config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=thinking))
    outs = []
    for _ in range(n):
        for attempt in range(retries):
            try:
                reply = client.models.generate_content(model=model, contents=parts, config=config)
                outs.append(reply.text or "")
                break
            except Exception as exc:
                if attempt == retries - 1 or not any(code in str(exc) for code in RETRYABLE):
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
    return outs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gemma-4-31b-it")
    p.add_argument("--task", default="qa", choices=["qa", "sqa"], help="qa = Task 2, sqa = Task 1")
    p.add_argument("--questions-file", type=Path, help="Task 1: ASR transcripts")
    p.add_argument("--audio", action="store_true", help="Task 1: send the wav instead of a transcript")
    p.add_argument("--track", default="sw")
    p.add_argument("--split", default="dev", choices=["train", "dev", "devtest"])
    p.add_argument("--media-root", type=Path, default=Path("/tmp/mmcqa"))
    p.add_argument("--limit", type=int)
    p.add_argument("--fewshot", type=int, default=8)
    p.add_argument("--image-neighbours", type=Path)
    p.add_argument("--image-k", type=int, default=4)
    p.add_argument("--route", default="direct", choices=["direct", "think"])
    p.add_argument("--thinking", choices=["minimal", "low", "medium", "high"],
                   help="thinking level, Gemini models only (default: the model's own)")
    p.add_argument("--samples", type=int, default=1, help="answers per item, for mbr_select.py")
    p.add_argument("--workers", type=int, default=4, help="parallel requests; lower it on 429s")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from google import genai
    client = genai.Client()  # reads GEMINI_API_KEY

    region = REGION_OF[args.track]
    language = LANGUAGE.get(args.track, args.track)
    rows = load_rows(args.task, args.track, args.split, region)
    if args.limit:
        rows = rows[:args.limit]
    if args.task == "sqa" and not args.audio:
        if not args.questions_file:
            raise SystemExit("Task 1 needs --questions-file (ASR) or --audio")
        load_transcripts(rows, args.questions_file)

    train = [r for r in load_rows("qa", args.track, "train", region) if r.get("answer")]
    fewshot = FewShot(train, args.fewshot, "knn", args.image_neighbours, args.image_k)

    done = already_done(args.out)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.model} | {args.task}_{region}_{args.track}/{args.split} | "
          f"{len(todo)} to answer, {len(done)} done -> {args.out}")

    post = parse_think if args.route == "think" else clean
    lock = threading.Lock()

    def work(row):
        question = row.get("question") or ""      # empty when the question is only in the audio
        audio = args.media_root / row["audio"] if args.audio else None
        prompt = build_prompt(question, language, fewshot(question, row["id"]), args.route, args.audio)
        replies = ask(client, args.model, args.media_root / row["image"], prompt, audio,
                      args.samples, args.thinking)
        return row, [post(t) for t in replies]

    started, n, failed = time.time(), 0, 0
    with args.out.open("a", encoding="utf-8") as fh, \
         args.out.with_suffix(".cands.jsonl").open("a", encoding="utf-8") as fc, \
         ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(work, r) for r in todo]):
            try:
                row, cands = fut.result()
            except Exception as exc:              # left out of the file, so a re-run retries it
                failed += 1
                print(f"  failed: {type(exc).__name__}: {str(exc)[:160]}")
                continue
            with lock:
                fh.write(json.dumps({"id": row["id"], "answer": cands[0], "lang": args.track},
                                    ensure_ascii=False) + "\n")
                fc.write(json.dumps({"id": row["id"], "cands": cands}, ensure_ascii=False) + "\n")
                fh.flush()
                fc.flush()
                n += 1
                if n <= 3:
                    print(f"  Q: {(row.get('question') or '(audio)')[:80]}\n"
                          f"  A: {cands[0]}   (gold: {row.get('answer', '')})")
                if n % 25 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}  {n / (time.time() - started):.2f} items/s", flush=True)
    print(f"wrote {args.out}" + (f"; {failed} failed, run again to retry them" if failed else ""))


if __name__ == "__main__":
    main()
