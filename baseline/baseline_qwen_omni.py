"""Organisers' Qwen2.5-Omni baseline, with the fixes we needed to run it.

Changes from the starter-kit version:
  - torch.no_grad() is applied inside answer(); the original decorator ran before torch
    was imported and crashed on start-up
  - generation stops at <|im_end|> and the output is cut at the first new line; the model
    otherwise kept writing invented "Human:" turns
  - the prompt asks for a one-to-five-word answer and shows 8 random train examples
  - Swahili, Amharic and Hausa tracks, with the region taken from the track code

Swahili dev, first 100 items: 0.485 BERTScore-F1 as shipped, 0.547 with these changes.

    python baseline/baseline_qwen_omni.py --task qa --track sw --split dev --media-root /tmp/mmcqa --limit 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO = "QCRI/MMCQA-SemEval27"
# Released tracks today. The task covers more languages and more regions over
# time, so --track takes any released code: the track name is built as
# <task>_<region>_<variety> and looked up on the Hub.
LANGUAGE = {"en": "English", "msa": "Modern Standard Arabic",
            "arz": "Egyptian Arabic", "ajp": "Levantine Arabic",
            "sw": "Swahili (Kiswahili)", "am": "Amharic", "ha": "Hausa"}

REGION_OF = {"en": "mena", "msa": "mena", "arz": "mena", "ajp": "mena",
             "sw": "tanzania", "am": "ethiopia", "ha": "nigeria"}
# Qwen2.5-Omni expects its own system identity; the task line is appended to it.
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
          "perceiving auditory and visual inputs, as well as generating text and speech.")
# References are mostly one to four words and BERTScore penalises extra words.
INSTRUCTION = ("Answer the question about the image in {language} with a short phrase of "
               "one to five words, in the same style as the earlier answers. "
               "No full sentence, no explanation.")
STOP_MARKERS = ("\nHuman:", "Human:", "\nAssistant:", "Assistant:", "\nUser:", "\n")


def load_rows(task: str, track: str, split: str, limit: int | None,
              region: str = "mena") -> list[dict]:
    from datasets import load_dataset
    config = f"{task}_{region}_{track}"
    rows = load_dataset(REPO, config, split=split).to_list()
    return rows[:limit] if limit else rows


def build_model(model_id: str, quantize: bool, max_pixels: int):
    import torch
    from transformers import (BitsAndBytesConfig, Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = None
    if quantize:
        # 4-bit NF4 roughly halves the weight memory, so the 3B fits a 16 GB card
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(model_id, max_pixels=max_pixels)
    # the thinker is the half that produces text; loading it alone skips the speech
    # decoder and the talker API, which differs between transformers versions
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, device_map="auto", quantization_config=quant,
        attn_implementation="sdpa")
    model.eval()
    print(f"[baseline] {model_id} loaded (4-bit: {quantize}, dtype {dtype})")
    return model, processor


def pick_fewshot(track: str, region: str, k: int, seed: int = 0) -> list[dict]:
    """k random question/answer pairs from the train split."""
    if k <= 0:
        return []
    import random
    rows = [r for r in load_rows("qa", track, "train", None, region)
            if r.get("answer") and r.get("question")]
    return random.Random(seed).sample(rows, k)


def clean(text: str) -> str:
    """Cut the output at the first stop marker."""
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx]
    return text.strip().strip('"').strip()


def answer(model, processor, image: Path, audio: Path | None, question: str | None,
           track: str, max_new_tokens: int, fewshot: list[dict] | None = None) -> str:
    import torch
    with torch.no_grad():
        return _answer(model, processor, image, audio, question, track, max_new_tokens,
                       fewshot or [])


def _answer(model, processor, image: Path, audio: Path | None, question: str | None,
            track: str, max_new_tokens: int, fewshot: list[dict]) -> str:
    import torch
    from qwen_omni_utils import process_mm_info
    content: list[dict] = [{"type": "image", "image": str(image)}]
    if audio is not None:
        content.append({"type": "audio", "audio": str(audio)})
    else:
        content.append({"type": "text", "text": question})
    language = LANGUAGE.get(track, "the language of the question")
    content.append({"type": "text", "text": INSTRUCTION.format(language=language)})
    conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    for ex in fewshot:     # examples as earlier turns
        conversation.append({"role": "user", "content": [{"type": "text", "text": ex["question"]}]})
        conversation.append({"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]})
    conversation.append({"role": "user", "content": content})

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True, use_audio_in_video=False)
    inputs = inputs.to(model.device).to(model.dtype)
    tok = processor.tokenizer
    stop_ids = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
                if isinstance(i, int) and i >= 0]
    generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                               eos_token_id=stop_ids, pad_token_id=tok.pad_token_id or stop_ids[0],
                               repetition_penalty=1.05)
    out = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True, clean_up_tokenization_spaces=False)
    del inputs, generated
    torch.cuda.empty_cache()          # avoids a slow creep to OOM over a long run
    return clean(out[0])


def write_predictions(path: Path, track: str, answers: dict[str, str]) -> None:
    """The submission shape: one line per item, one track per file."""
    with path.open("w", encoding="utf-8") as fh:
        for item_id, text in answers.items():
            fh.write(json.dumps({"id": item_id, "answer": text, "lang": track},
                                ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["sqa", "qa"],
                        help="sqa = Task 1 (spoken question), qa = Task 2 (written question)")
    parser.add_argument("--track", required=True,
                        help=f"Variety code of a released track, e.g. {', '.join(LANGUAGE)}")
    parser.add_argument("--region", help="Region of the track (default: inferred, e.g. sw -> tanzania)")
    parser.add_argument("--split", default="devtest", choices=["train", "dev", "devtest"])
    parser.add_argument("--media-root", required=True, type=Path,
                        help="Where you unzipped the archives (holds images/ and audio/)")
    parser.add_argument("--out", type=Path,
                        help="Default: prediction_<task>_<track>.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--no-quantize", action="store_true", help="Load in full precision")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--fewshot", type=int, default=8,
                        help="Worked Q/A examples from the train split put before each question")
    parser.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    parser.add_argument("--limit", type=int, help="Only the first N items, for a smoke test")
    parser.add_argument("--zip", action="store_true", help="Also write prediction.zip")
    args = parser.parse_args()

    args.region = args.region or REGION_OF.get(args.track, "mena")
    args.out = args.out or Path(f"prediction_{args.task}_{args.track}.jsonl")
    rows = load_rows(args.task, args.track, args.split, args.limit, args.region)
    print(f"[baseline] {args.task}_{args.region}_{args.track} / {args.split}: {len(rows)} items")
    missing = [r for r in rows if not (args.media_root / r["image"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images are not under {args.media_root} "
                         f"(e.g. {missing[0]['image']}). Unzip archives/images_{args.region}_{args.split}.zip there.")
    if args.task == "sqa":
        gone = [r for r in rows if not (args.media_root / r["audio"]).is_file()]
        if gone:
            raise SystemExit(f"{len(gone)} clips are not under {args.media_root} "
                             f"(e.g. {gone[0]['audio']}). Unzip "
                             f"archives/audio_{args.region}_{args.track}_{args.split}.zip there.")

    fewshot = pick_fewshot(args.track, args.region, args.fewshot)
    print(f"[baseline] {len(fewshot)} few-shot examples from train, e.g. "
          f"{fewshot[0]['answer']!r}" if fewshot else "[baseline] no few-shot examples")
    model, processor = build_model(args.model, not args.no_quantize, args.max_pixels)
    answers, started = {}, time.time()
    for i, row in enumerate(rows, 1):
        try:
            answers[str(row["id"])] = answer(
                model, processor, args.media_root / row["image"],
                args.media_root / row["audio"] if args.task == "sqa" else None,
                row.get("question"), args.track, args.max_new_tokens, fewshot)
        except Exception as exc:                 # one bad item must not lose the run
            print(f"  [{row['id'][:12]}] failed: {type(exc).__name__}: {str(exc)[:120]}")
            answers[str(row["id"])] = ""
        if i % 25 == 0 or i == len(rows):
            rate = i / (time.time() - started)
            print(f"  {i}/{len(rows)}  {rate:.2f} items/s  "
                  f"eta {(len(rows)-i)/rate/60:.0f} min", flush=True)

    write_predictions(args.out, args.track, answers)
    print(f"[baseline] wrote {args.out} ({len(answers)} answers for {args.track})")
    if args.zip:
        import zipfile
        archive = args.out.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(args.out, "prediction.jsonl")
        print(f"[baseline] wrote {archive}")
    print("check the format and score it with the tools in ../format_checker and ../scorer")


if __name__ == "__main__":
    main()
