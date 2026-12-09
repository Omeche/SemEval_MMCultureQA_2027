"""Answer MMCultureQA questions with an open vision-language model from Hugging Face.

Examples (Swahili dev set, first 100 items):
    python vlm_answer.py --model google/gemma-3-12b-it --split dev --limit 100
    python vlm_answer.py --model google/gemma-3-4b-it --samples 5 --out p_4b_s5.jsonl
    python vlm_answer.py --task sqa --questions-file asr_dev.jsonl ...      # Task 1

Models load in 4-bit so a 12B model fits on one 16 GB T4. Each answer is written as
soon as it is produced and ids already in --out are skipped, so a run that dies can
simply be started again. With --samples N, N candidates per item also go to
<out>.cands.jsonl for mbr_select.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import (INSTRUCTION, LANGUAGE, REGION_OF, THINK_INSTRUCTION, FewShot, already_done,
                    clean, examples_block, load_rows, load_transcripts, parse_think)


def pick_dtype(model_id, choice):
    import torch
    if choice != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[choice]
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    # A T4 has no bf16, and Gemma 3 overflows in fp16, so Gemma computes in fp32 there.
    return torch.float32 if "gemma" in model_id.lower() else torch.float16


def build(model_id, quantize, dtype_choice, max_pixels):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    dtype = pick_dtype(model_id, dtype_choice)
    quant = None
    if quantize:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    kwargs = {"max_pixels": max_pixels} if "qwen" in model_id.lower() else {}
    processor = AutoProcessor.from_pretrained(model_id, **kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=dtype, device_map="auto", quantization_config=quant,
        attn_implementation="sdpa")
    model.eval()
    print(f"{model_id} loaded (4-bit: {quantize}, {dtype}, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GB on GPU)")
    return model, processor


def make_messages(question, language, examples, route="direct"):
    if route == "think":
        text = THINK_INSTRUCTION.format(language=language, examples=examples_block(examples),
                                        question=question)
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    # Examples go in as earlier text-only turns; the instruction sits at the very top.
    msgs = []
    for i, ex in enumerate(examples):
        text = ex["question"]
        if i == 0:
            text = INSTRUCTION.format(language=language) + "\n\n" + text
        msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]})
    head = "" if examples else INSTRUCTION.format(language=language) + "\n\n"
    msgs.append({"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": head + question}]})
    return msgs


def stop_ids(tok):
    ids = {tok.eos_token_id}
    for t in ("<end_of_turn>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return [i for i in ids if i is not None]


def answer(model, processor, image_path, question, language, examples, max_new_tokens,
           samples=1, route="direct"):
    """Return [greedy answer, sampled answers...]. The first one is the prediction."""
    import torch
    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    prompt = processor.apply_chat_template(make_messages(question, language, examples, route),
                                           add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):          # pixel values follow the model dtype
            inputs[k] = v.to(model.dtype)
    stops = stop_ids(processor.tokenizer)
    gen = dict(max_new_tokens=max_new_tokens, eos_token_id=stops,
               pad_token_id=processor.tokenizer.pad_token_id or stops[0])
    n_in = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outs = [model.generate(**inputs, do_sample=False, **gen)]
        if samples > 1:
            outs.append(model.generate(**inputs, do_sample=True, temperature=0.8, top_p=0.95,
                                       num_return_sequences=samples - 1, **gen))
    post = parse_think if route == "think" else clean
    texts = [t for o in outs for t in processor.batch_decode(o[:, n_in:], skip_special_tokens=True)]
    del inputs, outs
    torch.cuda.empty_cache()
    return [post(t) for t in texts]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-3-12b-it")
    p.add_argument("--task", default="qa", choices=["qa", "sqa"], help="qa = Task 2, sqa = Task 1")
    p.add_argument("--questions-file", type=Path, help="Task 1: ASR transcripts (asr_transcribe.py)")
    p.add_argument("--track", default="sw")
    p.add_argument("--split", default="dev", choices=["train", "dev", "devtest"])
    p.add_argument("--media-root", type=Path, default=Path("/tmp/mmcqa"))
    p.add_argument("--limit", type=int, help="only the first N items")
    p.add_argument("--fewshot", type=int, default=8, help="worked examples per question")
    p.add_argument("--fewshot-mode", default="knn", choices=["knn", "random"])
    p.add_argument("--image-neighbours", type=Path, help="retrieve_images.py output")
    p.add_argument("--image-k", type=int, default=4, help="examples taken from similar images")
    p.add_argument("--route", default="direct", choices=["direct", "think"])
    p.add_argument("--samples", type=int, default=1, help="candidates per item (greedy + sampled)")
    p.add_argument("--max-new-tokens", type=int, help="default 24, or 96 with --route think")
    p.add_argument("--max-pixels", type=int, default=768 * 28 * 28, help="Qwen image budget")
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    max_new = args.max_new_tokens or (96 if args.route == "think" else 24)
    region = REGION_OF.get(args.track, "mena")
    language = LANGUAGE.get(args.track, args.track)
    out = args.out or Path(f"prediction_{args.task}_{args.track}_{args.model.split('/')[-1].lower()}.jsonl")

    rows = load_rows(args.task, args.track, args.split, region)
    if args.limit:
        rows = rows[:args.limit]
    if args.task == "sqa":
        if not args.questions_file:
            raise SystemExit("Task 1 needs --questions-file (run asr_transcribe.py first)")
        load_transcripts(rows, args.questions_file)

    train = [r for r in load_rows("qa", args.track, "train", region) if r.get("answer")]
    fewshot = FewShot(train, args.fewshot, args.fewshot_mode, args.image_neighbours, args.image_k)

    done = already_done(out)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.task}_{region}_{args.track}/{args.split}: {len(todo)} to answer, "
          f"{len(done)} already in {out}")
    if not todo:
        return

    model, processor = build(args.model, not args.no_quantize, args.dtype, args.max_pixels)
    started = time.time()
    with out.open("a", encoding="utf-8") as fh, \
         out.with_suffix(".cands.jsonl").open("a", encoding="utf-8") as fc:
        for i, row in enumerate(todo, 1):
            try:
                cands = answer(model, processor, args.media_root / row["image"], row["question"],
                               language, fewshot(row["question"], row["id"]), max_new,
                               args.samples, args.route)
            except Exception as exc:          # keep going; the item gets an empty answer
                print(f"  {row['id'][:12]} failed: {type(exc).__name__}: {str(exc)[:150]}")
                cands = [""]
            fc.write(json.dumps({"id": row["id"], "cands": cands}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"id": row["id"], "answer": cands[0], "lang": args.track},
                                ensure_ascii=False) + "\n")
            fc.flush()
            fh.flush()
            if i <= 3:
                print(f"  Q: {row['question'][:90]}\n  A: {cands[0]}   (gold: {row.get('answer', '')})")
            if i % 10 == 0 or i == len(todo):
                rate = i / (time.time() - started)
                print(f"  {i}/{len(todo)}  {rate:.2f} items/s  "
                      f"eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
