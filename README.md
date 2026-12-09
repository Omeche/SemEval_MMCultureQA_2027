# MMCultureQA (SemEval 2027) – Swahili system

Code for our entry to the SemEval 2027 shared task on Multilingual Multimodal Cultural
Question Answering, Swahili track, both tasks:

- **Task 1, spoken VQA**: an image and a spoken question (wav) → short answer in Swahili
- **Task 2, textual VQA**: an image and a written question → short answer in Swahili

Systems are ranked by BERTScore-F1 against the reference answer (mmBERT-base, layer 17).

## What the system does

1. Task 1 only: transcribe the spoken question with Whisper large-v3-turbo.
2. Pick 8 worked examples from the train split: 4 from the train images most similar to
   the test image (SigLIP embeddings) and 4 from the most similar train questions
   (character n-gram TF-IDF).
3. Send the image, the examples and the question to **Gemma 4 31B** (instruction-tuned,
   open weights, Apache 2.0) with an instruction asking for a one-to-five-word Swahili answer.
   We call it through Google's Gen AI API; the same weights can be run locally.
4. Rewrite the answer to the conventions of the reference answers (digits for counts,
   capitalisation, most common spelling of frequent answers), learned from train.

Every model used at inference has public weights, as the task rules require: Whisper,
SigLIP and Gemma 4. No model is fine-tuned. GPU work ran on free Kaggle (2 × T4) and
Colab (T4) machines.

## Results (Swahili)

Devtest leaderboard, BERTScore-F1:

| System | Task 2 (written) | Task 1 (spoken) |
|---|---|---|
| Gemma 4 31B + retrieved examples + normalisation | **0.860** (rank 1) | **0.850** (rank 1) |
| Next team at the time of submission | 0.841 | 0.836 |

Dev, BERTScore-F1:

| System | Items | Task 2 | Task 1 |
|---|---|---|---|
| Starter baseline (Qwen2.5-Omni-3B, 4-bit) | 100 | 0.485 | – |
| Always answer "2" (most common train answer) | 1000 | 0.471 | – |
| Gemma-3-12B with similar-question examples (local, 4-bit) | 100 | 0.699 | – |
| MBR over Gemma-3-12B, Gemma-3-4B and Qwen2.5-VL-7B (local) | 100 | 0.719 | – |
| **Gemma 4 31B + examples + normalisation (submitted)** | 100 | 0.854 | – |
| **Gemma 4 31B + examples + normalisation (submitted)** | 1000 | **0.856** | **0.852** |

Ablations on Gemma 4, first 100 dev items, scored with the same BERTScore code: the
submitted system scores 0.857, without any examples 0.811, and without the image (keeping
8 similar-question examples) 0.727. A bootstrap over the 1,000 dev items gives a 95%
interval of 0.845 to 0.867 for the submitted system. Exact match by question type is in
`results/breakdown_qa_sw.csv`; left/right questions are the hardest (46%).

### Closed-model reference runs

Before we noticed that the rules exclude closed models at inference time, we developed the
pipeline with Gemini 3.5 Flash-Lite and Gemini 3.6 Flash. Those runs are kept in the result
files, marked `closed`, as an upper reference and for the ablations they made possible.
They are not part of the submitted system.

| Closed reference | Items | Task 2 | Task 1 |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | 1000 | 0.839 | 0.832 |
| Gemini 3.6 Flash + examples + normalisation | 1000 | 0.894 | 0.889 |

Every number we measured is in `results/dev_results.csv` (column `weights`); devtest
leaderboard scores are in `results/devtest_leaderboard.csv`. Things that did not help:
answering in English first and translating (Gemma 3 and Gemini both got worse), and giving
the model the raw audio instead of a transcript (0.623 vs 0.832 with Gemini Flash-Lite).

## Files

| File | Purpose |
|---|---|
| `download_data.py` | rows and media from the Hugging Face dataset, unpacked in place |
| `asr_transcribe.py` | Whisper transcripts for Task 1, with WER on dev |
| `retrieve_images.py` | SigLIP nearest train images for each dev/devtest item |
| `api_answer.py` | answers through the Gen AI API (Gemma 4 31B by default) |
| `vlm_answer.py` | answers with open models run locally in 4-bit (Gemma 3, Qwen2.5-VL) |
| `mbr_select.py` | minimum Bayes risk selection over several runs |
| `normalize_answers.py` | rewrites answers to the reference conventions |
| `analyze.py`, `plot_results.py` | per-question-type breakdown and figures |
| `common.py` | prompts, example selection, shared helpers |
| `baseline/` | the organisers' baseline with the fixes we needed to run it |
| `notebooks/kaggle_pipeline.ipynb` | the full pipeline on Kaggle |
| `tools/fetch_kaggle_outputs.py` | copy a saved Kaggle notebook's outputs to your machine |

## Running it

```bash
pip install -r requirements.txt
export HF_TOKEN=...          # Hugging Face token (dataset, Whisper, SigLIP, local Gemma)
export GEMINI_API_KEY=...    # Google AI Studio key; it serves Gemma 4 as well as Gemini

python download_data.py --tracks sw --splits dev devtest --root /tmp/mmcqa
python download_data.py --task qa --tracks sw --splits train --root /tmp/mmcqa
python retrieve_images.py --splits dev devtest --media-root /tmp/mmcqa
python asr_transcribe.py --split dev --media-root /tmp/mmcqa --out asr_dev.jsonl

python api_answer.py --image-neighbours neighbours_sw_dev.jsonl \
    --split dev --media-root /tmp/mmcqa --workers 2 --out qa_dev.jsonl
python api_answer.py --image-neighbours neighbours_sw_dev.jsonl \
    --task sqa --questions-file asr_dev.jsonl --split dev --media-root /tmp/mmcqa --workers 2 --out sqa_dev.jsonl
python normalize_answers.py --pred qa_dev.jsonl --out qa_dev_norm.jsonl
```

The free API tier allows roughly 25 Gemma 4 requests a minute in our runs, so a full split
takes about 40 minutes per task. A re-run only asks for the items that are still missing.

Score with the organisers' scorer from the
[starter kit](https://github.com/mmcultureqa-semeval27/mmcultureqa). The Task 1 and Task 2
dev sets overlap but are not identical, so build each gold file from its own config.

## Data and rules

Data: [QCRI/MMCQA-SemEval27](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27),
licensed CC BY-NC-SA 4.0 (non-commercial research). Following the task rules, devtest and
test questions were never used for training or labelled by hand; only train is used for
examples, retrieval and normalisation rules, and only open-weight models answer at
inference time.

API answers depend on the model version and server, so a re-run can give slightly
different numbers (we saw about ±0.01 F1 between runs on 100 items).
