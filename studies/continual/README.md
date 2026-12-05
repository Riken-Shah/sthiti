# Sthiti 2.1.0 on real models

5 December 2026. One NVIDIA RTX PRO 6000 Blackwell (96 GB), torch 2.15, transformers 5.26, flash-linear-attention
0.6.1. These runs test the package as it ships: models loaded with plain transformers, facts given one
`sthiti.learn` call at a time, checkpoints written with `save_pretrained` and read back with
`AutoModelForCausalLM.from_pretrained`. Two or three of them shared the GPU at once, so the times are upper bounds.

## Parity with the study

The study's hardest setting (`studies/fact-neurons`, `fair_se_single_q08`): Qwen3.5-0.8B learns 1,000 PopQA facts it
gets wrong, one at a time, each from its single question, at layer 5 with 20 Adam steps and the study's system prompt
and negatives. Here every fact is one `sthiti.learn` call (`run_checks.py`, record in `results/checks/results.json`).

| | sthiti 2.1.0 | the study |
|---|---|---|
| earlier facts, asked in a new wording at the end | **53.0%** | 52.4% |
| facts it already knew, kept (same / other relations) | **98.4% / 99.1%** | 98.1% / 99.1% |
| WikiText perplexity / MMLU after 1,000 facts | 28.92 / 47.3% | 28.94 / 47.5% |
| subjects switched off | 4 | 20 |
| seconds per fact | 1.45 | 1.1 to 1.4 |

Before learning it answered 2.9% of the test wordings. As released, its WikiText perplexity is 28.90 here and 28.89 in
the study; its MMLU is 48.3% here and 47.8% in the study (the kernels differ). Fewer subjects were switched off
because several facts about one name now share that name's two neurons (977 subjects for 1,000 facts); the study gave
every fact its own pair, so two facts about one name collided.

## Plain transformers, no answer key, another model

The same script, after the parity run (record in `results/checks/results.json`):

- **Save, load, keep learning.** The model with 1,000 facts was saved with `save_pretrained` (1.89 GB against 1.75 GB
  as released; every layer 6,024 neurons wide against 3,584) and loaded with `AutoModelForCausalLM.from_pretrained`.
  It then learned 100 more facts, one `sthiti.learn` each: 99 written, 76% answered in their taught wording, about
  1.4 s per fact including rebuilding what learning needs from the saved facts.
- **No answer key.** The study's 200 sentences, one `{"text": ...}` item each: the model wrote and checked its own
  study questions and learned facts from 125 sentences (the study: 127). Asked PopQA's own wording, which it never
  saw, it was right on **41.0%** (the study, learning all 200 at once: 38.5%), and it kept 96.5% and 100% of the facts
  it knew, with WikiText 28.87 and MMLU 47.5%.
- **Another model.** The first 300 facts, read back with `sthiti.facts` and given to Qwen3.5-4B one at a time: all 300
  written, its accuracy on their test wording went from 13.7% to **69.7%**, it kept 99.2% and 98.0% of the facts it
  knew, and its WikiText (16.07) and MMLU (70.75%) stayed where they were, at 2.5 s per fact.

## The Colab notebook, on the T4 path

`notebooks/sthiti_t4_colab.ipynb`, executed on the pod with the model in float32 as on a T4 and the WikiBigEdit part
cut to 60 facts. Every cell ran.

- Eight made-up facts, one JSON item each, learned in 16 seconds: 6 of 8 answered in their own wording and 3 of 8 in
  another; 6 of 6 facts the model knew gave exactly the same answer as before.
- From one sentence with no answer given, it wrote "What architect designed the Marrowind Lighthouse? | Selma Ruud",
  checked it, learned it, and answered it in two wordings.
- After `save_pretrained` and `from_pretrained` it gave the same answers, and it learned a new fact on top.
- `forget` changed exactly one answer: the forgotten subject went back to the model's own guess, and every other fact
  answered as it did before.
- WikiBigEdit, 60 facts the model got wrong: 71.7% in the taught wording and 58.3% reworded after learning, 1.5 s per
  fact, and 4 of 4 unrelated facts it knew still right.
- `sthiti learn` on JSON lines, `sthiti ask` and `sthiti facts` worked on the saved folder.

Running the notebook found one bug before release: when an item has no subject, the model's own reply naming it did
not always match the question exactly ("Who wrote the novel Salt Roads?"), and the item was refused. Subject finding
now cleans the reply and falls back on the names in the question, with tests.

## A long stream: WikiBigEdit, one question at a time

`run_stream.py`: real Wikidata changes from 2024 in time order (Hugging Face `lukasthede/WikiBigEdit`, Apache 2.0).
Of the first 24,576 usable rows, the model already answered 2,370; the next 20,000 it got wrong form the stream (15,996
subjects). Each is learned with no system prompt, as a user would ask, before the next is read. Every 1,000 facts the
script measures the last thousand in their taught wording, WikiBigEdit's rephrasing and its persona wording, a sample
of all earlier facts, and 287 unrelated facts the model knew (WikiBigEdit's locality questions, chosen to sit close to
the edited names).

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 59.5% | 48.6% | 25.4% | | 95.1% | 90.2% | 1.49 | 1,952 |
| 2,000 | 61.2% | 49.7% | 23.5% | 58.1% | 94.1% | 87.5% | 1.45 | 3,812 |

"Earlier, taught" is a sample of 1,000 facts learned before the last thousand. The run continues to 20,000 facts
(record in `results/stream_q08/results.json`); this table grows as it does.

### Qwen3.5-0.8B: 10,000-fact stream and 4-way LoRA comparison

Dedicated RTX PRO 6000 Blackwell (96 GB), pre-screened 50,000-row stream from `lukasthede/WikiBigEdit` (57,344
screened, 4,790 already known, 291 locality questions; base WikiText PPL 28.89, base MMLU 48.25%). Strict 1-by-1
Sthiti (`v2.1.0`, 20 steps) stopped at 10,000 facts (record in `results/10k_q08/sthiti_results.json`):

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 58.5% | 48.6% | 25.1% | | 94.2% | 88.0% | 1.01 | 1,952 |
| 2,000 | 61.0% | 50.6% | 23.8% | 57.5% | 94.5% | 89.7% | 0.92 | 3,812 |
| 3,000 | 63.9% | 52.0% | 29.7% | 58.4% | 93.1% | 85.6% | 0.92 | 5,954 |
| 4,000 | 57.8% | 46.0% | 22.6% | 61.5% | 92.4% | 86.6% | 0.90 | 7,442 |
| 5,000 | 53.5% | 44.3% | 24.8% | 58.6% | 91.4% | 85.6% | 0.93 | 9,302 |
| 6,000 | 53.9% | 38.6% | 18.7% | 49.3% | 71.5% | 59.5% | 0.91 | 11,626 |
| 7,000 | 57.2% | 35.2% | 18.3% | 49.5% | 72.2% | 58.1% | 0.90 | 11,626 |
| 8,000 | 64.5% | 39.7% | 21.5% | 51.2% | 71.1% | 56.4% | 0.88 | 14,532 |
| 9,000 | 62.4% | 33.1% | 16.2% | 50.0% | 68.0% | 54.3% | 0.87 | 14,532 |
| 10,000 | 59.2% | 32.5% | 14.7% | 53.9% | 72.2% | 58.4% | 0.86 | 18,164 |

WikiText PPL / MMLU: 29.04 / 48.0% at 5,000 facts and 29.13 / 47.5% at 10,000 facts (base 28.89 / 48.25%).
The drop between 5,000 and 6,000 was caused by row #5483 (`subject = "What"`, matching 123/291 locality questions) plus
four other function-word subjects (`"By"`, `"Where"`, `"Who"`, `"for"`). Forgetting those five subjects on the saved
10,000-fact checkpoint restored unrelated kept from 72.2% to **87.6%** (unchanged 58.4% to **84.2%**), WikiText PPL
to **29.11**, and MMLU to **48.25%** (0.0% drop from base; record in `results/10k_q08/common_words_10k.json`).

Head-to-head against three continual LoRA baselines (`r=16, alpha=32, per=50, epochs=10, bs=16`) on the identical
10,000-fact stream (`results/10k_q08/compare_q08_10k.md`):

| method (at 10,000 facts) | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | WikiText PPL | MMLU | s per fact |
|---|---|---|---|---|---|---|---|---|---|
| base `Qwen3.5-0.8B` | | | | | 100.0% | 100.0% | 28.89 | 48.3% | |
| Sthiti (`v2.1.0`, raw) | 59.2% | 32.5% | 14.7% | 53.9% | 72.2% | 58.4% | **29.13** | 47.5% | 0.86 |
| Sthiti (-5 function words) | 31.1%* | 26.3%* | | 51.4% | **87.6%** | **84.2%** | **29.11** | **48.3%** | 0.86 |
| LoRA (`lr=2e-4, replay=0`) | 17.4% | 11.4% | 7.3% | 3.0% | 10.0% | 0.0% | 42,644.70 | 22.8% | 0.09 |
| LoRA (`lr=2e-5, replay=0`) | 39.2% | 22.8% | 9.8% | 14.0% | 37.8% | 0.0% | 46.03 | 33.5% | 0.08 |
| LoRA (`lr=2e-4, replay=16`) | **93.1%** | **78.0%** | **43.6%** | **89.4%** | 43.6% | 0.0% | 337.39 | 23.8% | 0.08 |

\*Retroactively forgetting `"What"` after 10,000 facts lowers the 9K-10K window because rows 5,484-10,000 were fitted
on top of the active `"What"` residual; refusing function words before fitting (`v2.1.1`) avoids that coupling.

### Qwen3.5-4B: 10,000-fact stream and 4-way LoRA comparison

Same setup on `Qwen/Qwen3.5-4B` (57,344 screened, 4,987 already known, 623 locality questions; base WikiText PPL 16.08,
base MMLU 70.75%; record in `results/10k_q4b/sthiti_results.json` and `results/stream_q4b/results.json`):

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 70.8% | 50.6% | 25.7% | | 98.6% | 94.4% | 2.43 | 1,952 |
| 2,000 | 71.7% | 48.6% | 22.8% | 70.5% | 99.0% | 94.5% | 2.40 | 3,812 |
| 3,000 | 71.0% | 52.2% | 27.0% | 71.0% | 97.9% | 93.7% | 2.40 | 5,954 |
| 4,000 | 65.9% | 48.4% | 23.4% | 69.6% | 98.4% | 93.6% | 2.78 | 7,442 |
| 5,000 | 63.5% | 44.3% | 23.0% | 70.1% | 97.8% | 93.6% | 3.01 | 9,302 |
| 6,000 | 61.3% | 40.4% | 21.9% | 58.3% | 71.3% | 55.5% | 2.91 | 11,626 |
| 7,000 | 73.0% | 43.8% | 21.9% | 61.3% | 70.6% | 55.1% | 2.74 | 11,626 |
| 8,000 | 76.8% | 48.4% | 23.3% | 63.8% | 71.6% | 54.9% | 2.79 | 14,532 |
| 9,000 | 75.9% | 42.0% | 19.8% | 63.6% | 71.1% | 54.6% | 2.82 | 14,532 |
| 10,000 | 75.1% | 41.7% | 18.0% | 67.8% | 71.6% | 53.9% | 2.74 | 18,164 |

WikiText PPL / MMLU: **16.0767 / 70.75%** at 5,000 facts and **16.1552 / 70.75%** at 10,000 facts (base 16.0789 /
70.75% — **0.00% MMLU drop**), with only 94 / 7,940 subjects switched off (1.18%, 3.6x fewer collisions than 0.8B).
Forgetting `"What"` alone on the saved 10,000-fact checkpoint restored unrelated kept from 71.6% to **97.4%**
(unchanged 53.9% to **92.0%**), WikiText PPL to **16.14**, and MMLU at **70.75%** (forgetting all 5 function words
`['By', 'What', 'Where', 'Who', 'for']`: 96.6% kept, 91.7% unchanged; record in `results/10k_q4b/common_words_10k.json`).

Head-to-head against the same three continual LoRA baselines (`r=16, alpha=32, per=50, epochs=10, bs=16`) on the
identical 10,000-fact `Qwen3.5-4B` stream (`results/10k_q4b/compare_q4b_10k.md`):

| method (at 10,000 facts) | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | WikiText PPL | MMLU | s per fact |
|---|---|---|---|---|---|---|---|---|---|
| base `Qwen3.5-4B` | | | | | 100.0% | 100.0% | 16.08 | 70.8% | |
| Sthiti (`v2.1.0`, raw) | 75.1% | 41.7% | 18.0% | 67.8% | 71.6% | 53.9% | **16.16** | **70.8%** | 2.74 |
| Sthiti (-`"What"` / -5 function words) | 48.1%* | 29.3%* | | 60.5% | **97.4%** | **92.0%** | **16.14** | **70.8%** | 2.74 |
| LoRA (`lr=2e-4, replay=0`) | 17.0% | 12.9% | 11.2% | 6.6% | 20.5% | 0.0% | 980.39 | 28.2% | 0.26 |
| LoRA (`lr=2e-5, replay=0`) | 40.5% | 28.5% | 16.2% | 16.7% | 24.1% | 0.0% | 18.04 | 56.5% | 0.20 |
| LoRA (`lr=2e-4, replay=16`) | **93.9%** | **86.3%** | **59.0%** | **90.9%** | 45.8% | 0.0% | 60.66 | 39.2% | 0.22 |

## Files

- `run_checks.py`: parity, save and load, learning without an answer key, and moving facts to Qwen3.5-4B.
- `run_stream.py`: the WikiBigEdit stream, checkpointed with `save_pretrained` and resumable.
- `run_lora_stream.py`: continual LoRA runner sharing `rows.jsonl` and `locality.json` with `run_stream.py`.
- `compare_streams.py`: generates side-by-side Markdown comparison tables from multiple `results.json` files.
- `verify_reload.py`: a stream's final checkpoint loaded in a fresh process answers as the model that learned it.
- `results/checks/results.json`: parity, reload, no answer key and the 4B.
- `results/stream_q08/results.json`: the upstream WikiBigEdit stream so far, with the time of every fact.
- `results/10k_q08/`: completed 10,000-fact 4-way `Qwen3.5-0.8B` records (`sthiti`, `lora_2e4`, `lora_2e5`, `lora_replay16`, `compare_q08_10k.md`, `common_words_10k.json`).
- `results/10k_q4b/`: completed 10,000-fact 4-way `Qwen3.5-4B` records (`sthiti`, `lora_2e4`, `lora_2e5`, `lora_replay16`, `compare_q4b_10k.md`, `common_words_10k.json`).
- `results/stream_q4b/results.json`: completed 10,000-fact `Qwen3.5-4B` WikiBigEdit stream.
