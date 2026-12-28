# LoCoMo benchmark: method and results

This folder documents the December 2026 LoCoMo run of ChatSorter and holds the harness that produced it. The same
results are summarised on the ChatSorter website.

LoCoMo tests long-term conversation memory: a system reads long, multi-session conversations, then is asked questions
about them (Maharana et al., 2024). The dataset is not included here. Get it from its authors and follow its terms.

## How a question gets scored

1. **Ingest:** ChatSorter reads the conversation and builds its memory, using Gemma 3 12B running locally.
2. **Retrieve:** the question is searched against that memory. The top 50 and the top 200 memories are kept.
3. **Answer:** `gpt-6-luna` reads the retrieved memories and writes the answer.
4. **Judge:** a judge model compares the answer to the gold answer. We used `gpt-6-luna` with the standard prompt
   (Mem0's judge prompt, copied verbatim) and `gpt-6-sol` with a strict prompt we wrote.

Only steps 1 and 2 are ChatSorter. Steps 3 and 4 are OpenAI models, so the score depends on them too.

## Results

One run, 10 conversations, 1,540 questions in categories 1 to 4 (the adversarial category was not run). Every answer
was written by `gpt-6-luna`. Two judge setups each scored the same 3,080 answers: 1,540 questions at two retrieval
depths.

| Overall score | Top 50 memories | Top 200 memories |
|---|---|---|
| `gpt-6-luna` judge, standard prompt | **86.6%** | **90.8%** |
| `gpt-6-sol` judge, strict prompt | **64.9%** | **70.6%** |

### Every LoCoMo run

In all four December 2026 rows, `gpt-6-luna` wrote the answers. The two rows marked "conversation 0 only" are a small test on a single conversation (152 questions), run before the full set.

| Run | Questions | Judged by | Judge prompt | Top 50 | Top 200 |
|---|---|---|---|---|---|
| Full set, Luna judge | 1,540 | `gpt-6-luna` | Standard | 86.6% | 90.8% |
| Full set, Sol judge | 1,540 | `gpt-6-sol` | Strict | 64.9% | 70.6% |
| Conversation 0 only, Luna judge | 152 (conversation 0) | `gpt-6-luna` | Standard | 88.2% | 90.1% |
| Conversation 0 only, Sol judge | 152 (conversation 0) | `gpt-6-sol` | Standard | 88.2% | 90.8% |
| Summer 2026 runs 1 to 5 | superseded | local Gemma 4B and 12B | | n/a | n/a |

Standard is Mem0's judge prompt, copied verbatim. Strict is `JUDGE_PROMPT_STRICT` in `benchmark.py`.

### Breakdown by category: what the strict setup took away

| Category | Questions | Top 200: Luna, standard | Top 200: Sol, strict | Points lost | Top 50: Luna, standard | Top 50: Sol, strict | Points lost |
|---|---|---|---|---|---|---|---|
| Multi-hop | 282 | 92.9% | 54.3% | 38.6 | 88.7% | 46.8% | 41.9 |
| Temporal | 321 | 93.5% | 78.8% | 14.7 | 89.1% | 74.5% | 14.6 |
| Open-domain | 96 | 70.8% | 50.0% | 20.8 | 67.7% | 45.8% | 21.9 |
| Single-hop | 841 | 91.3% | 75.3% | 16.0 | 87.0% | 69.6% | 17.4 |
| **Overall** | **1,540** | **90.8%** | **70.6%** | **20.2** | **86.6%** | **64.9%** | **21.7** |

Top 50 and top 200 are how many retrieved memories the answer model was shown. The strict setup costs the most on
multi-hop questions and the least on temporal ones. Multi-hop answers are often lists, and the strict prompt requires
every item. Open-domain is the weakest category under both setups.

### Judging matrix: which judge, which prompt

Overall score on Luna's answers, shown as top 200 / top 50. Two cells of the full-set grid were not run.

| Judge model | Standard prompt | Strict prompt |
|---|---|---|
| **Full set, 1,540 questions** | | |
| `gpt-6-luna` | **90.8% / 86.6%** | not run |
| `gpt-6-sol` | not run | **70.6% / 64.9%** |
| **Conversation 0 only (small test before the full run), 152 questions** | | |
| `gpt-6-luna` | 90.1% / 88.2% | not run |
| `gpt-6-sol` | 90.8% / 88.2% | not run |

**What the filled cells show.** In the conversation 0 test, swapping the judge model under the same standard prompt changed the score
by less than 1 point, and 99.0% of the individual verdicts matched. On the full set, moving from Luna with the standard
prompt to Sol with the strict prompt cost 20.2 points at top 200. Put together, most of that drop comes from the prompt,
not from which model judged.

**What they don't show.** This is evidence, not proof. The model comparison is one conversation, and we did not run the
strict prompt with `gpt-6-luna` or the standard prompt with `gpt-6-sol` on the full set.

## How it was run

- **Memory engine:** ChatSorter, run locally, with Gemma 3 12B (Unsloth `UD-Q3_K_XL` quantization) for summaries and
  fact extraction and `nomic-embed-text` for embeddings.
- **Retrieval:** every question was searched once with the top 200 memories saved. The top 50 and top 200 cutoffs are
  slices of that one search.
- **Answer model:** `gpt-6-luna` at its default reasoning effort, through the OpenAI Batch API (two answers that a batch
  could not finish were made with ordinary API calls). The answer prompt is Mem0's, copied verbatim, with one
  deviation: it asks the model to end with a line starting `ANSWER:`, and the judge sees only the text after it.
- **Standard-prompt judge:** Mem0's judge prompt, copied verbatim, run with `gpt-6-luna` at low reasoning effort. This
  is the same model that wrote the answers.
- **Strict judge:** a prompt written for this test (`JUDGE_PROMPT_STRICT` in `benchmark.py`). Every item in the gold
  answer is required, named specifics must match, a gold date given to the day must match to the day, answers that
  hedge or say the information is missing are wrong, and there is no partial credit. Run with `gpt-6-sol` at low
  reasoning effort, a different and stronger model than the one that answered.

The answer and standard-judge prompts come from Mem0's published evaluation code and remain Mem0's.

## Integrity notes

The harness ends with an integrity check that marks a run INVALID for reasons such as failed ingests, degraded
searches or too many answers without a final-answer line. Both judge runs print INVALID for one reason:

- 210 of the 3,080 answers (6.8%) have no `ANSWER:` line, so the judge read the model's whole reply. The check allows
  at most 2%.
- Those answers are typically one sentence (median about 125 characters, against about 87 for the rest) that skipped
  the prefix. Under the strict judge they scored lower than the rest, so including them did not raise the score.
  Counting every one of them as wrong would put the strict score at 63.1% (top 50) and 67.7% (top 200).
- The same worst case was not computed for the standard-prompt judge.

We left the 2% rule unchanged instead of loosening it after seeing the result.

## Limitations

- One run on our own harness. No repeats, no confidence intervals, no third-party audit.
- Judges are language models. The strict prompt may fail answers that are more specific than the gold answer, and it
  was not tuned on this data. We did not change it after seeing results.
- The memory engine is a small quantized open-weight model. Scores depend heavily on the engine, the answer model and
  the judge, so they are not comparable with other systems' published numbers.

## Files in this folder

| File | What it is |
|---|---|
| `benchmark.py` | The harness: ingest, retrieve, answer, judge and report stages, the prompts, and the integrity check. |

## What is not here

- The LoCoMo dataset, and the saved retrieval, answers and judgments, because they contain dataset text.
- The ChatSorter server. The harness calls it over HTTP (`/ingest`, `/ingest/status`, `/search`, `/health`) with a
  key in `CHATSORTER_API_KEY`. That server is not part of this repository, so ingest and retrieval cannot be repeated
  from this repository alone. The answer, judge and report stages need only the saved retrieval file and an OpenAI key.

## Running the stages

Needs Python 3.10+ and `requests`. Keys go in environment variables (Windows CMD shown):

```
set CHATSORTER_API_KEY=...
set OPENAI_API_KEY=...
python benchmark.py ingest   --data locomo10.json --all --run-id gemma_full_r1 --out results_full_r1 --chatsorter-url <server>
python benchmark.py retrieve --data locomo10.json --all --run-id gemma_full_r1 --out results_full_r1 --chatsorter-url <server> --top-k 200
python benchmark.py answer   --data locomo10.json --all --run-id gemma_full_r1 --out results_full_r1 --backend openai-batch --answer-model gpt-6-luna --top-k 200 --cutoffs 50,200 --yes
```

Strict judge (rerun the same command until it says everything is collected):

```
python benchmark.py judge --data locomo10.json --all --run-id gemma_full_r1 --out results_full_r1 --backend openai-batch --judge-model gpt-6-sol --reasoning-effort low --judge-style strict --top-k 200 --cutoffs 50,200 --batch-size 300 --no-wait --yes
python benchmark.py report --data locomo10.json --all --run-id gemma_full_r1 --out results_full_r1 --top-k 200 --cutoffs 50,200 --answer-model gpt-6-luna --judge-model gpt-6-sol --reasoning-effort low --judge-style strict
```

Standard-prompt judge: the same two commands with `--judge-model gpt-6-luna --judge-style lenient`.

Run `python benchmark.py --help` for every option. Model names are the IDs available to our OpenAI account; use
`python benchmark.py models` to list yours.

## Earlier results

LoCoMo figures published on the ChatSorter website before December 2026 used small local models as judges. They are
superseded by this run and kept only as an archive on the website.
