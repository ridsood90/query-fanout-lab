# query-fanout-lab

Does splitting a question across small models cost less than asking one big model?
This runs both ways on the same questions and compares tokens, a rough cost, and answer quality.
Local models through Ollama, sources from Wikipedia (no API keys).

## Two ways to answer a question

**Fan-out**
1. **Plan.** The big model (Qwen3 8B) splits the question into 2 to 5 short search queries,
   using Ollama structured output so the reply is always valid JSON.
2. **Fetch.** The queries from all questions go into one SQLite queue. N workers take one
   each, fetch the Wikipedia intro text, and a small model (Qwen3 1.7B) summarises it
   in at most 3 sentences.
3. **Collate.** The big model writes the final answer from the short summaries only.

**Baseline.** The big model alone gets the same questions and the same raw fetched text
and answers directly. Using the same sources keeps the comparison fair: the only
difference is who reads the raw text.

## System design (current state)

One Python process, one thread, `asyncio`. SQLite is the only shared state. Ollama serves both
models. Wikipedia is the only data source.

```mermaid
flowchart TD
    CH[Chat message<br/>big model rewrites follow-ups] -->|standalone question| Q
    Q[(questions)] -->|status new| P[1 Plan<br/>big model + JSON schema]
    P -->|2 to 5 queries per question| SQ[(subqueries<br/>= the work queue)]
    SQ -->|claim_subquery, atomic| W[2 Fetch workers x N]
    W -->|HTTP GET| WK[Wikipedia API]
    W <-->|same query again| MEM[(LookupCache<br/>session memory)]
    W -->|raw text| SM[small model<br/>summary]
    SM -->|summary + tokens| SQ
    SQ -->|all sub-queries of a question finished| C[3 Collate<br/>big model reads summaries]
    SQ -->|raw source_text| B[4 Baseline<br/>big model reads raw text]
    C --> M[Metrics]
    B --> M
```

### Stages

| Stage | Reads | Model | Writes | Concurrency |
|---|---|---|---|---|
| 1 Plan | questions with status `new` | big, structured JSON output | `subqueries` rows, `plan_tokens`, status `planned` (one transaction) | N at a time |
| 2 Fetch | next `pending` sub-query (a cache hit skips the fetch and the small model) | small, after the Wikipedia call | `source_text`, `summary`, `small_tokens`, status `done` or `failed` | N workers |
| 3 Collate | questions `planned` with no `pending` or `running` sub-query | big, reads summaries only | `answer`, `collate_tokens`, status `answered` | N at a time |
| 4 Baseline | `answered` questions with no baseline | big, reads the raw `source_text` | `baseline_answer`, `baseline_tokens` | N at a time |

Stages run one after another (all plans, then all fetches, and so on). Inside a stage the work
runs in parallel. Ollama needs `OLLAMA_NUM_PARALLEL` set to serve parallel requests.

### Two ways in

| Entry point | What it does |
|---|---|
| `scripts/run_fanout.py` | Batch: queues the 12 test questions in `fanout.db`, runs all four stages, prints the comparison. Resumable. |
| `scripts/chat.py` | Chat: one message at a time. Each turn uses a throw-away in-memory database and the same four stages, with the baseline only if `--compare` is set. |

Chat adds two things on top of the pipeline, both about context:
- **Rewrite step.** From the second message on, the big model sees the last 3 question/answer pairs
  (answers cut to 300 characters) and turns a follow-up into a standalone question. The pipeline
  only ever sees that standalone question, never the conversation.
- **Lookup memory.** `LookupCache` keeps the fetched text and the summary for each search query for
  the session. A repeated query costs no fetch and no small-model tokens.

### Data model (SQLite, `fanout.db`)

| Table | Fields |
|---|---|
| `questions` | `id`, `text`, `keywords` (JSON), `status` (new, planned, answered), `plan_tokens`, `plan_s`, `answer`, `collate_tokens`, `collate_s`, `baseline_answer`, `baseline_tokens`, `baseline_s` |
| `subqueries` | `id`, `question_id`, `query`, `status` (pending, running, done, failed), `source_text`, `summary`, `small_tokens`, `elapsed_s`, `error` |

Queue claim: one `UPDATE subqueries SET status='running' WHERE id = (SELECT id ... status='pending'
ORDER BY id LIMIT 1) RETURNING *`. Two workers cannot get the same row. Tested with 4 workers;
multi-process use is not tested.

### Failure handling

| What goes wrong | What happens |
|---|---|
| Planner returns bad JSON, an empty list, or times out | The whole question becomes the one sub-query; a warning is printed |
| Wikipedia call fails (after 4 retries, waiting as long as `Retry-After` says) | The sub-query is `failed` with the error; the run goes on; collate sees "(source failed)" |
| Wikipedia returns no text | The summary is "Nothing relevant." and no small-model call is made |
| Small-model call times out or errors | The sub-query is `failed`; the run goes on |
| Collate or baseline call fails | The question stays as it was and a rerun retries it |
| A lookup failed earlier in a chat | Failed lookups are never cached, so they are tried again |
| Ctrl+C or crash | Rerun without `--fresh`: sub-queries left `running` go back to `pending`; finished plans and summaries are kept |

### How the comparison is kept fair

- Baseline and fan-out use the same sub-queries and the same fetched text, so the only difference
  is who reads the raw text.
- Same `temperature 0`, thinking off, and `num_ctx 8192` on every call.
- The baseline answer and the fan-out answer use the same answer prompt.
- In chat, the baseline is charged for the rewrite step too, because it also needs the standalone question.
- The cost ratio is not fixed: the break-even ratio shows how cheap a small-model token must be
  for fan-out to win.

### Known limits

- The baseline uses the planner's sub-queries, so it benefits from planning.
- The answer score is a keyword check, and the 12 questions are short fact lookups.
- Only one page per query and 2,500 characters of its introduction are fetched.
- Token counts can be low when Ollama reuses a cached prompt.
- The 0.2 small-model cost ratio is an assumption.
- Cached summaries were written for the first question that used the query. A later question that
  needs other facts from the same page does not get them.
- Chat treats every message as a lookup, so "thanks" also goes to Wikipedia.
- Small models invent facts. In the first 2-question run the 1.7B summaries contained dates
  that were not in the source text, and the big model repeated them in the final answer.
  The "invented numbers" metric and the stricter prompts were added for this.
- No end-to-end latency per question is recorded, only the time of each stage.

### Ideas not built yet

- Compare small-model sizes (0.6B, 1.7B, 4B) on cost, score and invented numbers.
- Turn the sub-query worker into a small agent with two tools, `wiki_search` (titles and snippets)
  and `wiki_get_page` (text, with an offset), so it can correct a bad search.
- Store facts as rows (fact, source title, verbatim quote) and check that each quote appears in the
  source, which is stricter than the invented-numbers check.
- A progress printer for the batch run.

## What is measured

- Big-model tokens: fan-out (plan + collate) against baseline.
- Small-model tokens.
- `cost_units = big tokens + small tokens * ratio`. The ratio (default 0.2) is an
  assumption, about the parameter ratio of the two models, not a real price. Change it with `--ratio`.
- Invented numbers: how many summaries contain a number (2+ digits) that is not in the text they were made from. The small model should only copy facts, so such a number is a hallucination.
- Break-even ratio: `(baseline big tokens - fan-out big tokens) / small tokens`. Fan-out is cheaper
  only if a small-model token costs less than this share of a big-model token. The summary also
  shows the saving at ratios 0.2, 0.5 and 1.0, so you do not have to trust one guess.
- Score: the share of expected keywords found in the answer. It checks facts, not wording,
  so treat it as a sanity check.

## Resume

Every stage saves its result in SQLite (`fanout.db`). After Ctrl+C or a crash, rerun
without `--fresh`. Planned questions are not planned again, finished sub-queries are not
fetched again, and sub-queries that were mid-run go back to the queue.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b && ollama pull qwen3:1.7b
pytest
export WIKI_CONTACT="https://github.com/<you>/query-fanout-lab"   # or your email, see below
PYTHONPATH=src python scripts/run_fanout.py --fresh --n 2     # check the fetch works
PYTHONPATH=src python scripts/run_fanout.py --fresh --n 12    # all questions
```

Start `ollama serve` with `OLLAMA_NUM_PARALLEL=4` so the workers can run at the same time.

## Chat

```bash
PYTHONPATH=src python scripts/chat.py            # ask questions in the terminal
PYTHONPATH=src python scripts/chat.py --compare  # also run the big model alone and show its tokens
```

Every message is answered with fan-out. For each turn it prints the searches, the Wikipedia pages
it used, the answer, and the tokens, cost units and time. `--compare` adds the big model's tokens
alone, so you see the saving on that question. Each turn is appended to `chat_log.jsonl`
(question, searches, summaries, answer, tokens), so you can read the transcripts later.

Follow-ups work through a rewrite step: the big model sees the last 3 question/answer pairs
(answers cut to 300 characters) and turns "and how tall is it?" into a standalone question. That
one call is counted in the big-model tokens. The fan-out then runs on the standalone question only,
with a throw-away in-memory database per turn. Commands: `/clear` forgets the conversation,
`/quit` exits.

Memory: lookups are remembered for the session (`LookupCache`). Asking about the same pages again
reuses the fetched text and its summary, with no fetch and no small-model tokens. `--no-memory`
turns it off. The cost is quality: the remembered summary was written for the first question that
used the query, so a later question that needs other facts from the same page does not get them.
With `--compare`, the big model alone is charged for the rewrite step too, because it also needs
the standalone question.

Limits: every message is treated as a question to look up, so "thanks" or "hi" also goes to
Wikipedia. There is no memory of facts between turns beyond the rewrite step.

## Report: charts of the runs

```bash
PYTHONPATH=src python scripts/report.py fanout-1.7b.db fanout-4b.db    # any number of run databases
open report.html                                                      # or open it in a browser
```

One HTML page, no internet and no JavaScript needed. Each database is one run, with its own colour
in every chart; grey is always the big model alone. It shows:
- cost saved against the baseline for every small-token price (the break-even ratio is ringed),
- big-model tokens and small-model tokens,
- the answer score and the share of summaries with an invented number,
- tables with every number, and the score per question.

Run it again after each new run. Databases with no baseline answers are skipped.

## Wikipedia rules

Wikimedia requires every API client to send a User-Agent that says how to contact you, and asks for
at most 3 requests at the same time and for waiting as long as `Retry-After` says after a 429. Without
a contact the traffic counts as unidentified and gets a low rate limit. This project follows all three:
pass `--contact` (your repo URL or email) or set `WIKI_CONTACT`; at most 2 requests run at once even
with more workers; a 429 waits for `Retry-After`. The first 12-question run failed 26 of 36 lookups
with 429 before this was fixed, so any run that prints the "lookups failed" warning is not a fair
comparison.

## Choosing the cost ratio

The ratio is how much a small-model token costs compared with a big-model token. Two real
reference points (checked December 2026, list prices change): by size, 1.7B / 8B parameters is
about 0.2; at one hosted provider (Fireworks AI) Qwen3 1.7B was listed at $0.10 per 1M tokens and
Qwen3 8B at $0.20, which is 0.5. Prices differ a lot between providers, so only compare two
models from the same provider. Locally there is no price, only time and memory.

## Notes

- Token counts are Ollama's `prompt_eval_count + eval_count`. If the server reuses cached
  prompt tokens, the prompt count can be lower than the real prompt size.
- `--num-ctx` (default 8192) is set on every call, because the default context can silently
  cut a long prompt, which would make the baseline look better or worse than it is.
- The questions are short fact lookups. Fan-out should help most when the raw sources are long.

## Results

Setup: 12 fact questions, Wikipedia as the source, `qwen3:8b` as the big model, two small models
(`qwen3:1.7b` and `qwen3:4b-instruct`), `temperature=0`, one run each, 0 failed lookups. These charts
come from `scripts/report.py`.

![Cost saved against the price ratio](docs/report-1-cost-saved.png)

![Big-model and small-model tokens](docs/report-2-tokens.png)

![Answer score and invented numbers](docs/report-3-quality.png)

| | 1.7B | 4B instruct |
|---|---|---|
| Big-model tokens, fan-out vs baseline | 6,132 vs 18,706 (67% fewer) | 6,360 vs 18,706 (66% fewer) |
| Small-model tokens | 23,102 | 22,962 |
| Cost saved at ratio 0.2 / 0.5 / 1.0 | 42.5% / 5.5% / -56.3% | 41.4% / 4.6% / -56.8% |
| Break-even ratio | 0.54 | 0.54 |
| Answer score (baseline is 1.00) | 0.93 | 1.00 |
| Summaries with an invented number | 2 of 36 | 0 of 36 |

Full tables: [all numbers](docs/report-4-all-numbers.png) and
[score per question](docs/report-5-per-question.png).

What this shows:
- Fan-out moves the reading to the small model. The big model reads about two thirds less, but the
  small model still reads the same text, so the saving depends on the price ratio. Above a ratio of
  about 0.54 fan-out costs more than the big model alone.
- A bigger small model did not change the cost, because both read the same text. It changed quality:
  the 1.7B model missed facts on 2 of 12 questions (Everest and K2 years, the planets question) and
  invented numbers in 2 summaries; the 4B model matched the baseline on all 12.
- By size the 1.7B model is about 0.2 of the 8B model, which keeps most of the saving. The 4B model
  is about 0.5, where the saving is only about 5%. So the real trade-off is cost against accuracy.

Limits: 12 short questions, one run each. The score is a keyword check and the invented-number check
misses a real number attached to the wrong claim. The ratio is an assumption, not a measurement.

A mistake worth remembering: the first 4B run used the plain `qwen3:4b` tag, which appears to be the
thinking build, and `think=False` did not stop it. Its summaries averaged 2,646 characters (1.7B:
352) because the model wrote its reasoning into the summary, so fan-out cost more than the baseline.
Check the summary length before trusting a new small model. `qwen3:4b-instruct` fixed it.
