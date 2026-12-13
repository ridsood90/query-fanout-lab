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

## What is measured

- Big-model tokens: fan-out (plan + collate) against baseline.
- Small-model tokens.
- `cost_units = big tokens + small tokens * ratio`. The ratio (default 0.2) is an
  assumption, about the parameter ratio of the two models, not a real price. Change it with `--ratio`.
- Invented numbers: how many summaries contain a number (2+ digits) that is not in the text they were made from. The small model should only copy facts, so such a number is a hallucination.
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
PYTHONPATH=src python scripts/run_fanout.py --fresh --n 2     # check the fetch works
PYTHONPATH=src python scripts/run_fanout.py --fresh --n 12    # all questions
```

Start `ollama serve` with `OLLAMA_NUM_PARALLEL=4` so the workers can run at the same time.

## Notes

- Token counts are Ollama's `prompt_eval_count + eval_count`. If the server reuses cached
  prompt tokens, the prompt count can be lower than the real prompt size.
- `--num-ctx` (default 8192) is set on every call, because the default context can silently
  cut a long prompt, which would make the baseline look better or worse than it is.
- The questions are short fact lookups. Fan-out should help most when the raw sources are long.

## Results

To be filled in after the first runs.
