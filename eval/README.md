# Benchmark

Compares three systems that share the same model and retriever:

- `plain`: search once, then answer or say the answer isn't there.
- `crag`: grade the passages, and rewrite and search again once if they are weak.
- `crag_trust`: the same, then check every claim and refuse poorly supported answers.

## Run it

```bash
uv run --group eval python -m eval.run --split dev    # 20 questions, for tuning
uv run --group eval python -m eval.run --split test   # 100 questions, for reporting
```

You need `GOOGLE_API_KEY` in `.env`. The first run downloads and indexes 609 news articles,
which takes a few minutes. Every model reply is saved in `.data/eval_cache.jsonl`. If you hit
a quota, rerun the same command and it continues where it stopped.

## What it measures

The test split has 60 questions whose answer is in the articles and 40 that the articles
cannot answer. For the second group, the right response is "I don't know". Prompts and
settings are tuned on the 20 dev questions only.

- Each search returns 10 passages. After a second search, `crag` and `crag_trust` can answer from
  up to 20, while `plain` always uses 10.
- Answers are scored by matching the short reference answer, not by a second model.
- Latency is model time plus search time. Saved replies keep their original model time,
  and waiting for rate limits is not counted.
- Intervals are 95% Wilson intervals. With 100 questions they are wide.
- Web search is off, because the dataset defines "unanswerable" relative to its own articles
  and live search results change. The benchmark does **not** measure the web fallback.

## Data

Questions are sampled from [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG)
by Yixuan Tang and Yi Yang, licensed under
[ODC-BY](https://opendatacommons.org/licenses/by/1-0/). `python -m eval.data` recreates
`questions.jsonl`.
