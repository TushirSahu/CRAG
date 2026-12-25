# CRAG

[![CI](https://github.com/TushirSahu/CRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/TushirSahu/CRAG/actions/workflows/ci.yml)

**A question-answering agent that checks its evidence, and says "I don't know" when the evidence isn't there.**

Plain RAG searches once and has to work with whatever comes back. This agent grades the
passages first. If they are weak, it rewrites the query and searches the web once.
Then it checks every claim in its answer against the sources, and refuses to answer if too few
are supported.

![The demo answers one question using web search, then declines another because no evidence exists](docs/images/demo.gif)

*Recorded runs replayed in the demo.*

## How it works

```mermaid
flowchart LR
    Q([Question]) --> R[Search documents] --> G{Useful passages?}
    G -->|yes| A[Write answer] --> V{Claims supported?}
    V -->|yes| O([Answer, sources, trust score])
    G -->|no| W[Rewrite query, search web]
    V -->|no| W
    W --> G
    G -->|still no| N([I don't know])
    V -->|still no| N
```

The agent gets one second chance per question, whichever check fails first. If the claim check
itself breaks, the answer is shown but marked as unverified.

## Benchmark

I compared plain RAG with this agent on 100 questions about news articles, 40 of which the
articles cannot answer. All systems share the same model and search, and web search is off.

![Correct, declined and wrong answers for the three systems](eval/results/chart.png)

| | Correct, of 60 answerable | Declined, of 40 unanswerable | Median time | Model calls |
|---|---|---|---|---|
| Plain RAG | 24 (40%) | 39 | 1.3 s | 1.0 |
| CRAG | 28 (47%) | 39 | 5.1 s | 3.1 |
| CRAG + trust check | 26 (43%) | 39 | 5.7 s | 3.5 |

- **Grading and retrying may help, but this test can't prove it.** CRAG got 7 questions right
  that plain RAG missed, and missed 3 that plain RAG got. A gap that size can be chance
  (exact McNemar test, p = 0.34).
- **The trust check did not pay off here.** It removed no wrong answers and turned two correct
  ones into "I don't know".
- **Plain RAG was already good at declining.** Told that it may say the answer isn't there, it
  did so on 39 of 40 unanswerable questions, the same as the agent.
- **The extra checks take about four times as long.**

Few answers were wrong, so there was little for the trust check to catch. See the
[method](eval/README.md), [every answer](eval/results/test.json), and a
[scoring audit](eval/results/audit.md) that found two scorer mistakes; fixing them would not
change the gaps in correct answers.

## Run it locally

You need [uv](https://docs.astral.sh/uv/), a [Gemini key](https://aistudio.google.com/), and a
[Tavily key](https://tavily.com/).

```bash
git clone https://github.com/TushirSahu/CRAG.git
cd CRAG
cp .env.example .env          # add your two keys
uv run streamlit run app.py   # demo over five RAG papers
```

Use your own documents through the API:

```bash
uv run python -m crag.ingest paper.pdf notes.md
uv run uvicorn crag.api:app
curl localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "..."}'
```

Run the tests, which need no keys:

```bash
uv run pytest
```

## Design decisions

- **One retry, not a loop.** Cost and latency stay bounded, and a question the sources can't
  answer ends in "I don't know" instead of more searching.
- **Hybrid search.** LanceDB combines keyword and vector search, so exact names and paraphrases
  both match. It runs inside the app with no server.
- **The trust score is a ratio, not a feeling.** It is the share of claims the sources support,
  rather than a number the model makes up about its own confidence.
- **Small footprint.** Embeddings run on ONNX, not PyTorch, so the demo fits on free hosting.
- **Web pages are untrusted.** Prompts mark retrieved text as data, and the demo shows it as
  plain text. This lowers the risk of prompt injection but does not remove it.

## Limitations

- The same model writes the answer and checks it, so the two can share blind spots.
- Scanned PDFs need OCR first. Tables and figures are read as plain text.
- The benchmark does not measure the web search fallback.

## Code map

| Path | What it does |
|---|---|
| `src/crag/agent.py` | The flow above, as a LangGraph graph |
| `src/crag/trust.py` | Checks claims against the sources |
| `src/crag/store.py`, `ingest.py` | Hybrid search and document loading |
| `app.py`, `src/crag/api.py` | Streamlit demo and FastAPI service |
| `eval/` | Benchmark |

Sample papers are listed with their licences in [`data/sample/SOURCES.md`](data/sample/SOURCES.md).
Code is under the [MIT licence](LICENSE).
