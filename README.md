# CRAG

[![CI](https://github.com/TushirSahu/CRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/TushirSahu/CRAG/actions/workflows/ci.yml)

**A question-answering agent that checks its evidence, and says "I don't know" when the evidence isn't there.**

Plain RAG answers from whatever its search returns, even when the search missed. This agent
grades the passages first. If they are weak, it rewrites the query and searches the web once.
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

[`eval/`](eval/README.md) compares plain RAG with this agent on 100 questions, 40 of which the
documents cannot answer. Results will be added here after the first full run.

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
