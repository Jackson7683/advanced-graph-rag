# advanced-graph-rag

A question-answering app built with [LangGraph](https://langchain-ai.github.io/langgraph/) and Google Gemini. It answers a question from a local knowledge base of blog articles (LLM agents, prompt engineering, adversarial attacks on LLMs), or from the web, and checks its own work along the way:

1. **Route:** decide whether the question is about the knowledge base or needs the web.
2. **Retrieve and grade:** fetch the closest chunks from a local Chroma database and drop irrelevant ones. If anything is missing, search the web with Tavily.
3. **Generate and check:** write the answer, then check it's supported by the sources and actually answers the question. If not, regenerate or search again.

For how it works (diagrams, libraries, model fallback, known limitations), see [SUMMARY.md](SUMMARY.md).

---

## Prerequisites

| What | Why | Where to get it |
|---|---|---|
| **uv** | Installs Python 3.13 and all dependencies | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |
| **Google Gemini API key** | Chat model and embeddings | [Google AI Studio](https://aistudio.google.com/apikey) (the free tier works) |
| **Tavily API key** | Web search | [tavily.com](https://tavily.com) (the free tier works) |
| Internet access | Gemini, Tavily, downloading the articles, and drawing `graph.png` | |

You don't need an OpenAI key or a Chroma account. Chroma runs locally as files in `.chroma/`.

---

## Setup

### 1. Get the code

```bash
git clone https://github.com/Jackson7683/advanced-graph-rag.git
cd advanced-graph-rag
```

### 2. Install dependencies

```bash
uv sync
```

This creates `.venv/` with Python 3.13 (from `.python-version`) and the exact versions pinned in `uv.lock`. You don't need to activate the virtual environment; prefix commands with `uv run`.

### 3. Create `.env`

Create a file named `.env` in the project root:

```bash
# Required
GOOGLE_API_KEY=your-gemini-api-key
TAVILY_API_KEY=your-tavily-api-key

# Vector database (local Chroma)
COLLECTION_NAME=rag-chroma-collection
PERSIST_DIRECTORY=.chroma

# Optional: trace runs in LangSmith
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=your-langsmith-api-key
# LANGSMITH_PROJECT=advanced-graph-rag
```

`.env` is in `.gitignore`, so your keys won't be committed. `PERSIST_DIRECTORY` is resolved from the project root, so it works whichever folder you run from.

### 4. Build the knowledge base (once)

```bash
uv run python ingestion.py
```

This downloads the three articles, splits them into 157 chunks, embeds them with Gemini, and saves them to `.chroma/`. It takes about a minute: the Gemini free tier allows 100 embedding requests per minute, so the script sends 90 chunks, waits 61 seconds, then sends the rest.

Expected output:

```
Embedded 90/157 chunks
Waiting 61s for the Gemini rate limit...
Embedded 157/157 chunks
```

Re-running it rebuilds the collection from scratch (no duplicates). You only need to re-run it if you change the articles or the chunking.

---

## Run

```bash
uv run main.py
```

`main.py` runs the graph on one question and logs each step, then prints the answer:

```
INFO graph.graph: --Routing to datasource for question: What is pizza? --
INFO graph.graph: Routing to web_search because user question is not related to vector database content
Searching the web for question: What is pizza?
---WEB SEARCH: 3 RESULTS FOUND---
Generating answer for question: What is pizza?
INFO graph.graph: Checking hallucination in generated answer for question: What is pizza?
...
Question: What is pizza?
Answer: ...
```

**To ask something else,** edit `question` in `main()` in [main.py](main.py):
- A knowledge-base question such as `"What is agent memory?"` goes router → `retrieve` → `grade_documents` → `generate`.
- An unrelated question such as `"What is pizza?"` goes router → `web_search` → `generate`.

Each run also rewrites `graph.png`, a diagram of the compiled graph.

---

## Test

```bash
uv run pytest
```

There are 9 unit tests for the router, retrieval grader, generation chain and hallucination grader in [graph/chains/tests/](graph/chains/tests/). They replace the Gemini call with a stand-in, so they make no API calls and cost nothing. They still need a `.env` with `GOOGLE_API_KEY` set, because the chains create their Gemini client when they're imported.

In VS Code, the tests also appear in the **Testing** panel. Select the `.venv` interpreter with **Python: Select Interpreter** if they don't.

---

## Project layout

```
.
├── main.py                 # Run the graph on a question
├── ingestion.py            # Build the Chroma vector store; provides the retriever
├── graph/
│   ├── graph.py            # LangGraph wiring and the three routers
│   ├── state.py            # GraphState shared by all nodes
│   ├── consts.py           # Node names
│   ├── nodes/              # retrieve, grade_documents, web_search, generate
│   └── chains/             # LLM chains: router, graders, generation
│       ├── llm.py          # Shared Gemini model: retries, timeout, fallback
│       └── tests/          # Unit tests
├── docs/diagrams/          # Diagrams used in SUMMARY.md
├── SUMMARY.md              # Architecture, libraries, changelog, production notes
└── pyproject.toml / uv.lock
```

---

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `uv sync` fails building `onnxruntime`, `llvmlite` or `cryptography` | Newer versions have no pre-built package for Intel Macs. `pyproject.toml` already caps them (`[tool.uv]`). If you change those settings, keep the caps or use an Apple Silicon Mac, Linux or Docker. |
| `429 RESOURCE_EXHAUSTED` | You've hit a Gemini free-tier limit. Wait a minute (per-minute limit) or until the next day (daily limit). Each question makes 4 to 7 chat calls, plus more if the answer check loops. |
| `503 UNAVAILABLE` "experiencing high demand" | Google is overloaded. The app retries once and then switches to `gemini-3.5-flash-lite` (see `graph/chains/llm.py`). If both fail, try again later. |
| Answer is "I don't know" and 0 documents were used | The vector store is empty. Run `uv run python ingestion.py` first. |
| `GraphRecursionError` | The answer kept failing the hallucination or usefulness check. The loops have no limit yet (see [SUMMARY.md](SUMMARY.md#4-known-limitations)). Try rephrasing the question. |
| Importing the graph fails with a `mermaid.ink` error | `graph/graph.py` draws `graph.png` through the mermaid.ink web service on import, so it needs internet access. |
| `Missing credentials` or `GOOGLE_API_KEY` errors | `.env` is missing or not in the project root. |
| Warning that `VIRTUAL_ENV` doesn't match the project environment | Another environment (for example conda) is active. Run `deactivate` or open a new terminal. |
