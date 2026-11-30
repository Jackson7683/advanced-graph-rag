# advanced-graph-rag: Project Summary

A question-answering app built with **Adaptive RAG**, **Corrective RAG** and **Self-RAG** (retrieval-augmented generation). It answers questions from a local knowledge base of blog articles, or from the web, and checks its work at three points:

- **Before searching (Adaptive RAG):** an LLM router decides whether the question is about the knowledge base. If not, the app goes straight to web search.
- **Before answering (Corrective RAG):** an LLM grades each retrieved document for relevance. If the knowledge base can't cover the question, the app searches the web.
- **After answering (Self-RAG):** an LLM checks that the answer is supported by the documents (no hallucination) and that it actually addresses the question. If not, the graph generates again or searches the web.

- **Knowledge base:** three of Lilian Weng's blog posts (LLM agents, prompt engineering, adversarial attacks on LLMs), split into 157 chunks.
- **Models:** Google Gemini for both embeddings and chat, set up in one place with capped retries, a timeout and a fallback model (see [2.6](#26-model-setup-retries-timeout-and-fallback)). The project doesn't use OpenAI.
- **Entry points:** `uv run python ingestion.py` builds the vector store. `uv run main.py` runs the graph on a question. See [README.md](README.md) for setup.

---

## 1. Frameworks and libraries

### Core runtime

| Library | What it does in this repo | Where |
|---|---|---|
| **LangGraph** | Defines the workflow as a state machine: four nodes, a shared `GraphState`, a conditional entry point (the router), and two conditional routers. One router picks web search or generation, and the other checks the generated answer and can loop back. | `graph/graph.py`, `graph/state.py` |
| **LangChain (core)** | Building blocks for the chains: prompt templates, the `\|` pipe syntax for chaining steps, `Document` objects, output parsers, and `with_fallbacks()` for the backup model. | `graph/chains/*.py` |
| **langchain-google-genai** | Gemini models. `gemini-3.5-flash` (with `gemini-3.5-flash-lite` as fallback) routes the question, grades documents, generates the answer, and grades the answer. `gemini-embedding-001` turns text into 3,072-dimension vectors. | `graph/chains/llm.py`, `ingestion.py` |
| **langchain-chroma** / **chromadb** | Local, open-source vector database. Stores chunk embeddings on disk in `.chroma/` and returns the top 3 most similar chunks for a question. No account or credits needed. | `ingestion.py` |
| **langchain-tavily** | Tavily web search API. Fetches the top 3 web results when the question is off-topic for the knowledge base, when the local documents aren't enough, or when an answer isn't helpful. | `graph/nodes/web_search.py` |
| **langchain-unstructured** / **unstructured** | Downloads the blog pages and extracts clean text from their HTML. | `ingestion.py` |
| **langchain-text-splitters** | Splits the articles into chunks of about 250 tokens, counting tokens with `tiktoken`. | `ingestion.py` |
| **Pydantic** | Defines each chain's structured output, so the LLM returns a typed value instead of free text: `RouterQuery.datasource` (`"vector_db"` or `"web_search"` only), `GradeDocument.is_relevant`, `GradeHallucinations.is_grounded`, `GradeAnswer.is_helpful`. | `graph/chains/router.py`, `graph/chains/*_grader.py` |
| **python-dotenv** | Loads API keys and settings from `.env`. | `main.py`, `ingestion.py`, `conftest.py` |

### Developer tooling

| Tool | Usage |
|---|---|
| **uv** | Manages packages and the virtual environment. `uv.lock` pins exact versions. `[tool.uv]` caps a few native packages so they install on Intel Macs. |
| **pytest** | 9 unit tests in `graph/chains/tests/` for the router, retrieval grader, generation chain and hallucination grader. A stand-in replaces the LLM, so the tests make no API calls. |
| **black** / **isort** | Code formatting and import sorting. |

### Configuration (`.env`)

| Variable | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini chat and embeddings |
| `TAVILY_API_KEY` | Web search |
| `COLLECTION_NAME` | Chroma collection name (`rag-chroma-collection`) |
| `PERSIST_DIRECTORY` | Chroma folder, resolved from the project root (`.chroma`) |
| `LANGSMITH_*` | Optional tracing of chain and graph runs in LangSmith |

Model names, retry count and timeout are constants in `graph/chains/llm.py`, not `.env` settings.

---

## 2. How it works

> Diagrams are rendered images in `docs/diagrams/`. After editing a diagram's Mermaid source, re-render its PNG (for example at https://mermaid.live) so the image stays in sync.

The app has two separate flows:

1. **Ingestion** (offline, run once): builds the vector store.
2. **Query** (each question): runs the LangGraph workflow.

### 2.1 Ingestion flow (`ingestion.py`)

![Ingestion flow](docs/diagrams/ingestion-flow.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    A[3 blog URLs] -->|UnstructuredLoader| B[Raw documents]
    B -->|RecursiveCharacterTextSplitter<br/>~250 tokens, no overlap| C[157 chunks]
    C -->|reset_collection| D[(Chroma<br/>.chroma/)]
    C -->|batches of 90,<br/>61s pause between| E[Gemini embeddings<br/>gemini-embedding-001]
    E -->|3072-dim vectors| D
```

</details>

Each run clears the collection first, so re-running ingestion never stores duplicate chunks. Embedding happens in batches because the Gemini free tier allows 100 embedding requests per minute.

### 2.2 Query flow: the LangGraph workflow

![Query flow](docs/diagrams/query-flow.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
    START([START]) --> RT{route_to_datasource<br/>router_chain:<br/>vector_db or web_search?}
    RT -->|"vector_db: about agents, prompting,<br/>adversarial attacks"| R[retrieve<br/>top-3 chunks from Chroma]
    RT -->|"web_search: anything else"| W[web_search<br/>Tavily top-3 results]
    R --> G[grade_documents<br/>Gemini grades each chunk:<br/>relevant? true / false]
    G --> D{decide_to_generate<br/>should_web_search?}
    D -->|"No: all chunks relevant"| GEN[generate<br/>Gemini answers from context]
    D -->|"Yes: any chunk irrelevant<br/>or none left"| W
    W -->|"adds 1 web Document<br/>to the documents"| GEN
    GEN --> C{grade_generation_grounded_in_<br/>documents_and_question}
    C -->|"hallucination:<br/>answer not grounded"| GEN
    C -->|"not helpful:<br/>grounded but off-question"| W
    C -->|"helpful"| END([END])
```

</details>

LangGraph's own drawing of the compiled graph (`graph.png`, regenerated each time `graph/graph.py` is imported):

<img src="graph.png" alt="Compiled LangGraph workflow" width="320">

**The three decision points** in `graph/graph.py`:

| Router | When | Chain | Result → next node |
|---|---|---|---|
| `route_to_datasource` (conditional entry point) | Start of every question | `router_chain` → `RouterQuery.datasource` | `"vector_db"` → `retrieve`; `"web_search"` → `web_search` |
| `decide_to_generate` | After `grade_documents` | none (reads `should_web_search`) | `True` → `web_search`; `False` → `generate` |
| `grade_generation_grounded_in_documents_and_question` | After every `generate` | `hallucination_grader_chain` → `bool`, then `answer_grader_chain` → `GradeAnswer.is_helpful` | not grounded → `"hallucination"` → `generate`; grounded but not helpful → `"not helpful"` → `web_search`; both pass → `"helpful"` → END |

The router's labels (`"vector_db"`, `"web_search"`) are not node names. `route_to_datasource` maps `"vector_db"` to the `retrieve` node.

**Web-only questions skip grading.** When the router picks `web_search`, the web results go straight to `generate`, and only the answer check runs on them. Example: "What is pizza?" (the question currently in `main.py`) goes router → `web_search` → `generate` → answer check.

> **Warning: the two loops after `generate` have no limit yet.** If an answer keeps failing a check, the graph repeats until LangGraph stops it at 25 steps with a `GraphRecursionError`, making several Gemini calls on each pass. See [known limitations](#4-known-limitations).

### 2.3 State passed between nodes (`GraphState`)

| Field | Type | Set by | Meaning |
|---|---|---|---|
| `question` | `str` | caller (`main.py`) | The user's question. Every node returns it unchanged, for readability and debugging. |
| `documents` | `List[Document]` | `retrieve`, `grade_documents`, `web_search` | Context for the answer. `grade_documents` removes irrelevant chunks, and `web_search` adds one combined web result. When the router goes straight to `web_search`, the list starts empty and holds only the web result. |
| `should_web_search` | `bool` | `grade_documents` | `True` if any chunk was irrelevant, or if no relevant chunks are left. |
| `generated_answer` | `str` | `generate` | The answer. The answer check reads it to decide whether to finish, regenerate or search. |

The router's decision is not stored in the state; it only picks the first node.

### 2.4 Request sequence (example: "What is agent memory?")

![Request sequence](docs/diagrams/request-sequence.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant M as main.py
    participant LG as LangGraph app
    participant C as Chroma (local)
    participant GE as Gemini embeddings
    participant GC as Gemini chat (with fallback)
    participant T as Tavily

    M->>LG: invoke({question})
    LG->>GC: route question (structured output)
    GC-->>LG: datasource
    alt datasource = vector_db
        LG->>GE: embed question
        LG->>C: similarity search (k=3)
        C-->>LG: 3 chunks
        loop each chunk
            LG->>GC: grade relevance (structured output)
            GC-->>LG: is_relevant
        end
        opt any irrelevant or none left
            LG->>T: search(question, max_results=3)
            T-->>LG: web results -> 1 Document
        end
    else datasource = web_search
        LG->>T: search(question, max_results=3)
        T-->>LG: web results -> 1 Document
    end
    loop until helpful (no limit yet)
        LG->>GC: generate(question, context)
        GC-->>LG: answer
        LG->>GC: hallucination check (documents, answer)
        GC-->>LG: is_grounded
        opt grounded
            LG->>GC: answer check (question, answer)
            GC-->>LG: is_helpful
        end
        opt not helpful
            LG->>T: search again
            T-->>LG: 1 more Document
        end
    end
    LG-->>M: {question, documents, generated_answer}
```

</details>

**Calls per question, best case** (no loops):

| Route | Gemini chat calls | Other calls |
|---|---|---|
| `vector_db`, all chunks relevant | **7**: 1 route, 3 relevance grades, 1 generation, 1 hallucination check, 1 answer check | 1 embedding |
| `web_search` | **4**: 1 route, 1 generation, 1 hallucination check, 1 answer check | 1 Tavily search |

Each loop adds 2 or 3 more chat calls, plus a Tavily search when the answer wasn't helpful.

### 2.5 Architecture

![Architecture](docs/diagrams/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    subgraph Entry["Entry points"]
        MAIN[main.py<br/>run a question + logging]
        ING[ingestion.py<br/>build the vector store]
    end

    subgraph Graph["graph/ (LangGraph package)"]
        GRAPH[graph.py<br/>StateGraph wiring +<br/>3 routers]
        STATE[state.py<br/>GraphState]
        CONSTS[consts.py<br/>node names]
        subgraph Nodes["nodes/"]
            N1[retrieve.py]
            N2[grade_documents.py]
            N3[web_search.py]
            N4[generate.py]
        end
        subgraph Chains["chains/"]
            C0[router.py<br/>-> RouterQuery]
            C1[retrieval_grader.py<br/>-> bool]
            C2[generation.py<br/>-> str]
            C3[hallucination_grader.py<br/>-> bool]
            C4[answer_grader.py<br/>-> GradeAnswer]
            LLM[llm.py<br/>shared Gemini model:<br/>retries, timeout, fallback]
            TESTS[tests/test_chains.py]
        end
    end

    subgraph External["External services"]
        GEM[Google Gemini API<br/>chat + embeddings]
        TAV[Tavily Search API]
        WEB[Blog pages]
    end

    DB[(Chroma<br/>local .chroma/)]

    MAIN --> GRAPH
    GRAPH --> Nodes
    GRAPH --> STATE
    GRAPH --> CONSTS
    GRAPH -->|entry route| C0
    GRAPH -->|answer check| C3
    GRAPH -->|answer check| C4
    N1 -->|retriever| ING
    N2 --> C1
    N4 --> C2
    N3 --> TAV
    C0 --> LLM
    C1 --> LLM
    C2 --> LLM
    C3 --> LLM
    C4 --> LLM
    LLM --> GEM
    ING --> DB
    ING --> GEM
    ING --> WEB
```

</details>

**Layers:**
- **Entry points:** `main.py` runs a query, and `ingestion.py` builds the store and also provides the shared `retriever`.
- **Orchestration:** `graph/graph.py` wires the nodes together and holds the three routers, and `graph/state.py` defines the state passed between them.
- **Nodes:** each node reads the state, does one step, and returns a partial state update.
- **Chains:** the LLM logic (prompt, model, parser), kept separate from the nodes so it can be unit-tested without the graph. Every chain variable ends in `_chain` except `retrieval_grader`.
- **Model setup:** `graph/chains/llm.py` is the only place that creates a chat model. Every chain gets its model from there.

### 2.6 Model setup: retries, timeout and fallback

All chat models come from `graph/chains/llm.py`:

| Setting | Value | Why |
|---|---|---|
| `PRIMARY_MODEL` | `gemini-3.5-flash` | Main model for routing, grading and generation. |
| `FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Used only when the primary model fails, for example `503` "high demand". |
| `MAX_RETRIES` | `2` per model | The client default is 6 attempts per call with growing waits, which multiplied requests against the quota. |
| `TIMEOUT_SECONDS` | `60` | The client default is no timeout, so a stuck request could hang a run. |
| `temperature` | `0` | Repeatable routes, grades and answers. |

Two helpers expose it:
- `get_llm()`: text output, used by `generation.py`.
- `get_structured_llm(schema)`: structured output, used by the router and the three graders. Structured output is applied to each model *before* the fallback is added, because a model with fallbacks no longer supports `with_structured_output`.

![Fallback mechanism](docs/diagrams/fallback.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    CALL[Chain calls the model] --> P1[gemini-3.5-flash<br/>attempt 1]
    P1 -->|success| OK([Result])
    P1 -->|"error (e.g. 503, 429, timeout)"| P2[gemini-3.5-flash<br/>attempt 2]
    P2 -->|success| OK
    P2 -->|error| F1[gemini-3.5-flash-lite<br/>attempt 1]
    F1 -->|success| OK
    F1 -->|error| F2[gemini-3.5-flash-lite<br/>attempt 2]
    F2 -->|success| OK
    F2 -->|error| ERR([Error raised<br/>to the graph])
```

</details>

**Why the fallback exists:** the primary model is a shared, rate-limited service. During development it returned `503` "This model is currently experiencing high demand" for minutes at a time, and each question makes 4 to 7 chat calls even without loops, so one overloaded model failed the whole question. Falling back to a lighter model keeps the pipeline answering during those spikes.

**Measured effect:** against a local test server that always returns `503`:

| | Requests for one failing call | Time before giving up |
|---|---|---|
| Before (client defaults) | 6 | 33 s |
| After (`llm.py`) | 4 (2 Flash + 2 Flash-Lite) | about 4 s |

**Engineering risks of the fallback** (also documented in `llm.py`):
1. **Silent quality drop:** the smaller model can route, grade and answer less accurately, and nothing in the result says which model produced it.
2. **Inconsistent results:** calls in the same run can be answered by different models, so the same question can route differently between runs, even with temperature 0.
3. **A decision can change the route:** the router's and graders' results pick the next node, so a decision from the fallback model can send a question to the web instead of the knowledge base, or trigger regeneration, not just change wording.
4. **Hidden failures:** `with_fallbacks()` catches every exception by default, so a bad API key, an invalid request or a parsing error on the primary model is also retried on the fallback, hiding the real error.
5. **More requests per failing call:** up to 4, all on the same API key and quota. Falling back does not fix a `429` quota problem.
6. **Shared outages:** both models come from the same provider, so the fallback does not help during a Gemini-wide outage or with an expired key.

---

## 3. Changelog

### Current update: question router (Adaptive RAG)

Changes since commit `895ce76` ("add hallucination and usefulness reflection"):

**New: question router**
- `graph/chains/router.py`: `router_chain` (prompt → Gemini → `RouterQuery`). `RouterQuery.datasource` accepts only `"web_search"` or `"vector_db"`. A `question` field was dropped, because the graph already has the question in its state and the prompt asks for the datasource only.
- `graph/graph.py`: new `route_to_datasource` router, wired with `set_conditional_entry_point` so each question starts at `retrieve` (`"vector_db"`) or `web_search` (`"web_search"`). It replaces the fixed `set_entry_point(RETRIEVE)`. Fixes made while wiring it:
  - The import is `router_chain`. It was `router`, which doesn't exist and raised `ImportError: cannot import name 'router'`.
  - It reads `.datasource` from the result. Comparing the `RouterQuery` object to `"web_search"` was always `False`, so every question would have gone to `retrieve`.
  - The docstring now says the router returns `web_search` or `retrieve`.

**Renamed**
- The hallucination grader chain is now `hallucination_grader_chain` (was `hallucination_grader`), matching `generation_chain`, `answer_grader_chain` and `router_chain`. The file is still `graph/chains/hallucination_grader.py`. Updated in `graph.py`, the tests and this summary.

**Tests**
- Three router tests in `graph/chains/tests/test_chains.py`: a knowledge-base question routes to `vector_db`, an unrelated question routes to `web_search`, and `RouterQuery` rejects an unknown datasource such as `"google"`. 9 tests in total, all passing.

**Other**
- `main.py`: the sample question is now "What is pizza?", which takes the `web_search` route.
- `graph.png` and the query-flow, request-sequence and architecture diagrams show the router.
- `README.md`: setup and run instructions.

### `895ce76`: add hallucination and usefulness reflection

- `hallucination_grader.py`: checks whether the answer is supported by the documents. Returns `bool` (`is_grounded`), uses `gemini-3.5-flash` (it was `gemini-1.5-flash`, which returned `404`), and joins document text with `format_documents()` so the model doesn't see `[Document(...)]` objects.
- `answer_grader.py`: checks whether the answer addresses the question. Returns `GradeAnswer`; the caller reads `.is_helpful`.
- `graph.py`: the answer check after `generate`. Fixed the module-vs-object import, the `"generation"` input key, the always-true `GradeAnswer` check, and a leftover `generate → END` edge.
- `llm.py`: shared Gemini model with `max_retries=2`, `timeout=60` and the Flash-Lite fallback, used by all chains.
- Hallucination grader tests. `SUMMARY.md` and diagrams updated, `fallback.png` added.

### Earlier commits

- `a48cbd2`: Corrective RAG graph on Gemini (retrieve, grade, web search, generate), Chroma path fix, web search fallback when no documents are left, first tests and `SUMMARY.md`.
- `61766e3`: Gemini embeddings with free-tier batching for ingestion.
- `43de530`: project structure, dependencies and pytest setup.

---

## 4. Known limitations

1. **No loop limit.** The `hallucination` → `generate` and `not helpful` → `web_search` → `generate` loops can repeat up to LangGraph's 25-step limit, spending Gemini (and Tavily) calls on each pass. Fix: add an attempt counter to `GraphState` and route to END when it runs out.
2. **The router is a single point of decision.** If it wrongly sends a knowledge-base question to `web_search`, the local documents are never used, and nothing checks the route. The web results also skip relevance grading on that path.
3. **The router prompt needs tidying:** a typo ("adversiarial"), and 12 spaces of indentation on each line that are sent to the model.
4. **`answer_grader.py` has no unit tests**, and it returns a `GradeAnswer` object while the other graders return `bool`. The routing functions in `graph.py` also have no unit tests.
5. **Fallback catches every error,** not only temporary ones (see risk 4 in [2.6](#26-model-setup-retries-timeout-and-fallback)).
6. **The chains create their models at import time,** and `graph/graph.py` calls the mermaid.ink web service to write `graph.png` on every import.

---

## 5. Improvements for a production application

### Reliability and correctness

1. **Retries with backoff and timeouts.** *Done for Gemini chat* (`llm.py`: 2 attempts per model, 60 s timeout, fallback model). Still needed for Tavily and the embedding model. LangGraph node retry policies are another option.
2. **Narrow and monitor the fallback.** Limit it to temporary errors (`408`/`429`/`500`/`502`/`503`/`504` and timeouts) with `exceptions_to_handle`, log which model answered each call, and alert when fallback use rises. Consider a fallback from a different provider to cover provider-wide outages.
3. **Error handling in nodes.** If web search fails, generate from the remaining documents with a warning instead of failing the run. If grading fails for one document, choose a default (keep or drop) on purpose.
4. **Answer quality checks.** *Done:* the hallucination and answer graders run after generation. Still needed: a cap on the regenerate and search-again loops (see [known limitations](#4-known-limitations)).
5. **Make routing safer.** *Done:* the router picks the knowledge base or the web per question. Next: log and measure its decisions, add a "both" option or let a web-routed question fall back to the knowledge base when the answer isn't helpful, and keep the router's topic list in sync with what `ingestion.py` loads.
6. **Question rewriting.** Before web search, especially after a "not helpful" answer, have the LLM rewrite the question into a better search query.
7. **Live integration tests.** The current tests replace the LLM. Add a small set of tests against the real models, marked so they run in CI only (`@pytest.mark.integration`), plus an evaluation dataset with expected routes and answers to catch quality regressions when prompts or models change. Add unit tests for `answer_grader.py` and for the routing functions in `graph.py`.

### Performance and cost

8. **Grade documents in parallel.** Grading runs one document at a time. Use `retrieval_grader.batch(...)` or async (`ainvoke`) to cut response time roughly in proportion to `k`.
9. **Cache** embeddings for repeated questions, router decisions, and Tavily results for popular queries, for example with Redis.
10. **Avoid work at import time.** Move the `graph.png` generation to a script, and create model clients lazily or through dependency injection.
11. **Choose models per task.** Model setup is now in one place (`llm.py`). Next steps: use a cheaper model for the router and the yes/no graders and a stronger one for generation, and move model names into configuration.

### Data and retrieval

12. **A managed or server vector database.** Local Chroma files suit a single machine. For several app instances, use Chroma in client/server mode, pgvector, or a managed service (Pinecone is already in `.env`).
13. **An ingestion pipeline instead of a script.** Run it as a scheduled or event-driven job. Use stable chunk IDs and add or update only changed documents (rather than `reset_collection()`, which leaves the store empty during re-ingestion). Track source, version and ingestion date in each chunk's metadata.
14. **Better chunking and retrieval.** Use some chunk overlap, hybrid search (keywords plus vectors), and a reranker, and tune `k`. Return source URLs with the answer so users can check it.
15. **A paid tier or rate-limit-aware batching.** The 90-per-minute embedding batches exist only because of the free tier. With a paid tier, raise the batch size and remove the fixed pauses.

### Serving and operations

16. **An API service.** Wrap `app` in a FastAPI (or LangGraph Platform) service with request validation, streaming responses (`app.stream` / `astream`), and auth.
17. **Conversation memory.** Add a LangGraph checkpointer (Postgres or Redis) and a `thread_id` to support follow-up questions and resuming runs.
18. **Observability.** Turn on LangSmith tracing (keys are already in `.env`). Replace `print` with structured logging (JSON with a request ID), and track response time per node, token usage, cost, the router's decisions, how often web search is used, how many loops each question takes, and fallback usage.
19. **Secrets and configuration.** Load keys from a secret manager in deployed environments rather than `.env`, and validate settings at startup (for example with `pydantic-settings`), so a missing key fails immediately rather than in the middle of a request.
20. **Containerize the app.** A Docker image on Linux also removes the Intel Mac version caps in `pyproject.toml` (`onnxruntime`, `llvmlite`, `numba`, `cryptography`).
21. **CI/CD.** On every pull request, run `pytest`, `black --check`, `isort --check`, and a type checker (mypy or pyright). Move `pytest`, `black` and `isort` to `uv add --dev`, and remove the unused `langchain-openai` dependency.

### Security

22. **Treat retrieved and web content as untrusted.** Web results go straight into the LLM prompts, including the graders', which allows prompt injection. Mark them clearly as untrusted data in the prompt, and consider filtering them.
23. **Input limits and abuse protection.** Limit question length, rate-limit each user, and cap the number of LLM calls per request (the loop cap above is part of this).
