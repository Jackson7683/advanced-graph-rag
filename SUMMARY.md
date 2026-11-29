# advanced-graph-rag: Project Summary

A question-answering app built with **Corrective RAG** (retrieval-augmented generation). It answers a question from a local knowledge base of blog articles. An LLM grades each retrieved document for relevance, and if the knowledge base can't cover the question, the app searches the web before generating an answer.

- **Knowledge base:** three of Lilian Weng's blog posts (LLM agents, prompt engineering, adversarial attacks on LLMs), split into 157 chunks.
- **Models:** Google Gemini for both embeddings and chat. The project doesn't use OpenAI.
- **Entry points:** `uv run python ingestion.py` builds the vector store. `uv run main.py` runs the graph on a question.

---

## 1. Frameworks and libraries

### Core runtime

| Library | What it does in this repo | Where |
|---|---|---|
| **LangGraph** | Defines the workflow as a state machine: four nodes, a shared `GraphState`, and a conditional edge that picks web search or generation. | `graph/graph.py`, `graph/state.py` |
| **LangChain (core)** | Building blocks for the chains: prompt templates, the `\|` pipe syntax for chaining steps, `Document` objects, and output parsers. | `graph/chains/*.py` |
| **langchain-google-genai** | Gemini models. `gemini-3.5-flash` grades documents and generates the answer. `gemini-embedding-001` turns text into 3,072-dimension vectors. | `graph/chains/*.py`, `ingestion.py` |
| **langchain-chroma** / **chromadb** | Local, open-source vector database. Stores chunk embeddings on disk in `.chroma/` and returns the top 3 most similar chunks for a question. No account or credits needed. | `ingestion.py` |
| **langchain-tavily** | Tavily web search API. Fetches the top 3 web results when the local documents aren't enough. | `graph/nodes/web_search.py` |
| **langchain-unstructured** / **unstructured** | Downloads the blog pages and extracts clean text from their HTML. | `ingestion.py` |
| **langchain-text-splitters** | Splits the articles into chunks of about 250 tokens, counting tokens with `tiktoken`. | `ingestion.py` |
| **Pydantic** | Defines the grader's structured output (`GradeDocument.is_relevant: bool`), so the LLM returns a typed true/false instead of free text. | `graph/chains/retrieval_grader.py` |
| **python-dotenv** | Loads API keys and settings from `.env`. | `main.py`, `ingestion.py`, `conftest.py` |

### Developer tooling

| Tool | Usage |
|---|---|
| **uv** | Manages packages and the virtual environment. `uv.lock` pins exact versions. `[tool.uv]` caps a few native packages so they install on Intel Macs. |
| **pytest** | Unit tests for both chains in `graph/chains/tests/`. A stand-in replaces the LLM, so the tests make no API calls. |
| **black** / **isort** | Code formatting and import sorting. |

### Configuration (`.env`)

| Variable | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini chat and embeddings |
| `TAVILY_API_KEY` | Web search |
| `COLLECTION_NAME` | Chroma collection name (`rag-chroma-collection`) |
| `PERSIST_DIRECTORY` | Chroma folder, resolved from the project root (`.chroma`) |
| `LANGSMITH_*` | Optional tracing of chain and graph runs in LangSmith |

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
    START([START]) --> R[retrieve<br/>top-3 chunks from Chroma]
    R --> G[grade_documents<br/>Gemini grades each chunk:<br/>relevant? true / false]
    G --> D{decide_to_generate<br/>should_web_search?}
    D -->|"No: all chunks relevant"| GEN[generate<br/>Gemini answers from context]
    D -->|"Yes: any chunk irrelevant<br/>or none left"| W[web_search<br/>Tavily top-3 results]
    W -->|"adds 1 web Document<br/>to the kept chunks"| GEN
    GEN --> END([END])
```

</details>

LangGraph's own drawing of the compiled graph (`graph.png`, regenerated each time `graph/graph.py` is imported):

<img src="graph.png" alt="Compiled LangGraph workflow" width="240">

### 2.3 State passed between nodes (`GraphState`)

| Field | Type | Set by | Meaning |
|---|---|---|---|
| `question` | `str` | caller (`main.py`) | The user's question. Every node returns it unchanged, for readability and debugging. |
| `documents` | `List[Document]` | `retrieve`, `grade_documents`, `web_search` | Context for the answer. `grade_documents` removes irrelevant chunks, and `web_search` adds one combined web result. |
| `should_web_search` | `bool` | `grade_documents` | `True` if any chunk was irrelevant, or if no relevant chunks are left. |
| `generated_answer` | `str` | `generate` | The final answer. |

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
    participant GC as Gemini chat
    participant T as Tavily

    M->>LG: invoke({question})
    LG->>GE: embed question
    LG->>C: similarity search (k=3)
    C-->>LG: 3 chunks
    loop each chunk
        LG->>GC: grade (structured output)
        GC-->>LG: is_relevant
    end
    alt any irrelevant or none left
        LG->>T: search(question, max_results=3)
        T-->>LG: web results -> 1 Document
    end
    LG->>GC: generate(question, context)
    GC-->>LG: answer
    LG-->>M: {question, documents, generated_answer}
```

</details>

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
        GRAPH[graph.py<br/>StateGraph wiring + router]
        STATE[state.py<br/>GraphState]
        CONSTS[consts.py<br/>node names]
        subgraph Nodes["nodes/"]
            N1[retrieve.py]
            N2[grade_documents.py]
            N3[web_search.py]
            N4[generate.py]
        end
        subgraph Chains["chains/"]
            C1[retrieval_grader.py<br/>prompt -> Gemini -> bool]
            C2[generation.py<br/>prompt -> Gemini -> str]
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
    N1 -->|retriever| ING
    N2 --> C1
    N4 --> C2
    N3 --> TAV
    C1 --> GEM
    C2 --> GEM
    ING --> DB
    ING --> GEM
    ING --> WEB
```

</details>

**Layers:**
- **Entry points:** `main.py` runs a query, and `ingestion.py` builds the store and also provides the shared `retriever`.
- **Orchestration:** `graph/graph.py` wires the nodes together, and `graph/state.py` defines the state passed between them.
- **Nodes:** each node reads the state, does one step, and returns a partial state update.
- **Chains:** the LLM logic (prompt, model, parser), kept separate from the nodes so it can be unit-tested without the graph.

---

## 3. Improvements for a production application

### Reliability and correctness

1. **Retries with backoff and timeouts** on every Gemini and Tavily call. Today one `429` or `504` fails the whole run. Use LangGraph node retry policies, or `max_retries` and `timeout` on the clients.
2. **Error handling in nodes.** If web search fails, generate from the remaining documents with a warning instead of failing the run. If grading fails for one document, choose a default (keep or drop) on purpose.
3. **Answer quality checks.** Add a hallucination grader (is the answer supported by the documents?) and an answer grader (does it address the question?), with a loop back to retry or search again. This is the "Self-RAG" extension of the current graph.
4. **Question rewriting.** Before web search, have the LLM rewrite the question into a better search query.
5. **Live integration tests.** The current tests replace the LLM. Add a small set of tests against the real models, marked so they run in CI only (`@pytest.mark.integration`), plus an evaluation dataset with expected answers to catch quality regressions when prompts or models change.

### Performance and cost

6. **Grade documents in parallel.** Grading runs one document at a time. Use `retrieval_grader.batch(...)` or async (`ainvoke`) to cut response time roughly in proportion to `k`.
7. **Cache** embeddings for repeated questions and Tavily results for popular queries, for example with Redis.
8. **Avoid work at import time.** `graph/graph.py` calls the mermaid.ink web service and writes `graph.png` on every import, and the chains create LLM clients on import. Move the diagram to a script, and create clients lazily or through dependency injection.
9. **Choose models per task.** Use a cheaper model (for example a Flash-Lite variant) for the yes/no grading and a stronger one for generation. Put model names in configuration rather than code.

### Data and retrieval

10. **A managed or server vector database.** Local Chroma files suit a single machine. For several app instances, use Chroma in client/server mode, pgvector, or a managed service (Pinecone is already in `.env`).
11. **An ingestion pipeline instead of a script.** Run it as a scheduled or event-driven job. Use stable chunk IDs and add or update only changed documents (rather than `reset_collection()`, which leaves the store empty during re-ingestion). Track source, version and ingestion date in each chunk's metadata.
12. **Better chunking and retrieval.** Use some chunk overlap, hybrid search (keywords plus vectors), and a reranker, and tune `k`. Return source URLs with the answer so users can check it.
13. **A paid tier or rate-limit-aware batching.** The 90-per-minute batching exists only because of the free tier. With a paid tier, raise the batch size and remove the fixed pauses.

### Serving and operations

14. **An API service.** Wrap `app` in a FastAPI (or LangGraph Platform) service with request validation, streaming responses (`app.stream` / `astream`), and auth.
15. **Conversation memory.** Add a LangGraph checkpointer (Postgres or Redis) and a `thread_id` to support follow-up questions and resuming runs.
16. **Observability.** Turn on LangSmith tracing (keys are already in `.env`). Replace `print` with structured logging (JSON with a request ID), and track response time per node, token usage, cost, and how often web search is used.
17. **Secrets and configuration.** Load keys from a secret manager in deployed environments rather than `.env`, and validate settings at startup (for example with `pydantic-settings`), so a missing key fails immediately rather than in the middle of a request.
18. **Containerize the app.** A Docker image on Linux also removes the Intel Mac version caps in `pyproject.toml` (`onnxruntime`, `llvmlite`, `numba`, `cryptography`).
19. **CI/CD.** On every pull request, run `pytest`, `black --check`, `isort --check`, and a type checker (mypy or pyright). Move `pytest`, `black` and `isort` to `uv add --dev`, and remove the unused `langchain-openai` dependency.

### Security

20. **Treat retrieved and web content as untrusted.** Web results go straight into the LLM prompt, which allows prompt injection. Mark them clearly as untrusted data in the prompt, and consider filtering them.
21. **Input limits and abuse protection.** Limit question length, rate-limit each user, and cap the number of LLM calls per request.
