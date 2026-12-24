# Agentic RAG with Web Search Fallback

This folder builds on the repository's `Intermediate_RAG` version without modifying it. It keeps the same understandable flow—load documents, chunk them, persist embeddings, retrieve context, answer, and cite sources—then implements every item under **Future Work (Advanced RAG)** in the root README.

The browser interface is plain HTML, CSS, and JavaScript. FastAPI only serves the files and provides JSON endpoints; no frontend framework or Streamlit is used.

![Advanced RAG frontend](assets/frontend-preview.png)

## What is implemented

- Multi-document ingestion for PDF, Markdown, and text files
- Persistent Chroma vector database with portable project-relative paths
- Hybrid BM25 keyword search and dense vector search
- Cross-encoder reranking of the combined candidate set
- Retrieval confidence scoring and adjustable score-threshold refusal
- Per-browser conversational memory with automatic summarization
- Source citations, page metadata, passage previews, and retrieval scores
- Composable LCEL retrieval and generation pipelines
- Optional model-directed Tavily web search for missing or incomplete document evidence
- At most two web searches per question, with document and web citations kept distinct
- Responsive raw HTML/CSS/JS chat interface
- Retrieval evaluation set, answer checks, and unit tests
- Five additional sample knowledge documents

## Architecture

```mermaid
flowchart TD
    D[PDF, Markdown and text] --> I[Chunk and embed]
    I --> K[Chroma and BM25]
    Q[User question] --> R[Hybrid retrieval and reranking]
    K --> R
    R --> C[Keep document evidence only if confidence meets threshold]
    C --> E{Web fallback configured?}
    E -- No --> O[Existing document answer or refusal]
    E -- Yes --> A[Model assesses available evidence]
    M[Conversation memory] --> A
    M --> O
    A -- Evidence sufficient --> F[Answer with numbered source citations]
    A -- Public information missing --> B{Two searches already used?}
    B -- No --> W[Model calls search_web with a focused query]
    W --> T[Tavily results or tool error]
    T --> A
    B -- Yes --> G[Answer supported parts or abstain]
    A -- Required document evidence unavailable --> G
    A -- Tool calling unavailable --> O
```

## Agentic web search

Document retrieval still runs first using the existing hybrid retriever and reranker. With a Hugging Face token and `TAVILY_API_KEY` configured, the model receives the retrieved evidence and a LangChain `search_web` tool. It decides whether the evidence answers the full question, chooses a focused search query when public information is missing, inspects the results, and can refine its query once. A high retrieval score does not prevent searching when an answer is incomplete. Below-threshold document passages are excluded from the agent's evidence.

The search budget is enforced in code, including when the model requests several calls together. Each search returns up to three snippets; the agent does not fetch full pages. Web results are treated as untrusted evidence, not instructions. The prompt directs the model to avoid sending private document text or personal details to search and to avoid substituting web content for what a particular uploaded document says. Query privacy remains dependent on model behavior; use document-only mode for sensitive material.

Answers use a single numbered citation sequence across documents and web results. The interface labels web sources and displays their URLs instead of page numbers. Missing or unknown citations cause the agent to abstain rather than attach an invented source. Citation validation checks identifiers, not whether every claim is semantically supported. The API also returns `web_searches` with search queries and result counts. `confidence` continues to describe document retrieval, not web confidence or overall answer correctness.

Without a Tavily key, the existing document-only flow is used. Tool-calling failures fall back to the existing document answer or refusal and show a notice. Search API errors are returned to the model as tool observations; it can use available evidence or abstain. The existing Hugging Face model and inference provider must support structured tool calling; the configured model name alone does not guarantee provider support.

## Run locally

Python 3.10 or newer is recommended.

```bash
cd "advanced rag"
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install and configure:

```bash
pip install -r requirements.txt
copy .env.example .env
```

Put a Hugging Face access token in `.env`. The embedding and reranking models are downloaded on first use. Then build the index and start the API/UI:

```bash
python ingest.py
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000>. API documentation is available at <http://127.0.0.1:8000/docs>.

You can add `.pdf`, `.md`, or `.txt` files to `sample_documents/`, then run `python ingest.py` again or click **Rebuild index** in the interface.

To enable web fallback, obtain a key from [Tavily](https://app.tavily.com/) and set `TAVILY_API_KEY=your_tavily_key` in `.env`, then restart the server. Keep the value blank for document-only mode. Search uses the existing `httpx` dependency; no additional package is required. Queries are sent to Tavily, and searches can consume credits on your Tavily account. See the [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `HUGGINGFACEHUB_ACCESS_TOKEN` | none | Required for generated answers |
| `HF_LLM_REPO` | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face chat model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Dense retrieval model |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Candidate reranker |
| `RERANK_ENABLED` | `true` | Enable/disable cross-encoder reranking |
| `CONFIDENCE_THRESHOLD` | `0.38` | Default refusal threshold |
| `TAVILY_API_KEY` | blank | Optional web fallback; requires tool-calling support from the configured Hugging Face model/provider |

Threshold values are system-specific. Tune the default against representative questions using the evaluation harness rather than treating `0.38` as universally calibrated.

## Evaluation and tests

Build the index before evaluation:

```bash
python evaluate.py
python evaluate.py --answers
pytest -q
```

The default evaluation measures whether the expected source appears in the retrieved results and whether an out-of-scope question falls below the threshold. `--answers` additionally calls the LLM and records expected-term coverage and refusal behavior. Detailed output is written to `evaluation/results.json` and intentionally ignored by Git.

The evaluation dataset assumes document-only answers; leave `TAVILY_API_KEY` blank when evaluating its refusal expectations. Unit tests cover model-directed search and refinement, mixed citations, search limits, invalid results, timeouts, and compatibility with the document-only path using mocked models and search responses. They do not require API keys, model downloads, or a built index. Live end-to-end web fallback requires working Hugging Face and Tavily credentials.

## Important production notes

This is an educational local application. Before exposing it publicly, add authentication, authorization-aware retrieval, rate limiting, durable session storage, secret management, and structured observability. Do not rely on prompt text as an access-control boundary.
