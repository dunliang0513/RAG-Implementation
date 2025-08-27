# RAG + LLM Starter

A minimal, production‑lean Retrieval‑Augmented Generation (RAG) stack in Python. It ingests local documents, chunks and embeds them, stores vectors in FAISS, retrieves relevant context, and generates answers via an LLM. Comes with a CLI, FastAPI service, configuration via env, and a small test.

## Features
- Embeddings with `sentence-transformers` (default: `all-MiniLM-L6-v2`)
- FAISS vector store (inner‑product, normalized)
- FastAPI endpoint for querying (`/query`)
- Typer CLI for indexing and questions
- Pluggable LLM providers: OpenAI, Ollama, or offline fallback
- Simple tests and a sample document

## Project Structure
- `src/ragstack/`: core modules (ingest, split, embed, store, retrieve, llm, pipeline, api, cli)
- `tests/`: pytest tests
- `samples/docs/`: example documents to index
- `requirements.txt`: dependencies

## Quickstart
1) Python 3.10+ recommended
2) Create and activate a virtualenv
   - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
   - Windows (PowerShell): `python -m venv .venv; .venv\\Scripts\\Activate.ps1`
3) Install deps: `pip install -r requirements.txt`

Optional: set `.env` for provider and keys
- `RAG_PROVIDER=openai|ollama|none`
- `RAG_OPENAI_API_KEY=...`
- `RAG_OPENAI_MODEL=gpt-4o-mini`
- `RAG_OLLAMA_MODEL=llama3.1`
- `RAG_DATA_DIR=data/docs` (default)
- `RAG_INDEX_DIR=index`
- `RAG_TOP_K=5`

## Usage
Index sample docs and ask a question via CLI:
- Index: `python -m ragstack.cli index --data-dir samples/docs`
- Query: `python -m ragstack.cli query "What does this stack do?"`

Run the API locally:
- Start: `uvicorn ragstack.api:app --reload`
- Query: `curl -X POST http://localhost:8000/query -H 'Content-Type: application/json' -d '{"question":"What is RAG?"}'`

Notes
- First run builds the index if missing.
- Change the embed model or LLM via `.env` without code changes.

## Testing
- Run tests: `pytest -q`
- Coverage: `pytest --cov=src --cov-report=term-missing`

## How It Works
1) Ingest: load `.txt`/`.md` files from `RAG_DATA_DIR`
2) Split: whitespace chunking with overlap
3) Embed: sentence‑transformers encodes chunks to vectors
4) Store: FAISS indexes normalized embeddings
5) Retrieve: query → embedding → top‑k neighbors
6) Generate: assemble context and call LLM (OpenAI/Ollama or offline fallback)

## Troubleshooting
- FAISS/NumPy errors: ensure Python 3.10+ and reinstall deps in a clean venv
- Empty answers: confirm documents exist and index was built
- OpenAI/Ollama calls: verify `RAG_PROVIDER` and credentials/service are set and reachable
