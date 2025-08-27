# Repository Guidelines

## Project Structure & Module Organization
- `src/`: Core code (LLM, RAG pipelines, API/CLI).
- `rag/`: Retrieval components (ingestion, chunking, embeddings, retrievers).
- `configs/`: YAML/JSON configs for models, data, and runtime.
- `scripts/`: One-off utilities (ingest, reindex, evaluate).
- `tests/`: Pytest suites; mirrors `src/` structure.
- `notebooks/`: Exploratory work; keep outputs out of Git.
- `data/`: Local datasets and caches (gitignored).

## Build, Test, and Development Commands
- Setup: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Run app/CLI: `python -m src.app` (or API: `uvicorn src.api:app --reload`)
- Lint: `ruff check .`  | Format: `ruff format .`
- Type check: `mypy src`
- Tests: `pytest -q` | Coverage: `pytest --cov=src --cov-report=term-missing`

## Coding Style & Naming Conventions
- Python 3.10+; 4‑space indentation; type hints required in public APIs.
- Naming: `snake_case` for functions/vars/modules, `PascalCase` for classes, `UPPER_CASE` for constants.
- Docstrings: concise, action‑oriented; include args/returns for public functions.
- Keep modules focused; prefer composition over large scripts.

## Testing Guidelines
- Framework: `pytest` with `tests/test_*.py` naming; mirror package layout.
- Add tests for new features/bugs; target ≥80% coverage on `src/`.
- Use factories/fixtures for external services; avoid networked tests by default.

## Commit & Pull Request Guidelines
- Commits: Conventional style (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`). Imperative, ≤72‑char subject.
- PRs: clear description, linked issue, steps to run, and evidence (logs/screenshots). Include tests, pass CI, and update docs/configs as needed.

## Security & Configuration Tips
- Secrets via `.env` (not committed): `OPENAI_API_KEY`, `HF_TOKEN`, `VECTOR_DB_URL`, `EMBEDDING_MODEL`.
- Prefer local `.env` + `configs/local.yaml`; document required keys in README.
- Validate inputs; sanitize prompts; avoid logging PII or full prompts/responses in production.

## Architecture Overview
- Typical flow: ingestion → chunking → embeddings → vector store → retriever → LLM synthesis.
- Keep components swappable (embedder, store, model). Configure via `configs/` rather than code edits.
