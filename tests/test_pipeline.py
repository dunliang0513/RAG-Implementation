from __future__ import annotations

import numpy as np

from ragstack.pipeline import RAGPipeline
from ragstack.config import Settings
from ragstack.store import VectorStore


class MockEmbedder:
    def __init__(self):
        pass

    def embed(self, texts):
        # Deterministic simple vectors based on length
        vecs = []
        for t in texts:
            v = np.ones(8, dtype=np.float32) * (len(t) % 7 + 1)
            vecs.append(v)
        arr = np.vstack(vecs)
        # normalize
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / norms


def test_pipeline_builds_and_queries(tmp_path):
    settings = Settings()
    settings.index_dir = str(tmp_path / "index")
    pipe = RAGPipeline(settings, embedder=MockEmbedder(), store=VectorStore(settings.index_dir))

    # Build synthetic small corpus
    docs = [
        {"id": "a", "text": "alpha beta gamma", "metadata": {"source": "A"}},
        {"id": "b", "text": "delta epsilon zeta", "metadata": {"source": "B"}},
    ]
    from ragstack.split import as_documents

    ch = list(as_documents(docs, chunk_size=10, chunk_overlap=0))
    texts = [d["text"] for d in ch]
    vecs = pipe.embedder.embed(texts)
    pipe.store.build(vecs, ch)

    # Query: just ensure it returns sources without calling real LLM
    from ragstack.retrieve import Retriever

    retriever = Retriever(pipe.store, pipe.embedder, top_k=2)
    hits = retriever.retrieve("alpha")
    assert len(hits) > 0
    assert any(h.get("metadata", {}).get("source") == "A" for h in hits)

