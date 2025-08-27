from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .config import Settings
from .embed import Embedder
from .ingest import load_text_files
from .llm import LLM
from .split import as_documents
from .store import VectorStore


def build_prompt(question: str, contexts: List[Dict]) -> str:
    ctx = "\n\n".join(f"Source: {c.get('metadata',{}).get('source','unknown')}\n{c.get('text','')}" for c in contexts)
    return f"Answer the question using the context.\n\nContext:\n{ctx}\n\nQuestion: {question}\nAnswer:"


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Optional[Embedder] = None,
        store: Optional[VectorStore] = None,
        llm: Optional[LLM] = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embed_model_name)
        self.store = store or VectorStore(settings.index_dir)
        self.llm = llm or LLM(
            provider=settings.provider,
            openai_api_key=settings.openai_api_key,
            openai_model=settings.openai_model,
            ollama_model=settings.ollama_model,
        )

    def index_corpus(self, data_dir: Optional[str] = None, chunk_size: int = 800, chunk_overlap: int = 100) -> int:
        docs = load_text_files(data_dir or self.settings.data_dir)
        ch = list(as_documents(docs, chunk_size, chunk_overlap))
        if not ch:
            return 0
        texts = [d["text"] for d in ch]
        vectors = self.embedder.embed(texts)
        metadatas = ch
        self.store.build(vectors, metadatas)
        self.store.save()
        return len(ch)

    def load_index(self) -> None:
        self.store.load()

    async def aquery(self, question: str) -> Dict:
        # Retrieve
        from .retrieve import Retriever

        retriever = Retriever(self.store, self.embedder, top_k=self.settings.top_k)
        hits = retriever.retrieve(question)
        # Compose prompt
        prompt = build_prompt(question, hits)
        # Generate
        answer = await self.llm.acomplete(prompt)
        return {"answer": answer, "sources": hits}

