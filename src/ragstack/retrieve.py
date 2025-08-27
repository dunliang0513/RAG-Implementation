from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .embed import Embedder
from .store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, top_k: int = 5) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, query: str) -> List[Dict]:
        qvec = self.embedder.embed([query])
        _, _, hits = self.store.search(qvec, self.top_k)
        return hits

