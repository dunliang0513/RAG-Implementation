from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import faiss
import numpy as np


class VectorStore:
    def __init__(self, index_dir: str) -> None:
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "meta.jsonl"
        self.index: faiss.Index = None  # type: ignore
        self.dim: int | None = None

    def build(self, vectors: np.ndarray, metadatas: List[Dict]) -> None:
        assert len(vectors) == len(metadatas)
        self.dim = int(vectors.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self._save_meta(metadatas)

    def save(self) -> None:
        assert self.index is not None
        faiss.write_index(self.index, str(self.index_path))

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError("Index not found. Build it first.")
        self.index = faiss.read_index(str(self.index_path))
        self.dim = self.index.d

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        assert self.index is not None
        faiss.normalize_L2(query_vec)
        D, I = self.index.search(query_vec.astype(np.float32), top_k)
        metas = self._read_meta()
        hits_meta: List[Dict] = []
        for idx in I[0]:
            if idx == -1:
                hits_meta.append({})
            else:
                hits_meta.append(metas[idx])
        return D, I, hits_meta

    # Metadata persistence
    def _save_meta(self, metadatas: List[Dict]) -> None:
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        with self.meta_path.open("w", encoding="utf-8") as f:
            for md in metadatas:
                f.write(json.dumps(md, ensure_ascii=False) + "\n")

    def _read_meta(self) -> List[Dict]:
        with self.meta_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

