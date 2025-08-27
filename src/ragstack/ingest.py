from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List


def load_text_files(root: str | Path) -> List[Dict]:
    """Load .txt and .md files under a directory tree.

    Returns list of dicts: {id, text, metadata}
    """
    root = Path(root)
    docs: List[Dict] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(errors="ignore")
        docs.append(
            {
                "id": str(path.relative_to(root)),
                "text": text,
                "metadata": {"source": str(path)},
            }
        )
    return docs

