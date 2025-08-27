from __future__ import annotations

from typing import List, Optional

import httpx


SYSTEM_PROMPT = "You are a concise assistant. Answer using the provided context. If unsure, say you don't know."


class LLM:
    def __init__(
        self,
        provider: str = "none",
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-4o-mini",
        ollama_model: str = "llama3.1",
    ) -> None:
        self.provider = provider
        self.openai_api_key = openai_api_key
        self.openai_model = openai_model
        self.ollama_model = ollama_model

    async def acomplete(self, prompt: str) -> str:
        if self.provider == "openai" and self.openai_api_key:
            return await self._openai_chat(prompt)
        if self.provider == "ollama":
            return await self._ollama_chat(prompt)
        # Fallback: echo-style response for offline/dev
        return "[offline fallback]\n" + prompt[:1000]

    async def _openai_chat(self, prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.openai_api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.openai_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, headers=headers, json=body)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _ollama_chat(self, prompt: str) -> str:
        url = "http://localhost:11434/api/chat"
        body = {
            "model": self.ollama_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
            return data.get("message", {}).get("content", "").strip()

