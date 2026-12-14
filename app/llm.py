"""OpenAI-compatible client for NVIDIA NIM. No local LLM."""
from __future__ import annotations

import httpx

from app.settings import NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL


def complete(
    system: str,
    user: str,
    timeout: float = 25.0,
    max_tokens: int = 700,
    model: str | None = None,
) -> str:
    if not NVIDIA_API_KEY:
        return ""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    payload = {
        "model": model or NVIDIA_MODEL,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"{NVIDIA_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code == 400:
            payload.pop("chat_template_kwargs", None)
            resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        message = resp.json()["choices"][0]["message"]
    return (message.get("content") or "").strip()
