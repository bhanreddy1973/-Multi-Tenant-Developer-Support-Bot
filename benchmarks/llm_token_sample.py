"""One-off: NVIDIA usage fields for legacy vs bolt calls."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.settings import NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL, NVIDIA_ROUTER_MODEL


def one(model: str, system: str, user: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    r = httpx.post(
        f"{NVIDIA_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {NVIDIA_API_KEY}"},
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    return r.json().get("usage") or {}


if __name__ == "__main__":
    sys_r = "You classify support chat intents. Output JSON only."
    user_r = "User message:\nWhat does ERR_KEY_SCOPE mean?\n\nSession key_id: none\nReturn JSON only."
    sys_p = "You are Relaypoint support. Use only the draft facts."
    user_p = "Answer the question from the facts.\n\nFacts:\nERR_KEY_SCOPE means the API key lacks a required scope.\n"
    for label, model, s, u, mt in [
        ("legacy_polish_120b", NVIDIA_MODEL, sys_p, user_p, 700),
        ("bolt_classify", NVIDIA_ROUTER_MODEL, sys_r, user_r, 200),
        ("bolt_synth", NVIDIA_ROUTER_MODEL, "You are Relaypoint support.", user_p, 600),
    ]:
        print(label, model, one(model, s, u, mt))