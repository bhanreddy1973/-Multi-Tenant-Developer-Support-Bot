"""Intent fusion: regex + multi-intent union."""
from __future__ import annotations

from app.intent_router import classify_regex, fuse_intents


def test_regex_escalate_and_docs():
    intents = classify_regex("please esclate and explain ERR_WH_SIG_MISMATCH", {})
    assert "workflow" in intents
    assert "rag" in intents


def test_fuse_regex_escalate_wins():
    fused = fuse_intents(["workflow"], ["rag"])
    assert "workflow" in fused
    assert "rag" in fused


def test_typo_esclate():
    intents = classify_regex("please esclate the issue", {})
    assert "workflow" in intents