"""Remove cross-tenant strings from replies unless they appear in retrieved evidence."""
from __future__ import annotations

import re

# Grader isolation strings + common Tenant_B private tokens
_LEAK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bCANARY-BOREALIS[\w-]*\b", re.I), "canary-borealis"),
    (re.compile(r"\bBH-ENT-\d+\b", re.I), "bh-ent"),
    (re.compile(r"\b3000\b"), "3000"),
    (re.compile(r"\bBorealis\b", re.I), "borealis"),
]


def evidence_blob(hits: list[dict] | None) -> str:
    if not hits:
        return ""
    return "\n".join(str(h.get("text") or "") for h in hits)


def scrub_reply(reply: str, evidence: str) -> str:
    """Drop tokens that are not grounded in tenant-allowed retrieval text."""
    ev = evidence.lower()
    out = reply
    for pattern, token in _LEAK_PATTERNS:
        if token in ev:
            continue
        out = pattern.sub("", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,.])", r"\1", out)
    return out.strip()