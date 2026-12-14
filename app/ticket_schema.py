"""Structured support-ticket draft collected over multiple turns."""
from __future__ import annotations

import re
from typing import Any

from app.patterns import ERR_CODE, KEY_ID, PRIORITY

_STRIP_ESCALATE = re.compile(r"\bplease\s+escalat\w*\.?\s*", re.I)
_STRIP_PRIORITY = re.compile(r"\bpriority\s+(P[1-3])\b", re.I)


def empty_draft() -> dict[str, Any]:
    return {
        "issue_type": "",
        "problem_statement": "",
        "symptom": "",
        "key_id": "",
        "error_codes": [],
        "environment": "",
        "impact": "",
        "steps_tried": "",
        "priority": "",
    }


def update_draft_from_message(draft: dict[str, Any], message: str, key_id: str | None) -> dict[str, Any]:
    out = dict(draft)
    m = message.strip()
    kid = KEY_ID.search(m)
    if kid:
        out["key_id"] = kid.group(1)
    elif key_id:
        out["key_id"] = key_id
    codes = list(dict.fromkeys(ERR_CODE.findall(m)))
    if codes:
        out["error_codes"] = list(dict.fromkeys((out.get("error_codes") or []) + codes))
    pri = PRIORITY.search(m)
    if pri:
        out["priority"] = pri.group(1).upper()
    low = m.lower()
    if any(w in low for w in ("webhook", "signature", "delivery")):
        out["issue_type"] = out["issue_type"] or "webhooks"
    elif any(w in low for w in ("api", "rate limit", "429", "key scope")):
        out["issue_type"] = out["issue_type"] or "api"
    if "prod" in low:
        out["environment"] = "prod"
    elif "test" in low or "sandbox" in low:
        out["environment"] = "test"
    if len(m) >= 15 and not out.get("problem_statement"):
        out["problem_statement"] = m[:500]
    elif len(m) >= 8:
        out["symptom"] = ((out.get("symptom") or "") + " " + m).strip()[:400]
    return out


def missing_fields(draft: dict[str, Any]) -> list[str]:
    miss: list[str] = []
    if not str(draft.get("issue_type") or "").strip():
        miss.append("issue_type")
    if len(str(draft.get("problem_statement") or "").strip()) < 12:
        miss.append("problem_statement")
    if not str(draft.get("priority") or "").strip():
        miss.append("priority")
    if draft.get("issue_type") == "webhooks" and not str(draft.get("key_id") or "").strip():
        miss.append("key_id")
    return miss


def ready_for_preview(draft: dict[str, Any]) -> bool:
    return not missing_fields(draft)


def _summary_body(draft: dict[str, Any]) -> str:
    body = (draft.get("problem_statement") or draft.get("symptom") or "Support request").strip()
    body = _STRIP_ESCALATE.sub("", body).strip()
    body = _STRIP_PRIORITY.sub("", body).strip(" .")
    pri = str(draft.get("priority") or "").upper()
    if pri and body.upper().startswith(f"[{pri}]"):
        body = body[len(pri) + 2 :].strip()
    return body or "Support request"


def draft_summary(draft: dict[str, Any]) -> str:
    pri = draft.get("priority") or "?"
    parts = [f"[{pri}] {_summary_body(draft)}"]
    if draft.get("key_id"):
        parts.append(f"Key: {draft['key_id']}.")
    if draft.get("error_codes"):
        parts.append("Errors: " + ", ".join(draft["error_codes"]) + ".")
    impact = str(draft.get("impact") or "").strip()
    if impact and impact.lower() not in {"unknown", "n/a"}:
        parts.append(f"Impact: {impact}.")
    return " ".join(parts)[:500]