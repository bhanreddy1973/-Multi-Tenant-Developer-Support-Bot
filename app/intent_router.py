"""Multi-intent classification: JEV (primary), optional NVIDIA bolt, regex fallback only on errors."""
from __future__ import annotations

import json
import logging
import re

from app.llm import complete
from app.patterns import DEFINE, ERR_CODE, ESCALATE, KEY_ID, LIVE, LOGS
from app.settings import (
    NVIDIA_ROUTER_MODEL,
    OPENROUTER_API_KEY,
    ROUTER_REGEX_FALLBACK,
    USE_JEV_ROUTER,
    USE_LLM_ROUTER,
)

log = logging.getLogger(__name__)

VALID = frozenset({"workflow", "tool_health", "tool_logs", "rag", "smalltalk", "clarify", "refuse"})
EXEC_ORDER = ("refuse", "tool_health", "tool_logs", "rag", "workflow", "clarify", "smalltalk")

OUT_OF_SCOPE_REPLY = (
    "I can only help with Relaypoint: public docs, your account's integration notes, live platform status, "
    "API key logs, and support tickets after you confirm. Ask about webhooks, error codes, or a key id."
)


def classify_regex(message: str, state: dict) -> list[str]:
    intents: list[str] = []
    if ESCALATE.search(message):
        intents.append("workflow")
    if LIVE.search(message) and not DEFINE.search(message):
        intents.append("tool_health")
    if ERR_CODE.search(message) and DEFINE.search(message) and not LOGS.search(message):
        intents.append("rag")
    if state.get("key_id") and (LOGS.search(message) or KEY_ID.search(message)):
        intents.append("tool_logs")
    elif LOGS.search(message):
        intents.append("tool_logs")
    if DEFINE.search(message) and not LOGS.search(message) and "rag" not in intents:
        intents.append("rag")
    if not intents:
        intents.append("rag")
    if re.match(r"^\s*(hi|hello|hey|thanks|thank you)\b", message.strip(), re.I) and len(message) < 40:
        if not any(x in intents for x in ("workflow", "tool_health", "tool_logs")):
            intents = ["smalltalk"]
    return _dedupe_ordered(intents)


def _parse_json_list(text: str) -> list[str]:
    if not text:
        return []
    raw = text.strip()
    if "```" in raw:
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    intents = data.get("intents") if isinstance(data, dict) else data
    if not isinstance(intents, list):
        return []
    return [str(x).strip().lower() for x in intents if str(x).strip().lower() in VALID]


def classify_llm(message: str, state: dict) -> list[str]:
    if not USE_LLM_ROUTER:
        return []
    key = state.get("key_id") or "none"
    prompt = (
        f"User message:\n{message}\n\n"
        f"Session key_id: {key}\n"
        "Return JSON only: {\"intents\": [..]}. "
        "Pick all that apply from: workflow, tool_health, tool_logs, rag, smalltalk, clarify, refuse. "
        "refuse = completely unrelated to Relaypoint. "
        "Multiple intents allowed."
    )
    text = complete(
        "You classify support chat intents. Output JSON only.",
        prompt,
        max_tokens=200,
        model=NVIDIA_ROUTER_MODEL,
    )
    return _parse_json_list(text)


def fuse_intents(regex_intents: list[str], llm_intents: list[str]) -> list[str]:
    merged: list[str] = []
    for label in EXEC_ORDER:
        if label in regex_intents or label in llm_intents:
            merged.append(label)
    if "workflow" in regex_intents and "workflow" not in merged:
        merged.insert(0, "workflow")
    if not merged:
        merged = ["rag"]
    if "smalltalk" in merged and len(merged) > 1:
        merged = [x for x in merged if x != "smalltalk"]
    if "refuse" in merged and len(merged) > 1:
        merged = ["refuse"]
    return merged


def primary_contract_route(intents: list[str]) -> str:
    """Single route label for the legacy non-orchestrator path."""
    if "refuse" in intents:
        return "refuse"
    if "workflow" in intents:
        return "workflow"
    if "tool_health" in intents:
        return "health"
    if "tool_logs" in intents:
        return "logs"
    if "smalltalk" in intents and len(intents) == 1:
        return "smalltalk"
    if "clarify" in intents:
        return "clarify"
    return "rag"


def _classify_jev(message: str, state: dict) -> list[str] | None:
    if not USE_JEV_ROUTER or not OPENROUTER_API_KEY:
        return None
    try:
        from app.jev_router import classify_jev

        return classify_jev(message, state)
    except Exception:
        log.exception("JEV classification failed")
        return None


def classify(message: str, state: dict) -> list[str]:
    jev = _classify_jev(message, state)
    if jev is not None:
        return jev
    if ROUTER_REGEX_FALLBACK:
        rx = classify_regex(message, state)
        llm = classify_llm(message, state) if USE_LLM_ROUTER else []
        out = fuse_intents(rx, llm)
        log.debug("intents fallback regex=%s llm=%s fused=%s", rx, llm, out)
        return out
    log.warning("No router available; defaulting to rag")
    return ["rag"]


def _dedupe_ordered(labels: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for label in labels:
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out