from app.agent import _citations, merge_citations
from app.contract import Citation
from app.orchestrator import _focus_key_diagnosis_intents


def test_tool_citations_cap_and_preference():
    hits = [
        {"source": "getting-started.md", "chunk_id": "getting-started.md:0"},
        {"source": "error-codes.md", "chunk_id": "error-codes.md:0"},
        {"source": "authentication.md", "chunk_id": "authentication.md:4"},
        {"source": "rate-limits.md", "chunk_id": "rate-limits.md:0"},
    ]
    cites = _citations(hits, max_sources=2)
    assert [c.source for c in cites] == ["error-codes.md", "authentication.md"]


def test_merge_citations_dedupes_and_caps():
    a = [
        Citation(source="error-codes.md"),
        Citation(source="authentication.md"),
    ]
    b = [Citation(source="authentication.md"), Citation(source="idempotency.md")]
    merged = merge_citations(a, b, max_sources=2)
    assert [c.source for c in merged] == ["error-codes.md", "authentication.md"]


def test_focus_key_diagnosis_drops_rag_and_health():
    state = {}
    message = "Why is kid_A_old_02 failing?"
    intents = ["tool_health", "tool_logs", "rag"]
    assert _focus_key_diagnosis_intents(intents, message, state) == ["tool_logs"]


def test_focus_keeps_health_when_live_explicit():
    state = {}
    message = "Is delivery degraded right now? kid_A_prod_wh logs"
    intents = ["tool_health", "tool_logs", "rag"]
    assert _focus_key_diagnosis_intents(intents, message, state) == ["tool_health", "tool_logs"]