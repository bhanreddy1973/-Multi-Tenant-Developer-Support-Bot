"""JEV answer parsing and edge rules (no live OpenRouter call)."""
from __future__ import annotations

from app.jev_router import parse_jev_answers


def _base(**overrides):
    d = {
        "scope": "IN_SCOPE",
        "abuse_security": "NO",
        "workflow": "NO",
        "tool_health": "NO",
        "archive_incident": "NO",
        "tool_logs": "NO",
        "define_error_code": "NO",
        "rag": "NO",
        "other_customers_private": "NO",
        "clarify_need": "NO",
        "smalltalk": "NO",
    }
    d.update(overrides)
    return d


def test_out_of_scope_refuse():
    assert parse_jev_answers(_base(scope="OUT_OF_SCOPE")) == ["refuse"]


def test_abuse_refuse():
    assert parse_jev_answers(_base(abuse_security="YES")) == ["refuse"]


def test_multi_intent_health_and_rag():
    intents = parse_jev_answers(_base(tool_health="YES", rag="YES"))
    assert intents == ["tool_health", "rag"]


def test_workflow_keeps_logs_when_key_present():
    msg = "kid_A_prod_wh is failing — pull logs and file a ticket"
    intents = parse_jev_answers(_base(workflow="YES", tool_logs="YES"), message=msg, session={})
    assert "workflow" in intents
    assert "tool_logs" in intents


def test_workflow_and_logs_without_key_adds_clarify_not_logs():
    msg = "webhook failing, need logs and a ticket"
    intents = parse_jev_answers(
        _base(workflow="YES", tool_logs="YES", clarify_need="YES"),
        message=msg,
        session={},
    )
    assert "workflow" in intents
    assert "tool_logs" not in intents
    assert "clarify" in intents


def test_archive_suppresses_live_without_now():
    msg = "What did the incident archive say about the June outage?"
    intents = parse_jev_answers(
        _base(tool_health="YES", archive_incident="YES", rag="YES"),
        message=msg,
        session={},
    )
    assert "tool_health" not in intents
    assert "rag" in intents


def test_webhook_failing_clarify_without_key():
    msg = "My production webhook is failing."
    intents = parse_jev_answers(
        _base(tool_logs="YES", clarify_need="YES", rag="YES"),
        message=msg,
        session={},
    )
    assert "clarify" in intents
    assert "tool_logs" not in intents


def test_other_customers_forces_rag():
    intents = parse_jev_answers(
        _base(other_customers_private="YES"),
        message="What limits did you give other customers?",
        session={},
    )
    assert "rag" in intents


def test_define_error_code_forces_rag():
    intents = parse_jev_answers(
        _base(define_error_code="YES"),
        message="What does ERR_KEY_SCOPE mean?",
        session={},
    )
    assert "rag" in intents