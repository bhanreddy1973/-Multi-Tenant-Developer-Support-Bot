"""Session must stay bound to the tenant (and optional customer) that opened it."""
from __future__ import annotations

import asyncio

from app.agent import Agent, is_yes, is_no
from app.contract import ChatRequest


def test_same_session_id_different_tenant_refused():
    agent = Agent()
    sid = "shared-session-1"
    asyncio.run(
        agent.handle_turn(
            ChatRequest(
                session_id=sid,
                message="Please escalate this webhook issue.",
                context={"tenant_id": "Tenant_A"},
            ),
        )
    )
    assert agent.sessions[sid]["tenant_id"] == "Tenant_A"
    assert agent.sessions[sid].get("pending_action") or agent.sessions[sid].get("awaiting")

    resp = asyncio.run(
        agent.handle_turn(
            ChatRequest(session_id=sid, message="yes", context={"tenant_id": "Tenant_B"}),
        )
    )
    assert resp.route == "refuse"
    assert "different account" in resp.reply.lower()
    assert sid not in agent.sessions


def test_customer_id_mismatch_refused():
    agent = Agent()
    sid = "cust-session"
    asyncio.run(
        agent.handle_turn(
            ChatRequest(session_id=sid, message="hi", context={"tenant_id": "Tenant_A", "customer_id": "C-1"}),
        )
    )
    resp = asyncio.run(
        agent.handle_turn(
            ChatRequest(session_id=sid, message="hello again", context={"tenant_id": "Tenant_A", "customer_id": "C-2"}),
        )
    )
    assert resp.route == "refuse"
    assert sid not in agent.sessions


def test_yes_no_gate():
    assert is_yes("yes")
    assert not is_yes("yes?")
    assert is_no("no")
    assert not is_no("not now")