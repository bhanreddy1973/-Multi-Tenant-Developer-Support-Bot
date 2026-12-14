"""Shared regex patterns for routing and slot filling."""
from __future__ import annotations

import re

KEY_ID = re.compile(r"\b(kid_[A-Za-z0-9_]+)\b")
ERR_CODE = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
PRIORITY = re.compile(r"\b(P[1-3])\b", re.I)
ESCALATE = re.compile(
    r"\b("
    r"escalat\w*|esclat\w*"
    r"|file a ticket|open a ticket|create a ticket"
    r"|talk to (a )?human|contact support"
    r")\b",
    re.I,
)
LIVE = re.compile(
    r"\b(right now|currently|live status|degraded|outage|is delivery|service health|platform (status|health|down))\b",
    re.I,
)
LOGS = re.compile(
    r"\b(failing|failed|failure|logs|errors|webhook|not working|broken|revoked|diagnose|key status)\b",
    re.I,
)
DEFINE = re.compile(r"\b(what does|what is|what's|meaning|mean|explain|documentation|docs|how do i)\b", re.I)