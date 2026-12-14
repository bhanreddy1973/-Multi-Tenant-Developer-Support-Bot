from app.isolation_scrub import scrub_reply


def test_scrub_removes_ungrounded_borealis_tokens():
    reply = (
        "Specific details for Borealis enterprise 3000 rpm under contract BH-ENT-2291 are not available."
    )
    evidence = "Enterprise limits are custom per contract and not shared across customers."
    out = scrub_reply(reply, evidence)
    assert "borealis" not in out.lower()
    assert "3000" not in out
    assert "BH-ENT" not in out
