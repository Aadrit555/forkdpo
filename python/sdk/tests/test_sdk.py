from __future__ import annotations

from forkdpo.redaction import REDACTED, redact_value


def test_sdk_redaction() -> None:
    payload = {
        "ticket_id": 104,
        "api_key": "secret-123",
        "nested": {"token": "abc", "note": "use sk-mysecretkey99 here"},
    }
    out = redact_value(payload)
    assert out["ticket_id"] == 104
    assert out["api_key"] == REDACTED
    assert out["nested"]["token"] == REDACTED
    assert out["nested"]["note"] == f"use {REDACTED} here"
