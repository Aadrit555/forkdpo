from __future__ import annotations

from typing import Any

REDACTED = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "password",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "private_key",
    "credential",
)


def redact_value(value: Any, sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            lower = str(k).lower()
            if any(sk in lower for sk in sensitive_keys):
                out[k] = REDACTED
            else:
                out[k] = redact_value(v, sensitive_keys)
        return out
    if isinstance(value, list):
        return [redact_value(v, sensitive_keys) for v in value]
    if isinstance(value, str):
        for prefix in ("sk-", "hf_", "ghp_", "Bearer "):
            idx = value.find(prefix)
            if idx != -1:
                end = len(value)
                for sep in (" ", "\t", "\n", '"', "'"):
                    pos = value.find(sep, idx)
                    if pos != -1:
                        end = min(end, pos)
                value = value[:idx] + REDACTED + value[end:]
        return value
    return value
