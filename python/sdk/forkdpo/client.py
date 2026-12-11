from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from forkdpo.redaction import DEFAULT_SENSITIVE_KEYS, redact_value

logger = logging.getLogger("forkdpo")


class ForkDPOError(RuntimeError):
    """Raised when strict mode is enabled and the ForkDPO server request fails."""


class TraceContext:
    """Context manager for recording an agent run and its execution events."""

    def __init__(
        self,
        client: ForkDPO,
        run_id: str,
        task_name: str,
    ) -> None:
        self.client = client
        self.run_id = run_id
        self.task_name = task_name
        self._turn_index = 0
        self._finalized = False

    def __enter__(self) -> TraceContext:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if exc_type is not None:
            self.error(str(exc_val))
            self.finish(status="failed")
        elif not self._finalized:
            self.finish(status="succeeded")

    def user_message(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        self._emit("user_message", {"content": content, **(metadata or {})})

    def assistant_message(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        self._emit("assistant_message", {"content": content, **(metadata or {})})
        self._turn_index += 1

    def tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        call_id: str | None = None,
    ) -> None:
        self._emit(
            "tool_call",
            {
                "id": call_id or f"call_{self._turn_index}",
                "name": name,
                "arguments": arguments,
            },
        )

    def tool_result(
        self,
        output: Any,
        tool_name: str | None = None,
        success: bool = True,
        error: str | None = None,
        state_hash: str | None = None,
    ) -> None:
        self._emit(
            "tool_result",
            {
                "tool_name": tool_name,
                "success": success,
                "output": output,
                "error": error,
            },
            state_hash=state_hash,
        )
        self._turn_index += 1

    def error(self, message: str, category: str | None = None) -> None:
        self._emit("error", {"message": message, "category": category})

    def outcome(self, succeeded: bool, details: dict[str, Any] | None = None) -> None:
        self._emit("outcome", {"succeeded": succeeded, "details": details or {}})
        self.finish(status="succeeded" if succeeded else "failed")

    def finish(self, status: str = "succeeded", total_tokens: int = 0, latency_ms: int = 0) -> None:
        if self._finalized:
            return
        self._finalized = True
        self.client._post(
            f"/api/v1/runs/{self.run_id}/finish",
            {
                "status": status,
                "total_tokens": total_tokens,
                "latency_ms": latency_ms,
            },
        )

    def _emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        state_hash: str | None = None,
    ) -> None:
        redacted = redact_value(payload, self.client.redaction_keys)
        self.client._post(
            f"/api/v1/runs/{self.run_id}/events",
            {
                "turn_index": self._turn_index,
                "event_type": event_type,
                "payload": redacted,
                "state_hash": state_hash,
            },
        )


class ForkDPO:
    """
    ForkDPO Python SDK.
    Note: Observational integrations record traces for diagnostics; counterfactual
    optimization requires a replay-capable environment registered in the Rust core.
    """

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8787",
        project: str = "default",
        timeout: float = 5.0,
        max_retries: int = 2,
        fail_open: bool = True,
        redaction_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.project = project
        self.timeout = timeout
        self.max_retries = max_retries
        self.fail_open = fail_open
        self.redaction_keys = redaction_keys
        self._client = httpx.Client(base_url=self.endpoint, timeout=self.timeout)
        self._project_id: str | None = None

    def ensure_project(self, replay_capability: str = "observational_only") -> str | None:
        if self._project_id is not None:
            return self._project_id
        res = self._post(
            "/api/v1/projects",
            {
                "name": self.project,
                "replay_capability": replay_capability,
            },
        )
        if res and "id" in res:
            self._project_id = str(res["id"])
        return self._project_id

    def trace(
        self,
        task_name: str,
        metadata: dict[str, Any] | None = None,
        replay_capability: str = "observational_only",
    ) -> TraceContext:
        pid = self.ensure_project(replay_capability=replay_capability)
        res = self._post(
            "/api/v1/runs",
            {
                "project_id": pid,
                "project_name": self.project,
                "task_name": task_name,
                "replay_capability": replay_capability,
                "metadata": redact_value(metadata or {}, self.redaction_keys),
            },
        )
        run_id = str(res["id"]) if res and "id" in res else "offline-noop"
        return TraceContext(self, run_id=run_id, task_name=task_name)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(path, json=body)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.1 * (attempt + 1))
        if self.fail_open:
            logger.warning("ForkDPO offline/request failed (%s): %s", path, last_err)
            return None
        raise ForkDPOError(f"ForkDPO request failed ({path}): {last_err}") from last_err

    def close(self) -> None:
        self._client.close()
