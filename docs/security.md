# ForkDPO Security & Replay Safety

1. **Registered Tools Only**: The runtime only executes tools declared in the environment's canonical schema; unknown tool names and invalid JSON arguments are rejected and recorded as `InvalidToolCall` / `InvalidArguments`.
2. **Replay Eligibility**: `ObservationalOnly` projects/runs are blocked from counterfactual replay (`ForkDpoError::ReplayIneligible`). Only explicit `ReplayCapable` environments with isolated snapshot/restore semantics can be forked.
3. **Branch Isolation**: Every counterfactual candidate runs against an independent SQLite database restored via SQLite's online backup API, verified by BLAKE3 state hash before execution.
4. **Artifact Integrity**: Artifacts are written to temporary files, hashed with BLAKE3, atomically persisted, and verified before use. Path traversal (`..`, root/prefix components) is rejected by `ArtifactStore::resolve_safe`.
5. **Secret Redaction**: Both Rust (`forkdpo_core::redaction::redact_json`) and Python (`forkdpo.redaction.redact_value`) redact sensitive keys (`api_key`, `token`, `secret`, `password`, `authorization`, `bearer`, etc.) and token prefixes (`sk-`, `hf_`, `ghp_`) before persistence.
6. **Loopback Binding**: `forkdpo serve` binds to `127.0.0.1:8787` by default. Do not expose to public networks without adding authentication and TLS.
