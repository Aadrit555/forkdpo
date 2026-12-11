# ForkDPO Architecture

## Rust-First Ownership

Rust owns all operational intelligence:
- Domain entities, append-only event log, and SQLite persistence (`forkdpo-storage`).
- Stateful `ReplayableEnvironment` execution and SQLite online-backup snapshots (`forkdpo-engine`).
- Counterfactual divergence localization, branch isolation, Monte Carlo value estimation, and Beta-Binomial preference filtering.
- Local inference via `mistral.rs` (`forkdpo-inference`), including LoRA adapter loading and held-out evaluation.
- CLI (`forkdpo-cli`), REST API (`forkdpo-server`), and Rust SDK (`forkdpo-sdk`).

## Python Boundary

Python is strictly isolated to:
1. `python/sdk` (`forkdpo`): lightweight HTTP client for instrumenting Python agents.
2. `python/trainer` (`forkdpo_trainer`): supervised local worker invoked by `TrainerSupervisor` via `TrainingManifest` JSON, streaming `TrainingProgressEvent` JSONL, and returning `TrainingResultManifest` JSON with `adapter_config.json` and `adapter_model.safetensors`.
