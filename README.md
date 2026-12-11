# ForkDPO

**Rust-First Agent Reliability, Counterfactual Execution & Preference Optimization Platform.**

ForkDPO captures tool-calling agent executions, localizes the earliest verified decision failure, clones the exact pre-decision environment state into isolated branches, evaluates alternative candidate actions via genuine model continuations, estimates action values with Monte Carlo + Beta-Binomial posterior selection, exports outcome-verified preference datasets, trains LoRA DPO adapters in an isolated Python worker, and loads/evaluates the optimized adapter back in Rust (`mistral.rs`).

## Architecture

- **Rust Core (`crates/`)**:
  - `forkdpo-core`: Domain models, versioned Rust<->Python contracts (`1.0.0`), config, error types, secret redaction.
  - `forkdpo-storage`: SQLite + WAL + SQLx migrations, content-addressed BLAKE3 artifact store, persistent job queue with leases & startup recovery.
  - `forkdpo-inference`: `InferenceProvider` trait, `mistral.rs` (`0.8.1`) base + LoRA adapter loading, Qwen2.5 / OpenAI tool-call parsing.
  - `forkdpo-engine`: `ReplayableEnvironment` contract, SQLite customer-support ticketing environment, SQLite online-backup snapshot/branch manager, counterfactual divergence engine, Monte Carlo + Beta-Binomial estimator, dataset engine, evaluation engine, Python trainer supervisor.
  - `forkdpo-server`: Axum REST API (`/api/v1/...`, `/api/v1/openapi.json`, `/health`).
  - `forkdpo-cli`: `forkdpo` CLI binary (`init`, `doctor`, `serve`, `projects`, `runs`, `tasks`, `models`, `mine`, `datasets`, `train`, `jobs`, `evaluate`, `artifacts`).
  - `forkdpo-sdk`: Rust agent SDK.
- **Python Boundary (`python/`)**:
  - `python/sdk`: `forkdpo` Python SDK with observational/replay capability separation, retries, and secret redaction.
  - `python/trainer`: `forkdpo_trainer` DPO + PEFT LoRA worker (`worker.py`, `dpo.py`, `lora.py`, `validation.py`).

## Quickstart (Windows PowerShell)

```powershell
# 1. Initialize local DB, artifacts, and default ticketing tasks
cargo run -p forkdpo-cli -- init

# 2. Check hardware, GPU/VRAM, Rust inference, and Python training readiness
cargo run -p forkdpo-cli -- doctor

# 3. Setup Python trainer environment (if not yet installed)
./scripts/setup_trainer.ps1

# 4. Run counterfactual mining -> dataset -> DPO LoRA training -> held-out evaluation
cargo run -p forkdpo-cli -- mine --project support-ticketing --dataset-name ticketing-dpo-v1 --samples 2
cargo run -p forkdpo-cli -- datasets list
cargo run -p forkdpo-cli -- train --dataset-id <DATASET_UUID> --epochs 2
cargo run -p forkdpo-cli -- evaluate --project support-ticketing --model-revision-id <OPTIMIZED_REV_UUID>
```

## Quality Gates

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python/trainer/.venv/Scripts/python.exe -m pytest python/trainer/tests python/sdk/tests
```
