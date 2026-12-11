<div align="center">
<img width="1254" height="1254" alt="image" src="https://github.com/user-attachments/assets/721d6c6f-7c12-4363-b940-71611b34659b" />

# ForkDPO

**Counterfactual execution, divergence mining, and LoRA DPO training for tool-calling agents.**

Rust core (`mistral.rs`, SQLite, Axum) | Python ML worker (`PyTorch`, `PEFT`, `Transformers`)

</div>

## Status

- **Tested**: Windows 11 x86_64 (`Qwen/Qwen2.5-0.5B-Instruct`, `TicketingEnvironment` and `KvStoreEnvironment`, Rust CPU inference via `mistral.rs` + Python CUDA DPO/LoRA training on RTX 3050 4GB).
- **Untested**: Linux, macOS, and Rust `mistral.rs` CUDA feature (`cuda` feature off by default; `scripts/setup_trainer.sh` untested).

## Results

Measured on held-out `TicketingEnvironment` tasks (`3` tasks x `2` repeats, `n=6` trials, `temperature=0.0`) using `Qwen/Qwen2.5-0.5B-Instruct` in Rust `mistral.rs` (`opt-level=3`). Preference pairs (`2` pairs) were mined by `forkdpo mine` (`--samples 2`) and trained on RTX 3050 CUDA (`torch 2.11.0+cu128`).

| Policy | Held-Out Tasks | Success (`n`) | Wilson 95% CI | Invalid Tool Calls | Premature Stop | Avg Latency |
|---|---|---|---|---|---|---|
| Base (`main`) | `support-ticketing` (`HeldOut`) | `0/6` (`0.0%`) | `[0.0%, 39.0%]` | `0.0%` | `100.0%` | `28,833 ms` |
| CUDA DPO LoRA (`6 epochs`) | `support-ticketing` (`HeldOut`) | `3/6` (`50.0%`) | `[18.8%, 81.2%]` | `0.0%` | `50.0%` | `31,158 ms` |

Run config: LoRA `r=8`, `lora_alpha=16`, `lr=5e-5`, `beta=0.1`, `6` epochs (`final_train_loss=0.0872`, `final_val_loss=0.1462`, `final_reward_margin=+2.3957`), `2` mined pairs (`1` train / `1` val), RTX 3050 4GB CUDA (`67 s` training), seeds `100`/`101`/`42`.

## Why Divergence-Point Pairing

Standard trajectory-level DPO scores whole multi-turn rollouts, mixing early correct tool calls with later mistakes and diluting credit assignment.
ForkDPO localizes the earliest turn where trajectories diverge at an identical SQLite BLAKE3 state hash, clones that exact snapshot into isolated branches, and scores competing single-step actions by Monte Carlo continuation outcomes.
Only the assistant decision tokens at the fork point receive gradient updates; prompt context and tool responses are masked out during training.

```mermaid
flowchart LR
    A["Failed Run<br/>(AgentRunner)"] --> B["Fork Point<br/>(localize_divergence)"]
    B --> C["Isolated Branches<br/>(SnapshotManager)"]
    C --> D["MC + Beta-Binomial<br/>(estimate_action_value)"]
    D --> E["Verified JSONL<br/>(DatasetEngine)"]
    E -->|"Contract v1.0.0<br/>TrainingManifest"| F["Python LoRA DPO<br/>(worker.py)"]
    F -->|"adapter_model.safetensors"| G["Rust Reload & Eval<br/>(MistralRsProvider)"]
```

## Verifier and Failure Modes

- **Verifier**: `ReplayableEnvironment::verify_task` (`TicketingEnvironment::verify_task`) inspects persisted SQLite tables (`tickets`, `comments`) against `task.expected_outcome` constraints (`status`, `priority`, `require_inspected`, `require_assigned`, `assigned_agent_id`, `require_resolution`, `min_comments`).
- **Earliest failure**: `CounterfactualEngine::localize_divergence` compares turn snapshots against a sibling trajectory at identical `state_hash`, or falls back to the first `Error`, failed `ToolResult`, or `AssistantMessage` premature stop.
- **Outcome-verified pairs**: `evaluate_preference_pair` requires `valid_samples >= min_samples` (`2`), `value_gap >= min_value_gap` (`0.25`), and Beta-Binomial posterior $P(p_{\text{chosen}} > p_{\text{rejected}}) \ge 0.80$ with `Beta(1.0, 1.0)` priors (`PreferenceSelectionConfig`). `validate_pair` rejects duplicate actions, non-positive value gaps, and non-assistant formats.
- **Known failure modes**: Verifier checks only fields listed in `expected_outcome`. Rollouts remain nondeterministic when `temperature > 0`. `ObservationalOnly` projects are rejected for replay (`ReplayIneligible`). Malformed `<tool_call>` JSON or unknown tool names are recorded as `InvalidToolCall` and never auto-repaired.

## Environments

Two replay-capable environments implement `ReplayableEnvironment` (`crates/forkdpo-engine/src/environments/mod.rs`):

1. `TicketingEnvironment` (`customer-support-ticketing`): 7 tools (`get_ticket`, `search_tickets`, `search_customer`, `assign_ticket`, `update_ticket`, `add_comment`, `close_ticket`) with inspect-before-modify, authorized-agent, and resolution rules.
2. `KvStoreEnvironment` (`kv-config-store`): 4 tools (`kv_get`, `kv_set`, `kv_delete`, `kv_list`) with inspect-before-update/delete and protected-key rules.

```rust
pub trait ReplayableEnvironment: Send + Sync {
    fn name(&self) -> &str;
    fn version(&self) -> &str;
    fn tool_schemas(&self) -> Vec<ToolSchema>;
    fn validate_action(&self, call: &ToolCall) -> Result<()>;
    fn execute_tool(&self, call: &ToolCall) -> Result<ToolResult>;
    fn state_hash(&self) -> Result<String>;
    fn read_state(&self) -> Result<Value>;
    fn verify_task(&self, task: &Task) -> Result<TaskVerification>;
    fn create_snapshot_file(&self, dest_path: &Path) -> Result<PathBuf>;
    fn db_path(&self) -> &Path;
}
```

## Requirements

| Component | Requirement | Notes |
|---|---|---|
| Rust | `stable`, Edition `2021` | `rustfmt`, `clippy` components |
| Inference | `mistralrs 0.8.1` | CPU default; `cuda` feature optional |
| Default model | `Qwen/Qwen2.5-0.5B-Instruct` (`main`) | ~0.5B params; disk size not documented |
| Python (trainer) | `>=3.11, <3.14` | `torch>=2.5.0`, `transformers>=4.46.0`, `peft>=0.13.0`, `trl>=0.12.0`, `safetensors>=0.4.5`, `accelerate>=1.0.0`, `datasets>=3.0.0`, `pydantic>=2.9.0` |
| Python (SDK) | `>=3.10` | `httpx>=0.27.0`, `pydantic>=2.9.0` |
| OS | Windows 11 tested | Linux and macOS untested |

## Quickstart

**npm / npx (after installing `forkdpo-cli` via Cargo):**
```bash
cargo install --git https://github.com/Aadrit555/forkdpo --locked forkdpo-cli
npm install -g forkdpo
npx forkdpo doctor
```

**Windows (PowerShell):**
```powershell
./scripts/setup_trainer.ps1
cargo run --release -p forkdpo-cli -- init
cargo run --release -p forkdpo-cli -- doctor
cargo run --release -p forkdpo-cli -- mine --project support-ticketing --dataset-name ticketing-dpo-v1 --samples 4
cargo run --release -p forkdpo-cli -- datasets list
cargo run --release -p forkdpo-cli -- train --dataset-id <DATASET_UUID> --epochs 2
cargo run --release -p forkdpo-cli -- evaluate --project support-ticketing --model-revision-id <REV_UUID>
```

**Linux / macOS (Bash, `setup_trainer.sh` untested on Linux/macOS):**
```bash
chmod +x scripts/setup_trainer.sh && ./scripts/setup_trainer.sh
cargo run --release -p forkdpo-cli -- init
cargo run --release -p forkdpo-cli -- doctor
cargo run --release -p forkdpo-cli -- mine --project support-ticketing --dataset-name ticketing-dpo-v1 --samples 4
```

`--samples 4` provides stronger Beta-Binomial separation than the minimum; `--samples 2` is a smoke test only because a `1/2` vs `0/2` split yields weak posterior confidence. Full reference: [docs/cli.md](docs/cli.md) and [docs/api.md](docs/api.md).

## Architecture

| Crate / Package | Inputs -> Outputs |
|---|---|
| `forkdpo-core` | Env/TOML -> `ForkDpoConfig`, domain structs, `1.0.0` contracts, redacted JSON |
| `forkdpo-storage` | Domain structs / bytes -> SQLite WAL rows, BLAKE3-addressed artifacts |
| `forkdpo-inference` | `GenerationRequest` -> `GenerationResponse` via `mistral.rs` base or LoRA |
| `forkdpo-engine` | Tasks + snapshots + provider -> trajectories, branches, datasets, trained revisions, eval metrics |
| `forkdpo-server` | HTTP JSON -> Axum REST responses (`/api/v1/*`, `/api/v1/openapi.json`, `/health`) |
| `forkdpo-cli` | CLI args -> `forkdpo` commands and `--json` output |
| `forkdpo-sdk` / `python/sdk` | Agent trace calls -> HTTP ingest payloads with secret redaction |
| `python/trainer` | `TrainingManifest` + JSONL -> DPO/LoRA `adapter_model.safetensors` + `TrainingResultManifest` |

`ArtifactStore` stores `SnapshotDb`, `PreferenceDatasetJsonl`, `LoraAdapter`, and `TrainingManifest` under `<artifacts_dir>/<type>/<blake3_hash>` (`EvaluationReport` and `TrainingResult` variants exist in `forkdpo-core` but persist to SQLite/job dirs today).

## Limitations and Roadmap

- CLI drives `mine`, `train`, and `evaluate`; REST endpoints currently cover ingest and inspection.
- `Qwen/Qwen2.5-0.5B-Instruct` stops prematurely on multi-step ticketing tasks without more training pairs or a larger model.
- CUDA training and Linux/macOS runs remain to be verified.

## Development

```powershell
# Rust gates
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Python gates (Windows)
python/trainer/.venv/Scripts/ruff check python/
python/trainer/.venv/Scripts/python -m pytest python/trainer/tests python/sdk/tests

# Python gates (Linux/macOS)
python/trainer/.venv/bin/ruff check python/
python/trainer/.venv/bin/python -m pytest python/trainer/tests python/sdk/tests
```

Security and replay safety rules: [docs/security.md](docs/security.md). Technical guide: [docs/module.md](docs/module.md).
