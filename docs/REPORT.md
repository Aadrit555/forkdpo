# ForkDPO — Simplified Technical Report

## 1. What We Made and Why

**ForkDPO** is a **Rust-first Agent Reliability, Counterfactual Debugging, and Preference Optimization Platform**.

When an AI tool-calling agent fails a task (e.g., trying to close a support ticket before inspecting or assigning it), simply knowing "the run failed" does not tell you:
1. **Which exact decision** caused the failure.
2. **What alternative action** at that exact state would have succeeded.
3. **How to train the model** so it chooses the better action next time.

ForkDPO solves all three in one loop:
- **Capture**: Records every user message, assistant action, tool call, tool result, and database state hash.
- **Snapshot & Fork**: Takes a consistent SQLite snapshot right before the failure turn and spawns isolated branch copies.
- **Counterfactual Replay**: Executes alternative candidate actions against real application code in those isolated branches and continues with real model inference.
- **Monte Carlo + Statistics**: Estimates action success probability $V(a) = S(a) / N(a)$ and uses a Beta-Binomial posterior test to keep only statistically confident chosen/rejected preference pairs.
- **DPO + LoRA Training**: Trains a lightweight LoRA adapter in an isolated Python worker using Direct Preference Optimization (DPO), masking out prompt and tool-result tokens so only assistant decisions are trained.
- **Rust Reload & Evaluation**: Loads the trained `adapter_model.safetensors` back into Rust (`mistral.rs`) and evaluates both base and optimized models on held-out tasks.

---

## 2. Core Concepts Defined

- **Replay-Capable vs. Observational-Only**: An *observational* integration only logs events; it cannot safely re-run actions. A *replay-capable* environment (like our SQLite ticketing backend) can snapshot, restore, and execute counterfactual actions in isolation without touching production.
- **Content-Addressed Artifact Store**: Files (snapshots, JSONL datasets, LoRA adapters) are hashed with **BLAKE3** and stored by their hash. Any tampering or partial write is detected immediately via hash verification.
- **SQLite WAL & Online Backup API**: Write-Ahead Logging (`WAL`) allows concurrent reads during writes. Instead of unsafe file copying, ForkDPO uses SQLite's C-level online backup API (`rusqlite::backup::Backup`) to produce transactionally consistent snapshots.
- **Divergence Localization**: Finding the earliest turn where two trajectories on the same task diverge at an identical environment state hash (or the earliest error/premature-stop turn on a failed run).
- **Monte Carlo Action Value Estimation**: Running $N(a)$ independent continuations from a candidate action $a$ and computing $\hat{V}(a) = S(a) / N(a)$, excluding infrastructure errors from $N(a)$.
- **Beta-Binomial Posterior Selection**: Modeling each action's true success rate as $\text{Beta}(1 + S, 1 + F)$ and computing $P(p_{\text{chosen}} > p_{\text{rejected}})$ via 200-point numerical quadrature. Uncertain pairs are rejected.
- **DPO (Direct Preference Optimization)**: Optimizing the policy $\pi_\theta$ directly from `(prompt, chosen, rejected)` pairs relative to a frozen reference policy $\pi_{\text{ref}}$:
  $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right]\right)\right]$$
- **LoRA (Low-Rank Adaptation)**: Freezing the base model weights and training small low-rank matrices ($r=8, \alpha=16$) on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), saved as `adapter_config.json` + `adapter_model.safetensors`.

---

## 3. Rust Architecture & Language Concepts Used

### Workspace Crates
1. `forkdpo-core`: Pure domain types, `1.0.0` Rust<->Python contracts, config, error enum, and secret redaction.
2. `forkdpo-storage`: SQLite + SQLx migrations (`0001_initial.sql`), repositories, `ArtifactStore`, and job crash-recovery.
3. `forkdpo-inference`: `InferenceProvider` trait, `MistralRsProvider` (`mistralrs 0.8.1`), and `<tool_call>` parser.
4. `forkdpo-engine`: `ReplayableEnvironment` trait, `TicketingEnvironment`, `SnapshotManager`, `AgentRunner`, `CounterfactualEngine`, `DatasetEngine`, `EvaluationEngine`, and `TrainerSupervisor`.
5. `forkdpo-server`: Axum HTTP REST API (`/api/v1/*`, `/api/v1/openapi.json`, `/health`).
6. `forkdpo-cli`: Clap CLI binary (`forkdpo`).
7. `forkdpo-sdk`: Rust client SDK (`ForkDpoClient`, `TraceHandle`).

### Key Rust Keywords & Primitives Explained from Scratch
- **Ownership & Borrowing (`&T`, `&mut T`)**: Every value has one owner; borrowing lets functions read (`&T`) or mutate (`&mut T`) without copying or data races.
- **`struct` & `enum`**: `struct` groups fields (e.g., `PreferencePair`); `enum` defines closed variants with attached data (e.g., `ParsedAssistantAction::ToolCalls`, `FinalText`, `InvalidToolCall`).
- **`Result<T, E>` & `Option<T>` + `?`**: Rust has no `null` or exceptions. Functions that can fail return `Result`, and `?` propagates errors cleanly up the call stack.
- **`trait` & `impl`**: A `trait` defines an interface (like `ReplayableEnvironment` or `InferenceProvider`); `impl Trait for Type` implements it. `Box<dyn ReplayableEnvironment>` enables runtime polymorphism across future environments.
- **`async` / `.await` & `tokio`**: Non-blocking concurrency for HTTP requests, database I/O, and subprocess supervision.
- **`Arc<T>` & `Mutex<T>`**: `Arc` (Atomic Reference Counting) shares ownership safely across threads (e.g., `AppState` in Axum); `Mutex` ensures only one thread mutates a SQLite `Connection` at a time.
- **Key Crates**: `tokio` (async runtime), `axum` (HTTP server), `sqlx` (async SQLite + migrations), `rusqlite` (SQLite online backup API), `clap` (CLI parser), `serde` / `serde_json` (JSON serialization), `blake3` (fast cryptographic hashing), `thiserror` / `anyhow` (typed & application errors), `mistralrs` (local LLM + LoRA inference).

---

## 4. Python Technicalities & Tech Stack

Python is restricted strictly to **ML training** (`python/trainer`) and the **Python agent SDK** (`python/sdk`):
- **`uv`**: Fast Python environment and package manager creating an isolated `.venv` with Python `3.12`.
- **PyTorch (`torch==2.15.0`)**: Tensor computation, autograd backward pass, `AdamW` optimizer, and gradient clipping.
- **Transformers (`transformers==5.27.0`)**: Loads `Qwen/Qwen2.5-0.5B-Instruct` weights, tokenizer, and exact chat template (`apply_chat_template`).
- **PEFT (`peft==0.22.0`)**: Applies LoRA adapters (`get_peft_model`) and exports `adapter_config.json` + `adapter_model.safetensors`.
- **Assistant-Only Token Masking (`dpo.py`)**: Prompt tokens and tool-result tokens are masked (`0` in `completion_mask`) so `compute_completion_logps` only sums log-probabilities over the chosen/rejected assistant action tokens.
- **Memory-Efficient Reference Policy (`worker.py`)**: Uses `with torch.no_grad(), model.disable_adapter():` to compute $\pi_{\text{ref}}$ log-probabilities from the same base model without loading a second copy into RAM/VRAM.
- **Pydantic (`pydantic==2.14.4`)**: Strictly validates `TrainingManifest` and `PreferenceDatasetRow` against `CONTRACT_VERSION = "1.0.0"`.

---

## 5. Tests and Why Each Exists

### Rust Unit & Integration Tests (`cargo test --workspace`)
1. `redacts_sensitive_keys_and_tokens` (`forkdpo-core`): Proves secrets (`api_key`, `Authorization`, `sk-`, `hf_`) are stripped before persistence.
2. `parses_valid_qwen_tool_call` & `rejects_invalid_json_and_unknown_tool` (`forkdpo-inference`): Proves malformed JSON or hallucinated tool names are never silently repaired.
3. `rejects_insufficient_samples_or_uncertain_pairs`, `accepts_clear_winner_with_sufficient_samples`, `excludes_infra_failures_from_denominator` (`forkdpo-engine`): Proves statistical gating rejects noisy pairs and separates infra crashes from task failures.
4. `ticketing_rules_and_snapshot_branch_isolation` (`forkdpo-engine`): Proves business rules (inspect before assign/close, authorized agent check), snapshot/restore hash equivalence, concurrent branch isolation, and **corrupted snapshot rejection**.
5. `counterfactual_mining_dataset_export_and_job_recovery` (`forkdpo-engine`): Proves end-to-end divergence localization, counterfactual continuation, dataset JSONL export + BLAKE3 verification, and stale `running` job recovery on restart.
6. `api_health_openapi_and_run_lifecycle_with_redaction` (`forkdpo-server`): Proves REST API endpoints, run lifecycle, and secret redaction over HTTP.

### Real Model E2E Test (`model_e2e_test`, `--ignored`)
- `real_model_dpo_train_and_rust_lora_load_e2e`: Loads `Qwen/Qwen2.5-0.5B-Instruct` in Rust `mistral.rs`, captures a real run & snapshot, trains a real LoRA DPO adapter in Python, loads that adapter back into Rust `MistralRsProvider::load_with_lora`, and runs held-out evaluation.

### Python Tests (`pytest` + `ruff`)
1. `test_dpo_loss_matches_hand_computed_example`: Verifies `dpo_loss` against an exact analytical hand calculation and checks gradient signs.
2. `test_completion_mask_excludes_prompt_and_tool_tokens`: Verifies perturbing prompt logits has zero effect on completion log-probabilities.
3. `test_contract_validation`: Verifies `CONTRACT_VERSION = "1.0.0"` manifest and JSONL parsing.
4. `test_sdk_redaction`: Verifies Python SDK secret redaction.
