# ForkDPO — Plain-English Guide to Your Project

This document explains **what ForkDPO is**, **what it actually does**, **how every piece works**, and **every small concept inside it** — in plain English, with zero buzzwords.

---

## 1. The Core Problem (In One Picture)

Imagine an AI assistant trying to close a customer support ticket.
To close a ticket safely, the company's rules say:
1. Read the ticket first (`get_ticket`)
2. Assign it to a real, authorized support agent (`assign_ticket`)
3. Close it with a reason code and a clear note (`close_ticket`)

A small AI model often messes up step 1 or step 2 — for example, it tries to call `close_ticket` immediately, or it stops talking after reading the ticket without actually closing it.

**Knowing that the AI failed is easy. Fixing it is hard.**
To fix it, you need to ask:
> *"At the exact moment the AI made the wrong choice, what would have happened if it had tried a different action instead?"*

**ForkDPO** answers that question by running real experiments on copies of the database, finding which actions actually succeed, and teaching the AI to prefer the winning action over the losing one.

```mermaid
flowchart LR
    A["1. AI runs a task<br/>and fails"] --> B["2. Find the exact turn<br/>where it went wrong"]
    B --> C["3. Save a clean copy<br/>of the database before that turn"]
    C --> D["4. Try several candidate<br/>actions on separate copies"]
    D --> E["5. Count which actions<br/>actually finish the task"]
    E --> F["6. Save (Good, Bad) pairs<br/>into a dataset"]
    F --> G["7. Train a small LoRA patch<br/>in Python using DPO"]
    G --> H["8. Load the patch back into Rust<br/>and test on new tasks"]
```

---

## 2. How the Project Is Split (Rust vs. Python)

Think of ForkDPO as a **restaurant**:
- **Rust is the entire building, kitchen, register, and manager.** It runs the tools, saves the database, copies snapshots, counts wins/losses, serves the HTTP API, and runs the AI model locally.
- **Python is a single specialist machine in the back** that only does one job: updating neural network weights during training (plus a tiny Python helper library so Python developers can send logs to Rust).

```mermaid
flowchart TD
    subgraph Rust["Rust Workspace (The Main Program)"]
        CLI["forkdpo-cli<br/>(Terminal commands)"]
        API["forkdpo-server<br/>(HTTP REST API)"]
        SDK_R["forkdpo-sdk<br/>(Rust client)"]
        ENG["forkdpo-engine<br/>(Ticketing, Snapshots, Replay, Eval)"]
        INF["forkdpo-inference<br/>(Runs Qwen model locally)"]
        STO["forkdpo-storage<br/>(SQLite DB + File Store)"]
        COR["forkdpo-core<br/>(Shared data shapes & rules)"]
    end

    subgraph Python["Python (Only ML Training & Client)"]
        PY_TR["forkdpo_trainer<br/>(PyTorch + LoRA + DPO)"]
        PY_SDK["forkdpo<br/>(Python client)"]
    end

    CLI --> ENG
    API --> STO
    PY_SDK -->|HTTP JSON| API
    SDK_R -->|HTTP JSON| API
    ENG --> INF
    ENG --> STO
    ENG -->|Launches & watches| PY_TR
    PY_TR -->|Saves LoRA files| INF
```

---

## 3. Every Small Concept Explained Simply

### A. Agent & Tool-Calling Concepts

| Concept | Plain-English Meaning |
|---|---|
| **Tool** | A function the AI is allowed to call, like `get_ticket(ticket_id=104)` or `close_ticket(...)`. |
| **Tool Schema** | A JSON rulebook telling the AI what tools exist, what arguments each takes, and what types those arguments must be (e.g., `ticket_id` must be an integer). |
| **Tool Call** | The AI outputting structured JSON asking the program to run a specific tool. |
| **Tool Result** | The real output (or error message) returned by the program after running that tool, fed back to the AI so it can decide what to do next. |
| **Turn** | One back-and-forth step: the AI thinks and either calls a tool or replies with plain text. |
| **Premature Stop** | When the AI replies with a final text message ("I looked at the ticket!") even though the task is not actually finished in the database. |
| **Observational vs. Replay-Capable** | *Observational* means ForkDPO only watches and logs what your agent did. *Replay-Capable* means ForkDPO controls the environment (like the SQLite ticketing DB) and can safely rewind and test "what-if" branches. |

---

### B. Storage, Hashing & Snapshot Concepts

| Concept | Plain-English Meaning |
|---|---|
| **SQLite** | A lightweight database stored in a single file (`data/forkdpo.db`). No separate database server is needed. |
| **WAL Mode (Write-Ahead Logging)** | A SQLite setting that lets one part of the program read the database while another part is writing to it, without corrupting anything. |
| **SQLite Online Backup API** | SQLite's built-in safe way to copy a live database file page-by-page while respecting transactions (much safer than copying the `.db` file with `cp`/`copy`, which can corrupt a live WAL database). |
| **BLAKE3 Hash** | A very fast digital fingerprint of a file or database state. If even 1 byte changes, the hash completely changes. |
| **Content-Addressed Artifact Store** | Instead of naming a file `dataset_final_v2.jsonl`, ForkDPO hashes its contents (say `a94f...`) and saves it under that hash. Before using any file later, ForkDPO re-hashes it to prove it wasn't corrupted or tampered with. |
| **Append-Only Event Log** | Past events in the `events` table are never edited or deleted. Every action is added as a new row with a timestamp, so you always have an honest audit trail. |
| **Secret Redaction** | Before saving any event or API payload, ForkDPO scans for keys like `api_key`, `token`, `password`, and prefixes like `sk-`, `hf_`, and replaces them with `[REDACTED]`. |

---

### C. Counterfactual & Statistics Concepts

| Concept | Plain-English Meaning |
|---|---|
| **State Hash** | A BLAKE3 fingerprint of all tables (`tickets`, `comments`) in the ticketing database. Two branches are proven to start from the exact same state if their state hashes match. |
| **Snapshot** | A frozen, verified copy of the ticketing database taken right before the AI makes a decision. |
| **Branch** | A fresh, isolated copy of the database restored from a snapshot into its own temporary folder. Whatever happens inside Branch A cannot touch Branch B or the original database. |
| **Divergence Localization** | Finding the first turn where two runs of the same task started from the **same state hash** and **same conversation**, but picked **different actions** (or where a single failed run first hit an error or stopped too early). |
| **Candidate Action** | One possible move the AI could make at that turn (the failed action it actually took, an action from another run, or a new action sampled from the model). Duplicate actions are removed by comparing their canonical JSON signature. |
| **Continuation** | Running the AI forward from a candidate action inside an isolated branch until the task passes, fails, or hits the turn limit. |
| **Monte Carlo Value $\hat{V}(a)$** | Running the same candidate action $N$ times (with different random seeds) and dividing successes by valid runs: $\hat{V}(a) = S(a) / N(a)$. Infrastructure crashes (like timeouts) are tracked separately so they don't count as task failures. |
| **Beta-Binomial Posterior** | A statistical check that asks: *"Given $S$ wins and $F$ losses for Action A vs. Action B, how sure are we that A is truly better than B?"* If we only ran 1 sample, we can't be sure — so ForkDPO rejects uncertain pairs instead of guessing. |
| **Length Bias** | A common training trap where all "good" answers happen to be longer than "bad" answers, causing the model to just babble longer. ForkDPO measures average character lengths of chosen vs. rejected actions and flags bias. |

---

### D. Machine Learning, DPO & LoRA Concepts

| Concept | Plain-English Meaning |
|---|---|
| **Base Model** | The pre-trained AI model (`Qwen/Qwen2.5-0.5B-Instruct`, ~500 million parameters) downloaded from Hugging Face. Its original weights are never overwritten. |
| **LoRA (Low-Rank Adaptation)** | Instead of changing all 500 million weights in the base model, LoRA freezes the base model and attaches tiny trainable "patch" matrices (`r=8, alpha=16`) to the attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`). The resulting patch (`adapter_model.safetensors`) is only a few megabytes. |
| **Safetensors** | A safe, fast file format for storing model weights without Python `pickle` security risks. |
| **DPO (Direct Preference Optimization)** | A training formula that takes `(prompt, chosen_action, rejected_action)` and nudges the model's weights to increase the probability of `chosen_action` and decrease the probability of `rejected_action`, without letting the model drift too far from the original reference model (controlled by $\beta$). |
| **Reference Policy ($\pi_{\text{ref}}$)** | The original unmodified model used as an anchor in the DPO formula. In `worker.py`, we compute reference probabilities by temporarily turning off the LoRA patch (`with model.disable_adapter():`) — which saves half the memory! |
| **Assistant-Only Token Masking** | A prompt contains system rules, user messages, and tool results. We set `mask = 0` on all of those tokens and `mask = 1` **only** on the AI's own decision tokens. That way, the model never wastes training trying to predict user messages or database outputs. |
| **Held-Out Evaluation** | Testing the model before and after training on tasks it **never** saw during mining or training, so you know if it genuinely improved or got worse. |

---

## 4. Module-by-Module Walkthrough

Here is what every single folder and file in your repository does:

### Rust Crates (`crates/`)

1. **`crates/forkdpo-core`** — *The shared vocabulary*
   - `errors.rs`: Defines `ForkDpoError` (`Validation`, `NotFound`, `StateMismatch`, `ReplayIneligible`, `ArtifactIntegrity`, `Security`, etc.).
   - `config.rs`: Loads paths, bind address (`127.0.0.1:8787`), model ID, max turns, and timeout from defaults or `FORKDPO_*` env vars.
   - `redaction.rs`: Masks secrets in JSON and strings.
   - `domain/mod.rs`: Structs and enums for every entity (`Project`, `Task`, `Run`, `Event`, `Snapshot`, `Branch`, `Fork`, `CandidateAction`, `Continuation`, `PreferencePair`, `Dataset`, `TrainingJob`, `EvaluationRun`, `Artifact`).
   - `contracts/mod.rs`: Version `1.0.0` JSON schemas shared with Python (`TrainingManifest`, `PreferenceDatasetRow`, `TrainingProgressEvent`, `TrainingResultManifest`, `DoctorReport`).

2. **`crates/forkdpo-storage`** — *The memory*
   - `migrations/0001_initial.sql`: Creates all 20+ SQLite tables with primary and foreign keys.
   - `database/mod.rs`: Opens SQLite in WAL mode, turns on foreign keys, runs migrations, runs `PRAGMA integrity_check`.
   - `artifacts/mod.rs`: Writes bytes atomically via temp files, hashes with BLAKE3, prevents `../` path traversal, verifies files/directories before reading.
   - `repositories/mod.rs`: All SQL queries for saving/loading projects, runs, append-only events, snapshots, forks, pairs, datasets, evaluations, and training job leases + crash recovery.

3. **`crates/forkdpo-inference`** — *The AI brain runner*
   - `providers/mod.rs`: Defines the `InferenceProvider` trait (`generate`) so ForkDPO isn't locked to one library.
   - `templates/mod.rs`: Parses Qwen2.5 `<tool_call>...</tool_call>` blocks strictly — malformed JSON or unknown tool names become `InvalidToolCall`, never silently fixed.
   - `mistral/mod.rs`: Uses `mistralrs` (`0.8.1`) to load `Qwen/Qwen2.5-0.5B-Instruct` locally from your cache, run chat + tool calls, and load trained PEFT LoRA adapters via `LoraModelBuilder`.

4. **`crates/forkdpo-engine`** — *The core intelligence*
   - `environments/mod.rs`: Defines `ReplayableEnvironment` — the interface any future environment (coding sandbox, SQL DB, etc.) can implement.
   - `environments/ticketing.rs`: Real SQLite customer-support backend with 7 tools (`get_ticket`, `search_tickets`, `search_customer`, `assign_ticket`, `update_ticket`, `add_comment`, `close_ticket`) and strict business rules.
   - `snapshots/mod.rs`: Captures SQLite backups into `ArtifactStore` and spawns isolated, hash-verified branch databases.
   - `agents/mod.rs`: `AgentRunner` runs multi-turn conversations, executes tools, records every event + turn snapshot, and checks task completion against actual DB state.
   - `replay/mod.rs`: `CounterfactualEngine` localizes divergence/failures, deduplicates candidate actions, runs isolated branch continuations, and mines pairs.
   - `mining/mod.rs`: Computes Monte Carlo values $\hat{V}(a)$ and runs the 200-point Beta-Binomial posterior test.
   - `datasets/mod.rs`: Validates pairs, removes duplicates, checks length bias, and exports versioned `.jsonl` files.
   - `evaluation/mod.rs`: Runs held-out tasks multiple times and computes success rate, invalid call rate, premature stop rate, token cost, and latency.
   - `training/mod.rs`: `TrainerSupervisor` writes the manifest, spawns the Python trainer process, tracks heartbeats & progress events, verifies the output LoRA adapter, and registers the new `ModelRevision`.

5. **`crates/forkdpo-server`** — *The HTTP API*
   - `lib.rs`: Axum web server bound to `127.0.0.1:8787` with `/health`, `/api/v1/openapi.json`, and endpoints for projects, runs, events, tasks, models, forks, datasets, jobs, and artifacts.

6. **`crates/forkdpo-cli`** — *The command-line tool*
   - `main.rs`: `forkdpo` binary with `init`, `doctor`, `serve`, `projects`, `runs`, `tasks`, `models`, `mine`, `datasets`, `train`, `jobs`, `evaluate`, and `artifacts`.

7. **`crates/forkdpo-sdk`** — *The Rust client*
   - `lib.rs`: `ForkDpoClient` and `TraceHandle` for Rust agents to log traces to `forkdpo serve`.

---

### Python Packages (`python/`)

1. **`python/sdk` (`forkdpo`)**:
   - `client.py`: `ForkDPO` client and `with client.trace(...) as trace:` context manager with retries and fail-open behavior if the server is offline.
   - `redaction.py`: Strips secrets before sending events over HTTP.

2. **`python/trainer` (`forkdpo_trainer`)**:
   - `validation.py`: Pydantic validation of `TrainingManifest`, `PreferenceDatasetRow`, and output `adapter_config.json` + `adapter_model.safetensors`.
   - `dpo.py`: Exact chat-template rendering, `compute_completion_logps` (assistant-only masking), and `dpo_loss`.
   - `lora.py`: Configures PEFT `LoraConfig` (`r=8`, `lora_alpha=16`, `q/k/v/o_proj`).
   - `worker.py`: CLI worker (`python -m forkdpo_trainer.worker --manifest ...`) that splits train/val, runs DPO + AdamW updates, streams progress events, saves checkpoints, and writes `result_manifest.json`.

---

## 5. How Data Flows End-to-End

```mermaid
sequenceDiagram
    participant CLI as forkdpo CLI
    participant Eng as forkdpo-engine
    participant Env as Ticketing SQLite DB
    participant LLM as mistral.rs (Qwen2.5)
    participant Py as Python DPO Worker

    CLI->>Eng: 1. forkdpo mine
    Eng->>Env: Create fresh DB & run task
    Eng->>LLM: Generate action (turn 0..N)
    LLM-->>Eng: Tool call or premature text
    Eng->>Eng: Capture SQLite Snapshot (BLAKE3)
    Eng->>Env: Restore isolated Branches (A, B, ...)
    Eng->>LLM: Continue each branch
    Eng->>Eng: Monte Carlo + Beta-Binomial filter
    Eng->>Eng: Export verified pairs.jsonl

    CLI->>Eng: 2. forkdpo train
    Eng->>Py: Spawn worker with TrainingManifest
    Py->>Py: Load Qwen2.5 + PEFT LoRA + DPO updates
    Py-->>Eng: Save adapter_model.safetensors
    Eng->>Eng: Verify BLAKE3 & register ModelRevision

    CLI->>Eng: 3. forkdpo evaluate
    Eng->>LLM: Load base + trained LoRA adapter
    Eng->>Env: Run held-out tasks & record metrics
```

---

## 6. Further Reading in This Repo

- Full technical deep-dive: [docs/REPORT.md](docs/REPORT.md)
- Measured speeds & latencies: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- Security & replay safety rules: [docs/security.md](docs/security.md)
- Architecture overview: [docs/architecture.md](docs/architecture.md)
