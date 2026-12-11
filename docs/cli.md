# ForkDPO CLI Reference

Binary: `forkdpo` (`crates/forkdpo-cli/src/main.rs`).

## Global Flags

| Flag | Type | Description |
|---|---|---|
| `--json` | `bool` | Emit machine-readable JSON output |
| `--help` | flag | Print help |
| `--version` | flag | Print version |

## Subcommands

| Command | Arguments & Flags | Description |
|---|---|---|
| `init` | none | Initialize SQLite DB, `ArtifactStore`, default model revision, and 4 ticketing tasks |
| `doctor` | none | Inspect OS, CPU, GPU/VRAM, `nvcc`, Rust inference, and Python trainer readiness |
| `serve` | `--bind <ADDR>` | Start Axum REST API server (default `127.0.0.1:8787`) |
| `projects list` | none | List registered projects |
| `projects create` | `<NAME> [--description <STR>] [--replay-capable]` | Create project (`observational_only` by default) |
| `runs list` | `[--project-id <UUID>]` | List recorded runs |
| `runs inspect` | `<ID>` | Inspect run metadata and append-only event log |
| `tasks list` | `[--project-id <UUID>]` | List tasks |
| `models list` | none | List registered models |
| `models inspect` | `<ID>` | Inspect model and its base/LoRA revisions |
| `mine` | `--project <STR>` (`support-ticketing`), `--dataset-name <STR>` (`ticketing-dpo-v1`), `--samples <U64>` (`2`) | Collect trajectories, localize divergence, run counterfactual branches, export dataset |
| `datasets list` | none | List preference datasets |
| `datasets inspect` | `<ID>` | Inspect dataset metadata, length-bias stats, and pairs |
| `datasets export` | `<ID> --out <PATH>` | Export verified dataset JSONL artifact to `<PATH>` |
| `train` | `--dataset-id <UUID>` (required), `--model-revision-id <UUID>`, `--beta <F64>` (`0.1`), `--epochs <USIZE>` (`2`), `--device <STR>` (`auto`) | Launch Python DPO/LoRA trainer worker and register output `ModelRevision` |
| `jobs list` | none | List training jobs |
| `jobs inspect` | `<ID>` | Inspect training job status, worker PID, and metrics |
| `evaluate` | `--project <STR>` (`support-ticketing`), `--model-revision-id <UUID>`, `--repeats <USIZE>` (`2`) | Evaluate base or LoRA model revision on `HeldOut` tasks |
| `artifacts list` | none | List content-addressed artifacts |
