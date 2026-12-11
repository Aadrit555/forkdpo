# ForkDPO Verification & Non-Qwen Benchmark Report

## 1. Test Suites Executed

- **Rust formatting**: `cargo fmt --all -- --check` — passed.
- **Rust static analysis**: `cargo clippy --workspace --all-targets -- -D warnings` — passed.
- **Rust test suite**: `cargo test --workspace` — `10` passed (`forkdpo-core` 1, `forkdpo-engine` 4, `integration_tests` 2, `forkdpo-inference` 2, `api_tests` 1), `0` failed, `2` ignored (`benchmarks`, `model_e2e_test`).
- **Python lint & tests**: `ruff check python/` — passed; `pytest python/trainer/tests python/sdk/tests` — `4` passed, `0` failed.

## 2. Hardware & Runtime Environment

- **OS / Arch**: Windows 11 `x86_64` (16 CPU cores)
- **GPU**: NVIDIA GeForce RTX 3050 A Laptop GPU (`4094 MiB` total VRAM, `2537 MiB` free)
- **Python Trainer**: Python `3.12.16`, `torch_cuda_available: true` (GPU active for LoRA/DPO training)
- **Rust Inference**: `mistral.rs 0.8.1` on CPU (`nvcc` not installed on PATH; `rust_cuda_enabled: false`)

## 3. Held-Out Evaluation & Mining (`support-ticketing`, `n=6`, `repeats=2`)

| Model & Policy | Held-Out Success (`n`) | Wilson 95% CI | Invalid Tool Calls | Arg Error Rate | Error Recovery | Premature Stop | Avg Calls/Task | Avg Latency |
|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (DPO LoRA, 6 epochs) | `3/6` (`50.0%`) | `[18.8%, 81.2%]` | `0.0%` | — | — | `50.0%` | — | `31,158 ms` |
| `unsloth/Llama-3.2-1B-Instruct` (Base) | `0/6` (`0.0%`) | `[0.0%, 39.0%]` | `3.5%` | `87.7%` | `50.0%` | `16.7%` | `9.17` | `200,688 ms` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` (Base) | `0/6` (`0.0%`) | `[0.0%, 39.0%]` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `0.00` | `8,300 ms` |
| `Qwen/Qwen2.5-0.5B-Instruct` (Base) | `0/6` (`0.0%`) | `[0.0%, 39.0%]` | `0.0%` | — | — | `100.0%` | — | `28,833 ms` |

### Non-Qwen Mining Observations (`--samples 2`)

- **`unsloth/Llama-3.2-1B-Instruct`**: Executed `16` counterfactual continuations across `2` localized forks (`1h 14m 53s` CPU). Candidate `72a18b03-06f0-4655-92ee-e23b6308c894` succeeded `1/2` (`50.0%`) vs `0/2` (`0.0%`) on competing actions; the Beta-Binomial gate (`P >= 0.80`) rejected exporting the pair because `1/2` vs `0/2` yields `P ≈ 0.70 < 0.80`.
- **`HuggingFaceTB/SmolLM2-135M-Instruct`**: Executed `16` continuations across `4` forks (`7m 03s` CPU); `8` failed with `invalid_json` (emitted Python code blocks instead of `<tool_call>` JSON) and `8` with `premature_stop`, yielding `0` pairs.

## 4. Rust Engine Deterministic Benchmarks (`cargo test --release -p forkdpo-engine --test benchmarks`)

| Operation | Batch Size | Total Time | Avg / Op |
|---|---|---|---|
| Ticketing 3-tool workflow + BLAKE3 hash | `50` runs | `793.23 ms` | `15.86 ms` |
| Snapshot capture (SQLite backup + BLAKE3 + ArtifactStore) | `30` ops | `267.86 ms` | `8.93 ms` |
| Branch restore + hash verify | `30` ops | `278.87 ms` | `9.30 ms` |
| Beta-Binomial 200-pt quadrature | `10,000` evals | `38.10 ms` | `0.0038 ms` |
| Append-only event + redaction | `200` events | `22.48 ms` | `0.11 ms` |
