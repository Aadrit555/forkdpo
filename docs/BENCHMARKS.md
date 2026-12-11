# ForkDPO Benchmark Report

## 1. Test Environment

- **OS / Arch**: Windows 11 (`windows / x86_64`), 16 logical CPU cores
- **GPU**: NVIDIA GeForce RTX 3050 A Laptop GPU (4094 MiB total VRAM, ~2352 MiB free; no `nvcc` CUDA toolkit installed for Rust native compilation)
- **Rust**: `rustc 1.99.1`, `cargo 1.99.1`, release profile (`opt-level = 3`)
- **Python**: CPython `3.12.16`, `torch==2.15.0` (CPU), `transformers==5.27.0`, `peft==0.22.0`, `trl==1.20.0`
- **Model**: `Qwen/Qwen2.5-0.5B-Instruct` (HF snapshot `7ae557604adf67be50417f59c2c2f167def9a775`, F16 on CPU)

---

## 2. Rust Engine & Storage Microbenchmarks (Measured)

Command:
```powershell
cargo test --release -p forkdpo-engine --test benchmarks --offline -j 2 -- --ignored --nocapture
```

| Benchmark | Iterations | Total Time | Avg Latency | Throughput |
|---|---:|---:|---:|---:|
| Ticketing 3-tool workflow (`get` -> `assign` -> `close`) + BLAKE3 state hash | 50 runs | 894.62 ms | **17.89 ms / run** | 55.9 runs/s |
| Snapshot capture (SQLite online backup + BLAKE3 + `ArtifactStore`) | 30 ops | 348.23 ms | **11.61 ms / snap** | 86.1 snaps/s |
| Branch restore (BLAKE3 verify + SQLite online restore + hash check) | 30 ops | 352.50 ms | **11.75 ms / branch** | 85.1 branches/s |
| Beta-Binomial 200-pt quadrature (`beta_binomial_prob_a_gt_b`) | 10,000 evals | 51.38 ms | **0.0051 ms / eval** | 194,628 evals/s |
| Append-only event persistence + secret redaction (SQLite WAL) | 200 events | 38.30 ms | **0.19 ms / event** | 5,222 events/s |

**Key Takeaway**: ForkDPO's entire deterministic counterfactual orchestration overhead (snapshot + isolated branch restore + 3 real SQLite tool calls + state hashing + statistical scoring) is **~41 ms per branch**, meaning environment state management is negligible compared to LLM inference latency.

---

## 3. Model Inference & End-to-End DPO/LoRA Benchmarks (Measured)

| Workload | Build / Mode | Measured Result |
|---|---|---|
| `mistral.rs` dummy warmup (`Qwen2.5-0.5B-Instruct`, CPU F16) | Debug (`dev`) | 11.97 s |
| `mistral.rs` dummy warmup (`Qwen2.5-0.5B-Instruct`, CPU F16) | Release (`opt-level=3`) | **0.14 s – 0.16 s** (**~80x speedup**) |
| Held-out evaluation (`forkdpo evaluate --repeats 1`, 2 tasks) | Release CPU | Avg **15,824 ms / task** (`0/2`, `100%` premature stop) |
| Full E2E (`model_e2e_test`: base run + snapshot + Python DPO/LoRA 1 epoch + Rust LoRA reload + eval) | Release CPU + Python CPU | **107.51 s total**; LoRA eval **16,663 ms** (`0/1`) |

---

## 4. Quality Gate Summary (All Executed & Passing)

- `cargo fmt --all -- --check`: Pass
- `cargo clippy --workspace --all-targets --offline -- -D warnings`: Pass (0 warnings)
- `cargo test --workspace --offline -j 2`: **9 passed, 0 failed** (1 `#[ignore]`d E2E test)
- `cargo test --release -p forkdpo-engine --test model_e2e_test --offline -- --ignored`: **1 passed, 0 failed** (`107.51 s`)
- `cargo test --release -p forkdpo-engine --test benchmarks --offline -- --ignored`: **1 passed, 0 failed** (`1.77 s`)
- `ruff check python/`: Pass (`All checks passed!`)
- `pytest python/trainer/tests python/sdk/tests`: **4 passed, 0 failed** (`3.70 s`)
