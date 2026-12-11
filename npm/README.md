# forkdpo

`forkdpo` CLI launcher by Aadrit — Counterfactual execution, divergence mining, and LoRA DPO training for tool-calling agents.

## Install

```bash
npm install -g forkdpo
```

Or run directly without global install:

```bash
npx forkdpo --help
```

## Prerequisite (Rust CLI binary)

`forkdpo` delegates to the Rust `forkdpo` binary on `PATH`. Install it once with Cargo:

```bash
cargo install --git https://github.com/Aadrit555/forkdpo --locked forkdpo-cli
```

## Usage

```bash
# 1. Initialize workspace & inspect system capabilities
npx forkdpo init
npx forkdpo doctor

# 2. Mine counterfactual preference pairs
npx forkdpo mine --project support-ticketing --dataset-name ticketing-dpo-v1 --samples 4

# 3. Train LoRA DPO adapter & evaluate
npx forkdpo datasets list
npx forkdpo train --dataset-id <DATASET_UUID> --epochs 2
npx forkdpo evaluate --project support-ticketing --model-revision-id <REV_UUID>
```

Repository: https://github.com/Aadrit555/forkdpo
