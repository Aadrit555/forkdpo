from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forkdpo_trainer import CONTRACT_VERSION


class LoraConfigSpec(BaseModel):
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


class DpoHyperparams(BaseModel):
    beta: float = 0.1
    learning_rate: float = 5e-5
    epochs: int = 2
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 1024
    max_prompt_length: int = 768
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    val_split_ratio: float = 0.1
    seed: int = 42
    fp16: bool = False
    bf16: bool = False
    load_in_4bit: bool = False


class TrainingManifest(BaseModel):
    contract_version: str
    job_id: str
    project_id: str
    dataset_id: str
    dataset_path: str
    dataset_blake3: str
    base_model_id: str
    base_model_revision: str
    tokenizer_revision: str
    output_dir: str
    checkpoint_dir: str
    events_log_path: str
    result_manifest_path: str
    lora: LoraConfigSpec
    dpo: DpoHyperparams
    device_preference: str = "auto"


class PreferenceDatasetRow(BaseModel):
    contract_version: str
    pair_id: str
    task_id: str
    run_id: str
    fork_id: str
    snapshot_id: str
    model_revision: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    chosen_assistant_message: dict[str, Any]
    rejected_assistant_message: dict[str, Any]
    chosen_value: float
    rejected_value: float
    confidence: float
    failure_category: str | None = None


def load_manifest(path: str | Path) -> TrainingManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = TrainingManifest.model_validate(data)
    if manifest.contract_version != CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported contract_version '{manifest.contract_version}', expected '{CONTRACT_VERSION}'"
        )
    return manifest


def load_preference_rows(dataset_path: str | Path) -> list[PreferenceDatasetRow]:
    rows: list[PreferenceDatasetRow] = []
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = PreferenceDatasetRow.model_validate_json(stripped)
            if row.contract_version != CONTRACT_VERSION:
                raise ValueError(
                    f"Row {idx} contract_version '{row.contract_version}' != '{CONTRACT_VERSION}'"
                )
            rows.append(row)
    if not rows:
        raise ValueError("Preference dataset is empty")
    return rows


def validate_adapter_dir(adapter_dir: str | Path, expected_base_model: str) -> tuple[str, str]:
    d = Path(adapter_dir)
    cfg_path = d / "adapter_config.json"
    weights_path = d / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {d}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {d}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_name = cfg.get("base_model_name_or_path")
    if base_name != expected_base_model:
        raise ValueError(
            f"Adapter base_model_name_or_path '{base_name}' != expected '{expected_base_model}'"
        )

    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    return cfg_sha, weights_sha
