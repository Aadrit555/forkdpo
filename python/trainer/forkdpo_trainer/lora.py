from __future__ import annotations

from typing import Any

from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from forkdpo_trainer.validation import LoraConfigSpec


def build_lora_config(spec: LoraConfigSpec) -> LoraConfig:
    task_type = getattr(TaskType, spec.task_type, TaskType.CAUSAL_LM)
    return LoraConfig(
        r=spec.r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        target_modules=spec.target_modules,
        bias=spec.bias,
        task_type=task_type,
    )


def apply_lora(model: Any, spec: LoraConfigSpec) -> PeftModel:
    cfg = build_lora_config(spec)
    peft_model = get_peft_model(model, cfg)
    return peft_model
