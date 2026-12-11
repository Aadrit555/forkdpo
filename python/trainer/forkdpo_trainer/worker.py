from __future__ import annotations

import argparse
import json
import random
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from forkdpo_trainer import CONTRACT_VERSION
from forkdpo_trainer.dpo import compute_completion_logps, dpo_loss, render_prompt_and_completions
from forkdpo_trainer.lora import apply_lora
from forkdpo_trainer.validation import (
    PreferenceDatasetRow,
    TrainingManifest,
    load_manifest,
    load_preference_rows,
    validate_adapter_dir,
)


def emit_event(log_path: Path, job_id: str, event_type: str, **kwargs: Any) -> None:
    event = {
        "contract_version": CONTRACT_VERSION,
        "job_id": job_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "event_type": event_type,
        **kwargs,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def select_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def encode_pair_tensors(
    tokenizer: Any,
    row: PreferenceDatasetRow,
    max_seq_length: int,
    max_prompt_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prompt_ids, chosen_ids, rejected_ids = render_prompt_and_completions(
        tokenizer,
        row.messages,
        row.tools,
        row.chosen_assistant_message,
        row.rejected_assistant_message,
    )
    if len(prompt_ids) > max_prompt_length:
        prompt_ids = prompt_ids[-max_prompt_length:]

    max_comp = max(16, max_seq_length - len(prompt_ids))
    chosen_ids = chosen_ids[:max_comp]
    rejected_ids = rejected_ids[:max_comp]

    chosen_seq = prompt_ids + chosen_ids
    chosen_mask = [0] * len(prompt_ids) + [1] * len(chosen_ids)

    rejected_seq = prompt_ids + rejected_ids
    rejected_mask = [0] * len(prompt_ids) + [1] * len(rejected_ids)

    return (
        torch.tensor([chosen_seq], dtype=torch.long),
        torch.tensor([chosen_mask], dtype=torch.long),
        torch.tensor([rejected_seq], dtype=torch.long),
        torch.tensor([rejected_mask], dtype=torch.long),
    )


def run_training(manifest: TrainingManifest) -> dict[str, Any]:
    events_path = Path(manifest.events_log_path)
    result_path = Path(manifest.result_manifest_path)
    output_dir = Path(manifest.output_dir)
    checkpoint_dir = Path(manifest.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    random.seed(manifest.dpo.seed)
    torch.manual_seed(manifest.dpo.seed)

    device = select_device(manifest.device_preference)
    emit_event(events_path, manifest.job_id, "started", message=f"device={device}")

    rows = load_preference_rows(manifest.dataset_path)
    random.shuffle(rows)
    if len(rows) > 1 and manifest.dpo.val_split_ratio > 0:
        val_count = max(1, int(len(rows) * manifest.dpo.val_split_ratio))
        val_rows = rows[:val_count]
        train_rows = rows[val_count:]
    else:
        val_rows = []
        train_rows = rows

    tokenizer = AutoTokenizer.from_pretrained(
        manifest.base_model_id,
        revision=manifest.tokenizer_revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = (
        torch.float16
        if (device.type == "cuda" and (manifest.dpo.fp16 or not manifest.dpo.bf16))
        else (torch.bfloat16 if (device.type == "cuda" and manifest.dpo.bf16) else torch.float32)
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        manifest.base_model_id,
        revision=manifest.base_model_revision,
        torch_dtype=dtype,
        trust_remote_code=False,
    )
    if device.type == "cuda":
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False
    model = apply_lora(base_model, manifest.lora)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=manifest.dpo.learning_rate,
        weight_decay=manifest.dpo.weight_decay,
    )

    total_steps = max(1, len(train_rows) * manifest.dpo.epochs)
    global_step = 0
    last_train_loss: float | None = None
    last_margin: float | None = None
    last_val_loss: float | None = None

    for epoch in range(manifest.dpo.epochs):
        optimizer.zero_grad()
        for idx, row in enumerate(train_rows):
            c_ids, c_mask, r_ids, r_mask = encode_pair_tensors(
                tokenizer,
                row,
                manifest.dpo.max_seq_length,
                manifest.dpo.max_prompt_length,
            )
            c_ids, c_mask = c_ids.to(device), c_mask.to(device)
            r_ids, r_mask = r_ids.to(device), r_mask.to(device)

            # Reference logps with LoRA adapters disabled (no extra model copy needed!)
            with torch.no_grad(), model.disable_adapter():
                ref_c_logits = model(input_ids=c_ids).logits
                ref_r_logits = model(input_ids=r_ids).logits
                ref_c_logps = compute_completion_logps(ref_c_logits, c_ids, c_mask)
                ref_r_logps = compute_completion_logps(ref_r_logits, r_ids, r_mask)

            pol_c_logits = model(input_ids=c_ids).logits
            pol_r_logits = model(input_ids=r_ids).logits
            pol_c_logps = compute_completion_logps(pol_c_logits, c_ids, c_mask)
            pol_r_logps = compute_completion_logps(pol_r_logits, r_ids, r_mask)

            loss, chosen_rew, rejected_rew = dpo_loss(
                pol_c_logps,
                pol_r_logps,
                ref_c_logps,
                ref_r_logps,
                beta=manifest.dpo.beta,
            )
            scaled_loss = loss / manifest.dpo.gradient_accumulation_steps
            scaled_loss.backward()

            if (idx + 1) % manifest.dpo.gradient_accumulation_steps == 0 or (idx + 1) == len(train_rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            last_train_loss = float(loss.item())
            last_margin = float((chosen_rew - rejected_rew).item())

            emit_event(
                events_path,
                manifest.job_id,
                "step",
                step=global_step,
                total_steps=total_steps,
                epoch=float(epoch + (idx + 1) / len(train_rows)),
                loss=last_train_loss,
                reward_margin=last_margin,
                chosen_logp=float(pol_c_logps.mean().item()),
                rejected_logp=float(pol_r_logps.mean().item()),
            )

        if val_rows:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for vrow in val_rows:
                    c_ids, c_mask, r_ids, r_mask = encode_pair_tensors(
                        tokenizer,
                        vrow,
                        manifest.dpo.max_seq_length,
                        manifest.dpo.max_prompt_length,
                    )
                    c_ids, c_mask = c_ids.to(device), c_mask.to(device)
                    r_ids, r_mask = r_ids.to(device), r_mask.to(device)
                    with model.disable_adapter():
                        ref_c_logps = compute_completion_logps(model(input_ids=c_ids).logits, c_ids, c_mask)
                        ref_r_logps = compute_completion_logps(model(input_ids=r_ids).logits, r_ids, r_mask)
                    pol_c_logps = compute_completion_logps(model(input_ids=c_ids).logits, c_ids, c_mask)
                    pol_r_logps = compute_completion_logps(model(input_ids=r_ids).logits, r_ids, r_mask)
                    vloss, _, _ = dpo_loss(pol_c_logps, pol_r_logps, ref_c_logps, ref_r_logps, manifest.dpo.beta)
                    val_losses.append(float(vloss.item()))
            last_val_loss = sum(val_losses) / len(val_losses)
            emit_event(events_path, manifest.job_id, "validation", step=global_step, val_loss=last_val_loss)
            model.train()

        ckpt_path = checkpoint_dir / f"epoch_{epoch + 1}"
        model.save_pretrained(ckpt_path, safe_serialization=True)

    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    cfg_sha, weights_sha = validate_adapter_dir(output_dir, manifest.base_model_id)

    result = {
        "contract_version": CONTRACT_VERSION,
        "job_id": manifest.job_id,
        "success": True,
        "base_model_id": manifest.base_model_id,
        "base_model_revision": manifest.base_model_revision,
        "tokenizer_revision": manifest.tokenizer_revision,
        "adapter_dir": str(output_dir),
        "adapter_config_hash": cfg_sha,
        "adapter_weights_hash": weights_sha,
        "total_steps": global_step,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "final_reward_margin": last_margin,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "device_used": str(device),
        "error_message": None,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    emit_event(events_path, manifest.job_id, "completed", step=global_step)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="ForkDPO DPO + LoRA training worker")
    parser.add_argument("--manifest", required=True, help="Path to TrainingManifest JSON")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    try:
        run_training(manifest)
    except Exception as exc:
        err_result = {
            "contract_version": CONTRACT_VERSION,
            "job_id": manifest.job_id,
            "success": False,
            "base_model_id": manifest.base_model_id,
            "base_model_revision": manifest.base_model_revision,
            "tokenizer_revision": manifest.tokenizer_revision,
            "adapter_dir": manifest.output_dir,
            "adapter_config_hash": None,
            "adapter_weights_hash": None,
            "total_steps": 0,
            "final_train_loss": None,
            "final_val_loss": None,
            "final_reward_margin": None,
            "train_examples": 0,
            "val_examples": 0,
            "device_used": "unknown",
            "error_message": f"{exc}\n{traceback.format_exc()}",
            "finished_at": datetime.now(UTC).isoformat(),
        }
        Path(manifest.result_manifest_path).write_text(json.dumps(err_result, indent=2), encoding="utf-8")
        emit_event(Path(manifest.events_log_path), manifest.job_id, "failed", message=str(exc))
        raise


if __name__ == "__main__":
    main()
