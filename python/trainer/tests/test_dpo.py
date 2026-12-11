from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from forkdpo_trainer.dpo import compute_completion_logps, dpo_loss
from forkdpo_trainer.validation import (
    CONTRACT_VERSION,
    PreferenceDatasetRow,
    TrainingManifest,
    load_manifest,
    load_preference_rows,
)


def test_dpo_loss_matches_hand_computed_example() -> None:
    # Hand computation:
    # pi_w = -2.0, pi_l = -4.0 -> pi_logratio = 2.0
    # ref_w = -3.0, ref_l = -3.5 -> ref_logratio = 0.5
    # delta = pi_logratio - ref_logratio = 1.5
    # beta = 0.2 -> scaled = 0.3
    # loss = -log(sigmoid(0.3)) = log(1 + exp(-0.3))
    beta = 0.2
    pol_c = torch.tensor([-2.0], requires_grad=True)
    pol_r = torch.tensor([-4.0], requires_grad=True)
    ref_c = torch.tensor([-3.0])
    ref_r = torch.tensor([-3.5])

    loss, chosen_rew, rejected_rew = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=beta)
    expected_loss = math.log(1.0 + math.exp(-0.3))
    assert math.isclose(loss.item(), expected_loss, rel_tol=1e-6)
    assert math.isclose(chosen_rew.item(), 0.2 * (-2.0 - (-3.0)), rel_tol=1e-6)
    assert math.isclose(rejected_rew.item(), 0.2 * (-4.0 - (-3.5)), rel_tol=1e-6)

    loss.backward()
    assert pol_c.grad is not None
    assert pol_c.grad.item() < 0
    assert pol_r.grad is not None
    assert pol_r.grad.item() > 0


def test_completion_mask_excludes_prompt_and_tool_tokens() -> None:
    # Sequence of length 5: tokens [0, 1, 2] are prompt/tool-result (mask=0), [3, 4] are assistant (mask=1)
    vocab_size = 8
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.long)

    logits_a = torch.zeros((1, 5, vocab_size), dtype=torch.float32)
    # Perturb logits at prompt positions (0, 1) — must NOT change completion logp
    logits_b = logits_a.clone()
    logits_b[0, 0, :] = 10.0
    logits_b[0, 1, :] = -10.0

    logp_a = compute_completion_logps(logits_a, input_ids, mask)
    logp_b = compute_completion_logps(logits_b, input_ids, mask)
    assert torch.allclose(logp_a, logp_b, atol=1e-6)

    # With uniform logits over vocab=8, each masked token has logp = -ln(8); 2 tokens -> -2*ln(8)
    expected = -2.0 * math.log(vocab_size)
    assert math.isclose(logp_a.item(), expected, rel_tol=1e-5)


def test_contract_validation(tmp_path: Path) -> None:
    ds_file = tmp_path / "pairs.jsonl"
    row = {
        "contract_version": CONTRACT_VERSION,
        "pair_id": "00000000-0000-0000-0000-000000000001",
        "task_id": "00000000-0000-0000-0000-000000000002",
        "run_id": "00000000-0000-0000-0000-000000000003",
        "fork_id": "00000000-0000-0000-0000-000000000004",
        "snapshot_id": "00000000-0000-0000-0000-000000000005",
        "model_revision": "main",
        "messages": [{"role": "user", "content": "Close ticket 104"}],
        "tools": [],
        "chosen_assistant_message": {"role": "assistant", "content": "Calling get_ticket"},
        "rejected_assistant_message": {"role": "assistant", "content": "Done"},
        "chosen_value": 1.0,
        "rejected_value": 0.0,
        "confidence": 0.99,
        "failure_category": "rule_violation",
    }
    ds_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded_rows = load_preference_rows(ds_file)
    assert len(loaded_rows) == 1
    assert isinstance(loaded_rows[0], PreferenceDatasetRow)

    manifest_file = tmp_path / "manifest.json"
    manifest_data = {
        "contract_version": CONTRACT_VERSION,
        "job_id": "00000000-0000-0000-0000-000000000010",
        "project_id": "00000000-0000-0000-0000-000000000011",
        "dataset_id": "00000000-0000-0000-0000-000000000012",
        "dataset_path": str(ds_file),
        "dataset_blake3": "abc123",
        "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "base_model_revision": "main",
        "tokenizer_revision": "main",
        "output_dir": str(tmp_path / "out"),
        "checkpoint_dir": str(tmp_path / "ckpt"),
        "events_log_path": str(tmp_path / "events.jsonl"),
        "result_manifest_path": str(tmp_path / "result.json"),
        "lora": {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05},
        "dpo": {"beta": 0.1, "learning_rate": 5e-5, "epochs": 1},
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")
    m = load_manifest(manifest_file)
    assert isinstance(m, TrainingManifest)
    assert m.base_model_id == "Qwen/Qwen2.5-0.5B-Instruct"
