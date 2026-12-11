from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def render_prompt_and_completions(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    chosen_msg: dict[str, Any],
    rejected_msg: dict[str, Any],
) -> tuple[list[int], list[int], list[int]]:
    """
    Renders prompt (conditioning context only) and chosen/rejected assistant completions
    using the model's exact chat template, returning (prompt_ids, chosen_ids, rejected_ids).
    Prompt and tool-result tokens are never included in completion_ids.
    """
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=True,
        )
        chosen_full = tokenizer.apply_chat_template(
            messages + [chosen_msg],
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=False,
        )
        rejected_full = tokenizer.apply_chat_template(
            messages + [rejected_msg],
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=False,
        )
        if not chosen_full.startswith(prompt_text) or not rejected_full.startswith(prompt_text):
            raise ValueError(
                "Chat template rendering mismatch: full sequence does not start with prompt prefix"
            )
        chosen_suffix = chosen_full[len(prompt_text):]
        rejected_suffix = rejected_full[len(prompt_text):]
    else:
        prompt_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        ) + "\nassistant: "
        chosen_suffix = _fallback_assistant_text(chosen_msg)
        rejected_suffix = _fallback_assistant_text(rejected_msg)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    chosen_ids = tokenizer.encode(chosen_suffix, add_special_tokens=False)
    rejected_ids = tokenizer.encode(rejected_suffix, add_special_tokens=False)
    return prompt_ids, chosen_ids, rejected_ids


def _fallback_assistant_text(msg: dict[str, Any]) -> str:
    if msg.get("tool_calls"):
        import json
        tc = msg["tool_calls"][0]["function"]
        args = tc["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return f"<tool_call>\n{json.dumps({'name': tc['name'], 'arguments': args})}\n</tool_call>"
    return str(msg.get("content") or "")


def compute_completion_logps(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Computes sum of log-probabilities ONLY over tokens where completion_mask == 1.
    `logits` has shape (B, T, V), `input_ids` and `completion_mask` have shape (B, T).
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = completion_mask[:, 1:].contiguous().float()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs, dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)
    masked_log_probs = token_log_probs * shift_mask
    return masked_log_probs.sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Standard reference-policy DPO objective:
      L_DPO = -E[ log sigma( beta * ( (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                                     - (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ) ) ]
    Returns (loss, chosen_rewards, rejected_rewards).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits_diff = beta * (pi_logratios - ref_logratios)
    losses = -F.logsigmoid(logits_diff)

    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()
