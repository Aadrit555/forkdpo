use crate::agents::AgentRunSummary;
use crate::mining::{estimate_action_value, evaluate_preference_pair, PreferenceSelectionConfig};
use crate::snapshots::SnapshotManager;
use chrono::Utc;
use forkdpo_core::domain::*;
use forkdpo_core::{ForkDpoConfig, ForkDpoError, Result};
use forkdpo_inference::templates::{canonical_assistant_tool_call_message, tool_schema_to_json};
use forkdpo_inference::{ChatMessage, GenerationRequest, InferenceProvider, ParsedAssistantAction};
use forkdpo_storage::Repository;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Instant;
use uuid::Uuid;

pub struct DivergenceLocalization {
    pub turn_index: i64,
    pub snapshot: Snapshot,
    pub shared_messages: Vec<ChatMessage>,
    pub reason: String,
    pub verified_divergence: bool,
    pub comparison_run_id: Option<Uuid>,
    pub failed_action: Option<ToolCall>,
    pub failed_text: Option<String>,
    pub sibling_action: Option<ToolCall>,
}

pub struct CounterfactualEngine {
    repo: Repository,
    snapshots: SnapshotManager,
    cfg: ForkDpoConfig,
}

impl CounterfactualEngine {
    pub fn new(repo: Repository, snapshots: SnapshotManager, cfg: ForkDpoConfig) -> Self {
        Self {
            repo,
            snapshots,
            cfg,
        }
    }

    /// Compares a failed trajectory against an optional sibling trajectory on the same task,
    /// verifying identical preceding messages and environment state hash at the divergence point.
    pub async fn localize_divergence(
        &self,
        failed: &AgentRunSummary,
        sibling: Option<&AgentRunSummary>,
    ) -> Result<Option<DivergenceLocalization>> {
        if failed.run.replay_capability != ReplayCapability::ReplayCapable {
            return Err(ForkDpoError::ReplayIneligible(
                "cannot localize counterfactual fork on observational_only run".into(),
            ));
        }

        let failed_events = self.repo.list_events_for_run(failed.run.id).await?;

        if let Some(sib) = sibling {
            let sib_events = self.repo.list_events_for_run(sib.run.id).await?;
            let failed_calls = extract_turn_tool_calls(&failed_events);
            let sib_calls = extract_turn_tool_calls(&sib_events);

            for (turn_idx, snap, msgs) in &failed.turn_snapshots {
                let f_call = failed_calls
                    .iter()
                    .find(|(t, _)| t == turn_idx)
                    .map(|(_, c)| c.clone());
                let s_call = sib_calls
                    .iter()
                    .find(|(t, _)| t == turn_idx)
                    .map(|(_, c)| c.clone());

                let sib_snap = sib
                    .turn_snapshots
                    .iter()
                    .find(|(t, _, _)| t == turn_idx)
                    .map(|(_, s, _)| s);

                if let Some(ss) = sib_snap {
                    if ss.content_hash != snap.content_hash {
                        // State already diverged earlier; stop verified comparison
                        break;
                    }
                    if f_call.as_ref().map(|c| c.canonical_signature())
                        != s_call.as_ref().map(|c| c.canonical_signature())
                    {
                        return Ok(Some(DivergenceLocalization {
                            turn_index: *turn_idx,
                            snapshot: snap.clone(),
                            shared_messages: msgs.clone(),
                            reason: "verified trajectory divergence at identical state hash".into(),
                            verified_divergence: true,
                            comparison_run_id: Some(sib.run.id),
                            failed_action: f_call,
                            failed_text: None,
                            sibling_action: s_call,
                        }));
                    }
                }
            }
        }

        // Fallback: localize earliest error/rule_violation or premature stop turn on the failed trajectory
        let first_err_turn = failed_events
            .iter()
            .find(|e| {
                e.event_type == EventType::Error
                    || (e.event_type == EventType::ToolResult
                        && e.payload.get("success").and_then(|v| v.as_bool()) == Some(false))
                    || e.event_type == EventType::AssistantMessage
            })
            .map(|e| e.turn_index)
            .unwrap_or(0);

        let Some((turn_idx, snap, msgs)) = failed
            .turn_snapshots
            .iter()
            .find(|(t, _, _)| *t == first_err_turn)
            .or_else(|| failed.turn_snapshots.first())
        else {
            return Ok(None);
        };

        let failed_calls = extract_turn_tool_calls(&failed_events);
        let failed_action = failed_calls
            .iter()
            .find(|(t, _)| t == turn_idx)
            .map(|(_, c)| c.clone());
        let failed_text = if failed_action.is_none() {
            failed_events
                .iter()
                .find(|e| e.turn_index == *turn_idx && e.event_type == EventType::AssistantMessage)
                .and_then(|e| e.payload.get("content").and_then(|v| v.as_str()))
                .map(ToString::to_string)
        } else {
            None
        };

        Ok(Some(DivergenceLocalization {
            turn_index: *turn_idx,
            snapshot: snap.clone(),
            shared_messages: msgs.clone(),
            reason: format!("earliest verified failure at turn {turn_idx}"),
            verified_divergence: false,
            comparison_run_id: None,
            failed_action,
            failed_text,
            sibling_action: None,
        }))
    }

    /// Generates deduplicated candidate actions at the fork point, executes counterfactual
    /// continuations in isolated branches, and returns any statistically verified PreferencePairs.
    #[allow(clippy::too_many_arguments)]
    pub async fn mine_fork(
        &self,
        loc: &DivergenceLocalization,
        task: &Task,
        project_id: Uuid,
        source_run_id: Uuid,
        policy: &Policy,
        environment_revision_id: Uuid,
        env_name: &str,
        tool_schemas: &[ToolSchema],
        provider: &dyn InferenceProvider,
        selection_cfg: &PreferenceSelectionConfig,
        samples_per_candidate: u64,
    ) -> Result<(Fork, Vec<PreferencePair>)> {
        let prompt_json = serde_json::to_value(&loc.shared_messages)
            .map_err(|e| ForkDpoError::Internal(e.to_string()))?;
        let tools_json = Value::Array(tool_schemas.iter().map(tool_schema_to_json).collect());

        let fork = Fork {
            id: Uuid::new_v4(),
            project_id,
            task_id: task.id,
            source_run_id,
            comparison_run_id: loc.comparison_run_id,
            snapshot_id: loc.snapshot.id,
            turn_index: loc.turn_index,
            reason: loc.reason.clone(),
            verified_divergence: loc.verified_divergence,
            shared_prompt_json: prompt_json.clone(),
            tool_schemas_json: tools_json.clone(),
            created_at: Utc::now(),
        };
        self.repo.insert_fork(&fork).await?;

        let mut candidates: Vec<(CandidateAction, Option<ToolCall>)> = Vec::new();
        let mut seen_sigs = HashSet::new();

        if let Some(fa) = &loc.failed_action {
            self.push_candidate(
                &fork,
                CandidateProvenance::FailedAction,
                fa,
                &mut seen_sigs,
                &mut candidates,
            )
            .await?;
        } else if let Some(ft) = &loc.failed_text {
            let sig = format!("final_text:{}", blake3::hash(ft.as_bytes()).to_hex());
            if seen_sigs.insert(sig.clone()) {
                let cand = CandidateAction {
                    id: Uuid::new_v4(),
                    fork_id: fork.id,
                    provenance: CandidateProvenance::FailedAction,
                    action_json: json!({"role": "assistant", "content": ft}),
                    canonical_signature: sig,
                    raw_assistant_text: ft.clone(),
                    is_valid_schema: true,
                    created_at: Utc::now(),
                };
                self.repo.insert_candidate(&cand).await?;
                candidates.push((cand, None));
            }
        }
        if let Some(sa) = &loc.sibling_action {
            self.push_candidate(
                &fork,
                CandidateProvenance::SiblingTrajectory,
                sa,
                &mut seen_sigs,
                &mut candidates,
            )
            .await?;
        }
        if let Some(gt) = &task.ground_truth_first_action {
            if loc.turn_index == 0 {
                self.push_candidate(
                    &fork,
                    CandidateProvenance::GroundTruthSpec,
                    gt,
                    &mut seen_sigs,
                    &mut candidates,
                )
                .await?;
            }
        }

        // Sample additional alternatives from current policy
        for sample_idx in 0..3u64 {
            let req = GenerationRequest {
                messages: loc.shared_messages.clone(),
                tools: tool_schemas.to_vec(),
                temperature: (policy.temperature + 0.3).min(1.0),
                top_p: policy.top_p,
                max_tokens: policy.max_tokens,
                seed: Some(1000 + sample_idx),
            };
            if let Ok(resp) = provider.generate(req).await {
                if let ParsedAssistantAction::ToolCalls { calls, .. } = resp.action {
                    if let Some(first) = calls.first() {
                        self.push_candidate(
                            &fork,
                            CandidateProvenance::PolicySampled,
                            first,
                            &mut seen_sigs,
                            &mut candidates,
                        )
                        .await?;
                    }
                }
            }
        }

        // If the base policy only produced FinalText (premature stop) with no tool-call candidates,
        // sample again with an explicit tool-continuation prompt so the policy explores real tools.
        if candidates.iter().all(|(_, call)| call.is_none()) {
            let mut explore_msgs = loc.shared_messages.clone();
            explore_msgs.push(ChatMessage {
                role: "user".into(),
                content: Some(
                    "Do not stop yet. Call the next required tool now using valid JSON arguments."
                        .into(),
                ),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            for sample_idx in 0..3u64 {
                let req = GenerationRequest {
                    messages: explore_msgs.clone(),
                    tools: tool_schemas.to_vec(),
                    temperature: 0.7,
                    top_p: policy.top_p,
                    max_tokens: policy.max_tokens,
                    seed: Some(2000 + sample_idx),
                };
                if let Ok(resp) = provider.generate(req).await {
                    if let ParsedAssistantAction::ToolCalls { calls, .. } = resp.action {
                        if let Some(first) = calls.first() {
                            self.push_candidate(
                                &fork,
                                CandidateProvenance::PolicySampled,
                                first,
                                &mut seen_sigs,
                                &mut candidates,
                            )
                            .await?;
                        }
                    }
                }
            }
        }

        let mut estimates = Vec::new();
        for (cand, opt_call) in &candidates {
            let mut conts = Vec::new();
            for s in 0..samples_per_candidate.min(selection_cfg.max_samples) {
                let seed = 42 + s;
                let cont = if let Some(call) = opt_call {
                    self.run_candidate_continuation(
                        &fork,
                        cand,
                        call,
                        &loc.snapshot,
                        &loc.shared_messages,
                        task,
                        project_id,
                        policy,
                        environment_revision_id,
                        env_name,
                        tool_schemas,
                        provider,
                        seed,
                    )
                    .await?
                } else {
                    self.run_text_stop_continuation(
                        &fork,
                        cand,
                        &loc.snapshot,
                        task,
                        project_id,
                        policy,
                        environment_revision_id,
                        env_name,
                        seed,
                    )
                    .await?
                };
                conts.push(cont);
            }
            let est = estimate_action_value(cand.id, &conts);
            estimates.push((cand.clone(), est));
        }

        let mut pairs = Vec::new();
        for i in 0..estimates.len() {
            for j in 0..estimates.len() {
                if i == j {
                    continue;
                }
                let (chosen_cand, chosen_est) = &estimates[i];
                let (rejected_cand, rejected_est) = &estimates[j];
                if let Some(conf) =
                    evaluate_preference_pair(chosen_est, rejected_est, selection_cfg)
                {
                    let chosen_str =
                        serde_json::to_string(&chosen_cand.action_json).unwrap_or_default();
                    let rejected_str =
                        serde_json::to_string(&rejected_cand.action_json).unwrap_or_default();
                    pairs.push(PreferencePair {
                        id: Uuid::new_v4(),
                        dataset_id: None,
                        task_id: task.id,
                        project_id,
                        run_id: source_run_id,
                        policy_id: policy.id,
                        model_revision_id: policy.model_revision_id,
                        environment_revision_id,
                        fork_id: fork.id,
                        snapshot_id: loc.snapshot.id,
                        shared_prompt: prompt_json.clone(),
                        tool_schemas: tools_json.clone(),
                        chosen_action: chosen_cand.action_json.clone(),
                        rejected_action: rejected_cand.action_json.clone(),
                        chosen_value: chosen_est.estimated_value,
                        rejected_value: rejected_est.estimated_value,
                        chosen_counts: chosen_est.clone(),
                        rejected_counts: rejected_est.clone(),
                        confidence: conf,
                        sampling_config: json!({
                            "temperature": policy.temperature,
                            "top_p": policy.top_p,
                            "samples_per_candidate": samples_per_candidate
                        }),
                        failure_category: Some(FailureCategory::RuleViolation),
                        chosen_provenance: chosen_cand.provenance,
                        rejected_provenance: rejected_cand.provenance,
                        chosen_char_len: chosen_str.len(),
                        rejected_char_len: rejected_str.len(),
                        created_at: Utc::now(),
                    });
                }
            }
        }

        Ok((fork, pairs))
    }

    async fn push_candidate(
        &self,
        fork: &Fork,
        provenance: CandidateProvenance,
        call: &ToolCall,
        seen_sigs: &mut HashSet<String>,
        out: &mut Vec<(CandidateAction, Option<ToolCall>)>,
    ) -> Result<()> {
        let sig = call.canonical_signature();
        if !seen_sigs.insert(sig.clone()) {
            return Ok(());
        }
        let action_json = canonical_assistant_tool_call_message(call);
        let raw_text = serde_json::to_string(&action_json).unwrap_or_default();
        let cand = CandidateAction {
            id: Uuid::new_v4(),
            fork_id: fork.id,
            provenance,
            action_json,
            canonical_signature: sig,
            raw_assistant_text: raw_text,
            is_valid_schema: true,
            created_at: Utc::now(),
        };
        self.repo.insert_candidate(&cand).await?;
        out.push((cand, Some(call.clone())));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_text_stop_continuation(
        &self,
        fork: &Fork,
        cand: &CandidateAction,
        snapshot: &Snapshot,
        task: &Task,
        project_id: Uuid,
        policy: &Policy,
        environment_revision_id: Uuid,
        env_name: &str,
        seed: u64,
    ) -> Result<Continuation> {
        let (branch, env) = self
            .snapshots
            .spawn_branch(snapshot, env_name, Some(fork.id), Some(cand.id))
            .await?;

        let cont_run_id = Uuid::new_v4();
        let cont_run = Run {
            id: cont_run_id,
            project_id,
            task_id: Some(task.id),
            policy_id: Some(policy.id),
            model_revision_id: Some(policy.model_revision_id),
            environment_revision_id: Some(environment_revision_id),
            replay_capability: ReplayCapability::ReplayCapable,
            status: RunStatus::Running,
            failure_category: None,
            total_tokens: 0,
            latency_ms: 0,
            metadata: json!({"fork_id": fork.id, "candidate_id": cand.id, "seed": seed, "kind": "text_stop"}),
            started_at: Utc::now(),
            finished_at: None,
        };
        self.repo.create_run(&cont_run).await?;

        let verif = env.verify_task(task)?;
        let final_hash = env.state_hash().ok();
        let failure_category = if verif.passed {
            None
        } else {
            Some(FailureCategory::PrematureStop)
        };
        self.repo
            .finish_run(
                cont_run_id,
                if verif.passed {
                    RunStatus::Succeeded
                } else {
                    RunStatus::Failed
                },
                failure_category,
                0,
                1,
            )
            .await?;
        self.snapshots
            .finish_branch(
                &branch,
                BranchStatus::Completed,
                final_hash.as_deref(),
                self.cfg.retain_branches,
            )
            .await?;

        let cont = Continuation {
            id: Uuid::new_v4(),
            candidate_id: cand.id,
            branch_id: branch.id,
            run_id: cont_run_id,
            seed,
            task_succeeded: verif.passed,
            infra_failed: false,
            failure_category,
            total_tokens: 0,
            latency_ms: 1,
            final_state_hash: final_hash,
            created_at: Utc::now(),
        };
        self.repo.insert_continuation(&cont).await?;
        Ok(cont)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_candidate_continuation(
        &self,
        fork: &Fork,
        cand: &CandidateAction,
        first_call: &ToolCall,
        snapshot: &Snapshot,
        shared_messages: &[ChatMessage],
        task: &Task,
        project_id: Uuid,
        policy: &Policy,
        environment_revision_id: Uuid,
        env_name: &str,
        tool_schemas: &[ToolSchema],
        provider: &dyn InferenceProvider,
        seed: u64,
    ) -> Result<Continuation> {
        let start = Instant::now();
        let (branch, env) = self
            .snapshots
            .spawn_branch(snapshot, env_name, Some(fork.id), Some(cand.id))
            .await?;

        let cont_run_id = Uuid::new_v4();
        let cont_run = Run {
            id: cont_run_id,
            project_id,
            task_id: Some(task.id),
            policy_id: Some(policy.id),
            model_revision_id: Some(policy.model_revision_id),
            environment_revision_id: Some(environment_revision_id),
            replay_capability: ReplayCapability::ReplayCapable,
            status: RunStatus::Running,
            failure_category: None,
            total_tokens: 0,
            latency_ms: 0,
            metadata: json!({"fork_id": fork.id, "candidate_id": cand.id, "seed": seed}),
            started_at: Utc::now(),
            finished_at: None,
        };
        self.repo.create_run(&cont_run).await?;

        let mut messages = shared_messages.to_vec();
        let mut total_tokens = 0u64;
        let mut infra_failed = false;
        let mut failure_category = None;

        // Step 1: Execute the candidate action against the isolated branch
        let first_res = env.execute_tool(first_call)?;
        let asst_val = canonical_assistant_tool_call_message(first_call);
        messages.push(ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: asst_val
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .cloned(),
            tool_call_id: None,
            name: None,
        });
        messages.push(ChatMessage {
            role: "tool".into(),
            content: Some(first_res.output.to_string()),
            tool_calls: None,
            tool_call_id: Some(first_call.id.clone()),
            name: Some(first_call.name.clone()),
        });

        // Step 2: Continue using actual model inference until completion or limit
        if !env.verify_task(task)?.passed {
            for _turn in 0..self.cfg.max_turns.saturating_sub(1) {
                let req = GenerationRequest {
                    messages: messages.clone(),
                    tools: tool_schemas.to_vec(),
                    temperature: policy.temperature,
                    top_p: policy.top_p,
                    max_tokens: policy.max_tokens,
                    seed: Some(seed),
                };
                match provider.generate(req).await {
                    Ok(resp) => {
                        total_tokens += resp.prompt_tokens + resp.completion_tokens;
                        match resp.action {
                            ParsedAssistantAction::ToolCalls { calls, .. } => {
                                for call in calls {
                                    let res = env.execute_tool(&call)?;
                                    let av = canonical_assistant_tool_call_message(&call);
                                    messages.push(ChatMessage {
                                        role: "assistant".into(),
                                        content: None,
                                        tool_calls: av
                                            .get("tool_calls")
                                            .and_then(|v| v.as_array())
                                            .cloned(),
                                        tool_call_id: None,
                                        name: None,
                                    });
                                    messages.push(ChatMessage {
                                        role: "tool".into(),
                                        content: Some(res.output.to_string()),
                                        tool_calls: None,
                                        tool_call_id: Some(call.id.clone()),
                                        name: Some(call.name.clone()),
                                    });
                                }
                                if env.verify_task(task)?.passed {
                                    break;
                                }
                            }
                            ParsedAssistantAction::FinalText { .. } => {
                                break;
                            }
                            ParsedAssistantAction::InvalidToolCall { raw_text, reason } => {
                                failure_category = Some(FailureCategory::InvalidJson);
                                messages.push(ChatMessage {
                                    role: "assistant".into(),
                                    content: Some(raw_text),
                                    tool_calls: None,
                                    tool_call_id: None,
                                    name: None,
                                });
                                messages.push(ChatMessage {
                                    role: "user".into(),
                                    content: Some(format!("Tool error: {reason}")),
                                    tool_calls: None,
                                    tool_call_id: None,
                                    name: None,
                                });
                            }
                        }
                    }
                    Err(_) => {
                        infra_failed = true;
                        failure_category = Some(FailureCategory::InfraFailure);
                        break;
                    }
                }
            }
        }

        let verif = env.verify_task(task)?;
        let final_hash = env.state_hash().ok();
        let latency_ms = start.elapsed().as_millis() as u64;
        let run_status = if infra_failed {
            RunStatus::InfraError
        } else if verif.passed {
            RunStatus::Succeeded
        } else {
            failure_category.get_or_insert(FailureCategory::WrongOutcome);
            RunStatus::Failed
        };

        self.repo
            .finish_run(
                cont_run_id,
                run_status,
                failure_category,
                total_tokens,
                latency_ms,
            )
            .await?;
        self.snapshots
            .finish_branch(
                &branch,
                if infra_failed {
                    BranchStatus::Failed
                } else {
                    BranchStatus::Completed
                },
                final_hash.as_deref(),
                self.cfg.retain_branches,
            )
            .await?;

        let cont = Continuation {
            id: Uuid::new_v4(),
            candidate_id: cand.id,
            branch_id: branch.id,
            run_id: cont_run_id,
            seed,
            task_succeeded: verif.passed && !infra_failed,
            infra_failed,
            failure_category,
            total_tokens,
            latency_ms,
            final_state_hash: final_hash,
            created_at: Utc::now(),
        };
        self.repo.insert_continuation(&cont).await?;
        Ok(cont)
    }
}

fn extract_turn_tool_calls(events: &[Event]) -> Vec<(i64, ToolCall)> {
    events
        .iter()
        .filter(|e| e.event_type == EventType::ToolCall)
        .filter_map(|e| {
            let call_val = e.payload.get("call")?;
            let call: ToolCall = serde_json::from_value(call_val.clone()).ok()?;
            Some((e.turn_index, call))
        })
        .collect()
}
