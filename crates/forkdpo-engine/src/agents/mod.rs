use crate::environments::{ReplayableEnvironment, TaskVerification};
use crate::snapshots::SnapshotManager;
use chrono::Utc;
use forkdpo_core::domain::*;
use forkdpo_core::{ForkDpoConfig, Result};
use forkdpo_inference::templates::canonical_assistant_tool_call_message;
use forkdpo_inference::{ChatMessage, GenerationRequest, InferenceProvider, ParsedAssistantAction};
use forkdpo_storage::Repository;
use serde_json::{json, Value};
use std::time::Instant;
use uuid::Uuid;

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a reliable customer support agent with access to ticketing tools. \
Always inspect a ticket with get_ticket before assigning, updating, or closing it. \
Ensure an authorized agent is assigned and valid resolution_code and resolution_notes (>= 10 chars) are provided before closing. \
Call one tool at a time using valid JSON arguments.";

#[derive(Debug, Clone)]
pub struct AgentRunSummary {
    pub run: Run,
    pub verification: TaskVerification,
    pub turn_snapshots: Vec<(i64, Snapshot, Vec<ChatMessage>)>,
    pub invalid_tool_calls: usize,
    pub invalid_arguments: usize,
    pub error_recoveries: usize,
    pub premature_stop: bool,
    pub total_calls: usize,
}

pub struct AgentRunner {
    repo: Repository,
    snapshots: SnapshotManager,
    cfg: ForkDpoConfig,
}

impl AgentRunner {
    pub fn new(repo: Repository, snapshots: SnapshotManager, cfg: ForkDpoConfig) -> Self {
        Self {
            repo,
            snapshots,
            cfg,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_task(
        &self,
        env: &dyn ReplayableEnvironment,
        provider: &dyn InferenceProvider,
        task: &Task,
        project_id: Uuid,
        policy: &Policy,
        environment_id: Uuid,
        environment_revision_id: Uuid,
        seed: Option<u64>,
        capture_turn_snapshots: bool,
    ) -> Result<AgentRunSummary> {
        let start = Instant::now();
        let run_id = Uuid::new_v4();
        let run = Run {
            id: run_id,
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
            metadata: json!({
                "model_id": provider.model_id(),
                "adapter_id": provider.adapter_id(),
                "seed": seed
            }),
            started_at: Utc::now(),
            finished_at: None,
        };
        self.repo.create_run(&run).await?;

        let mut messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(DEFAULT_SYSTEM_PROMPT.into()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(task.instruction.clone()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];

        self.record_event(
            &run,
            0,
            EventType::UserMessage,
            json!({"content": task.instruction}),
            env.state_hash().ok(),
        )
        .await?;

        let tools = env.tool_schemas();
        let mut total_tokens = 0u64;
        let mut invalid_tool_calls = 0usize;
        let mut invalid_arguments = 0usize;
        let mut error_recoveries = 0usize;
        let mut total_calls = 0usize;
        let mut premature_stop = false;
        let mut last_tool_failed = false;
        let mut failure_category: Option<FailureCategory> = None;
        let mut turn_snapshots = Vec::new();
        let mut infra_failed = false;

        for turn_idx in 0..self.cfg.max_turns {
            if capture_turn_snapshots {
                let snap = self
                    .snapshots
                    .capture_snapshot(
                        env,
                        environment_id,
                        Some(task.id),
                        Some(run_id),
                        turn_idx as i64,
                        json!({"messages": messages}),
                    )
                    .await?;
                turn_snapshots.push((turn_idx as i64, snap, messages.clone()));
            }

            let req = GenerationRequest {
                messages: messages.clone(),
                tools: tools.clone(),
                temperature: policy.temperature,
                top_p: policy.top_p,
                max_tokens: policy.max_tokens,
                seed,
            };

            let resp = match tokio::time::timeout(
                std::time::Duration::from_secs(self.cfg.execution_timeout_secs),
                provider.generate(req),
            )
            .await
            {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    infra_failed = true;
                    failure_category = Some(FailureCategory::InfraFailure);
                    self.record_event(
                        &run,
                        turn_idx as i64,
                        EventType::Error,
                        json!({"error": e.to_string(), "kind": "inference_error"}),
                        None,
                    )
                    .await?;
                    break;
                }
                Err(_) => {
                    infra_failed = true;
                    failure_category = Some(FailureCategory::InfraFailure);
                    self.record_event(
                        &run,
                        turn_idx as i64,
                        EventType::Error,
                        json!({"error": "inference timeout", "kind": "timeout"}),
                        None,
                    )
                    .await?;
                    break;
                }
            };

            total_tokens += resp.prompt_tokens + resp.completion_tokens;

            match resp.action {
                ParsedAssistantAction::InvalidToolCall { raw_text, reason } => {
                    invalid_tool_calls += 1;
                    failure_category.get_or_insert(FailureCategory::InvalidJson);
                    self.record_event(
                        &run,
                        turn_idx as i64,
                        EventType::Error,
                        json!({"raw_text": raw_text, "reason": reason}),
                        env.state_hash().ok(),
                    )
                    .await?;
                    messages.push(ChatMessage {
                        role: "assistant".into(),
                        content: Some(raw_text),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                    messages.push(ChatMessage {
                        role: "user".into(),
                        content: Some(format!(
                            "Tool call error: {reason}. Please emit a valid tool call."
                        )),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                    last_tool_failed = true;
                }
                ParsedAssistantAction::ToolCalls { calls, raw_text } => {
                    for call in calls {
                        total_calls += 1;
                        self.record_event(
                            &run,
                            turn_idx as i64,
                            EventType::ToolCall,
                            json!({"call": call, "raw_text": raw_text}),
                            env.state_hash().ok(),
                        )
                        .await?;

                        if let Err(e) = env.validate_action(&call) {
                            invalid_arguments += 1;
                            failure_category.get_or_insert(FailureCategory::InvalidArguments);
                            let err_msg = e.to_string();
                            self.record_event(
                                &run,
                                turn_idx as i64,
                                EventType::ToolResult,
                                json!({"tool_name": call.name, "success": false, "error": err_msg}),
                                env.state_hash().ok(),
                            )
                            .await?;
                            let asst_val = canonical_assistant_tool_call_message(&call);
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
                                content: Some(json!({"error": err_msg}).to_string()),
                                tool_calls: None,
                                tool_call_id: Some(call.id.clone()),
                                name: Some(call.name.clone()),
                            });
                            last_tool_failed = true;
                            continue;
                        }

                        let res = env.execute_tool(&call)?;
                        self.record_event(
                            &run,
                            turn_idx as i64,
                            EventType::ToolResult,
                            serde_json::to_value(&res).unwrap_or_default(),
                            res.state_hash_after.clone(),
                        )
                        .await?;

                        if res.success {
                            if last_tool_failed {
                                error_recoveries += 1;
                            }
                            last_tool_failed = false;
                        } else {
                            last_tool_failed = true;
                            failure_category.get_or_insert(FailureCategory::RuleViolation);
                        }

                        let asst_val = canonical_assistant_tool_call_message(&call);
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
                            content: Some(res.output.to_string()),
                            tool_calls: None,
                            tool_call_id: Some(call.id.clone()),
                            name: Some(call.name.clone()),
                        });
                    }

                    // Check if task is already satisfied by application state
                    if env.verify_task(task)?.passed {
                        break;
                    }
                }
                ParsedAssistantAction::FinalText { text } => {
                    self.record_event(
                        &run,
                        turn_idx as i64,
                        EventType::AssistantMessage,
                        json!({"content": text}),
                        env.state_hash().ok(),
                    )
                    .await?;
                    if !env.verify_task(task)?.passed {
                        premature_stop = true;
                        failure_category.get_or_insert(FailureCategory::PrematureStop);
                    }
                    break;
                }
            }
        }

        let verification = env.verify_task(task)?;
        let status = if infra_failed {
            RunStatus::InfraError
        } else if verification.passed {
            failure_category = None;
            RunStatus::Succeeded
        } else {
            failure_category.get_or_insert(FailureCategory::WrongOutcome);
            RunStatus::Failed
        };

        self.record_event(
            &run,
            self.cfg.max_turns as i64,
            EventType::Outcome,
            json!({
                "passed": verification.passed,
                "violated_constraints": verification.violated_constraints,
                "details": verification.details
            }),
            env.state_hash().ok(),
        )
        .await?;

        let latency_ms = start.elapsed().as_millis() as u64;
        self.repo
            .finish_run(run_id, status, failure_category, total_tokens, latency_ms)
            .await?;

        let finished_run = self.repo.get_run(run_id).await?;
        Ok(AgentRunSummary {
            run: finished_run,
            verification,
            turn_snapshots,
            invalid_tool_calls,
            invalid_arguments,
            error_recoveries,
            premature_stop,
            total_calls,
        })
    }

    async fn record_event(
        &self,
        run: &Run,
        turn_index: i64,
        event_type: EventType,
        payload: Value,
        state_hash: Option<String>,
    ) -> Result<()> {
        let ev = Event {
            id: Uuid::new_v4(),
            project_id: run.project_id,
            run_id: run.id,
            task_id: run.task_id,
            policy_id: run.policy_id,
            model_revision_id: run.model_revision_id,
            environment_revision_id: run.environment_revision_id,
            turn_index,
            event_type,
            payload,
            state_hash,
            created_at: Utc::now(),
        };
        self.repo.append_event(&ev).await
    }
}
