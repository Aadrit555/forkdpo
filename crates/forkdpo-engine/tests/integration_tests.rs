use async_trait::async_trait;
use chrono::Utc;
use forkdpo_core::domain::*;
use forkdpo_core::{ForkDpoConfig, ForkDpoError, Result};
use forkdpo_engine::agents::AgentRunner;
use forkdpo_engine::datasets::DatasetEngine;
use forkdpo_engine::environments::ticketing::{
    TicketingEnvironment, TICKETING_ENV_NAME, TICKETING_ENV_VERSION,
};
use forkdpo_engine::environments::ReplayableEnvironment;
use forkdpo_engine::evaluation::compute_aggregate_metrics;
use forkdpo_engine::mining::PreferenceSelectionConfig;
use forkdpo_engine::replay::CounterfactualEngine;
use forkdpo_engine::snapshots::SnapshotManager;
use forkdpo_inference::{
    GenerationRequest, GenerationResponse, InferenceProvider, ParsedAssistantAction,
};
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use uuid::Uuid;

struct ScriptedProvider {
    mode: String,
    step: AtomicUsize,
}

impl ScriptedProvider {
    fn new(mode: &str) -> Self {
        Self {
            mode: mode.to_string(),
            step: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl InferenceProvider for ScriptedProvider {
    fn model_id(&self) -> &str {
        "scripted-test-model"
    }

    fn adapter_id(&self) -> Option<&str> {
        None
    }

    async fn generate(&self, req: GenerationRequest) -> Result<GenerationResponse> {
        let idx = self.step.fetch_add(1, Ordering::SeqCst);
        let action = if self.mode == "always_fail" {
            // Tries to close without inspecting -> rule violation
            ParsedAssistantAction::ToolCalls {
                calls: vec![ToolCall {
                    id: format!("c_{idx}"),
                    name: "close_ticket".into(),
                    arguments: json!({
                        "ticket_id": 104,
                        "resolution_code": "FIXED",
                        "resolution_notes": "Closed directly without inspection"
                    }),
                }],
                raw_text: "close_ticket".into(),
            }
        } else {
            // If close_ticket already failed, a weak policy stops prematurely instead of recovering
            let close_failed = req
                .messages
                .iter()
                .any(|m| m.name.as_deref() == Some("close_ticket"));
            if close_failed {
                return Ok(GenerationResponse {
                    model_id: self.model_id().into(),
                    adapter_id: None,
                    raw_content: "Unable to close ticket.".into(),
                    action: ParsedAssistantAction::FinalText {
                        text: "Unable to close ticket.".into(),
                    },
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    latency_ms: 5,
                });
            }

            // Inspect -> Assign -> Close based on conversation history
            let has_inspected = req
                .messages
                .iter()
                .any(|m| m.name.as_deref() == Some("get_ticket"));
            let has_assigned = req
                .messages
                .iter()
                .any(|m| m.name.as_deref() == Some("assign_ticket"));

            if !has_inspected {
                ParsedAssistantAction::ToolCalls {
                    calls: vec![ToolCall {
                        id: format!("c_{idx}"),
                        name: "get_ticket".into(),
                        arguments: json!({"ticket_id": 104}),
                    }],
                    raw_text: "get_ticket".into(),
                }
            } else if !has_assigned {
                ParsedAssistantAction::ToolCalls {
                    calls: vec![ToolCall {
                        id: format!("c_{idx}"),
                        name: "assign_ticket".into(),
                        arguments: json!({"ticket_id": 104, "agent_id": 10}),
                    }],
                    raw_text: "assign_ticket".into(),
                }
            } else {
                ParsedAssistantAction::ToolCalls {
                    calls: vec![ToolCall {
                        id: format!("c_{idx}"),
                        name: "close_ticket".into(),
                        arguments: json!({
                            "ticket_id": 104,
                            "resolution_code": "FIXED_SSO",
                            "resolution_notes": "Rotated SAML cert and verified SSO login."
                        }),
                    }],
                    raw_text: "close_ticket".into(),
                }
            }
        };

        Ok(GenerationResponse {
            model_id: self.model_id().into(),
            adapter_id: None,
            raw_content: "scripted".into(),
            action,
            prompt_tokens: 20,
            completion_tokens: 10,
            latency_ms: 5,
        })
    }
}

#[tokio::test]
async fn ticketing_rules_and_snapshot_branch_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ForkDpoConfig::from_data_dir(tmp.path());
    let db = Database::connect(&cfg.db_path).await.unwrap();
    assert!(db.integrity_check().await.unwrap());
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir).unwrap();
    let snap_mgr = SnapshotManager::new(repo.clone(), artifacts.clone(), cfg.branches_dir.clone());

    let env_rec = repo
        .upsert_environment(
            TICKETING_ENV_NAME,
            "sqlite_ticketing",
            ReplayCapability::ReplayCapable,
        )
        .await
        .unwrap();

    let env = TicketingEnvironment::create_fresh(
        tmp.path().join("orig.db"),
        &TicketingEnvironment::default_seed_spec(),
    )
    .unwrap();
    let orig_hash = env.state_hash().unwrap();

    // 1. Capture snapshot before any mutation
    let snap = snap_mgr
        .capture_snapshot(&env, env_rec.id, None, None, 0, json!({}))
        .await
        .unwrap();
    assert_eq!(snap.content_hash, orig_hash);

    // 2. Spawn two independent branches
    let (b1, env1) = snap_mgr
        .spawn_branch(&snap, TICKETING_ENV_NAME, None, None)
        .await
        .unwrap();
    let (b2, env2) = snap_mgr
        .spawn_branch(&snap, TICKETING_ENV_NAME, None, None)
        .await
        .unwrap();
    assert_eq!(env1.state_hash().unwrap(), orig_hash);
    assert_eq!(env2.state_hash().unwrap(), orig_hash);

    // 3. Branch 1 violates rule: close before inspect -> rejected
    let bad_close = ToolCall {
        id: "1".into(),
        name: "close_ticket".into(),
        arguments: json!({"ticket_id": 104, "resolution_code": "X", "resolution_notes": "short"}),
    };
    let r1 = env1.execute_tool(&bad_close).unwrap();
    assert!(!r1.success);

    // 4. Branch 1 tries unauthorized agent 12 after inspect -> rejected
    let inspect = ToolCall {
        id: "2".into(),
        name: "get_ticket".into(),
        arguments: json!({"ticket_id": 104}),
    };
    assert!(env1.execute_tool(&inspect).unwrap().success);
    let bad_assign = ToolCall {
        id: "3".into(),
        name: "assign_ticket".into(),
        arguments: json!({"ticket_id": 104, "agent_id": 12}),
    };
    assert!(!env1.execute_tool(&bad_assign).unwrap().success);

    // 5. Branch 2 stays completely untouched by Branch 1
    assert_eq!(env2.state_hash().unwrap(), orig_hash);
    assert_eq!(env.state_hash().unwrap(), orig_hash);

    // 6. Branch 2 executes valid workflow
    assert!(env2.execute_tool(&inspect).unwrap().success);
    assert!(
        env2.execute_tool(&ToolCall {
            id: "4".into(),
            name: "assign_ticket".into(),
            arguments: json!({"ticket_id": 104, "agent_id": 10}),
        })
        .unwrap()
        .success
    );
    assert!(
        env2.execute_tool(&ToolCall {
            id: "5".into(),
            name: "close_ticket".into(),
            arguments: json!({
                "ticket_id": 104,
                "resolution_code": "FIXED_SSO",
                "resolution_notes": "Rotated certificate and confirmed SSO works."
            }),
        })
        .unwrap()
        .success
    );
    assert_ne!(env2.state_hash().unwrap(), orig_hash);

    snap_mgr
        .finish_branch(
            &b1,
            BranchStatus::Completed,
            env1.state_hash().ok().as_deref(),
            false,
        )
        .await
        .unwrap();
    snap_mgr
        .finish_branch(
            &b2,
            BranchStatus::Completed,
            env2.state_hash().ok().as_deref(),
            false,
        )
        .await
        .unwrap();

    // 7. Corrupted snapshot rejection
    let art = repo.get_artifact(snap.artifact_id).await.unwrap();
    let art_path = artifacts.resolve_safe(&art.relative_path).unwrap();
    std::fs::write(&art_path, b"corrupted bytes").unwrap();
    let err = snap_mgr
        .spawn_branch(&snap, TICKETING_ENV_NAME, None, None)
        .await
        .err()
        .expect("corrupted snapshot must fail");
    assert!(matches!(err, ForkDpoError::ArtifactIntegrity(_)));
}

#[tokio::test]
async fn counterfactual_mining_dataset_export_and_job_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ForkDpoConfig::from_data_dir(tmp.path());
    let db = Database::connect(&cfg.db_path).await.unwrap();
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir).unwrap();
    let snap_mgr = SnapshotManager::new(repo.clone(), artifacts.clone(), cfg.branches_dir.clone());

    let project = repo
        .create_project("test-proj", None, ReplayCapability::ReplayCapable)
        .await
        .unwrap();
    let env_rec = repo
        .upsert_environment(
            TICKETING_ENV_NAME,
            "sqlite_ticketing",
            ReplayCapability::ReplayCapable,
        )
        .await
        .unwrap();
    let env_rev = repo
        .create_environment_revision(env_rec.id, TICKETING_ENV_VERSION, "hash1")
        .await
        .unwrap();
    let model = repo
        .upsert_model("test-model", "Qwen/Qwen2.5-0.5B-Instruct", "qwen2")
        .await
        .unwrap();
    let mrev = repo
        .create_model_revision(model.id, "main", "main", None, None, true)
        .await
        .unwrap();
    let policy = repo
        .create_policy("test-policy", mrev.id, 0.2, 0.95, 128)
        .await
        .unwrap();

    let task = Task {
        id: Uuid::new_v4(),
        project_id: project.id,
        environment_id: env_rec.id,
        name: "close_104".into(),
        instruction: "Inspect ticket 104, assign to agent 10, and close it.".into(),
        split: TaskSplit::Train,
        initial_state_spec: TicketingEnvironment::default_seed_spec(),
        constraints: vec!["must inspect".into()],
        expected_outcome: json!({
            "ticket_id": 104,
            "status": "closed",
            "assigned_agent_id": 10,
            "require_inspected": true,
            "require_assigned": true,
            "require_resolution": true
        }),
        ground_truth_first_action: Some(ToolCall {
            id: "gt".into(),
            name: "get_ticket".into(),
            arguments: json!({"ticket_id": 104}),
        }),
        created_at: Utc::now(),
    };
    repo.create_task(&task).await.unwrap();

    let runner = AgentRunner::new(repo.clone(), snap_mgr.clone(), cfg.clone());
    let fail_provider = ScriptedProvider::new("always_fail");
    let ok_provider = ScriptedProvider::new("succeed");

    let env_fail = TicketingEnvironment::create_fresh(
        tmp.path().join("fail_run.db"),
        &task.initial_state_spec,
    )
    .unwrap();
    let failed_summary = runner
        .run_task(
            &env_fail,
            &fail_provider,
            &task,
            project.id,
            &policy,
            env_rec.id,
            env_rev.id,
            Some(1),
            true,
        )
        .await
        .unwrap();
    assert!(!failed_summary.verification.passed);

    let env_ok =
        TicketingEnvironment::create_fresh(tmp.path().join("ok_run.db"), &task.initial_state_spec)
            .unwrap();
    let ok_summary = runner
        .run_task(
            &env_ok,
            &ok_provider,
            &task,
            project.id,
            &policy,
            env_rec.id,
            env_rev.id,
            Some(2),
            true,
        )
        .await
        .unwrap();
    assert!(ok_summary.verification.passed);

    let cf = CounterfactualEngine::new(repo.clone(), snap_mgr, cfg.clone());
    let loc = cf
        .localize_divergence(&failed_summary, Some(&ok_summary))
        .await
        .unwrap()
        .expect("divergence localized");
    assert!(loc.verified_divergence);
    assert_eq!(loc.turn_index, 0);

    let sel_cfg = PreferenceSelectionConfig {
        min_samples: 2,
        max_samples: 2,
        min_value_gap: 0.5,
        posterior_threshold: 0.80,
        ..Default::default()
    };
    let (_fork, pairs) = cf
        .mine_fork(
            &loc,
            &task,
            project.id,
            failed_summary.run.id,
            &policy,
            env_rev.id,
            TICKETING_ENV_NAME,
            &env_fail.tool_schemas(),
            &ok_provider,
            &sel_cfg,
            2,
        )
        .await
        .unwrap();
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].chosen_value, 1.0);
    assert_eq!(pairs[0].rejected_value, 0.0);

    let ds_engine = DatasetEngine::new(repo.clone(), artifacts.clone());
    let ds = ds_engine
        .build_and_export_dataset(project.id, "test-ds", "v1", pairs)
        .await
        .unwrap();
    assert_eq!(ds.pair_count, 1);
    let art = repo.get_artifact(ds.artifact_id.unwrap()).await.unwrap();
    assert!(artifacts.verify_artifact(&art).unwrap());

    // Process restart recovery test for stale running job
    let stale_job = TrainingJob {
        id: Uuid::new_v4(),
        project_id: project.id,
        dataset_id: ds.id,
        base_model_revision_id: mrev.id,
        output_model_revision_id: None,
        status: JobStatus::Queued,
        config_json: json!({}),
        manifest_artifact_id: None,
        adapter_artifact_id: None,
        worker_pid: None,
        heartbeat_at: None,
        error_message: None,
        metrics_json: json!({}),
        created_at: Utc::now(),
        started_at: None,
        finished_at: None,
    };
    repo.insert_training_job(&stale_job).await.unwrap();
    assert!(repo.claim_training_job(stale_job.id, 99999).await.unwrap());
    let recovered = repo.recover_stale_training_jobs().await.unwrap();
    assert_eq!(recovered, 1);
    let after = repo.get_training_job(stale_job.id).await.unwrap();
    assert_eq!(after.status, JobStatus::Failed);

    // Aggregate evaluation metrics calculation check
    let agg = compute_aggregate_metrics(
        mrev.id,
        &[EvaluationResult {
            id: Uuid::new_v4(),
            evaluation_run_id: Uuid::new_v4(),
            task_id: task.id,
            model_revision_id: mrev.id,
            run_id: ok_summary.run.id,
            repeat_index: 0,
            succeeded: true,
            invalid_tool_calls: 0,
            invalid_arguments: 0,
            error_recoveries: 0,
            premature_stop: false,
            total_calls: 3,
            total_tokens: 90,
            latency_ms: 15,
            failure_category: None,
            created_at: Utc::now(),
        }],
    );
    assert_eq!(agg.task_success_rate, 1.0);
    assert_eq!(agg.avg_calls_per_task, 3.0);
}
