use chrono::Utc;
use forkdpo_core::contracts::{DpoHyperparams, LoraConfigSpec};
use forkdpo_core::domain::*;
use forkdpo_core::ForkDpoConfig;
use forkdpo_engine::agents::AgentRunner;
use forkdpo_engine::datasets::DatasetEngine;
use forkdpo_engine::environments::ticketing::{
    TicketingEnvironment, TICKETING_ENV_NAME, TICKETING_ENV_VERSION,
};
use forkdpo_engine::environments::ReplayableEnvironment;
use forkdpo_engine::evaluation::EvaluationEngine;
use forkdpo_engine::mining::PreferenceSelectionConfig;
use forkdpo_engine::snapshots::SnapshotManager;
use forkdpo_engine::training::TrainerSupervisor;
use forkdpo_inference::templates::{canonical_assistant_tool_call_message, tool_schema_to_json};
use forkdpo_inference::{InferenceProvider, MistralRsProvider};
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde_json::{json, Value};
use uuid::Uuid;

#[tokio::test]
#[ignore = "requires local Qwen/Qwen2.5-0.5B-Instruct weights and Python trainer venv"]
async fn real_model_dpo_train_and_rust_lora_load_e2e() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = ForkDpoConfig::from_data_dir(tmp.path());
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    cfg.python_bin = Some(
        std::fs::canonicalize(repo_root.join("python/trainer/.venv/Scripts/python.exe")).unwrap(),
    );

    let db = Database::connect(&cfg.db_path).await.unwrap();
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir).unwrap();
    let snap_mgr = SnapshotManager::new(repo.clone(), artifacts.clone(), cfg.branches_dir.clone());

    let project = repo
        .create_project("e2e-real-model", None, ReplayCapability::ReplayCapable)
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
        .create_environment_revision(env_rec.id, TICKETING_ENV_VERSION, "v1")
        .await
        .unwrap();
    let model = repo
        .upsert_model("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "qwen2")
        .await
        .unwrap();
    let base_rev = repo
        .create_model_revision(model.id, "main", "main", None, None, true)
        .await
        .unwrap();
    let policy = repo
        .create_policy("e2e-policy", base_rev.id, 0.0, 1.0, 192)
        .await
        .unwrap();

    let task = Task {
        id: Uuid::new_v4(),
        project_id: project.id,
        environment_id: env_rec.id,
        name: "e2e_ticket_104".into(),
        instruction: "Inspect ticket 104, assign it to agent 10, and close it with resolution_code 'FIXED_SSO' and resolution_notes 'Rotated SAML certificate and verified SSO.'".into(),
        split: TaskSplit::HeldOut,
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

    // 1. Load real base model in Rust mistral.rs
    let base_provider = MistralRsProvider::load_base("Qwen/Qwen2.5-0.5B-Instruct")
        .await
        .expect("load base Qwen2.5-0.5B-Instruct");
    assert_eq!(base_provider.adapter_id(), None);

    // 2. Run real base model on task and capture trajectory + snapshots
    let runner = AgentRunner::new(repo.clone(), snap_mgr.clone(), cfg.clone());
    let env =
        TicketingEnvironment::create_fresh(tmp.path().join("env.db"), &task.initial_state_spec)
            .unwrap();
    let summary = runner
        .run_task(
            &env,
            &base_provider,
            &task,
            project.id,
            &policy,
            env_rec.id,
            env_rev.id,
            Some(42),
            true,
        )
        .await
        .unwrap();
    assert!(!summary.turn_snapshots.is_empty());

    // 3. Build a real preference pair from the captured snapshot & tool schemas
    let (_, snap, msgs) = summary.turn_snapshots.last().unwrap();
    let fork = Fork {
        id: Uuid::new_v4(),
        project_id: project.id,
        task_id: task.id,
        source_run_id: summary.run.id,
        comparison_run_id: None,
        snapshot_id: snap.id,
        turn_index: snap.turn_index,
        reason: "e2e preference pair".into(),
        verified_divergence: false,
        shared_prompt_json: serde_json::to_value(msgs).unwrap(),
        tool_schemas_json: Value::Array(
            env.tool_schemas().iter().map(tool_schema_to_json).collect(),
        ),
        created_at: Utc::now(),
    };
    repo.insert_fork(&fork).await.unwrap();

    let chosen_msg = canonical_assistant_tool_call_message(&ToolCall {
        id: "call_assign".into(),
        name: "assign_ticket".into(),
        arguments: json!({"ticket_id": 104, "agent_id": 10}),
    });
    let rejected_msg = json!({"role": "assistant", "content": "Ticket 104 has been inspected."});
    let sel_cfg = PreferenceSelectionConfig::default();

    let pair = PreferencePair {
        id: Uuid::new_v4(),
        dataset_id: None,
        task_id: task.id,
        project_id: project.id,
        run_id: summary.run.id,
        policy_id: policy.id,
        model_revision_id: base_rev.id,
        environment_revision_id: env_rev.id,
        fork_id: fork.id,
        snapshot_id: snap.id,
        shared_prompt: fork.shared_prompt_json.clone(),
        tool_schemas: fork.tool_schemas_json.clone(),
        chosen_action: chosen_msg.clone(),
        rejected_action: rejected_msg.clone(),
        chosen_value: 1.0,
        rejected_value: 0.0,
        chosen_counts: MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 4,
            failures: 0,
            infra_failures: 0,
            valid_samples: 4,
            estimated_value: 1.0,
        },
        rejected_counts: MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 0,
            failures: 4,
            infra_failures: 0,
            valid_samples: 4,
            estimated_value: 0.0,
        },
        confidence: StatisticalConfidence {
            method: "beta_binomial_quadrature".into(),
            alpha_prior: sel_cfg.alpha_prior,
            beta_prior: sel_cfg.beta_prior,
            posterior_prob_chosen_gt_rejected: 0.99,
            value_gap: 1.0,
            min_samples_met: true,
        },
        sampling_config: json!({}),
        failure_category: Some(FailureCategory::PrematureStop),
        chosen_provenance: CandidateProvenance::GroundTruthSpec,
        rejected_provenance: CandidateProvenance::FailedAction,
        chosen_char_len: chosen_msg.to_string().len(),
        rejected_char_len: rejected_msg.to_string().len(),
        created_at: Utc::now(),
    };

    let ds_engine = DatasetEngine::new(repo.clone(), artifacts.clone());
    let ds = ds_engine
        .build_and_export_dataset(project.id, "e2e-ds", "v1", vec![pair])
        .await
        .unwrap();

    // 4. Run real Python DPO + LoRA training
    let supervisor = TrainerSupervisor::new(repo.clone(), artifacts.clone(), cfg.clone());
    let job = supervisor
        .run_dpo_job(
            project.id,
            ds.id,
            base_rev.id,
            LoraConfigSpec::default(),
            DpoHyperparams {
                epochs: 1,
                max_seq_length: 512,
                max_prompt_length: 384,
                ..Default::default()
            },
            "cpu",
        )
        .await
        .expect("Python DPO training must succeed");

    assert_eq!(job.status, JobStatus::Completed);
    let out_rev_id = job.output_model_revision_id.unwrap();
    let out_rev = repo.get_model_revision(out_rev_id).await.unwrap();
    let adapter_art = repo
        .get_artifact(out_rev.adapter_artifact_id.unwrap())
        .await
        .unwrap();
    assert!(artifacts.verify_artifact(&adapter_art).unwrap());
    let adapter_dir = artifacts.resolve_safe(&adapter_art.relative_path).unwrap();

    // 5. Load trained PEFT LoRA adapter in Rust mistral.rs!
    drop(base_provider);
    let lora_provider = MistralRsProvider::load_with_lora(
        "Qwen/Qwen2.5-0.5B-Instruct",
        &out_rev.revision,
        &adapter_dir,
    )
    .await
    .expect("Rust mistral.rs must load trained LoRA adapter");
    assert_eq!(lora_provider.adapter_id(), Some(out_rev.revision.as_str()));

    // 6. Run real held-out evaluation with the LoRA adapter active
    let eval_engine = EvaluationEngine::new(repo.clone(), snap_mgr, cfg);
    let (eval_run, agg) = eval_engine
        .evaluate_model(
            project.id,
            base_rev.id,
            Some(out_rev.id),
            out_rev.id,
            &policy,
            env_rec.id,
            env_rev.id,
            &[task],
            &lora_provider,
            1,
            TaskSplit::HeldOut,
        )
        .await
        .unwrap();
    println!(
        "E2E LoRA Eval {}: success={}/{}, avg_calls={:.1}, avg_latency={:.0}ms",
        eval_run.id,
        agg.task_success_count,
        agg.total_trials,
        agg.avg_calls_per_task,
        agg.avg_latency_ms
    );
}
