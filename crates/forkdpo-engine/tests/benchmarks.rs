use chrono::Utc;
use forkdpo_core::domain::{Event, EventType, ReplayCapability, Run, RunStatus, ToolCall};
use forkdpo_core::ForkDpoConfig;
use forkdpo_engine::environments::ticketing::{TicketingEnvironment, TICKETING_ENV_NAME};
use forkdpo_engine::environments::ReplayableEnvironment;
use forkdpo_engine::mining::beta_binomial_prob_a_gt_b;
use forkdpo_engine::snapshots::SnapshotManager;
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde_json::json;
use std::time::Instant;
use uuid::Uuid;

#[tokio::test]
#[ignore = "benchmark suite; run with --release -- --ignored --nocapture"]
async fn run_forkdpo_benchmarks() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ForkDpoConfig::from_data_dir(tmp.path());
    let db = Database::connect(&cfg.db_path).await.unwrap();
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir).unwrap();
    let snap_mgr = SnapshotManager::new(repo.clone(), artifacts.clone(), cfg.branches_dir.clone());

    let project = repo
        .create_project("bench-proj", None, ReplayCapability::ReplayCapable)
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

    // 1. Ticketing 3-step workflow + state hash benchmark
    let n_env = 50usize;
    let t0 = Instant::now();
    for i in 0..n_env {
        let env = TicketingEnvironment::create_fresh(
            tmp.path().join(format!("bench_env_{i}.db")),
            &TicketingEnvironment::default_seed_spec(),
        )
        .unwrap();
        let _ = env
            .execute_tool(&ToolCall {
                id: "1".into(),
                name: "get_ticket".into(),
                arguments: json!({"ticket_id": 104}),
            })
            .unwrap();
        let _ = env
            .execute_tool(&ToolCall {
                id: "2".into(),
                name: "assign_ticket".into(),
                arguments: json!({"ticket_id": 104, "agent_id": 10}),
            })
            .unwrap();
        let _ = env
            .execute_tool(&ToolCall {
                id: "3".into(),
                name: "close_ticket".into(),
                arguments: json!({
                    "ticket_id": 104,
                    "resolution_code": "FIXED_SSO",
                    "resolution_notes": "Rotated cert and verified SSO."
                }),
            })
            .unwrap();
        let _ = env.state_hash().unwrap();
    }
    let env_elapsed = t0.elapsed();
    println!(
        "[BENCH] Ticketing 3-tool workflow + BLAKE3 hash ({n_env} runs): total={:.2}ms, avg={:.2}ms/run",
        env_elapsed.as_secs_f64() * 1000.0,
        (env_elapsed.as_secs_f64() * 1000.0) / n_env as f64
    );

    // 2. Snapshot capture benchmark (SQLite online backup + BLAKE3 + ArtifactStore)
    let base_env = TicketingEnvironment::create_fresh(
        tmp.path().join("snap_src.db"),
        &TicketingEnvironment::default_seed_spec(),
    )
    .unwrap();
    let n_snap = 30usize;
    let t1 = Instant::now();
    let mut last_snap = None;
    for i in 0..n_snap {
        last_snap = Some(
            snap_mgr
                .capture_snapshot(&base_env, env_rec.id, None, None, i as i64, json!({}))
                .await
                .unwrap(),
        );
    }
    let snap_elapsed = t1.elapsed();
    println!(
        "[BENCH] Snapshot capture (SQLite backup + BLAKE3 + ArtifactStore, {n_snap} ops): total={:.2}ms, avg={:.2}ms/snap",
        snap_elapsed.as_secs_f64() * 1000.0,
        (snap_elapsed.as_secs_f64() * 1000.0) / n_snap as f64
    );

    // 3. Branch restore benchmark (Artifact verify + SQLite online restore + state hash verify)
    let snap = last_snap.unwrap();
    let n_branch = 30usize;
    let t2 = Instant::now();
    for _ in 0..n_branch {
        let (_b, _restored) = snap_mgr
            .spawn_branch(&snap, TICKETING_ENV_NAME, None, None)
            .await
            .unwrap();
    }
    let branch_elapsed = t2.elapsed();
    println!(
        "[BENCH] Branch restore + hash verify ({n_branch} ops): total={:.2}ms, avg={:.2}ms/branch",
        branch_elapsed.as_secs_f64() * 1000.0,
        (branch_elapsed.as_secs_f64() * 1000.0) / n_branch as f64
    );

    // 4. Beta-Binomial posterior quadrature benchmark
    let n_quad = 10_000usize;
    let t3 = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..n_quad {
        acc += beta_binomial_prob_a_gt_b(5.0 + (i % 5) as f64, 1.0, 1.0, 5.0);
    }
    let quad_elapsed = t3.elapsed();
    println!(
        "[BENCH] Beta-Binomial 200-pt quadrature ({n_quad} evals, checksum={:.2}): total={:.2}ms, avg={:.4}ms/eval",
        acc,
        quad_elapsed.as_secs_f64() * 1000.0,
        (quad_elapsed.as_secs_f64() * 1000.0) / n_quad as f64
    );

    // 5. Append-only event ingestion + secret redaction benchmark
    let run = Run {
        id: Uuid::new_v4(),
        project_id: project.id,
        task_id: None,
        policy_id: None,
        model_revision_id: None,
        environment_revision_id: None,
        replay_capability: ReplayCapability::ReplayCapable,
        status: RunStatus::Running,
        failure_category: None,
        total_tokens: 0,
        latency_ms: 0,
        metadata: json!({}),
        started_at: Utc::now(),
        finished_at: None,
    };
    repo.create_run(&run).await.unwrap();
    let n_ev = 200usize;
    let t4 = Instant::now();
    for i in 0..n_ev {
        let ev = Event {
            id: Uuid::new_v4(),
            project_id: project.id,
            run_id: run.id,
            task_id: None,
            policy_id: None,
            model_revision_id: None,
            environment_revision_id: None,
            turn_index: i as i64,
            event_type: EventType::ToolCall,
            payload: json!({"tool": "get_ticket", "api_key": "secret-123"}),
            state_hash: None,
            created_at: Utc::now(),
        };
        repo.append_event(&ev).await.unwrap();
    }
    let ev_elapsed = t4.elapsed();
    println!(
        "[BENCH] Append-only event + redaction ({n_ev} events): total={:.2}ms, avg={:.2}ms/event",
        ev_elapsed.as_secs_f64() * 1000.0,
        (ev_elapsed.as_secs_f64() * 1000.0) / n_ev as f64
    );
}
