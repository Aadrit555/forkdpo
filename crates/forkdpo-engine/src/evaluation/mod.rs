use crate::agents::AgentRunner;
use crate::environments::ticketing::TicketingEnvironment;
use crate::snapshots::SnapshotManager;
use chrono::Utc;
use forkdpo_core::domain::*;
use forkdpo_core::{ForkDpoConfig, Result};
use forkdpo_inference::InferenceProvider;
use forkdpo_storage::Repository;
use serde_json::json;
use uuid::Uuid;

pub struct EvaluationEngine {
    repo: Repository,
    snapshots: SnapshotManager,
    cfg: ForkDpoConfig,
}

impl EvaluationEngine {
    pub fn new(repo: Repository, snapshots: SnapshotManager, cfg: ForkDpoConfig) -> Self {
        Self {
            repo,
            snapshots,
            cfg,
        }
    }

    /// Evaluates a model revision on held-out tasks (never used for mining or training).
    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_model(
        &self,
        project_id: Uuid,
        base_model_revision_id: Uuid,
        candidate_model_revision_id: Option<Uuid>,
        eval_model_revision_id: Uuid,
        policy: &Policy,
        environment_id: Uuid,
        environment_revision_id: Uuid,
        tasks: &[Task],
        provider: &dyn InferenceProvider,
        repeats_per_task: usize,
        split: TaskSplit,
    ) -> Result<(EvaluationRun, AggregateEvalMetrics)> {
        let eval_run = EvaluationRun {
            id: Uuid::new_v4(),
            project_id,
            base_model_revision_id,
            candidate_model_revision_id,
            task_split: split,
            repeats_per_task,
            status: JobStatus::Running,
            aggregate_metrics_json: json!({}),
            created_at: Utc::now(),
            finished_at: None,
        };
        self.repo.insert_evaluation_run(&eval_run).await?;

        let runner = AgentRunner::new(self.repo.clone(), self.snapshots.clone(), self.cfg.clone());
        let mut results = Vec::new();

        for task in tasks {
            for repeat_idx in 0..repeats_per_task {
                let tmp_dir = tempfile::tempdir()
                    .map_err(|e| forkdpo_core::ForkDpoError::Storage(e.to_string()))?;
                let db_path = tmp_dir.path().join("eval_env.db");
                let env = TicketingEnvironment::create_fresh(&db_path, &task.initial_state_spec)?;

                let summary = runner
                    .run_task(
                        &env,
                        provider,
                        task,
                        project_id,
                        policy,
                        environment_id,
                        environment_revision_id,
                        Some(100 + repeat_idx as u64),
                        false,
                    )
                    .await?;

                let res = EvaluationResult {
                    id: Uuid::new_v4(),
                    evaluation_run_id: eval_run.id,
                    task_id: task.id,
                    model_revision_id: eval_model_revision_id,
                    run_id: summary.run.id,
                    repeat_index: repeat_idx,
                    succeeded: summary.verification.passed,
                    invalid_tool_calls: summary.invalid_tool_calls,
                    invalid_arguments: summary.invalid_arguments,
                    error_recoveries: summary.error_recoveries,
                    premature_stop: summary.premature_stop,
                    total_calls: summary.total_calls,
                    total_tokens: summary.run.total_tokens,
                    latency_ms: summary.run.latency_ms,
                    failure_category: summary.run.failure_category,
                    created_at: Utc::now(),
                };
                self.repo.insert_evaluation_result(&res).await?;
                results.push(res);
            }
        }

        let agg = compute_aggregate_metrics(eval_model_revision_id, &results);
        let agg_json = serde_json::to_value(&agg).unwrap_or_else(|_| json!({}));
        self.repo
            .finish_evaluation_run(eval_run.id, JobStatus::Completed, &agg_json)
            .await?;

        let mut finished = eval_run;
        finished.status = JobStatus::Completed;
        finished.aggregate_metrics_json = agg_json;
        finished.finished_at = Some(Utc::now());
        Ok((finished, agg))
    }
}

pub fn compute_aggregate_metrics(
    model_revision_id: Uuid,
    results: &[EvaluationResult],
) -> AggregateEvalMetrics {
    let total_trials = results.len();
    if total_trials == 0 {
        return AggregateEvalMetrics {
            model_revision_id,
            total_trials: 0,
            task_success_count: 0,
            task_success_rate: 0.0,
            invalid_tool_call_rate: 0.0,
            incorrect_argument_rate: 0.0,
            error_recovery_rate: 0.0,
            premature_stop_rate: 0.0,
            avg_calls_per_task: 0.0,
            avg_tokens_per_task: 0.0,
            avg_latency_ms: 0.0,
        };
    }

    let n = total_trials as f64;
    let task_success_count = results.iter().filter(|r| r.succeeded).count();
    let total_calls: usize = results.iter().map(|r| r.total_calls).sum();
    let total_invalid_calls: usize = results.iter().map(|r| r.invalid_tool_calls).sum();
    let total_invalid_args: usize = results.iter().map(|r| r.invalid_arguments).sum();
    let total_recoveries: usize = results.iter().map(|r| r.error_recoveries).sum();
    let premature_stops = results.iter().filter(|r| r.premature_stop).count();
    let total_tokens: u64 = results.iter().map(|r| r.total_tokens).sum();
    let total_latency: u64 = results.iter().map(|r| r.latency_ms).sum();

    let denom_calls = (total_calls + total_invalid_calls).max(1) as f64;

    AggregateEvalMetrics {
        model_revision_id,
        total_trials,
        task_success_count,
        task_success_rate: task_success_count as f64 / n,
        invalid_tool_call_rate: total_invalid_calls as f64 / denom_calls,
        incorrect_argument_rate: total_invalid_args as f64 / denom_calls,
        error_recovery_rate: total_recoveries as f64 / n,
        premature_stop_rate: premature_stops as f64 / n,
        avg_calls_per_task: total_calls as f64 / n,
        avg_tokens_per_task: total_tokens as f64 / n,
        avg_latency_ms: total_latency as f64 / n,
    }
}
