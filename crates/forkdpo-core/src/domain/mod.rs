use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayCapability {
    ObservationalOnly,
    ReplayCapable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: Uuid,
    pub name: String,
    pub description: Option<String>,
    pub replay_capability: ReplayCapability,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub system_prompt: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Policy {
    pub id: Uuid,
    pub name: String,
    pub model_revision_id: Uuid,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: Uuid,
    pub name: String,
    pub hf_repo_id: String,
    pub architecture: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRevision {
    pub id: Uuid,
    pub model_id: Uuid,
    pub revision: String,
    pub tokenizer_revision: String,
    pub adapter_artifact_id: Option<Uuid>,
    pub parent_revision_id: Option<Uuid>,
    pub is_base: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Environment {
    pub id: Uuid,
    pub name: String,
    pub kind: String,
    pub replay_capability: ReplayCapability,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentRevision {
    pub id: Uuid,
    pub environment_id: Uuid,
    pub version: String,
    pub schema_hash: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: Uuid,
    pub project_id: Uuid,
    pub environment_id: Uuid,
    pub name: String,
    pub instruction: String,
    pub split: TaskSplit,
    pub initial_state_spec: Value,
    pub constraints: Vec<String>,
    pub expected_outcome: Value,
    pub ground_truth_first_action: Option<ToolCall>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskSplit {
    Train,
    Validation,
    HeldOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    Succeeded,
    Failed,
    InfraError,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub id: Uuid,
    pub project_id: Uuid,
    pub task_id: Option<Uuid>,
    pub policy_id: Option<Uuid>,
    pub model_revision_id: Option<Uuid>,
    pub environment_revision_id: Option<Uuid>,
    pub replay_capability: ReplayCapability,
    pub status: RunStatus,
    pub failure_category: Option<FailureCategory>,
    pub total_tokens: u64,
    pub latency_ms: u64,
    pub metadata: Value,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCategory {
    InvalidJson,
    InvalidToolName,
    InvalidArguments,
    ToolRejected,
    RuleViolation,
    PrematureStop,
    MaxTurnsExceeded,
    WrongOutcome,
    InfraFailure,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    pub index: usize,
    pub role: String,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_results: Vec<ToolResult>,
    pub state_hash: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventType {
    UserMessage,
    AssistantMessage,
    ToolCall,
    ToolResult,
    StateSnapshot,
    ValidationCheck,
    Error,
    Outcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub id: Uuid,
    pub project_id: Uuid,
    pub run_id: Uuid,
    pub task_id: Option<Uuid>,
    pub policy_id: Option<Uuid>,
    pub model_revision_id: Option<Uuid>,
    pub environment_revision_id: Option<Uuid>,
    pub turn_index: i64,
    pub event_type: EventType,
    pub payload: Value,
    pub state_hash: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    /// Canonical signature for deduplicating equivalent tool calls.
    pub fn canonical_signature(&self) -> String {
        let sorted_args = canonicalize_json(&self.arguments);
        format!("{}:{}", self.name, sorted_args)
    }
}

pub fn canonicalize_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let entries: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        canonicalize_json(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", entries.join(","))
        }
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(canonicalize_json).collect();
            format!("[{}]", items.join(","))
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_call_id: String,
    pub tool_name: String,
    pub success: bool,
    pub output: Value,
    pub error: Option<String>,
    pub state_hash_after: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub id: Uuid,
    pub environment_id: Uuid,
    pub environment_version: String,
    pub task_id: Option<Uuid>,
    pub run_id: Option<Uuid>,
    pub turn_index: i64,
    pub content_hash: String,
    pub artifact_id: Uuid,
    pub context_json: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchStatus {
    Created,
    Running,
    Completed,
    Failed,
    Cleaned,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Branch {
    pub id: Uuid,
    pub snapshot_id: Uuid,
    pub fork_id: Option<Uuid>,
    pub candidate_id: Option<Uuid>,
    pub initial_state_hash: String,
    pub final_state_hash: Option<String>,
    pub status: BranchStatus,
    pub working_path: String,
    pub created_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fork {
    pub id: Uuid,
    pub project_id: Uuid,
    pub task_id: Uuid,
    pub source_run_id: Uuid,
    pub comparison_run_id: Option<Uuid>,
    pub snapshot_id: Uuid,
    pub turn_index: i64,
    pub reason: String,
    pub verified_divergence: bool,
    pub shared_prompt_json: Value,
    pub tool_schemas_json: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateProvenance {
    FailedAction,
    PolicySampled,
    SiblingTrajectory,
    GroundTruthSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateAction {
    pub id: Uuid,
    pub fork_id: Uuid,
    pub provenance: CandidateProvenance,
    pub action_json: Value,
    pub canonical_signature: String,
    pub raw_assistant_text: String,
    pub is_valid_schema: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Continuation {
    pub id: Uuid,
    pub candidate_id: Uuid,
    pub branch_id: Uuid,
    pub run_id: Uuid,
    pub seed: u64,
    pub task_succeeded: bool,
    pub infra_failed: bool,
    pub failure_category: Option<FailureCategory>,
    pub total_tokens: u64,
    pub latency_ms: u64,
    pub final_state_hash: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonteCarloEstimate {
    pub candidate_id: Uuid,
    pub successes: u64,
    pub failures: u64,
    pub infra_failures: u64,
    pub valid_samples: u64,
    pub estimated_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatisticalConfidence {
    pub method: String,
    pub alpha_prior: f64,
    pub beta_prior: f64,
    pub posterior_prob_chosen_gt_rejected: f64,
    pub value_gap: f64,
    pub min_samples_met: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreferencePair {
    pub id: Uuid,
    pub dataset_id: Option<Uuid>,
    pub task_id: Uuid,
    pub project_id: Uuid,
    pub run_id: Uuid,
    pub policy_id: Uuid,
    pub model_revision_id: Uuid,
    pub environment_revision_id: Uuid,
    pub fork_id: Uuid,
    pub snapshot_id: Uuid,
    pub shared_prompt: Value,
    pub tool_schemas: Value,
    pub chosen_action: Value,
    pub rejected_action: Value,
    pub chosen_value: f64,
    pub rejected_value: f64,
    pub chosen_counts: MonteCarloEstimate,
    pub rejected_counts: MonteCarloEstimate,
    pub confidence: StatisticalConfidence,
    pub sampling_config: Value,
    pub failure_category: Option<FailureCategory>,
    pub chosen_provenance: CandidateProvenance,
    pub rejected_provenance: CandidateProvenance,
    pub chosen_char_len: usize,
    pub rejected_char_len: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub version: String,
    pub pair_count: usize,
    pub artifact_id: Option<Uuid>,
    pub stats_json: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactType {
    SnapshotDb,
    PreferenceDatasetJsonl,
    LoraAdapter,
    TrainingManifest,
    TrainingResult,
    EvaluationReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub id: Uuid,
    pub artifact_type: ArtifactType,
    pub content_hash: String,
    pub relative_path: String,
    pub size_bytes: u64,
    pub source_config: Value,
    pub parent_artifact_id: Option<Uuid>,
    pub validated: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingJob {
    pub id: Uuid,
    pub project_id: Uuid,
    pub dataset_id: Uuid,
    pub base_model_revision_id: Uuid,
    pub output_model_revision_id: Option<Uuid>,
    pub status: JobStatus,
    pub config_json: Value,
    pub manifest_artifact_id: Option<Uuid>,
    pub adapter_artifact_id: Option<Uuid>,
    pub worker_pid: Option<i64>,
    pub heartbeat_at: Option<DateTime<Utc>>,
    pub error_message: Option<String>,
    pub metrics_json: Value,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationRun {
    pub id: Uuid,
    pub project_id: Uuid,
    pub base_model_revision_id: Uuid,
    pub candidate_model_revision_id: Option<Uuid>,
    pub task_split: TaskSplit,
    pub repeats_per_task: usize,
    pub status: JobStatus,
    pub aggregate_metrics_json: Value,
    pub created_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationResult {
    pub id: Uuid,
    pub evaluation_run_id: Uuid,
    pub task_id: Uuid,
    pub model_revision_id: Uuid,
    pub run_id: Uuid,
    pub repeat_index: usize,
    pub succeeded: bool,
    pub invalid_tool_calls: usize,
    pub invalid_arguments: usize,
    pub error_recoveries: usize,
    pub premature_stop: bool,
    pub total_calls: usize,
    pub total_tokens: u64,
    pub latency_ms: u64,
    pub failure_category: Option<FailureCategory>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateEvalMetrics {
    pub model_revision_id: Uuid,
    pub total_trials: usize,
    pub task_success_count: usize,
    pub task_success_rate: f64,
    pub invalid_tool_call_rate: f64,
    pub incorrect_argument_rate: f64,
    pub error_recovery_rate: f64,
    pub premature_stop_rate: f64,
    pub avg_calls_per_task: f64,
    pub avg_tokens_per_task: f64,
    pub avg_latency_ms: f64,
}
