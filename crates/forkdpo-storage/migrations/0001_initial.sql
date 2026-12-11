PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    replay_capability TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    system_prompt TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL UNIQUE,
    hf_repo_id TEXT NOT NULL,
    architecture TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY NOT NULL,
    artifact_type TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    source_config TEXT NOT NULL,
    parent_artifact_id TEXT REFERENCES artifacts(id),
    validated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_hash ON artifacts(content_hash);

CREATE TABLE IF NOT EXISTS model_revisions (
    id TEXT PRIMARY KEY NOT NULL,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    revision TEXT NOT NULL,
    tokenizer_revision TEXT NOT NULL,
    adapter_artifact_id TEXT REFERENCES artifacts(id),
    parent_revision_id TEXT REFERENCES model_revisions(id),
    is_base INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    model_revision_id TEXT NOT NULL REFERENCES model_revisions(id),
    temperature REAL NOT NULL,
    top_p REAL NOT NULL,
    max_tokens INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS environments (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    replay_capability TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS environment_revisions (
    id TEXT PRIMARY KEY NOT NULL,
    environment_id TEXT NOT NULL REFERENCES environments(id) ON DELETE CASCADE,
    version TEXT NOT NULL,
    schema_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    environment_id TEXT NOT NULL REFERENCES environments(id),
    name TEXT NOT NULL,
    instruction TEXT NOT NULL,
    split TEXT NOT NULL,
    initial_state_spec TEXT NOT NULL,
    constraints_json TEXT NOT NULL,
    expected_outcome TEXT NOT NULL,
    ground_truth_first_action TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id),
    policy_id TEXT REFERENCES policies(id),
    model_revision_id TEXT REFERENCES model_revisions(id),
    environment_revision_id TEXT REFERENCES environment_revisions(id),
    replay_capability TEXT NOT NULL,
    status TEXT NOT NULL,
    failure_category TEXT,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_project ON runs(project_id, started_at DESC);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id),
    policy_id TEXT REFERENCES policies(id),
    model_revision_id TEXT REFERENCES model_revisions(id),
    environment_revision_id TEXT REFERENCES environment_revisions(id),
    turn_index INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    state_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, turn_index, created_at);

CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY NOT NULL,
    environment_id TEXT NOT NULL REFERENCES environments(id),
    environment_version TEXT NOT NULL,
    task_id TEXT REFERENCES tasks(id),
    run_id TEXT REFERENCES runs(id),
    turn_index INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    context_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forks (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    source_run_id TEXT NOT NULL REFERENCES runs(id),
    comparison_run_id TEXT REFERENCES runs(id),
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    turn_index INTEGER NOT NULL,
    reason TEXT NOT NULL,
    verified_divergence INTEGER NOT NULL DEFAULT 0,
    shared_prompt_json TEXT NOT NULL,
    tool_schemas_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_actions (
    id TEXT PRIMARY KEY NOT NULL,
    fork_id TEXT NOT NULL REFERENCES forks(id) ON DELETE CASCADE,
    provenance TEXT NOT NULL,
    action_json TEXT NOT NULL,
    canonical_signature TEXT NOT NULL,
    raw_assistant_text TEXT NOT NULL,
    is_valid_schema INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS branches (
    id TEXT PRIMARY KEY NOT NULL,
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    fork_id TEXT REFERENCES forks(id),
    candidate_id TEXT REFERENCES candidate_actions(id),
    initial_state_hash TEXT NOT NULL,
    final_state_hash TEXT,
    status TEXT NOT NULL,
    working_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS continuations (
    id TEXT PRIMARY KEY NOT NULL,
    candidate_id TEXT NOT NULL REFERENCES candidate_actions(id) ON DELETE CASCADE,
    branch_id TEXT NOT NULL REFERENCES branches(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    seed INTEGER NOT NULL,
    task_succeeded INTEGER NOT NULL,
    infra_failed INTEGER NOT NULL DEFAULT 0,
    failure_category TEXT,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    final_state_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    pair_count INTEGER NOT NULL DEFAULT 0,
    artifact_id TEXT REFERENCES artifacts(id),
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_pairs (
    id TEXT PRIMARY KEY NOT NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id),
    policy_id TEXT NOT NULL REFERENCES policies(id),
    model_revision_id TEXT NOT NULL REFERENCES model_revisions(id),
    environment_revision_id TEXT NOT NULL REFERENCES environment_revisions(id),
    fork_id TEXT NOT NULL REFERENCES forks(id),
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    shared_prompt_json TEXT NOT NULL,
    tool_schemas_json TEXT NOT NULL,
    chosen_action_json TEXT NOT NULL,
    rejected_action_json TEXT NOT NULL,
    chosen_value REAL NOT NULL,
    rejected_value REAL NOT NULL,
    chosen_counts_json TEXT NOT NULL,
    rejected_counts_json TEXT NOT NULL,
    confidence_json TEXT NOT NULL,
    sampling_config_json TEXT NOT NULL,
    failure_category TEXT,
    chosen_provenance TEXT NOT NULL,
    rejected_provenance TEXT NOT NULL,
    chosen_char_len INTEGER NOT NULL,
    rejected_char_len INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    base_model_revision_id TEXT NOT NULL REFERENCES model_revisions(id),
    output_model_revision_id TEXT REFERENCES model_revisions(id),
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    manifest_artifact_id TEXT REFERENCES artifacts(id),
    adapter_artifact_id TEXT REFERENCES artifacts(id),
    worker_pid INTEGER,
    heartbeat_at TEXT,
    error_message TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS training_events (
    id TEXT PRIMARY KEY NOT NULL,
    job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
    step INTEGER,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY NOT NULL,
    job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    base_model_revision_id TEXT NOT NULL REFERENCES model_revisions(id),
    candidate_model_revision_id TEXT REFERENCES model_revisions(id),
    task_split TEXT NOT NULL,
    repeats_per_task INTEGER NOT NULL,
    status TEXT NOT NULL,
    aggregate_metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id TEXT PRIMARY KEY NOT NULL,
    evaluation_run_id TEXT NOT NULL REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    model_revision_id TEXT NOT NULL REFERENCES model_revisions(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    repeat_index INTEGER NOT NULL,
    succeeded INTEGER NOT NULL,
    invalid_tool_calls INTEGER NOT NULL,
    invalid_arguments INTEGER NOT NULL,
    error_recoveries INTEGER NOT NULL,
    premature_stop INTEGER NOT NULL,
    total_calls INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    failure_category TEXT,
    created_at TEXT NOT NULL
);
