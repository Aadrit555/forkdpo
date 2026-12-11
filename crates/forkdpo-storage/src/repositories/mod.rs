use chrono::{DateTime, Utc};
use forkdpo_core::domain::*;
use forkdpo_core::redaction::redact_json;
use forkdpo_core::{ForkDpoError, Result};
use serde_json::Value;
use sqlx::{Row, SqlitePool};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct Repository {
    pool: SqlitePool,
    redaction_keys: Vec<String>,
}

impl Repository {
    pub fn new(pool: SqlitePool, redaction_keys: Vec<String>) -> Self {
        Self {
            pool,
            redaction_keys,
        }
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    // ---- Projects ----

    pub async fn create_project(
        &self,
        name: &str,
        description: Option<&str>,
        replay_capability: ReplayCapability,
    ) -> Result<Project> {
        let project = Project {
            id: Uuid::new_v4(),
            name: name.to_string(),
            description: description.map(ToString::to_string),
            replay_capability,
            created_at: Utc::now(),
        };
        let cap_str = to_json_enum(&project.replay_capability)?;
        sqlx::query(
            "INSERT INTO projects (id, name, description, replay_capability, created_at) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(project.id.to_string())
        .bind(&project.name)
        .bind(&project.description)
        .bind(cap_str)
        .bind(project.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(project)
    }

    pub async fn get_project(&self, id: Uuid) -> Result<Project> {
        let row = sqlx::query(
            "SELECT id, name, description, replay_capability, created_at FROM projects WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("project {id}")))?;
        parse_project_row(&row)
    }

    pub async fn get_project_by_name(&self, name: &str) -> Result<Option<Project>> {
        let row = sqlx::query(
            "SELECT id, name, description, replay_capability, created_at FROM projects WHERE name = ?",
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        row.as_ref().map(parse_project_row).transpose()
    }

    pub async fn list_projects(&self, limit: i64, offset: i64) -> Result<Vec<Project>> {
        let rows = sqlx::query(
            "SELECT id, name, description, replay_capability, created_at FROM projects ORDER BY created_at DESC LIMIT ? OFFSET ?",
        )
        .bind(limit)
        .bind(offset)
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_project_row).collect()
    }

    // ---- Models & Revisions ----

    pub async fn upsert_model(
        &self,
        name: &str,
        hf_repo_id: &str,
        architecture: &str,
    ) -> Result<Model> {
        if let Some(existing) = self.get_model_by_name(name).await? {
            return Ok(existing);
        }
        let model = Model {
            id: Uuid::new_v4(),
            name: name.to_string(),
            hf_repo_id: hf_repo_id.to_string(),
            architecture: architecture.to_string(),
            created_at: Utc::now(),
        };
        sqlx::query(
            "INSERT INTO models (id, name, hf_repo_id, architecture, created_at) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(model.id.to_string())
        .bind(&model.name)
        .bind(&model.hf_repo_id)
        .bind(&model.architecture)
        .bind(model.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(model)
    }

    pub async fn get_model_by_name(&self, name: &str) -> Result<Option<Model>> {
        let row = sqlx::query(
            "SELECT id, name, hf_repo_id, architecture, created_at FROM models WHERE name = ?",
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        row.as_ref().map(parse_model_row).transpose()
    }

    pub async fn get_model(&self, id: Uuid) -> Result<Model> {
        let row = sqlx::query(
            "SELECT id, name, hf_repo_id, architecture, created_at FROM models WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("model {id}")))?;
        parse_model_row(&row)
    }

    pub async fn list_models(&self) -> Result<Vec<Model>> {
        let rows = sqlx::query(
            "SELECT id, name, hf_repo_id, architecture, created_at FROM models ORDER BY created_at DESC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_model_row).collect()
    }

    pub async fn create_model_revision(
        &self,
        model_id: Uuid,
        revision: &str,
        tokenizer_revision: &str,
        adapter_artifact_id: Option<Uuid>,
        parent_revision_id: Option<Uuid>,
        is_base: bool,
    ) -> Result<ModelRevision> {
        let mr = ModelRevision {
            id: Uuid::new_v4(),
            model_id,
            revision: revision.to_string(),
            tokenizer_revision: tokenizer_revision.to_string(),
            adapter_artifact_id,
            parent_revision_id,
            is_base,
            created_at: Utc::now(),
        };
        sqlx::query(
            "INSERT INTO model_revisions (id, model_id, revision, tokenizer_revision, adapter_artifact_id, parent_revision_id, is_base, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(mr.id.to_string())
        .bind(mr.model_id.to_string())
        .bind(&mr.revision)
        .bind(&mr.tokenizer_revision)
        .bind(mr.adapter_artifact_id.map(|u| u.to_string()))
        .bind(mr.parent_revision_id.map(|u| u.to_string()))
        .bind(if mr.is_base { 1i64 } else { 0i64 })
        .bind(mr.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(mr)
    }

    pub async fn get_model_revision(&self, id: Uuid) -> Result<ModelRevision> {
        let row = sqlx::query(
            "SELECT id, model_id, revision, tokenizer_revision, adapter_artifact_id, parent_revision_id, is_base, created_at FROM model_revisions WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("model_revision {id}")))?;
        parse_model_revision_row(&row)
    }

    pub async fn list_model_revisions(&self, model_id: Uuid) -> Result<Vec<ModelRevision>> {
        let rows = sqlx::query(
            "SELECT id, model_id, revision, tokenizer_revision, adapter_artifact_id, parent_revision_id, is_base, created_at FROM model_revisions WHERE model_id = ? ORDER BY created_at DESC",
        )
        .bind(model_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_model_revision_row).collect()
    }

    // ---- Policies ----

    pub async fn create_policy(
        &self,
        name: &str,
        model_revision_id: Uuid,
        temperature: f64,
        top_p: f64,
        max_tokens: usize,
    ) -> Result<Policy> {
        let policy = Policy {
            id: Uuid::new_v4(),
            name: name.to_string(),
            model_revision_id,
            temperature,
            top_p,
            max_tokens,
            created_at: Utc::now(),
        };
        sqlx::query(
            "INSERT INTO policies (id, name, model_revision_id, temperature, top_p, max_tokens, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(policy.id.to_string())
        .bind(&policy.name)
        .bind(policy.model_revision_id.to_string())
        .bind(policy.temperature)
        .bind(policy.top_p)
        .bind(policy.max_tokens as i64)
        .bind(policy.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(policy)
    }

    pub async fn get_policy(&self, id: Uuid) -> Result<Policy> {
        let row = sqlx::query(
            "SELECT id, name, model_revision_id, temperature, top_p, max_tokens, created_at FROM policies WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("policy {id}")))?;
        Ok(Policy {
            id: parse_uuid(row.get("id"))?,
            name: row.get("name"),
            model_revision_id: parse_uuid(row.get("model_revision_id"))?,
            temperature: row.get("temperature"),
            top_p: row.get("top_p"),
            max_tokens: row.get::<i64, _>("max_tokens") as usize,
            created_at: parse_dt(row.get("created_at"))?,
        })
    }

    // ---- Environments & Tasks ----

    pub async fn upsert_environment(
        &self,
        name: &str,
        kind: &str,
        replay_capability: ReplayCapability,
    ) -> Result<Environment> {
        if let Some(row) = sqlx::query(
            "SELECT id, name, kind, replay_capability, created_at FROM environments WHERE name = ?",
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        {
            return Ok(Environment {
                id: parse_uuid(row.get("id"))?,
                name: row.get("name"),
                kind: row.get("kind"),
                replay_capability: from_json_enum(row.get("replay_capability"))?,
                created_at: parse_dt(row.get("created_at"))?,
            });
        }
        let env = Environment {
            id: Uuid::new_v4(),
            name: name.to_string(),
            kind: kind.to_string(),
            replay_capability,
            created_at: Utc::now(),
        };
        sqlx::query(
            "INSERT INTO environments (id, name, kind, replay_capability, created_at) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(env.id.to_string())
        .bind(&env.name)
        .bind(&env.kind)
        .bind(to_json_enum(&env.replay_capability)?)
        .bind(env.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(env)
    }

    pub async fn create_environment_revision(
        &self,
        environment_id: Uuid,
        version: &str,
        schema_hash: &str,
    ) -> Result<EnvironmentRevision> {
        let er = EnvironmentRevision {
            id: Uuid::new_v4(),
            environment_id,
            version: version.to_string(),
            schema_hash: schema_hash.to_string(),
            created_at: Utc::now(),
        };
        sqlx::query(
            "INSERT INTO environment_revisions (id, environment_id, version, schema_hash, created_at) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(er.id.to_string())
        .bind(er.environment_id.to_string())
        .bind(&er.version)
        .bind(&er.schema_hash)
        .bind(er.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(er)
    }

    pub async fn create_task(&self, task: &Task) -> Result<()> {
        sqlx::query(
            "INSERT INTO tasks (id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(task.id.to_string())
        .bind(task.project_id.to_string())
        .bind(task.environment_id.to_string())
        .bind(&task.name)
        .bind(&task.instruction)
        .bind(to_json_enum(&task.split)?)
        .bind(serde_json::to_string(&task.initial_state_spec).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&task.constraints).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&task.expected_outcome).map_err(map_serde_err)?)
        .bind(
            task.ground_truth_first_action
                .as_ref()
                .map(|a| serde_json::to_string(a).map_err(map_serde_err))
                .transpose()?,
        )
        .bind(task.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_task(&self, id: Uuid) -> Result<Task> {
        let row = sqlx::query(
            "SELECT id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at FROM tasks WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("task {id}")))?;
        parse_task_row(&row)
    }

    pub async fn list_tasks(
        &self,
        project_id: Option<Uuid>,
        split: Option<TaskSplit>,
    ) -> Result<Vec<Task>> {
        let rows = match (project_id, split) {
            (Some(pid), Some(sp)) => {
                sqlx::query(
                    "SELECT id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at FROM tasks WHERE project_id = ? AND split = ? ORDER BY created_at ASC",
                )
                .bind(pid.to_string())
                .bind(to_json_enum(&sp)?)
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
            (Some(pid), None) => {
                sqlx::query(
                    "SELECT id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at FROM tasks WHERE project_id = ? ORDER BY created_at ASC",
                )
                .bind(pid.to_string())
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
            (None, Some(sp)) => {
                sqlx::query(
                    "SELECT id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at FROM tasks WHERE split = ? ORDER BY created_at ASC",
                )
                .bind(to_json_enum(&sp)?)
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
            (None, None) => {
                sqlx::query(
                    "SELECT id, project_id, environment_id, name, instruction, split, initial_state_spec, constraints_json, expected_outcome, ground_truth_first_action, created_at FROM tasks ORDER BY created_at ASC",
                )
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
        };
        rows.iter().map(parse_task_row).collect()
    }

    // ---- Runs & Append-Only Events ----

    pub async fn create_run(&self, run: &Run) -> Result<()> {
        let redacted_meta = redact_json(&run.metadata, &self.redaction_keys);
        sqlx::query(
            "INSERT INTO runs (id, project_id, task_id, policy_id, model_revision_id, environment_revision_id, replay_capability, status, failure_category, total_tokens, latency_ms, metadata_json, started_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(run.id.to_string())
        .bind(run.project_id.to_string())
        .bind(run.task_id.map(|u| u.to_string()))
        .bind(run.policy_id.map(|u| u.to_string()))
        .bind(run.model_revision_id.map(|u| u.to_string()))
        .bind(run.environment_revision_id.map(|u| u.to_string()))
        .bind(to_json_enum(&run.replay_capability)?)
        .bind(to_json_enum(&run.status)?)
        .bind(run.failure_category.as_ref().map(to_json_enum).transpose()?)
        .bind(run.total_tokens as i64)
        .bind(run.latency_ms as i64)
        .bind(serde_json::to_string(&redacted_meta).map_err(map_serde_err)?)
        .bind(run.started_at.to_rfc3339())
        .bind(run.finished_at.map(|d| d.to_rfc3339()))
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn finish_run(
        &self,
        run_id: Uuid,
        status: RunStatus,
        failure_category: Option<FailureCategory>,
        total_tokens: u64,
        latency_ms: u64,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE runs SET status = ?, failure_category = ?, total_tokens = ?, latency_ms = ?, finished_at = ? WHERE id = ?",
        )
        .bind(to_json_enum(&status)?)
        .bind(failure_category.as_ref().map(to_json_enum).transpose()?)
        .bind(total_tokens as i64)
        .bind(latency_ms as i64)
        .bind(Utc::now().to_rfc3339())
        .bind(run_id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_run(&self, id: Uuid) -> Result<Run> {
        let row = sqlx::query(
            "SELECT id, project_id, task_id, policy_id, model_revision_id, environment_revision_id, replay_capability, status, failure_category, total_tokens, latency_ms, metadata_json, started_at, finished_at FROM runs WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("run {id}")))?;
        parse_run_row(&row)
    }

    pub async fn list_runs(
        &self,
        project_id: Option<Uuid>,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<Run>> {
        let rows = match project_id {
            Some(pid) => {
                sqlx::query(
                    "SELECT id, project_id, task_id, policy_id, model_revision_id, environment_revision_id, replay_capability, status, failure_category, total_tokens, latency_ms, metadata_json, started_at, finished_at FROM runs WHERE project_id = ? ORDER BY started_at DESC LIMIT ? OFFSET ?",
                )
                .bind(pid.to_string())
                .bind(limit)
                .bind(offset)
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
            None => {
                sqlx::query(
                    "SELECT id, project_id, task_id, policy_id, model_revision_id, environment_revision_id, replay_capability, status, failure_category, total_tokens, latency_ms, metadata_json, started_at, finished_at FROM runs ORDER BY started_at DESC LIMIT ? OFFSET ?",
                )
                .bind(limit)
                .bind(offset)
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?
            }
        };
        rows.iter().map(parse_run_row).collect()
    }

    /// Append-only event insertion with mandatory secret redaction.
    pub async fn append_event(&self, event: &Event) -> Result<()> {
        let redacted_payload = redact_json(&event.payload, &self.redaction_keys);
        sqlx::query(
            "INSERT INTO events (id, project_id, run_id, task_id, policy_id, model_revision_id, environment_revision_id, turn_index, event_type, payload_json, state_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(event.id.to_string())
        .bind(event.project_id.to_string())
        .bind(event.run_id.to_string())
        .bind(event.task_id.map(|u| u.to_string()))
        .bind(event.policy_id.map(|u| u.to_string()))
        .bind(event.model_revision_id.map(|u| u.to_string()))
        .bind(event.environment_revision_id.map(|u| u.to_string()))
        .bind(event.turn_index)
        .bind(to_json_enum(&event.event_type)?)
        .bind(serde_json::to_string(&redacted_payload).map_err(map_serde_err)?)
        .bind(&event.state_hash)
        .bind(event.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn list_events_for_run(&self, run_id: Uuid) -> Result<Vec<Event>> {
        let rows = sqlx::query(
            "SELECT id, project_id, run_id, task_id, policy_id, model_revision_id, environment_revision_id, turn_index, event_type, payload_json, state_hash, created_at FROM events WHERE run_id = ? ORDER BY turn_index ASC, created_at ASC",
        )
        .bind(run_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_event_row).collect()
    }

    // ---- Artifacts ----

    pub async fn insert_artifact(&self, artifact: &Artifact) -> Result<()> {
        sqlx::query(
            "INSERT INTO artifacts (id, artifact_type, content_hash, relative_path, size_bytes, source_config, parent_artifact_id, validated, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(artifact.id.to_string())
        .bind(to_json_enum(&artifact.artifact_type)?)
        .bind(&artifact.content_hash)
        .bind(&artifact.relative_path)
        .bind(artifact.size_bytes as i64)
        .bind(serde_json::to_string(&artifact.source_config).map_err(map_serde_err)?)
        .bind(artifact.parent_artifact_id.map(|u| u.to_string()))
        .bind(if artifact.validated { 1i64 } else { 0i64 })
        .bind(artifact.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_artifact(&self, id: Uuid) -> Result<Artifact> {
        let row = sqlx::query(
            "SELECT id, artifact_type, content_hash, relative_path, size_bytes, source_config, parent_artifact_id, validated, created_at FROM artifacts WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("artifact {id}")))?;
        parse_artifact_row(&row)
    }

    pub async fn list_artifacts(&self, limit: i64, offset: i64) -> Result<Vec<Artifact>> {
        let rows = sqlx::query(
            "SELECT id, artifact_type, content_hash, relative_path, size_bytes, source_config, parent_artifact_id, validated, created_at FROM artifacts ORDER BY created_at DESC LIMIT ? OFFSET ?",
        )
        .bind(limit)
        .bind(offset)
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_artifact_row).collect()
    }

    // ---- Snapshots, Forks, Candidates, Branches, Continuations ----

    pub async fn insert_snapshot(&self, snap: &Snapshot) -> Result<()> {
        sqlx::query(
            "INSERT INTO snapshots (id, environment_id, environment_version, task_id, run_id, turn_index, content_hash, artifact_id, context_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(snap.id.to_string())
        .bind(snap.environment_id.to_string())
        .bind(&snap.environment_version)
        .bind(snap.task_id.map(|u| u.to_string()))
        .bind(snap.run_id.map(|u| u.to_string()))
        .bind(snap.turn_index)
        .bind(&snap.content_hash)
        .bind(snap.artifact_id.to_string())
        .bind(serde_json::to_string(&snap.context_json).map_err(map_serde_err)?)
        .bind(snap.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_snapshot(&self, id: Uuid) -> Result<Snapshot> {
        let row = sqlx::query(
            "SELECT id, environment_id, environment_version, task_id, run_id, turn_index, content_hash, artifact_id, context_json, created_at FROM snapshots WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("snapshot {id}")))?;
        Ok(Snapshot {
            id: parse_uuid(row.get("id"))?,
            environment_id: parse_uuid(row.get("environment_id"))?,
            environment_version: row.get("environment_version"),
            task_id: parse_opt_uuid(row.get("task_id"))?,
            run_id: parse_opt_uuid(row.get("run_id"))?,
            turn_index: row.get("turn_index"),
            content_hash: row.get("content_hash"),
            artifact_id: parse_uuid(row.get("artifact_id"))?,
            context_json: parse_json(row.get("context_json"))?,
            created_at: parse_dt(row.get("created_at"))?,
        })
    }

    pub async fn insert_fork(&self, fork: &Fork) -> Result<()> {
        sqlx::query(
            "INSERT INTO forks (id, project_id, task_id, source_run_id, comparison_run_id, snapshot_id, turn_index, reason, verified_divergence, shared_prompt_json, tool_schemas_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(fork.id.to_string())
        .bind(fork.project_id.to_string())
        .bind(fork.task_id.to_string())
        .bind(fork.source_run_id.to_string())
        .bind(fork.comparison_run_id.map(|u| u.to_string()))
        .bind(fork.snapshot_id.to_string())
        .bind(fork.turn_index)
        .bind(&fork.reason)
        .bind(if fork.verified_divergence { 1i64 } else { 0i64 })
        .bind(serde_json::to_string(&fork.shared_prompt_json).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&fork.tool_schemas_json).map_err(map_serde_err)?)
        .bind(fork.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_fork(&self, id: Uuid) -> Result<Fork> {
        let row = sqlx::query(
            "SELECT id, project_id, task_id, source_run_id, comparison_run_id, snapshot_id, turn_index, reason, verified_divergence, shared_prompt_json, tool_schemas_json, created_at FROM forks WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("fork {id}")))?;
        parse_fork_row(&row)
    }

    pub async fn list_forks(&self, project_id: Uuid) -> Result<Vec<Fork>> {
        let rows = sqlx::query(
            "SELECT id, project_id, task_id, source_run_id, comparison_run_id, snapshot_id, turn_index, reason, verified_divergence, shared_prompt_json, tool_schemas_json, created_at FROM forks WHERE project_id = ? ORDER BY created_at DESC",
        )
        .bind(project_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_fork_row).collect()
    }

    pub async fn insert_candidate(&self, c: &CandidateAction) -> Result<()> {
        sqlx::query(
            "INSERT INTO candidate_actions (id, fork_id, provenance, action_json, canonical_signature, raw_assistant_text, is_valid_schema, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(c.id.to_string())
        .bind(c.fork_id.to_string())
        .bind(to_json_enum(&c.provenance)?)
        .bind(serde_json::to_string(&c.action_json).map_err(map_serde_err)?)
        .bind(&c.canonical_signature)
        .bind(&c.raw_assistant_text)
        .bind(if c.is_valid_schema { 1i64 } else { 0i64 })
        .bind(c.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn list_candidates_for_fork(&self, fork_id: Uuid) -> Result<Vec<CandidateAction>> {
        let rows = sqlx::query(
            "SELECT id, fork_id, provenance, action_json, canonical_signature, raw_assistant_text, is_valid_schema, created_at FROM candidate_actions WHERE fork_id = ? ORDER BY created_at ASC",
        )
        .bind(fork_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter()
            .map(|row| {
                Ok(CandidateAction {
                    id: parse_uuid(row.get("id"))?,
                    fork_id: parse_uuid(row.get("fork_id"))?,
                    provenance: from_json_enum(row.get("provenance"))?,
                    action_json: parse_json(row.get("action_json"))?,
                    canonical_signature: row.get("canonical_signature"),
                    raw_assistant_text: row.get("raw_assistant_text"),
                    is_valid_schema: row.get::<i64, _>("is_valid_schema") != 0,
                    created_at: parse_dt(row.get("created_at"))?,
                })
            })
            .collect()
    }

    pub async fn insert_branch(&self, b: &Branch) -> Result<()> {
        sqlx::query(
            "INSERT INTO branches (id, snapshot_id, fork_id, candidate_id, initial_state_hash, final_state_hash, status, working_path, created_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(b.id.to_string())
        .bind(b.snapshot_id.to_string())
        .bind(b.fork_id.map(|u| u.to_string()))
        .bind(b.candidate_id.map(|u| u.to_string()))
        .bind(&b.initial_state_hash)
        .bind(&b.final_state_hash)
        .bind(to_json_enum(&b.status)?)
        .bind(&b.working_path)
        .bind(b.created_at.to_rfc3339())
        .bind(b.finished_at.map(|d| d.to_rfc3339()))
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn update_branch_status(
        &self,
        branch_id: Uuid,
        status: BranchStatus,
        final_state_hash: Option<&str>,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE branches SET status = ?, final_state_hash = ?, finished_at = ? WHERE id = ?",
        )
        .bind(to_json_enum(&status)?)
        .bind(final_state_hash)
        .bind(Utc::now().to_rfc3339())
        .bind(branch_id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn insert_continuation(&self, c: &Continuation) -> Result<()> {
        sqlx::query(
            "INSERT INTO continuations (id, candidate_id, branch_id, run_id, seed, task_succeeded, infra_failed, failure_category, total_tokens, latency_ms, final_state_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(c.id.to_string())
        .bind(c.candidate_id.to_string())
        .bind(c.branch_id.to_string())
        .bind(c.run_id.to_string())
        .bind(c.seed as i64)
        .bind(if c.task_succeeded { 1i64 } else { 0i64 })
        .bind(if c.infra_failed { 1i64 } else { 0i64 })
        .bind(c.failure_category.as_ref().map(to_json_enum).transpose()?)
        .bind(c.total_tokens as i64)
        .bind(c.latency_ms as i64)
        .bind(&c.final_state_hash)
        .bind(c.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    // ---- Datasets & Preference Pairs ----

    pub async fn insert_preference_pair(&self, p: &PreferencePair) -> Result<()> {
        sqlx::query(
            "INSERT INTO preference_pairs (id, dataset_id, task_id, project_id, run_id, policy_id, model_revision_id, environment_revision_id, fork_id, snapshot_id, shared_prompt_json, tool_schemas_json, chosen_action_json, rejected_action_json, chosen_value, rejected_value, chosen_counts_json, rejected_counts_json, confidence_json, sampling_config_json, failure_category, chosen_provenance, rejected_provenance, chosen_char_len, rejected_char_len, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(p.id.to_string())
        .bind(p.dataset_id.map(|u| u.to_string()))
        .bind(p.task_id.to_string())
        .bind(p.project_id.to_string())
        .bind(p.run_id.to_string())
        .bind(p.policy_id.to_string())
        .bind(p.model_revision_id.to_string())
        .bind(p.environment_revision_id.to_string())
        .bind(p.fork_id.to_string())
        .bind(p.snapshot_id.to_string())
        .bind(serde_json::to_string(&p.shared_prompt).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.tool_schemas).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.chosen_action).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.rejected_action).map_err(map_serde_err)?)
        .bind(p.chosen_value)
        .bind(p.rejected_value)
        .bind(serde_json::to_string(&p.chosen_counts).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.rejected_counts).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.confidence).map_err(map_serde_err)?)
        .bind(serde_json::to_string(&p.sampling_config).map_err(map_serde_err)?)
        .bind(p.failure_category.as_ref().map(to_json_enum).transpose()?)
        .bind(to_json_enum(&p.chosen_provenance)?)
        .bind(to_json_enum(&p.rejected_provenance)?)
        .bind(p.chosen_char_len as i64)
        .bind(p.rejected_char_len as i64)
        .bind(p.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn list_preference_pairs_for_dataset(
        &self,
        dataset_id: Uuid,
    ) -> Result<Vec<PreferencePair>> {
        let rows = sqlx::query(
            "SELECT * FROM preference_pairs WHERE dataset_id = ? ORDER BY created_at ASC",
        )
        .bind(dataset_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter().map(parse_preference_pair_row).collect()
    }

    pub async fn insert_dataset(&self, ds: &Dataset) -> Result<()> {
        sqlx::query(
            "INSERT INTO datasets (id, project_id, name, version, pair_count, artifact_id, stats_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(ds.id.to_string())
        .bind(ds.project_id.to_string())
        .bind(&ds.name)
        .bind(&ds.version)
        .bind(ds.pair_count as i64)
        .bind(ds.artifact_id.map(|u| u.to_string()))
        .bind(serde_json::to_string(&ds.stats_json).map_err(map_serde_err)?)
        .bind(ds.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn get_dataset(&self, id: Uuid) -> Result<Dataset> {
        let row = sqlx::query(
            "SELECT id, project_id, name, version, pair_count, artifact_id, stats_json, created_at FROM datasets WHERE id = ?",
        )
        .bind(id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx_err)?
        .ok_or_else(|| ForkDpoError::NotFound(format!("dataset {id}")))?;
        parse_dataset_row(&row)
    }

    pub async fn list_datasets(&self, project_id: Option<Uuid>) -> Result<Vec<Dataset>> {
        let rows = match project_id {
            Some(pid) => sqlx::query(
                "SELECT id, project_id, name, version, pair_count, artifact_id, stats_json, created_at FROM datasets WHERE project_id = ? ORDER BY created_at DESC",
            )
            .bind(pid.to_string())
            .fetch_all(&self.pool)
            .await
            .map_err(map_sqlx_err)?,
            None => sqlx::query(
                "SELECT id, project_id, name, version, pair_count, artifact_id, stats_json, created_at FROM datasets ORDER BY created_at DESC",
            )
            .fetch_all(&self.pool)
            .await
            .map_err(map_sqlx_err)?,
        };
        rows.iter().map(parse_dataset_row).collect()
    }

    // ---- Training Jobs & Recovery ----

    pub async fn insert_training_job(&self, job: &TrainingJob) -> Result<()> {
        sqlx::query(
            "INSERT INTO training_jobs (id, project_id, dataset_id, base_model_revision_id, output_model_revision_id, status, config_json, manifest_artifact_id, adapter_artifact_id, worker_pid, heartbeat_at, error_message, metrics_json, created_at, started_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(job.id.to_string())
        .bind(job.project_id.to_string())
        .bind(job.dataset_id.to_string())
        .bind(job.base_model_revision_id.to_string())
        .bind(job.output_model_revision_id.map(|u| u.to_string()))
        .bind(to_json_enum(&job.status)?)
        .bind(serde_json::to_string(&job.config_json).map_err(map_serde_err)?)
        .bind(job.manifest_artifact_id.map(|u| u.to_string()))
        .bind(job.adapter_artifact_id.map(|u| u.to_string()))
        .bind(job.worker_pid)
        .bind(job.heartbeat_at.map(|d| d.to_rfc3339()))
        .bind(&job.error_message)
        .bind(serde_json::to_string(&job.metrics_json).map_err(map_serde_err)?)
        .bind(job.created_at.to_rfc3339())
        .bind(job.started_at.map(|d| d.to_rfc3339()))
        .bind(job.finished_at.map(|d| d.to_rfc3339()))
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn claim_training_job(&self, job_id: Uuid, worker_pid: i64) -> Result<bool> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            "UPDATE training_jobs SET status = 'running', worker_pid = ?, heartbeat_at = ?, started_at = ? WHERE id = ? AND status = 'queued'",
        )
        .bind(worker_pid)
        .bind(&now)
        .bind(&now)
        .bind(job_id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(res.rows_affected() == 1)
    }

    pub async fn heartbeat_training_job(&self, job_id: Uuid) -> Result<()> {
        sqlx::query("UPDATE training_jobs SET heartbeat_at = ? WHERE id = ?")
            .bind(Utc::now().to_rfc3339())
            .bind(job_id.to_string())
            .execute(&self.pool)
            .await
            .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn complete_training_job(
        &self,
        job_id: Uuid,
        output_model_revision_id: Uuid,
        adapter_artifact_id: Uuid,
        metrics_json: &Value,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE training_jobs SET status = 'completed', output_model_revision_id = ?, adapter_artifact_id = ?, metrics_json = ?, finished_at = ? WHERE id = ?",
        )
        .bind(output_model_revision_id.to_string())
        .bind(adapter_artifact_id.to_string())
        .bind(serde_json::to_string(metrics_json).map_err(map_serde_err)?)
        .bind(Utc::now().to_rfc3339())
        .bind(job_id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn fail_training_job(&self, job_id: Uuid, error_message: &str) -> Result<()> {
        sqlx::query(
            "UPDATE training_jobs SET status = 'failed', error_message = ?, finished_at = ? WHERE id = ?",
        )
        .bind(error_message)
        .bind(Utc::now().to_rfc3339())
        .bind(job_id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    /// Marks any jobs left in `running` state after a process restart as `failed` with explicit recovery reason.
    pub async fn recover_stale_training_jobs(&self) -> Result<u64> {
        let res = sqlx::query(
            "UPDATE training_jobs SET status = 'failed', error_message = 'worker terminated unexpectedly before completion (recovered on startup)', finished_at = ? WHERE status = 'running'",
        )
        .bind(Utc::now().to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(res.rows_affected())
    }

    pub async fn get_training_job(&self, id: Uuid) -> Result<TrainingJob> {
        let row = sqlx::query("SELECT * FROM training_jobs WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(map_sqlx_err)?
            .ok_or_else(|| ForkDpoError::NotFound(format!("training_job {id}")))?;
        parse_training_job_row(&row)
    }

    pub async fn list_training_jobs(&self, limit: i64, offset: i64) -> Result<Vec<TrainingJob>> {
        let rows =
            sqlx::query("SELECT * FROM training_jobs ORDER BY created_at DESC LIMIT ? OFFSET ?")
                .bind(limit)
                .bind(offset)
                .fetch_all(&self.pool)
                .await
                .map_err(map_sqlx_err)?;
        rows.iter().map(parse_training_job_row).collect()
    }

    pub async fn append_training_event(
        &self,
        job_id: Uuid,
        step: Option<usize>,
        event_type: &str,
        payload: &Value,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO training_events (id, job_id, step, event_type, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        )
        .bind(Uuid::new_v4().to_string())
        .bind(job_id.to_string())
        .bind(step.map(|s| s as i64))
        .bind(event_type)
        .bind(serde_json::to_string(payload).map_err(map_serde_err)?)
        .bind(Utc::now().to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    // ---- Evaluations ----

    pub async fn insert_evaluation_run(&self, er: &EvaluationRun) -> Result<()> {
        sqlx::query(
            "INSERT INTO evaluation_runs (id, project_id, base_model_revision_id, candidate_model_revision_id, task_split, repeats_per_task, status, aggregate_metrics_json, created_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(er.id.to_string())
        .bind(er.project_id.to_string())
        .bind(er.base_model_revision_id.to_string())
        .bind(er.candidate_model_revision_id.map(|u| u.to_string()))
        .bind(to_json_enum(&er.task_split)?)
        .bind(er.repeats_per_task as i64)
        .bind(to_json_enum(&er.status)?)
        .bind(serde_json::to_string(&er.aggregate_metrics_json).map_err(map_serde_err)?)
        .bind(er.created_at.to_rfc3339())
        .bind(er.finished_at.map(|d| d.to_rfc3339()))
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn finish_evaluation_run(
        &self,
        id: Uuid,
        status: JobStatus,
        aggregate_metrics_json: &Value,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE evaluation_runs SET status = ?, aggregate_metrics_json = ?, finished_at = ? WHERE id = ?",
        )
        .bind(to_json_enum(&status)?)
        .bind(serde_json::to_string(aggregate_metrics_json).map_err(map_serde_err)?)
        .bind(Utc::now().to_rfc3339())
        .bind(id.to_string())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn insert_evaluation_result(&self, r: &EvaluationResult) -> Result<()> {
        sqlx::query(
            "INSERT INTO evaluation_results (id, evaluation_run_id, task_id, model_revision_id, run_id, repeat_index, succeeded, invalid_tool_calls, invalid_arguments, error_recoveries, premature_stop, total_calls, total_tokens, latency_ms, failure_category, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(r.id.to_string())
        .bind(r.evaluation_run_id.to_string())
        .bind(r.task_id.to_string())
        .bind(r.model_revision_id.to_string())
        .bind(r.run_id.to_string())
        .bind(r.repeat_index as i64)
        .bind(if r.succeeded { 1i64 } else { 0i64 })
        .bind(r.invalid_tool_calls as i64)
        .bind(r.invalid_arguments as i64)
        .bind(r.error_recoveries as i64)
        .bind(if r.premature_stop { 1i64 } else { 0i64 })
        .bind(r.total_calls as i64)
        .bind(r.total_tokens as i64)
        .bind(r.latency_ms as i64)
        .bind(r.failure_category.as_ref().map(to_json_enum).transpose()?)
        .bind(r.created_at.to_rfc3339())
        .execute(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        Ok(())
    }

    pub async fn list_evaluation_results(
        &self,
        eval_run_id: Uuid,
    ) -> Result<Vec<EvaluationResult>> {
        let rows = sqlx::query(
            "SELECT * FROM evaluation_results WHERE evaluation_run_id = ? ORDER BY created_at ASC",
        )
        .bind(eval_run_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx_err)?;
        rows.iter()
            .map(|row| {
                Ok(EvaluationResult {
                    id: parse_uuid(row.get("id"))?,
                    evaluation_run_id: parse_uuid(row.get("evaluation_run_id"))?,
                    task_id: parse_uuid(row.get("task_id"))?,
                    model_revision_id: parse_uuid(row.get("model_revision_id"))?,
                    run_id: parse_uuid(row.get("run_id"))?,
                    repeat_index: row.get::<i64, _>("repeat_index") as usize,
                    succeeded: row.get::<i64, _>("succeeded") != 0,
                    invalid_tool_calls: row.get::<i64, _>("invalid_tool_calls") as usize,
                    invalid_arguments: row.get::<i64, _>("invalid_arguments") as usize,
                    error_recoveries: row.get::<i64, _>("error_recoveries") as usize,
                    premature_stop: row.get::<i64, _>("premature_stop") != 0,
                    total_calls: row.get::<i64, _>("total_calls") as usize,
                    total_tokens: row.get::<i64, _>("total_tokens") as u64,
                    latency_ms: row.get::<i64, _>("latency_ms") as u64,
                    failure_category: row
                        .get::<Option<String>, _>("failure_category")
                        .as_deref()
                        .map(from_json_enum)
                        .transpose()?,
                    created_at: parse_dt(row.get("created_at"))?,
                })
            })
            .collect()
    }
}

// ---- Row parsers & helpers ----

fn map_sqlx_err(e: sqlx::Error) -> ForkDpoError {
    ForkDpoError::Storage(e.to_string())
}

fn map_serde_err(e: serde_json::Error) -> ForkDpoError {
    ForkDpoError::Storage(format!("json error: {e}"))
}

fn to_json_enum<T: serde::Serialize>(val: &T) -> Result<String> {
    let s = serde_json::to_string(val).map_err(map_serde_err)?;
    Ok(s.trim_matches('"').to_string())
}

fn from_json_enum<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    let quoted = format!("\"{s}\"");
    serde_json::from_str(&quoted).map_err(map_serde_err)
}

fn parse_uuid(s: &str) -> Result<Uuid> {
    Uuid::parse_str(s).map_err(|e| ForkDpoError::Storage(format!("invalid uuid '{s}': {e}")))
}

fn parse_opt_uuid(s: Option<&str>) -> Result<Option<Uuid>> {
    s.map(parse_uuid).transpose()
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| ForkDpoError::Storage(format!("invalid datetime '{s}': {e}")))
}

fn parse_opt_dt(s: Option<&str>) -> Result<Option<DateTime<Utc>>> {
    s.map(parse_dt).transpose()
}

fn parse_json(s: &str) -> Result<Value> {
    serde_json::from_str(s).map_err(map_serde_err)
}

fn parse_project_row(row: &sqlx::sqlite::SqliteRow) -> Result<Project> {
    Ok(Project {
        id: parse_uuid(row.get("id"))?,
        name: row.get("name"),
        description: row.get("description"),
        replay_capability: from_json_enum(row.get("replay_capability"))?,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_model_row(row: &sqlx::sqlite::SqliteRow) -> Result<Model> {
    Ok(Model {
        id: parse_uuid(row.get("id"))?,
        name: row.get("name"),
        hf_repo_id: row.get("hf_repo_id"),
        architecture: row.get("architecture"),
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_model_revision_row(row: &sqlx::sqlite::SqliteRow) -> Result<ModelRevision> {
    Ok(ModelRevision {
        id: parse_uuid(row.get("id"))?,
        model_id: parse_uuid(row.get("model_id"))?,
        revision: row.get("revision"),
        tokenizer_revision: row.get("tokenizer_revision"),
        adapter_artifact_id: parse_opt_uuid(row.get("adapter_artifact_id"))?,
        parent_revision_id: parse_opt_uuid(row.get("parent_revision_id"))?,
        is_base: row.get::<i64, _>("is_base") != 0,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_task_row(row: &sqlx::sqlite::SqliteRow) -> Result<Task> {
    let gt: Option<String> = row.get("ground_truth_first_action");
    Ok(Task {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        environment_id: parse_uuid(row.get("environment_id"))?,
        name: row.get("name"),
        instruction: row.get("instruction"),
        split: from_json_enum(row.get("split"))?,
        initial_state_spec: parse_json(row.get("initial_state_spec"))?,
        constraints: serde_json::from_str(row.get("constraints_json")).map_err(map_serde_err)?,
        expected_outcome: parse_json(row.get("expected_outcome"))?,
        ground_truth_first_action: gt
            .as_deref()
            .map(|s| serde_json::from_str(s).map_err(map_serde_err))
            .transpose()?,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_run_row(row: &sqlx::sqlite::SqliteRow) -> Result<Run> {
    Ok(Run {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        task_id: parse_opt_uuid(row.get("task_id"))?,
        policy_id: parse_opt_uuid(row.get("policy_id"))?,
        model_revision_id: parse_opt_uuid(row.get("model_revision_id"))?,
        environment_revision_id: parse_opt_uuid(row.get("environment_revision_id"))?,
        replay_capability: from_json_enum(row.get("replay_capability"))?,
        status: from_json_enum(row.get("status"))?,
        failure_category: row
            .get::<Option<String>, _>("failure_category")
            .as_deref()
            .map(from_json_enum)
            .transpose()?,
        total_tokens: row.get::<i64, _>("total_tokens") as u64,
        latency_ms: row.get::<i64, _>("latency_ms") as u64,
        metadata: parse_json(row.get("metadata_json"))?,
        started_at: parse_dt(row.get("started_at"))?,
        finished_at: parse_opt_dt(row.get("finished_at"))?,
    })
}

fn parse_event_row(row: &sqlx::sqlite::SqliteRow) -> Result<Event> {
    Ok(Event {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        run_id: parse_uuid(row.get("run_id"))?,
        task_id: parse_opt_uuid(row.get("task_id"))?,
        policy_id: parse_opt_uuid(row.get("policy_id"))?,
        model_revision_id: parse_opt_uuid(row.get("model_revision_id"))?,
        environment_revision_id: parse_opt_uuid(row.get("environment_revision_id"))?,
        turn_index: row.get("turn_index"),
        event_type: from_json_enum(row.get("event_type"))?,
        payload: parse_json(row.get("payload_json"))?,
        state_hash: row.get("state_hash"),
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_artifact_row(row: &sqlx::sqlite::SqliteRow) -> Result<Artifact> {
    Ok(Artifact {
        id: parse_uuid(row.get("id"))?,
        artifact_type: from_json_enum(row.get("artifact_type"))?,
        content_hash: row.get("content_hash"),
        relative_path: row.get("relative_path"),
        size_bytes: row.get::<i64, _>("size_bytes") as u64,
        source_config: parse_json(row.get("source_config"))?,
        parent_artifact_id: parse_opt_uuid(row.get("parent_artifact_id"))?,
        validated: row.get::<i64, _>("validated") != 0,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_fork_row(row: &sqlx::sqlite::SqliteRow) -> Result<Fork> {
    Ok(Fork {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        task_id: parse_uuid(row.get("task_id"))?,
        source_run_id: parse_uuid(row.get("source_run_id"))?,
        comparison_run_id: parse_opt_uuid(row.get("comparison_run_id"))?,
        snapshot_id: parse_uuid(row.get("snapshot_id"))?,
        turn_index: row.get("turn_index"),
        reason: row.get("reason"),
        verified_divergence: row.get::<i64, _>("verified_divergence") != 0,
        shared_prompt_json: parse_json(row.get("shared_prompt_json"))?,
        tool_schemas_json: parse_json(row.get("tool_schemas_json"))?,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_preference_pair_row(row: &sqlx::sqlite::SqliteRow) -> Result<PreferencePair> {
    Ok(PreferencePair {
        id: parse_uuid(row.get("id"))?,
        dataset_id: parse_opt_uuid(row.get("dataset_id"))?,
        task_id: parse_uuid(row.get("task_id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        run_id: parse_uuid(row.get("run_id"))?,
        policy_id: parse_uuid(row.get("policy_id"))?,
        model_revision_id: parse_uuid(row.get("model_revision_id"))?,
        environment_revision_id: parse_uuid(row.get("environment_revision_id"))?,
        fork_id: parse_uuid(row.get("fork_id"))?,
        snapshot_id: parse_uuid(row.get("snapshot_id"))?,
        shared_prompt: parse_json(row.get("shared_prompt_json"))?,
        tool_schemas: parse_json(row.get("tool_schemas_json"))?,
        chosen_action: parse_json(row.get("chosen_action_json"))?,
        rejected_action: parse_json(row.get("rejected_action_json"))?,
        chosen_value: row.get("chosen_value"),
        rejected_value: row.get("rejected_value"),
        chosen_counts: serde_json::from_str(row.get("chosen_counts_json"))
            .map_err(map_serde_err)?,
        rejected_counts: serde_json::from_str(row.get("rejected_counts_json"))
            .map_err(map_serde_err)?,
        confidence: serde_json::from_str(row.get("confidence_json")).map_err(map_serde_err)?,
        sampling_config: parse_json(row.get("sampling_config_json"))?,
        failure_category: row
            .get::<Option<String>, _>("failure_category")
            .as_deref()
            .map(from_json_enum)
            .transpose()?,
        chosen_provenance: from_json_enum(row.get("chosen_provenance"))?,
        rejected_provenance: from_json_enum(row.get("rejected_provenance"))?,
        chosen_char_len: row.get::<i64, _>("chosen_char_len") as usize,
        rejected_char_len: row.get::<i64, _>("rejected_char_len") as usize,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_dataset_row(row: &sqlx::sqlite::SqliteRow) -> Result<Dataset> {
    Ok(Dataset {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        name: row.get("name"),
        version: row.get("version"),
        pair_count: row.get::<i64, _>("pair_count") as usize,
        artifact_id: parse_opt_uuid(row.get("artifact_id"))?,
        stats_json: parse_json(row.get("stats_json"))?,
        created_at: parse_dt(row.get("created_at"))?,
    })
}

fn parse_training_job_row(row: &sqlx::sqlite::SqliteRow) -> Result<TrainingJob> {
    Ok(TrainingJob {
        id: parse_uuid(row.get("id"))?,
        project_id: parse_uuid(row.get("project_id"))?,
        dataset_id: parse_uuid(row.get("dataset_id"))?,
        base_model_revision_id: parse_uuid(row.get("base_model_revision_id"))?,
        output_model_revision_id: parse_opt_uuid(row.get("output_model_revision_id"))?,
        status: from_json_enum(row.get("status"))?,
        config_json: parse_json(row.get("config_json"))?,
        manifest_artifact_id: parse_opt_uuid(row.get("manifest_artifact_id"))?,
        adapter_artifact_id: parse_opt_uuid(row.get("adapter_artifact_id"))?,
        worker_pid: row.get("worker_pid"),
        heartbeat_at: parse_opt_dt(row.get("heartbeat_at"))?,
        error_message: row.get("error_message"),
        metrics_json: parse_json(row.get("metrics_json"))?,
        created_at: parse_dt(row.get("created_at"))?,
        started_at: parse_opt_dt(row.get("started_at"))?,
        finished_at: parse_opt_dt(row.get("finished_at"))?,
    })
}
