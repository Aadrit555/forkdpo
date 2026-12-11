use crate::environments::kv_store::{KvStoreEnvironment, KV_ENV_NAME};
use crate::environments::ticketing::{TicketingEnvironment, TICKETING_ENV_NAME};
use crate::environments::ReplayableEnvironment;
use chrono::Utc;
use forkdpo_core::domain::{ArtifactType, Branch, BranchStatus, Snapshot};
use forkdpo_core::{ForkDpoError, Result};
use forkdpo_storage::{ArtifactStore, Repository};
use serde_json::{json, Value};
use std::path::PathBuf;
use uuid::Uuid;

#[derive(Clone)]
pub struct SnapshotManager {
    repo: Repository,
    artifacts: ArtifactStore,
    branches_dir: PathBuf,
}

impl SnapshotManager {
    pub fn new(repo: Repository, artifacts: ArtifactStore, branches_dir: PathBuf) -> Self {
        Self {
            repo,
            artifacts,
            branches_dir,
        }
    }

    /// Creates a consistent snapshot of the environment, hashes its canonical state,
    /// stores the backup file in the content-addressed artifact store, and persists the Snapshot record.
    pub async fn capture_snapshot(
        &self,
        env: &dyn ReplayableEnvironment,
        environment_id: Uuid,
        task_id: Option<Uuid>,
        run_id: Option<Uuid>,
        turn_index: i64,
        context_json: Value,
    ) -> Result<Snapshot> {
        let state_hash = env.state_hash()?;
        let tmp_dir = tempfile::tempdir()
            .map_err(|e| ForkDpoError::Storage(format!("create snapshot temp dir: {e}")))?;
        let tmp_file = tmp_dir.path().join("snapshot.db");
        env.create_snapshot_file(&tmp_file)?;

        let bytes = std::fs::read(&tmp_file)
            .map_err(|e| ForkDpoError::Storage(format!("read snapshot bytes: {e}")))?;
        let artifact = self.artifacts.write_bytes(
            ArtifactType::SnapshotDb,
            &bytes,
            "db",
            json!({
                "environment": env.name(),
                "version": env.version(),
                "state_hash": state_hash,
                "turn_index": turn_index
            }),
            None,
        )?;
        self.repo.insert_artifact(&artifact).await?;

        let snapshot = Snapshot {
            id: Uuid::new_v4(),
            environment_id,
            environment_version: env.version().to_string(),
            task_id,
            run_id,
            turn_index,
            content_hash: state_hash,
            artifact_id: artifact.id,
            context_json,
            created_at: Utc::now(),
        };
        self.repo.insert_snapshot(&snapshot).await?;
        Ok(snapshot)
    }

    /// Restores an isolated working branch from an immutable snapshot and verifies state hash equivalence.
    pub async fn spawn_branch(
        &self,
        snapshot: &Snapshot,
        env_name: &str,
        fork_id: Option<Uuid>,
        candidate_id: Option<Uuid>,
    ) -> Result<(Branch, Box<dyn ReplayableEnvironment>)> {
        let artifact = self.repo.get_artifact(snapshot.artifact_id).await?;
        if !self.artifacts.verify_artifact(&artifact)? {
            return Err(ForkDpoError::ArtifactIntegrity(format!(
                "corrupted snapshot artifact {} for snapshot {}",
                artifact.id, snapshot.id
            )));
        }

        let snapshot_path = self.artifacts.resolve_safe(&artifact.relative_path)?;
        let branch_id = Uuid::new_v4();
        let branch_dir = self.branches_dir.join(branch_id.to_string());
        std::fs::create_dir_all(&branch_dir)
            .map_err(|e| ForkDpoError::Storage(format!("create branch dir: {e}")))?;
        let branch_db = branch_dir.join("env.db");

        let restored: Box<dyn ReplayableEnvironment> = match env_name {
            TICKETING_ENV_NAME => Box::new(TicketingEnvironment::restore_from_snapshot(
                &snapshot_path,
                &branch_db,
            )?),
            KV_ENV_NAME => Box::new(KvStoreEnvironment::restore_from_snapshot(
                &snapshot_path,
                &branch_db,
            )?),
            other => {
                return Err(ForkDpoError::ReplayIneligible(format!(
                    "environment '{other}' has no replay-capable restore implementation"
                )));
            }
        };

        let restored_hash = restored.state_hash()?;
        if restored_hash != snapshot.content_hash {
            return Err(ForkDpoError::StateMismatch(format!(
                "restored state hash {} != snapshot hash {}",
                restored_hash, snapshot.content_hash
            )));
        }

        let branch = Branch {
            id: branch_id,
            snapshot_id: snapshot.id,
            fork_id,
            candidate_id,
            initial_state_hash: restored_hash,
            final_state_hash: None,
            status: BranchStatus::Running,
            working_path: branch_dir.to_string_lossy().to_string(),
            created_at: Utc::now(),
            finished_at: None,
        };
        self.repo.insert_branch(&branch).await?;
        Ok((branch, restored))
    }

    pub async fn finish_branch(
        &self,
        branch: &Branch,
        status: BranchStatus,
        final_state_hash: Option<&str>,
        retain: bool,
    ) -> Result<()> {
        let final_status = if !retain && status == BranchStatus::Completed {
            let dir = PathBuf::from(&branch.working_path);
            if dir.exists() {
                let _ = std::fs::remove_dir_all(&dir);
            }
            BranchStatus::Cleaned
        } else {
            status
        };
        self.repo
            .update_branch_status(branch.id, final_status, final_state_hash)
            .await
    }
}
