use chrono::Utc;
use forkdpo_core::contracts::{
    DpoHyperparams, LoraConfigSpec, TrainingManifest, TrainingProgressEvent,
    TrainingResultManifest, CONTRACT_VERSION,
};
use forkdpo_core::domain::{ArtifactType, JobStatus, TrainingJob};
use forkdpo_core::{ForkDpoConfig, ForkDpoError, Result};
use forkdpo_storage::{ArtifactStore, Repository};
use serde_json::json;
use std::path::{Path, PathBuf};
use tokio::process::Command;
use uuid::Uuid;

pub struct TrainerSupervisor {
    repo: Repository,
    artifacts: ArtifactStore,
    cfg: ForkDpoConfig,
}

impl TrainerSupervisor {
    pub fn new(repo: Repository, artifacts: ArtifactStore, cfg: ForkDpoConfig) -> Self {
        Self {
            repo,
            artifacts,
            cfg,
        }
    }

    pub fn resolve_python_bin(&self) -> PathBuf {
        Self::resolve_python_bin_static(&self.cfg)
    }

    pub fn resolve_python_bin_static(cfg: &ForkDpoConfig) -> PathBuf {
        if let Some(p) = &cfg.python_bin {
            if p.exists() {
                return p.clone();
            }
        }
        let local_win = PathBuf::from("python/trainer/.venv/Scripts/python.exe");
        if local_win.exists() {
            return local_win;
        }
        let local_unix = PathBuf::from("python/trainer/.venv/bin/python");
        if local_unix.exists() {
            return local_unix;
        }
        PathBuf::from("python")
    }

    /// Creates a persistent TrainingJob, writes the versioned TrainingManifest,
    /// launches and supervises the Python trainer worker, verifies the resulting
    /// LoRA adapter artifact, and registers the new ModelRevision.
    pub async fn run_dpo_job(
        &self,
        project_id: Uuid,
        dataset_id: Uuid,
        base_model_revision_id: Uuid,
        lora: LoraConfigSpec,
        dpo: DpoHyperparams,
        device_preference: &str,
    ) -> Result<TrainingJob> {
        let dataset = self.repo.get_dataset(dataset_id).await?;
        let ds_artifact_id = dataset.artifact_id.ok_or_else(|| {
            ForkDpoError::Validation("dataset has no exported JSONL artifact".into())
        })?;
        let ds_artifact = self.repo.get_artifact(ds_artifact_id).await?;
        if !self.artifacts.verify_artifact(&ds_artifact)? {
            return Err(ForkDpoError::ArtifactIntegrity(
                "dataset JSONL artifact failed BLAKE3 verification".into(),
            ));
        }
        let ds_path = self.artifacts.resolve_safe(&ds_artifact.relative_path)?;
        let base_rev = self.repo.get_model_revision(base_model_revision_id).await?;
        let model = self.repo.get_model(base_rev.model_id).await?;

        let job_id = Uuid::new_v4();
        let job_dir = self
            .cfg
            .data_dir
            .join("training_jobs")
            .join(job_id.to_string());
        let output_dir = job_dir.join("adapter");
        let checkpoint_dir = job_dir.join("checkpoints");
        let events_log_path = job_dir.join("events.jsonl");
        let result_manifest_path = job_dir.join("result_manifest.json");
        let manifest_path = job_dir.join("training_manifest.json");
        std::fs::create_dir_all(&job_dir)
            .map_err(|e| ForkDpoError::Storage(format!("create job dir: {e}")))?;

        let manifest = TrainingManifest {
            contract_version: CONTRACT_VERSION.to_string(),
            job_id,
            project_id,
            dataset_id,
            dataset_path: ds_path.to_string_lossy().to_string(),
            dataset_blake3: ds_artifact.content_hash.clone(),
            base_model_id: model.hf_repo_id.clone(),
            base_model_revision: base_rev.revision.clone(),
            tokenizer_revision: base_rev.tokenizer_revision.clone(),
            output_dir: output_dir.to_string_lossy().to_string(),
            checkpoint_dir: checkpoint_dir.to_string_lossy().to_string(),
            events_log_path: events_log_path.to_string_lossy().to_string(),
            result_manifest_path: result_manifest_path.to_string_lossy().to_string(),
            lora: lora.clone(),
            dpo: dpo.clone(),
            device_preference: device_preference.to_string(),
        };

        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| ForkDpoError::Internal(e.to_string()))?;
        std::fs::write(&manifest_path, &manifest_bytes)
            .map_err(|e| ForkDpoError::Storage(format!("write manifest: {e}")))?;
        let manifest_artifact = self.artifacts.write_bytes(
            ArtifactType::TrainingManifest,
            &manifest_bytes,
            "json",
            json!({"job_id": job_id}),
            Some(ds_artifact.id),
        )?;
        self.repo.insert_artifact(&manifest_artifact).await?;

        let job = TrainingJob {
            id: job_id,
            project_id,
            dataset_id,
            base_model_revision_id,
            output_model_revision_id: None,
            status: JobStatus::Queued,
            config_json: json!({"lora": lora, "dpo": dpo, "device": device_preference}),
            manifest_artifact_id: Some(manifest_artifact.id),
            adapter_artifact_id: None,
            worker_pid: None,
            heartbeat_at: None,
            error_message: None,
            metrics_json: json!({}),
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
        };
        self.repo.insert_training_job(&job).await?;

        let python_bin = self.resolve_python_bin();
        let trainer_dir = if Path::new("python/trainer").exists() {
            PathBuf::from("python/trainer")
        } else {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/trainer")
        };
        let mut child = Command::new(&python_bin)
            .arg("-m")
            .arg("forkdpo_trainer.worker")
            .arg("--manifest")
            .arg(&manifest_path)
            .env("PYTHONPATH", trainer_dir.to_string_lossy().as_ref())
            .spawn()
            .map_err(|e| {
                ForkDpoError::Training(format!(
                    "failed to spawn python trainer ({}): {e}",
                    python_bin.display()
                ))
            })?;

        let pid = child.id().unwrap_or(0) as i64;
        self.repo.claim_training_job(job_id, pid).await?;

        // Poll heartbeat while worker runs
        let mut last_event_line = 0usize;
        let status = loop {
            if let Some(exit) = child
                .try_wait()
                .map_err(|e| ForkDpoError::Training(format!("wait worker: {e}")))?
            {
                break exit;
            }
            self.repo.heartbeat_training_job(job_id).await?;
            last_event_line = self
                .ingest_new_events(job_id, &events_log_path, last_event_line)
                .await?;
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        };

        let _ = self
            .ingest_new_events(job_id, &events_log_path, last_event_line)
            .await;

        if !status.success() {
            let err_msg = read_result_error(&result_manifest_path)
                .unwrap_or_else(|| format!("trainer exited with status {status}"));
            self.repo.fail_training_job(job_id, &err_msg).await?;
            return Err(ForkDpoError::Training(err_msg));
        }

        let res_bytes = std::fs::read_to_string(&result_manifest_path).map_err(|e| {
            ForkDpoError::Training(format!("missing training result manifest: {e}"))
        })?;
        let res_manifest: TrainingResultManifest = serde_json::from_str(&res_bytes)
            .map_err(|e| ForkDpoError::Training(format!("parse result manifest: {e}")))?;

        if !res_manifest.success {
            let msg = res_manifest
                .error_message
                .unwrap_or_else(|| "training failed".into());
            self.repo.fail_training_job(job_id, &msg).await?;
            return Err(ForkDpoError::Training(msg));
        }

        // Verify adapter directory & register artifact
        let adapter_artifact = self.artifacts.register_directory(
            ArtifactType::LoraAdapter,
            Path::new(&res_manifest.adapter_dir),
            json!({
                "job_id": job_id,
                "base_model_id": res_manifest.base_model_id,
                "adapter_config_hash": res_manifest.adapter_config_hash,
                "adapter_weights_hash": res_manifest.adapter_weights_hash,
            }),
            Some(manifest_artifact.id),
        )?;
        self.repo.insert_artifact(&adapter_artifact).await?;

        let new_rev = self
            .repo
            .create_model_revision(
                model.id,
                &format!("dpo-{}", &job_id.to_string()[..8]),
                &base_rev.tokenizer_revision,
                Some(adapter_artifact.id),
                Some(base_rev.id),
                false,
            )
            .await?;

        let metrics_json = json!({
            "total_steps": res_manifest.total_steps,
            "final_train_loss": res_manifest.final_train_loss,
            "final_val_loss": res_manifest.final_val_loss,
            "final_reward_margin": res_manifest.final_reward_margin,
            "train_examples": res_manifest.train_examples,
            "val_examples": res_manifest.val_examples,
            "device_used": res_manifest.device_used,
        });

        self.repo
            .complete_training_job(job_id, new_rev.id, adapter_artifact.id, &metrics_json)
            .await?;

        self.repo.get_training_job(job_id).await
    }

    async fn ingest_new_events(
        &self,
        job_id: Uuid,
        events_path: &Path,
        already_read: usize,
    ) -> Result<usize> {
        if !events_path.exists() {
            return Ok(already_read);
        }
        let content = std::fs::read_to_string(events_path)
            .map_err(|e| ForkDpoError::Storage(format!("read events log: {e}")))?;
        let lines: Vec<&str> = content.lines().collect();
        for line in lines.iter().skip(already_read) {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<TrainingProgressEvent>(line) {
                let payload = serde_json::to_value(&ev).unwrap_or_else(|_| json!({}));
                self.repo
                    .append_training_event(job_id, ev.step, &ev.event_type, &payload)
                    .await?;
            }
        }
        Ok(lines.len())
    }
}

fn read_result_error(path: &Path) -> Option<String> {
    let txt = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&txt).ok()?;
    val.get("error_message")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
}
