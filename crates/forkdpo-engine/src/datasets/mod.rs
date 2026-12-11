use chrono::Utc;
use forkdpo_core::contracts::{PreferenceDatasetRow, CONTRACT_VERSION};
use forkdpo_core::domain::{canonicalize_json, ArtifactType, Dataset, PreferencePair};
use forkdpo_core::{ForkDpoError, Result};
use forkdpo_storage::{ArtifactStore, Repository};
use serde_json::{json, Value};
use std::collections::HashSet;
use uuid::Uuid;

pub struct DatasetEngine {
    repo: Repository,
    artifacts: ArtifactStore,
}

impl DatasetEngine {
    pub fn new(repo: Repository, artifacts: ArtifactStore) -> Self {
        Self { repo, artifacts }
    }

    /// Validates, deduplicates, computes length-bias stats, exports JSONL artifact, and persists Dataset.
    pub async fn build_and_export_dataset(
        &self,
        project_id: Uuid,
        name: &str,
        version: &str,
        pairs: Vec<PreferencePair>,
    ) -> Result<Dataset> {
        let dataset_id = Uuid::new_v4();
        let mut valid_pairs = Vec::new();
        let mut rejected_reasons = Vec::new();
        let mut seen_keys = HashSet::new();

        for mut p in pairs {
            if let Err(reason) = validate_pair(&p) {
                rejected_reasons.push(json!({"pair_id": p.id, "reason": reason}));
                continue;
            }
            let dedup_key = format!(
                "{}:{}:{}",
                p.snapshot_id,
                canonicalize_json(&p.chosen_action),
                canonicalize_json(&p.rejected_action)
            );
            if !seen_keys.insert(dedup_key) {
                rejected_reasons.push(json!({"pair_id": p.id, "reason": "duplicate"}));
                continue;
            }
            p.dataset_id = Some(dataset_id);
            valid_pairs.push(p);
        }

        if valid_pairs.is_empty() {
            return Err(ForkDpoError::Validation(
                "no valid preference pairs remained after filtering".into(),
            ));
        }

        let mut jsonl = String::new();
        let mut total_chosen_len = 0usize;
        let mut total_rejected_len = 0usize;
        let mut chosen_longer_count = 0usize;

        for p in &valid_pairs {
            total_chosen_len += p.chosen_char_len;
            total_rejected_len += p.rejected_char_len;
            if p.chosen_char_len > p.rejected_char_len {
                chosen_longer_count += 1;
            }
            let mr = self.repo.get_model_revision(p.model_revision_id).await?;
            let messages = p.shared_prompt.as_array().cloned().unwrap_or_default();
            let tools = p.tool_schemas.as_array().cloned().unwrap_or_default();
            let row = PreferenceDatasetRow {
                contract_version: CONTRACT_VERSION.to_string(),
                pair_id: p.id,
                task_id: p.task_id,
                run_id: p.run_id,
                fork_id: p.fork_id,
                snapshot_id: p.snapshot_id,
                model_revision: mr.revision,
                messages,
                tools,
                chosen_assistant_message: p.chosen_action.clone(),
                rejected_assistant_message: p.rejected_action.clone(),
                chosen_value: p.chosen_value,
                rejected_value: p.rejected_value,
                confidence: p.confidence.posterior_prob_chosen_gt_rejected,
                failure_category: p
                    .failure_category
                    .as_ref()
                    .map(|c| format!("{c:?}").to_lowercase()),
            };
            let line = serde_json::to_string(&row)
                .map_err(|e| ForkDpoError::Internal(format!("serialize row: {e}")))?;
            jsonl.push_str(&line);
            jsonl.push('\n');
        }

        let n = valid_pairs.len();
        let avg_chosen_len = total_chosen_len as f64 / n as f64;
        let avg_rejected_len = total_rejected_len as f64 / n as f64;
        let length_bias_ratio = chosen_longer_count as f64 / n as f64;

        let stats = json!({
            "pair_count": n,
            "filtered_out_count": rejected_reasons.len(),
            "avg_chosen_char_len": avg_chosen_len,
            "avg_rejected_char_len": avg_rejected_len,
            "chosen_longer_fraction": length_bias_ratio,
            "length_bias_warning": length_bias_ratio > 0.75 || length_bias_ratio < 0.25,
        });

        let artifact = self.artifacts.write_bytes(
            ArtifactType::PreferenceDatasetJsonl,
            jsonl.as_bytes(),
            "jsonl",
            json!({"dataset_id": dataset_id, "name": name, "version": version}),
            None,
        )?;
        self.repo.insert_artifact(&artifact).await?;

        let dataset = Dataset {
            id: dataset_id,
            project_id,
            name: name.to_string(),
            version: version.to_string(),
            pair_count: n,
            artifact_id: Some(artifact.id),
            stats_json: stats,
            created_at: Utc::now(),
        };
        self.repo.insert_dataset(&dataset).await?;

        for p in &valid_pairs {
            self.repo.insert_preference_pair(p).await?;
        }

        Ok(dataset)
    }
}

pub fn validate_pair(pair: &PreferencePair) -> std::result::Result<(), &'static str> {
    if canonicalize_json(&pair.chosen_action) == canonicalize_json(&pair.rejected_action) {
        return Err("identical chosen and rejected actions");
    }
    if pair.chosen_value <= pair.rejected_value {
        return Err("chosen_value must exceed rejected_value");
    }
    if !pair.confidence.min_samples_met {
        return Err("insufficient outcome evidence");
    }
    if pair
        .shared_prompt
        .as_array()
        .map(|a| a.is_empty())
        .unwrap_or(true)
    {
        return Err("empty shared_prompt");
    }
    if !has_supported_assistant_format(&pair.chosen_action)
        || !has_supported_assistant_format(&pair.rejected_action)
    {
        return Err("unsupported assistant action format");
    }
    Ok(())
}

fn has_supported_assistant_format(action: &Value) -> bool {
    action.get("role").and_then(|v| v.as_str()) == Some("assistant")
        && (action.get("tool_calls").is_some() || action.get("content").is_some())
}
