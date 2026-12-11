use forkdpo_core::domain::{EventType, ReplayCapability, RunStatus};
use forkdpo_core::redaction::{redact_json, redact_string};
use forkdpo_core::{ForkDpoError, Result};
use reqwest::Client;
use serde_json::{json, Value};
use std::time::Duration;
use uuid::Uuid;

#[derive(Clone)]
pub struct ForkDpoClient {
    endpoint: String,
    project: String,
    http: Client,
    redaction_keys: Vec<String>,
    project_id: Option<Uuid>,
}

impl ForkDpoClient {
    pub fn new(endpoint: impl Into<String>, project: impl Into<String>) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| ForkDpoError::Internal(format!("build reqwest client: {e}")))?;
        Ok(Self {
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            project: project.into(),
            http,
            redaction_keys: forkdpo_core::config::default_redaction_keys(),
            project_id: None,
        })
    }

    pub async fn ensure_project(&mut self, replay_capability: ReplayCapability) -> Result<Uuid> {
        if let Some(pid) = self.project_id {
            return Ok(pid);
        }
        let resp: Value = self
            .post(
                "/api/v1/projects",
                &json!({
                    "name": self.project,
                    "replay_capability": replay_capability
                }),
            )
            .await?;
        let pid_str = resp["id"]
            .as_str()
            .ok_or_else(|| ForkDpoError::Internal("missing project id in response".into()))?;
        let pid = Uuid::parse_str(pid_str)
            .map_err(|e| ForkDpoError::Internal(format!("invalid project uuid: {e}")))?;
        self.project_id = Some(pid);
        Ok(pid)
    }

    pub async fn start_trace(
        &mut self,
        task_name: &str,
        replay_capability: ReplayCapability,
        metadata: Value,
    ) -> Result<TraceHandle> {
        let pid = self.ensure_project(replay_capability).await?;
        let redacted_meta = redact_json(&metadata, &self.redaction_keys);
        let resp: Value = self
            .post(
                "/api/v1/runs",
                &json!({
                    "project_id": pid,
                    "project_name": self.project,
                    "task_name": task_name,
                    "replay_capability": replay_capability,
                    "metadata": redacted_meta
                }),
            )
            .await?;
        let run_id_str = resp["id"]
            .as_str()
            .ok_or_else(|| ForkDpoError::Internal("missing run id".into()))?;
        let run_id = Uuid::parse_str(run_id_str)
            .map_err(|e| ForkDpoError::Internal(format!("invalid run uuid: {e}")))?;
        Ok(TraceHandle {
            client: self.clone(),
            run_id,
            turn_index: 0,
        })
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.endpoint, path);
        let resp = self
            .http
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| ForkDpoError::Internal(format!("POST {url}: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(ForkDpoError::Internal(format!(
                "POST {url} returned {status}: {text}"
            )));
        }
        resp.json::<Value>()
            .await
            .map_err(|e| ForkDpoError::Internal(format!("parse json from {url}: {e}")))
    }
}

pub struct TraceHandle {
    client: ForkDpoClient,
    run_id: Uuid,
    turn_index: i64,
}

impl TraceHandle {
    pub fn run_id(&self) -> Uuid {
        self.run_id
    }

    pub async fn user_message(&mut self, content: &str) -> Result<()> {
        self.emit(
            EventType::UserMessage,
            json!({"content": redact_string(content)}),
            None,
        )
        .await
    }

    pub async fn tool_call(&mut self, name: &str, arguments: Value) -> Result<()> {
        self.emit(
            EventType::ToolCall,
            json!({
                "id": format!("call_{}", self.turn_index),
                "name": name,
                "arguments": redact_json(&arguments, &self.client.redaction_keys)
            }),
            None,
        )
        .await
    }

    pub async fn tool_result(
        &mut self,
        tool_name: &str,
        output: Value,
        success: bool,
        state_hash: Option<&str>,
    ) -> Result<()> {
        self.emit(
            EventType::ToolResult,
            json!({
                "tool_name": tool_name,
                "success": success,
                "output": redact_json(&output, &self.client.redaction_keys)
            }),
            state_hash,
        )
        .await?;
        self.turn_index += 1;
        Ok(())
    }

    pub async fn finish(
        &self,
        status: RunStatus,
        total_tokens: u64,
        latency_ms: u64,
    ) -> Result<()> {
        self.client
            .post(
                &format!("/api/v1/runs/{}/finish", self.run_id),
                &json!({
                    "status": status,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms
                }),
            )
            .await?;
        Ok(())
    }

    async fn emit(
        &self,
        event_type: EventType,
        payload: Value,
        state_hash: Option<&str>,
    ) -> Result<()> {
        self.client
            .post(
                &format!("/api/v1/runs/{}/events", self.run_id),
                &json!({
                    "turn_index": self.turn_index,
                    "event_type": event_type,
                    "payload": payload,
                    "state_hash": state_hash
                }),
            )
            .await?;
        Ok(())
    }
}
