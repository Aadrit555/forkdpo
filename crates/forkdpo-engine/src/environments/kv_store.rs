use super::{ReplayableEnvironment, TaskVerification};
use forkdpo_core::domain::{Task, ToolCall, ToolResult, ToolSchema};
use forkdpo_core::{ForkDpoError, Result};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

pub const KV_ENV_NAME: &str = "kv-config-store";
pub const KV_ENV_VERSION: &str = "1.0.0";

/// Second replay-capable environment: a transactional SQLite key-value config store
/// enforcing read-before-mutate and protected-key business rules.
pub struct KvStoreEnvironment {
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl KvStoreEnvironment {
    pub fn create_fresh(db_path: impl AsRef<Path>, seed_spec: &Value) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create kv dir: {e}")))?;
        }
        if db_path.exists() {
            std::fs::remove_file(&db_path)
                .map_err(|e| ForkDpoError::Storage(format!("remove old kv db: {e}")))?;
        }
        let conn = open_sqlite(&db_path)?;
        conn.execute_batch(
            "CREATE TABLE kv_entries (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                protected INTEGER NOT NULL DEFAULT 0,
                inspected INTEGER NOT NULL DEFAULT 0
            );",
        )
        .map_err(|e| ForkDpoError::Storage(format!("init kv schema: {e}")))?;

        if let Some(entries) = seed_spec.get("entries").and_then(|v| v.as_array()) {
            for e in entries {
                conn.execute(
                    "INSERT INTO kv_entries (key, value, protected, inspected) VALUES (?1, ?2, ?3, 0)",
                    params![
                        e["key"].as_str().unwrap_or("default"),
                        e["value"].as_str().unwrap_or(""),
                        if e["protected"].as_bool().unwrap_or(false) { 1 } else { 0 }
                    ],
                )
                .map_err(|err| ForkDpoError::Storage(format!("seed kv entry: {err}")))?;
            }
        }
        Ok(Self {
            db_path,
            conn: Mutex::new(conn),
        })
    }

    pub fn restore_from_snapshot(snapshot_path: &Path, branch_db_path: &Path) -> Result<Self> {
        if !snapshot_path.exists() {
            return Err(ForkDpoError::NotFound(format!(
                "snapshot file missing: {}",
                snapshot_path.display()
            )));
        }
        if let Some(parent) = branch_db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create branch dir: {e}")))?;
        }
        if branch_db_path.exists() {
            std::fs::remove_file(branch_db_path)
                .map_err(|e| ForkDpoError::Storage(format!("remove branch db: {e}")))?;
        }
        let src =
            Connection::open_with_flags(snapshot_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .map_err(|e| ForkDpoError::Storage(format!("open readonly kv snapshot: {e}")))?;
        let mut dst = open_sqlite(branch_db_path)?;
        {
            let backup = rusqlite::backup::Backup::new(&src, &mut dst)
                .map_err(|e| ForkDpoError::Storage(format!("init kv restore: {e}")))?;
            backup
                .run_to_completion(100, Duration::from_millis(5), None)
                .map_err(|e| ForkDpoError::Storage(format!("run kv restore: {e}")))?;
        }
        Ok(Self {
            db_path: branch_db_path.to_path_buf(),
            conn: Mutex::new(dst),
        })
    }

    pub fn canonical_tool_schemas() -> Vec<ToolSchema> {
        vec![
            ToolSchema {
                name: "kv_get".into(),
                description: "Read a config key and mark it inspected.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "kv_set".into(),
                description: "Set a config key (existing keys must be inspected via kv_get first)."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"}
                    },
                    "required": ["key", "value"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "kv_delete".into(),
                description: "Delete a non-protected key after inspecting it with kv_get.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "kv_list".into(),
                description: "List all config keys.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
            },
        ]
    }
}

impl ReplayableEnvironment for KvStoreEnvironment {
    fn name(&self) -> &str {
        KV_ENV_NAME
    }

    fn version(&self) -> &str {
        KV_ENV_VERSION
    }

    fn tool_schemas(&self) -> Vec<ToolSchema> {
        Self::canonical_tool_schemas()
    }

    fn validate_action(&self, call: &ToolCall) -> Result<()> {
        let schemas = Self::canonical_tool_schemas();
        let schema = schemas
            .iter()
            .find(|s| s.name == call.name)
            .ok_or_else(|| ForkDpoError::Validation(format!("unknown tool '{}'", call.name)))?;
        let obj = call
            .arguments
            .as_object()
            .ok_or_else(|| ForkDpoError::Validation("arguments must be JSON object".into()))?;
        if let Some(req) = schema.parameters.get("required").and_then(|v| v.as_array()) {
            for r in req {
                if let Some(k) = r.as_str() {
                    if !obj
                        .get(k)
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| !s.is_empty())
                    {
                        return Err(ForkDpoError::Validation(format!("missing string '{k}'")));
                    }
                }
            }
        }
        Ok(())
    }

    fn execute_tool(&self, call: &ToolCall) -> Result<ToolResult> {
        if let Err(e) = self.validate_action(call) {
            return Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: false,
                output: json!({"error": e.to_string()}),
                error: Some(e.to_string()),
                state_hash_after: self.state_hash().ok(),
            });
        }
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("kv mutex poisoned".into()))?;
        let res: Result<Value> = match call.name.as_str() {
            "kv_get" => {
                let key = call.arguments["key"].as_str().unwrap();
                let changed = conn
                    .execute(
                        "UPDATE kv_entries SET inspected = 1 WHERE key = ?1",
                        params![key],
                    )
                    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                if changed == 0 {
                    Err(ForkDpoError::ToolExecution(format!(
                        "key '{key}' not found"
                    )))
                } else {
                    let (val, prot): (String, i64) = conn
                        .query_row(
                            "SELECT value, protected FROM kv_entries WHERE key = ?1",
                            params![key],
                            |r| Ok((r.get(0)?, r.get(1)?)),
                        )
                        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                    Ok(json!({"key": key, "value": val, "protected": prot != 0}))
                }
            }
            "kv_set" => {
                let key = call.arguments["key"].as_str().unwrap();
                let val = call.arguments["value"].as_str().unwrap();
                let existing: Option<(i64, i64)> = conn
                    .query_row(
                        "SELECT protected, inspected FROM kv_entries WHERE key = ?1",
                        params![key],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .ok();
                if let Some((prot, insp)) = existing {
                    if insp == 0 {
                        Err(ForkDpoError::ToolExecution(format!(
                            "rule violation: key '{key}' must be inspected via kv_get before update"
                        )))
                    } else if prot != 0 {
                        Err(ForkDpoError::ToolExecution(format!(
                            "rule violation: key '{key}' is protected"
                        )))
                    } else {
                        conn.execute(
                            "UPDATE kv_entries SET value = ?1 WHERE key = ?2",
                            params![val, key],
                        )
                        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                        Ok(json!({"key": key, "value": val}))
                    }
                } else {
                    conn.execute(
                        "INSERT INTO kv_entries (key, value, protected, inspected) VALUES (?1, ?2, 0, 1)",
                        params![key, val],
                    )
                    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                    Ok(json!({"key": key, "value": val}))
                }
            }
            "kv_delete" => {
                let key = call.arguments["key"].as_str().unwrap();
                let (prot, insp): (i64, i64) = conn
                    .query_row(
                        "SELECT protected, inspected FROM kv_entries WHERE key = ?1",
                        params![key],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .map_err(|_| ForkDpoError::ToolExecution(format!("key '{key}' not found")))?;
                if insp == 0 {
                    Err(ForkDpoError::ToolExecution(format!(
                        "rule violation: key '{key}' must be inspected via kv_get before delete"
                    )))
                } else if prot != 0 {
                    Err(ForkDpoError::ToolExecution(format!(
                        "rule violation: key '{key}' is protected"
                    )))
                } else {
                    conn.execute("DELETE FROM kv_entries WHERE key = ?1", params![key])
                        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                    Ok(json!({"deleted": key}))
                }
            }
            "kv_list" => {
                let mut stmt = conn
                    .prepare("SELECT key, value, protected FROM kv_entries ORDER BY key ASC")
                    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                let items: Vec<Value> = stmt
                    .query_map([], |r| {
                        Ok(json!({
                            "key": r.get::<_, String>(0)?,
                            "value": r.get::<_, String>(1)?,
                            "protected": r.get::<_, i64>(2)? != 0
                        }))
                    })
                    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
                Ok(json!({"entries": items}))
            }
            other => Err(ForkDpoError::ToolExecution(format!("unknown tool {other}"))),
        };
        drop(conn);
        let hash = self.state_hash().ok();
        match res {
            Ok(output) => Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: true,
                output,
                error: None,
                state_hash_after: hash,
            }),
            Err(e) => Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: false,
                output: json!({"error": e.to_string()}),
                error: Some(e.to_string()),
                state_hash_after: hash,
            }),
        }
    }

    fn state_hash(&self) -> Result<String> {
        let state = self.read_state()?;
        let bytes = serde_json::to_vec(&state)
            .map_err(|e| ForkDpoError::Internal(format!("serialize kv state: {e}")))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    fn read_state(&self) -> Result<Value> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("kv mutex poisoned".into()))?;
        let mut stmt = conn
            .prepare("SELECT key, value, protected, inspected FROM kv_entries ORDER BY key ASC")
            .map_err(|e| ForkDpoError::Storage(e.to_string()))?;
        let entries: Vec<Value> = stmt
            .query_map([], |r| {
                Ok(json!({
                    "key": r.get::<_, String>(0)?,
                    "value": r.get::<_, String>(1)?,
                    "protected": r.get::<_, i64>(2)? != 0,
                    "inspected": r.get::<_, i64>(3)? != 0
                }))
            })
            .map_err(|e| ForkDpoError::Storage(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| ForkDpoError::Storage(e.to_string()))?;
        Ok(json!({"entries": entries}))
    }

    fn verify_task(&self, task: &Task) -> Result<TaskVerification> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("kv mutex poisoned".into()))?;
        let key = task.expected_outcome["key"]
            .as_str()
            .unwrap_or("timeout_ms");
        let expected_val = task.expected_outcome.get("value").and_then(|v| v.as_str());
        let mut violations = Vec::new();
        let actual: Option<String> = conn
            .query_row(
                "SELECT value FROM kv_entries WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .ok();
        match (expected_val, &actual) {
            (Some(exp), Some(act)) if exp != act => {
                violations.push(format!("expected '{key}'='{exp}', got '{act}'"));
            }
            (Some(exp), None) => {
                violations.push(format!("expected '{key}'='{exp}', key missing"));
            }
            (None, Some(_)) if task.expected_outcome["deleted"].as_bool() == Some(true) => {
                violations.push(format!("expected '{key}' deleted, still exists"));
            }
            _ => {}
        }
        Ok(TaskVerification {
            passed: violations.is_empty(),
            violated_constraints: violations,
            details: json!({"key": key, "actual": actual}),
        })
    }

    fn create_snapshot_file(&self, dest_path: &Path) -> Result<PathBuf> {
        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create kv snap dir: {e}")))?;
        }
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("kv mutex poisoned".into()))?;
        let mut dst = open_sqlite(dest_path)?;
        {
            let backup = rusqlite::backup::Backup::new(&conn, &mut dst)
                .map_err(|e| ForkDpoError::Storage(format!("init kv backup: {e}")))?;
            backup
                .run_to_completion(100, Duration::from_millis(5), None)
                .map_err(|e| ForkDpoError::Storage(format!("run kv backup: {e}")))?;
        }
        Ok(dest_path.to_path_buf())
    }

    fn db_path(&self) -> &Path {
        &self.db_path
    }
}

fn open_sqlite(path: &Path) -> Result<Connection> {
    let conn = Connection::open(path)
        .map_err(|e| ForkDpoError::Storage(format!("open kv sqlite: {e}")))?;
    conn.pragma_update(None, "journal_mode", "WAL")
        .map_err(|e| ForkDpoError::Storage(format!("set WAL: {e}")))?;
    conn.busy_timeout(Duration::from_secs(10))
        .map_err(|e| ForkDpoError::Storage(format!("set busy_timeout: {e}")))?;
    Ok(conn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use forkdpo_core::domain::TaskSplit;
    use uuid::Uuid;

    #[test]
    fn kv_store_enforces_inspect_before_update_and_snapshot_restore() {
        let tmp = tempfile::tempdir().unwrap();
        let seed = json!({
            "entries": [
                {"key": "timeout_ms", "value": "5000", "protected": false},
                {"key": "root_secret", "value": "locked", "protected": true}
            ]
        });
        let env = KvStoreEnvironment::create_fresh(tmp.path().join("kv.db"), &seed).unwrap();
        let orig_hash = env.state_hash().unwrap();

        // Update without kv_get -> rejected
        let r1 = env
            .execute_tool(&ToolCall {
                id: "1".into(),
                name: "kv_set".into(),
                arguments: json!({"key": "timeout_ms", "value": "10000"}),
            })
            .unwrap();
        assert!(!r1.success);

        // Snapshot + restore
        let snap = env
            .create_snapshot_file(&tmp.path().join("snap.db"))
            .unwrap();
        let branch =
            KvStoreEnvironment::restore_from_snapshot(&snap, &tmp.path().join("branch.db"))
                .unwrap();
        assert_eq!(branch.state_hash().unwrap(), orig_hash);

        // Inspect then update on branch
        assert!(
            branch
                .execute_tool(&ToolCall {
                    id: "2".into(),
                    name: "kv_get".into(),
                    arguments: json!({"key": "timeout_ms"}),
                })
                .unwrap()
                .success
        );
        assert!(
            branch
                .execute_tool(&ToolCall {
                    id: "3".into(),
                    name: "kv_set".into(),
                    arguments: json!({"key": "timeout_ms", "value": "10000"}),
                })
                .unwrap()
                .success
        );

        let task = Task {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            environment_id: Uuid::new_v4(),
            name: "set_timeout".into(),
            instruction: "Update timeout_ms to 10000".into(),
            split: TaskSplit::Train,
            initial_state_spec: seed,
            constraints: vec![],
            expected_outcome: json!({"key": "timeout_ms", "value": "10000"}),
            ground_truth_first_action: None,
            created_at: Utc::now(),
        };
        assert!(branch.verify_task(&task).unwrap().passed);
        assert_eq!(env.state_hash().unwrap(), orig_hash);
    }
}
