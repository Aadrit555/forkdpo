pub mod kv_store;
pub mod ticketing;

use forkdpo_core::domain::{Task, ToolCall, ToolResult, ToolSchema};
use forkdpo_core::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskVerification {
    pub passed: bool,
    pub violated_constraints: Vec<String>,
    pub details: Value,
}

/// Environment contract for replay-capable stateful tool environments.
/// Every counterfactual branch operates against an isolated instance of this trait.
pub trait ReplayableEnvironment: Send + Sync {
    fn name(&self) -> &str;
    fn version(&self) -> &str;
    fn tool_schemas(&self) -> Vec<ToolSchema>;
    fn validate_action(&self, call: &ToolCall) -> Result<()>;
    fn execute_tool(&self, call: &ToolCall) -> Result<ToolResult>;
    fn state_hash(&self) -> Result<String>;
    fn read_state(&self) -> Result<Value>;
    fn verify_task(&self, task: &Task) -> Result<TaskVerification>;
    fn create_snapshot_file(&self, dest_path: &Path) -> Result<PathBuf>;
    fn db_path(&self) -> &Path;
}
