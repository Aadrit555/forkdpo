use thiserror::Error;

pub type Result<T> = std::result::Result<T, ForkDpoError>;

#[derive(Debug, Error)]
pub enum ForkDpoError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("state mismatch: {0}")]
    StateMismatch(String),

    #[error("replay ineligible: {0}")]
    ReplayIneligible(String),

    #[error("tool execution error: {0}")]
    ToolExecution(String),

    #[error("inference error: {0}")]
    Inference(String),

    #[error("storage error: {0}")]
    Storage(String),

    #[error("training error: {0}")]
    Training(String),

    #[error("artifact integrity error: {0}")]
    ArtifactIntegrity(String),

    #[error("security violation: {0}")]
    Security(String),

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("internal error: {0}")]
    Internal(String),
}
