use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkDpoConfig {
    pub data_dir: PathBuf,
    pub db_path: PathBuf,
    pub artifacts_dir: PathBuf,
    pub branches_dir: PathBuf,
    pub bind_addr: String,
    pub default_model: String,
    pub default_model_revision: String,
    pub python_bin: Option<PathBuf>,
    pub max_turns: usize,
    pub execution_timeout_secs: u64,
    pub retain_branches: bool,
    pub redaction_keys: Vec<String>,
}

impl Default for ForkDpoConfig {
    fn default() -> Self {
        let data_dir = PathBuf::from("./data");
        Self {
            db_path: data_dir.join("forkdpo.db"),
            artifacts_dir: data_dir.join("artifacts"),
            branches_dir: data_dir.join("branches"),
            data_dir,
            bind_addr: "127.0.0.1:8787".to_string(),
            default_model: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
            default_model_revision: "main".to_string(),
            python_bin: None,
            max_turns: 10,
            execution_timeout_secs: 60,
            retain_branches: false,
            redaction_keys: default_redaction_keys(),
        }
    }
}

impl ForkDpoConfig {
    pub fn from_data_dir(data_dir: impl AsRef<Path>) -> Self {
        let data_dir = data_dir.as_ref().to_path_buf();
        Self {
            db_path: data_dir.join("forkdpo.db"),
            artifacts_dir: data_dir.join("artifacts"),
            branches_dir: data_dir.join("branches"),
            data_dir,
            ..Default::default()
        }
    }

    pub fn from_env() -> Self {
        let mut cfg = match std::env::var("FORKDPO_DATA_DIR") {
            Ok(dir) => Self::from_data_dir(dir),
            Err(_) => Self::default(),
        };
        if let Ok(db) = std::env::var("FORKDPO_DB_PATH") {
            cfg.db_path = PathBuf::from(db);
        }
        if let Ok(art) = std::env::var("FORKDPO_ARTIFACTS_DIR") {
            cfg.artifacts_dir = PathBuf::from(art);
        }
        if let Ok(addr) = std::env::var("FORKDPO_BIND_ADDR") {
            cfg.bind_addr = addr;
        }
        if let Ok(model) = std::env::var("FORKDPO_DEFAULT_MODEL") {
            cfg.default_model = model;
        }
        if let Ok(rev) = std::env::var("FORKDPO_DEFAULT_MODEL_REVISION") {
            cfg.default_model_revision = rev;
        }
        if let Ok(py) = std::env::var("FORKDPO_PYTHON_BIN") {
            cfg.python_bin = Some(PathBuf::from(py));
        }
        cfg
    }
}

pub fn default_redaction_keys() -> Vec<String> {
    vec![
        "api_key".into(),
        "apikey".into(),
        "authorization".into(),
        "bearer".into(),
        "password".into(),
        "secret".into(),
        "token".into(),
        "access_token".into(),
        "refresh_token".into(),
        "private_key".into(),
        "credential".into(),
    ]
}
