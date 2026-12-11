use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

pub const CONTRACT_VERSION: &str = "1.0.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraConfigSpec {
    pub r: usize,
    pub lora_alpha: usize,
    pub lora_dropout: f64,
    pub target_modules: Vec<String>,
    pub bias: String,
    pub task_type: String,
}

impl Default for LoraConfigSpec {
    fn default() -> Self {
        Self {
            r: 8,
            lora_alpha: 16,
            lora_dropout: 0.05,
            target_modules: vec![
                "q_proj".into(),
                "k_proj".into(),
                "v_proj".into(),
                "o_proj".into(),
            ],
            bias: "none".into(),
            task_type: "CAUSAL_LM".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpoHyperparams {
    pub beta: f64,
    pub learning_rate: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub gradient_accumulation_steps: usize,
    pub max_seq_length: usize,
    pub max_prompt_length: usize,
    pub warmup_ratio: f64,
    pub weight_decay: f64,
    pub val_split_ratio: f64,
    pub seed: u64,
    pub fp16: bool,
    pub bf16: bool,
    pub load_in_4bit: bool,
}

impl Default for DpoHyperparams {
    fn default() -> Self {
        Self {
            beta: 0.1,
            learning_rate: 5e-5,
            epochs: 2,
            batch_size: 1,
            gradient_accumulation_steps: 4,
            max_seq_length: 1024,
            max_prompt_length: 768,
            warmup_ratio: 0.1,
            weight_decay: 0.01,
            val_split_ratio: 0.1,
            seed: 42,
            fp16: false,
            bf16: false,
            load_in_4bit: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingManifest {
    pub contract_version: String,
    pub job_id: Uuid,
    pub project_id: Uuid,
    pub dataset_id: Uuid,
    pub dataset_path: String,
    pub dataset_blake3: String,
    pub base_model_id: String,
    pub base_model_revision: String,
    pub tokenizer_revision: String,
    pub output_dir: String,
    pub checkpoint_dir: String,
    pub events_log_path: String,
    pub result_manifest_path: String,
    pub lora: LoraConfigSpec,
    pub dpo: DpoHyperparams,
    pub device_preference: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingProgressEvent {
    pub contract_version: String,
    pub job_id: Uuid,
    pub timestamp: DateTime<Utc>,
    pub event_type: String,
    pub step: Option<usize>,
    pub total_steps: Option<usize>,
    pub epoch: Option<f64>,
    pub loss: Option<f64>,
    pub reward_margin: Option<f64>,
    pub chosen_logp: Option<f64>,
    pub rejected_logp: Option<f64>,
    pub val_loss: Option<f64>,
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingResultManifest {
    pub contract_version: String,
    pub job_id: Uuid,
    pub success: bool,
    pub base_model_id: String,
    pub base_model_revision: String,
    pub tokenizer_revision: String,
    pub adapter_dir: String,
    pub adapter_config_hash: Option<String>,
    pub adapter_weights_hash: Option<String>,
    pub total_steps: usize,
    pub final_train_loss: Option<f64>,
    pub final_val_loss: Option<f64>,
    pub final_reward_margin: Option<f64>,
    pub train_examples: usize,
    pub val_examples: usize,
    pub device_used: String,
    pub error_message: Option<String>,
    pub finished_at: DateTime<Utc>,
}

/// JSONL row format exported by Rust dataset engine and consumed by Python DPO trainer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreferenceDatasetRow {
    pub contract_version: String,
    pub pair_id: Uuid,
    pub task_id: Uuid,
    pub run_id: Uuid,
    pub fork_id: Uuid,
    pub snapshot_id: Uuid,
    pub model_revision: String,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub chosen_assistant_message: Value,
    pub rejected_assistant_message: Value,
    pub chosen_value: f64,
    pub rejected_value: f64,
    pub confidence: f64,
    pub failure_category: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub rust_version: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub gpu_detected: bool,
    pub gpu_name: Option<String>,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
    pub nvcc_available: bool,
    pub rust_inference_provider: String,
    pub rust_cuda_enabled: bool,
    pub python_available: bool,
    pub python_path: Option<String>,
    pub python_version: Option<String>,
    pub torch_available: bool,
    pub torch_cuda_available: bool,
    pub transformers_available: bool,
    pub trl_available: bool,
    pub peft_available: bool,
    pub safetensors_available: bool,
    pub recommended_model: String,
    pub training_ready: bool,
    pub warnings: Vec<String>,
}
