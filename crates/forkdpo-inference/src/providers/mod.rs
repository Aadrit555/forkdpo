use async_trait::async_trait;
use forkdpo_core::domain::{ToolCall, ToolSchema};
use forkdpo_core::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSchema>,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParsedAssistantAction {
    ToolCalls {
        calls: Vec<ToolCall>,
        raw_text: String,
    },
    FinalText {
        text: String,
    },
    InvalidToolCall {
        raw_text: String,
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResponse {
    pub model_id: String,
    pub adapter_id: Option<String>,
    pub raw_content: String,
    pub action: ParsedAssistantAction,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub latency_ms: u64,
}

#[async_trait]
pub trait InferenceProvider: Send + Sync {
    fn model_id(&self) -> &str;
    fn adapter_id(&self) -> Option<&str>;
    async fn generate(&self, req: GenerationRequest) -> Result<GenerationResponse>;
}
