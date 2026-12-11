use crate::providers::{
    GenerationRequest, GenerationResponse, InferenceProvider, ParsedAssistantAction,
};
use crate::templates::parse_assistant_output;
use async_trait::async_trait;
use forkdpo_core::domain::{ToolCall, ToolSchema};
use forkdpo_core::{ForkDpoError, Result};
use mistralrs::{
    Function, LoraModelBuilder, Model, RequestBuilder, TextMessageRole, TextModelBuilder, Tool,
    ToolChoice, ToolType,
};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub struct MistralRsProvider {
    model_id: String,
    adapter_id: Option<String>,
    model: Arc<Model>,
}

impl MistralRsProvider {
    /// Resolves a HuggingFace repo ID to a local cached snapshot directory if available,
    /// avoiding unnecessary network calls when the model is already cached on disk.
    pub fn resolve_model_path(model_id: &str) -> String {
        if Path::new(model_id).exists() {
            return model_id.to_string();
        }
        let cache_dir = std::env::var("HF_HOME")
            .map(std::path::PathBuf::from)
            .ok()
            .map(|p| p.join("hub"))
            .or_else(|| {
                std::env::var("USERPROFILE")
                    .or_else(|_| std::env::var("HOME"))
                    .ok()
                    .map(|h| {
                        std::path::PathBuf::from(h)
                            .join(".cache")
                            .join("huggingface")
                            .join("hub")
                    })
            });
        if let Some(hub) = cache_dir {
            let folder_name = format!("models--{}", model_id.replace('/', "--"));
            let snaps_dir = hub.join(folder_name).join("snapshots");
            if let Ok(entries) = std::fs::read_dir(&snaps_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() && p.join("config.json").exists() {
                        return p.to_string_lossy().to_string();
                    }
                }
            }
        }
        model_id.to_string()
    }

    /// Loads a base HuggingFace or local model via `mistralrs::TextModelBuilder`.
    pub async fn load_base(model_id: &str) -> Result<Self> {
        let resolved = Self::resolve_model_path(model_id);
        let model = TextModelBuilder::new(&resolved)
            .with_logging()
            .build()
            .await
            .map_err(|e| {
                ForkDpoError::Inference(format!("load mistralrs base '{model_id}': {e}"))
            })?;

        Ok(Self {
            model_id: model_id.to_string(),
            adapter_id: None,
            model: Arc::new(model),
        })
    }

    /// Loads a base model with a PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
    pub async fn load_with_lora(
        base_model_id: &str,
        adapter_id: &str,
        adapter_dir: &Path,
    ) -> Result<Self> {
        let cfg_path = adapter_dir.join("adapter_config.json");
        let weights_path = adapter_dir.join("adapter_model.safetensors");
        if !cfg_path.exists() || !weights_path.exists() {
            return Err(ForkDpoError::ArtifactIntegrity(format!(
                "LoRA adapter directory '{}' missing adapter_config.json or adapter_model.safetensors",
                adapter_dir.display()
            )));
        }

        let resolved = Self::resolve_model_path(base_model_id);
        let adapter_repo_id = Self::stage_local_adapter_in_hf_cache(adapter_dir)?;
        let builder = TextModelBuilder::new(&resolved).with_logging();
        let model = LoraModelBuilder::from_text_model_builder(builder, vec![adapter_repo_id])
            .build()
            .await
            .map_err(|e| {
                ForkDpoError::Inference(format!(
                    "load mistralrs LoRA '{adapter_id}' on '{base_model_id}': {e}"
                ))
            })?;

        Ok(Self {
            model_id: base_model_id.to_string(),
            adapter_id: Some(adapter_id.to_string()),
            model: Arc::new(model),
        })
    }

    /// Stages a local PEFT LoRA adapter directory into the HuggingFace hub cache layout
    /// so `mistralrs 0.8.1`'s `LoraModelBuilder` resolves `adapter_config.json` and
    /// `adapter_model.safetensors` locally without network requests.
    fn stage_local_adapter_in_hf_cache(adapter_dir: &Path) -> Result<String> {
        let hub = std::env::var("HF_HOME")
            .map(std::path::PathBuf::from)
            .ok()
            .map(|p| p.join("hub"))
            .or_else(|| {
                std::env::var("USERPROFILE")
                    .or_else(|_| std::env::var("HOME"))
                    .ok()
                    .map(|h| {
                        std::path::PathBuf::from(h)
                            .join(".cache")
                            .join("huggingface")
                            .join("hub")
                    })
            })
            .ok_or_else(|| ForkDpoError::Storage("cannot determine HF cache directory".into()))?;

        let cfg_bytes = std::fs::read(adapter_dir.join("adapter_config.json")).map_err(|e| {
            ForkDpoError::ArtifactIntegrity(format!("read adapter_config.json: {e}"))
        })?;
        let key = format!(
            "adapter-{}",
            &blake3::hash(&cfg_bytes).to_hex().to_string()[..16]
        );
        let repo_dir = hub.join(format!("models--forkdpo--{key}"));
        let refs_dir = repo_dir.join("refs");
        let snap_dir = repo_dir.join("snapshots").join("local");
        std::fs::create_dir_all(&refs_dir)
            .map_err(|e| ForkDpoError::Storage(format!("create adapter refs dir: {e}")))?;
        std::fs::create_dir_all(&snap_dir)
            .map_err(|e| ForkDpoError::Storage(format!("create adapter snap dir: {e}")))?;

        std::fs::write(refs_dir.join("main"), "local")
            .map_err(|e| ForkDpoError::Storage(format!("write refs/main: {e}")))?;
        std::fs::copy(
            adapter_dir.join("adapter_config.json"),
            snap_dir.join("adapter_config.json"),
        )
        .map_err(|e| ForkDpoError::Storage(format!("copy adapter_config.json: {e}")))?;
        std::fs::copy(
            adapter_dir.join("adapter_model.safetensors"),
            snap_dir.join("adapter_model.safetensors"),
        )
        .map_err(|e| ForkDpoError::Storage(format!("copy adapter_model.safetensors: {e}")))?;

        Ok(format!("forkdpo/{key}"))
    }
}

#[async_trait]
impl InferenceProvider for MistralRsProvider {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn adapter_id(&self) -> Option<&str> {
        self.adapter_id.as_deref()
    }

    async fn generate(&self, req: GenerationRequest) -> Result<GenerationResponse> {
        let start = Instant::now();
        let mut rb = RequestBuilder::new();

        for msg in &req.messages {
            let role = match msg.role.as_str() {
                "system" => TextMessageRole::System,
                "user" => TextMessageRole::User,
                "assistant" => TextMessageRole::Assistant,
                "tool" => TextMessageRole::Tool,
                other => {
                    return Err(ForkDpoError::Validation(format!(
                        "unsupported chat role '{other}'"
                    )));
                }
            };
            let text = msg.content.clone().unwrap_or_else(|| {
                if let Some(tcs) = &msg.tool_calls {
                    tcs.iter()
                        .filter_map(|tc| {
                            let func = tc.get("function")?;
                            let name = func.get("name")?.as_str()?;
                            let args_val = func.get("arguments")?;
                            let args: Value = match args_val {
                                Value::String(s) => serde_json::from_str(s).unwrap_or(Value::Null),
                                other => other.clone(),
                            };
                            Some(format!(
                                "<tool_call>\n{}\n</tool_call>",
                                serde_json::json!({"name": name, "arguments": args})
                            ))
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                }
            });
            rb = rb.add_message(role, text);
        }

        if !req.tools.is_empty() {
            let tools: Vec<Tool> = req.tools.iter().map(convert_tool_schema).collect();
            rb = rb.set_tools(tools).set_tool_choice(ToolChoice::Auto);
        }

        rb = rb
            .set_sampler_temperature(req.temperature)
            .set_sampler_topp(req.top_p)
            .set_sampler_max_len(req.max_tokens);

        let resp =
            self.model.send_chat_request(rb).await.map_err(|e| {
                ForkDpoError::Inference(format!("mistralrs chat request failed: {e}"))
            })?;

        let latency_ms = start.elapsed().as_millis() as u64;
        let choice = resp.choices.first().ok_or_else(|| {
            ForkDpoError::Inference("mistralrs returned empty choices".to_string())
        })?;

        let raw_content = choice.message.content.clone().unwrap_or_default();
        let valid_names: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();

        let action = if let Some(tool_calls) = &choice.message.tool_calls {
            if !tool_calls.is_empty() {
                let mut parsed_calls = Vec::new();
                let mut err_msg = None;
                for tc in tool_calls {
                    if !valid_names.contains(&tc.function.name.as_str()) {
                        err_msg = Some(format!("unknown tool '{}'", tc.function.name));
                        break;
                    }
                    match serde_json::from_str::<Value>(&tc.function.arguments) {
                        Ok(args) if args.is_object() => {
                            parsed_calls.push(ToolCall {
                                id: tc.id.clone(),
                                name: tc.function.name.clone(),
                                arguments: args,
                            });
                        }
                        Ok(_) => {
                            err_msg = Some("tool arguments must be a JSON object".to_string());
                            break;
                        }
                        Err(e) => {
                            err_msg = Some(format!("invalid JSON tool arguments: {e}"));
                            break;
                        }
                    }
                }
                if let Some(reason) = err_msg {
                    ParsedAssistantAction::InvalidToolCall {
                        raw_text: serde_json::to_string(tool_calls).unwrap_or(raw_content.clone()),
                        reason,
                    }
                } else {
                    ParsedAssistantAction::ToolCalls {
                        calls: parsed_calls,
                        raw_text: raw_content.clone(),
                    }
                }
            } else {
                parse_assistant_output(&raw_content, &valid_names)
            }
        } else {
            parse_assistant_output(&raw_content, &valid_names)
        };

        Ok(GenerationResponse {
            model_id: self.model_id.clone(),
            adapter_id: self.adapter_id.clone(),
            raw_content,
            action,
            prompt_tokens: resp.usage.prompt_tokens as u64,
            completion_tokens: resp.usage.completion_tokens as u64,
            latency_ms,
        })
    }
}

fn convert_tool_schema(schema: &ToolSchema) -> Tool {
    let params: Option<HashMap<String, Value>> =
        serde_json::from_value(schema.parameters.clone()).ok();
    Tool {
        tp: ToolType::Function,
        function: Function {
            description: Some(schema.description.clone()),
            name: schema.name.clone(),
            parameters: params,
        },
    }
}
