use crate::providers::{ChatMessage, ParsedAssistantAction};
use forkdpo_core::domain::{ToolCall, ToolSchema};
use serde_json::{json, Value};
use uuid::Uuid;

/// Converts internal `ToolSchema` into OpenAI/Qwen-compatible JSON tool definition.
pub fn tool_schema_to_json(schema: &ToolSchema) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": schema.name,
            "description": schema.description,
            "parameters": schema.parameters
        }
    })
}

/// Canonical assistant message containing a single tool call, matching Python trainer expectations.
pub fn canonical_assistant_tool_call_message(call: &ToolCall) -> Value {
    json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_string())
            }
        }]
    })
}

/// Canonical Qwen2.5 `<tool_call>` string representation used for golden template parity tests.
pub fn render_qwen_tool_call_text(call: &ToolCall) -> String {
    let body = json!({
        "name": call.name,
        "arguments": call.arguments
    });
    format!("<tool_call>\n{}\n</tool_call>", body)
}

/// Parses assistant text (including Qwen2.5 `<tool_call>...</tool_call>` blocks) into structured actions.
/// Never silently repairs invalid JSON or unknown tool names.
pub fn parse_assistant_output(raw: &str, valid_tool_names: &[&str]) -> ParsedAssistantAction {
    let trimmed = raw.trim();
    if trimmed.contains("<tool_call>") {
        let mut calls = Vec::new();
        let mut rest = trimmed;
        while let Some(start) = rest.find("<tool_call>") {
            let after_start = &rest[start + "<tool_call>".len()..];
            let Some(end) = after_start.find("</tool_call>") else {
                return ParsedAssistantAction::InvalidToolCall {
                    raw_text: raw.to_string(),
                    reason: "unclosed <tool_call> tag".to_string(),
                };
            };
            let json_str = after_start[..end].trim();
            let parsed: Value = match serde_json::from_str(json_str) {
                Ok(v) => v,
                Err(e) => {
                    return ParsedAssistantAction::InvalidToolCall {
                        raw_text: raw.to_string(),
                        reason: format!("invalid JSON inside <tool_call>: {e}"),
                    };
                }
            };
            let Some(name) = parsed.get("name").and_then(|v| v.as_str()) else {
                return ParsedAssistantAction::InvalidToolCall {
                    raw_text: raw.to_string(),
                    reason: "missing 'name' field in <tool_call>".to_string(),
                };
            };
            if !valid_tool_names.contains(&name) {
                return ParsedAssistantAction::InvalidToolCall {
                    raw_text: raw.to_string(),
                    reason: format!("unknown tool name '{name}'"),
                };
            }
            let arguments = parsed
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return ParsedAssistantAction::InvalidToolCall {
                    raw_text: raw.to_string(),
                    reason: "'arguments' must be a JSON object".to_string(),
                };
            }
            calls.push(ToolCall {
                id: format!("call_{}", Uuid::new_v4().simple()),
                name: name.to_string(),
                arguments,
            });
            rest = &after_start[end + "</tool_call>".len()..];
        }
        if calls.is_empty() {
            return ParsedAssistantAction::InvalidToolCall {
                raw_text: raw.to_string(),
                reason: "empty <tool_call> block".to_string(),
            };
        }
        return ParsedAssistantAction::ToolCalls {
            calls,
            raw_text: raw.to_string(),
        };
    }

    ParsedAssistantAction::FinalText {
        text: trimmed.to_string(),
    }
}

pub fn chat_messages_to_json(messages: &[ChatMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| serde_json::to_value(m).unwrap_or_else(|_| json!({})))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_qwen_tool_call() {
        let raw = "<tool_call>\n{\"name\": \"get_ticket\", \"arguments\": {\"ticket_id\": 104}}\n</tool_call>";
        let action = parse_assistant_output(raw, &["get_ticket", "close_ticket"]);
        match action {
            ParsedAssistantAction::ToolCalls { calls, .. } => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "get_ticket");
                assert_eq!(calls[0].arguments["ticket_id"], 104);
            }
            other => panic!("expected ToolCalls, got {other:?}"),
        }
    }

    #[test]
    fn rejects_invalid_json_and_unknown_tool() {
        let bad_json = "<tool_call>\n{not valid json}\n</tool_call>";
        assert!(matches!(
            parse_assistant_output(bad_json, &["get_ticket"]),
            ParsedAssistantAction::InvalidToolCall { .. }
        ));

        let unknown = "<tool_call>\n{\"name\": \"drop_database\", \"arguments\": {}}\n</tool_call>";
        assert!(matches!(
            parse_assistant_output(unknown, &["get_ticket"]),
            ParsedAssistantAction::InvalidToolCall { .. }
        ));
    }
}
