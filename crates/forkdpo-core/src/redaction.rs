use serde_json::Value;

pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Redacts sensitive keys and common secret token prefixes from JSON values before persistence.
pub fn redact_json(value: &Value, sensitive_keys: &[String]) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                let is_sensitive = sensitive_keys
                    .iter()
                    .any(|sk| lower.contains(&sk.to_ascii_lowercase()));
                if is_sensitive {
                    out.insert(k.clone(), Value::String(REDACTED_MARKER.to_string()));
                } else {
                    out.insert(k.clone(), redact_json(v, sensitive_keys));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(|v| redact_json(v, sensitive_keys)).collect())
        }
        Value::String(s) => Value::String(redact_string(s)),
        other => other.clone(),
    }
}

pub fn redact_string(input: &str) -> String {
    let mut result = input.to_string();
    for prefix in ["sk-", "hf_", "ghp_", "Bearer "] {
        if let Some(idx) = result.find(prefix) {
            let end = result[idx..]
                .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                .map(|rel| idx + rel)
                .unwrap_or(result.len());
            result.replace_range(idx..end, REDACTED_MARKER);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::default_redaction_keys;
    use serde_json::json;

    #[test]
    fn redacts_sensitive_keys_and_tokens() {
        let input = json!({
            "ticket_id": 104,
            "api_key": "super-secret-value",
            "nested": {
                "Authorization": "Bearer abc123xyz",
                "note": "use hf_secretToken123 for access"
            }
        });
        let keys = default_redaction_keys();
        let redacted = redact_json(&input, &keys);
        assert_eq!(redacted["ticket_id"], 104);
        assert_eq!(redacted["api_key"], REDACTED_MARKER);
        assert_eq!(redacted["nested"]["Authorization"], REDACTED_MARKER);
        assert_eq!(redacted["nested"]["note"], "use [REDACTED] for access");
    }
}
