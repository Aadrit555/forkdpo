use forkdpo_core::domain::{ReplayCapability, RunStatus};
use forkdpo_sdk::ForkDpoClient;
use serde_json::json;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut client = ForkDpoClient::new("http://127.0.0.1:8787", "rust-support-demo")?;
    let mut trace = client
        .start_trace("resolve_ticket_104", ReplayCapability::ObservationalOnly, json!({}))
        .await?;
    trace.user_message("Resolve ticket #104").await?;
    trace
        .tool_call("get_ticket", json!({"ticket_id": 104}))
        .await?;
    trace
        .tool_result("get_ticket", json!({"ticket_id": 104, "status": "open"}), true, None)
        .await?;
    trace.finish(RunStatus::Succeeded, 42, 120).await?;
    Ok(())
}
