use axum::body::Body;
use axum::http::{Request, StatusCode};
use forkdpo_core::ForkDpoConfig;
use forkdpo_server::{build_router, AppState};
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::ServiceExt;

async fn test_app() -> axum::Router {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ForkDpoConfig::from_data_dir(tmp.path());
    let db = Database::connect_in_memory().await.unwrap();
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir).unwrap();
    std::mem::forget(tmp);
    let state = Arc::new(AppState {
        repo,
        artifacts,
        cfg,
    });
    build_router(state)
}

#[tokio::test]
async fn api_health_openapi_and_run_lifecycle_with_redaction() {
    let app = test_app().await;

    // 1. Health & OpenAPI
    let res = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let res = app
        .clone()
        .oneshot(
            Request::get("/api/v1/openapi.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // 2. Create project
    let res = app
        .clone()
        .oneshot(
            Request::post("/api/v1/projects")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"name": "api-test-proj", "replay_capability": "observational_only"})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let proj: Value = serde_json::from_slice(&body).unwrap();
    let project_id = proj["id"].as_str().unwrap();

    // 3. Create run
    let res = app
        .clone()
        .oneshot(
            Request::post("/api/v1/runs")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"project_id": project_id, "replay_capability": "observational_only"})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let run: Value = serde_json::from_slice(&body).unwrap();
    let run_id = run["id"].as_str().unwrap();

    // 4. Append event containing a secret -> verify redaction on readback
    let res = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/runs/{run_id}/events"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "turn_index": 0,
                        "event_type": "user_message",
                        "payload": {"content": "hello", "api_key": "secret-xyz"}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let res = app
        .clone()
        .oneshot(
            Request::get(format!("/api/v1/runs/{run_id}/events"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let events: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(events[0]["payload"]["api_key"], "[REDACTED]");
}
