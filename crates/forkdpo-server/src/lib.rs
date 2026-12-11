use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use forkdpo_core::domain::*;
use forkdpo_core::{ForkDpoConfig, ForkDpoError};
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub repo: Repository,
    pub artifacts: ArtifactStore,
    pub cfg: ForkDpoConfig,
}

pub struct ApiError(pub ForkDpoError);

impl From<ForkDpoError> for ApiError {
    fn from(e: ForkDpoError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            ForkDpoError::Validation(_) => StatusCode::BAD_REQUEST,
            ForkDpoError::NotFound(_) => StatusCode::NOT_FOUND,
            ForkDpoError::Conflict(_) | ForkDpoError::StateMismatch(_) => StatusCode::CONFLICT,
            ForkDpoError::ReplayIneligible(_) => StatusCode::UNPROCESSABLE_ENTITY,
            ForkDpoError::Security(_) => StatusCode::FORBIDDEN,
            ForkDpoError::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        let body = json!({
            "error": {
                "code": status.as_u16(),
                "message": self.0.to_string()
            }
        });
        (status, Json(body)).into_response()
    }
}

#[derive(Deserialize)]
pub struct PaginationQuery {
    #[serde(default = "default_limit")]
    pub limit: i64,
    #[serde(default)]
    pub offset: i64,
    pub project_id: Option<Uuid>,
}

fn default_limit() -> i64 {
    50
}

#[derive(Deserialize)]
pub struct CreateProjectReq {
    pub name: String,
    pub description: Option<String>,
    #[serde(default = "default_obs")]
    pub replay_capability: ReplayCapability,
}

fn default_obs() -> ReplayCapability {
    ReplayCapability::ObservationalOnly
}

#[derive(Deserialize)]
pub struct CreateRunReq {
    pub project_id: Option<Uuid>,
    pub project_name: Option<String>,
    pub task_id: Option<Uuid>,
    #[serde(default = "default_obs")]
    pub replay_capability: ReplayCapability,
    #[serde(default)]
    pub metadata: Value,
}

#[derive(Deserialize)]
pub struct AppendEventReq {
    pub turn_index: i64,
    pub event_type: EventType,
    pub payload: Value,
    pub state_hash: Option<String>,
}

#[derive(Deserialize)]
pub struct FinishRunReq {
    pub status: RunStatus,
    pub failure_category: Option<FailureCategory>,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub latency_ms: u64,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/v1/openapi.json", get(openapi_spec))
        .route("/api/v1/projects", get(list_projects).post(create_project))
        .route("/api/v1/runs", get(list_runs).post(create_run))
        .route("/api/v1/runs/{id}", get(get_run))
        .route(
            "/api/v1/runs/{id}/events",
            get(list_run_events).post(append_run_event),
        )
        .route("/api/v1/runs/{id}/finish", post(finish_run))
        .route("/api/v1/tasks", get(list_tasks))
        .route("/api/v1/models", get(list_models))
        .route("/api/v1/forks", get(list_forks))
        .route("/api/v1/forks/{id}/candidates", get(list_fork_candidates))
        .route("/api/v1/datasets", get(list_datasets))
        .route("/api/v1/datasets/{id}/pairs", get(list_dataset_pairs))
        .route("/api/v1/jobs", get(list_jobs))
        .route("/api/v1/jobs/{id}", get(get_job))
        .route("/api/v1/artifacts", get(list_artifacts))
        .layer(RequestBodyLimitLayer::new(4 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub async fn serve(cfg: ForkDpoConfig) -> forkdpo_core::Result<()> {
    let db = Database::connect(&cfg.db_path).await?;
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let recovered = repo.recover_stale_training_jobs().await?;
    if recovered > 0 {
        tracing::warn!(recovered, "recovered stale training jobs on startup");
    }
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir)?;
    let state = Arc::new(AppState {
        repo,
        artifacts,
        cfg: cfg.clone(),
    });
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(&cfg.bind_addr)
        .await
        .map_err(|e| ForkDpoError::Internal(format!("bind {}: {e}", cfg.bind_addr)))?;
    tracing::info!("ForkDPO API listening on http://{}", cfg.bind_addr);
    axum::serve(listener, app)
        .await
        .map_err(|e| ForkDpoError::Internal(format!("axum serve: {e}")))?;
    Ok(())
}

async fn health(State(st): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let db_ok = st.repo.pool().acquire().await.is_ok();
    Ok(Json(json!({
        "status": if db_ok { "ok" } else { "degraded" },
        "version": env!("CARGO_PKG_VERSION"),
    })))
}

async fn openapi_spec() -> Json<Value> {
    Json(json!({
        "openapi": "3.0.3",
        "info": {
            "title": "ForkDPO REST API",
            "version": "1.0.0",
            "description": "Agent Reliability, Counterfactual Debugging & Preference Optimization API"
        },
        "paths": {
            "/health": {"get": {"summary": "Health check"}},
            "/api/v1/projects": {"get": {"summary": "List projects"}, "post": {"summary": "Create or get project"}},
            "/api/v1/runs": {"get": {"summary": "List runs"}, "post": {"summary": "Create run"}},
            "/api/v1/runs/{id}": {"get": {"summary": "Inspect run"}},
            "/api/v1/runs/{id}/events": {"get": {"summary": "List run events"}, "post": {"summary": "Append run event"}},
            "/api/v1/runs/{id}/finish": {"post": {"summary": "Finish run"}},
            "/api/v1/tasks": {"get": {"summary": "List tasks"}},
            "/api/v1/models": {"get": {"summary": "List models"}},
            "/api/v1/forks": {"get": {"summary": "List counterfactual forks"}},
            "/api/v1/forks/{id}/candidates": {"get": {"summary": "List fork candidates"}},
            "/api/v1/datasets": {"get": {"summary": "List preference datasets"}},
            "/api/v1/datasets/{id}/pairs": {"get": {"summary": "List preference pairs"}},
            "/api/v1/jobs": {"get": {"summary": "List training jobs"}},
            "/api/v1/jobs/{id}": {"get": {"summary": "Inspect training job"}},
            "/api/v1/artifacts": {"get": {"summary": "List artifacts"}}
        }
    }))
}

async fn list_projects(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Project>>, ApiError> {
    let limit = q.limit.clamp(1, 200);
    Ok(Json(st.repo.list_projects(limit, q.offset.max(0)).await?))
}

async fn create_project(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CreateProjectReq>,
) -> Result<Json<Project>, ApiError> {
    if req.name.trim().is_empty() {
        return Err(ForkDpoError::Validation("project name cannot be empty".into()).into());
    }
    if let Some(existing) = st.repo.get_project_by_name(&req.name).await? {
        return Ok(Json(existing));
    }
    let created = st
        .repo
        .create_project(&req.name, req.description.as_deref(), req.replay_capability)
        .await?;
    Ok(Json(created))
}

async fn list_runs(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Run>>, ApiError> {
    let limit = q.limit.clamp(1, 200);
    Ok(Json(
        st.repo
            .list_runs(q.project_id, limit, q.offset.max(0))
            .await?,
    ))
}

async fn create_run(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CreateRunReq>,
) -> Result<Json<Run>, ApiError> {
    let project_id = if let Some(pid) = req.project_id {
        pid
    } else if let Some(pname) = &req.project_name {
        if let Some(p) = st.repo.get_project_by_name(pname).await? {
            p.id
        } else {
            st.repo
                .create_project(pname, None, req.replay_capability)
                .await?
                .id
        }
    } else {
        return Err(ForkDpoError::Validation("project_id or project_name required".into()).into());
    };

    let run = Run {
        id: Uuid::new_v4(),
        project_id,
        task_id: req.task_id,
        policy_id: None,
        model_revision_id: None,
        environment_revision_id: None,
        replay_capability: req.replay_capability,
        status: RunStatus::Running,
        failure_category: None,
        total_tokens: 0,
        latency_ms: 0,
        metadata: req.metadata,
        started_at: Utc::now(),
        finished_at: None,
    };
    st.repo.create_run(&run).await?;
    Ok(Json(run))
}

async fn get_run(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<Run>, ApiError> {
    Ok(Json(st.repo.get_run(id).await?))
}

async fn list_run_events(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<Vec<Event>>, ApiError> {
    Ok(Json(st.repo.list_events_for_run(id).await?))
}

async fn append_run_event(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
    Json(req): Json<AppendEventReq>,
) -> Result<Json<Event>, ApiError> {
    let run = st.repo.get_run(id).await?;
    let ev = Event {
        id: Uuid::new_v4(),
        project_id: run.project_id,
        run_id: run.id,
        task_id: run.task_id,
        policy_id: run.policy_id,
        model_revision_id: run.model_revision_id,
        environment_revision_id: run.environment_revision_id,
        turn_index: req.turn_index,
        event_type: req.event_type,
        payload: req.payload,
        state_hash: req.state_hash,
        created_at: Utc::now(),
    };
    st.repo.append_event(&ev).await?;
    Ok(Json(ev))
}

async fn finish_run(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
    Json(req): Json<FinishRunReq>,
) -> Result<Json<Run>, ApiError> {
    st.repo
        .finish_run(
            id,
            req.status,
            req.failure_category,
            req.total_tokens,
            req.latency_ms,
        )
        .await?;
    Ok(Json(st.repo.get_run(id).await?))
}

async fn list_tasks(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Task>>, ApiError> {
    Ok(Json(st.repo.list_tasks(q.project_id, None).await?))
}

async fn list_models(State(st): State<Arc<AppState>>) -> Result<Json<Vec<Model>>, ApiError> {
    Ok(Json(st.repo.list_models().await?))
}

async fn list_forks(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Fork>>, ApiError> {
    let pid = q
        .project_id
        .ok_or_else(|| ForkDpoError::Validation("project_id query param required".into()))?;
    Ok(Json(st.repo.list_forks(pid).await?))
}

async fn list_fork_candidates(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<Vec<CandidateAction>>, ApiError> {
    Ok(Json(st.repo.list_candidates_for_fork(id).await?))
}

async fn list_datasets(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Dataset>>, ApiError> {
    Ok(Json(st.repo.list_datasets(q.project_id).await?))
}

async fn list_dataset_pairs(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<Vec<PreferencePair>>, ApiError> {
    Ok(Json(st.repo.list_preference_pairs_for_dataset(id).await?))
}

async fn list_jobs(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<TrainingJob>>, ApiError> {
    Ok(Json(
        st.repo
            .list_training_jobs(q.limit.clamp(1, 200), q.offset.max(0))
            .await?,
    ))
}

async fn get_job(
    State(st): State<Arc<AppState>>,
    Path(id): Path<Uuid>,
) -> Result<Json<TrainingJob>, ApiError> {
    Ok(Json(st.repo.get_training_job(id).await?))
}

async fn list_artifacts(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PaginationQuery>,
) -> Result<Json<Vec<Artifact>>, ApiError> {
    Ok(Json(
        st.repo
            .list_artifacts(q.limit.clamp(1, 200), q.offset.max(0))
            .await?,
    ))
}
