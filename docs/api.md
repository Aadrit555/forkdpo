# ForkDPO REST API Reference

Server: Axum (`crates/forkdpo-server/src/lib.rs`), bound to `127.0.0.1:8787` by default. Request body limit: 4 MiB.

## Discovery & Health

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"|"degraded", "version": "..."}` |
| `GET` | `/api/v1/openapi.json` | Returns OpenAPI 3.0.3 JSON specification |

## Endpoints (`/api/v1`)

| Method | Path | Query / Body | Description |
|---|---|---|---|
| `GET` | `/api/v1/projects` | `limit`, `offset` | List projects |
| `POST` | `/api/v1/projects` | `{name, description?, replay_capability?}` | Create or return existing project |
| `GET` | `/api/v1/runs` | `project_id?`, `limit`, `offset` | List runs |
| `POST` | `/api/v1/runs` | `{project_id?, project_name?, task_id?, replay_capability?, metadata?}` | Create run |
| `GET` | `/api/v1/runs/{id}` | none | Inspect run |
| `GET` | `/api/v1/runs/{id}/events` | none | List append-only events for run |
| `POST` | `/api/v1/runs/{id}/events` | `{turn_index, event_type, payload, state_hash?}` | Append redacted event |
| `POST` | `/api/v1/runs/{id}/finish` | `{status, failure_category?, total_tokens?, latency_ms?}` | Finalize run |
| `GET` | `/api/v1/tasks` | `project_id?` | List tasks |
| `GET` | `/api/v1/models` | none | List models |
| `GET` | `/api/v1/forks` | `project_id` (required) | List counterfactual forks |
| `GET` | `/api/v1/forks/{id}/candidates` | none | List candidate actions for fork |
| `GET` | `/api/v1/datasets` | `project_id?` | List preference datasets |
| `GET` | `/api/v1/datasets/{id}/pairs` | none | List preference pairs in dataset |
| `GET` | `/api/v1/jobs` | `limit`, `offset` | List training jobs |
| `GET` | `/api/v1/jobs/{id}` | none | Inspect training job |
| `GET` | `/api/v1/artifacts` | `limit`, `offset` | List stored artifacts |
