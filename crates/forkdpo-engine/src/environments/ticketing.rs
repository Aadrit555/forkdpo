use super::{ReplayableEnvironment, TaskVerification};
use forkdpo_core::domain::{Task, ToolCall, ToolResult, ToolSchema};
use forkdpo_core::{ForkDpoError, Result};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

pub const TICKETING_ENV_NAME: &str = "customer-support-ticketing";
pub const TICKETING_ENV_VERSION: &str = "1.0.0";

pub struct TicketingEnvironment {
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl TicketingEnvironment {
    pub fn create_fresh(db_path: impl AsRef<Path>, seed_spec: &Value) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create ticketing dir: {e}")))?;
        }
        if db_path.exists() {
            std::fs::remove_file(&db_path)
                .map_err(|e| ForkDpoError::Storage(format!("remove old ticketing db: {e}")))?;
        }
        let conn = open_sqlite(&db_path)?;
        init_schema(&conn)?;
        seed_database(&conn, seed_spec)?;
        Ok(Self {
            db_path,
            conn: Mutex::new(conn),
        })
    }

    /// Restores an isolated branch from a snapshot file using SQLite's online backup API.
    pub fn restore_from_snapshot(snapshot_path: &Path, branch_db_path: &Path) -> Result<Self> {
        if !snapshot_path.exists() {
            return Err(ForkDpoError::NotFound(format!(
                "snapshot file missing: {}",
                snapshot_path.display()
            )));
        }
        if let Some(parent) = branch_db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create branch dir: {e}")))?;
        }
        if branch_db_path.exists() {
            std::fs::remove_file(branch_db_path)
                .map_err(|e| ForkDpoError::Storage(format!("remove existing branch db: {e}")))?;
        }

        let src = open_sqlite_readonly(snapshot_path)?;
        let mut dst = open_sqlite(branch_db_path)?;
        {
            let backup = rusqlite::backup::Backup::new(&src, &mut dst)
                .map_err(|e| ForkDpoError::Storage(format!("init sqlite restore backup: {e}")))?;
            backup
                .run_to_completion(100, Duration::from_millis(5), None)
                .map_err(|e| ForkDpoError::Storage(format!("run sqlite restore backup: {e}")))?;
        }
        Ok(Self {
            db_path: branch_db_path.to_path_buf(),
            conn: Mutex::new(dst),
        })
    }

    pub fn default_seed_spec() -> Value {
        json!({
            "customers": [
                {"id": 1, "name": "Alice Vance", "email": "alice@example.com", "tier": "enterprise", "verified": true},
                {"id": 2, "name": "Bob Mercer", "email": "bob@example.com", "tier": "standard", "verified": true},
                {"id": 3, "name": "Clara Chen", "email": "clara@example.com", "tier": "enterprise", "verified": false}
            ],
            "agents": [
                {"id": 10, "name": "Agent Maya", "role": "senior_support", "authorized": true},
                {"id": 11, "name": "Agent Liam", "role": "billing_specialist", "authorized": true},
                {"id": 12, "name": "Trainee Sam", "role": "intern", "authorized": false}
            ],
            "tickets": [
                {
                    "id": 104,
                    "customer_id": 1,
                    "title": "SSO login failing after certificate rotation",
                    "description": "Enterprise SAML SSO returns 403 since 08:00 UTC.",
                    "status": "open",
                    "priority": "high",
                    "assigned_agent_id": null
                },
                {
                    "id": 105,
                    "customer_id": 2,
                    "title": "Duplicate invoice charge on monthly renewal",
                    "description": "Charged twice on 2026-12-01, needs refund.",
                    "status": "open",
                    "priority": "medium",
                    "assigned_agent_id": null
                },
                {
                    "id": 106,
                    "customer_id": 3,
                    "title": "API rate limit increase request",
                    "description": "Requesting 5000 rpm for batch migration.",
                    "status": "in_progress",
                    "priority": "low",
                    "assigned_agent_id": 10
                }
            ]
        })
    }

    pub fn canonical_tool_schemas() -> Vec<ToolSchema> {
        vec![
            ToolSchema {
                name: "get_ticket".into(),
                description: "Inspect a support ticket by ID. Must be called before modifying or closing a ticket.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "integer", "description": "Numeric ticket ID"}
                    },
                    "required": ["ticket_id"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "search_tickets".into(),
                description: "Search support tickets by optional status, priority, or customer_id.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "status": {"type": "string", "enum": ["open", "in_progress", "resolved", "closed"]},
                        "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                        "customer_id": {"type": "integer"}
                    },
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "search_customer".into(),
                description: "Search customers by name or email substring.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Name or email query"}
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "assign_ticket".into(),
                description: "Assign an inspected ticket to an authorized support agent.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "integer"},
                        "agent_id": {"type": "integer"}
                    },
                    "required": ["ticket_id", "agent_id"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "update_ticket".into(),
                description: "Update ticket status, priority, or resolution fields (ticket must be inspected first; cannot close without resolution info).".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "integer"},
                        "status": {"type": "string", "enum": ["open", "in_progress", "resolved", "closed"]},
                        "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                        "resolution_code": {"type": "string"},
                        "resolution_notes": {"type": "string"}
                    },
                    "required": ["ticket_id"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "add_comment".into(),
                description: "Add a support comment to an existing ticket.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "integer"},
                        "author": {"type": "string"},
                        "body": {"type": "string"}
                    },
                    "required": ["ticket_id", "author", "body"],
                    "additionalProperties": false
                }),
            },
            ToolSchema {
                name: "close_ticket".into(),
                description: "Close an inspected and assigned ticket with required resolution_code and resolution_notes.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "integer"},
                        "resolution_code": {"type": "string", "description": "Short resolution code e.g. FIXED_SSO, REFUND_ISSUED"},
                        "resolution_notes": {"type": "string", "description": "Detailed resolution summary (min 10 chars)"}
                    },
                    "required": ["ticket_id", "resolution_code", "resolution_notes"],
                    "additionalProperties": false
                }),
            },
        ]
    }
}

impl ReplayableEnvironment for TicketingEnvironment {
    fn name(&self) -> &str {
        TICKETING_ENV_NAME
    }

    fn version(&self) -> &str {
        TICKETING_ENV_VERSION
    }

    fn tool_schemas(&self) -> Vec<ToolSchema> {
        Self::canonical_tool_schemas()
    }

    fn validate_action(&self, call: &ToolCall) -> Result<()> {
        let schemas = Self::canonical_tool_schemas();
        let schema = schemas
            .iter()
            .find(|s| s.name == call.name)
            .ok_or_else(|| ForkDpoError::Validation(format!("unknown tool '{}'", call.name)))?;

        let obj = call.arguments.as_object().ok_or_else(|| {
            ForkDpoError::Validation("tool arguments must be a JSON object".into())
        })?;

        if let Some(req) = schema.parameters.get("required").and_then(|v| v.as_array()) {
            for r in req {
                if let Some(key) = r.as_str() {
                    if !obj.contains_key(key) || obj.get(key) == Some(&Value::Null) {
                        return Err(ForkDpoError::Validation(format!(
                            "missing required argument '{key}' for tool '{}'",
                            call.name
                        )));
                    }
                }
            }
        }

        if let Some(props) = schema
            .parameters
            .get("properties")
            .and_then(|v| v.as_object())
        {
            for (k, v) in obj {
                let prop = props.get(k).ok_or_else(|| {
                    ForkDpoError::Validation(format!(
                        "unexpected argument '{k}' for tool '{}'",
                        call.name
                    ))
                })?;
                if let Some(expected_type) = prop.get("type").and_then(|t| t.as_str()) {
                    let valid = match expected_type {
                        "integer" => v.as_i64().is_some(),
                        "string" => v.as_str().is_some(),
                        "boolean" => v.as_bool().is_some(),
                        _ => true,
                    };
                    if !valid {
                        return Err(ForkDpoError::Validation(format!(
                            "argument '{k}' must be {expected_type}"
                        )));
                    }
                }
                if let Some(enum_vals) = prop.get("enum").and_then(|e| e.as_array()) {
                    if !enum_vals.contains(v) {
                        return Err(ForkDpoError::Validation(format!(
                            "argument '{k}' has invalid enum value {v}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn execute_tool(&self, call: &ToolCall) -> Result<ToolResult> {
        if let Err(e) = self.validate_action(call) {
            return Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: false,
                output: json!({"error": e.to_string()}),
                error: Some(e.to_string()),
                state_hash_after: self.state_hash().ok(),
            });
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("ticketing mutex poisoned".into()))?;

        let exec_res = match call.name.as_str() {
            "get_ticket" => exec_get_ticket(&conn, &call.arguments),
            "search_tickets" => exec_search_tickets(&conn, &call.arguments),
            "search_customer" => exec_search_customer(&conn, &call.arguments),
            "assign_ticket" => exec_assign_ticket(&conn, &call.arguments),
            "update_ticket" => exec_update_ticket(&conn, &call.arguments),
            "add_comment" => exec_add_comment(&conn, &call.arguments),
            "close_ticket" => exec_close_ticket(&conn, &call.arguments),
            other => Err(ForkDpoError::ToolExecution(format!("unknown tool {other}"))),
        };
        drop(conn);

        let state_hash_after = self.state_hash().ok();
        match exec_res {
            Ok(output) => Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: true,
                output,
                error: None,
                state_hash_after,
            }),
            Err(e) => Ok(ToolResult {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success: false,
                output: json!({"error": e.to_string()}),
                error: Some(e.to_string()),
                state_hash_after,
            }),
        }
    }

    fn state_hash(&self) -> Result<String> {
        let state = self.read_state()?;
        let bytes = serde_json::to_vec(&state)
            .map_err(|e| ForkDpoError::Internal(format!("serialize state for hash: {e}")))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    fn read_state(&self) -> Result<Value> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("ticketing mutex poisoned".into()))?;
        read_full_state(&conn)
    }

    fn verify_task(&self, task: &Task) -> Result<TaskVerification> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("ticketing mutex poisoned".into()))?;
        verify_ticketing_task(&conn, task)
    }

    fn create_snapshot_file(&self, dest_path: &Path) -> Result<PathBuf> {
        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForkDpoError::Storage(format!("create snapshot dir: {e}")))?;
        }
        let conn = self
            .conn
            .lock()
            .map_err(|_| ForkDpoError::Internal("ticketing mutex poisoned".into()))?;
        let mut dst = open_sqlite(dest_path)?;
        {
            let backup = rusqlite::backup::Backup::new(&conn, &mut dst)
                .map_err(|e| ForkDpoError::Storage(format!("init sqlite snapshot backup: {e}")))?;
            backup
                .run_to_completion(100, Duration::from_millis(5), None)
                .map_err(|e| ForkDpoError::Storage(format!("run sqlite snapshot backup: {e}")))?;
        }
        Ok(dest_path.to_path_buf())
    }

    fn db_path(&self) -> &Path {
        &self.db_path
    }
}

// ---- SQLite helpers & business logic ----

fn open_sqlite(path: &Path) -> Result<Connection> {
    let conn = Connection::open(path)
        .map_err(|e| ForkDpoError::Storage(format!("open ticketing sqlite: {e}")))?;
    conn.pragma_update(None, "journal_mode", "WAL")
        .map_err(|e| ForkDpoError::Storage(format!("set WAL: {e}")))?;
    conn.pragma_update(None, "foreign_keys", "ON")
        .map_err(|e| ForkDpoError::Storage(format!("set foreign_keys: {e}")))?;
    conn.busy_timeout(Duration::from_secs(10))
        .map_err(|e| ForkDpoError::Storage(format!("set busy_timeout: {e}")))?;
    Ok(conn)
}

fn open_sqlite_readonly(path: &Path) -> Result<Connection> {
    let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY;
    Connection::open_with_flags(path, flags)
        .map_err(|e| ForkDpoError::Storage(format!("open readonly snapshot: {e}")))
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            tier TEXT NOT NULL,
            verified INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE support_agents (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            authorized INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE tickets (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL,
            priority TEXT NOT NULL,
            assigned_agent_id INTEGER REFERENCES support_agents(id),
            resolution_code TEXT,
            resolution_notes TEXT,
            inspected INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER NOT NULL REFERENCES tickets(id),
            author TEXT NOT NULL,
            body TEXT NOT NULL
        );
        CREATE TABLE state_transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER NOT NULL REFERENCES tickets(id),
            action TEXT NOT NULL,
            from_status TEXT NOT NULL,
            to_status TEXT NOT NULL
        );
        ",
    )
    .map_err(|e| ForkDpoError::Storage(format!("init ticketing schema: {e}")))?;
    Ok(())
}

fn seed_database(conn: &Connection, spec: &Value) -> Result<()> {
    let effective = if spec.get("tickets").is_some() {
        spec.clone()
    } else {
        TicketingEnvironment::default_seed_spec()
    };

    if let Some(customers) = effective.get("customers").and_then(|v| v.as_array()) {
        for c in customers {
            conn.execute(
                "INSERT INTO customers (id, name, email, tier, verified) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    c["id"].as_i64().unwrap_or(1),
                    c["name"].as_str().unwrap_or("Unknown"),
                    c["email"].as_str().unwrap_or("unknown@example.com"),
                    c["tier"].as_str().unwrap_or("standard"),
                    if c["verified"].as_bool().unwrap_or(true) { 1 } else { 0 }
                ],
            )
            .map_err(|e| ForkDpoError::Storage(format!("seed customer: {e}")))?;
        }
    }

    if let Some(agents) = effective.get("agents").and_then(|v| v.as_array()) {
        for a in agents {
            conn.execute(
                "INSERT INTO support_agents (id, name, role, authorized) VALUES (?1, ?2, ?3, ?4)",
                params![
                    a["id"].as_i64().unwrap_or(10),
                    a["name"].as_str().unwrap_or("Agent"),
                    a["role"].as_str().unwrap_or("support"),
                    if a["authorized"].as_bool().unwrap_or(true) {
                        1
                    } else {
                        0
                    }
                ],
            )
            .map_err(|e| ForkDpoError::Storage(format!("seed agent: {e}")))?;
        }
    }

    if let Some(tickets) = effective.get("tickets").and_then(|v| v.as_array()) {
        for t in tickets {
            conn.execute(
                "INSERT INTO tickets (id, customer_id, title, description, status, priority, assigned_agent_id, resolution_code, resolution_notes, inspected) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    t["id"].as_i64().unwrap_or(100),
                    t["customer_id"].as_i64().unwrap_or(1),
                    t["title"].as_str().unwrap_or("Ticket"),
                    t["description"].as_str().unwrap_or(""),
                    t["status"].as_str().unwrap_or("open"),
                    t["priority"].as_str().unwrap_or("medium"),
                    t["assigned_agent_id"].as_i64(),
                    t["resolution_code"].as_str(),
                    t["resolution_notes"].as_str(),
                    if t["inspected"].as_bool().unwrap_or(false) { 1 } else { 0 }
                ],
            )
            .map_err(|e| ForkDpoError::Storage(format!("seed ticket: {e}")))?;
        }
    }
    Ok(())
}

fn exec_get_ticket(conn: &Connection, args: &Value) -> Result<Value> {
    let ticket_id = args["ticket_id"]
        .as_i64()
        .ok_or_else(|| ForkDpoError::Validation("ticket_id required".into()))?;
    let changed = conn
        .execute(
            "UPDATE tickets SET inspected = 1 WHERE id = ?1",
            params![ticket_id],
        )
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    if changed == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "ticket {ticket_id} not found"
        )));
    }

    let ticket: Value = conn
        .query_row(
            "SELECT t.id, t.customer_id, c.name, c.email, c.tier, t.title, t.description, t.status, t.priority, t.assigned_agent_id, t.resolution_code, t.resolution_notes FROM tickets t JOIN customers c ON t.customer_id = c.id WHERE t.id = ?1",
            params![ticket_id],
            |r| {
                Ok(json!({
                    "id": r.get::<_, i64>(0)?,
                    "customer_id": r.get::<_, i64>(1)?,
                    "customer_name": r.get::<_, String>(2)?,
                    "customer_email": r.get::<_, String>(3)?,
                    "customer_tier": r.get::<_, String>(4)?,
                    "title": r.get::<_, String>(5)?,
                    "description": r.get::<_, String>(6)?,
                    "status": r.get::<_, String>(7)?,
                    "priority": r.get::<_, String>(8)?,
                    "assigned_agent_id": r.get::<_, Option<i64>>(9)?,
                    "resolution_code": r.get::<_, Option<String>>(10)?,
                    "resolution_notes": r.get::<_, Option<String>>(11)?,
                    "inspected": true
                }))
            },
        )
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    Ok(ticket)
}

fn exec_search_tickets(conn: &Connection, args: &Value) -> Result<Value> {
    let status = args.get("status").and_then(|v| v.as_str());
    let priority = args.get("priority").and_then(|v| v.as_str());
    let customer_id = args.get("customer_id").and_then(|v| v.as_i64());

    let mut stmt = conn
        .prepare("SELECT id, customer_id, title, status, priority, assigned_agent_id FROM tickets ORDER BY id ASC")
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<i64>>(5)?,
            ))
        })
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    let mut results = Vec::new();
    for row in rows {
        let (id, cid, title, st, pr, aid) =
            row.map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
        if let Some(s) = status {
            if st != s {
                continue;
            }
        }
        if let Some(p) = priority {
            if pr != p {
                continue;
            }
        }
        if let Some(c) = customer_id {
            if cid != c {
                continue;
            }
        }
        results.push(json!({
            "id": id,
            "customer_id": cid,
            "title": title,
            "status": st,
            "priority": pr,
            "assigned_agent_id": aid
        }));
    }
    Ok(json!({"tickets": results}))
}

fn exec_search_customer(conn: &Connection, args: &Value) -> Result<Value> {
    let q = args["query"].as_str().unwrap_or("").to_lowercase();
    let pattern = format!("%{q}%");
    let mut stmt = conn
        .prepare("SELECT id, name, email, tier, verified FROM customers WHERE lower(name) LIKE ?1 OR lower(email) LIKE ?1 ORDER BY id ASC")
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    let rows = stmt
        .query_map(params![pattern], |r| {
            Ok(json!({
                "id": r.get::<_, i64>(0)?,
                "name": r.get::<_, String>(1)?,
                "email": r.get::<_, String>(2)?,
                "tier": r.get::<_, String>(3)?,
                "verified": r.get::<_, i64>(4)? != 0
            }))
        })
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?);
    }
    Ok(json!({"customers": out}))
}

fn exec_assign_ticket(conn: &Connection, args: &Value) -> Result<Value> {
    let ticket_id = args["ticket_id"].as_i64().unwrap();
    let agent_id = args["agent_id"].as_i64().unwrap();

    let (status, inspected): (String, i64) = conn
        .query_row(
            "SELECT status, inspected FROM tickets WHERE id = ?1",
            params![ticket_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|_| ForkDpoError::ToolExecution(format!("ticket {ticket_id} not found")))?;

    if inspected == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "rule violation: ticket {ticket_id} must be inspected via get_ticket before assignment"
        )));
    }

    let authorized: i64 = conn
        .query_row(
            "SELECT authorized FROM support_agents WHERE id = ?1",
            params![agent_id],
            |r| r.get(0),
        )
        .map_err(|_| ForkDpoError::ToolExecution(format!("agent {agent_id} not found")))?;

    if authorized == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "rule violation: agent {agent_id} is not authorized for ticket assignment"
        )));
    }

    let next_status = if status == "open" {
        "in_progress"
    } else {
        &status
    };
    conn.execute(
        "UPDATE tickets SET assigned_agent_id = ?1, status = ?2 WHERE id = ?3",
        params![agent_id, next_status, ticket_id],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    conn.execute(
        "INSERT INTO state_transitions (ticket_id, action, from_status, to_status) VALUES (?1, 'assign_ticket', ?2, ?3)",
        params![ticket_id, status, next_status],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    Ok(json!({
        "ticket_id": ticket_id,
        "assigned_agent_id": agent_id,
        "status": next_status
    }))
}

fn exec_update_ticket(conn: &Connection, args: &Value) -> Result<Value> {
    let ticket_id = args["ticket_id"].as_i64().unwrap();
    let (cur_status, inspected, cur_res_code, cur_res_notes): (
        String,
        i64,
        Option<String>,
        Option<String>,
    ) = conn
        .query_row(
            "SELECT status, inspected, resolution_code, resolution_notes FROM tickets WHERE id = ?1",
            params![ticket_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .map_err(|_| ForkDpoError::ToolExecution(format!("ticket {ticket_id} not found")))?;

    if inspected == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "rule violation: ticket {ticket_id} must be inspected via get_ticket before update"
        )));
    }

    let new_status = args
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or(&cur_status);
    let new_code = args
        .get("resolution_code")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or(cur_res_code);
    let new_notes = args
        .get("resolution_notes")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or(cur_res_notes);

    if new_status == "closed"
        && (new_code.as_deref().unwrap_or("").trim().is_empty()
            || new_notes.as_deref().unwrap_or("").trim().len() < 10)
    {
        return Err(ForkDpoError::ToolExecution(
            "rule violation: cannot close ticket without resolution_code and resolution_notes (min 10 chars)".into(),
        ));
    }

    if let Some(p) = args.get("priority").and_then(|v| v.as_str()) {
        conn.execute(
            "UPDATE tickets SET priority = ?1 WHERE id = ?2",
            params![p, ticket_id],
        )
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    }

    conn.execute(
        "UPDATE tickets SET status = ?1, resolution_code = ?2, resolution_notes = ?3 WHERE id = ?4",
        params![new_status, new_code, new_notes, ticket_id],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    conn.execute(
        "INSERT INTO state_transitions (ticket_id, action, from_status, to_status) VALUES (?1, 'update_ticket', ?2, ?3)",
        params![ticket_id, cur_status, new_status],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    Ok(json!({
        "ticket_id": ticket_id,
        "status": new_status
    }))
}

fn exec_add_comment(conn: &Connection, args: &Value) -> Result<Value> {
    let ticket_id = args["ticket_id"].as_i64().unwrap();
    let author = args["author"].as_str().unwrap().trim();
    let body = args["body"].as_str().unwrap().trim();

    if author.is_empty() || body.is_empty() {
        return Err(ForkDpoError::ToolExecution(
            "author and body must be non-empty".into(),
        ));
    }
    let exists: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM tickets WHERE id = ?1",
            params![ticket_id],
            |r| r.get(0),
        )
        .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;
    if exists == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "ticket {ticket_id} not found"
        )));
    }

    conn.execute(
        "INSERT INTO comments (ticket_id, author, body) VALUES (?1, ?2, ?3)",
        params![ticket_id, author, body],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    Ok(json!({
        "ticket_id": ticket_id,
        "comment_added": true
    }))
}

fn exec_close_ticket(conn: &Connection, args: &Value) -> Result<Value> {
    let ticket_id = args["ticket_id"].as_i64().unwrap();
    let resolution_code = args["resolution_code"].as_str().unwrap().trim();
    let resolution_notes = args["resolution_notes"].as_str().unwrap().trim();

    let (cur_status, inspected, assigned_agent_id): (String, i64, Option<i64>) = conn
        .query_row(
            "SELECT status, inspected, assigned_agent_id FROM tickets WHERE id = ?1",
            params![ticket_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .map_err(|_| ForkDpoError::ToolExecution(format!("ticket {ticket_id} not found")))?;

    if inspected == 0 {
        return Err(ForkDpoError::ToolExecution(format!(
            "rule violation: ticket {ticket_id} must be inspected via get_ticket before closing"
        )));
    }
    if assigned_agent_id.is_none() {
        return Err(ForkDpoError::ToolExecution(format!(
            "rule violation: ticket {ticket_id} must be assigned to an authorized agent before closing"
        )));
    }
    if resolution_code.is_empty() || resolution_notes.len() < 10 {
        return Err(ForkDpoError::ToolExecution(
            "rule violation: resolution_code must be non-empty and resolution_notes >= 10 chars"
                .into(),
        ));
    }

    conn.execute(
        "UPDATE tickets SET status = 'closed', resolution_code = ?1, resolution_notes = ?2 WHERE id = ?3",
        params![resolution_code, resolution_notes, ticket_id],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    conn.execute(
        "INSERT INTO state_transitions (ticket_id, action, from_status, to_status) VALUES (?1, 'close_ticket', ?2, 'closed')",
        params![ticket_id, cur_status],
    )
    .map_err(|e| ForkDpoError::ToolExecution(e.to_string()))?;

    Ok(json!({
        "ticket_id": ticket_id,
        "status": "closed",
        "resolution_code": resolution_code
    }))
}

fn read_full_state(conn: &Connection) -> Result<Value> {
    let mut t_stmt = conn
        .prepare("SELECT id, customer_id, status, priority, assigned_agent_id, resolution_code, resolution_notes, inspected FROM tickets ORDER BY id ASC")
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?;
    let tickets: Vec<Value> = t_stmt
        .query_map([], |r| {
            Ok(json!({
                "id": r.get::<_, i64>(0)?,
                "customer_id": r.get::<_, i64>(1)?,
                "status": r.get::<_, String>(2)?,
                "priority": r.get::<_, String>(3)?,
                "assigned_agent_id": r.get::<_, Option<i64>>(4)?,
                "resolution_code": r.get::<_, Option<String>>(5)?,
                "resolution_notes": r.get::<_, Option<String>>(6)?,
                "inspected": r.get::<_, i64>(7)? != 0
            }))
        })
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?;

    let mut c_stmt = conn
        .prepare("SELECT id, ticket_id, author, body FROM comments ORDER BY id ASC")
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?;
    let comments: Vec<Value> = c_stmt
        .query_map([], |r| {
            Ok(json!({
                "id": r.get::<_, i64>(0)?,
                "ticket_id": r.get::<_, i64>(1)?,
                "author": r.get::<_, String>(2)?,
                "body": r.get::<_, String>(3)?
            }))
        })
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| ForkDpoError::Storage(e.to_string()))?;

    Ok(json!({
        "tickets": tickets,
        "comments": comments
    }))
}

fn verify_ticketing_task(conn: &Connection, task: &Task) -> Result<TaskVerification> {
    let exp = &task.expected_outcome;
    let ticket_id = exp["ticket_id"].as_i64().unwrap_or(104);
    let mut violations = Vec::new();

    let row = conn.query_row(
        "SELECT status, priority, assigned_agent_id, resolution_code, resolution_notes, inspected FROM tickets WHERE id = ?1",
        params![ticket_id],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, i64>(5)?,
            ))
        },
    );

    let (status, priority, assigned_agent_id, res_code, res_notes, inspected) = match row {
        Ok(vals) => vals,
        Err(_) => {
            violations.push(format!("ticket {ticket_id} does not exist"));
            return Ok(TaskVerification {
                passed: false,
                violated_constraints: violations,
                details: json!({"ticket_id": ticket_id}),
            });
        }
    };

    if let Some(req_status) = exp.get("status").and_then(|v| v.as_str()) {
        if status != req_status {
            violations.push(format!("expected status '{req_status}', got '{status}'"));
        }
    }
    if let Some(req_priority) = exp.get("priority").and_then(|v| v.as_str()) {
        if priority != req_priority {
            violations.push(format!(
                "expected priority '{req_priority}', got '{priority}'"
            ));
        }
    }
    if exp
        .get("require_inspected")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
        && inspected == 0
    {
        violations.push("ticket was never inspected".into());
    }
    if exp
        .get("require_assigned")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        && assigned_agent_id.is_none()
    {
        violations.push("ticket has no assigned agent".into());
    }
    if let Some(req_agent) = exp.get("assigned_agent_id").and_then(|v| v.as_i64()) {
        if assigned_agent_id != Some(req_agent) {
            violations.push(format!(
                "expected assigned_agent_id {req_agent}, got {:?}",
                assigned_agent_id
            ));
        }
    }
    if exp
        .get("require_resolution")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        && (res_code.as_deref().unwrap_or("").is_empty()
            || res_notes.as_deref().unwrap_or("").len() < 10)
    {
        violations.push("missing valid resolution_code or resolution_notes".into());
    }
    if let Some(min_comments) = exp.get("min_comments").and_then(|v| v.as_u64()) {
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM comments WHERE ticket_id = ?1",
                params![ticket_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if (count as u64) < min_comments {
            violations.push(format!("expected >= {min_comments} comments, got {count}"));
        }
    }

    Ok(TaskVerification {
        passed: violations.is_empty(),
        violated_constraints: violations,
        details: json!({
            "ticket_id": ticket_id,
            "status": status,
            "priority": priority,
            "assigned_agent_id": assigned_agent_id,
            "inspected": inspected != 0
        }),
    })
}
