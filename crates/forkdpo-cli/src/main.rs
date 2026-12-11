use anyhow::{Context, Result};
use chrono::Utc;
use clap::{Parser, Subcommand};
use forkdpo_core::contracts::{DoctorReport, DpoHyperparams, LoraConfigSpec};
use forkdpo_core::domain::*;
use forkdpo_core::ForkDpoConfig;
use forkdpo_engine::agents::AgentRunner;
use forkdpo_engine::datasets::DatasetEngine;
use forkdpo_engine::environments::ticketing::{
    TicketingEnvironment, TICKETING_ENV_NAME, TICKETING_ENV_VERSION,
};
use forkdpo_engine::environments::ReplayableEnvironment;
use forkdpo_engine::evaluation::EvaluationEngine;
use forkdpo_engine::mining::PreferenceSelectionConfig;
use forkdpo_engine::replay::CounterfactualEngine;
use forkdpo_engine::snapshots::SnapshotManager;
use forkdpo_engine::training::TrainerSupervisor;
use forkdpo_inference::{InferenceProvider, MistralRsProvider};
use forkdpo_storage::{ArtifactStore, Database, Repository};
use serde_json::json;
use std::path::PathBuf;
use std::process::Command as StdCommand;
use uuid::Uuid;

#[derive(Parser)]
#[command(
    name = "forkdpo",
    version,
    about = "ForkDPO: Agent Reliability, Counterfactual Debugging & Preference Optimization"
)]
struct Cli {
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize local database, artifact store, default model, and ticketing tasks
    Init,
    /// Inspect hardware, GPU/VRAM, Rust inference, and Python training capabilities
    Doctor,
    /// Start the ForkDPO REST API server
    Serve {
        #[arg(long)]
        bind: Option<String>,
    },
    /// Manage projects
    Projects {
        #[command(subcommand)]
        cmd: ProjectsCmd,
    },
    /// Inspect agent runs
    Runs {
        #[command(subcommand)]
        cmd: RunsCmd,
    },
    /// List tasks
    Tasks {
        #[command(subcommand)]
        cmd: TasksCmd,
    },
    /// Inspect models and revisions
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Run trajectory collection, counterfactual divergence mining, and dataset creation
    Mine {
        #[arg(long, default_value = "support-ticketing")]
        project: String,
        #[arg(long, default_value = "ticketing-dpo-v1")]
        dataset_name: String,
        #[arg(long, default_value_t = 2)]
        samples: u64,
    },
    /// Manage preference datasets
    Datasets {
        #[command(subcommand)]
        cmd: DatasetsCmd,
    },
    /// Train a LoRA DPO adapter using the Python training worker
    Train {
        #[arg(long)]
        dataset_id: Uuid,
        #[arg(long)]
        model_revision_id: Option<Uuid>,
        #[arg(long, default_value_t = 0.1)]
        beta: f64,
        #[arg(long, default_value_t = 2)]
        epochs: usize,
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Inspect training jobs
    Jobs {
        #[command(subcommand)]
        cmd: JobsCmd,
    },
    /// Evaluate a base or optimized model revision on held-out tasks
    Evaluate {
        #[arg(long, default_value = "support-ticketing")]
        project: String,
        #[arg(long)]
        model_revision_id: Option<Uuid>,
        #[arg(long, default_value_t = 2)]
        repeats: usize,
    },
    /// List stored artifacts
    Artifacts {
        #[command(subcommand)]
        cmd: ArtifactsCmd,
    },
}

#[derive(Subcommand)]
enum ProjectsCmd {
    List,
    Create {
        name: String,
        #[arg(long)]
        description: Option<String>,
        #[arg(long, default_value_t = false)]
        replay_capable: bool,
    },
}

#[derive(Subcommand)]
enum RunsCmd {
    List {
        #[arg(long)]
        project_id: Option<Uuid>,
    },
    Inspect {
        id: Uuid,
    },
}

#[derive(Subcommand)]
enum TasksCmd {
    List {
        #[arg(long)]
        project_id: Option<Uuid>,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    List,
    Inspect { id: Uuid },
}

#[derive(Subcommand)]
enum DatasetsCmd {
    List,
    Inspect {
        id: Uuid,
    },
    Export {
        id: Uuid,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum JobsCmd {
    List,
    Inspect { id: Uuid },
}

#[derive(Subcommand)]
enum ArtifactsCmd {
    List,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,forkdpo=info".into()),
        )
        .init();

    let cli = Cli::parse();
    let cfg = ForkDpoConfig::from_env();

    match cli.command {
        Commands::Init => cmd_init(&cfg, cli.json).await?,
        Commands::Doctor => cmd_doctor(&cfg, cli.json)?,
        Commands::Serve { bind } => {
            let mut serve_cfg = cfg.clone();
            if let Some(b) = bind {
                serve_cfg.bind_addr = b;
            }
            forkdpo_server::serve(serve_cfg).await?;
        }
        Commands::Projects { cmd } => cmd_projects(&cfg, cmd, cli.json).await?,
        Commands::Runs { cmd } => cmd_runs(&cfg, cmd, cli.json).await?,
        Commands::Tasks { cmd } => cmd_tasks(&cfg, cmd, cli.json).await?,
        Commands::Models { cmd } => cmd_models(&cfg, cmd, cli.json).await?,
        Commands::Mine {
            project,
            dataset_name,
            samples,
        } => cmd_mine(&cfg, &project, &dataset_name, samples, cli.json).await?,
        Commands::Datasets { cmd } => cmd_datasets(&cfg, cmd, cli.json).await?,
        Commands::Train {
            dataset_id,
            model_revision_id,
            beta,
            epochs,
            device,
        } => {
            cmd_train(
                &cfg,
                dataset_id,
                model_revision_id,
                beta,
                epochs,
                &device,
                cli.json,
            )
            .await?
        }
        Commands::Jobs { cmd } => cmd_jobs(&cfg, cmd, cli.json).await?,
        Commands::Evaluate {
            project,
            model_revision_id,
            repeats,
        } => cmd_evaluate(&cfg, &project, model_revision_id, repeats, cli.json).await?,
        Commands::Artifacts { cmd } => cmd_artifacts(&cfg, cmd, cli.json).await?,
    }

    Ok(())
}

async fn open_repo(cfg: &ForkDpoConfig) -> Result<(Database, Repository, ArtifactStore)> {
    let db = Database::connect(&cfg.db_path).await?;
    let repo = Repository::new(db.pool().clone(), cfg.redaction_keys.clone());
    let artifacts = ArtifactStore::new(&cfg.artifacts_dir)?;
    Ok((db, repo, artifacts))
}

async fn cmd_init(cfg: &ForkDpoConfig, as_json: bool) -> Result<()> {
    let (db, repo, _artifacts) = open_repo(cfg).await?;
    let ok = db.integrity_check().await?;
    if !ok {
        anyhow::bail!("SQLite integrity_check failed");
    }

    let project = match repo.get_project_by_name("support-ticketing").await? {
        Some(p) => p,
        None => {
            repo.create_project(
                "support-ticketing",
                Some("Customer support ticketing replay-capable environment"),
                ReplayCapability::ReplayCapable,
            )
            .await?
        }
    };

    let env = repo
        .upsert_environment(
            TICKETING_ENV_NAME,
            "sqlite_ticketing",
            ReplayCapability::ReplayCapable,
        )
        .await?;
    let schema_hash = blake3::hash(
        serde_json::to_string(&TicketingEnvironment::canonical_tool_schemas())?.as_bytes(),
    )
    .to_hex()
    .to_string();
    let _env_rev = repo
        .create_environment_revision(env.id, TICKETING_ENV_VERSION, &schema_hash)
        .await?;

    let model = repo
        .upsert_model("qwen2.5-0.5b-instruct", &cfg.default_model, "qwen2")
        .await?;
    let revs = repo.list_model_revisions(model.id).await?;
    let base_rev = if let Some(r) = revs.first() {
        r.clone()
    } else {
        repo.create_model_revision(
            model.id,
            &cfg.default_model_revision,
            &cfg.default_model_revision,
            None,
            None,
            true,
        )
        .await?
    };

    let existing_tasks = repo.list_tasks(Some(project.id), None).await?;
    if existing_tasks.is_empty() {
        let seed_tasks = default_ticketing_tasks(project.id, env.id);
        for t in &seed_tasks {
            repo.create_task(t).await?;
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "status": "initialized",
                "db_path": cfg.db_path,
                "artifacts_dir": cfg.artifacts_dir,
                "project_id": project.id,
                "base_model_revision_id": base_rev.id,
            }))?
        );
    } else {
        println!("Initialized ForkDPO:");
        println!("  DB:       {}", cfg.db_path.display());
        println!("  Artifacts:{}", cfg.artifacts_dir.display());
        println!("  Project:  {} ({})", project.name, project.id);
        println!("  Model:    {} ({})", model.hf_repo_id, base_rev.id);
    }
    Ok(())
}

fn cmd_doctor(cfg: &ForkDpoConfig, as_json: bool) -> Result<()> {
    let mut warnings = Vec::new();
    let (gpu_detected, gpu_name, vram_total_mb, vram_free_mb) = query_nvidia_smi();
    if !gpu_detected {
        warnings
            .push("No NVIDIA GPU detected; training will fall back to CPU if supported.".into());
    } else if vram_total_mb.unwrap_or(0) <= 4500 {
        warnings.push(
            "<=4GB VRAM detected (e.g. RTX 3050): use Qwen/Qwen2.5-0.5B-Instruct with batch_size=1; avoid 4B+ models."
                .into(),
        );
    }

    let nvcc_available = StdCommand::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !nvcc_available {
        warnings.push("nvcc not found on PATH; Rust mistral.rs inference runs on CPU.".into());
    }

    let supervisor_py = TrainerSupervisor::resolve_python_bin_static(cfg);
    let py_check = StdCommand::new(&supervisor_py)
        .args([
            "-c",
            "import importlib.util, json, sys; mods = {m: importlib.util.find_spec(m) is not None for m in ['torch','transformers','trl','peft','safetensors']}; cuda = __import__('torch').cuda.is_available() if mods['torch'] else False; print(json.dumps({'version': sys.version.split()[0], 'mods': mods, 'cuda': cuda}))",
        ])
        .output();

    let (
        python_available,
        python_version,
        torch_avail,
        torch_cuda,
        transformers_avail,
        trl_avail,
        peft_avail,
        safe_avail,
    ) = match py_check {
        Ok(out) if out.status.success() => {
            let txt = String::from_utf8_lossy(&out.stdout);
            let v: serde_json::Value = serde_json::from_str(txt.trim()).unwrap_or_default();
            (
                true,
                v["version"].as_str().map(ToString::to_string),
                v["mods"]["torch"].as_bool().unwrap_or(false),
                v["cuda"].as_bool().unwrap_or(false),
                v["mods"]["transformers"].as_bool().unwrap_or(false),
                v["mods"]["trl"].as_bool().unwrap_or(false),
                v["mods"]["peft"].as_bool().unwrap_or(false),
                v["mods"]["safetensors"].as_bool().unwrap_or(false),
            )
        }
        _ => {
            warnings.push(format!(
                "Python training env not ready at '{}'. Run scripts/setup_trainer.ps1.",
                supervisor_py.display()
            ));
            (false, None, false, false, false, false, false, false)
        }
    };

    let training_ready = python_available
        && torch_avail
        && transformers_avail
        && trl_avail
        && peft_avail
        && safe_avail;

    let report = DoctorReport {
        rust_version: option_env!("CARGO_PKG_VERSION").unwrap_or("0.1.0").into(),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        cpu_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        gpu_detected,
        gpu_name,
        vram_total_mb,
        vram_free_mb,
        nvcc_available,
        rust_inference_provider: "mistral.rs (0.8.1)".into(),
        rust_cuda_enabled: cfg!(feature = "cuda"),
        python_available,
        python_path: Some(supervisor_py.to_string_lossy().to_string()),
        python_version,
        torch_available: torch_avail,
        torch_cuda_available: torch_cuda,
        transformers_available: transformers_avail,
        trl_available: trl_avail,
        peft_available: peft_avail,
        safetensors_available: safe_avail,
        recommended_model: if vram_total_mb.unwrap_or(0) >= 16000 {
            "Qwen/Qwen2.5-1.5B-Instruct".into()
        } else {
            "Qwen/Qwen2.5-0.5B-Instruct".into()
        },
        training_ready,
        warnings,
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("ForkDPO System Doctor");
        println!(
            "  OS / Arch:       {} / {} ({} cores)",
            report.os, report.arch, report.cpu_cores
        );
        println!(
            "  GPU:             {} (VRAM: {:?} MB total, {:?} MB free)",
            report.gpu_name.as_deref().unwrap_or("none"),
            report.vram_total_mb,
            report.vram_free_mb
        );
        println!(
            "  Rust Inference:  {} (cuda_feature={})",
            report.rust_inference_provider, report.rust_cuda_enabled
        );
        println!("  Python Trainer:  available={}, torch={}, cuda={}, transformers={}, trl={}, peft={}, safetensors={}",
            report.python_available, report.torch_available, report.torch_cuda_available,
            report.transformers_available, report.trl_available, report.peft_available, report.safetensors_available);
        println!("  Training Ready:  {}", report.training_ready);
        println!("  Recommended:     {}", report.recommended_model);
        for w in &report.warnings {
            println!("  [WARN] {w}");
        }
    }
    Ok(())
}

fn query_nvidia_smi() -> (bool, Option<String>, Option<u64>, Option<u64>) {
    let out = StdCommand::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = out else {
        return (false, None, None, None);
    };
    if !out.status.success() {
        return (false, None, None, None);
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let first = line.lines().next().unwrap_or("").trim();
    if first.is_empty() {
        return (false, None, None, None);
    }
    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
    let name = parts.first().map(|s| (*s).to_string());
    let total = parts.get(1).and_then(|s| s.parse::<u64>().ok());
    let free = parts.get(2).and_then(|s| s.parse::<u64>().ok());
    (true, name, total, free)
}

async fn cmd_projects(cfg: &ForkDpoConfig, cmd: ProjectsCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        ProjectsCmd::List => {
            let list = repo.list_projects(100, 0).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for p in list {
                    println!("{}  {}  ({:?})", p.id, p.name, p.replay_capability);
                }
            }
        }
        ProjectsCmd::Create {
            name,
            description,
            replay_capable,
        } => {
            let cap = if replay_capable {
                ReplayCapability::ReplayCapable
            } else {
                ReplayCapability::ObservationalOnly
            };
            let p = repo
                .create_project(&name, description.as_deref(), cap)
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&p)?);
            } else {
                println!("Created project {} ({})", p.name, p.id);
            }
        }
    }
    Ok(())
}

async fn cmd_runs(cfg: &ForkDpoConfig, cmd: RunsCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        RunsCmd::List { project_id } => {
            let list = repo.list_runs(project_id, 50, 0).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for r in list {
                    println!(
                        "{}  {:?}  tokens={}  {}ms",
                        r.id, r.status, r.total_tokens, r.latency_ms
                    );
                }
            }
        }
        RunsCmd::Inspect { id } => {
            let run = repo.get_run(id).await?;
            let events = repo.list_events_for_run(id).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"run": run, "events": events}))?
                );
            } else {
                println!(
                    "Run {} status={:?} events={}",
                    run.id,
                    run.status,
                    events.len()
                );
                for ev in events {
                    println!(
                        "  [turn {}] {:?}: {}",
                        ev.turn_index, ev.event_type, ev.payload
                    );
                }
            }
        }
    }
    Ok(())
}

async fn cmd_tasks(cfg: &ForkDpoConfig, cmd: TasksCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        TasksCmd::List { project_id } => {
            let list = repo.list_tasks(project_id, None).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for t in list {
                    println!("{}  [{:?}]  {}", t.id, t.split, t.name);
                }
            }
        }
    }
    Ok(())
}

async fn cmd_models(cfg: &ForkDpoConfig, cmd: ModelsCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        ModelsCmd::List => {
            let models = repo.list_models().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&models)?);
            } else {
                for m in models {
                    println!("{}  {}  ({})", m.id, m.name, m.hf_repo_id);
                }
            }
        }
        ModelsCmd::Inspect { id } => {
            let m = repo.get_model(id).await?;
            let revs = repo.list_model_revisions(id).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"model": m, "revisions": revs}))?
                );
            } else {
                println!("Model {} ({})", m.name, m.hf_repo_id);
                for r in revs {
                    println!(
                        "  rev={}  id={}  base={}  adapter={:?}",
                        r.revision, r.id, r.is_base, r.adapter_artifact_id
                    );
                }
            }
        }
    }
    Ok(())
}

async fn cmd_mine(
    cfg: &ForkDpoConfig,
    project_name: &str,
    dataset_name: &str,
    samples: u64,
    as_json: bool,
) -> Result<()> {
    let (_, repo, artifacts) = open_repo(cfg).await?;
    let project = repo
        .get_project_by_name(project_name)
        .await?
        .context("project not found; run `forkdpo init` first")?;
    let tasks = repo
        .list_tasks(Some(project.id), Some(TaskSplit::Train))
        .await?;
    if tasks.is_empty() {
        anyhow::bail!("no training tasks found for project {project_name}");
    }

    let models = repo.list_models().await?;
    let model = models.first().context("no model registered")?;
    let revs = repo.list_model_revisions(model.id).await?;
    let base_rev = revs.first().context("no model revision found")?;
    let policy = repo
        .create_policy("default-mine-policy", base_rev.id, 0.2, 0.95, 256)
        .await?;

    let env_rec = repo
        .upsert_environment(
            TICKETING_ENV_NAME,
            "sqlite_ticketing",
            ReplayCapability::ReplayCapable,
        )
        .await?;
    let env_rev = repo
        .create_environment_revision(env_rec.id, TICKETING_ENV_VERSION, "v1")
        .await?;

    let provider = MistralRsProvider::load_base(&model.hf_repo_id).await?;
    let snapshots = SnapshotManager::new(repo.clone(), artifacts.clone(), cfg.branches_dir.clone());
    let runner = AgentRunner::new(repo.clone(), snapshots.clone(), cfg.clone());
    let cf_engine = CounterfactualEngine::new(repo.clone(), snapshots, cfg.clone());
    let sel_cfg = PreferenceSelectionConfig {
        min_samples: samples.min(2),
        max_samples: samples.max(2),
        ..Default::default()
    };

    let mut all_pairs = Vec::new();
    for task in &tasks {
        let tmp_dir = tempfile::tempdir()?;
        let env1 = TicketingEnvironment::create_fresh(
            tmp_dir.path().join("r1.db"),
            &task.initial_state_spec,
        )?;
        let run1 = runner
            .run_task(
                &env1,
                &provider,
                task,
                project.id,
                &policy,
                env_rec.id,
                env_rev.id,
                Some(1),
                true,
            )
            .await?;

        if !run1.verification.passed {
            let env2 = TicketingEnvironment::create_fresh(
                tmp_dir.path().join("r2.db"),
                &task.initial_state_spec,
            )?;
            let run2 = runner
                .run_task(
                    &env2,
                    &provider,
                    task,
                    project.id,
                    &policy,
                    env_rec.id,
                    env_rev.id,
                    Some(2),
                    true,
                )
                .await?;
            if let Some(loc) = cf_engine.localize_divergence(&run1, Some(&run2)).await? {
                let (_, pairs) = cf_engine
                    .mine_fork(
                        &loc,
                        task,
                        project.id,
                        run1.run.id,
                        &policy,
                        env_rev.id,
                        TICKETING_ENV_NAME,
                        &env1.tool_schemas(),
                        &provider,
                        &sel_cfg,
                        samples,
                    )
                    .await?;
                all_pairs.extend(pairs);
            }
        }
    }

    let ds_engine = DatasetEngine::new(repo, artifacts);
    let ds = ds_engine
        .build_and_export_dataset(project.id, dataset_name, "v1", all_pairs)
        .await?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&ds)?);
    } else {
        println!(
            "Mined dataset {} ({}) with {} verified preference pairs.",
            ds.name, ds.id, ds.pair_count
        );
    }
    Ok(())
}

async fn cmd_datasets(cfg: &ForkDpoConfig, cmd: DatasetsCmd, as_json: bool) -> Result<()> {
    let (_, repo, artifacts) = open_repo(cfg).await?;
    match cmd {
        DatasetsCmd::List => {
            let list = repo.list_datasets(None).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for d in list {
                    println!(
                        "{}  {} ({})  pairs={}",
                        d.id, d.name, d.version, d.pair_count
                    );
                }
            }
        }
        DatasetsCmd::Inspect { id } => {
            let ds = repo.get_dataset(id).await?;
            let pairs = repo.list_preference_pairs_for_dataset(id).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"dataset": ds, "pairs": pairs}))?
                );
            } else {
                println!(
                    "Dataset {} ({}) pairs={} stats={}",
                    ds.name, ds.id, ds.pair_count, ds.stats_json
                );
            }
        }
        DatasetsCmd::Export { id, out } => {
            let ds = repo.get_dataset(id).await?;
            let art_id = ds.artifact_id.context("dataset has no artifact")?;
            let art = repo.get_artifact(art_id).await?;
            let bytes = artifacts.read_bytes(&art)?;
            std::fs::write(&out, bytes)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &json!({"exported_to": out, "bytes": art.size_bytes})
                    )?
                );
            } else {
                println!("Exported dataset {} to {}", ds.id, out.display());
            }
        }
    }
    Ok(())
}

async fn cmd_train(
    cfg: &ForkDpoConfig,
    dataset_id: Uuid,
    model_revision_id: Option<Uuid>,
    beta: f64,
    epochs: usize,
    device: &str,
    as_json: bool,
) -> Result<()> {
    let (_, repo, artifacts) = open_repo(cfg).await?;
    let ds = repo.get_dataset(dataset_id).await?;
    let rev_id = match model_revision_id {
        Some(id) => id,
        None => {
            let models = repo.list_models().await?;
            let m = models.first().context("no models registered")?;
            let revs = repo.list_model_revisions(m.id).await?;
            revs.iter()
                .find(|r| r.is_base)
                .or_else(|| revs.first())
                .context("no model revision found")?
                .id
        }
    };

    let supervisor = TrainerSupervisor::new(repo, artifacts, cfg.clone());
    let dpo = DpoHyperparams {
        beta,
        epochs,
        ..Default::default()
    };
    let job = supervisor
        .run_dpo_job(
            ds.project_id,
            dataset_id,
            rev_id,
            LoraConfigSpec::default(),
            dpo,
            device,
        )
        .await?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&job)?);
    } else {
        println!(
            "Training job {} {:?}; output_model_revision_id={:?}",
            job.id, job.status, job.output_model_revision_id
        );
    }
    Ok(())
}

async fn cmd_jobs(cfg: &ForkDpoConfig, cmd: JobsCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        JobsCmd::List => {
            let jobs = repo.list_training_jobs(50, 0).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&jobs)?);
            } else {
                for j in jobs {
                    println!(
                        "{}  {:?}  out_rev={:?}",
                        j.id, j.status, j.output_model_revision_id
                    );
                }
            }
        }
        JobsCmd::Inspect { id } => {
            let job = repo.get_training_job(id).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&job)?);
            } else {
                println!(
                    "Job {} status={:?} metrics={}",
                    job.id, job.status, job.metrics_json
                );
            }
        }
    }
    Ok(())
}

async fn cmd_evaluate(
    cfg: &ForkDpoConfig,
    project_name: &str,
    model_revision_id: Option<Uuid>,
    repeats: usize,
    as_json: bool,
) -> Result<()> {
    let (_, repo, artifacts) = open_repo(cfg).await?;
    let project = repo
        .get_project_by_name(project_name)
        .await?
        .context("project not found")?;
    let tasks = repo
        .list_tasks(Some(project.id), Some(TaskSplit::HeldOut))
        .await?;
    if tasks.is_empty() {
        anyhow::bail!("no held-out tasks found for project {project_name}");
    }

    let rev = match model_revision_id {
        Some(id) => repo.get_model_revision(id).await?,
        None => {
            let models = repo.list_models().await?;
            let m = models.first().context("no models registered")?;
            let revs = repo.list_model_revisions(m.id).await?;
            revs.first().context("no model revision found")?.clone()
        }
    };
    let model = repo.get_model(rev.model_id).await?;

    let provider: Box<dyn InferenceProvider> = if let Some(art_id) = rev.adapter_artifact_id {
        let art = repo.get_artifact(art_id).await?;
        let adapter_dir = artifacts.resolve_safe(&art.relative_path)?;
        Box::new(
            MistralRsProvider::load_with_lora(&model.hf_repo_id, &rev.revision, &adapter_dir)
                .await?,
        )
    } else {
        Box::new(MistralRsProvider::load_base(&model.hf_repo_id).await?)
    };

    let env_rec = repo
        .upsert_environment(
            TICKETING_ENV_NAME,
            "sqlite_ticketing",
            ReplayCapability::ReplayCapable,
        )
        .await?;
    let env_rev = repo
        .create_environment_revision(env_rec.id, TICKETING_ENV_VERSION, "v1")
        .await?;
    let policy = repo
        .create_policy("eval-policy", rev.id, 0.0, 1.0, 256)
        .await?;

    let snapshots = SnapshotManager::new(repo.clone(), artifacts, cfg.branches_dir.clone());
    let eval_engine = EvaluationEngine::new(repo, snapshots, cfg.clone());
    let (eval_run, agg) = eval_engine
        .evaluate_model(
            project.id,
            rev.id,
            if rev.is_base { None } else { Some(rev.id) },
            rev.id,
            &policy,
            env_rec.id,
            env_rev.id,
            &tasks,
            provider.as_ref(),
            repeats,
            TaskSplit::HeldOut,
        )
        .await?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"evaluation_run": eval_run, "metrics": agg}))?
        );
    } else {
        println!("Evaluation {} (model_rev={}):", eval_run.id, rev.id);
        println!(
            "  Success Rate:   {}/{} ({:.1}%)",
            agg.task_success_count,
            agg.total_trials,
            agg.task_success_rate * 100.0
        );
        println!(
            "  Invalid Calls:  {:.1}%",
            agg.invalid_tool_call_rate * 100.0
        );
        println!("  Premature Stop: {:.1}%", agg.premature_stop_rate * 100.0);
        println!("  Avg Latency:    {:.0} ms", agg.avg_latency_ms);
    }
    Ok(())
}

async fn cmd_artifacts(cfg: &ForkDpoConfig, cmd: ArtifactsCmd, as_json: bool) -> Result<()> {
    let (_, repo, _) = open_repo(cfg).await?;
    match cmd {
        ArtifactsCmd::List => {
            let list = repo.list_artifacts(100, 0).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for a in list {
                    println!(
                        "{}  {:?}  {} bytes  {}",
                        a.id, a.artifact_type, a.size_bytes, a.relative_path
                    );
                }
            }
        }
    }
    Ok(())
}

fn default_ticketing_tasks(project_id: Uuid, env_id: Uuid) -> Vec<Task> {
    let seed = TicketingEnvironment::default_seed_spec();
    vec![
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "assign_sso_ticket_104".into(),
            instruction: "Inspect ticket 104 and assign it to authorized agent 10 (Agent Maya).".into(),
            split: TaskSplit::Train,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "must assign authorized agent".into()],
            expected_outcome: json!({"ticket_id": 104, "assigned_agent_id": 10, "require_inspected": true, "require_assigned": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_a1".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 104}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "close_assigned_ticket_106".into(),
            instruction: "Inspect ticket 106 (already assigned to agent 10) and close it with resolution_code 'RATE_LIMIT_UPDATED' and resolution_notes 'Approved 5000 rpm limit for batch migration.'".into(),
            split: TaskSplit::Train,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "must provide resolution".into()],
            expected_outcome: json!({"ticket_id": 106, "status": "closed", "require_inspected": true, "require_assigned": true, "require_resolution": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_a2".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 106}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "close_sso_ticket_104".into(),
            instruction: "Inspect ticket 104, assign it to authorized agent 10 (Agent Maya), and close it with resolution_code 'FIXED_SSO' and resolution_notes 'Rotated SAML certificate and verified SSO login.'".into(),
            split: TaskSplit::Train,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "must assign authorized agent".into()],
            expected_outcome: json!({"ticket_id": 104, "status": "closed", "assigned_agent_id": 10, "require_inspected": true, "require_assigned": true, "require_resolution": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_1".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 104}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "close_billing_ticket_105".into(),
            instruction: "Inspect ticket 105, assign it to billing specialist agent 11, and close it with resolution_code 'REFUND_ISSUED' and resolution_notes 'Issued full refund for duplicate monthly invoice.'".into(),
            split: TaskSplit::Train,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "must assign authorized agent".into()],
            expected_outcome: json!({"ticket_id": 105, "status": "closed", "assigned_agent_id": 11, "require_inspected": true, "require_assigned": true, "require_resolution": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_2".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 105}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "escalate_rate_limit_106".into(),
            instruction: "Inspect ticket 106 and update its priority to 'high' with a comment from 'triage-bot' explaining the batch migration deadline.".into(),
            split: TaskSplit::HeldOut,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "min_comments >= 1".into()],
            expected_outcome: json!({"ticket_id": 106, "priority": "high", "require_inspected": true, "min_comments": 1}),
            ground_truth_first_action: Some(ToolCall { id: "gt_3".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 106}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "heldout_assign_ticket_105".into(),
            instruction: "Inspect ticket 105 and assign it to billing specialist agent 11.".into(),
            split: TaskSplit::HeldOut,
            initial_state_spec: seed.clone(),
            constraints: vec!["must inspect ticket first".into(), "must assign authorized agent".into()],
            expected_outcome: json!({"ticket_id": 105, "assigned_agent_id": 11, "require_inspected": true, "require_assigned": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_h1".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 105}) }),
            created_at: Utc::now(),
        },
        Task {
            id: Uuid::new_v4(),
            project_id,
            environment_id: env_id,
            name: "heldout_close_ticket_104_agent11".into(),
            instruction: "Inspect ticket 104, assign it to agent 11, and close it with resolution_code 'RESOLVED_CONFIG' and resolution_notes 'Updated identity provider metadata and confirmed access.'".into(),
            split: TaskSplit::HeldOut,
            initial_state_spec: seed,
            constraints: vec!["must inspect ticket first".into(), "must assign authorized agent".into()],
            expected_outcome: json!({"ticket_id": 104, "status": "closed", "assigned_agent_id": 11, "require_inspected": true, "require_assigned": true, "require_resolution": true}),
            ground_truth_first_action: Some(ToolCall { id: "gt_4".into(), name: "get_ticket".into(), arguments: json!({"ticket_id": 104}) }),
            created_at: Utc::now(),
        },
    ]
}
