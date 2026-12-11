# Cross-Language Contracts (v1.0.0)

`CONTRACT_VERSION = "1.0.0"` is enforced by both:
- Rust: `forkdpo_core::contracts::CONTRACT_VERSION`
- Python: `forkdpo_trainer.CONTRACT_VERSION`

Files:
- `TrainingManifest`: Rust -> Python trainer job input
- `PreferenceDatasetRow`: Rust JSONL export -> Python DPO trainer input
- `TrainingProgressEvent`: Python JSONL stream -> Rust `training_events`
- `TrainingResultManifest`: Python trainer output -> Rust `TrainerSupervisor`
