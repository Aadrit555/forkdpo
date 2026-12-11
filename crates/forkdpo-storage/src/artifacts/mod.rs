use chrono::Utc;
use forkdpo_core::domain::{Artifact, ArtifactType};
use forkdpo_core::{ForkDpoError, Result};
use serde_json::Value;
use std::path::{Component, Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ArtifactStore {
    root: PathBuf,
}

impl ArtifactStore {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)
            .map_err(|e| ForkDpoError::Storage(format!("create artifacts dir: {e}")))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves a relative path safely within the artifact root, rejecting path traversal.
    pub fn resolve_safe(&self, relative_path: &str) -> Result<PathBuf> {
        let rel = Path::new(relative_path);
        for comp in rel.components() {
            match comp {
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(ForkDpoError::Security(format!(
                        "path traversal rejected: {relative_path}"
                    )));
                }
                _ => {}
            }
        }
        Ok(self.root.join(rel))
    }

    /// Atomically writes bytes to a temporary file, computes BLAKE3 hash, and publishes to content-addressed path.
    pub fn write_bytes(
        &self,
        artifact_type: ArtifactType,
        bytes: &[u8],
        ext: &str,
        source_config: Value,
        parent_artifact_id: Option<Uuid>,
    ) -> Result<Artifact> {
        let hash = blake3::hash(bytes).to_hex().to_string();
        let subdir = format!("{:?}", artifact_type).to_lowercase();
        let dir = self.root.join(&subdir);
        std::fs::create_dir_all(&dir)
            .map_err(|e| ForkDpoError::Storage(format!("create subdir: {e}")))?;

        let filename = if ext.is_empty() {
            hash.clone()
        } else {
            format!("{hash}.{ext}")
        };
        let relative_path = format!("{subdir}/{filename}");
        let final_path = self.resolve_safe(&relative_path)?;

        if !final_path.exists() {
            let mut tmp = tempfile::NamedTempFile::new_in(&dir)
                .map_err(|e| ForkDpoError::Storage(format!("create temp artifact: {e}")))?;
            use std::io::Write;
            tmp.write_all(bytes)
                .map_err(|e| ForkDpoError::Storage(format!("write temp artifact: {e}")))?;
            tmp.flush()
                .map_err(|e| ForkDpoError::Storage(format!("flush temp artifact: {e}")))?;
            tmp.persist(&final_path).map_err(|e| {
                ForkDpoError::Storage(format!("persist artifact {}: {}", final_path.display(), e))
            })?;
        }

        Ok(Artifact {
            id: Uuid::new_v4(),
            artifact_type,
            content_hash: hash,
            relative_path,
            size_bytes: bytes.len() as u64,
            source_config,
            parent_artifact_id,
            validated: true,
            created_at: Utc::now(),
        })
    }

    /// Registers an existing validated directory (e.g. a LoRA adapter directory) by hashing its sorted files.
    pub fn register_directory(
        &self,
        artifact_type: ArtifactType,
        dir_path: &Path,
        source_config: Value,
        parent_artifact_id: Option<Uuid>,
    ) -> Result<Artifact> {
        if !dir_path.is_dir() {
            return Err(ForkDpoError::ArtifactIntegrity(format!(
                "artifact directory does not exist: {}",
                dir_path.display()
            )));
        }

        let (hash, total_size) = hash_directory(dir_path)?;
        let canonical_root = std::fs::canonicalize(&self.root)
            .map_err(|e| ForkDpoError::Storage(format!("canonicalize root: {e}")))?;
        let canonical_dir = std::fs::canonicalize(dir_path)
            .map_err(|e| ForkDpoError::Storage(format!("canonicalize dir: {e}")))?;

        let relative_path = if let Ok(rel) = canonical_dir.strip_prefix(&canonical_root) {
            rel.to_string_lossy().replace('\\', "/")
        } else {
            // Copy into content-addressed directory inside artifacts root
            let subdir = format!("{:?}", artifact_type).to_lowercase();
            let target_rel = format!("{subdir}/{hash}");
            let target_dir = self.resolve_safe(&target_rel)?;
            if !target_dir.exists() {
                copy_dir_recursive(&canonical_dir, &target_dir)?;
            }
            target_rel
        };

        Ok(Artifact {
            id: Uuid::new_v4(),
            artifact_type,
            content_hash: hash,
            relative_path,
            size_bytes: total_size,
            source_config,
            parent_artifact_id,
            validated: true,
            created_at: Utc::now(),
        })
    }

    pub fn verify_artifact(&self, artifact: &Artifact) -> Result<bool> {
        let path = self.resolve_safe(&artifact.relative_path)?;
        if !path.exists() {
            return Ok(false);
        }
        if path.is_dir() {
            let (hash, _) = hash_directory(&path)?;
            Ok(hash == artifact.content_hash)
        } else {
            let bytes = std::fs::read(&path)
                .map_err(|e| ForkDpoError::ArtifactIntegrity(format!("read artifact: {e}")))?;
            let hash = blake3::hash(&bytes).to_hex().to_string();
            Ok(hash == artifact.content_hash)
        }
    }

    pub fn read_bytes(&self, artifact: &Artifact) -> Result<Vec<u8>> {
        let path = self.resolve_safe(&artifact.relative_path)?;
        let bytes = std::fs::read(&path)
            .map_err(|e| ForkDpoError::ArtifactIntegrity(format!("read artifact: {e}")))?;
        let hash = blake3::hash(&bytes).to_hex().to_string();
        if hash != artifact.content_hash {
            return Err(ForkDpoError::ArtifactIntegrity(format!(
                "hash mismatch for artifact {}: expected {}, got {}",
                artifact.id, artifact.content_hash, hash
            )));
        }
        Ok(bytes)
    }
}

pub fn hash_directory(dir: &Path) -> Result<(String, u64)> {
    let mut entries = Vec::new();
    collect_files(dir, dir, &mut entries)?;
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = blake3::Hasher::new();
    let mut total_size = 0u64;
    for (rel, full) in entries {
        let bytes = std::fs::read(&full).map_err(|e| {
            ForkDpoError::ArtifactIntegrity(format!("read {}: {e}", full.display()))
        })?;
        total_size += bytes.len() as u64;
        hasher.update(rel.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Ok((hasher.finalize().to_hex().to_string(), total_size))
}

fn collect_files(base: &Path, current: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    let rd = std::fs::read_dir(current)
        .map_err(|e| ForkDpoError::Storage(format!("read_dir {}: {e}", current.display())))?;
    for entry in rd {
        let entry = entry.map_err(|e| ForkDpoError::Storage(format!("dir entry: {e}")))?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(base, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| ForkDpoError::Storage(format!("strip_prefix: {e}")))?
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)
        .map_err(|e| ForkDpoError::Storage(format!("create_dir_all {}: {e}", dst.display())))?;
    let rd = std::fs::read_dir(src)
        .map_err(|e| ForkDpoError::Storage(format!("read_dir {}: {e}", src.display())))?;
    for entry in rd {
        let entry = entry.map_err(|e| ForkDpoError::Storage(format!("dir entry: {e}")))?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else {
            std::fs::copy(&path, &target)
                .map_err(|e| ForkDpoError::Storage(format!("copy file: {e}")))?;
        }
    }
    Ok(())
}
