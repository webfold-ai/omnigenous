//! HF Hub → lorelake importer — downloads from HuggingFace ONCE, stores content-addressed
//! and deduplicated in lorelake. After import, the runtime path reads from lorelake, never HF.
//!
//! ## The pattern
//! ```text
//! HF Hub ──(one-time download)──▶ lorelake (BLAKE3 chunks, deduped, versioned)
//!                                        │
//!                                        ▼
//!                                   runtime reads
//! ```
//!
//! HF is one of many possible import sources. GCS, local files, HTTP — all write into the
//! same lorelake store. The runtime never depends on which source the data came from.

use anyhow::Result;
use std::path::PathBuf;
use tracing::info;

/// Import a model repo from HF Hub into a lorelake store. Downloads each file, chunks it,
/// deduplicates, and creates a version. Returns `(ref_name → version_hash)` pairs.
#[cfg(feature = "legacy-hf")]
pub async fn import_model_from_hub(
    repo_id: &str,
    revision: Option<&str>,
    cache_dir: Option<PathBuf>,
    token: Option<String>,
    lorelake: &mut the ops stack::lorelake::Lorelake,
) -> Result<Vec<(String, String)>> {
    use hf_hub::{Cache, Repo, RepoType};

    let repo = Repo::with_revision(
        repo_id.to_string(),
        RepoType::Model,
        revision.unwrap_or("main").to_string(),
    );

    let cache = cache_dir.map(Cache::new);
    let builder = hf_hub::api::tokio::ApiBuilder::new()
        .with_token(token);

    let api = builder.build()?;
    let siblings = api.list_repo_files(repo.repo_id_as_str(), RepoType::Model).await?;

    let mut versions = Vec::new();
    for sibling in &siblings {
        let filename = &sibling.rfilename;
        // Only import model artifacts — skip .gitattributes, README, etc.
        if !filename.ends_with(".safetensors")
            && !filename.ends_with(".json")
            && !filename.ends_with(".tokenizer")
        {
            continue;
        }

        info!(repo_id, filename, "downloading from HF Hub");
        let path = if let Some(ref cache) = cache {
            cache.get(repo_id, filename).unwrap_or_else(|_| {
                let downloaded = api.download(repo.clone(), filename).await;
                downloaded.unwrap_or(PathBuf::from(filename))
            })
        } else {
            api.download(repo.clone(), filename).await?
        };

        if let Ok(data) = std::fs::read(&path) {
            let ref_name = format!("{repo_id}/{filename}");
            let version_hash = lorelake.commit(&ref_name, &data);
            info!(ref_name = %ref_name, version_hash = %version_hash, bytes = data.len(), "imported to lorelake");
            versions.push((ref_name, version_hash));
        }
    }

    Ok(versions)
}

/// Import a dataset repo from HF Hub into lorelake (same pattern, parquet files).
#[cfg(feature = "legacy-hf")]
pub async fn import_dataset_from_hub(
    repo_id: &str,
    revision: Option<&str>,
    cache_dir: Option<PathBuf>,
    token: Option<String>,
    lorelake: &mut the ops stack::lorelake::Lorelake,
) -> Result<Vec<(String, String)>> {
    use hf_hub::{Cache, Repo, RepoType};

    let repo = Repo::with_revision(
        repo_id.to_string(),
        RepoType::Dataset,
        revision.unwrap_or("main").to_string(),
    );

    let cache = cache_dir.map(Cache::new);
    let builder = hf_hub::api::tokio::ApiBuilder::new()
        .with_token(token);

    let api = builder.build()?;
    let siblings = api.list_repo_files(repo.repo_id_as_str(), RepoType::Dataset).await?;

    let mut versions = Vec::new();
    for sibling in &siblings {
        let filename = &sibling.rfilename;
        if !filename.ends_with(".parquet") {
            continue;
        }

        info!(repo_id, filename, "downloading dataset from HF Hub");
        let path = if let Some(ref cache) = cache {
            cache.get(repo_id, filename).unwrap_or_else(|_| {
                api.download(repo.clone(), filename).await.unwrap_or(PathBuf::from(filename))
            })
        } else {
            api.download(repo.clone(), filename).await?
        };

        if let Ok(data) = std::fs::read(&path) {
            let ref_name = format!("{repo_id}/{filename}");
            let version_hash = lorelake.commit(&ref_name, &data);
            versions.push((ref_name, version_hash));
        }
    }

    Ok(versions)
}

/// Import a local file into lorelake (no HF — just a file on disk).
pub fn import_local_file(
    path: &str,
    ref_name: &str,
    lorelake: &mut the ops stack::lorelake::Lorelake,
) -> Result<String> {
    let data = std::fs::read(path)?;
    Ok(lorelake.commit(ref_name, &data))
}

/// Import a local directory into lorelake (recursively, each file committed separately).
pub fn import_local_dir(
    dir: &str,
    lorelake: &mut the ops stack::lorelake::Lorelake,
) -> Result<Vec<(String, String)>> {
    let mut versions = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                let data = std::fs::read(&path)?;
                let ref_name = name.to_string();
                let version_hash = lorelake.commit(&ref_name, &data);
                versions.push((ref_name, version_hash));
            }
        }
    }
    Ok(versions)
}
