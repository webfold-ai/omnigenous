//! The dev environment as a run input (the velda idea, in Rust).
//!
//! velda's claim is that a GPU or batch job can be submitted **from the dev environment** -- no
//! Dockerfile, no image build, no hand-written manifest -- because the environment already is the
//! specification: the lockfile, the toolchain, the composed config. This module reads exactly
//! those into one digest, and [`crate::submit`] folds that digest into the job it submits to
//! roadrunner. Nothing is inferred from the machine: only files in the source tree are read, in a
//! fixed order, so the digest is the same on every host.
//!
//! It is a derivation, not a build: no image is built and no tool is installed here. The image a
//! step names is still the image roadrunner runs (a job's sandbox is the executor's decision); the
//! dev-environment digest says *what source state the job was derived from*, and it is recorded
//! with the run.

use crate::digest::{sha256_hex, Hasher};
use std::path::{Path, PathBuf};

/// The files that make up a dev environment, relative to the root, in digest order.
///
/// `Cargo.lock` is the resolved dependency set, the toolchain files pin the compiler, `.cargo` and
/// `flake.*` pin the build, and `config/` is the composed configuration. A missing file is not an
/// error (a repo may have no flake); it is simply absent, and absence is part of the digest.
const FILES: &[&str] =
    &["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rust-toolchain", ".cargo/config.toml", "flake.nix", "flake.lock"];

/// One file the digest covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvFile {
    /// The path relative to the root, `/`-separated and sorted.
    pub path: String,
    /// The file's sha256 (bare hex).
    pub digest: String,
}

/// The derived dev environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevEnvironment {
    /// The source root.
    pub root: PathBuf,
    /// The git commit, when the caller knows it. It is folded into the digest, so a run at a
    /// different commit is a different environment.
    pub code_rev: Option<String>,
    /// Every file the digest covers, sorted.
    pub files: Vec<EnvFile>,
    /// The one digest: `sha256:<hex>`.
    pub digest: String,
}

impl DevEnvironment {
    /// Discover the environment at `root`, without a code revision.
    ///
    /// # Errors
    /// When the root does not exist or a covered file cannot be read.
    pub fn discover(root: &Path) -> Result<Self, String> {
        Self::discover_at(root, None)
    }

    /// Discover the environment at `root`, folding in `code_rev` (usually `git rev-parse HEAD`).
    ///
    /// # Errors
    /// When the root does not exist or a covered file cannot be read.
    pub fn discover_at(root: &Path, code_rev: Option<String>) -> Result<Self, String> {
        if !root.is_dir() {
            return Err(format!("dev environment: {} is not a directory", root.display()));
        }
        let mut relative: Vec<String> = FILES.iter().map(|f| (*f).to_string()).collect();
        relative.extend(list_config_files(root)?);
        relative.sort();
        relative.dedup();

        let mut files = Vec::new();
        for rel in relative {
            let path = root.join(&rel);
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&path).map_err(|e| format!("dev environment: {}: {e}", path.display()))?;
            files.push(EnvFile { path: rel, digest: sha256_hex(&bytes) });
        }

        let mut h = Hasher::new("webtrainer.dev-env.v1");
        h.opt_str(code_rev.as_deref());
        for f in &files {
            h.str(&f.path);
            h.str(&f.digest);
        }
        Ok(DevEnvironment { root: root.to_path_buf(), code_rev, files, digest: h.finish() })
    }

    /// The digest of the composed config alone (the `config/` files), or `None` when there are none.
    #[must_use]
    pub fn config_digest(&self) -> Option<String> {
        let configs: Vec<&EnvFile> = self.files.iter().filter(|f| f.path.starts_with("config/")).collect();
        if configs.is_empty() {
            return None;
        }
        let mut h = Hasher::new("webtrainer.dev-env.config.v1");
        for f in configs {
            h.str(&f.path);
            h.str(&f.digest);
        }
        Some(h.finish())
    }
}

/// Every regular file under `<root>/config`, recursively, as sorted relative paths.
fn list_config_files(root: &Path) -> Result<Vec<String>, String> {
    let dir = root.join("config");
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    fn walk(base: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
        let entries = std::fs::read_dir(dir).map_err(|e| format!("dev environment: {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("dev environment: {}: {e}", dir.display()))?;
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out)?;
            } else if path.is_file() {
                let rel = path.strip_prefix(base).map_err(|e| e.to_string())?;
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(root, &dir, &mut out)?;
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, body) in files {
            let p = dir.path().join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        }
        dir
    }

    #[test]
    fn the_digest_is_the_files_and_the_rev() {
        let dir = tree(&[("Cargo.lock", "lock-a"), ("rust-toolchain.toml", "1.96"), ("config/a.yaml", "x: 1")]);
        let a = DevEnvironment::discover(dir.path()).unwrap();
        assert_eq!(a.files.len(), 3);
        assert!(a.config_digest().is_some());

        let same = DevEnvironment::discover(dir.path()).unwrap();
        assert_eq!(a.digest, same.digest);

        let at_rev = DevEnvironment::discover_at(dir.path(), Some("deadbeef".into())).unwrap();
        assert_ne!(a.digest, at_rev.digest);

        std::fs::write(dir.path().join("Cargo.lock"), "lock-b").unwrap();
        let changed = DevEnvironment::discover(dir.path()).unwrap();
        assert_ne!(a.digest, changed.digest);
    }

    #[test]
    fn a_missing_file_is_absence_not_an_error() {
        let dir = tree(&[("Cargo.lock", "lock")]);
        let env = DevEnvironment::discover(dir.path()).unwrap();
        assert_eq!(env.files.len(), 1);
        assert!(env.config_digest().is_none());
    }
}
