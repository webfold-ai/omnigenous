//! Native model — fully tch-free inference path.
//!
//! Replaces `tch::nn::Module` forward passes for the native model. Implements its own trait
//! (`NativeModel`) separate from the tch-dependent `CausalLM` trait, so the native path compiles
//! and runs with ZERO PyTorch/libtorch/tch dependency.
//!
//! ## The path
//! `.seed` file → `seed_format::Seed::load()` → `sang model logits` subprocess → `Vec<f32>`
//!
//! No tch, no Python, no libtorch, no safetensors, no hf-hub. Just the fold.

use std::io::Write;
use std::process::Command;

/// The native model trait — no tch types, just bytes and floats.
pub trait NativeModel: Send + Sync {
    /// Forward pass: input token IDs → logits (vocab_size floats).
    fn forward(&self, input_ids: &[u32]) -> Vec<f32>;

    /// Vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Context window length.
    fn context_length(&self) -> usize;
}

/// A model backed by a `.seed` file — loads the seed, shells out to `sang model logits` for
/// each forward pass. This is `SangCausalLM` without the tch wire type — pure native.
pub struct SeedModel {
    seed_path: String,
    vocab_size: usize,
    context_length: usize,
    sang_bin: String,
}

impl SeedModel {
    /// Load a model from a `.seed` file.
    pub fn from_seed(path: &str) -> std::io::Result<Self> {
        let seed = seed_format::Seed::load(path)?;
        Ok(SeedModel {
            seed_path: path.to_string(),
            vocab_size: seed.vocab_size as usize,
            context_length: 2048, // TODO: read from seed header
            sang_bin: std::env::var("SANG_BIN").unwrap_or_else(|_| "sang".to_string()),
        })
    }

    /// Create with explicit parameters (for testing without a real seed).
    pub fn new(seed_path: &str, vocab_size: usize, context_length: usize) -> Self {
        SeedModel {
            seed_path: seed_path.to_string(),
            vocab_size,
            context_length,
            sang_bin: std::env::var("SANG_BIN").unwrap_or_else(|_| "sang".to_string()),
        }
    }
}

impl NativeModel for SeedModel {
    fn forward(&self, input_ids: &[u32]) -> Vec<f32> {
        // Write input tokens to a temp file
        let tok_file = tempfile::NamedTempFile::new().ok();
        let out_file = tempfile::NamedTempFile::new().ok();

        let (Some(tok_file), Some(out_file)) = (tok_file, out_file) else {
            return vec![0.0; self.vocab_size];
        };

        // Write tokens as newline-separated IDs
        let tok_str = input_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let mut tok_path = tok_file.path().to_path_buf();
        if std::fs::write(&tok_path, &tok_str).is_err() {
            return vec![0.0; self.vocab_size];
        }

        let out_path = out_file.path().to_path_buf();

        // Shell out to `sang model logits <seed> <tok_file> <out_file>`
        let result = Command::new(&self.sang_bin)
            .args(["model", "logits", &self.seed_path])
            .arg(&tok_path)
            .arg(&out_path)
            .output();

        if result.map(|r| !r.status.success()).unwrap_or(true) {
            return vec![0.0; self.vocab_size];
        }

        // Read logits from output file (raw f32 bytes)
        match std::fs::read(&out_path) {
            Ok(bytes) => {
                let n = bytes.len() / 4;
                let mut logits = Vec::with_capacity(n);
                for chunk in bytes.chunks_exact(4) {
                    logits.push(f32::from_le_bytes(chunk.try_into().unwrap_or([0; 4])));
                }
                logits
            }
            Err(_) => vec![0.0; self.vocab_size],
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn context_length(&self) -> usize {
        self.context_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_model_constructs() {
        let model = SeedModel::new("/dev/null", 32000, 2048);
        assert_eq!(model.vocab_size(), 32000);
        assert_eq!(model.context_length(), 2048);
    }
}
