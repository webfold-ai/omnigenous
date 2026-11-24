//! Native tokenizer — replaces HuggingFace `tokenizers::Tokenizer` with
//! the standalone `tokenizer` crate (the B/U accumulator n-gram counter).
//!
//! Same API shape as the HF tokenizer: `encode(text) → ids`, `decode(ids) → text`.
//! No Python, no oniguruuma regex, no HF tokenizer.json — just the fold.

use std::path::Path;

pub use tokenizer::Tokenizer as NativeTokenizer;

/// A tokenizer that uses the standalone `tokenizer` crate — the native B/U accumulator.
pub struct Tokenizer {
    inner: NativeTokenizer,
}

impl Tokenizer {
    /// Build a tokenizer from a text corpus at the given path.
    pub fn from_corpus(path: &Path, order: usize) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut inner = NativeTokenizer::new(order);
        inner.train(&text);
        Ok(Tokenizer { inner })
    }

    /// Encode text → token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Decode token IDs → text.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids)
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// The inner native tokenizer (for direct access to predict/distribution).
    pub fn inner(&self) -> &NativeTokenizer {
        &self.inner
    }
}
