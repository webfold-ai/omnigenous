//! peregrine-modeling — the native model primitives.
//!
//! The PyTorch/tch model path was the legacy client path and is deleted
//! (`docs/OVERLAP-INDEX.md` section 1.1: the PyTorch path goes; the harness calls the
//! Rust core). What remains is the tch-free half: the native tokenizer and the
//! `.seed` checkpoint model.

mod native_model;
mod native_tokenizer;
pub mod tensorizer;

pub use native_model::{NativeModel, SeedModel};
pub use native_tokenizer::Tokenizer as NativeTokenizer;
