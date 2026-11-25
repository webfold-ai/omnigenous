//! Compat layer — switches between legacy HF types and the native stack types based on features.
//!
//! When `legacy-hf` is on: `Tokenizer` = `tokenizers::Tokenizer`, `Tensor` = `tch::Tensor`.
//! When off (default): `Tokenizer` = `peregrine_modeling::NativeTokenizer`, `Tensor` = `Vec<f32>`.
//!
//! This lets the rest of the client code use one type name regardless of which backend is active.

/// The tokenizer type — HF or native.
#[cfg(feature = "legacy-hf")]
pub type Tokenizer = tokenizers::Tokenizer;

#[cfg(not(feature = "legacy-hf"))]
pub type Tokenizer = peregrine_modeling::NativeTokenizer;

/// The tensor type — tch or native (raw logits as Vec<f32>).
#[cfg(feature = "legacy-hf")]
pub type Tensor = tch::Tensor;

#[cfg(not(feature = "legacy-hf"))]
pub type Tensor = Vec<f32>;

/// The device type — tch or native (no-op).
#[cfg(feature = "legacy-hf")]
pub type Device = tch::Device;

#[cfg(not(feature = "legacy-hf"))]
pub type Device = ();

/// Check if CUDA is available.
#[cfg(feature = "legacy-hf")]
pub fn cuda_if_available() -> Device {
    tch::Device::cuda_if_available()
}

#[cfg(not(feature = "legacy-hf"))]
pub fn cuda_if_available() -> Device {
    // Native path: the `sang` binary handles device selection via the scheduler law
}

/// Set the random seed.
#[cfg(feature = "legacy-hf")]
pub fn manual_seed(seed: i64) {
    tch::manual_seed(seed);
}

#[cfg(not(feature = "legacy-hf"))]
pub fn manual_seed(_seed: i64) {
    // Native path: determinism is the fold's property, not a seed
}
