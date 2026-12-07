// Native (tch-free) modules — always available
mod native_model;
mod native_tokenizer;

// Legacy tch-dependent modules — gated behind `tch-models` feature
#[cfg(feature = "tch-models")]
mod attention;
#[cfg(feature = "tch-models")]
mod auto_config;
#[cfg(feature = "tch-models")]
mod auto_model;
#[cfg(feature = "legacy-hf")]
mod auto_tokenizer;
#[cfg(feature = "tch-models")]
mod batcher;
#[cfg(feature = "tch-models")]
mod causal_language_model;
#[cfg(feature = "tch-models")]
mod device_utils;
#[cfg(feature = "tch-models")]
mod dummy;
#[cfg(feature = "tch-models")]
mod models;
#[cfg(feature = "tch-models")]
mod rms_norm;
#[cfg(feature = "tch-models")]
mod rope;
#[cfg(feature = "legacy-hf")]
mod safetensor_utils;
#[cfg(feature = "tch-models")]
mod sampling;
#[cfg(feature = "tch-models")]
mod sang_causal_lm;
#[cfg(feature = "tch-models")]
mod token_output_stream;
#[cfg(feature = "tch-models")]
mod variable;

// Native exports — always available
pub use native_model::{NativeModel, SeedModel};
pub use native_tokenizer::Tokenizer as NativeTokenizer;

// Legacy exports — gated
#[cfg(feature = "tch-models")]
pub use attention::CausalSelfAttention;
#[cfg(feature = "tch-models")]
pub use auto_config::{AttentionImplementation, AutoConfig, ModelLoadError, PretrainedSource};
#[cfg(feature = "tch-models")]
pub use auto_model::auto_model_for_causal_lm_from_pretrained;
#[cfg(feature = "legacy-hf")]
pub use auto_tokenizer::{auto_tokenizer, AutoTokenizerError};
#[cfg(feature = "tch-models")]
pub use batcher::Batcher;
#[cfg(feature = "tch-models")]
pub use causal_language_model::{
    CausalLM, CausalLanguageModel, EosToks, LanguageModelBuilder, LanguageModelConfig,
    LanguageModelForward,
};
#[cfg(feature = "tch-models")]
pub use device_utils::{get_optimal_devices, Devices};
#[cfg(feature = "tch-models")]
#[cfg(feature = "tch-models")]
pub use dummy::{get_dummy_parameters, DummyModel};
#[cfg(feature = "tch-models")]
#[cfg(feature = "tch-models")]
pub use models::*;
#[cfg(feature = "tch-models")]
#[cfg(feature = "tch-models")]
#[cfg(feature = "python")]
#[cfg(feature = "python")]
#[cfg(feature = "python")]
#[cfg(feature = "tch-models")]
pub use rms_norm::RMSNorm;
#[cfg(feature = "tch-models")]
pub use rope::{default_rope, rotate_half, yarn_get_mscale, RoPECache, RoPEConfig, RoPEType};
#[cfg(feature = "legacy-hf")]
pub use safetensor_utils::{
    load_safetensors_into_variables, save_tensors_into_safetensors, LoadSafetensorsError,
    SaveSafetensorsError,
};
#[cfg(feature = "tch-models")]
pub use sampling::{LogitsProcessor, Sampling};
#[cfg(feature = "tch-models")]
pub use sang_causal_lm::SangCausalLM;
#[cfg(feature = "tch-models")]
pub use token_output_stream::TokenOutputStream;
#[cfg(feature = "tch-models")]
#[cfg(feature = "tch-models")]
pub use variable::{StableVarStoreIterator, StableVariableIterator, Variable};

#[cfg(feature = "tch-models")]
#[allow(unused)]
pub fn set_torch_rng_seed() {
    use rand::Rng;
    let seed: i64 = rand::rng().random();
    tch::manual_seed(seed);
    println!("torch seed set to: {seed}");
}
