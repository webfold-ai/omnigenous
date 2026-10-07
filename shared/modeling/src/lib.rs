// Native (tch-free) exports — pure re-exports of `bedrock::model`, which re-exports
// `modelfold` (the fold repo's ML crate). No primitives are defined here: modelfold owns
// CountLM (the B/U accumulator + .seed), Tokenizer (BPE from-file), TokenCountLM, Seal.
pub use bedrock::model::{CountLM, Seal, TokenCountLM, Tokenizer};

/// The native tokenizer — modelfold's BPE tokenizer (`bedrock::model::Tokenizer`).
pub type NativeTokenizer = bedrock::model::Tokenizer;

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
mod distro;
#[cfg(feature = "tch-models")]
mod dummy;
#[cfg(feature = "tch-models")]
mod fp32_gradient_accumulator;
#[cfg(feature = "tch-models")]
mod models;
#[cfg(feature = "tch-models")]
mod optimizer;
#[cfg(feature = "tch-models")]
mod parallelism;
#[cfg(feature = "python")]
mod python_causal_lm;
#[cfg(feature = "python")]
mod python_distributed_causal_lm;
#[cfg(feature = "python")]
mod python_distributed_trainer;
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
mod trainer;
#[cfg(feature = "tch-models")]
mod variable;

// Legacy exports — gated
#[cfg(feature = "tch-models")]
pub use attention::CausalSelfAttention;
#[cfg(feature = "tch-models")]
pub use auto_config::{AttentionImplementation, AutoConfig, ModelLoadError, PretrainedSource};
#[cfg(feature = "tch-models")]
pub use auto_model::auto_model_for_causal_lm_from_pretrained;
#[cfg(feature = "legacy-hf")]
pub use auto_tokenizer::{AutoTokenizerError, auto_tokenizer};
#[cfg(feature = "tch-models")]
pub use batcher::Batcher;
#[cfg(feature = "tch-models")]
pub use causal_language_model::{
    CausalLM, CausalLanguageModel, EosToks, LanguageModelBuilder, LanguageModelConfig,
    LanguageModelForward,
};
#[cfg(feature = "tch-models")]
pub use device_utils::{Devices, get_optimal_devices};
#[cfg(feature = "tch-models")]
pub use distro::{CompressDCT, Distro, DistroResult, TransformDCT};
#[cfg(feature = "tch-models")]
pub use dummy::{DummyModel, get_dummy_parameters};
#[cfg(feature = "tch-models")]
pub use fp32_gradient_accumulator::Fp32GradientAccumulator;
#[cfg(feature = "tch-models")]
pub use models::*;
#[cfg(feature = "tch-models")]
pub use optimizer::Optimizer;
#[cfg(feature = "tch-models")]
pub use parallelism::{
    AllReduce, ColumnParallelLinear, Communicator, CommunicatorId, CudaSynchronize,
    ParallelExpandHeads, ParallelismConfig, ReduceType, RowParallelLinear, unsharded_cpu_variables,
};
#[cfg(feature = "python")]
pub use python_causal_lm::{PythonCausalLM, PythonCausalLMError, PythonModelConfig};
#[cfg(feature = "python")]
pub use python_distributed_causal_lm::{
    PythonDistributedCausalLM, PythonDistributedCausalLMError, TorchDistributedCommunicator,
};
#[cfg(feature = "python")]
pub use python_distributed_trainer::{
    NopBarrier, PythonDistributedTrainer, PythonDistributedTrainerError,
};
#[cfg(feature = "tch-models")]
pub use rms_norm::RMSNorm;
#[cfg(feature = "tch-models")]
pub use rope::{RoPECache, RoPEConfig, RoPEType, default_rope, rotate_half, yarn_get_mscale};
#[cfg(feature = "legacy-hf")]
pub use safetensor_utils::{
    LoadSafetensorsError, SaveSafetensorsError, load_safetensors_into_variables,
    save_tensors_into_safetensors,
};
#[cfg(feature = "tch-models")]
pub use sampling::{LogitsProcessor, Sampling};
#[cfg(feature = "tch-models")]
pub use sang_causal_lm::SangCausalLM;
#[cfg(feature = "tch-models")]
pub use token_output_stream::TokenOutputStream;
#[cfg(feature = "tch-models")]
pub use trainer::{
    ApplyDistroResultError, Batch, BatchData, BatchDataCPU, BatchDataGPU, DataParallel,
    LocalTrainer, ParallelModels, TrainOutput, Trainer, TrainerThreadCommunicationError,
};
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
