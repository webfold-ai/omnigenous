#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod cli;
mod compat;

#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod client;
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod fetch_data;
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod protocol;
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod state;
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
mod tui;

pub use compat::{Tokenizer, Tensor, Device, cuda_if_available, manual_seed};

#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub use cli::{TrainArgs, prepare_environment, print_identity_keys, read_identity_secret_key};

#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub use client::Client;
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub use protocol::{Broadcast, BroadcastType, Finished, NC, TrainingResult};
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub use state::{
    CheckpointConfig, GcsUploadInfo, HubUploadInfo, InitRunError, RoundState, RunInitConfig,
    RunInitConfigAndIO, UploadInfo,
};
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub use tui::{ClientTUI, ClientTUIState};

#[derive(Clone, Debug)]
pub struct WandBInfo {
    pub project: String,
    pub run: String,
    pub group: Option<String>,
    pub entity: Option<String>,
    pub api_key: String,
}
