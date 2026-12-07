use crate::TokenizedData;

use peregrine_core::BatchId;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
#[allow(dead_code)] // used by remote/client.rs and remote/server.rs; the remote provider
                    // module is not wired into the lib yet.
pub enum ServerToClientMessage {
    TrainingData {
        data_ids: BatchId,
        raw_data: Vec<TokenizedData>,
    },
    RequestRejected {
        data_ids: BatchId,
        reason: RejectionReason,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[allow(dead_code)] // see ServerToClientMessage above: remote provider not wired yet.
pub enum RejectionReason {
    NotInThisRound,
    WrongDataIdForStep,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[allow(dead_code)] // see ServerToClientMessage above: remote provider not wired yet.
pub enum ClientToServerMessage {
    RequestTrainingData { data_ids: BatchId },
}
