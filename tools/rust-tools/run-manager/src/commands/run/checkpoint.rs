use crate::cli_support::{FromArgs, parse_optional, parse_required};
use crate::commands::Command;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_core::cli::Args;
use peregrine_coordinator::model::HubRepo;
use peregrine_core::FixedString;

use peregrine_solana_rpc::SolanaBackend;
use peregrine_solana_rpc::instructions;

#[derive(Debug, Clone)]
pub struct CommandCheckpoint {
    pub run_id: String,
    pub repo: String,
    pub revision: Option<String>,
}

impl FromArgs for CommandCheckpoint {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            run_id: parse_required(args, "run-id", "RUN_ID")?,
            repo: parse_required(args, "repo", "REPO")?,
            revision: parse_optional(args, "revision", "REVISION")?,
        })
    }
}

#[async_trait]
impl Command for CommandCheckpoint {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            run_id,
            repo,
            revision,
        } = self;

        let user = backend.get_payer();
        let repo = HubRepo {
            repo_id: FixedString::from_str_truncated(&repo),
            revision: revision
                .clone()
                .map(|x| FixedString::from_str_truncated(&x)),
        };

        let coordinator_instance = peregrine_solana_coordinator::find_coordinator_instance(&run_id);
        let coordinator_instance_state = backend
            .get_coordinator_instance(&coordinator_instance)
            .await?;
        let coordinator_account = coordinator_instance_state.coordinator_account;

        let instruction = instructions::coordinator_checkpoint(
            &coordinator_instance,
            &coordinator_account,
            &user,
            peregrine_coordinator::model::Checkpoint::Hub(repo),
        );
        let signature = backend
            .send_and_retry("Checkpoint", &[instruction], &[])
            .await?;
        println!("Checkpointed to repo {repo:?} on run {run_id} with transaction {signature}");

        Ok(())
    }
}
