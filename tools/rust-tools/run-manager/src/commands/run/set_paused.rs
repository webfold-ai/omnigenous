use crate::commands::Command;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_core::cli::Args;
use peregrine_solana_treasurer::logic::RunUpdateParams;

use crate::cli_support::{parse_optional, parse_required, FromArgs};
use crate::{instructions, SolanaBackend};

#[derive(Debug, Clone)]
pub struct CommandSetPaused {
    pub run_id: String,
    pub treasurer_index: Option<u64>,
    pub resume: bool,
}

impl FromArgs for CommandSetPaused {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            run_id: parse_required(args, "run-id", "RUN_ID")?,
            treasurer_index: parse_optional(args, "treasurer-index", "TREASURER_INDEX")?,
            // bool + `env` on the original `#[clap(long, env)]`: the flag's presence sets it,
            // otherwise fall back to the (FromStr<bool>-parsed) env var.
            resume: args.flag("resume")
                || std::env::var("RESUME")
                    .ok()
                    .and_then(|v| v.parse::<bool>().ok())
                    .unwrap_or(false),
        })
    }
}

#[async_trait]
impl Command for CommandSetPaused {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            run_id,
            treasurer_index,
            resume,
        } = self;

        let paused = !resume;
        let main_authority = backend.get_payer();

        let coordinator_instance = peregrine_solana_coordinator::find_coordinator_instance(&run_id);
        let coordinator_instance_state = backend
            .get_coordinator_instance(&coordinator_instance)
            .await?;
        let coordinator_account = coordinator_instance_state.coordinator_account;

        let instruction = if let Some(treasurer_index) = backend
            .resolve_treasurer_index(&run_id, treasurer_index)
            .await?
        {
            instructions::treasurer_run_update(
                &run_id,
                treasurer_index,
                &coordinator_account,
                &main_authority,
                RunUpdateParams {
                    metadata: None,
                    config: None,
                    model: None,
                    progress: None,
                    epoch_earning_rate_total_shared: None,
                    epoch_slashing_rate_per_client: None,
                    paused: Some(paused),
                    client_version: None,
                },
            )
        } else {
            instructions::coordinator_set_paused(
                &run_id,
                &coordinator_account,
                &main_authority,
                paused,
            )
        };

        let signature = backend
            .send_and_retry("Set paused", &[instruction], &[])
            .await?;
        println!("Set pause state to {paused} on run {run_id} with transaction {signature}");

        println!("\n===== Logs =====");
        for log in backend.get_logs(&signature).await? {
            println!("{log}");
        }

        Ok(())
    }
}
