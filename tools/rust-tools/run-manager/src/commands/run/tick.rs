use crate::cli_support::{FromArgs, parse_optional, parse_required, value_or_env_or};
use crate::commands::Command;
use async_trait::async_trait;
use std::time::Duration;

use anyhow::Result;
use peregrine_core::cli::Args;
use tokio::time::{MissedTickBehavior, interval};

use crate::{SolanaBackend, instructions};

#[derive(Debug, Clone)]
pub struct CommandTick {
    pub run_id: String,
    pub ms_interval: u64,
    pub count: Option<u64>,
}

impl FromArgs for CommandTick {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            run_id: parse_required(args, "run-id", "RUN_ID")?,
            ms_interval: value_or_env_or(args, "ms-interval", "MS_INTERVAL", "1000")
                .parse::<u64>()
                .map_err(|e| anyhow::anyhow!("--ms-interval: {e}"))?,
            count: parse_optional(args, "count", "COUNT")?,
        })
    }
}

#[async_trait]
impl Command for CommandTick {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            run_id,
            ms_interval,
            count,
        } = self;

        let ticker = backend.get_payer();

        let coordinator_instance = peregrine_solana_coordinator::find_coordinator_instance(&run_id);
        let coordinator_instance_state = backend
            .get_coordinator_instance(&coordinator_instance)
            .await?;
        let coordinator_account = coordinator_instance_state.coordinator_account;

        let mut interval = interval(Duration::from_millis(ms_interval));
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        for _ in 0..count.unwrap_or(u64::MAX) {
            let instruction = instructions::coordinator_tick(
                &coordinator_instance,
                &coordinator_account,
                &ticker,
            );
            let signature = backend.send_and_retry("Tick", &[instruction], &[]).await?;
            println!("Ticked run {run_id} with transaction {signature}");

            println!("\n===== Logs =====");
            for log in backend.get_logs(&signature).await? {
                println!("{log}");
            }
            println!();

            interval.tick().await;
        }

        Ok(())
    }
}
