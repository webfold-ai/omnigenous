use crate::cli_support::{parse_optional, parse_required, FromArgs};
use crate::commands::Command;
use anchor_client::solana_sdk::pubkey::Pubkey;
use anyhow::bail;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_coordinator::RunState;
use peregrine_core::cli::Args;

use peregrine_solana_rpc::SolanaBackend;

#[derive(Debug, Clone)]
pub struct CommandCanJoin {
    pub run_id: String,
    pub authorizer: Option<Pubkey>,
    pub address: Pubkey,
}

impl FromArgs for CommandCanJoin {
    fn from_args(args: &Args) -> Result<Self> {
        let run_id = parse_required::<String>(args, "run-id", "RUN_ID")?;
        let authorizer = parse_optional::<Pubkey>(args, "authorizer", "AUTHORIZER")?;
        // `address` carries two aliases (`wallet`, `user`) from the original clap definition;
        // the primary flag wins, then each alias in turn, then the env var.
        let address_raw = args
            .value("address")
            .or_else(|| args.value("wallet"))
            .or_else(|| args.value("user"))
            .map(String::from)
            .or_else(|| std::env::var("ADDRESS").ok())
            .ok_or_else(|| {
                anyhow::anyhow!("missing required --address (or --wallet/--user, or $ADDRESS)")
            })?;
        let address: Pubkey = address_raw
            .parse()
            .map_err(|e| anyhow::anyhow!("--address: {e}"))?;

        Ok(Self {
            run_id,
            authorizer,
            address,
        })
    }
}

#[async_trait]
impl Command for CommandCanJoin {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            run_id,
            authorizer,
            address,
        } = self;

        let coordinator_instance = peregrine_solana_coordinator::find_coordinator_instance(&run_id);
        let coordinator_instance_state = backend
            .get_coordinator_instance(&coordinator_instance)
            .await?;

        let authorization = SolanaBackend::find_join_authorization(
            &coordinator_instance_state.join_authority,
            authorizer,
        );
        if backend.get_balance(&authorization).await? == 0 {
            bail!(
                "Authorization does not exist for authorizer: {authorizer:?} (authorization address: {authorization:?}, join authority: {0:?}). Authorizer must be set to grantee pubkey for permissioned runs",
                coordinator_instance_state.join_authority
            );
        }
        if !backend
            .get_authorization(&authorization)
            .await?
            .is_valid_for(
                &coordinator_instance_state.join_authority,
                &address,
                peregrine_solana_coordinator::logic::JOIN_RUN_AUTHORIZATION_SCOPE,
            )
        {
            bail!("Authorization invalid for run id {run_id} using pubkey {address}");
        }
        println!("authorization valid for run id {run_id} using pubkey {address}");

        let coordinator_account_state = backend
            .get_coordinator_account(&coordinator_instance_state.coordinator_account)
            .await?
            .state
            .coordinator;

        println!(
            "Coordinator: run_state: {}",
            coordinator_account_state.run_state
        );
        let is_paused = matches!(
            coordinator_account_state.run_state,
            RunState::Paused | RunState::Uninitialized
        );
        println!("Coordinator: is_paused: {is_paused}");

        if !is_paused {
            let client_with_our_key = coordinator_account_state
                .epoch_state
                .clients
                .iter()
                .find(|c| *c.id.signer() == address.to_bytes());
            if client_with_our_key.is_some() {
                bail!(
                    "A client with our pubkey {address} is in the current epoch, you can't join with this key!"
                );
            }
        }

        println!("✓ Can join run {run_id} with pubkey {address}");
        println!("\nTo predownload model and eval tasks before joining, run:");
        println!(
            "  peregrine-solana-client predownload --run-id {run_id} --model --eval-tasks <TASKS>"
        );

        Ok(())
    }
}
