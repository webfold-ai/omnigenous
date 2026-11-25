use crate::cli_support::{FromArgs, parse_required};
use crate::commands::Command;
use anchor_client::solana_sdk::pubkey::Pubkey;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_core::cli::Args;

use peregrine_solana_rpc::SolanaBackend;
use peregrine_solana_rpc::instructions;

#[derive(Debug, Clone)]
pub struct CommandJoinAuthorizationCreate {
    pub authorizer: Pubkey,
}

impl FromArgs for CommandJoinAuthorizationCreate {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            authorizer: parse_required::<Pubkey>(args, "authorizer", "AUTHORIZER")?,
        })
    }
}

#[async_trait]
impl Command for CommandJoinAuthorizationCreate {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self { authorizer } = self;

        let payer = backend.get_payer();
        let grantor = backend.get_payer();
        let grantee = authorizer;
        let scope = peregrine_solana_coordinator::logic::JOIN_RUN_AUTHORIZATION_SCOPE;

        println!("Authorization Grantor: {}", grantor);
        println!("Authorization Grantee: {}", grantee);

        let authorization_address =
            peregrine_solana_authorizer::find_authorization(&grantor, &grantee, scope);
        println!("Authorization Address: {}", authorization_address);
        let authorization_lamports = backend.get_balance(&authorization_address).await?;
        println!("Authorization Lamports: {}", authorization_lamports);

        if authorization_lamports == 0 {
            println!(
                "Created authorization in transaction: {}",
                backend
                    .send_and_retry(
                        "Authorization create",
                        &[instructions::authorizer_authorization_create(
                            &payer, &grantor, &grantee, scope,
                        )],
                        &[],
                    )
                    .await?
            );
        }

        let authorization_content = backend.get_authorization(&authorization_address).await?;
        println!("Authorization Active: {}", authorization_content.active);

        if !authorization_content.active {
            println!(
                "Activated authorization in transaction: {}",
                backend
                    .send_and_retry(
                        "Authorization activate",
                        &[instructions::authorizer_authorization_grantor_update(
                            &grantor, &grantee, scope, true
                        )],
                        &[],
                    )
                    .await?
            );
        }

        Ok(())
    }
}
