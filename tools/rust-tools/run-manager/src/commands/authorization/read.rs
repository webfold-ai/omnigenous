use crate::cli_support::{parse_optional, parse_required, FromArgs};
use crate::commands::Command;
use anchor_client::solana_sdk::pubkey::Pubkey;
use anchor_client::solana_sdk::system_program;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_core::cli::Args;

use peregrine_solana_rpc::SolanaBackend;

#[derive(Debug, Clone)]
pub struct CommandJoinAuthorizationRead {
    pub join_authority: Pubkey,
    pub authorizer: Option<Pubkey>,
}

impl FromArgs for CommandJoinAuthorizationRead {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            join_authority: parse_required::<Pubkey>(args, "join-authority", "JOIN_AUTHORITY")?,
            authorizer: parse_optional::<Pubkey>(args, "authorizer", "AUTHORIZER")?,
        })
    }
}

#[async_trait]
impl Command for CommandJoinAuthorizationRead {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            join_authority,
            authorizer,
        } = self;

        let grantor = join_authority;
        let grantee = authorizer.unwrap_or(system_program::ID);
        let scope = peregrine_solana_coordinator::logic::JOIN_RUN_AUTHORIZATION_SCOPE;

        println!("Authorization Grantor: {}", grantor);
        println!("Authorization Grantee: {}", grantee);

        let authorization_address =
            peregrine_solana_authorizer::find_authorization(&grantor, &grantee, scope);
        println!("Authorization Address: {}", authorization_address);

        let authorization_content = backend.get_authorization(&authorization_address).await?;
        println!("Authorization Active: {}", authorization_content.active);
        println!(
            "Authorization Delegate Count: {}",
            authorization_content.delegates.len()
        );
        for (i, authorization_delegate) in authorization_content.delegates.iter().enumerate() {
            println!(
                " - Authorization delegate #{}: {}",
                i + 1,
                authorization_delegate
            );
        }

        Ok(())
    }
}
