use crate::cli_support::{FromArgs, parse_optional, parse_required};
use crate::commands::Command;
use anchor_client::solana_sdk::pubkey::Pubkey;
use anyhow::Result;
use async_trait::async_trait;
use peregrine_core::cli::Args;

use peregrine_solana_rpc::SolanaBackend;
use peregrine_solana_rpc::instructions;

#[derive(Debug, Clone)]
pub struct CommandJoinAuthorizationDelegate {
    pub join_authority: Pubkey,
    pub delegates_clear: bool,
    pub delegates_added: Vec<Pubkey>,
}

impl FromArgs for CommandJoinAuthorizationDelegate {
    fn from_args(args: &Args) -> Result<Self> {
        let join_authority = parse_required::<Pubkey>(args, "join-authority", "JOIN_AUTHORITY")?;
        // `default_value_t = false` in the original clap definition makes this a valued bool
        // (not a bare `SetTrue` flag), so it's read like any other optional-with-default field.
        let delegates_clear =
            parse_optional::<bool>(args, "delegates-clear", "DELEGATES_CLEAR")?.unwrap_or(false);
        // `delegates_added` carries the `delegate-added` alias and was clap's `num_args = 0..`
        // (space-separated multi-value); the zero-dep parser only captures one token per flag,
        // so the equivalent here is a single comma-separated value.
        let delegates_added_raw = args
            .value("delegates-added")
            .or_else(|| args.value("delegate-added"))
            .map(String::from)
            .or_else(|| std::env::var("DELEGATES_ADDED").ok());
        let delegates_added = match delegates_added_raw {
            Some(raw) => raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse::<Pubkey>()
                        .map_err(|e| anyhow::anyhow!("--delegates-added: {e}"))
                })
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };

        Ok(Self {
            join_authority,
            delegates_clear,
            delegates_added,
        })
    }
}

#[async_trait]
impl Command for CommandJoinAuthorizationDelegate {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            join_authority,
            delegates_clear,
            delegates_added,
        } = self;

        let payer = backend.get_payer();
        let grantor = join_authority;
        let grantee = backend.get_payer();
        let scope = peregrine_solana_coordinator::logic::JOIN_RUN_AUTHORIZATION_SCOPE;

        println!("Authorization Grantor: {}", grantor);
        println!("Authorization Grantee: {}", grantee);

        println!(
            "Authorization Address: {}",
            peregrine_solana_authorizer::find_authorization(&grantor, &grantee, scope)
        );

        println!("Delegates cleared: {}", delegates_clear);
        println!("Delegates added count: {}", delegates_added.len());
        for delegate_added in &delegates_added {
            println!("- Delegate added: {}", delegate_added);
        }

        println!(
            "Updated authorization delegates in transaction: {}",
            backend
                .send_and_retry(
                    "Authorization set delegates",
                    &[instructions::authorizer_authorization_grantee_update(
                        &payer,
                        &grantor,
                        &grantee,
                        scope,
                        delegates_clear,
                        delegates_added,
                    )],
                    &[]
                )
                .await?
        );

        Ok(())
    }
}
