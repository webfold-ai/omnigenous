use anchor_client::{
    solana_sdk::{
        commitment_config::CommitmentConfig,
        signature::{EncodableKey, Keypair},
    },
    Cluster,
};
use anyhow::{bail, Context, Result};
use peregrine_core::cli::Args as CliArgsParsed;
use peregrine_solana_rpc::SolanaBackend;
use run_manager::cli_support::{parse_optional, value_or_env_or, FromArgs};
use run_manager::commands::{self, Command};
use run_manager::docker::manager::{Entrypoint, RunManager};
use run_manager::parse_optional_pubkey;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::error;

// Command parameter imports
use commands::authorization::{
    CommandJoinAuthorizationCreate, CommandJoinAuthorizationDelegate,
    CommandJoinAuthorizationDelete, CommandJoinAuthorizationRead,
};
use commands::can_join::CommandCanJoin;
use commands::run::{
    CommandCheckpoint, CommandCloseRun, CommandCreateRun, CommandDownloadResults,
    CommandJsonDumpRun, CommandJsonDumpUser, CommandSetFutureEpochRates, CommandSetPaused,
    CommandTick, CommandUpdateConfig, CommandUploadData,
};
use commands::treasury::{CommandTreasurerClaimRewards, CommandTreasurerTopUpRewards};
use run_manager::docker::coordinator_client::CoordinatorClient;
use run_manager::docker::{
    find_joinable_runs, parse_delegate_authorizer_from_env, parse_wallet_pubkey, RunInfo,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_HASH: &str = env!("GIT_HASH");
const BUILD_TIMESTAMP: &str = env!("BUILD_TIMESTAMP");

#[derive(Debug, Clone)]
struct WalletArgs {
    wallet_private_key_path: Option<PathBuf>,
}

impl FromArgs for WalletArgs {
    fn from_args(args: &CliArgsParsed) -> Result<Self> {
        Ok(Self {
            wallet_private_key_path: parse_optional(
                args,
                "wallet-private-key-path",
                "WALLET_PRIVATE_KEY_PATH",
            )?,
        })
    }
}

#[derive(Debug, Clone)]
struct ClusterArgs {
    rpc: String,
    ws_rpc: String,
}

impl FromArgs for ClusterArgs {
    fn from_args(args: &CliArgsParsed) -> Result<Self> {
        Ok(Self {
            rpc: value_or_env_or(args, "rpc", "RPC", Cluster::Localnet.url()),
            ws_rpc: value_or_env_or(args, "ws-rpc", "WS_RPC", Cluster::Localnet.ws_url()),
        })
    }
}

impl From<ClusterArgs> for Cluster {
    fn from(val: ClusterArgs) -> Self {
        let rpc = val.rpc.trim_matches('"').to_string();
        let ws_rpc = val.ws_rpc.trim_matches('"').to_string();
        Cluster::Custom(rpc, ws_rpc)
    }
}

impl TryInto<Keypair> for WalletArgs {
    type Error = anyhow::Error;

    fn try_into(self) -> std::result::Result<Keypair, Self::Error> {
        let wallet_keypair = match std::env::var("RAW_WALLET_PRIVATE_KEY").ok() {
            Some(raw_wallet_private_key) => {
                if raw_wallet_private_key.starts_with("[") {
                    // assume Keypair::read format
                    match Keypair::read(&mut Cursor::new(raw_wallet_private_key)) {
                        Ok(keypair) => keypair,
                        Err(err) => bail!("{}", err),
                    }
                } else {
                    Keypair::from_base58_string(&raw_wallet_private_key)
                }
            }
            None => match self.wallet_private_key_path {
                Some(wallet_private_key_path) => {
                    match Keypair::read_from_file(wallet_private_key_path) {
                        Ok(wallet_keypair) => wallet_keypair,
                        Err(err) => bail!("{}", err),
                    }
                }
                None => bail!(
                    "No wallet private key! Must pass --wallet-private-key-path or set RAW_WALLET_PRIVATE_KEY"
                ),
            },
        };

        Ok(wallet_keypair)
    }
}

const DEFAULT_COORDINATOR_PROGRAM_ID: &str = "4SHugWqSXwKE5fqDchkJcPEqnoZE22VYKtSTVm7axbT7";

async fn async_main() -> Result<()> {
    let args = CliArgsParsed::parse(std::env::args().skip(1));

    if args.flag("version") {
        println!("{VERSION}\ngit: {GIT_HASH}\nbuilt: {BUILD_TIMESTAMP}");
        return Ok(());
    }

    // If no subcommand is provided, run Docker mode (backward compatibility)
    let Some(subcommand) = args.subcommand() else {
        // Docker mode requires env_file
        let env_file: PathBuf = args.value("env-file").ok_or_else(|| {
            anyhow::anyhow!("--env-file is required for Docker mode. Use 'run-manager --help' to see available commands.")
        })?.into();

        let entrypoint_args: Vec<String> = args.positionals().to_vec();
        let entrypoint = match args.value("entrypoint") {
            Some(entrypoint) => Some(Entrypoint {
                entrypoint: entrypoint.to_string(),
                args: entrypoint_args,
            }),
            None if !entrypoint_args.is_empty() => {
                bail!("unexpected trailing arguments {entrypoint_args:?}. did you mean to pass --entrypoint?");
            }
            None => None,
        };

        let authorizer_str: Option<String> = args.value("authorizer").map(String::from);
        let authorizer = parse_optional_pubkey(authorizer_str.as_ref(), "authorizer")?;
        let coordinator_program_id = args
            .value_or("coordinator-program-id", DEFAULT_COORDINATOR_PROGRAM_ID)
            .to_string();

        let run_mgr = RunManager::new(
            coordinator_program_id,
            env_file,
            args.flag("local"),
            authorizer,
        )?;
        let result = run_mgr.run(entrypoint).await;
        if let Err(e) = &result {
            error!("Error: {}", e);
            std::process::exit(1);
        }
        return result;
    };

    // Execute blockchain commands -- each subcommand is ClusterArgs (+ WalletArgs for
    // write operations) + its own params struct, all read from the SAME parsed `args`
    // (`#[command(flatten)]`'s replacement: shared fields read from one Args instance).
    match subcommand {
        "create-run" => {
            CommandCreateRun::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "close-run" => {
            CommandCloseRun::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "update-config" => {
            CommandUpdateConfig::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "set-paused" => {
            CommandSetPaused::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "set-future-epoch-rates" => {
            CommandSetFutureEpochRates::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "checkpoint" => {
            CommandCheckpoint::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "tick" => {
            CommandTick::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "json-dump-run" => {
            CommandJsonDumpRun::from_args(&args)?
                .execute(create_backend_readonly(&args)?)
                .await
        }
        "json-dump-user" => {
            CommandJsonDumpUser::from_args(&args)?
                .execute(create_backend_readonly(&args)?)
                .await
        }
        "join-authorization-create" => {
            CommandJoinAuthorizationCreate::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "join-authorization-read" => {
            CommandJoinAuthorizationRead::from_args(&args)?
                .execute(create_backend_readonly(&args)?)
                .await
        }
        "join-authorization-delegate" => {
            CommandJoinAuthorizationDelegate::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "join-authorization-delete" => {
            CommandJoinAuthorizationDelete::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "treasurer-claim-rewards" => {
            CommandTreasurerClaimRewards::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "treasurer-top-up-rewards" => {
            CommandTreasurerTopUpRewards::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "can-join" => {
            CommandCanJoin::from_args(&args)?
                .execute(create_backend_readonly(&args)?)
                .await
        }
        "download-results" => {
            CommandDownloadResults::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "upload-data" => {
            CommandUploadData::from_args(&args)?
                .execute(create_backend(&args)?)
                .await
        }
        "list-runs" => list_runs(&args),
        other => bail!("run-manager: unknown subcommand `{other}`"),
    }
}

fn list_runs(args: &CliArgsParsed) -> Result<()> {
    let env_file: Option<PathBuf> = args.value("env-file").map(PathBuf::from);
    let cluster = ClusterArgs::from_args(args)?;
    let coordinator_program_id = args
        .value_or("coordinator-program-id", DEFAULT_COORDINATOR_PROGRAM_ID)
        .to_string();
    let authorizer_str: Option<String> = args.value("authorizer").map(String::from);

    if let Some(env_file) = env_file {
        run_manager::load_and_apply_env_file(&env_file)?;
    }
    let program_id = coordinator_program_id
        .parse::<anchor_client::solana_sdk::pubkey::Pubkey>()
        .context("Failed to parse coordinator program ID")?;
    let rpc = std::env::var("RPC").unwrap_or_else(|_| cluster.rpc.trim_matches('"').to_string());
    let coordinator_client = CoordinatorClient::new(rpc, program_id);
    let runs = coordinator_client.get_all_runs()?;

    if runs.is_empty() {
        println!("No runs found on coordinator program {}", program_id);
        return Ok(());
    }

    let authorizer = parse_optional_pubkey(authorizer_str.as_ref(), "authorizer")?;
    let delegate_authorizer = parse_delegate_authorizer_from_env()?;
    let wallet_key = run_manager::load_wallet_key()?;
    let user_pubkey = parse_wallet_pubkey(&wallet_key)?;
    let candidates = find_joinable_runs(
        &runs,
        &user_pubkey,
        &coordinator_client,
        authorizer.as_ref(),
        delegate_authorizer.as_ref(),
    )?;

    if candidates.is_empty() {
        println!("No available runs to join");
    } else {
        println!("Found {} joinable run(s):", candidates.len());
        let refs: Vec<_> = candidates.iter().map(|(r, _)| r).collect();
        for line in RunInfo::format_table(&refs) {
            println!("{}", line);
        }
    }

    Ok(())
}

fn create_backend(args: &CliArgsParsed) -> Result<SolanaBackend> {
    let wallet_keypair: Keypair = WalletArgs::from_args(args)?.try_into()?;
    let cluster: Cluster = ClusterArgs::from_args(args)?.into();
    SolanaBackend::new(
        cluster,
        vec![],
        Arc::new(wallet_keypair),
        CommitmentConfig::confirmed(),
    )
}

fn create_backend_readonly(args: &CliArgsParsed) -> Result<SolanaBackend> {
    let cluster: Cluster = ClusterArgs::from_args(args)?.into();
    // For read-only operations, create a dummy keypair
    let dummy_keypair = Keypair::new();
    SolanaBackend::new(
        cluster,
        vec![],
        Arc::new(dummy_keypair),
        CommitmentConfig::confirmed(),
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let result = async_main().await;
    if let Err(e) = &result {
        error!("Error: {}", e);
        std::process::exit(1);
    }
    result
}
