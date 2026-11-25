use crate::app::build_app;
use crate::app::{AppParams, TAB_NAMES, Tabs};

use anchor_client::{
    Cluster,
    solana_sdk::{
        pubkey::Pubkey,
        signature::{EncodableKey, Keypair},
        signer::Signer,
    },
};
use anyhow::{Result, bail};
use peregrine_client::{TrainArgs, print_identity_keys};
use peregrine_coordinator::model::{Checkpoint, Model};
use peregrine_event_sourcing::{EventStore, FileBackend, RunStarted};
use peregrine_network::SecretKey;
use peregrine_solana_rpc::SolanaBackend;
use peregrine_tui::{
    LogOutput, ServiceInfo,
    logging::{MetricsDestination, OpenTelemetry, RemoteLogsDestination, TraceDestination},
    maybe_start_render_loop,
};
use std::sync::Arc;
use std::{io::Cursor, path::PathBuf, time::Duration};
use time::OffsetDateTime;
use tokio::runtime::Builder;
use tracing::info;

mod app;

#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[derive(Debug)]
struct WalletArgs {
    wallet_private_key_path: Option<PathBuf>,
}

#[derive(Debug)]
struct ClusterArgs {
    rpc: String,
    ws_rpc: String,
}

/// `--name value`/`--name=value` first, falling back to the env var, matching clap's own
/// `#[clap(long, env)]` resolution order (flag wins over env).
fn value_or_env(args: &peregrine_core::cli::Args, flag: &str, env_var: &str) -> Option<String> {
    args.value(flag)
        .map(String::from)
        .or_else(|| std::env::var(env_var).ok())
}

/// Boolean env var, following `bool::from_str` ("true"/"false"), defaulting to false.
fn env_bool(env_var: &str) -> bool {
    std::env::var(env_var)
        .ok()
        .and_then(|v| v.parse::<bool>().ok())
        .unwrap_or(false)
}

/// clap's `value_parser = parse_trim_quotes` from `peregrine_client::cli`, replicated locally
/// since that helper is private to the upstream crate.
fn trim_quotes(s: &str) -> String {
    s.trim_matches('"').to_string()
}

/// clap's `value_parser = parse_duration_from_seconds` from `peregrine_client::cli`, replicated
/// locally since that helper is private to the upstream crate.
fn parse_duration_secs(s: &str) -> Result<Duration> {
    let secs: f64 = s
        .parse()
        .map_err(|e| anyhow::anyhow!("Invalid number: {e}"))?;
    if secs < 0.0 {
        bail!("Duration cannot be negative");
    }
    Ok(Duration::from_secs_f64(secs))
}

/// `LogOutput` derives clap's `ValueEnum` (not `std::str::FromStr`), so it needs its own parser
/// here now that clap is gone; matches the original `ignore_case = true`.
fn parse_log_output(s: &str) -> Result<LogOutput> {
    match s.to_ascii_lowercase().as_str() {
        "tui" => Ok(LogOutput::TUI),
        "tuiandconsole" => Ok(LogOutput::TUIAndConsole),
        "console" => Ok(LogOutput::Console),
        "json" => Ok(LogOutput::Json),
        "none" => Ok(LogOutput::None),
        other => bail!("invalid --logs value: '{other}'"),
    }
}

fn parse_cluster_args(args: &peregrine_core::cli::Args) -> ClusterArgs {
    let default_rpc = Cluster::Localnet.url().to_string();
    let default_ws_rpc = Cluster::Localnet.ws_url().to_string();
    ClusterArgs {
        rpc: value_or_env(args, "rpc", "RPC").unwrap_or(default_rpc),
        ws_rpc: value_or_env(args, "ws-rpc", "WS_RPC").unwrap_or(default_ws_rpc),
    }
}

fn parse_wallet_args(args: &peregrine_core::cli::Args) -> WalletArgs {
    WalletArgs {
        wallet_private_key_path: value_or_env(
            args,
            "wallet-private-key-path",
            "WALLET_PRIVATE_KEY_PATH",
        )
        .map(PathBuf::from),
    }
}

fn parse_train_args(args: &peregrine_core::cli::Args) -> Result<TrainArgs> {
    Ok(TrainArgs {
        identity_secret_key_path: value_or_env(
            args,
            "identity-secret-key-path",
            "IDENTITY_SECRET_KEY_PATH",
        )
        .map(PathBuf::from),
        bind_p2p_port: value_or_env(args, "bind-p2p-port", "BIND_P2P_PORT")
            .map(|v| v.parse())
            .transpose()?,
        bind_p2p_interface: value_or_env(args, "bind-p2p-interface", "BIND_P2P_INTERFACE"),
        iroh_relay: value_or_env(args, "iroh-relay", "IROH_RELAY")
            .unwrap_or_else(|| "peregrine".to_string())
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?,
        iroh_discovery: value_or_env(args, "iroh-discovery", "IROH_DISCOVERY")
            .unwrap_or_else(|| "n0".to_string())
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?,
        logs: parse_log_output(
            &value_or_env(args, "logs", "LOGS").unwrap_or_else(|| "tui".to_string()),
        )?,
        oltp_auth_header: value_or_env(args, "oltp-auth-header", "OLTP_AUTH_HEADER"),
        oltp_metrics_url: value_or_env(args, "oltp-metrics-url", "OLTP_METRICS_URL"),
        oltp_tracing_url: value_or_env(args, "oltp-tracing-url", "OLTP_TRACING_URL"),
        oltp_logs_url: value_or_env(args, "oltp-logs-url", "OLTP_LOGS_URL"),
        oltp_report_interval: parse_duration_secs(
            &value_or_env(args, "oltp-report-interval", "OLTP_REPORT_INTERVAL")
                .unwrap_or_else(|| "60.0".to_string()),
        )?,
        metrics_local_port: value_or_env(args, "metrics-local-port", "METRICS_LOCAL_PORT")
            .map(|v| v.parse())
            .transpose()?,
        run_id: trim_quotes(
            &value_or_env(args, "run-id", "RUN_ID")
                .ok_or_else(|| anyhow::anyhow!("--run-id is required"))?,
        ),
        data_parallelism: value_or_env(args, "data-parallelism", "DATA_PARALLELISM")
            .unwrap_or_else(|| "1".to_string())
            .parse()?,
        tensor_parallelism: value_or_env(args, "tensor-parallelism", "TENSOR_PARALLELISM")
            .unwrap_or_else(|| "1".to_string())
            .parse()?,
        micro_batch_size: value_or_env(args, "micro-batch-size", "MICRO_BATCH_SIZE")
            .unwrap_or_else(|| "1".to_string())
            .parse()?,
        write_gradients_dir: value_or_env(args, "write-gradients-dir", "WRITE_GRADIENTS_DIR")
            .map(PathBuf::from),
        eval_tasks: value_or_env(args, "eval-tasks", "EVAL_TASKS"),
        eval_seed: value_or_env(args, "eval-seed", "EVAL_SEED")
            .unwrap_or_else(|| "42".to_string())
            .parse()?,
        eval_task_max_docs: value_or_env(args, "eval-task-max-docs", "EVAL_TASK_MAX_DOCS")
            .map(|v| v.parse())
            .transpose()?,
        prompt_task: args.flag("prompt-task") || env_bool("PROMPT_TASK"),
        checkpoint_dir: value_or_env(args, "checkpoint-dir", "CHECKPOINT_DIR")
            .map(PathBuf::from),
        hub_repo: value_or_env(args, "hub-repo", "HUB_REPO"),
        gcs_bucket: value_or_env(args, "gcs-bucket", "GCS_BUCKET"),
        gcs_prefix: value_or_env(args, "gcs-prefix", "GCS_PREFIX"),
        hub_max_concurrent_downloads: value_or_env(
            args,
            "hub-max-concurrent-downloads",
            "HUB_MAX_CONCURRENT_DOWNLOADS",
        )
        .unwrap_or_else(|| "3".to_string())
        .parse()?,
        wandb_project: value_or_env(args, "wandb-project", "WANDB_PROJECT"),
        wandb_run: value_or_env(args, "wandb-run", "WANDB_RUN"),
        wandb_group: value_or_env(args, "wandb-group", "WANDB_GROUP"),
        wandb_entity: value_or_env(args, "wandb-entity", "WANDB_ENTITY"),
        write_log: value_or_env(args, "write-log", "WRITE_LOG").map(PathBuf::from),
        optim_stats_steps: value_or_env(args, "optim-stats-steps", "OPTIM_STATS_STEPS")
            .map(|v| v.parse())
            .transpose()?,
        grad_accum_in_fp32: args.flag("grad-accum-in-fp32") || env_bool("GRAD_ACCUM_IN_FP32"),
        dummy_training_delay_secs: value_or_env(
            args,
            "dummy-training-delay-secs",
            "DUMMY_TRAINING_DELAY_SECS",
        )
        .map(|v| v.parse())
        .transpose()?,
        max_concurrent_parameter_requests: value_or_env(
            args,
            "max-concurrent-parameter-requests",
            "MAX_CONCURRENT_PARAMETER_REQUESTS",
        )
        .unwrap_or_else(|| "8".to_string())
        .parse()?,
        max_concurrent_downloads: value_or_env(
            args,
            "max-concurrent-downloads",
            "MAX_CONCURRENT_DOWNLOADS",
        )
        .unwrap_or_else(|| "4".to_string())
        .parse()?,
        device: args.value_or("device", "auto").parse()?,
        sidecar_port: value_or_env(args, "sidecar-port", "SIDECAR_PORT")
            .map(|v| v.parse())
            .transpose()?,
        delete_old_steps: value_or_env(args, "delete-old-steps", "DELETE_OLD_STEPS")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(true),
        keep_steps: value_or_env(args, "keep-steps", "KEEP_STEPS")
            .unwrap_or_else(|| "3".to_string())
            .parse()?,
        events_dir: value_or_env(args, "events-dir", "EVENTS_DIR").map(PathBuf::from),
        keep_event_files: Some(
            value_or_env(args, "keep-event-files", "KEEP_EVENT_FILES")
                .unwrap_or_else(|| "5".to_string())
                .parse()?,
        ),
    })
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

async fn async_main() -> Result<()> {
    let cli = peregrine_core::cli::Args::parse(std::env::args().skip(1));

    match cli.subcommand() {
        Some("show-static-p2p-identity") => {
            let identity_secret_key_path = cli.positionals().get(1).map(PathBuf::from);
            print_identity_keys(identity_secret_key_path.as_ref())
        }
        Some("create-static-p2p-identity") => {
            let save_path: PathBuf = cli
                .positionals()
                .get(1)
                .map(PathBuf::from)
                .ok_or_else(|| anyhow::anyhow!("save_path is required"))?;

            let identity_secret_key = SecretKey::generate();
            std::fs::write(&save_path, identity_secret_key.to_bytes())?;
            print_identity_keys(Some(&save_path))?;
            println!("Wrote secret key to {}", save_path.display());
            Ok(())
        }
        Some("train") => {
            let cluster = parse_cluster_args(&cli);
            let wallet = parse_wallet_args(&cli);
            let args = parse_train_args(&cli)?;
            let rpc_2 = cli.value_or("rpc-2", "").to_string();
            let ws_rpc_2 = cli.value_or("ws-rpc-2", "").to_string();
            let rpc_3 = cli.value_or("rpc-3", "").to_string();
            let ws_rpc_3 = cli.value_or("ws-rpc-3", "").to_string();
            let authorizer: Option<Pubkey> = value_or_env(&cli, "authorizer", "AUTHORIZER")
                .map(|v| v.parse())
                .transpose()?;

            peregrine_client::prepare_environment();
            info!(
                "============ Client Startup at {} ============",
                OffsetDateTime::now_utc()
            );

            let wallet_keypair: Arc<Keypair> = Arc::new(wallet.try_into()?);
            info!("Solana wallet pubkey: {}", wallet_keypair.pubkey());

            if let Some(events_dir) = &args.events_dir {
                let node_id = wallet_keypair.pubkey().to_string();
                let node_events_dir = events_dir.join(&node_id);
                let run_context = RunStarted {
                    run_id: args.run_id.clone(),
                    node_id,
                    config: std::env::var("CONFIG_HASH").unwrap_or_default(),
                    peregrine_version: env!("CARGO_PKG_VERSION").to_string(),
                };
                EventStore::init(vec![Box::new(FileBackend::new(
                    &node_events_dir,
                    0,
                    run_context,
                    args.keep_event_files,
                )?)]);
            }

            let logger = peregrine_tui::logging()
                .with_output(args.logs)
                .with_log_file(args.write_log.clone())
                .with_metrics_destination(args.oltp_metrics_url.clone().map(|endpoint| {
                    MetricsDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: args.oltp_auth_header.clone(),
                        report_interval: args.oltp_report_interval,
                    })
                }))
                .with_trace_destination(args.oltp_tracing_url.clone().map(|endpoint| {
                    TraceDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: args.oltp_auth_header.clone(),
                        report_interval: args.oltp_report_interval,
                    })
                }))
                .with_remote_logs(args.oltp_logs_url.clone().map(|endpoint| {
                    RemoteLogsDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: args.oltp_auth_header.clone(),
                        report_interval: Duration::from_secs(4),
                    })
                }))
                .with_service_info(ServiceInfo {
                    name: "peregrine-solana-client".to_string(),
                    instance_id: wallet_keypair.pubkey().to_string(),
                    namespace: "peregrine".to_string(),
                    deployment_environment: std::env::var("DEPLOYMENT_ENV")
                        .unwrap_or("development".to_string()),
                    run_id: Some(args.run_id.clone()),
                })
                .init()?;

            let (cancel, tx_tui_state) = maybe_start_render_loop(
                (args.logs == LogOutput::TUI).then(|| Tabs::new(Default::default(), &TAB_NAMES)),
            )?;

            let backup_clusters: Vec<_> = [(rpc_2, ws_rpc_2), (rpc_3, ws_rpc_3)]
                .into_iter()
                .filter_map(|(rpc, ws)| {
                    if rpc.is_empty() || ws.is_empty() {
                        None
                    } else {
                        Some(Cluster::Custom(rpc, ws))
                    }
                })
                .collect();

            let app = build_app(AppParams {
                cancel,
                tx_tui_state,
                wallet_keypair,
                cluster: cluster.into(),
                backup_clusters,
                authorizer,
                train_args: args,
            })
            .await?;

            app.run().await?;
            logger.shutdown()?;

            Ok(())
        }
        Some("predownload") => {
            use anchor_client::solana_sdk::commitment_config::CommitmentConfig;

            let cluster = parse_cluster_args(&cli);
            let run_id = value_or_env(&cli, "run-id", "RUN_ID")
                .ok_or_else(|| anyhow::anyhow!("--run-id is required"))?;
            let model = cli.flag("model") || env_bool("MODEL");
            let eval_tasks = value_or_env(&cli, "eval-tasks", "EVAL_TASKS");
            let hub_max_concurrent_downloads = value_or_env(
                &cli,
                "hub-max-concurrent-downloads",
                "HUB_MAX_CONCURRENT_DOWNLOADS",
            )
            .unwrap_or_else(|| "3".to_string())
            .parse()?;

            // Create a read-only backend (no wallet needed)
            let dummy_keypair = Keypair::new();
            let backend = SolanaBackend::new(
                cluster.into(),
                vec![],
                Arc::new(dummy_keypair),
                CommitmentConfig::confirmed(),
            )?;

            let coordinator_instance =
                peregrine_solana_coordinator::find_coordinator_instance(&run_id);
            let coordinator_instance_state = backend
                .get_coordinator_instance(&coordinator_instance)
                .await?;

            let coordinator_account_state = backend
                .get_coordinator_account(&coordinator_instance_state.coordinator_account)
                .await?
                .state
                .coordinator;

            if model {
                #[allow(irrefutable_let_patterns)]
                let Model::LLM(model_config) = coordinator_account_state.model else {
                    bail!("Model is not an LLM, unsure how to predownload.");
                };

                match model_config.checkpoint {
                    Checkpoint::Ephemeral => {
                        bail!("Can't predownload model with ephemeral checkpoint.")
                    }
                    Checkpoint::Dummy(hub_repo)
                    | Checkpoint::Hub(hub_repo)
                    | Checkpoint::P2P(hub_repo) => {
                        let repo_id = hub_repo.repo_id.to_string();
                        let revision = hub_repo.revision.map(|s| s.to_string());
                        println!(
                            "Predownloading model {repo_id} revision {}",
                            revision.as_ref().unwrap_or(&"main".to_string())
                        );

                        let hub_read_token = std::env::var("HF_TOKEN").ok();
                        let cache_folder = None; // Uses HF_HOME env var

                        peregrine_data_provider::download_model_repo_async(
                            &repo_id,
                            revision,
                            cache_folder,
                            hub_read_token,
                            Some(hub_max_concurrent_downloads),
                            true,
                        )
                        .await?;
                    }
                    Checkpoint::Gcs(gcs_repo) | Checkpoint::P2PGcs(gcs_repo) => {
                        let bucket = gcs_repo.bucket.to_string();
                        let prefix: Option<String> = gcs_repo.prefix.map(|p| p.to_string());
                        println!(
                            "Predownloading model from gs://{}/{}",
                            bucket,
                            prefix.as_deref().unwrap_or("")
                        );

                        peregrine_data_provider::download_model_from_gcs_async(
                            &bucket,
                            prefix.as_deref(),
                        )
                        .await?;
                    }
                };

                println!("Model predownloaded successfully.");
            }

            if let Some(eval_tasks) = eval_tasks {
                let _ = TrainArgs::eval_tasks_from_args(&eval_tasks, 0)?;
                println!("Eval tasks `{eval_tasks}` predownloaded successfully.");
            }

            Ok(())
        }
        other => bail!(
            "Unknown or missing subcommand: {:?}. Expected one of: show-static-p2p-identity, create-static-p2p-identity, train, predownload",
            other
        ),
    }
}

fn main() -> Result<()> {
    #[cfg(feature = "python")]
    peregrine_python_extension_impl::init_embedded_python()?;

    let runtime = Builder::new_multi_thread()
        .enable_io()
        .enable_time()
        .max_blocking_threads(8192)
        .thread_stack_size(10 * 1024 * 1024)
        .build()
        .unwrap();
    let ret = runtime.block_on(async_main());
    runtime.shutdown_timeout(Duration::from_millis(1000));
    ret
}
