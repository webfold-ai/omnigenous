use crate::app::{build_app, Tabs, TAB_NAMES};

use anyhow::Result;
use peregrine_client::{print_identity_keys, read_identity_secret_key, TrainArgs};
use peregrine_core::cli::Args;
use peregrine_event_sourcing::{EventStore, FileBackend, RunStarted};
use peregrine_network::SecretKey;
use peregrine_tui::{
    logging::{MetricsDestination, OpenTelemetry, RemoteLogsDestination, TraceDestination},
    maybe_start_render_loop, LogOutput, ServiceInfo,
};
use std::{path::PathBuf, time::Duration};
use time::OffsetDateTime;
use tokio::runtime::Builder;
use tracing::info;

mod app;

#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

async fn async_main() -> Result<()> {
    let args = Args::parse(std::env::args().skip(1));

    match args.subcommand() {
        // Displays the client's unique identifier, used to participate in training runs.
        Some("show-identity") => {
            let identity_secret_key_path =
                args.value("identity-secret-key-path").map(PathBuf::from);
            print_identity_keys(identity_secret_key_path.as_ref())
        }
        // Allows the client to join a training run and contribute to the model's training process.
        Some("train") => {
            let server_addr = args
                .value("server-addr")
                .map(String::from)
                .or_else(|| std::env::var("SERVER_ADDR").ok())
                .ok_or_else(|| {
                    anyhow::anyhow!("--server-addr is required (or set $SERVER_ADDR)")
                })?;
            let args = TrainArgs::from_args(&args)?;

            peregrine_client::prepare_environment();

            info!(
                "============ Client Startup at {} ============",
                OffsetDateTime::now_utc()
            );

            let identity_secret_key =
                read_identity_secret_key(args.identity_secret_key_path.as_ref())?
                    .unwrap_or_else(SecretKey::generate);

            if let Some(events_dir) = &args.events_dir {
                let node_id = identity_secret_key.public().to_string();
                let node_events_dir = events_dir.join(&node_id);
                let run_context = RunStarted {
                    run_id: args.run_id.clone(),
                    node_id,
                    config: format!("{args:?}"),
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
                    name: "peregrine-centralized-client".to_string(),
                    instance_id: identity_secret_key.public().to_string(),
                    namespace: "peregrine".to_string(),
                    deployment_environment: std::env::var("DEPLOYMENT_ENV")
                        .unwrap_or("development".to_string()),
                    run_id: Some(args.run_id.clone()),
                })
                .init()?;

            let (cancel, tx_tui_state) = maybe_start_render_loop(
                (args.logs == LogOutput::TUI).then(|| Tabs::new(Default::default(), &TAB_NAMES)),
            )?;

            let (mut app, allowlist, p2p, state_options) =
                build_app(cancel, server_addr, tx_tui_state, args)
                    .await
                    .unwrap();

            app.run(allowlist, p2p, state_options).await?;
            logger.shutdown()?;

            Ok(())
        }
        other => anyhow::bail!(
            "unknown or missing subcommand {other:?}; valid subcommands are: show-identity, train"
        ),
    }
}

fn main() -> Result<()> {
    #[cfg(feature = "python")]
    peregrine_python_extension_impl::init_embedded_python()?;

    // let shutdown_handler =
    let runtime = Builder::new_multi_thread()
        .enable_io()
        .enable_time()
        .max_blocking_threads(8192)
        .thread_stack_size(10 * 1024 * 1024)
        .build()
        .unwrap();
    runtime.block_on(async_main())?;
    // shutdown_handler.shutdown()?;
    Ok(())
}
