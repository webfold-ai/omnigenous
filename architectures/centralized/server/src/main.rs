mod app;
mod dashboard;

use anyhow::{Context, Result, bail};
use app::{App, DataServerInfo};
use peregrine_core::cli::Args;
use peregrine_coordinator::Coordinator;
use peregrine_tui::{
    LogOutput, ServiceInfo,
    logging::{MetricsDestination, OpenTelemetry, RemoteLogsDestination, TraceDestination},
};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tracing::{error, info};

#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// Starts the server and launches the coordinator with the declared configuration.
#[derive(Debug, Clone)]
struct RunArgs {
    /// Path to TOML of Coordinator state
    state: PathBuf,

    /// Port for the server, which clients will use to connect. if not specified, a random free port will be chosen.
    server_port: Option<u16>,

    /// Defaults to true if absent or passed bare (`--tui`); pass `--tui=false` to disable.
    tui: bool,

    /// Path to TOML of data server config
    data_config: Option<PathBuf>,

    /// Path to save the server and coordinator state.
    save_state_dir: Option<PathBuf>,

    /// Directory to write event files for the observer.
    /// Coordinator state changes are appended to `{events_dir}/coordinator/state.bin`.
    events_dir: Option<PathBuf>,

    /// Sets the warmup time for the run. This overrides the `warmup_time` declared in the state file.
    init_warmup_time: Option<u64>,

    /// Automatically withdraw clients that disconnect from the server.
    /// Defaults to true if absent or passed bare (`--withdraw-on-disconnect`); pass
    /// `--withdraw-on-disconnect=false` to disable.
    withdraw_on_disconnect: bool,

    /// An auth header string for an opentelemetry endpoint. Used for both logging and metrics.
    pub oltp_auth_header: Option<String>,

    /// A URL for sending opentelemetry metrics. probably ends in /v1/metrics
    pub oltp_metrics_url: Option<String>,

    /// A URL for sending opentelemetry traces. probably ends in /v1/traces
    pub oltp_tracing_url: Option<String>,

    /// A URL for sending opentelemetry logs. probably ends in /v1/logs
    pub oltp_logs_url: Option<String>,
}

impl RunArgs {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(RunArgs {
            state: args
                .value("state")
                .ok_or_else(|| anyhow::anyhow!("--state is required"))?
                .into(),
            server_port: args
                .value("server-port")
                .or_else(|| args.value("s"))
                .map(|v| v.parse())
                .transpose()?,
            tui: args.value("tui").map(|v| v != "false").unwrap_or(true),
            data_config: args.value("data-config").map(PathBuf::from),
            save_state_dir: args.value("save-state-dir").map(PathBuf::from),
            events_dir: args.value("events-dir").map(PathBuf::from),
            init_warmup_time: args
                .value("init-warmup-time")
                .map(|v| v.parse())
                .transpose()?,
            withdraw_on_disconnect: args
                .value("withdraw-on-disconnect")
                .map(|v| v != "false")
                .unwrap_or(true),
            oltp_auth_header: args
                .value("oltp-auth-header")
                .map(String::from)
                .or_else(|| std::env::var("OLTP_AUTH_HEADER").ok()),
            oltp_metrics_url: args
                .value("oltp-metrics-url")
                .map(String::from)
                .or_else(|| std::env::var("OLTP_METRICS_URL").ok()),
            oltp_tracing_url: args
                .value("oltp-tracing-url")
                .map(String::from)
                .or_else(|| std::env::var("OLTP_TRACING_URL").ok()),
            oltp_logs_url: args
                .value("oltp-logs-url")
                .map(String::from)
                .or_else(|| std::env::var("OLTP_LOGS_URL").ok()),
        })
    }
}

fn load_config_state(
    state_path: PathBuf,
    data_config_path: Option<PathBuf>,
) -> Result<(Coordinator, Option<DataServerInfo>)> {
    let coordinator: Coordinator = toml::from_str(std::str::from_utf8(
        &std::fs::read(&state_path).with_context(|| {
            format!("failed to read coordinator state toml file {state_path:?}")
        })?,
    )?)?;

    if let Err(err) = coordinator.config.check_error() {
        bail!("Invalid coordinator config {err:?}");
    }

    let data_server_config = match data_config_path {
        Some(config_path) => {
            let mut data_config: DataServerInfo = toml::from_str(std::str::from_utf8(
                &std::fs::read(&config_path).with_context(|| {
                    format!("failed to read data server config toml file {config_path:?}")
                })?,
            )?)
            .with_context(|| {
                format!("failed to parse data server config toml file {config_path:?}")
            })?;

            // data dir, if relative, should be relative to the config's path.
            if !data_config.dir.is_absolute() {
                let config_dir = Path::new(&config_path).parent().unwrap_or(Path::new(""));
                data_config.dir = config_dir.join(data_config.dir);
            }
            Some(data_config)
        }
        None => None,
    };

    Ok((coordinator, data_server_config))
}

#[tokio::main]
async fn main() -> Result<()> {
    #[cfg(feature = "python")]
    peregrine_python_extension_impl::init_embedded_python()?;

    let args = Args::parse(std::env::args().skip(1));

    match args.subcommand() {
        // Checks that the configuration declared in the `state.toml` file is valid.
        Some("validate-config") => {
            let state_path: PathBuf = args
                .value("state")
                .ok_or_else(|| anyhow::anyhow!("--state is required"))?
                .into();
            let data_config_path = args.value("data-config").map(PathBuf::from);

            let config = load_config_state(state_path, data_config_path);
            let _ = peregrine_tui::logging::logging().init()?;
            match config {
                Ok(_) => info!("Configs are OK!"),
                Err(err) => {
                    error!("Error found in config: {err:#}");
                    std::process::exit(1);
                }
            }
        }
        // Starts the server and launches the coordinator with the declared configuration.
        Some("run") => {
            let run_args = RunArgs::from_args(&args)?;

            let config = load_config_state(run_args.state, run_args.data_config);
            let logger = peregrine_tui::logging::logging()
                .with_output(if run_args.tui {
                    LogOutput::TUI
                } else {
                    LogOutput::Console
                })
                .with_metrics_destination(run_args.oltp_metrics_url.clone().map(|endpoint| {
                    MetricsDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: run_args.oltp_auth_header.clone(),
                        report_interval: Duration::from_secs(60),
                    })
                }))
                .with_trace_destination(run_args.oltp_tracing_url.clone().map(|endpoint| {
                    TraceDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: run_args.oltp_auth_header.clone(),
                        report_interval: Duration::from_secs(10),
                    })
                }))
                .with_remote_logs(run_args.oltp_logs_url.clone().map(|endpoint| {
                    RemoteLogsDestination::OpenTelemetry(OpenTelemetry {
                        endpoint,
                        authorization_header: run_args.oltp_auth_header.clone(),
                        report_interval: Duration::from_secs(4),
                    })
                }))
                .with_service_info(ServiceInfo {
                    name: "peregrine-centralized-server".to_string(),
                    instance_id: "server".to_string(),
                    namespace: "peregrine".to_string(),
                    deployment_environment: std::env::var("DEPLOYMENT_ENV")
                        .unwrap_or("development".to_string()),
                    run_id: None,
                })
                .init()?;
            match config {
                Ok(config) => {
                    App::new(
                        run_args.tui,
                        config.0,
                        config.1,
                        run_args.server_port,
                        run_args.save_state_dir,
                        run_args.events_dir,
                        run_args.init_warmup_time,
                        run_args.withdraw_on_disconnect,
                    )
                    .await?
                    .run()
                    .await?
                }
                Err(err) => error!("Error found in config: {err:#}"),
            }
            logger.shutdown()?;
        }
        other => {
            bail!(
                "unknown or missing subcommand {other:?}; valid subcommands are: \
                 validate-config, run"
            );
        }
    }

    Ok(())
}
