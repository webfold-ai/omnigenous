use anyhow::{Result, bail};
use futures::future::try_join_all;
use std::process::{Command, Stdio};
use tracing::{error, info, warn};

#[derive(Debug)]
enum Commands {
    Python {
        /// Address of the main node
        main_host: String,

        /// Port for coordination
        port: u16,

        /// World size for distributed training
        world_size: usize,

        /// Start rank for distributed training
        start_rank: usize,

        start_device: Option<usize>,

        num_local_ranks: Option<usize>,

        /// Backend for torch.distributed (default: nccl)
        backend: String,
    },

    /// Run Rust sidecar process (TODO: implement)
    Rust,
}

/// `--flag value` (or `--flag=value`), falling back to the `env_var` environment variable if the
/// flag wasn't passed -- matches clap's `#[arg(long, env)]` resolution order.
fn value_or_env(args: &peregrine_core::cli::Args, flag: &str, env_var: &str) -> Option<String> {
    args.value(flag)
        .map(String::from)
        .or_else(|| std::env::var(env_var).ok())
}

/// [`value_or_env`] then `FromStr`, erroring with a clear message naming both the flag and the
/// env var if neither was set.
fn parse_required<T: std::str::FromStr>(
    args: &peregrine_core::cli::Args,
    flag: &str,
    env_var: &str,
) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    let raw = value_or_env(args, flag, env_var)
        .ok_or_else(|| anyhow::anyhow!("missing required --{flag} (or ${env_var})"))?;
    raw.parse::<T>().map_err(|e| anyhow::anyhow!("--{flag}: {e}"))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let args = peregrine_core::cli::Args::parse(std::env::args().skip(1));

    let command = match args.subcommand() {
        Some("python") => Commands::Python {
            main_host: parse_required(&args, "main-host", "PEREGRINE_MAIN_HOST")?,
            port: args.value_or("port", "34567").parse()?,
            world_size: parse_required(&args, "world-size", "PEREGRINE_WORLD_SIZE")?,
            start_rank: parse_required(&args, "start-rank", "PEREGRINE_START_RANK")?,
            start_device: args.value("start-device").map(|v| v.parse()).transpose()?,
            num_local_ranks: args
                .value("num-local-ranks")
                .map(|v| v.parse())
                .transpose()?,
            backend: args.value_or("backend", "nccl").to_string(),
        },
        Some("rust") => Commands::Rust,
        other => bail!(
            "peregrine-sidecar: expected subcommand `python` or `rust`, got {other:?}"
        ),
    };

    match command {
        Commands::Python {
            main_host,
            port,
            world_size,
            start_rank,
            start_device,
            num_local_ranks,
            backend,
        } => {
            if !tch::Cuda::is_available() {
                bail!("CUDA not avaiable");
            }

            let num_local_ranks =
                num_local_ranks.unwrap_or_else(|| tch::Cuda::device_count() as usize);
            let computed_last_rank = start_rank + num_local_ranks - 1;
            let last_rank = std::cmp::min(computed_last_rank, world_size - 1);
            if computed_last_rank >= world_size {
                warn!(
                    "The computed last rank was {computed_last_rank} and world size is {world_size}. Will only spawn ranks up to {}",
                    world_size - 1
                );
            }

            info!(
                "Starting Python sidecars for ranks {} to {}",
                start_rank,
                world_size - 1
            );

            // Spawn all tasks
            let mut sidecar_tasks = Vec::new();
            for rank in start_rank..=last_rank {
                let main_host = main_host.clone();
                let backend = backend.clone();
                let parent_pid = std::process::id();

                sidecar_tasks.push(tokio::spawn(async move {
                    info!("Starting Python sidecars for rank {}", rank);
                    let start_device = start_device.unwrap_or_default();
                    let device = rank - start_rank + start_device;

                    run_python_sidecar(
                        main_host, port, world_size, rank, device, backend, parent_pid,
                    )
                    .await
                }));
            }

            match try_join_all(sidecar_tasks).await {
                Ok(_) => info!("Sidecar processes completed successfully"),
                Err(e) => bail!("One or more sidecar processes failed with error: {e}"),
            }

            Ok(())
        }
        Commands::Rust => {
            unimplemented!("Rust sidecar not yet implemented");
        }
    }
}

async fn run_python_sidecar(
    main_host: String,
    port: u16,
    world_size: usize,
    rank: usize,
    device: usize,
    backend: String,
    parent_pid: u32,
) -> Result<()> {
    let init_method = format!("tcp://{main_host}:{port}");

    info!(
        "Connecting to master at {} (rank {} to {})",
        init_method, rank, world_size
    );

    let mut cmd = Command::new("python");
    cmd.arg("-m")
        .arg("peregrine.sidecar")
        .arg("--backend")
        .arg(&backend)
        .arg("--init-method")
        .arg(&init_method)
        .arg("--world-size")
        .arg(world_size.to_string())
        .arg("--rank")
        .arg(rank.to_string())
        .arg("--device")
        .arg(device.to_string())
        .arg("--parent-pid")
        .arg(parent_pid.to_string());

    // forward IO for logging
    cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());

    info!("Executing: {cmd:?}",);

    let mut child = cmd.spawn()?;
    let exit_status = child.wait()?;

    if exit_status.success() {
        info!("Python sidecar completed successfully");
        Ok(())
    } else {
        error!(
            "Python sidecar failed with exit code: {:?}",
            exit_status.code()
        );
        bail!("Python sidecar process failed")
    }
}
