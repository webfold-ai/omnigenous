#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
use crate::{CheckpointConfig, WandBInfo};
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
use crate::UploadInfo;
use bedrock::cli::Args;
use webtrain_data_provider::GcsUploadInfo;
#[cfg(feature = "legacy-hf")]
use webtrain_data_provider::HubUploadInfo;
#[cfg(feature = "legacy-hf")]
use webtrain_eval::tasktype_from_name;
#[cfg(feature = "legacy-hf")]
use webtrain_modeling::Devices;
#[cfg(feature = "legacy-iroh")]
use webtrain_network::{DiscoveryMode, RelayKind, SecretKey};
use webtrain_tui::LogOutput;
use std::{path::PathBuf, time::Duration};

#[cfg(feature = "legacy-iroh")]
pub fn read_identity_secret_key(
    identity_secret_key_path: Option<&PathBuf>,
) -> Result<Option<SecretKey>> {
    let raw_identity_secret_key = std::env::var("RAW_IDENTITY_SECRET_KEY").ok();
    let bytes: [u8; 32] = match (raw_identity_secret_key, identity_secret_key_path) {
        (None, None) => return Ok(None),
        (Some(raw), None) => {
            let vals = hex::decode(raw)?;
            let l = vals.len();
            vals.try_into().map_err(|_| {
                anyhow!(
                    "invalid raw identity secret key, expected 32 bytes, got {}",
                    l
                )
            })?
        }

        (None, Some(key_file)) => std::fs::read(key_file)?
            .try_into()
            .map_err(|_| anyhow!("key file {key_file:?} was not 32 bytes long."))?,

        _ => unreachable!(),
    };
    Ok(Some(SecretKey::from_bytes(&bytes)))
}

#[cfg(feature = "legacy-iroh")]
pub fn print_identity_keys(key: Option<&PathBuf>) -> Result<()> {
    let key = read_identity_secret_key(key)?.ok_or_else(|| {
        anyhow!("Use --identity-secret-key-path or use `RAW_IDENTITY_SECRET_KEY` env variable")
    })?;
    println!("Public key: {}", key.public());
    println!("Secret key: {}", hex::encode(key.to_bytes()));
    Ok(())
}

fn parse_trim_quotes(s: &str) -> Result<String, String> {
    Ok(s.trim_matches('"').to_string())
}

#[derive(Debug)]
#[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
pub struct TrainArgs {
    /// Path to the clients secret key. Create a new random one running `openssl rand 32 > secret.key`. If not provided a random one will be generated.
    pub identity_secret_key_path: Option<PathBuf>,

    /// Sets the port for the client's P2P network participation. If not provided, a random port will be chosen.
    pub bind_p2p_port: Option<u16>,

    /// Sets the network interface for the client's P2P network participation. If not provided, will bind to all interfaces.
    pub bind_p2p_interface: Option<String>,

    /// What relays to use - public n0 or the private Psyche ones
    pub iroh_relay: RelayKind,

    /// What discovery to use - public n0 or local
    pub iroh_discovery: DiscoveryMode,

    /// Sets clients logs interface
    /// tui: Enables a terminal-based graphical interface for monitoring analytics.
    /// console: standard logs
    /// json: standard logs with json format
    pub logs: LogOutput,

    /// An auth header string for an opentelemetry endpoint. Used for both logging and metrics.
    pub oltp_auth_header: Option<String>,

    /// A URL for sending opentelemetry metrics. probably ends in /v1/metrics
    pub oltp_metrics_url: Option<String>,

    /// A URL for sending opentelemetry traces. probably ends in /v1/traces
    pub oltp_tracing_url: Option<String>,

    /// A URL for sending opentelemetry logs. probably ends in /v1/logs
    pub oltp_logs_url: Option<String>,

    /// how often to report metrics thru opentelemetry
    pub oltp_report_interval: Duration,

    /// If present, output some metrics & stats via this TCP port in JSON format. Useful for debugging or local integration.
    pub metrics_local_port: Option<u16>,

    /// A unique identifier for the training run. This ID allows the client to join a specific active run.
    pub run_id: String,

    pub data_parallelism: usize,

    pub tensor_parallelism: usize,

    pub micro_batch_size: usize,

    /// If provided, every shared gradient this client sees will be written to this directory.
    pub write_gradients_dir: Option<PathBuf>,

    pub eval_tasks: Option<String>,

    pub eval_seed: u64,

    pub eval_task_max_docs: Option<usize>,

    // enable the execution of the model prompting task
    pub prompt_task: bool,

    /// If provided, every model parameters update will be save in this directory after each epoch.
    pub checkpoint_dir: Option<PathBuf>,

    /// Path to the Hugging Face repository containing model data and configuration.
    pub hub_repo: Option<String>,

    /// Name of the GCS bucket containing model data and configuration.
    pub gcs_bucket: Option<String>,

    /// Prefix within the GCS bucket for model data and configuration.
    pub gcs_prefix: Option<String>,

    pub hub_max_concurrent_downloads: usize,

    pub wandb_project: Option<String>,

    pub wandb_run: Option<String>,

    pub wandb_group: Option<String>,

    pub wandb_entity: Option<String>,

    pub write_log: Option<PathBuf>,

    pub optim_stats_steps: Option<u32>,

    pub grad_accum_in_fp32: bool,

    pub dummy_training_delay_secs: Option<u64>,

    pub max_concurrent_parameter_requests: usize,

    pub max_concurrent_downloads: usize,

    /// Device(s) to use: auto, cpu, mps, cuda, cuda:N, cuda:X,Y,Z
    pub device: Devices,

    pub sidecar_port: Option<u16>,

    pub delete_old_steps: bool,

    pub keep_steps: u32,

    /// If provided, events will be written to a subdir in here, named after the node's ID.
    pub events_dir: Option<PathBuf>,

    /// Number of epoch event files to keep on disk. Older files are deleted during rotation.
    pub keep_event_files: Option<usize>,
}

/// clap's derived `bool` fields (with no explicit `default_value`) are `ArgAction::SetTrue`
/// switches: presence on the command line always forces `true`, and absence falls back to
/// `default`. With an `env` var attached, the env var supplies an explicit true/false override
/// when the flag itself isn't passed on the command line.
fn bool_flag(args: &Args, name: &str, env_var: &str, default: bool) -> bool {
    if args.flag(name) {
        return true;
    }
    std::env::var(env_var)
        .ok()
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(default)
}

/// Fetch a raw string value for `name`, falling back to the `env_var` environment variable
/// when the flag wasn't passed (mirrors clap's `#[clap(long, env)]` field resolution order).
fn value_or_env(args: &Args, name: &str, env_var: &str) -> Option<String> {
    args.value(name)
        .map(String::from)
        .or_else(|| std::env::var(env_var).ok())
}

impl TrainArgs {
    #[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
    pub fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            identity_secret_key_path: args
                .value("identity-secret-key-path")
                .or_else(|| args.value("i"))
                .map(String::from)
                .or_else(|| std::env::var("IDENTITY_SECRET_KEY_PATH").ok())
                .map(PathBuf::from),

            bind_p2p_port: value_or_env(args, "bind-p2p-port", "BIND_P2P_PORT")
                .map(|v| v.parse())
                .transpose()?,

            bind_p2p_interface: value_or_env(args, "bind-p2p-interface", "BIND_P2P_INTERFACE"),

            iroh_relay: value_or_env(args, "iroh-relay", "IROH_RELAY")
                .unwrap_or_else(|| "psyche".to_string())
                .parse()
                .map_err(|e: String| anyhow!(e))?,

            iroh_discovery: value_or_env(args, "iroh-discovery", "IROH_DISCOVERY")
                .unwrap_or_else(|| "n0".to_string())
                .parse()
                .map_err(|e: String| anyhow!(e))?,

            logs: match value_or_env(args, "logs", "LOGS") {
                Some(v) => v.parse()?,
                None => LogOutput::TUI,
            },

            oltp_auth_header: value_or_env(args, "oltp-auth-header", "OLTP_AUTH_HEADER"),

            oltp_metrics_url: value_or_env(args, "oltp-metrics-url", "OLTP_METRICS_URL"),

            oltp_tracing_url: value_or_env(args, "oltp-tracing-url", "OLTP_TRACING_URL"),

            oltp_logs_url: value_or_env(args, "oltp-logs-url", "OLTP_LOGS_URL"),

            oltp_report_interval: parse_duration_from_seconds(
                &value_or_env(args, "oltp-report-interval", "OLTP_REPORT_INTERVAL")
                    .unwrap_or_else(|| "60.0".to_string()),
            )
            .map_err(|e| anyhow!(e))?,

            metrics_local_port: value_or_env(args, "metrics-local-port", "METRICS_LOCAL_PORT")
                .map(|v| v.parse())
                .transpose()?,

            run_id: parse_trim_quotes(
                &value_or_env(args, "run-id", "RUN_ID")
                    .ok_or_else(|| anyhow!("--run-id (or RUN_ID env var) is required"))?,
            )
            .map_err(|e| anyhow!(e))?,

            data_parallelism: value_or_env(args, "data-parallelism", "DATA_PARALLELISM")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(1),

            tensor_parallelism: value_or_env(args, "tensor-parallelism", "TENSOR_PARALLELISM")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(1),

            micro_batch_size: value_or_env(args, "micro-batch-size", "MICRO_BATCH_SIZE")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(1),

            write_gradients_dir: value_or_env(args, "write-gradients-dir", "WRITE_GRADIENTS_DIR")
                .map(PathBuf::from),

            eval_tasks: value_or_env(args, "eval-tasks", "EVAL_TASKS"),

            eval_seed: value_or_env(args, "eval-seed", "EVAL_SEED")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(42),

            eval_task_max_docs: value_or_env(args, "eval-task-max-docs", "EVAL_TASK_MAX_DOCS")
                .map(|v| v.parse())
                .transpose()?,

            prompt_task: bool_flag(args, "prompt-task", "PROMPT_TASK", false),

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
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(3),

            wandb_project: value_or_env(args, "wandb-project", "WANDB_PROJECT"),

            wandb_run: value_or_env(args, "wandb-run", "WANDB_RUN"),

            wandb_group: value_or_env(args, "wandb-group", "WANDB_GROUP"),

            wandb_entity: value_or_env(args, "wandb-entity", "WANDB_ENTITY"),

            write_log: value_or_env(args, "write-log", "WRITE_LOG").map(PathBuf::from),

            optim_stats_steps: value_or_env(args, "optim-stats-steps", "OPTIM_STATS_STEPS")
                .map(|v| v.parse())
                .transpose()?,

            grad_accum_in_fp32: bool_flag(args, "grad-accum-in-fp32", "GRAD_ACCUM_IN_FP32", false),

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
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(8),

            max_concurrent_downloads: value_or_env(
                args,
                "max-concurrent-downloads",
                "MAX_CONCURRENT_DOWNLOADS",
            )
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(4),

            // No `env` on the original clap field - CLI-only, defaulting to "auto".
            device: args.value_or("device", "auto").parse()?,

            sidecar_port: value_or_env(args, "sidecar-port", "SIDECAR_PORT")
                .map(|v| v.parse())
                .transpose()?,

            delete_old_steps: bool_flag(args, "delete-old-steps", "DELETE_OLD_STEPS", true),

            keep_steps: value_or_env(args, "keep-steps", "KEEP_STEPS")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(3),

            events_dir: value_or_env(args, "events-dir", "EVENTS_DIR").map(PathBuf::from),

            keep_event_files: Some(
                value_or_env(args, "keep-event-files", "KEEP_EVENT_FILES")
                    .unwrap_or_else(|| "5".to_string())
                    .parse()?,
            ),
        })
    }
}

impl TrainArgs {
    #[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
    pub fn wandb_info(&self, run_name: String) -> Result<Option<WandBInfo>> {
        let wandb_info = match std::env::var("WANDB_API_KEY") {
            Ok(wandb_api_key) => Some(WandBInfo {
                project: self.wandb_project.clone().unwrap_or("psyche".to_string()),
                run: self.wandb_run.clone().unwrap_or(run_name),
                entity: self.wandb_entity.clone(),
                api_key: wandb_api_key,
                group: self.wandb_group.clone(),
            }),
            Err(_) => {
                match self.wandb_entity.is_some()
                    || self.wandb_run.is_some()
                    || self.wandb_project.is_some()
                    || self.wandb_group.is_some()
                {
                    true => bail!(
                        "WANDB_API_KEY environment variable must be set for wandb integration"
                    ),
                    false => None,
                }
            }
        };
        Ok(wandb_info)
    }

    #[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
    pub fn checkpoint_config(&self) -> Result<Option<CheckpointConfig>> {
        let hub_read_token = std::env::var("HF_TOKEN").ok();

        if self.hub_repo.is_some() && self.gcs_bucket.is_some() {
            bail!("Use either GCS or HF hub for checkpoint uploads, not both.");
        }

        let checkpoint_dir = match &self.checkpoint_dir {
            Some(dir) => dir,
            None => {
                if self.hub_repo.is_some() || self.gcs_bucket.is_some() {
                    bail!(
                        "--hub-repo or --gcs-bucket was set, but no --checkpoint-dir was passed!"
                    );
                }
                return Ok(None);
            }
        };

        let upload_info = self.build_upload_info(&hub_read_token)?;

        if upload_info.is_some() && self.keep_steps == 0 {
            bail!(
                "keep_steps must be >= 1 for checkpoint uploads (got {})",
                self.keep_steps
            );
        }

        Ok(Some(CheckpointConfig {
            checkpoint_dir: checkpoint_dir.clone(),
            upload_info,
            delete_old_steps: self.delete_old_steps,
            keep_steps: self.keep_steps,
        }))
    }

    fn build_upload_info(&self, hub_token: &Option<String>) -> Result<Option<UploadInfo>> {
        if let Some(repo) = &self.hub_repo {
            return self.build_hub_upload_info(repo, hub_token);
        }

        if let Some(bucket) = &self.gcs_bucket {
            return self.build_gcs_upload_info(bucket);
        }

        Ok(None)
    }

    fn build_hub_upload_info(
        &self,
        repo: &str,
        token: &Option<String>,
    ) -> Result<Option<UploadInfo>> {
        let token = token.as_ref().ok_or_else(|| {
            anyhow::anyhow!("hub-repo and checkpoint-dir set, but no HF_TOKEN env variable.")
        })?;

        Ok(Some(UploadInfo::Hub(HubUploadInfo {
            hub_repo: repo.to_string(),
            hub_token: token.to_string(),
        })))
    }

    fn build_gcs_upload_info(&self, bucket: &str) -> Result<Option<UploadInfo>> {
        Ok(Some(UploadInfo::Gcs(GcsUploadInfo {
            gcs_bucket: bucket.to_string(),
            gcs_prefix: self.gcs_prefix.clone(),
        })))
    }

    #[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
    pub fn eval_tasks(&self) -> Result<Vec<webtrain_eval::Task>> {
        let eval_tasks = match &self.eval_tasks {
            Some(eval_tasks) => Self::eval_tasks_from_args(eval_tasks, self.eval_seed)?,
            None => Vec::new(),
        };
        Ok(eval_tasks)
    }

    #[cfg(any(feature = "legacy-hf", feature = "legacy-iroh"))]
    pub fn eval_tasks_from_args(
        eval_tasks: &str,
        eval_seed: u64,
    ) -> Result<Vec<webtrain_eval::Task>> {
        let result: Result<Vec<webtrain_eval::Task>> = eval_tasks
            .split(",")
            .map(|eval_task| {
                let fewshot = match eval_task {
                    "mmlu_pro" => 5,
                    _ => 0,
                };
                tasktype_from_name(eval_task)
                    .map(|task_type| webtrain_eval::Task::new(task_type, fewshot, eval_seed))
            })
            .collect();
        result
    }
}

#[cfg(feature = "legacy-hf")]
pub fn prepare_environment() {
    webtrain_modeling::set_suggested_env_vars();

    #[cfg(target_os = "windows")]
    {
        // this is a gigantic hack to cover that called sdpa prints out
        // "Torch was not compiled with flash attention." via TORCH_WARN
        // on Windows, which screws with the TUI.
        // it's done once (really TORCH_WARN_ONCE), so elicit that behavior
        // before starting anything else
        use tch::Tensor;
        let device = tch::Device::Cuda(0);
        let _ = Tensor::scaled_dot_product_attention::<Tensor>(
            &Tensor::from_slice2(&[[0.]]).to(device),
            &Tensor::from_slice2(&[[0.]]).to(device),
            &Tensor::from_slice2(&[[0.]]).to(device),
            None,
            0.0,
            false,
            None,
        );
    }
}

fn parse_duration_from_seconds(s: &str) -> Result<Duration, String> {
    s.parse::<f64>()
        .map_err(|e| format!("Invalid number: {e}"))
        .and_then(|secs| {
            if secs < 0.0 {
                Err("Duration cannot be negative".to_string())
            } else {
                Ok(Duration::from_secs_f64(secs))
            }
        })
}
