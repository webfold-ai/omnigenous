use crate::commands::Command;
use async_trait::async_trait;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use peregrine_coordinator::{
    get_data_index_for_step,
    model::{Checkpoint, Model},
    CoordinatorConfig, CoordinatorProgress,
};
use peregrine_core::cli::Args;
use peregrine_solana_treasurer::logic::RunUpdateParams;
use serde::{Deserialize, Serialize};

use crate::cli_support::{parse_optional, parse_required, FromArgs};
use crate::{instructions, SolanaBackend};

#[derive(Debug, Clone)]
pub struct CommandUpdateConfig {
    pub run_id: String,
    pub treasurer_index: Option<u64>,

    pub config_path: Option<PathBuf>,
    pub restart_from_step: Option<u32>,
    pub switch_to_hub: bool,

    // metadata
    pub name: Option<String>,
    pub description: Option<String>,
    pub num_parameters: Option<u64>,
    pub vocab_size: Option<u64>,
    // end metadata
    pub client_version: Option<String>,
}

impl FromArgs for CommandUpdateConfig {
    fn from_args(args: &Args) -> Result<Self> {
        Ok(Self {
            run_id: parse_required(args, "run-id", "RUN_ID")?,
            treasurer_index: parse_optional(args, "treasurer-index", "TREASURER_INDEX")?,

            config_path: parse_optional(args, "config-path", "CONFIG_PATH")?,
            restart_from_step: parse_optional(args, "restart-from-step", "RESTART_FROM_STEP")?,
            // bool + `env` on the original `#[clap(long, env)]`: the flag's presence sets it,
            // otherwise fall back to the (FromStr<bool>-parsed) env var.
            switch_to_hub: args.flag("switch-to-hub")
                || std::env::var("SWITCH_TO_HUB")
                    .ok()
                    .and_then(|v| v.parse::<bool>().ok())
                    .unwrap_or(false),

            // metadata -- no `env` on any of these in the original `#[clap(long)]`.
            name: args.value("name").map(String::from),
            description: args.value("description").map(String::from),
            num_parameters: args
                .value("num-parameters")
                .map(|v| v.parse::<u64>())
                .transpose()
                .map_err(|e| anyhow::anyhow!("--num-parameters: {e}"))?,
            vocab_size: args
                .value("vocab-size")
                .map(|v| v.parse::<u64>())
                .transpose()
                .map_err(|e| anyhow::anyhow!("--vocab-size: {e}"))?,
            // end metadata
            client_version: parse_optional(args, "client-version", "CLIENT_VERSION")?,
        })
    }
}

#[async_trait]
impl Command for CommandUpdateConfig {
    async fn execute(self, backend: SolanaBackend) -> Result<()> {
        let Self {
            run_id,
            treasurer_index,
            config_path,
            restart_from_step,
            switch_to_hub,
            name,
            description,
            num_parameters,
            vocab_size,
            client_version,
        } = self;

        let main_authority = backend.get_payer();

        let coordinator_instance = peregrine_solana_coordinator::find_coordinator_instance(&run_id);
        let coordinator_instance_state = backend
            .get_coordinator_instance(&coordinator_instance)
            .await?;
        let coordinator_account = coordinator_instance_state.coordinator_account;
        let mut coordinator_account_state = backend
            .get_coordinator_account(&coordinator_account)
            .await?;

        let (config, mut model) = match config_path {
            Some(config_path) => {
                #[derive(Serialize, Deserialize)]
                struct State {
                    pub config: CoordinatorConfig,
                    pub model: Model,
                }
                let state: State = toml::from_str(std::str::from_utf8(
                    &std::fs::read(&config_path).with_context(|| {
                        format!("failed to read config toml file {config_path:?}")
                    })?,
                )?)
                .with_context(|| format!("failed to parse config toml file {config_path:?}"))?;

                (Some(state.config), Some(state.model))
            }
            None => (None, None),
        };

        model = if switch_to_hub {
            let Model::LLM(mut llm) =
                model.unwrap_or(coordinator_account_state.state.coordinator.model);
            match llm.checkpoint {
                Checkpoint::P2P(hub_repo) | Checkpoint::Dummy(hub_repo) => {
                    llm.checkpoint = Checkpoint::Hub(hub_repo)
                }
                _ => {}
            }
            Some(Model::LLM(llm))
        } else {
            model
        };

        let metadata = {
            let mut metadata = coordinator_account_state.state.metadata;
            if let Some(name) = name {
                metadata.name = name
                    .as_str()
                    .try_into()
                    .context("run metadata: name failed to convert to FixedString")?;
            }
            if let Some(description) = description {
                metadata.description = description
                    .as_str()
                    .try_into()
                    .context("run metadata: description failed to convert to FixedString")?;
            }
            if let Some(num_parameters) = num_parameters {
                metadata.num_parameters = num_parameters;
            }
            if let Some(vocab_size) = vocab_size {
                metadata.vocab_size = vocab_size;
            }
            // only include if it's different
            (metadata != coordinator_account_state.state.metadata).then_some(metadata)
        };

        // update locally to ensure that logic operating on it (e.g. get_data_index_for_step) can read from the new data, not the existing one
        if let Some(config) = config {
            coordinator_account_state.state.coordinator.config = config;
        }

        if let Some(model) = model {
            coordinator_account_state.state.coordinator.model = model;
        }

        let progress = restart_from_step.map(|step| CoordinatorProgress {
            epoch: coordinator_account_state.state.coordinator.progress.epoch,
            step,
            epoch_start_data_index: get_data_index_for_step(
                &coordinator_account_state.state.coordinator,
                step,
            ),
        });

        let coordinator_update =
            metadata.is_some() || config.is_some() || model.is_some() || progress.is_some();
        if !coordinator_update && client_version.is_none() {
            bail!("this invocation would not update anything, bailing.")
        }

        let instructions = if let Some(treasurer_index) = backend
            .resolve_treasurer_index(&run_id, treasurer_index)
            .await?
        {
            vec![instructions::treasurer_run_update(
                &run_id,
                treasurer_index,
                &coordinator_account,
                &main_authority,
                RunUpdateParams {
                    metadata,
                    config,
                    model,
                    progress,
                    epoch_earning_rate_total_shared: None,
                    epoch_slashing_rate_per_client: None,
                    paused: None,
                    client_version: client_version.clone(),
                },
            )]
        } else {
            let mut instructions = Vec::new();

            if coordinator_update {
                instructions.push(instructions::coordinator_update(
                    &run_id,
                    &coordinator_account,
                    &main_authority,
                    metadata,
                    config,
                    model,
                    progress,
                ));
            }

            if let Some(client_version) = client_version.clone() {
                instructions.push(instructions::coordinator_update_client_version(
                    &run_id,
                    &coordinator_account,
                    &main_authority,
                    &client_version,
                ));
            }

            instructions
        };
        let signature = backend
            .send_and_retry("Update config", &instructions, &[])
            .await?;
        println!("Updated config of {run_id} with transaction {signature}");

        println!(" - Metadata: {metadata:#?}");
        println!(" - Config: {config:#?}");
        println!(" - Model: {model:#?}");
        println!(" - Progress: {progress:#?}");
        println!(" - Client version: {client_version:#?}");

        println!("\n===== Logs =====");
        for log in backend.get_logs(&signature).await? {
            println!("{log}");
        }

        Ok(())
    }
}
