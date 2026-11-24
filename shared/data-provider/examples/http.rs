use anyhow::{Context, Result};
use peregrine_core::{BatchId, Shuffle, TokenSize};
use peregrine_data_provider::{
    TokenizedDataProvider, WeightedDataProvider, WeightedHttpProvidersConfig,
    http::{FileURLs, HttpDataProvider},
};
use std::path::PathBuf;
use tokenizers::Tokenizer;

struct Cli {
    /// Sequence length
    sequence_length: u32,

    /// Token size in bytes
    token_size: usize,

    /// Batch IDs to retrieve (comma-separated)
    batch_ids: Vec<u64>,

    /// Optional tokenizer path for decoding output
    tokenizer: Option<PathBuf>,

    /// Where to pull samples from
    command: Commands,
}

enum Commands {
    /// A URL template
    Template {
        /// URL template with {} placeholder (e.g., "http://example.com/{}.ds")
        template: String,
        /// Start index
        start: u32,
        /// End index
        end: u32,
        // number of zeros to left-pad to
        left_pad_zeros: u8,
    },
    /// A fixed list of URLs
    Urls {
        /// List of data URLs, in order (e.g., "http://example.com/1.ds", "http://example.com/2.ds")
        urls: Vec<String>,
    },
    /// A public GCP bucket
    Gcp {
        /// The name of the GCP bucket
        bucket_name: String,
        /// An optional directory to filter by
        directory: Option<String>,
    },
    /// Use a weighted HTTP configuration from JSON
    WeightedConfig {
        /// Path or URL to WeightedHttpProvidersConfig JSON file
        config: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let raw = peregrine_core::cli::Args::parse(std::env::args().skip(1));

    let sequence_length: u32 = raw.value_or("sequence-length", "2048").parse()?;
    let token_size: usize = raw.value_or("token-size", "2").parse()?;
    let batch_ids: Vec<u64> = raw
        .value("batch-ids")
        .map(|s| {
            s.split(',')
                .map(|x| x.parse::<u64>().map_err(anyhow::Error::from))
                .collect::<Result<Vec<u64>>>()
        })
        .transpose()?
        .unwrap_or_default();
    let tokenizer: Option<PathBuf> = raw.value("tokenizer").map(PathBuf::from);

    let positionals = raw.positionals();
    let command = match raw.subcommand() {
        Some("template") => {
            let template = positionals
                .get(1)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("a URL template is required"))?;
            let start: u32 = raw.value_or("start", "0").parse()?;
            let end: u32 = raw
                .value("end")
                .ok_or_else(|| anyhow::anyhow!("--end is required"))?
                .parse()?;
            let left_pad_zeros: u8 = raw.value_or("left-pad-zeros", "0").parse()?;
            Commands::Template {
                template,
                start,
                end,
                left_pad_zeros,
            }
        }
        Some("urls") => Commands::Urls {
            urls: positionals[1..].to_vec(),
        },
        Some("gcp") => Commands::Gcp {
            bucket_name: positionals
                .get(1)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("a bucket_name is required"))?,
            directory: positionals.get(2).cloned(),
        },
        Some("weighted-config") => Commands::WeightedConfig {
            config: positionals
                .get(1)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("a config path is required"))?,
        },
        _ => anyhow::bail!(
            "a subcommand is required: template, urls, gcp, weighted-config"
        ),
    };

    let cli = Cli {
        sequence_length,
        token_size,
        batch_ids,
        tokenizer,
        command,
    };

    let token_size: TokenSize = cli.token_size.try_into()?;

    let batch_ids: Vec<BatchId> = cli
        .batch_ids
        .into_iter()
        .map(|x| BatchId((x, x).into()))
        .collect();
    if batch_ids.is_empty() {
        anyhow::bail!("At least one batch ID must be specified");
    }

    enum ProviderType {
        Single(HttpDataProvider),
        Weighted(WeightedDataProvider<HttpDataProvider>),
    }

    let mut provider = match cli.command {
        Commands::Template {
            template,
            start,
            left_pad_zeros,
            end,
        } => {
            let urls =
                FileURLs::from_template(&template, start, left_pad_zeros, end - start).await?;
            ProviderType::Single(HttpDataProvider::new(
                urls,
                token_size,
                cli.sequence_length,
                Shuffle::DontShuffle,
            )?)
        }
        Commands::Urls { urls } => {
            if urls.is_empty() {
                anyhow::bail!("at least one URL must be passed");
            }
            let urls = FileURLs::from_list(&urls).await?;
            ProviderType::Single(HttpDataProvider::new(
                urls,
                token_size,
                cli.sequence_length,
                Shuffle::DontShuffle,
            )?)
        }
        Commands::Gcp {
            bucket_name,
            directory,
        } => {
            let urls = FileURLs::from_gcp_bucket(&bucket_name, directory).await?;
            ProviderType::Single(HttpDataProvider::new(
                urls,
                token_size,
                cli.sequence_length,
                Shuffle::DontShuffle,
            )?)
        }
        Commands::WeightedConfig { config } => {
            let weighted_provider =
                if config.starts_with("http://") || config.starts_with("https://") {
                    WeightedDataProvider::from_config_url(&config, cli.sequence_length).await?
                } else {
                    // Load from file
                    let config_content = std::fs::read_to_string(&config)
                        .with_context(|| format!("Failed to read config file: {}", config))?;
                    let config: WeightedHttpProvidersConfig = serde_json::from_str(&config_content)
                        .with_context(|| format!("Failed to parse config JSON: {}", config))?;
                    WeightedDataProvider::from_config(config, cli.sequence_length).await?
                };
            ProviderType::Weighted(weighted_provider)
        }
    };

    let tokenizer = cli.tokenizer.map(|tokenizer_path: PathBuf| {
        Tokenizer::from_file(tokenizer_path).expect("tokenizer exists")
    });
    for batch in batch_ids {
        let samples = match &mut provider {
            ProviderType::Single(p) => p.get_samples(batch).await?,
            ProviderType::Weighted(p) => p.get_samples(batch).await?,
        };

        // Output handling
        if let Some(tokenizer) = &tokenizer {
            for (i, sample) in samples.iter().enumerate() {
                println!("=== Batch {} Sample {} ===", batch.0.start, i);
                let decoded = tokenizer
                    .decode(
                        &sample
                            .input_ids
                            .iter()
                            .map(|&x| x as u32)
                            .collect::<Vec<_>>(),
                        false,
                    )
                    .expect("tokenizer decode worked");
                println!("{decoded}");
                println!();
            }
        } else {
            for (i, sample) in samples.iter().enumerate() {
                println!("=== Batch {} Sample {} ===", batch.0.start, i);
                println!("{sample:?}");
                println!();
            }
        }
    }

    Ok(())
}
