use anyhow::{anyhow, Error, Result};
use peregrine_data_provider::download_model_repo_sync;
use peregrine_modeling::{
    auto_model_for_causal_lm_from_pretrained, auto_tokenizer, AttentionImplementation, CausalLM,
    CommunicatorId, Devices, LogitsProcessor, Sampling, TokenOutputStream,
};
use std::{
    io::Write,
    path::PathBuf,
    sync::{Arc, Barrier},
};
use tch::{Kind, Tensor};
use tokenizers::Tokenizer;

const DEFAULT_PROMPT: &str = r"
EDWARD:
I wonder how our princely father 'scaped,
Or whether he be 'scaped away or no
From Clifford's and Northumberland's pursuit:
Had he been ta'en, we should have heard the news;
Had he been slain, we should have heard the news;
Or had he 'scaped, methinks we should have heard
The happy tidings of his good escape.
How fares my brother? why is he so sad?

RICHARD:
I cannot joy, until I be resolved
Where our right valiant father is become.
I saw him in the battle range about;
And watch'd him how he singled Clifford forth.
Methought he bore him in the thickest troop
As doth a lion in a herd of neat;
Or as a bear, encompass'd round with dogs,
Who having pinch'd a few and made them cry,
The rest stand all aloof, and bark at him.
So fared our father with his enemies;
So fled his enemies my warlike father:
Methinks, 'tis prize enough to be his son.
See how the morning opes her golden gates,
And takes her farewell of the glorious sun!
How well resembles it the prime of youth,
Trimm'd like a younker prancing to his love!

EDWARD:
Dazzle mine eyes, or do I see three suns?

RICHARD:
Three glorious suns, each one a perfect sun;
Not separated with the racking clouds,
But sever'd in a pale clear-shining sky.
See, see! they join, embrace, and seem to kiss,
As if they vow'd some league inviolable:
Now are they but one lamp, one light, one sun.
In this the heaven figures some event.

EDWARD:
'Tis wondrous strange, the like yet never heard of.
I think it cites us, brother, to the field,
That we, the sons of brave Plantagenet,
Each one already blazing by our meeds,
Should notwithstanding join our lights together
And over-shine the earth as this the world.
Whate'er it bodes, henceforward will I bear
Upon my target three fair-shining suns.
";

#[derive(Clone, Debug)]
enum AttnImpl {
    Eager,
    Sdpa,
    #[cfg(feature = "parallelism")]
    FlashAttention2,
}

impl From<AttnImpl> for AttentionImplementation {
    fn from(val: AttnImpl) -> Self {
        match val {
            AttnImpl::Eager => AttentionImplementation::Eager,
            AttnImpl::Sdpa => AttentionImplementation::Sdpa,
            #[cfg(feature = "parallelism")]
            AttnImpl::FlashAttention2 => AttentionImplementation::FlashAttention2,
        }
    }
}

#[derive(Debug, Clone)]
struct RunArgs {
    model: String,

    revision: Option<String>,

    temperature: f64,

    top_p: Option<f64>,

    top_k: Option<usize>,

    max_tokens: Option<usize>,

    seed: Option<u64>,

    tensor_parallelism: Option<usize>,

    attn_implementation: Option<AttnImpl>,

    /// Device(s) to use: auto, cpu, mps, cuda, cuda:N, cuda:X,Y,Z
    device: Devices,

    #[cfg(feature = "python")]
    python: bool,

    #[cfg(feature = "python")]
    python_arch: String,

    prompt: Option<String>,
}

fn inference(
    repo_files: Vec<PathBuf>,
    tensor_parallelism: Option<(CommunicatorId, usize, usize, Arc<Barrier>)>,
    args: RunArgs,
    seed: u64,
    mut tokens: Vec<i64>,
    tokenizer: Tokenizer,
) -> Result<()> {
    let rank = tensor_parallelism
        .as_ref()
        .map(|(_, rank, _, _)| *rank)
        .unwrap_or(0);
    let device = args.device.device_for_rank(rank).ok_or_else(|| {
        anyhow!(
            "device not available for rank {rank} with devices {}",
            args.device
        )
    })?;

    #[cfg(feature = "python")]
    let python = args.python;
    #[cfg(not(feature = "python"))]
    let python = false;
    let model: Box<dyn CausalLM> = if python {
        #[cfg(feature = "python")]
        {
            let tp = args.tensor_parallelism.unwrap_or(1);

            peregrine_python_extension_impl::init_embedded_python()?;

            let attn_implementation = args
                .attn_implementation
                .map(|x| x.into())
                .unwrap_or_default();
            let source = peregrine_modeling::PretrainedSource::RepoFiles(repo_files);
            if tp == 1 {
                Box::new(peregrine_modeling::PythonCausalLM::new(
                    &args.python_arch,
                    &source,
                    device,
                    attn_implementation,
                    None,
                    None,
                )?) as Box<dyn CausalLM>
            } else {
                tracing::info!("Faking TP with FSDP");
                Box::new(peregrine_modeling::PythonDistributedCausalLM::new(
                    args.python_arch,
                    source,
                    device,
                    attn_implementation,
                    peregrine_modeling::ParallelismConfig { dp: tp, tp: 1 },
                    None,
                    None,
                    Some(args.device.size() as i64),
                )?) as Box<dyn CausalLM>
            }
        }
        #[cfg(not(feature = "python"))]
        unreachable!();
    } else {
        auto_model_for_causal_lm_from_pretrained(
            repo_files,
            Some(Kind::BFloat16),
            args.attn_implementation.map(|x| x.into()),
            tensor_parallelism.as_ref().map(|_| device),
            tensor_parallelism
                .as_ref()
                .map(|(id, rank, size, _)| (id.clone(), *rank, *size)),
            None,
        )?
    };

    let eos_token_ids = model.eos_token_ids();

    let mut logits_processor = {
        let temperature = args.temperature;
        let sampling = if temperature <= 0. {
            Sampling::ArgMax
        } else {
            match (args.top_k, args.top_p) {
                (None, None) => Sampling::All { temperature },
                (Some(k), None) => Sampling::TopK { k, temperature },
                (None, Some(p)) => Sampling::TopP { p, temperature },
                (Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature },
            }
        };
        LogitsProcessor::from_sampling(seed, sampling)
    };
    let mut tokenizer = TokenOutputStream::new(tokenizer);
    let mut token_generated = 0;
    loop {
        if let Some(max_tokens) = args.max_tokens {
            if max_tokens >= token_generated {
                break;
            }
        }
        let input = Tensor::from_slice(&tokens).to(device).unsqueeze(0);
        if let Some((_, _, _, barrier)) = tensor_parallelism.as_ref() {
            barrier.wait();
        }
        let (logits, _) = model.forward(&input, None, None, None, Some(1), None);
        if let Some((_, _, _, barrier)) = tensor_parallelism.as_ref() {
            barrier.wait();
        }
        let logits = logits.unwrap().squeeze();
        let next_token = logits_processor.sample(&logits)?;
        token_generated += 1;
        tokens.push(next_token as i64);

        if let Some(eos_token_ids) = &eos_token_ids {
            if eos_token_ids.contains(next_token as i64) {
                if rank == 0 {
                    println!(
                        "{}",
                        tokenizer.tokenizer().decode(&[next_token], false).unwrap()
                    );
                }
                break;
            };
        }

        if let Some(t) = tokenizer.next_token(next_token)? {
            if rank == 0 {
                print!("{t}");
                std::io::stdout().flush()?;
            }
        }
    }
    model.shutdown();
    Ok(())
}

fn main() -> Result<()> {
    peregrine_modeling::set_suggested_env_vars();

    let _no_grad = tch::no_grad_guard();
    let raw = peregrine_core::cli::Args::parse(std::env::args().skip(1));

    let args = RunArgs {
        model: raw
            .value_or("model", "NousResearch/Llama-2-7b-hf")
            .to_string(),
        revision: raw.value("revision").map(str::to_string),
        temperature: raw.value_or("temperature", "0.6").parse()?,
        top_p: raw.value("top-p").map(|v| v.parse()).transpose()?,
        top_k: raw.value("top-k").map(|v| v.parse()).transpose()?,
        max_tokens: raw.value("max-tokens").map(|v| v.parse()).transpose()?,
        seed: raw.value("seed").map(|v| v.parse()).transpose()?,
        tensor_parallelism: raw
            .value("tensor-parallelism")
            .map(|v| v.parse())
            .transpose()?,
        attn_implementation: raw
            .value("attn-implementation")
            .map(|v| match v {
                "eager" => Ok(AttnImpl::Eager),
                "sdpa" => Ok(AttnImpl::Sdpa),
                #[cfg(feature = "parallelism")]
                "flash-attention2" => Ok(AttnImpl::FlashAttention2),
                other => Err(anyhow!("invalid --attn-implementation: {other}")),
            })
            .transpose()?,
        device: raw.value_or("device", "auto").parse()?,
        #[cfg(feature = "python")]
        python: raw.flag("python"),
        #[cfg(feature = "python")]
        python_arch: raw.value_or("python-arch", "HfAuto").to_string(),
        prompt: raw.positionals().first().cloned(),
    };
    let repo_files = if std::fs::exists(args.model.clone()).unwrap_or_default() {
        std::fs::read_dir(args.model.clone())
            .unwrap()
            .map(|x| x.unwrap().path())
            .collect::<Vec<_>>()
    } else {
        download_model_repo_sync(
            &args.model.clone(),
            args.revision.clone(),
            None,
            std::env::var("HF_TOKEN").ok(),
            true,
        )?
    };
    let tokenizer = auto_tokenizer(&repo_files)?;

    let prompt = args.prompt.as_ref().map_or(DEFAULT_PROMPT, |p| p.as_str());
    let tokens = tokenizer
        .encode(prompt, true)
        .map_err(Error::msg)?
        .get_ids()
        .iter()
        .map(|x| *x as i64)
        .collect::<Vec<_>>();
    let seed = args.seed.unwrap_or(rand::random());
    match args.tensor_parallelism {
        Some(0) | Some(1) | None => inference(repo_files, None, args, seed, tokens, tokenizer)?,
        Some(world_size) => {
            #[cfg(feature = "python")]
            {
                if args.python {
                    tracing::info!("Faking TP with FSDP");
                    inference(repo_files, None, args, seed, tokens, tokenizer)?;
                    return Ok(());
                }
            }

            let id: CommunicatorId = {
                #[cfg(feature = "parallelism")]
                {
                    tch::CStore::new().into()
                }

                #[cfg(not(feature = "parallelism"))]
                {
                    CommunicatorId::none()
                }
            };

            let barrier = Arc::new(Barrier::new(world_size));
            let threads = (0..world_size)
                .map(|rank| {
                    let repo_files = repo_files.clone();
                    let args = args.clone();
                    let tokens = tokens.clone();
                    let tokenizer = tokenizer.clone();
                    let id = id.clone();
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        inference(
                            repo_files,
                            Some((id, rank, world_size, barrier)),
                            args,
                            seed,
                            tokens,
                            tokenizer,
                        )
                    })
                })
                .collect::<Vec<_>>();
            for thread in threads {
                thread.join().unwrap()?;
            }
        }
    }
    Ok(())
}
