//! `bonsai25_gdn_quality` — THE QUALITY ROW of the chunked GDN form (Orca item 748).
//!
//! Runs the five scored prompts and the 2K fixture through the per-token rule and the chunked
//! form on the official Bonsai artifact, like-for-like on one split: the same chain stages feed
//! both arms, so only the recurrence's carrier differs. The arms are the GDN tail's
//! (`SERVEFOLD_BONSAI_GDN_CHUNKED`, captured at load): `3` the host per-token rule
//! (`delta_head_step_ref`), `2` the host composed WY/UT chunk (`delta_head_chunk`), `1` the
//! DEVICE chunk kernel (`delta_chunk_module`, the default), `0` the device per-token rule.
//!
//! Per prompt it prints the teacher-forced prompt log-likelihood (bits/token and perplexity)
//! under each arm, the relative perplexity change, the argmax flips per logits row against the
//! per-token arm, the chain's own chunking flips (the sequential step against the chunked
//! prefill, the dial off), and the greedy continuation of each arm.
//!
//! ```sh
//! SERVEFOLD_BONSAI_GDN_CHUNKED=1 bonsai25_gdn_quality <model.gguf> [--chunk 64] [--n-gen 8]
//! ```

use std::io::Write;

use nous::gpu::Gpu;
use peregrine::serve::bonsai::gpu::DeviceChain;
use peregrine::serve::bonsai::stored::AsStoredModel;
use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::gguf::Gguf;
use peregrine::serve::zaya::template::scored_prompts;

fn note(s: &str) {
    let mut o = std::io::stderr().lock();
    let _ = writeln!(o, "# {s}");
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// The item 709 2K fixture's filler (the bench's own string, one sentence repeated).
const FILLER: &str = "The quick brown fox jumps over the lazy dog while the quiet river winds \
through the valley and the old stone bridge carries the morning traffic into town. ";

/// The chat prompt, thinking OFF, the Qwen3 family shape the checkpoint's template uses.
fn chat(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n")
}

/// One continuation step with a panic caught: the host attention read on this chain can panic
/// on a head geometry, and a continuation is a record row, not the measurement.
fn try_step(ch: &mut DeviceChain, t: usize, pos: usize) -> Result<Vec<f32>, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ch.step(t, pos)))
        .map_err(|_| String::from("the continuation step panicked"))?
}

fn row_argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|e| e.0)
        .unwrap_or(0)
}

/// `−log₂ P(tok | logits)` under the softmax.
fn row_bits(logits: &[f32], tok: usize) -> f64 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (f64::from(l) - mx).exp()).sum();
    -((f64::from(logits[tok]) - mx).exp() / z).log2()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().cloned() else {
        note("usage: bonsai25_gdn_quality <model.gguf> [--chunk N] [--n-gen N]");
        std::process::exit(64);
    };
    let width: usize = flag(&args, "--chunk")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let n_gen: usize = flag(&args, "--n-gen")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let gpu = Gpu::new().unwrap_or_else(|e| {
        note(&format!("no Vulkan compute device: {e}"));
        std::process::exit(70);
    });
    note(&format!("device {}", gpu.device_name()));
    let g = Gguf::open(&path).unwrap_or_else(|e| {
        note(&format!("open {path}: {e}"));
        std::process::exit(66);
    });
    let b = AsStoredModel::load(&path).unwrap_or_else(|e| {
        note(&e);
        std::process::exit(65);
    });
    let mut ch = DeviceChain::load(b, &g, gpu).unwrap_or_else(|e| {
        note(&e);
        std::process::exit(65);
    });
    if let Some(n) = flag(&args, "--layers").and_then(|v| v.parse().ok()) {
        ch.limit = Some(n);
    }
    let tok = tokenizer_for(&path);
    let scored = scored_prompts();
    let mut prompts: Vec<(String, Vec<usize>)> = scored
        .iter()
        .map(|s| (s.name.to_string(), tok.encode(&chat(&s.user))))
        .collect();
    // the 2K fixture, built as the bench builds it
    let question = scored[0].user.clone();
    let mut filler = String::new();
    let prompt2k = loop {
        let p = chat(&format!("{filler}{question}"));
        if tok.encode(&p).len() >= 2048 || filler.len() > 4_000_000 {
            break p;
        }
        filler.push_str(FILLER);
    };
    prompts.push((String::from("ctx2048"), tok.encode(&prompt2k)));

    for (name, ids) in prompts {
        let n = ids.len();
        // 1. the chain's own per-token arm: the sequential device steps (the reference rule)
        ch.set_gdn_dial(0);
        ch.reset();
        let mut rows_dev = Vec::with_capacity(n);
        for (p, &t) in ids.iter().enumerate() {
            match ch.step(t, p) {
                Ok(l) => rows_dev.push(l),
                Err(e) => {
                    println!("QUALITY {name}: the device per-token step {p} FAILED: {e}");
                    break;
                }
            }
        }
        // 2. the chain's existing chunked prefill (the dial off): the flips it already carries
        ch.reset();
        let rows_chunk_dev = ch
            .prefill_prompt(&ids, 0, width, true)
            .unwrap_or_else(|e| panic!("{name}: the device chunked prefill: {e}"));
        // 3. the host chunk (the device chunk's identity oracle) and its continuation
        let run = |ch: &mut DeviceChain, dial: u8| -> Result<(Vec<Vec<f32>>, Vec<usize>), String> {
            ch.reset();
            ch.set_gdn_dial(dial);
            let rows = ch.prefill_prompt(&ids, 0, width, true)?;
            let mut logits = rows.last().cloned().unwrap_or_default();
            let mut cont = Vec::new();
            for pos in n..n + n_gen {
                let t = row_argmax(&logits);
                cont.push(t);
                logits = try_step(ch, t, pos).map_err(|e| format!("the continuation: {e}"))?;
            }
            Ok((rows, cont))
        };
        let arm = |ch: &mut DeviceChain, dial: u8| -> (Vec<Vec<f32>>, Vec<usize>) {
            match run(ch, dial) {
                Ok(x) => x,
                Err(e) => {
                    println!("QUALITY {name}: the GDN arm {dial} FAILED: {e}");
                    (Vec::new(), Vec::new())
                }
            }
        };
        let (rows_ch, cont_ch) = arm(&mut ch, 2);
        // 4. the host per-token arm, best effort (the Q32.32 carrier's bound is the report)
        let (rows_pt_host, _) = arm(&mut ch, 3);
        // the greedy continuation of the device per-token arm: the reference's own next tokens
        ch.set_gdn_dial(0);
        let dev_cont = {
            let mut logits = rows_dev.last().cloned().unwrap_or_default();
            let mut out = Vec::new();
            for pos in n..n + n_gen {
                let t = row_argmax(&logits);
                out.push(t);
                logits = try_step(&mut ch, t, pos).unwrap_or_default();
            }
            out
        };
        let (mut flips, mut dev_flips, mut host_flips, mut n_rows) =
            (0usize, 0usize, 0usize, 0usize);
        for t in 0..n.min(rows_dev.len()).min(rows_ch.len()) {
            n_rows += 1;
            flips += (row_argmax(&rows_dev[t]) != row_argmax(&rows_ch[t])) as usize;
        }
        for t in 0..n.min(rows_dev.len()).min(rows_chunk_dev.len()) {
            dev_flips += (row_argmax(&rows_dev[t]) != row_argmax(&rows_chunk_dev[t])) as usize;
        }
        for t in 0..n.min(rows_pt_host.len()).min(rows_ch.len()) {
            host_flips += (row_argmax(&rows_pt_host[t]) != row_argmax(&rows_ch[t])) as usize;
        }
        let bits = |rows: &[Vec<f32>]| -> (f64, f64, usize) {
            let mut b = 0f64;
            let mut m = 0usize;
            for t in 0..n.saturating_sub(1).min(rows.len()) {
                b += row_bits(&rows[t], ids[t + 1]);
                m += 1;
            }
            (
                b,
                if m > 0 {
                    2f64.powf(b / m as f64)
                } else {
                    f64::NAN
                },
                m,
            )
        };
        let (b_dev, ppl_dev, m_dev) = bits(&rows_dev);
        let (b_ch, ppl_ch, m_ch) = bits(&rows_ch);
        let (b_h, ppl_h, _) = bits(&rows_pt_host);
        let rel = (ppl_ch - ppl_dev) / ppl_dev * 100.0;
        println!(
            "QUALITY {name}: tokens {n} rows {n_rows} | the chain per-token ppl {ppl_dev:.6} \
             bits/token {:.6} ({m_dev}) | host chunked ppl {ppl_ch:.6} bits/token {:.6} ({m_ch}) \
             | rel {rel:+.4} % | argmax flips {flips} (the chain's own chunking flips {dev_flips}; \
             the host per-token arm's flips {host_flips}, its ppl {ppl_h:.6} bits/token {:.6}) \
             | greedy chain per-token {dev_cont:?} chunked {cont_ch:?}",
            b_dev / n_rows.max(1) as f64,
            b_ch / n_rows.max(1) as f64,
            b_h / n_rows.max(1) as f64,
        );
        let _ = std::io::stdout().flush();
    }

    // the device chunk against the host chunk on a short prefix (the identity pin of the rows run,
    // here beside the quality table)
    let ids = tok.encode(&chat(&scored[0].user));
    let short = &ids[..ids.len().min(64)];
    let run_short = |ch: &mut DeviceChain, dial: u8| -> Result<Vec<Vec<f32>>, String> {
        ch.reset();
        ch.set_gdn_dial(dial);
        ch.prefill_prompt(short, 0, width, true)
            .map_err(|e| format!("the prefix arm {dial}: {e}"))
    };
    match (run_short(&mut ch, 2), run_short(&mut ch, 1)) {
        (Ok(a2), Ok(a1)) => {
            let f = (0..a2.len().min(a1.len()))
                .filter(|&t| row_argmax(&a2[t]) != row_argmax(&a1[t]))
                .count();
            println!(
                "QUALITY device-chunk prefix: {} tokens, argmax flips against the host chunk {f}",
                short.len()
            );
        }
        (a2, a1) => println!(
            "QUALITY device-chunk prefix: NOT RUN (the host chunk {:?}, the device chunk {:?})",
            a2.err(),
            a1.err()
        ),
    }
}
