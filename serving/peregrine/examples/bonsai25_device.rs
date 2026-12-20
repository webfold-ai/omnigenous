//! `bonsai25_device` — the as-stored device path's fit test, parity controls and rows.
//!
//! ```text
//! bonsai25_device <model.gguf> [--nll N] [--text FILE] [--bench] [--ctx 256,2048]
//!                            [--repeat N] [--n 128] [--parity-out FILE] [--profile]
//!                            [--vs-cpu N [--limits 1,2,3,4]]
//! ```
//!
//! - **Fit** comes first and is arithmetic: the chart bytes every projection needs (the file's
//!   codes and its own 2-byte f16 scales, 2.125 bpw), the recurrent states and the scratch,
//!   against free VRAM with a 650 MiB margin. Over the line: `FIT-REFUSED`, exit 73, nothing
//!   uploaded.
//! - The per-projection control (the device `[fold → (quantize) → as-stored gemv]` against the
//!   CPU path, the cfg(test) oracle and the kernel's own arithmetic) is a test,
//!   `serve::model::asstored_device_tests::device_parity_on_the_official_file` (`--features
//!   gpu`, `--ignored`) — never a step this bench takes.
//!
//! **The two rates a row prints, stated once.** `prefill_tok_s = prompt_tokens / prefill_s`,
//! `prompt_tokens` the post-template ids the prompt step consumed (BOS included) and
//! `prefill_s` the sum of the prompt steps' durations. `decode_tok_s = (out_tokens − 1) /
//! decode_s`: the first output token is the argmax of the last prompt step's logits — it is the
//! TTFT, not a decoded token — so `out_tokens − 1` decode steps produced tokens 2..n, and
//! `decode_s` is the span from the first token's arrival (`ttft_s`) to the last's. (The same
//! arithmetic as `inter_token_ms_median`: 138.9 ms is 7.2 tok/s.) The runbook's and the PR body's
//! rows print these two fields as the example prints them.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use apeiron::gpu::Gpu;

use peregrine::serve::bonsai::gpu::DeviceChain;
use peregrine::serve::bonsai::stored::AsStoredModel;
use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::gguf::Gguf;
use peregrine::serve::zaya::template::score;
use peregrine::serve::zaya::template::scored_prompts;
use peregrine::serve::zaya::template::visible;

fn note(s: &str) {
    let mut o = std::io::stderr().lock();
    let _ = writeln!(o, "# {s}");
}

fn emit(row: serde_json::Value) {
    println!("{row}");
    let _ = std::io::stdout().flush();
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn vram_used_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn vram_free_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn rss_kib() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| -> u64 {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    (kb("VmRSS:"), kb("VmHWM:"))
}

/// The chat prompt, thinking OFF, the Qwen3 family shape the checkpoint's template uses.
fn render_chat(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

const FILLER: &str = "The quick brown fox jumps over the lazy dog while the quiet river winds \
through the valley and the old stone bridge carries the morning traffic into town. ";

/// The first scored prompt's token ids (the bisect's input).
fn ids0(tok: &peregrine::serve::Tokenizer) -> Vec<usize> {
    tok.encode(&render_chat(&scored_prompts()[0].user))
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|e| e.0)
        .unwrap_or(0)
}

/// The median of `v` (sorted in place; the mean of the two middle values at even length).
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// `−log₂ P(tok | logits)` under the softmax.
fn softmax_log2_p(logits: &[f32], tok: usize) -> f64 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (f64::from(l) - mx).exp()).sum();
    -((f64::from(logits[tok]) - mx).exp() / z).log2()
}

/// The VRAM sampler: `nvidia-smi memory.used` every 250 ms into a shared maximum.
fn spawn_vram_sampler(stop: Arc<AtomicBool>, peak: Arc<AtomicU64>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            if let Some(m) = vram_used_mib() {
                peak.fetch_max(m, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    })
}

struct Row {
    name: String,
    prompt_tokens: usize,
    out_tokens: usize,
    prefill_s: f64,
    ttft_s: f64,
    decode_s: f64,
    inter_ms: Vec<f64>,
    step_ms: Vec<f64>,
    prefill_ms: Vec<f64>,
    wall_s: f64,
    stopped_eos: bool,
    out: Vec<usize>,
    text: String,
    vram_peak_mib: u64,
}

/// One request: a fresh state, the prompt prefilled token by token (the first visible token is
/// the argmax of the last prefill step's logits), then greedy decode to the cap or EOS.
fn run_request(
    chain: &mut DeviceChain,
    tok: &peregrine::serve::Tokenizer,
    ids: &[usize],
    max: usize,
    eos: Option<usize>,
    vram_peak: &AtomicU64,
    chunk: usize,
) -> Result<(Row, Vec<f32>), String> {
    chain.reset();
    vram_peak.store(0, Ordering::Relaxed);
    let t0 = Instant::now();
    let mut prefill_ms = Vec::with_capacity(ids.len());
    let mut logits = Vec::new();
    if chunk > 0 {
        // the chunk graph: projections batched over the PQ2_0 chart, the per-row kernels
        // rebound at their row's byte offset
        let t1 = Instant::now();
        let rows = chain.prefill_prompt(ids, 0, chunk, false)?;
        prefill_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        logits = rows.into_iter().last().unwrap_or_default();
    } else {
        for (p, &t) in ids.iter().enumerate() {
            let t1 = Instant::now();
            logits = chain.step(t, p)?;
            prefill_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
    }
    let ttft = t0.elapsed().as_secs_f64();
    let mut out = vec![argmax(&logits)];
    let mut stamps = vec![ttft];
    let mut step_ms = Vec::new();
    let mut pos = ids.len();
    loop {
        if eos.is_some_and(|e| out.last() == Some(&e)) || out.len() >= max {
            break;
        }
        let t1 = Instant::now();
        logits = chain.step(*out.last().unwrap(), pos)?;
        step_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        pos += 1;
        out.push(argmax(&logits));
        stamps.push(t0.elapsed().as_secs_f64());
    }
    let wall = t0.elapsed().as_secs_f64();
    let decode_s = stamps.last().map(|l| l - ttft).unwrap_or(0.0);
    let inter_ms: Vec<f64> = stamps.windows(2).map(|w| (w[1] - w[0]) * 1e3).collect();
    let stopped_eos = eos.is_some_and(|e| out.last() == Some(&e));
    // the end-of-turn token is a stop, not text
    let text = if stopped_eos && out.len() > 1 {
        tok.decode(&out[..out.len() - 1])
    } else {
        tok.decode(&out)
    };
    let row = Row {
        name: String::new(),
        prompt_tokens: ids.len(),
        out_tokens: out.len(),
        prefill_s: prefill_ms.iter().sum::<f64>() / 1e3,
        ttft_s: ttft,
        decode_s,
        inter_ms,
        step_ms,
        prefill_ms,
        wall_s: wall,
        stopped_eos,
        out: out.clone(),
        text,
        vram_peak_mib: vram_peak.load(Ordering::Relaxed),
    };
    Ok((row, logits))
}

fn row_json(r: &Row, strict: Option<(bool, String)>) -> serde_json::Value {
    let n_out = r.out_tokens;
    let mut gaps = r.inter_ms.clone();
    let med = median(&mut gaps);
    let mx = r.inter_ms.iter().cloned().fold(0f64, f64::max);
    let mut steps = r.step_ms.clone();
    let smed = median(&mut steps);
    let smax = r.step_ms.iter().cloned().fold(0f64, f64::max);
    serde_json::json!({
        "kind": "row", "name": r.name, "kernels": "apeiron Q2 chart gemv + int8 chart, host fwht_fixed fold",
        "prompt_tokens": r.prompt_tokens, "out_tokens": n_out, "max_tokens": 128,
        "prefill_s": (r.prefill_s * 1e3).round() / 1e3,
        "prefill_tok_s": if r.prefill_s > 0.0 { (r.prompt_tokens as f64 / r.prefill_s * 10.0).round() / 10.0 } else { f64::NAN },
        "ttft_s": (r.ttft_s * 1e3).round() / 1e3,
        "decode_s": (r.decode_s * 1e3).round() / 1e3,
        "decode_tok_s": if n_out >= 2 { ((n_out - 1) as f64 / r.decode_s * 10.0).round() / 10.0 } else { f64::NAN },
        "inter_token_ms_median": (med * 10.0).round() / 10.0,
        "inter_token_ms_max": (mx * 10.0).round() / 10.0,
        "decode_step_ms_median": (smed * 10.0).round() / 10.0,
        "decode_step_ms_max": (smax * 10.0).round() / 10.0,
        "prefill_step_ms_median": (median(&mut r.prefill_ms.clone()) * 10.0).round() / 10.0,
        "stopped_eos": r.stopped_eos,
        "strict_pass": strict.as_ref().map(|s| s.0),
        "score": strict.as_ref().map(|s| s.1.clone()),
        "answer_visible": visible(&r.text),
        "out_ids": format!("{:?}", r.out),
        "out_text_full": r.text,
        "vram_peak_mib": r.vram_peak_mib,
        "wall_s": (r.wall_s * 1e3).round() / 1e3,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().cloned() else {
        note("usage: bonsai25_device <model.gguf> [--nll N] [--text FILE] [--bench] [--ctx 256,2048] [--repeat N] [--n 128] [--parity-out FILE] [--profile]");
        std::process::exit(64);
    };
    let nll_n = flag(&args, "--nll").and_then(|v| v.parse::<usize>().ok());
    let bench = has(&args, "--bench");
    let profile = has(&args, "--profile");
    let parity_out = flag(&args, "--parity-out");
    let repeat: usize = flag(&args, "--repeat")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let n_gen: usize = flag(&args, "--n")
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    // the chunked prefill width (0 = the per-token prefill, the dial's own default)
    let chunk: usize = flag(&args, "--chunk")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let ctx_targets: Vec<usize> = flag(&args, "--ctx")
        .or_else(|| Some("256,2048".into()))
        .map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect())
        .unwrap_or_default();
    let text_file =
        flag(&args, "--text").unwrap_or_else(|| "examples/data/bonsai25-nll.txt".into());
    let t0all = Instant::now();

    // ── fit: arithmetic before anything is uploaded ───────────────────────────────
    let g = Gguf::open(&path).unwrap_or_else(|e| {
        note(&format!("open {path}: {e}"));
        std::process::exit(66);
    });
    let mut chart_bytes = 0u64;
    let mut n_proj = 0usize;
    for t in &g.tensors {
        if t.ggml_type == peregrine::serve::gguf::GGML_TYPE_PQ2_0 && t.name != "token_embd.weight" {
            let n = t.n_elements();
            // apeiron's PQ2_0 chart: 2 bits of codes + one f16 d per 128-weight group, two
            // rows per word (the row count is per tensor; n/128/2 words is its lower bound)
            chart_bytes += n / 4 + (n / 128).div_ceil(2) * 4;
            n_proj += 1;
        }
    }
    let free = vram_free_mib().unwrap_or(0);
    let margin = 650u64;
    let need_mib = chart_bytes / 1_048_576 + 64 /* states + scratch, well under */;
    emit(serde_json::json!({
        "kind": "fit", "projections": n_proj, "chart_mib": chart_bytes / 1_048_576,
        "need_mib": need_mib, "vram_free_mib": free, "margin_mib": margin,
        "decision": if need_mib + margin > free { "FIT-REFUSED" } else { "fits" },
    }));
    if need_mib + margin > free {
        note("FIT-REFUSED: nothing uploaded");
        std::process::exit(73);
    }

    let gpu = Gpu::new().unwrap_or_else(|e| {
        note(&format!("no Vulkan compute device: {e}"));
        std::process::exit(70);
    });
    note(&format!("device {}", gpu.device_name()));
    let t0 = Instant::now();
    let b = AsStoredModel::load(&path).unwrap_or_else(|e| {
        note(&e);
        std::process::exit(65);
    });
    note("kernels: apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_module (per-128 scale group, int8 chart) + apeiron::gpu::nn::quantize_vec; fold: apeiron::engine::fwht_fixed on the host");
    let mut chain = DeviceChain::load(b, &g, gpu).unwrap_or_else(|e| {
        note(&e);
        std::process::exit(65);
    });
    let load_s = t0.elapsed().as_secs_f64();
    let (rss, hwm) = rss_kib();
    emit(serde_json::json!({
        "kind": "load", "device_bytes": chain.device_bytes(),
        "device_target_mib": (chain.device_bytes() as f64 / 1048576.0 * 10.0).round() / 10.0,
        "load_s": (load_s * 100.0).round() / 100.0,
        "rss_mib": (rss as f64 / 1024.0 * 10.0).round() / 10.0, "hwm_mib": (hwm as f64 / 1024.0 * 10.0).round() / 10.0,
        "vram_used_mib_after_load": vram_used_mib(), "vram_free_mib_after_load": vram_free_mib(),
    }));

    let tok = tokenizer_for(&path);
    let eos = tok.eos_id();

    // ── the device model's own bits/token, teacher-forced ────────────────────────
    if let Some(n) = nll_n {
        let text = std::fs::read_to_string(&text_file)
            .unwrap_or_else(|e| panic!("--text {text_file}: {e}"));
        let ids = tok.encode(&text);
        let n = n.min(ids.len().saturating_sub(1));
        chain.reset();
        let mut bits = 0f64;
        let mut step_ms = Vec::new();
        let mut agrees = 0usize;
        let mut prev: Option<usize> = None;
        for i in 0..n {
            let t1 = Instant::now();
            let d = chain.step(ids[i], i).unwrap_or_else(|e| {
                note(&e);
                std::process::exit(65);
            });
            step_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            bits -= softmax_log2_p(&d, ids[i + 1]);
            if let Some(p) = prev {
                agrees += (p == ids[i]) as usize;
            }
            prev = Some(argmax(&d));
        }
        emit(serde_json::json!({
            "kind": "nll", "text_file": text_file, "tokens": n,
            "bits_per_token": (bits / n as f64 * 1e4).round() / 1e4,
            "ppl": (2f64.powf(bits / n as f64) * 100.0).round() / 100.0,
            "teacher_forced_argmax_agree": agrees, "argmax_of": n.saturating_sub(1),
            "step_ms_median": (median(&mut step_ms) * 10.0).round() / 10.0,
            "submits_per_step": chain.submits_last_step, "dispatches_per_step": chain.dispatches_last_step,
        }));
    }

    // ── the layer bisect against the CPU as-stored forward (the verified path) ──
    if let Some(tokens) = flag(&args, "--vs-cpu").and_then(|v| v.parse::<usize>().ok()) {
        let eng = peregrine::serve::Engine::load(&path, peregrine::serve::Precision::AsStored, 0);
        let ids: Vec<usize> = ids0(&tok).into_iter().take(tokens).collect();
        let limits: Vec<usize> = flag(&args, "--limits")
            .map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 2, 3, 4, 8, 16, 32, 48, 64]);
        for n in limits {
            if n > eng.model.layers.len() {
                continue;
            }
            chain.reset();
            chain.limit = Some(n);
            std::env::set_var("HYBRID_LAYERS", n.to_string());
            let mut st = peregrine::serve::HybridState::new(&eng.model.cfg);
            let mut worst = 0f64;
            let mut agree = true;
            // the chunk graph's rows, when the chunk dial is on: every position's logits, so
            // each is compared against the CPU step at the same position
            let rows: Vec<Vec<f32>> = if chunk > 0 {
                chain
                    .prefill_prompt(&ids, 0, chunk, true)
                    .unwrap_or_else(|e| {
                        note(&e);
                        std::process::exit(65);
                    })
            } else {
                Vec::new()
            };
            for (p, &t) in ids.iter().enumerate() {
                let yd = if chunk > 0 {
                    rows[p].clone()
                } else {
                    chain.step(t, p).unwrap_or_else(|e| {
                        note(&e);
                        std::process::exit(65);
                    })
                };
                let yc = peregrine::serve::cpu_step_qwen35(&eng.model, &mut st, t);
                let (id, md) = yd
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                let (ic, mc) = yc
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                let d = yd
                    .iter()
                    .zip(&yc)
                    .map(|(a, b)| (f64::from(*a) - b).abs())
                    .fold(0f64, f64::max);
                worst = worst.max(d);
                agree &= id == ic;
                note(&format!(
                    "  layers {n} step {p}: device argmax {id} ({:.3}) cpu {ic} ({:.3}) max_abs_diff {d:.3e}",
                    md, mc
                ));
            }
            emit(serde_json::json!({
                "kind": "vs_cpu", "layers": n, "tokens": ids.len(),
                "worst_logit_max_abs_diff": worst, "argmax_agree_all_steps": agree,
            }));
        }
        chain.limit = None;
        std::process::exit(0);
    }

    // ── one profiled step: every dispatch alone under device timestamps ─────────
    if profile {
        let ids = tok.encode(&render_chat(&scored_prompts()[0].user));
        chain.reset();
        for (p, &t) in ids.iter().take(ids.len() - 1).enumerate() {
            chain.step(t, p).unwrap_or_else(|e| {
                note(&e);
                std::process::exit(65);
            });
        }
        chain.set_profile(true);
        let t1 = Instant::now();
        let _ = chain
            .step(ids[ids.len() - 1], ids.len() - 1)
            .unwrap_or_else(|e| {
                note(&e);
                std::process::exit(65);
            });
        let wall = t1.elapsed().as_secs_f64() * 1e3;
        let prof = chain.take_profile();
        let total: f64 = prof.iter().map(|e| e.2).sum();
        let stages: Vec<serde_json::Value> = prof
            .iter()
            .map(|(s, n, us)| {
                serde_json::json!({"stage": s, "dispatches": n, "device_us": (*us * 10.0).round() / 10.0,
                    "share": if total > 0.0 { (us / total * 1000.0).round() / 10.0 } else { 0.0 },
                    "us_per_dispatch": (*us / *n as f64 * 10.0).round() / 10.0})
            })
            .collect();
        emit(serde_json::json!({
            "kind": "profile", "device_total_us": (total * 10.0).round() / 10.0,
            "wall_ms_instrumented": (wall * 10.0).round() / 10.0,
            "host_us_last_step": (chain.host_us_last_step * 10.0).round() / 10.0,
            "submits_per_step": chain.submits_last_step, "dispatches_per_step": chain.dispatches_last_step,
            "stages": stages,
        }));
        chain.set_profile(false);
    }

    // ── the rows: the scored prompts once each, then the ~N fixtures ────────────
    if bench {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let sampler = spawn_vram_sampler(stop.clone(), peak.clone());
        let max = n_gen;
        let mut runs: Vec<serde_json::Value> = Vec::new();
        let question = scored_prompts().remove(0).user;
        for (i, s) in scored_prompts().iter().enumerate() {
            let prompt = render_chat(&s.user);
            let ids = tok.encode(&prompt);
            let (mut r, _) = run_request(&mut chain, &tok, &ids, max, eos, &peak, chunk)
                .unwrap_or_else(|e| {
                    note(&e);
                    std::process::exit(65);
                });
            r.name = s.name.to_string();
            let vis = visible(&r.text);
            let (strict, diag) = score(&vis, &s.expect);
            emit(row_json(&r, Some((strict, diag))));
            runs.push(serde_json::json!({
                "name": s.name, "prompt": prompt, "prompt_tokens": ids.len(),
                "out_ids": r.out, "out_text_full": r.text, "answer_visible": vis,
            }));
            let _ = i;
        }
        for (ci, &target) in ctx_targets.iter().enumerate() {
            if target == 0 {
                continue;
            }
            let mut filler = String::new();
            let prompt = loop {
                let p = render_chat(&format!("{filler}{question}"));
                if tok.encode(&p).len() >= target || filler.len() > 4_000_000 {
                    break p;
                }
                filler.push_str(FILLER);
            };
            let ids = tok.encode(&prompt);
            note(&format!(
                "~{target} fixture: {} post-template tokens",
                ids.len()
            ));
            let reps = if ci == 0 { repeat } else { 1 };
            for rep in 0..reps {
                let (mut r, _) = run_request(&mut chain, &tok, &ids, max, eos, &peak, chunk)
                    .unwrap_or_else(|e| {
                        note(&e);
                        std::process::exit(65);
                    });
                r.name = format!("ctx{target}");
                emit(
                    serde_json::json!({"kind": "repeat", "repeat": rep, "row": row_json(&r, None)}),
                );
                if rep == 0 {
                    runs.push(serde_json::json!({
                        "name": format!("ctx{target}"), "prompt": prompt, "prompt_tokens": ids.len(),
                        "out_ids": r.out, "out_text_full": r.text,
                    }));
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        let _ = sampler.join();
        emit(serde_json::json!({
            "kind": "end",
            "wall_s": (t0all.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "vram_peak_mib": peak.load(Ordering::Relaxed), "vram_free_mib_end": vram_free_mib(),
            "rss_mib": rss_kib().0 as f64 / 1024.0, "hwm_mib": rss_kib().1 as f64 / 1024.0,
        }));
        if let Some(f) = parity_out {
            let v = serde_json::json!({
                "kind": "device_runs", "gguf": path, "runs": runs,
                "wall_s": (t0all.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            });
            std::fs::write(&f, serde_json::to_string_pretty(&v).expect("json"))
                .unwrap_or_else(|e| panic!("--parity-out {f}: {e}"));
        }
    }
    let _ = std::io::stdout().flush();
    std::process::exit(0);
}
