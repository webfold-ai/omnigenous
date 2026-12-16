//! **Prompt-only stage peaks** (Orca item 580): load a GGUF, prefill exactly `--context` tokens,
//! generate zero, and print one `[stage]` line per prompt-path stage on stderr.
//!
//! ```sh
//! cargo run --release -p peregrine --example prompt_stage_peaks -- \
//!     --gguf /path/to/weights.gguf --context 8192
//! ```
//!
//! The stages are the prompt path's own chunking stages: `load`, one `prefill[<lo>..<hi>]` per
//! chunk of `--chunk` tokens (default 64, apeiron's `engine::mixer::CHUNK_MAX`, the composed
//! delta-net kernel's bound and the width the serving chunked prefill composes at), `head` (the
//! boundary read of the last chunk's logits) and `total`.
//!
//! `peak_MiB` is the process's resident high-water mark (`VmHWM` from `/proc/self/status`) read at
//! the end of the stage, so each line carries the peak up to and including that stage. `--device`
//! also samples the card's used memory (`nvidia-smi`) at each boundary and prints `dev_peak_MiB`
//! on the same line; that is the card's total, not this process's share, and the chunked read
//! this driver calls is the CPU one, so it moves only when the build routes the prompt to the
//! device (or another process holds the card) — the field is a sample, and this doc says so.
//!
//! The prompt is `--context` tokens of a fixed pattern (`(i·13 + 5) % vocab`), or the ids in
//! `--prompt-file` (whitespace-separated). The stack must be the qwen4exp one (the item-523
//! checkpoint's family); a hybrid qwen35 stack is refused by name, because its chunked prefill
//! has no public entry that carries the state between chunks.

use peregrine::serve::{Engine, Precision, Qwen4State};
use std::time::Instant;

/// The prompt chunk: apeiron's `engine::mixer::CHUNK_MAX`, re-stated here because the serving
/// crate keeps its own copy too (`serve/model/deltanet.rs`) and apeiron does not re-export it.
const CHUNK_MAX: usize = 64;

fn vm_hwm_bytes() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

fn dev_used_mib(gpu: u32) -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            format!("--id={gpu}"),
            "--query-gpu=memory.used".to_string(),
            "--format=csv,noheader,nounits".to_string(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// One `[stage]` line: the wall time since `t0`, the process's resident high-water mark, and (with
/// `--device`) the card's used memory, all read at the stage's end.
fn stage(name: &str, t0: Instant, device: Option<u32>) {
    let peak = vm_hwm_bytes() >> 20;
    match device.and_then(dev_used_mib) {
        Some(dev) => eprintln!(
            "[stage] {name} wall_ms={} peak_MiB={peak} dev_peak_MiB={dev}",
            t0.elapsed().as_millis()
        ),
        None => eprintln!(
            "[stage] {name} wall_ms={} peak_MiB={peak}",
            t0.elapsed().as_millis()
        ),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut gguf: Option<String> = None;
    let mut context: Option<usize> = None;
    let mut prompt_file: Option<String> = None;
    let mut chunk = CHUNK_MAX;
    let mut device = false;
    let mut gpu = 0u32;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => {
                gguf = args.get(i + 1).cloned();
                i += 2;
            }
            "--context" => {
                context = args.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "--prompt-file" => {
                prompt_file = args.get(i + 1).cloned();
                i += 2;
            }
            "--chunk" => {
                chunk = args
                    .get(i + 1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(CHUNK_MAX);
                i += 2;
            }
            "--gpu" => {
                gpu = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
                i += 2;
            }
            "--device" => {
                device = true;
                i += 1;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let gguf = gguf.expect("usage: prompt_stage_peaks --gguf <path> --context <n> [--chunk 64]");
    assert!(
        (1..=CHUNK_MAX).contains(&chunk),
        "--chunk {chunk} outside 1..={CHUNK_MAX}: the composed kernel composes at most that many"
    );

    let t = Instant::now();
    let engine = Engine::load(&gguf, Precision::Q4, 0);
    stage("load", t, device.then_some(gpu));
    let c = engine.config();
    assert!(
        c.hc > 0,
        "the hybrid stack: its chunked prefill has no public entry that carries the state between \
         chunks, so this driver refuses it by name instead of narrowing silently"
    );

    let toks: Vec<usize> = match prompt_file {
        Some(path) => std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("prompt file {path}: {e}"))
            .split_whitespace()
            .map(|w| w.parse().expect("prompt ids are token numbers"))
            .collect(),
        None => {
            let n = context.expect("either --context or --prompt-file");
            (0..n).map(|i| (i * 13 + 5) % c.vocab).collect()
        }
    };
    assert!(!toks.is_empty(), "an empty prompt has no stage to measure");

    let mut st = Qwen4State::new(c);
    let t = Instant::now();
    let mut last = Vec::new();
    for (n, sub) in toks.chunks(chunk).enumerate() {
        let lo = n * chunk;
        let t = Instant::now();
        last = engine.prefill_qwen4_chunked_state(&mut st, sub, chunk, chunk);
        let name = format!("prefill[{lo}..{}]", lo + sub.len());
        stage(&name, t, device.then_some(gpu));
    }
    let t_head = Instant::now();
    let argmax = last
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0);
    stage("head", t_head, device.then_some(gpu));
    eprintln!("[prompt] {} tokens, greedy next {argmax}", toks.len());
    stage("total", t, device.then_some(gpu));
}
