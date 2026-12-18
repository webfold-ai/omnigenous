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
//! the end of the stage, so each line carries the peak up to and including that stage.
//!
//! `--device` (Orca item 578 / item 580's device receipt; the `gpu` feature) routes the prompt
//! through the qwen4exp DEVICE chain: `SERVEFOLD_GPU=1` selects it, each chunk goes through
//! `Engine::prefill_qwen4_device_chunked_state`, and `dev_peak_MiB` is THIS process's share of
//! the card — the runtime's allocation high-water mark (apeiron `Vk::allocation_peak_bytes`),
//! re-armed at each stage boundary — beside `card_MiB`, the card's total from `nvidia-smi`, kept
//! as the sample it always was. With `SERVEFOLD_STAGE_LINES=1` the chain also prints one
//! `[stage]` line per kernel boundary inside each chunk. Without the `gpu` feature the flag
//! refuses by name.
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
/// `--device`) the card's used memory (`card_MiB`, nvidia-smi's total — never the allocator's mark;
/// that is `stage_dev`'s), all read at the stage's end.
fn stage(name: &str, t0: Instant, device: Option<u32>) {
    let peak = vm_hwm_bytes() >> 20;
    match device.and_then(dev_used_mib) {
        Some(card) => eprintln!(
            "[stage] {name} wall_ms={} peak_MiB={peak} card_MiB={card}",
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
    // `--dump-logits <path>`: the boundary row (the last prefill's logits) written as little-endian
    // f32 — the sequential and a chunked prefill of the same prompt, diffed off-line, give the
    // device dial's numerics a number (max |delta| over the row scale) beside the token count
    let mut dump_logits: Option<String> = None;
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
            "--dump-logits" => {
                dump_logits = args.get(i + 1).cloned();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let gguf = gguf.expect("usage: prompt_stage_peaks --gguf <path> --context <n> [--chunk 64]");
    // `--chunk 0` is the device chain's sequential prefill (the per-token step); the composed
    // kernel composes at most CHUNK_MAX rows
    assert!(
        (1..=CHUNK_MAX).contains(&chunk) || (chunk == 0 && device),
        "--chunk {chunk} outside 1..={CHUNK_MAX} (0 = the device chain's per-token step, with --device)"
    );

    let t = Instant::now();
    // the kv cap is the prompt's: the device chain's tmax must cover it (at the default 4096 an
    // 8K prefill is refused by the chunk step — "pos 4096 + 64 exceeds tmax 4096")
    if let Some(n) = context {
        peregrine::serve::set_kv_cap(n);
    }
    let engine = Engine::load(&gguf, Precision::Q4, 0);
    #[cfg(feature = "gpu")]
    let on_device = device;
    #[cfg(not(feature = "gpu"))]
    {
        assert!(
            !device,
            "--device needs the gpu feature (cargo build --features gpu)"
        );
    }
    #[cfg(not(feature = "gpu"))]
    let on_device = false;
    #[cfg(feature = "gpu")]
    let mut host: Option<peregrine::serve::gpu::Qwen4Host> = None;
    #[cfg(feature = "gpu")]
    if on_device {
        // the device context was built at load (SERVEFOLD_GPU): the mark after it is the faces
        engine.device_reset_allocation_peak();
    }
    stage_dev("load", t, gpu, on_device, &engine);
    #[cfg(feature = "gpu")]
    if on_device {
        host = Some(
            engine
                .qwen4_device_host()
                .expect("--device without a device context (SERVEFOLD_GPU=1)"),
        );
    }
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
    // `--chunk 0` (the device chain): the per-token step, one call — the sequential prefill
    let stride = if chunk == 0 { toks.len().max(1) } else { chunk };
    for (n, sub) in toks.chunks(stride).enumerate() {
        let lo = n * stride;
        let t = Instant::now();
        #[cfg(feature = "gpu")]
        if let Some(h) = host.as_mut() {
            engine.device_reset_allocation_peak();
            last = engine.prefill_qwen4_device_chunked_state(h, sub, chunk);
            let name = format!("prefill[{lo}..{}]", lo + sub.len());
            stage_dev(&name, t, gpu, true, &engine);
            continue;
        }
        last = engine.prefill_qwen4_chunked_state(&mut st, sub, chunk, chunk);
        let name = format!("prefill[{lo}..{}]", lo + sub.len());
        stage(&name, t, device.then_some(gpu));
    }
    let t_head = Instant::now();
    if let Some(path) = &dump_logits {
        let bytes: Vec<u8> = last
            .iter()
            .flat_map(|v| (*v as f32).to_le_bytes())
            .collect();
        std::fs::write(path, &bytes).expect("write the logits dump");
        eprintln!(
            "[prompt] boundary logits ({} f32) written to {path}",
            last.len()
        );
    }
    let argmax = last
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0);
    // the head through the device form too: its `dev_peak_MiB` is the allocator's mark (the item 580
    // receipts' head rows carried nvidia-smi's card total under that label — Orca item 578)
    stage_dev("head", t_head, gpu, on_device, &engine);
    eprintln!("[prompt] {} tokens, greedy next {argmax}", toks.len());
    stage_dev("total", t, gpu, on_device, &engine);
}

/// One `[stage]` line on the device chain: the wall time, VmHWM, the allocator's mark (this
/// process's share of the card, re-armed at the stage's start) and the card's total as a sample.
fn stage_dev(name: &str, t0: Instant, gpu: u32, on_device: bool, engine: &Engine) {
    let peak = vm_hwm_bytes() >> 20;
    if !on_device {
        stage(name, t0, Some(gpu));
        return;
    }
    let dev = engine.device_allocation_peak_mib().unwrap_or(0);
    match dev_used_mib(gpu) {
        Some(card) => eprintln!(
            "[stage] {name} wall_ms={} peak_MiB={peak} dev_peak_MiB={dev} card_MiB={card}",
            t0.elapsed().as_millis()
        ),
        None => eprintln!(
            "[stage] {name} wall_ms={} peak_MiB={peak} dev_peak_MiB={dev}",
            t0.elapsed().as_millis()
        ),
    }
}
