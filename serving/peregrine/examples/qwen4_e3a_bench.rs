//! `qwen4_e3a_bench` — experiment E3a (Orca item 578): the chunked prefill's dial on the
//! `qwen4exp` stack, measured on the real checkpoint in the item-523 table shape, with the
//! greedy-token equality pin as the gate.
//!
//! ```text
//! qwen4_e3a_bench <model.gguf> <n_prompt[,n_prompt2]> <n_gen> <ctx> [--arms seq,16,32,64,auto]
//!                              [--repeat N] [--prompts all|arithmetic,format,coding] [--pin FILE]
//!                              [--device] [--nll]
//! ```
//!
//! `--nll` adds the quality column: for each scored prompt, the teacher-forced bits per token of
//! its own rendered text through the served read (`Engine::bits_per_token`, the state constructor
//! the served path uses) and its perplexity `2^bits`, one `nll` row per prompt.
//!
//! One load serves every arm. The item-523 scored prompts (arithmetic, format, coding), each
//! rendered with the chat template, thinking OFF, and brought to ~`n_prompt` post-template tokens
//! with the item's filler prose, are prefilled and decoded under each arm: `seq` is the
//! committed per-token prefill (`chunk = 0`), a number is the dial at that width, and `auto` is the
//! auto-sized chunk (the library's `auto_chunk_now`: the rule's arithmetic is printed as the
//! receipt). Greedy, one slot, a fresh state per run, `n_gen` tokens at most, EOS a stop.
//!
//! The prefill runs through `Engine::prefill_qwen4_chunked_state` — the one public entry to the
//! chunk-level read, the same body `Engine::prefill` routes to under the dial — and the decode
//! through the sequential step the session loop runs. `--device` (the `gpu` feature, Orca item
//! 578's device rows) runs the qwen4exp DEVICE chain instead: `Engine::prefill_qwen4_device_
//! chunked_state` for a width, `Engine::prefill_qwen4_device_state` for `auto` — the DIAL answers
//! `auto` for the device chain (`chunk_auto::auto_chunk_now_device`) — and the per-token device
//! step for the decode; every row names its chain and its placement. The pin compares the
//! pre-registered 16 greedy ids: a run is generated to at least 16 tokens (EOS stops it only
//! after the 16th) so every row carries `first16`. One row per run on stdout (JSON), progress
//! on stderr prefixed `#`: prefill ms (the boundary read IS the first token, so TTFT and the
//! prefill are one number here, stated), decode tok/s over the steps after it, the generated ids,
//! the load average before and after, the resident high-water mark. The pin compares every
//! chunked run's first 16 greedy ids with the sequential run's on the same prompt and prints one
//! `pin` row per comparison.

use std::io::Write;
use std::time::Instant;

use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::model as sm;
use peregrine::serve::zaya::template::score;
use peregrine::serve::zaya::template::scored_prompts;
use peregrine::serve::zaya::template::visible;
use peregrine::serve::zaya::template::Expect;
use peregrine::serve::Engine;
use peregrine::serve::Precision;

const FILLER: &str = "The quick brown fox jumps over the lazy dog while the quiet river winds \
through the valley and the old stone bridge carries the morning traffic into town. ";
const PIN_TOKENS: usize = 16;

fn note(s: &str) {
    eprintln!("# {s}");
    let _ = std::io::stderr().flush();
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

fn vram_free_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn mem_avail_mib() -> u64 {
    sm::free_host_bytes() >> 20
}

/// The per-run floor on `MemAvailable`: `ITEM578_FLOOR_MIB`, default 8,000 (the CPU lane's margin,
/// sized for a quiet box). A pass run beside other lanes states the floor it used on every row.
fn floor_mib() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("ITEM578_FLOOR_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v >= 4_000)
            .unwrap_or(8_000)
    })
}

/// The VRAM hot-expert pool's dials as the row states them (`None` = the pool is off: every
/// routed expert on the host).
fn pool_settings() -> Option<serde_json::Value> {
    if std::env::var("SERVEFOLD_VRAM_POOL").as_deref() != Ok("1") {
        return None;
    }
    Some(serde_json::json!({
        "bytes": std::env::var("SERVEFOLD_VRAM_POOL_BYTES").ok(),
        "upload_share": std::env::var("SERVEFOLD_VRAM_POOL_UPLOAD_SHARE").ok(),
        "profile": std::env::var("SERVEFOLD_VRAM_POOL_PROFILE").ok(),
        "report": std::env::var("SERVEFOLD_VRAM_POOL_REPORT").ok(),
    }))
}

/// `SwapFree` from `/proc/meminfo`, MiB.
fn swap_free_mib() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("SwapFree:"))
                .and_then(|l| {
                    l.split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse::<u64>().ok())
                })
        })
        .map_or(0, |kb| kb >> 10)
}

/// The least swap the box must keep free for a run to start (the kernel's OOM victim would be
/// the largest resident set - this bench): under it the pass stops and records `floor` and exits
/// 73. `ITEM578_SWAP_FLOOR_MIB` sets it for a pass; the default is the 2,000 MiB the item 578
/// passes ran with. A pass that lowers it records the `SwapFree` it ran beside (the load row's
/// `swap_free_mib_before`, the floor row's `swap_free_mib`).
fn swap_free_floor_mib() -> u64 {
    std::env::var("ITEM578_SWAP_FLOOR_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2_000)
}

/// `/proc/loadavg`'s one-minute figure, as the row's co-tenant record.
fn load1() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(f64::NAN)
}

/// The other jobs on the box beside a row (the owner's ruling: the build box is a dedicated test
/// machine and lanes run beside each other, so every row names them): the heavy jobs by name
/// with pid and resident MiB, from `ps`, this process excluded.
fn others_beside() -> Vec<String> {
    let me = std::process::id();
    let out = std::process::Command::new("ps")
        .args(["-eo", "pid=,rss=,args="])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let names = [
        "aeneas",
        "qsa_field",
        "prompt_stage_peaks",
        "llama-server",
        "llama-completion",
        "llama-cli",
        "bonsai25_bench",
        "zaya1",
        "qwen4_serve",
        "cargo",
        "rustc",
    ];
    let mut found: Vec<String> = Vec::new();
    for line in out.lines() {
        let mut it = line.split_whitespace();
        let (Some(pid), Some(rss), Some(args)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let Ok(pid) = pid.parse::<u32>() else {
            continue;
        };
        if pid == me {
            continue;
        }
        let first = args.rsplit('/').next().unwrap_or(args);
        if let Some(name) = names.iter().find(|n| first.starts_with(*n)) {
            let rss_mib: u64 = rss.parse::<u64>().unwrap_or(0) / 1024;
            let label = format!("{name}:{pid}:{rss_mib}MiB");
            if !found.contains(&label) {
                found.push(label);
            }
        }
    }
    found
}

/// The row's start and end as UNIX seconds, so the table can lay the samplers beside it.
fn epoch_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The chat prompt, thinking OFF, in the shape the item-523 bench renders: ChatML turns, then
/// the generation prompt with an empty think block.
fn render_chat(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] || (x == v[best] && v[best].is_nan()) {
            best = i;
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arm {
    name: &'static str,
    chunk: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(np), Some(ng), Some(ctx)) = (
        args.first().cloned(),
        args.get(1).cloned(),
        args.get(2).and_then(|v| v.parse::<usize>().ok()),
        args.get(3).and_then(|v| v.parse::<usize>().ok()),
    ) else {
        note("usage: qwen4_e3a_bench <model.gguf> <n_prompt[,n_prompt2]> <n_gen> <ctx> [--arms seq,16,32,64,auto] [--repeat N] [--prompts all|arithmetic,format,coding] [--pin FILE] [--device] [--nll]");
        std::process::exit(64);
    };
    let nps: Vec<usize> = np
        .split(',')
        .filter_map(|v| v.trim().parse::<usize>().ok())
        .collect();
    let repeat: usize = flag(&args, "--repeat")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let which = flag(&args, "--prompts").unwrap_or_else(|| "all".into());
    let pin_file = flag(&args, "--pin");
    let device = args.iter().any(|a| a == "--device");
    let nll = args.iter().any(|a| a == "--nll");
    #[cfg(not(feature = "gpu"))]
    assert!(
        !device,
        "--device needs the gpu feature (cargo build --features gpu)"
    );
    if ctx > 0 {
        peregrine::serve::set_kv_cap(ctx);
    }

    note(&format!(
        "loading {path} at Q4 (ctx {ctx}), mem available {} MiB, vram free {} MiB, load {}",
        mem_avail_mib(),
        vram_free_mib().unwrap_or(0),
        load1(),
    ));
    let t0 = Instant::now();
    let engine = Engine::load(&path, Precision::Q4, 0);
    let load_s = t0.elapsed().as_secs_f64();
    let m = &engine.model;
    let (rss, hwm) = rss_kib();
    note(&format!(
        "loaded in {load_s:.1} s: {} layers, hidden {}, vocab {}, hc {}, RSS {:.1} MiB (HWM {:.1})",
        m.layers.len(),
        m.cfg.hidden,
        m.cfg.vocab,
        m.cfg.hc,
        rss as f64 / 1024.0,
        hwm as f64 / 1024.0,
    ));

    // ── the arms: `auto` is sized HERE, after the load, from the free memory the rule reads ──
    let auto = sm::auto_chunk_now(m);
    note(&format!("[auto-chunk] {auto}"));
    let mut arms: Vec<Arm> = Vec::new();
    for a in flag(&args, "--arms")
        .unwrap_or_else(|| "seq,16,32,64,auto".into())
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let arm = match a {
            "seq" | "0" => Arm {
                name: "seq",
                chunk: 0,
            },
            "auto" => Arm {
                name: "auto",
                chunk: auto.chunk,
            },
            n => {
                let c: usize = n
                    .parse()
                    .unwrap_or_else(|_| panic!("--arms: {n:?} is not a width"));
                assert!(c <= 64, "--arms: {c} is above CHUNK_MAX (64)");
                Arm {
                    name: n.to_string().leak(),
                    chunk: c,
                }
            }
        };
        if !arms
            .iter()
            .any(|x| x.chunk == arm.chunk && x.name == arm.name)
        {
            arms.push(arm);
        }
    }
    emit(serde_json::json!({
        "kind": "load",
        "gguf": path,
        "chain": if device { "device" } else { "cpu" },
        "carrier": "Q4",
        "layers": m.layers.len(),
        "hidden": m.cfg.hidden,
        "vocab": m.cfg.vocab,
        "kv_cap": ctx,
        "load_s": (load_s * 100.0).round() / 100.0,
        "rss_mib": (rss as f64 / 1024.0 * 10.0).round() / 10.0,
        "rss_hwm_mib": (hwm as f64 / 1024.0 * 10.0).round() / 10.0,
        "mem_avail_mib_after_load": mem_avail_mib(),
        "vram_free_mib_after_load": vram_free_mib(),
        "load1_after_load": (load1() * 100.0).round() / 100.0,
        "auto_rule": auto.to_string(),
        "pool": pool_settings(),
        "auto_chunk_width": auto.chunk,
        "arms": arms.iter().map(|a| serde_json::json!({"name": a.name, "chunk": a.chunk})).collect::<Vec<_>>(),
    }));

    // ── the prompts: the scored three at ~np post-template tokens ────────────────────────
    let tok = tokenizer_for(&path);
    let eos = tok.eos_id();
    let scored: Vec<_> = scored_prompts()
        .into_iter()
        .filter(|s| which == "all" || which.split(',').any(|w| w.trim() == s.name))
        .collect();
    let mut prompts: Vec<(String, String, Vec<usize>, Expect)> = Vec::new();
    for &np in &nps {
        for fx in &scored {
            let mut filler = String::new();
            let text = loop {
                let p = render_chat(&format!("{filler}{}", fx.user));
                if tok.encode(&p).len() >= np || filler.len() > 8_000_000 {
                    break p;
                }
                filler.push_str(FILLER);
            };
            let ids = tok.encode(&text);
            emit(serde_json::json!({
                "kind": "prompt",
                "name": format!("{}~{np}", fx.name),
                "prompt_tokens": ids.len(),
                "target": np,
            }));
            note(&format!(
                "{}~{np}: {} post-template tokens",
                fx.name,
                ids.len()
            ));
            prompts.push((format!("{}~{np}", fx.name), text, ids, fx.expect.clone()));
        }
    }
    if let Some(f) = &pin_file {
        let listed: Vec<serde_json::Value> = prompts
            .iter()
            .map(|(n, t, ids, _)| serde_json::json!({"name": n, "text": t, "ids": ids}))
            .collect();
        let _ = std::fs::write(
            f,
            serde_json::json!({"gguf": path, "prompts": listed}).to_string(),
        );
        note(&format!("prompts written to {f}"));
    }
    // ── the quality column: the scored prompts' own text, teacher-forced through the served read ──
    if nll {
        for fx in &scored {
            let text = render_chat(&fx.user);
            let ids = tok.encode(&text);
            let t0 = Instant::now();
            let bits = engine.bits_per_token(&ids);
            emit(serde_json::json!({
                "kind": "nll",
                "name": fx.name,
                "prompt_tokens": ids.len(),
                "bits_per_token": (bits * 1e4).round() / 1e4,
                "perplexity": (2f64.powf(bits) * 1e3).round() / 1e3,
                "chain": if device { "device" } else { "cpu" },
                "seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            }));
        }
    }

    // ── one run: fresh state, the prefill under the arm, the decode by the sequential step ──
    let run = |arm: &Arm, name: &str, ids: &[usize], expect: &Expect| -> serde_json::Value {
        let at_start = epoch_s();
        let mem_before = mem_avail_mib();
        let load_before = load1();
        let beside_before = others_beside();
        let t0 = Instant::now();
        #[cfg(feature = "gpu")]
        let mut host: Option<peregrine::serve::gpu::Qwen4Host> = None;
        let mut st: Option<sm::Qwen4State> = None;
        let l: Vec<f64> = if device {
            // the DIAL answers `auto` for the device chain; a width is set, never guessed
            #[cfg(feature = "gpu")]
            {
                if arm.name == "auto" {
                    sm::chunk_auto::set_chunked_prefill_auto(true);
                } else {
                    sm::set_chunked_prefill(arm.chunk);
                }
                host = Some(
                    engine
                        .qwen4_device_host()
                        .expect("--device without a device context (SERVEFOLD_GPU)"),
                );
                let h = host.as_mut().expect("host");
                if arm.name == "auto" {
                    engine.prefill_qwen4_device_state(h, ids)
                } else {
                    engine.prefill_qwen4_device_chunked_state(h, ids, arm.chunk)
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                unreachable!("asserted at the flag: --device needs the gpu feature")
            }
        } else {
            st = Some(sm::Qwen4State::new(&m.cfg));
            engine.prefill_qwen4_chunked_state(st.as_mut().expect("state"), ids, arm.chunk, 0)
        };
        let t1 = Instant::now();
        let mut out = vec![argmax(&l)];
        let mut stamps = vec![t1 - t0];
        while out.len() < ng {
            let logits = if device {
                #[cfg(feature = "gpu")]
                {
                    engine.qwen4_device_step(
                        host.as_mut().expect("host"),
                        *out.last().expect("one token"),
                    )
                }
                #[cfg(not(feature = "gpu"))]
                {
                    unreachable!("asserted at the flag")
                }
            } else {
                sm::cpu_step_qwen4exp(
                    m,
                    st.as_mut().expect("state"),
                    *out.last().expect("one token"),
                )
            };
            let t = Instant::now() - t0;
            let t_next = argmax(&logits);
            stamps.push(t);
            out.push(t_next);
            // EOS ends the run — but never before the pin's 16 tokens exist
            if Some(t_next) == eos && out.len() >= PIN_TOKENS.max(ng.min(PIN_TOKENS)) {
                break;
            }
        }
        let t_end = Instant::now() - t0;
        let n = out.len();
        let prefill_s = stamps[0].as_secs_f64();
        let decode_s = if n >= 2 {
            stamps[n - 1].as_secs_f64() - stamps[0].as_secs_f64()
        } else {
            0.0
        };
        let stopped_eos = eos.map(|e| out.last() == Some(&e)).unwrap_or(false);
        let text = if stopped_eos && n > 0 {
            tok.decode(&out[..n - 1])
        } else {
            tok.decode(&out)
        };
        let vis = visible(&text);
        let (strict, diag) = score(&vis, expect);
        let step_ms: Vec<f64> = stamps
            .windows(2)
            .map(|w| (w[1] - w[0]).as_secs_f64() * 1e3)
            .collect();
        let mut sorted = step_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (_, hwm2) = rss_kib();
        serde_json::json!({
            "kind": "row",
            "chain": if device { "device" } else { "cpu" },
            "placement": if device {
                #[cfg(feature = "gpu")]
                { engine.qwen4_device_last_chunk_line() }
                #[cfg(not(feature = "gpu"))]
                { None }
            } else {
                Some("CPU chain: every stage on the host (the control arm)".to_string())
            },
            "arm": arm.name,
            "chunk": arm.chunk,
            "name": name,
            "prompt_tokens": ids.len(),
            "out_tokens": n,
            "max_tokens": ng,
            "prefill_ms": (prefill_s * 1e3).round() as u64,
            "ttft_ms": (prefill_s * 1e3).round() as u64,
            // FULL precision: the gate's percentages are computed from these, never from a
            // one-decimal display value (the PR 92 review's finding)
            "prefill_tok_s": (ids.len() as f64 / prefill_s * 1e4).round() / 1e4,
            "decode_s": (decode_s * 1e6).round() / 1e6,
            "decode_tok_s": if n >= 2 { serde_json::json!(((n - 1) as f64 / decode_s * 1e4).round() / 1e4) } else { serde_json::Value::Null },
            "decode_step_ms_median": sorted.get(sorted.len() / 2).map(|v| (v * 10.0).round() / 10.0),
            "decode_step_ms_max": step_ms.iter().cloned().fold(0.0, f64::max).round(),
            "wall_s": (t_end.as_secs_f64() * 1000.0).round() / 1000.0,
            "stopped_eos": stopped_eos,
            "answer_visible": vis.chars().take(160).collect::<String>(),
            "strict_pass": strict,
            "strict_diag": diag,
            "pin_tokens": PIN_TOKENS,
            "first16": if out.len() >= PIN_TOKENS { serde_json::json!(out.iter().take(PIN_TOKENS).collect::<Vec<_>>()) } else { serde_json::Value::Null },
            "out_ids": out,
            "load1_before": (load_before * 100.0).round() / 100.0,
            "load1_after": (load1() * 100.0).round() / 100.0,
            "beside_before": beside_before,
            "beside_after": others_beside(),
            "at_start": at_start,
            "at_end": epoch_s(),
            "mem_avail_mib_before": mem_before,
            "floor_mib": floor_mib(),
            "swap_free_mib_before": swap_free_mib(),
            "rss_hwm_mib": (hwm2 as f64 / 1024.0 * 10.0).round() / 10.0,
        })
    };

    // ── the schedule: per repeat, per prompt, per arm — a fresh state for every run ────────
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for rep in 0..repeat {
        for (name, _, ids, expect) in &prompts {
            for arm in &arms {
                let mem = mem_avail_mib();
                let swap = swap_free_mib();
                let swap_floor = swap_free_floor_mib();
                if mem < floor_mib() || swap < swap_floor {
                    note(&format!(
                        "FLOOR: MemAvailable {mem} MiB (floor {}), SwapFree {swap} MiB (floor {swap_floor}) — stopping before {name} {} rep {rep}",
                        floor_mib(),
                        arm.name
                    ));
                    emit(
                        serde_json::json!({"kind": "floor", "mem_avail_mib": mem, "floor_mib": floor_mib(), "swap_free_mib": swap, "swap_free_floor_mib": swap_floor, "at": format!("{name} {} rep {rep}", arm.name)}),
                    );
                    let _ = std::io::stdout().flush();
                    std::process::exit(73);
                }
                note(&format!(
                    "rep {rep}: {name} arm {} (chunk {}), {} prompt tokens, mem {mem} MiB, load {}",
                    arm.name,
                    arm.chunk,
                    ids.len(),
                    load1()
                ));
                let mut r = run(arm, name, ids, expect);
                note(&format!(
                    "  prefill {} ms = {} tok/s, decode {} tok/s over {} tokens, strict {}",
                    r["prefill_ms"],
                    r["prefill_tok_s"],
                    r["decode_tok_s"],
                    r["out_tokens"],
                    r["strict_pass"]
                ));
                r["repeat"] = serde_json::json!(rep);
                emit(r.clone());
                rows.push(r);
            }
        }
    }

    // ── THE PIN: every chunked run's first 16 greedy ids against the sequential run's ───────
    let mut pins_ok = 0usize;
    let mut pins_all = 0usize;
    for (name, _, _, _) in &prompts {
        let seq: Vec<&serde_json::Value> = rows
            .iter()
            .filter(|r| r["name"] == *name && r["arm"] == "seq")
            .collect();
        let Some(reference) = seq.first() else {
            note(&format!("{name}: no sequential run to pin against"));
            continue;
        };
        // the sequential arm's own repeatability first: a reference that moves pins nothing
        let det = seq.iter().all(|r| r["first16"] == reference["first16"]);
        emit(
            serde_json::json!({"kind": "pin", "name": name, "arm": "seq", "repeat": "all", "identical_first16_across_repeats": det, "reference_first16": reference["first16"]}),
        );
        for arm in arms.iter().filter(|a| a.chunk != 0) {
            for r in rows
                .iter()
                .filter(|r| r["name"] == *name && r["arm"] == arm.name)
            {
                let eq16 = r["first16"] == reference["first16"];
                let eqall = r["out_ids"] == reference["out_ids"];
                pins_all += 1;
                if eq16 {
                    pins_ok += 1;
                }
                emit(serde_json::json!({
                    "kind": "pin",
                    "name": name,
                    "arm": arm.name,
                    "chunk": arm.chunk,
                    "repeat": r["repeat"],
                    "equal_first16": eq16,
                    "equal_all_ids": eqall,
                    "reference_first16": reference["first16"],
                    "arm_first16": r["first16"],
                }));
            }
        }
    }
    let (rss2, hwm2) = rss_kib();
    emit(serde_json::json!({
        "kind": "end",
        "rows": rows.len(),
        "pins_ok": pins_ok,
        "pins_all": pins_all,
        "rss_mib": (rss2 as f64 / 1024.0 * 10.0).round() / 10.0,
        "rss_hwm_mib": (hwm2 as f64 / 1024.0 * 10.0).round() / 10.0,
        "mem_avail_mib_end": mem_avail_mib(),
        "vram_free_mib_end": vram_free_mib(),
        "load1_end": (load1() * 100.0).round() / 100.0,
    }));
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // the Vulkan loader's atexit cleanup faults behind live contexts (qwen4_serve's note)
    std::process::exit(0);
}
