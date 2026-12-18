//! The per-run row carries the item-579 KV columns beside E3a's; the `json!` tree needs the
//! recursion limit raised for it.
#![recursion_limit = "512"]

//! `qwen4_e3a_bench` — experiment E3a (Orca item 578): the chunked prefill's dial on the
//! `qwen4exp` stack, measured on the real checkpoint in the item-523 table shape, with the
//! greedy-token equality pin as the gate.
//!
//! ```text
//! qwen4_e3a_bench <model.gguf> <n_prompt[,n_prompt2]> <n_gen> <ctx> [--arms seq,16,32,64,auto]
//!                              [--repeat N] [--prompts all|arithmetic,format,coding] [--pin FILE]
//!                              [--device]
//! ```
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

/// The least swap the box must keep free for a run to start: under it the pass stops and records
/// (the kernel's OOM victim would be the largest resident set — this bench).
const SWAP_FREE_FLOOR_MIB: u64 = 2_000;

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
        "learn_fold",
        "gpu_train",
        "gpu_train_basel",
        "qwen4_e3a_bench",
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
        note("usage: qwen4_e3a_bench <model.gguf> <n_prompt[,n_prompt2]> <n_gen> <ctx> [--arms seq,16,32,64,auto] [--repeat N] [--prompts all|arithmetic,format,coding] [--pin FILE] [--device] [--kv full|half|quarter|floor|N] [--kv-ref ROWS.jsonl] [--two-backends L1,L2:POS]");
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
    #[cfg(not(feature = "gpu"))]
    assert!(
        !device,
        "--device needs the gpu feature (cargo build --features gpu)"
    );
    // ── THE KV TIER (Orca item 579): the resident share of the device chain's KV ─────────────
    // `--kv` names the arm: the incumbent `full` (the store planes on the card), a share (`half`,
    // `quarter`), the selection's `floor`, or an explicit pool count. The tier changes the
    // context's recorded segments, so one load serves ONE arm; `--kv-ref ROWS.jsonl` is the `full`
    // arm's rows to pin against across processes. `--two-backends L1,L2:POS` arms the
    // attention-read capture on those layers at that position — the first run through it takes
    // it, and the row (`kind: twobackends`) compares the basis's Vulkan read with its CPU core.
    let kv_arm: sm::KvShare = flag(&args, "--kv")
        .and_then(|v| sm::KvShare::parse(&v))
        .unwrap_or(sm::KvShare::Full);
    let kv_ref: Option<std::path::PathBuf> = flag(&args, "--kv-ref").map(std::path::PathBuf::from);
    let two_backends: Option<(Vec<usize>, usize)> = flag(&args, "--two-backends").and_then(|v| {
        let (l, p) = v.split_once(':')?;
        let layers: Vec<usize> = l
            .split(',')
            .map(|x| x.trim().parse().ok())
            .collect::<Option<Vec<usize>>>()?;
        Some((layers, p.trim().parse().ok()?))
    });
    assert!(
        kv_arm == sm::KvShare::Full || device,
        "--kv needs --device: the tier is the device chain's"
    );
    assert!(
        two_backends.is_none() || device,
        "--two-backends needs --device"
    );
    if ctx > 0 {
        peregrine::serve::set_kv_cap(ctx);
    }

    // ── the prompts: the scored three at ~np post-template tokens — rendered BEFORE the load,
    //    because the tier's share is taken of the positions the run reaches ────────────────────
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

    // ── the tier, fixed BEFORE the context is built: the share over the positions the run reaches ──
    let n_run = prompts
        .iter()
        .map(|(_, _, ids, _)| ids.len())
        .max()
        .unwrap_or(0)
        + ng
        + PIN_TOKENS;
    sm::set_kv_tier(sm::KvTier {
        share: kv_arm,
        n_run,
    });
    if let Some((layers, pos)) = &two_backends {
        sm::set_kv_capture(Some(sm::KvCapture {
            layers: layers.clone(),
            pos: *pos,
        }));
    }
    note(&format!(
        "kv tier {kv_arm} over {n_run} run positions{}",
        two_backends
            .as_ref()
            .map(|(l, p)| format!("; the two-backends capture at layers {l:?} position {p}"))
            .unwrap_or_default()
    ));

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
    // ── the tier the context was BUILT with, as the rows quote it ─────────────────────────
    #[cfg(feature = "gpu")]
    let kv_info: Option<serde_json::Value> = engine.qwen4_kv_tier_info().map(|i| {
        serde_json::json!({
            "share": i.share.to_string(),
            "pslots": i.pslots, "ppos": i.ppos, "kpool": i.kpool, "floor": i.floor,
            "nb_run": i.nb_run, "admissible": i.admissible, "uniform": i.uniform,
            "kn": i.kn, "nkv": i.nkv, "attn_layers": i.attn_layers, "tmax": i.tmax,
            "resident_bytes": i.resident_bytes, "cold_bytes": i.cold_bytes,
            "bytes_per_position": i.bytes_per_position,
            "resident_share": i.resident_share(),
            "resident_bpt": i.resident_bytes_per_run_position(),
            "cold_bpt": i.cold_bytes_per_run_position(),
        })
    });
    #[cfg(not(feature = "gpu"))]
    let kv_info: Option<serde_json::Value> = None;
    if let Some(i) = &kv_info {
        emit(
            serde_json::json!({ "kind": "kv", "arm": kv_arm.to_string(), "n_run": n_run, "tier": i }),
        );
        note(&format!("kv tier built: {i}"));
    }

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
        "kv_arm": kv_arm.to_string(),
        "kv": kv_info,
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
        // the allocator's mark re-armed per run: item 580's device receipt, item 579's VRAM column
        #[cfg(feature = "gpu")]
        engine.device_reset_allocation_peak();
        // THE OVERFLOW RECEIPT (item 579): a pool under the selection floor trips `pool_alloc`'s
        // own counter during the prefill; the sequential walk stops at that position and the row
        // carries the counter and the position — and no performance number
        #[cfg(feature = "gpu")]
        let mut refused: Option<(usize, u64)> = None;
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
                if arm.chunk == 0 && kv_arm != sm::KvShare::Full {
                    let first_overflow = std::cell::Cell::new(None::<(usize, u64)>);
                    let probe = |pos: usize, ov: u64| {
                        if ov > 0 {
                            first_overflow.set(Some((pos, ov)));
                            false
                        } else {
                            true
                        }
                    };
                    match engine.prefill_qwen4_device_seq_probe(h, ids, probe) {
                        Some(l) => l,
                        None => {
                            refused = first_overflow.get();
                            Vec::new()
                        }
                    }
                } else if arm.name == "auto" {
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
        // the tier's tally after the prefill (misses the prefill paid to fill the pool)
        #[cfg(feature = "gpu")]
        let kv_prefill = engine.qwen4_kv_tally();
        #[cfg(feature = "gpu")]
        let vram_prefill = engine.device_allocation_peak_mib();
        #[cfg(not(feature = "gpu"))]
        let kv_prefill: Option<sm::KvTally> = None;
        #[cfg(not(feature = "gpu"))]
        let vram_prefill: Option<u64> = None;
        #[cfg(feature = "gpu")]
        if let Some((pos, ov)) = refused {
            let tally = engine.qwen4_kv_tally();
            note(&format!(
                "  REFUSED by the selection floor: pool_alloc's overflow counter tripped at position {pos} ({ov} events); no performance number from this run"
            ));
            return serde_json::json!({
                "kind": "refused",
                "chain": "device",
                "arm": arm.name,
                "kv_arm": kv_arm.to_string(),
                "name": name,
                "prompt_tokens": ids.len(),
                "first_overflow_position": pos,
                "overflow": ov,
                "tally": tally.map(|t| serde_json::json!({"misses": t.misses, "hits": t.hits, "overflow": t.overflow, "steps": t.steps})),
                "tier": kv_info,
                "load1_before": load_before,
                "at_start": at_start,
                "at_end": epoch_s(),
            });
        }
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
        let rss_now = rss_kib().0;
        // the tier's tally at the run's end and the allocator's mark over the run (item 579)
        #[cfg(feature = "gpu")]
        let kv_end = engine.qwen4_kv_tally();
        #[cfg(feature = "gpu")]
        let vram_peak = engine.device_allocation_peak_mib();
        #[cfg(not(feature = "gpu"))]
        let kv_end: Option<sm::KvTally> = None;
        #[cfg(not(feature = "gpu"))]
        let vram_peak: Option<u64> = None;
        let kv_col = |t: Option<sm::KvTally>, f: fn(&sm::KvTally) -> u64| t.as_ref().map(f);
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
            // ── THE KV TIER's columns (Orca item 579): the arm, the bytes, the hits and misses
            //    (the prefill's and the run's), the overflow counter, the allocator's mark ──
            "kv_arm": kv_arm.to_string(),
            "kv_tier": kv_info,
            "kv_misses_prefill": kv_col(kv_prefill, |t| t.misses),
            "kv_hits_prefill": kv_col(kv_prefill, |t| t.hits),
            "kv_miss_bytes_prefill": kv_col(kv_prefill, |t| t.miss_bytes),
            "kv_misses": kv_col(kv_end, |t| t.misses),
            "kv_hits": kv_col(kv_end, |t| t.hits),
            "kv_overflow": kv_col(kv_end, |t| t.overflow),
            "kv_steps": kv_col(kv_end, |t| t.steps),
            "kv_miss_bytes": kv_col(kv_end, |t| t.miss_bytes),
            "vram_peak_mib": vram_peak,
            "vram_prefill_peak_mib": vram_prefill,
            "rss_mib": (rss_now as f64 / 1024.0 * 10.0).round() / 10.0,
            "backend": if device {
                "the device kernels Vulkan (apeiron gpu, SPIR-V) on the RTX 3060; the host expert seam the CPU fastrow (apeiron row_dot_fast); the host seams on the box CPU"
            } else {
                "the CPU chain (the control): every stage on the host"
            },
        })
    };

    // ── the schedule: per repeat, per prompt, per arm — a fresh state for every run ────────
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for rep in 0..repeat {
        for (name, _, ids, expect) in &prompts {
            for arm in &arms {
                let mem = mem_avail_mib();
                let swap = swap_free_mib();
                if mem < floor_mib() || swap < SWAP_FREE_FLOOR_MIB {
                    note(&format!(
                        "FLOOR: MemAvailable {mem} MiB (floor {}), SwapFree {swap} MiB (floor {SWAP_FREE_FLOOR_MIB}) — stopping before {name} {} rep {rep}",
                        floor_mib(),
                        arm.name
                    ));
                    emit(
                        serde_json::json!({"kind": "floor", "mem_avail_mib": mem, "floor_mib": floor_mib(), "swap_free_mib": swap, "at": format!("{name} {} rep {rep}", arm.name)}),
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
                // ── THE TWO-BACKENDS CAPTURE (item 579): the first run through the capture position
                //    took it; every capture is compared here, head by head, against the reference ──
                #[cfg(feature = "gpu")]
                while let Some(cap) = engine.qwen4_kv_capture_take() {
                    use peregrine::serve::kv_twobackend::compare;
                    let heads = cap.nh;
                    let (layer, pos, npos) = (cap.layer, cap.pos, cap.positions());
                    let report = match compare(&cap) {
                        Ok(r) => serde_json::json!({
                            "max_dev_device_vs_ref": r.max_dev_device_vs_ref,
                            "max_dev_cpu_vs_ref": r.max_dev_cpu_vs_ref,
                            "max_dev_device_vs_cpu": r.max_dev_device_vs_cpu,
                            "min_row_scale": r.min_row_scale,
                            "max_bound": r.max_bound,
                            "all_within_bound": r.all_within_bound,
                            "heads": r.heads.iter().map(|h| serde_json::json!({
                                "head": h.head, "dev_device_vs_ref": h.dev_device_vs_ref,
                                "dev_cpu_vs_ref": h.dev_cpu_vs_ref, "dev_device_vs_cpu": h.dev_device_vs_cpu,
                                "row_scale": h.row_scale, "bound": h.bound, "within_bound": h.within_bound,
                            })).collect::<Vec<_>>(),
                        }),
                        Err(e) => serde_json::json!({"error": format!("{e:?}")}),
                    };
                    emit(serde_json::json!({
                        "kind": "twobackends",
                        "name": name,
                        "repeat": rep,
                        "layer": layer,
                        "pos": pos,
                        "heads": heads,
                        "positions": npos,
                        "backend_device": "apeiron gpu::nn::attn::sparse flash_partial + flash_combine (Vulkan, SPIR-V) on the RTX 3060",
                        "backend_cpu": "apeiron engine::KvState::attn_head_f32 (the f32_core::attn_core_f32_strided AVX2+FMA body, bit-identical to its scalar twin) over the Q32.32 cache interface",
                        "reference": "f64: the exact-integer DP4A scores, softmax and V mix in f64 over the same planes",
                        "bound": "per element: 2^-33 + sum_s p_s|v_s|.(2.gamma_(hd+2).D_s + 4.2^-24|sc_s-m| + 2^-33.I_s + 2e-7 + 4.2^-24) + gamma_(2n+4).sum_s p_s|v_s| (D_s the dot-magnitude term, I_s the Q32.32 interface magnitude, gamma_k = k.2^-24)",
                        "report": report,
                    }));
                    note(&format!(
                        "  two backends at layer {layer} pos {pos}: device vs ref {}, cpu vs ref {}, device vs cpu {} (row scale {}), bound {}",
                        report["max_dev_device_vs_ref"], report["max_dev_cpu_vs_ref"],
                        report["max_dev_device_vs_cpu"], report["min_row_scale"], report["max_bound"]
                    ));
                }
            }
        }
    }

    // ── THE PIN: every chunked run's first 16 greedy ids against the sequential run's ───────
    let mut pins_ok = 0usize;
    let mut pins_all = 0usize;
    for (name, _, _, _) in &prompts {
        let seq: Vec<&serde_json::Value> = rows
            .iter()
            .filter(|r| r["kind"] == "row" && r["name"] == *name && r["arm"] == "seq")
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
                .filter(|r| r["kind"] == "row" && r["name"] == *name && r["arm"] == arm.name)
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
    // ── THE PIN ACROSS TIERS (Orca item 579): every run of this arm against the `full` arm's
    //    row of the same prompt and repeat (`--kv-ref`, another process: the tier changes the
    //    recorded segments, so the arms never share a load) ────────────────────────────────
    if let Some(f) = &kv_ref {
        let text = std::fs::read_to_string(f).unwrap_or_default();
        let ref_rows: Vec<serde_json::Value> = text
            .lines()
            .filter_map(|l: &str| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|r| r["kind"] == "row")
            .collect();
        let n_ref = ref_rows.len();
        for r in rows.iter().filter(|r| r["kind"] == "row") {
            let same: Vec<&serde_json::Value> =
                ref_rows.iter().filter(|x| x["name"] == r["name"]).collect();
            let rep = r["repeat"].as_u64().unwrap_or(0) as usize;
            let Some(reference) = same.get(rep).or(same.first()) else {
                note(&format!(
                    "{}: no --kv-ref row for the prompt ({n_ref} reference rows)",
                    r["name"]
                ));
                continue;
            };
            let eq16 = r["first16"] == reference["first16"];
            let eqall = r["out_ids"] == reference["out_ids"];
            pins_all += 1;
            if eq16 {
                pins_ok += 1;
            }
            emit(serde_json::json!({
                "kind": "pin",
                "name": r["name"],
                "arm": r["arm"],
                "kv_arm": r["kv_arm"],
                "repeat": r["repeat"],
                "against": format!("{} (file {})", reference["kv_arm"].as_str().unwrap_or("full"), f.display()),
                "equal_first16": eq16,
                "equal_all_ids": eqall,
                "reference_first16": reference["first16"],
                "arm_first16": r["first16"],
            }));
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
