//! `bonsai25_bench` — Ternary-Bonsai-2.5-27B (the PrismML GGUF, a `qwen35` hybrid) on peregrine's
//! native path: load accounting, scored generation, determinism, and the matched prefill/decode
//! rows — ~256 and ~2K post-template input, a 128-token cap, greedy, one slot, a fresh state per
//! request, no prompt reuse, MTP OFF (the draft block is skipped by the loader; speculative
//! decoding is not wired natively).
//!
//! ```text
//! bonsai25_bench <model.gguf> <as-stored|q2|q4|q8|f16> <n_prompt[,n_prompt2]> <n_gen> <ctx> [--info] [--repeat N] [--parity FILE] [--nll FILE]
//! ```
//!
//! Every line on stdout is one JSON object; one load serves every `n_prompt` target; progress goes to stderr, prefixed `#`. The device
//! decode is selected the way every peregrine example selects it (`SERVEFOLD_GPU=1`, and
//! `DEC_SPLITK=65536` at this size); `--info` reports the bytes the device path would upload at
//! this carrier — per role, with the CPU face beside it — and nothing is claimed about fit
//! until those bytes are read against free VRAM. The loader builds the device face (`words`/`dm`)
//! only under a GPU flag: run `--info` with `SERVEFOLD_GPU_FACE=1` (the face is built and counted,
//! no device context is), otherwise the device column reads 0 and only the CPU face is real.
//!
//! The carrier `as-stored` is the PrismML fold served AS STORED (Orca item 523), and the only
//! carrier a folded GGUF loads under (anything else is refused by name): every folded tensor is
//! the file's own PQ2_0 blocks, the fold is applied to the activation by the forward's projection
//! dispatch — on apeiron's integer `engine::fwht_fixed` — and the direct ternary kernel reads the
//! codes — no un-fold, no carrier built.
//! The reference-runtime parity is the bench's control: `--parity FILE` writes the exact prompt
//! text, the generated ids and the text of the scored runs for the comparison.

use std::io::Write;
use std::time::Instant;

use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::zaya::template::{score, scored_prompts, visible};
use peregrine::serve::{Engine, GenParams, Precision};

fn note(s: &str) {
    let mut o = std::io::stderr().lock();
    let _ = writeln!(o, "# {s}");
}

fn emit(row: serde_json::Value) {
    println!("{row}");
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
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

/// The bytes a projection holds: the device face (`words` + `dm`) and the CPU face (everything
/// else), as `(device, cpu)`.
fn proj_bytes(p: &peregrine::serve::Proj) -> (u64, u64) {
    let dev = (p.words.len() + p.dm.len()) as u64 * 4;
    let cpu = (p.rowq.len() + p.rowq2.len() + p.rowq2s.len() + p.rown.len()) as u64
        + (p.dsb.len() + p.rowh.len() + p.dfr.len() + p.lofr.len()) as u64 * 2
        + (p.dmf.len() + p.cpu.len()) as u64 * 4
        + p.pq2.as_ref().map_or(0, |f| f.raw.len() as u64);
    (dev, cpu)
}

/// The chat prompt, thinking OFF, in the Qwen3 family shape the checkpoint's template uses:
/// ChatML turns, then the generation prompt with an empty think block.
fn render_chat(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

const FILLER: &str = "The quick brown fox jumps over the lazy dog while the quiet river winds \
through the valley and the old stone bridge carries the morning traffic into town. ";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(carrier), Some(np), Some(ng), Some(ctx)) = (
        args.first().cloned(),
        args.get(1).cloned(),
        args.get(2).cloned(),
        args.get(3).and_then(|v| v.parse::<usize>().ok()),
        args.get(4).and_then(|v| v.parse::<usize>().ok()),
    ) else {
        note("usage: bonsai25_bench <model.gguf> <as-stored|q2|q4|q8|f16> <n_prompt> <n_gen> <ctx> [--info] [--repeat N] [--parity FILE]");
        std::process::exit(64);
    };
    let prec = Precision::parse(&carrier).unwrap_or_else(|| {
        note(&format!("unknown carrier {carrier}"));
        std::process::exit(64);
    });
    // the post-template targets: one number or a comma list, all served by ONE load
    let nps: Vec<usize> = np
        .split(',')
        .filter_map(|v| v.trim().parse::<usize>().ok())
        .collect();
    let repeat: usize = flag(&args, "--repeat")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let parity = flag(&args, "--parity");
    if ctx > 0 {
        peregrine::serve::set_kv_cap(ctx);
    }
    let gpu_asked = std::env::var_os("SERVEFOLD_GPU").is_some();
    note(&format!(
        "loading {path} at {prec:?} (ctx {ctx}, SERVEFOLD_GPU={}{}), vram free {} MiB",
        if gpu_asked { "set" } else { "unset" },
        std::env::var("DEC_SPLITK")
            .map(|v| format!(", DEC_SPLITK={v}"))
            .unwrap_or_default(),
        vram_free_mib().unwrap_or(0)
    ));
    let t0 = Instant::now();
    let engine = Engine::load(&path, prec, 0);
    let load_s = t0.elapsed().as_secs_f64();
    let (rss, hwm) = rss_kib();
    let m = &engine.model;
    note(&format!(
        "loaded in {load_s:.1}s: {} layers, hidden {}, vocab {}, RSS {:.1} MiB (HWM {:.1}), vram free {} MiB",
        m.layers.len(),
        m.cfg.hidden,
        m.cfg.vocab,
        rss as f64 / 1024.0,
        hwm as f64 / 1024.0,
        vram_free_mib().unwrap_or(0)
    ));

    // ── the bytes, per role ──────────────────────────────────────────────────────────────────
    type RoleBytes = std::collections::BTreeMap<&'static str, (u64, u64, u64)>;
    let mut by_role: RoleBytes = Default::default();
    fn add(
        role: &'static str,
        p: &peregrine::serve::Proj,
        by_role: &mut std::collections::BTreeMap<&'static str, (u64, u64, u64)>,
    ) {
        let (d, c) = proj_bytes(p);
        let e = by_role.entry(role).or_default();
        e.0 += d;
        e.1 += c;
        e.2 += 1;
    }
    for l in &m.layers {
        if let Some(d) = &l.dn {
            add("dn.qkv", &d.qkv, &mut by_role);
            add("dn.z", &d.z, &mut by_role);
            add("dn.beta", &d.beta, &mut by_role);
            add("dn.alpha", &d.alpha, &mut by_role);
            add("dn.out", &d.out, &mut by_role);
        } else {
            add("attn.qkv", &l.qkv, &mut by_role);
            add("attn.o", &l.o, &mut by_role);
        }
        add("ffn.gateup", &l.gateup, &mut by_role);
        add("ffn.down", &l.down, &mut by_role);
    }
    add("embed", &m.embed, &mut by_role);
    if let Some(lm) = &m.lm {
        add("lm", lm, &mut by_role);
    }
    let (dev_total, cpu_total): (u64, u64) = by_role
        .values()
        .map(|v| (v.0, v.1))
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let roles: Vec<serde_json::Value> = by_role
        .iter()
        .map(|(k, (d, c, n))| serde_json::json!({"role": k, "n": n, "device_mib": (*d as f64 / 1048576.0 * 10.0).round() / 10.0, "cpu_mib": (*c as f64 / 1048576.0 * 10.0).round() / 10.0}))
        .collect();
    emit(serde_json::json!({
        "kind": "load",
        "gguf": path,
        "carrier": format!("{prec:?}"),
        "layers": m.layers.len(),
        "hidden": m.cfg.hidden,
        "vocab": m.cfg.vocab,
        "kv_cap": ctx,
        "load_s": (load_s * 100.0).round() / 100.0,
        "rss_mib": (rss as f64 / 1024.0 * 10.0).round() / 10.0,
        "rss_hwm_mib": (hwm as f64 / 1024.0 * 10.0).round() / 10.0,
        "device_face_mib": (dev_total as f64 / 1048576.0 * 10.0).round() / 10.0,
        "cpu_face_mib": (cpu_total as f64 / 1048576.0 * 10.0).round() / 10.0,
        "vram_free_mib_after_load": vram_free_mib(),
        "gpu_asked": gpu_asked,
        "roles": roles,
    }));
    if has(&args, "--info") {
        std::process::exit(0);
    }

    // ── generation ──────────────────────────────────────────────────────────────────────────
    let tok = tokenizer_for(&path);
    let eos = tok.eos_id();
    note(&format!(
        "tokenizer: {} ids, eos {:?}",
        tok.vocab_size(),
        eos
    ));
    let mut parity_out: Vec<serde_json::Value> = Vec::new();

    // --nll FILE: the teacher-forced control. The mean bits per token of a fixed text under the
    // loaded model, to be read beside the reference runtime's perplexity on the SAME text: a
    // coherent model sits near the reference, a broken load does not, and this needs no
    // generation to tell them apart.
    if let Some(f) = flag(&args, "--nll") {
        let text = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("--nll {f}: {e}"));
        let ids = tok.encode(&text);
        let t = Instant::now();
        let bits = engine.bits_per_token(&ids);
        emit(serde_json::json!({
            "kind": "nll",
            "text_file": f,
            "carrier": format!("{prec:?}"),
            "tokens": ids.len(),
            "bits_per_token": (bits * 1e4).round() / 1e4,
            "ppl": (2f64.powf(bits) * 100.0).round() / 100.0,
            "nats_per_token": (bits * std::f64::consts::LN_2 * 1e4).round() / 1e4,
            "s": (t.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        }));
    }

    // one request: fresh state per call (Engine::generate), timestamps per token
    let run = |name: &str,
               prompt: &str,
               max: usize,
               expect: Option<&peregrine::serve::zaya::template::Expect>|
     -> serde_json::Value {
        let ids = tok.encode(prompt);
        let p = GenParams {
            max_tokens: max,
            eos,
            ..GenParams::default()
        };
        let t0 = Instant::now();
        let mut stamps = Vec::new();
        let out = engine.generate_stream(&ids, &p, |_| {
            stamps.push(t0.elapsed().as_secs_f64());
            true
        });
        let wall = t0.elapsed().as_secs_f64();
        let ttft = stamps.first().copied().unwrap_or(wall);
        let n = out.len();
        let decode_s = stamps.last().map(|l| l - ttft).unwrap_or(0.0);
        let decode_tok_s = if n >= 2 {
            (n - 1) as f64 / decode_s
        } else {
            f64::NAN
        };
        let stopped_eos = eos.map(|e| out.last() == Some(&e)).unwrap_or(false);
        // the end-of-turn token is a stop, not text: decode the answer without it
        let text = if stopped_eos && n > 0 {
            tok.decode(&out[..n - 1])
        } else {
            tok.decode(&out)
        };
        let vis = visible(&text);
        let (strict, diag) = expect.map(|e| score(&vis, e)).unzip();
        let step_ms: Vec<f64> = stamps.windows(2).map(|w| (w[1] - w[0]) * 1e3).collect();
        let sorted = {
            let mut s = step_ms.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s
        };
        serde_json::json!({
            "kind": "row",
            "name": name,
            "carrier": format!("{prec:?}"),
            "gpu_asked": gpu_asked,
            "prompt_tokens": ids.len(),
            "out_tokens": n,
            "max_tokens": max,
            "wall_s": (wall * 1000.0).round() / 1000.0,
            "ttft_ms": (ttft * 1e3).round(),
            "prefill_tok_s": if ttft > 0.0 { (ids.len() as f64 / ttft * 10.0).round() / 10.0 } else { f64::NAN },
            "decode_s": (decode_s * 1000.0).round() / 1000.0,
            "decode_tok_s": if decode_tok_s.is_nan() { serde_json::Value::Null } else { serde_json::json!((decode_tok_s * 10.0).round() / 10.0) },
            "decode_step_ms_median": sorted.get(sorted.len() / 2).map(|v| (v * 10.0).round() / 10.0),
            "decode_step_ms_max": step_ms.iter().cloned().fold(0.0, f64::max).round(),
            "stopped_eos": stopped_eos,
            "answer_visible": vis,
            "out_text_full": text,
            "strict_pass": strict,
            "strict_diag": diag,
            "out_ids": format!("{out:?}"),
        })
    };

    // scored prompts (the item's three), each twice — the second run is the determinism control
    for fx in scored_prompts() {
        let prompt = render_chat(&fx.user);
        let r1 = run(fx.name, &prompt, ng, Some(&fx.expect));
        let r2 = run(fx.name, &prompt, ng, Some(&fx.expect));
        let det = r1["out_ids"] == r2["out_ids"];
        emit(serde_json::json!({"kind": "determinism", "name": fx.name, "identical_ids": det}));
        parity_out.push(serde_json::json!({"name": fx.name, "prompt": prompt, "out_ids": r1["out_ids"], "out_text_full": r1["out_text_full"], "answer_visible": r1["answer_visible"], "strict_pass": r1["strict_pass"]}));
        emit(r1);
        emit(r2);
    }

    // the matched rows: ~np post-template tokens (filler prose + the arithmetic question), a
    // fresh state per repeat, first-token and decode timed separately
    for &np in &nps {
        if np == 0 {
            continue;
        }
        let question = scored_prompts().remove(0).user;
        let mut filler = String::new();
        let prompt = loop {
            let p = render_chat(&format!("{filler}{question}"));
            if tok.encode(&p).len() >= np || filler.len() > 4_000_000 {
                break p;
            }
            filler.push_str(FILLER);
        };
        let ptoks = tok.encode(&prompt).len();
        note(&format!("~{np} fixture: {ptoks} post-template tokens"));
        let mut first: Option<serde_json::Value> = None;
        for rep in 0..repeat {
            let r = run(&format!("ctx{np}"), &prompt, ng, None);
            if first.is_none() {
                first = Some(r.clone());
            }
            emit(serde_json::json!({"repeat": rep, "row": r}));
        }
        if let Some(f) = first {
            parity_out.push(serde_json::json!({"name": format!("ctx{np}"), "prompt": prompt, "prompt_tokens": ptoks, "out_ids": f["out_ids"], "out_text_full": f["out_text_full"]}));
        }
    }
    let (rss2, hwm2) = rss_kib();
    emit(serde_json::json!({
        "kind": "end",
        "rss_mib": (rss2 as f64 / 1024.0 * 10.0).round() / 10.0,
        "rss_hwm_mib": (hwm2 as f64 / 1024.0 * 10.0).round() / 10.0,
        "vram_free_mib_end": vram_free_mib(),
    }));
    if let Some(file) = parity {
        let mut f = std::fs::File::create(&file).expect("parity file");
        let _ = writeln!(
            f,
            "{}",
            serde_json::json!({"gguf": path, "carrier": format!("{prec:?}"), "runs": parity_out})
        );
        note(&format!("parity written to {file}"));
    }
    let _ = std::io::stdout().flush();
    // the engine's Vulkan teardown behind live contexts segfaults at exit (qwen4_serve's note)
    std::process::exit(0);
}
