//! `zaya1` — the native ZAYA1 Q4 path, end to end: the streaming converter, the container
//! verifier, the self-test (cache control + GPU/CPU differential), single generations and the
//! benchmark with the item's scored prompts and ~256 / ~2K post-template lengths.
//!
//! Every line printed is one JSON object (progress lines go to stderr, prefixed `#`). Greedy, one
//! slot, no speculation, a fresh cache per request — there is no prompt reuse anywhere here.
//!
//! ```text
//! zaya1 convert start|shard|finish --src DIR --out FILE [--shard N] [--source-rev REV]
//! zaya1 info FILE
//! zaya1 verify FILE
//! zaya1 selftest FILE [--gpu] [--tok DIR]
//! zaya1 gen FILE --backend cpu|gpu --prompt TEXT [--max-new N] [--thinking] [--tok DIR] [--chunk N]
//! zaya1 bench FILE --backend cpu|gpu [--repeats 3] [--ctx 256,2048] [--max-new 128] [--tok DIR] [--chunk N]
//! zaya1 serve FILE --backend cpu|gpu [--addr 127.0.0.1:8423] [--ctx 4096] [--max 128] [--tok DIR] [--chunk N]
//! zaya1 mkreq --name arithmetic|format|coding [--stop S]... [--json-mode] [--max N] [--system TEXT]
//! zaya1 score --dir DIR        (chat-completion bodies DIR/<backend>-<mechanism>-<fixture>.{json,resp})
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use peregrine::serve::zaya::forward::Projections;
use peregrine::serve::zaya::serve::{Backend, ZayaServer};
use peregrine::serve::zaya::{convert, forward, generate, serve, template};
use peregrine::serve::zaya::{Face, Mat, ZayaWeights};
use peregrine::serve::Tokenizer;

/// The CPU reference of the selftest: (final hidden, logits, one decode step's hidden, its logits).
type CpuRef = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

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

fn flagu(args: &[String], name: &str, default: usize) -> usize {
    flag(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// The checkpoint (tokenizer) directory: --tok, else ZAYA_TOKENIZER_DIR. There is no default
/// path: the directory is a property of the machine, not of the checkout.
fn tok_dir(args: &[String]) -> Result<PathBuf, String> {
    flag(args, "--tok")
        .map(PathBuf::from)
        .or_else(|| std::env::var("ZAYA_TOKENIZER_DIR").ok().map(PathBuf::from))
        .ok_or_else(|| {
            "name the tokenizer directory with --tok DIR or ZAYA_TOKENIZER_DIR".to_string()
        })
}

fn tokenizer(args: &[String]) -> Tokenizer {
    let d = tok_dir(args).unwrap_or_else(|e| {
        note(&e);
        std::process::exit(64);
    });
    let t0 = Instant::now();
    let t = Tokenizer::from_file(&d.join("tokenizer.json").to_string_lossy());
    note(&format!(
        "tokenizer {} loaded in {:.2}s ({} ids)",
        d.display(),
        t0.elapsed().as_secs_f64(),
        t.vocab_size()
    ));
    t
}

fn rss() -> (u64, u64) {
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

fn ids_to_string(ids: &[usize]) -> String {
    format!("{ids:?}")
}

#[cfg(feature = "gpu")]
use peregrine::serve::zaya::gpu::ZayaGpu;

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).cloned().unwrap_or_default();
    let file = args.get(2).map(std::path::PathBuf::from);
    match cmd.as_str() {
        "convert" => {
            let sub = args.get(2).cloned().unwrap_or_default();
            let src = PathBuf::from(flag(&args, "--src").expect("--src DIR"));
            let out = PathBuf::from(flag(&args, "--out").expect("--out FILE"));
            let mut opts = convert::ConvertOpts {
                source_revision: flag(&args, "--source-rev").unwrap_or_else(|| "UNKNOWN".into()),
                ..Default::default()
            };
            if let Some(r) = flag(&args, "--rows-per-chunk") {
                opts.rows_per_chunk = r.parse().expect("--rows-per-chunk N");
            }
            let mut prog = |s: &str| note(s);
            let r = match sub.as_str() {
                "start" => convert::start(&src, &out, &opts).map(|_| ()),
                "shard" => {
                    let n: usize = flag(&args, "--shard").expect("--shard N").parse().expect("--shard N");
                    // --stream: the shard's bytes on stdin (a file on disk, or the download
                    // itself), hashed as they pass and never staged whole anywhere.
                    if has(&args, "--stream") {
                        convert::load_state(&out).and_then(|mut st| {
                            convert::convert_shard_stream(&mut st, &out, &src, n, std::io::stdin(), &opts, &mut prog)
                        })
                    } else {
                        convert::load_state(&out)
                            .and_then(|mut st| convert::convert_shard(&mut st, &out, &src, n, &opts, &mut prog))
                    }
                }
                "finish" => convert::load_state(&out)
                    .and_then(|mut st| convert::finish(&mut st, &out, &mut prog))
                    .map(|h| {
                        emit(serde_json::json!({"stage": "finished", "manifest_sha256": h, "out": out.display().to_string()}));
                    }),
                _ => Err("convert start|shard|finish".into()),
            };
            if let Err(e) = r {
                note(&format!("convert failed: {e}"));
                std::process::exit(1);
            }
        }
        "info" | "verify" => {
            let f = file.expect("FILE");
            let mut prog = |s: &str| note(s);
            let (m, mh) = convert::read_manifest(&f).unwrap_or_else(|e| {
                note(&e);
                std::process::exit(1);
            });
            if cmd == "verify" {
                if let Err(e) = convert::verify(&f, &mut prog) {
                    note(&format!("verify failed: {e}"));
                    std::process::exit(1);
                }
            }
            let mut max_rel = 0f32;
            let mut max_abs = 0f32;
            let mut checked = 0usize;
            for t in &m.tensors {
                if let Some(c) = &t.check {
                    checked += 1;
                    max_rel = max_rel.max(c.rel_rms);
                    max_abs = max_abs.max(c.max_abs_err);
                }
            }
            let flen = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
            emit(serde_json::json!({
                "stage": "info", "file": f.display().to_string(), "bytes": flen,
                "format": m.format, "version": m.version,
                "base": {"repo": m.base.repo, "revision": m.base.revision, "shards": m.base.shards},
                "converter": m.converter,
                "quant": m.quant,
                "config": m.config,
                "tensors": m.tensors.len(),
                "totals": m.totals,
                "layout_checks": {"charts": checked, "max_rel_rms": max_rel, "max_abs_err": max_abs},
                "manifest_sha256": mh,
            }));
        }
        "selftest" => {
            let f = file.expect("FILE");
            let want_gpu = has(&args, "--gpu");
            // --ref FILE: the CPU selftest writes its reference there; the GPU selftest reads it
            // instead of holding both faces (~10 GiB host) at once.
            let ref_file = flag(&args, "--ref");
            let face = if want_gpu && ref_file.is_some() {
                Face::Device
            } else if want_gpu {
                Face::Both
            } else {
                Face::Cpu
            };
            let t0 = Instant::now();
            let w = ZayaWeights::open(&f, face).unwrap_or_else(|e| {
                note(&format!("open: {e}"));
                std::process::exit(1);
            });
            note(&format!(
                "loaded {} ({face:?}) in {:.1}s: cpu face {:.1} MiB, {} f32 params, {} q4 params",
                f.display(),
                t0.elapsed().as_secs_f64(),
                w.cpu_face_bytes() as f64 / 1048576.0,
                w.totals().params_f32,
                w.totals().params_q4
            ));
            let tok = tokenizer(&args);
            let prompt = template::render_chat(template::ARITHMETIC_USER, false);
            let ids = tok.encode(&prompt);
            note(&format!("{} prompt tokens", ids.len()));
            let cap = ids.len() + 8;
            let mx = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max)
            };
            let rel = |a: &[f32], b: &[f32]| {
                let se: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
                    .sum();
                let sv: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
                (se / sv.max(1e-30)).sqrt()
            };
            // (1) cache control on the real weights — only when a CPU face is loaded
            let mut cpu_ref: Option<CpuRef> = None;
            if face != Face::Device {
                let mut ex = forward::CpuExec;
                let mut c1 = forward::ZayaCache::new(&w.cfg, cap);
                let whole = forward::forward(&w, &mut ex, &mut c1, &ids);
                let lg_whole = forward::logits(&w, &mut ex, &whole);
                let mut c2 = forward::ZayaCache::new(&w.cfg, cap);
                let mut step = Vec::new();
                for &t in &ids {
                    step = forward::forward(&w, &mut ex, &mut c2, &[t]);
                }
                let lg_step = forward::logits(&w, &mut ex, &step);
                let mut c3 = forward::ZayaCache::new(&w.cfg, cap);
                let mut mixed = Vec::new();
                for part in [&ids[..16], &ids[16..]] {
                    mixed = forward::forward(&w, &mut ex, &mut c3, part);
                }
                let lg_mixed = forward::logits(&w, &mut ex, &mixed);
                emit(serde_json::json!({
                    "stage": "selftest", "control": "cpu cache",
                    "prompt_tokens": ids.len(),
                    "whole_vs_step_max_abs": mx(&whole, &step), "whole_vs_step_rel_rms": rel(&whole, &step),
                    "whole_vs_mixed_max_abs": mx(&whole, &mixed),
                    "logits_whole_vs_step_max_abs": mx(&lg_whole, &lg_step),
                    "argmax_whole": forward::argmax(&lg_whole), "argmax_step": forward::argmax(&lg_step), "argmax_mixed": forward::argmax(&lg_mixed),
                    "token_whole": tok.decode(&[forward::argmax(&lg_whole)]),
                }));
                // one decode step from that token, to compare a decode step against the device
                let nt = forward::argmax(&lg_whole);
                let c5h = forward::forward(&w, &mut ex, &mut c1, &[nt]);
                let l5h = forward::logits(&w, &mut ex, &c5h);
                cpu_ref = Some((whole, lg_whole, c5h, l5h));
                if let Some(path) = &ref_file {
                    let (a, b, c, d) = cpu_ref.as_ref().unwrap();
                    let mut blob = Vec::new();
                    for v in a.iter().chain(b).chain(c).chain(d) {
                        blob.extend_from_slice(&v.to_le_bytes());
                    }
                    std::fs::write(path, &blob).unwrap_or_else(|e| {
                        note(&format!("write ref: {e}"));
                        std::process::exit(1);
                    });
                    note(&format!(
                        "wrote the CPU reference ({} bytes) to {}",
                        blob.len(),
                        path
                    ));
                }
                let (rss_kib, hwm_kib) = rss();
                emit(
                    serde_json::json!({"stage": "selftest", "backend": "cpu", "rss_kib": rss_kib, "hwm_kib": hwm_kib}),
                );
                if !want_gpu {
                    return;
                }
            }
            #[cfg(feature = "gpu")]
            {
                let mut prog = |s: &str| note(s);
                let t0 = Instant::now();
                let mut g = match ZayaGpu::new(&w, &mut prog) {
                    Ok(g) => g,
                    Err(e) => {
                        note(&format!("gpu: {e}"));
                        std::process::exit(2);
                    }
                };
                note(&format!(
                    "device upload took {:.1}s",
                    t0.elapsed().as_secs_f64()
                ));
                let (whole, lg_whole, c5h, l5h) = match &cpu_ref {
                    Some(r) => r.clone(),
                    None => {
                        let path = ref_file
                            .as_ref()
                            .expect("--ref FILE with --gpu on a device-only load");
                        let blob = std::fs::read(path).unwrap_or_else(|e| {
                            note(&format!("read ref: {e}"));
                            std::process::exit(1);
                        });
                        let f32s = |s: &[u8]| -> Vec<f32> {
                            s.chunks_exact(4)
                                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                                .collect()
                        };
                        let (h, rh) = (w.cfg.hidden, w.cfg.vocab);
                        if blob.len() != (2 * h + 2 * rh) * 4 {
                            note(&format!(
                                "ref file is {} bytes, expected {}",
                                blob.len(),
                                (2 * h + 2 * rh) * 4
                            ));
                            std::process::exit(1);
                        }
                        let it = f32s(&blob);
                        (
                            it[..h].to_vec(),
                            it[h..h + rh].to_vec(),
                            it[h + rh..2 * h + rh].to_vec(),
                            it[2 * h + rh..].to_vec(),
                        )
                    }
                };
                // per-projection differential on a deterministic activation: which matrices,
                // and how large, is the device/CPU gap
                if cpu_ref.is_some() {
                    let mut ex = forward::CpuExec;
                    let mut seed = 0x1234_5678_9abc_u64;
                    let mut rnd = || {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                    };
                    for mat in [
                        Mat::Qkvd(0),
                        Mat::O(0),
                        Mat::RouterDown(0),
                        Mat::ExpertGu(0, 0),
                        Mat::ExpertDown(0, 0),
                        Mat::Qkvd(39),
                        Mat::ExpertGu(37, 6),
                        Mat::Embed,
                    ] {
                        let (_, k) = mat.shape(&w.cfg);
                        let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
                        let yc = ex.gemv(&w, mat, &x);
                        let yg = g.gemv(&w, mat, &x);
                        emit(serde_json::json!({
                            "stage": "selftest", "control": "gemv", "mat": mat.tensor(), "k": k, "m": yc.len(),
                            "max_abs": mx(&yg, &yc), "rel_rms": rel(&yg, &yc),
                            "sample_cpu": &yc[..4], "sample_gpu": &yg[..4],
                        }));
                    }
                }
                if cpu_ref.is_some() {
                    let mut seed = 0x9e37_79b9u64;
                    let mut rnd = || {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                    };
                    let mut ex = forward::CpuExec;
                    // the BATCHED path (prefill): 38 rows at once, against the same rows one at a time
                    for mat in [
                        Mat::Qkvd(0),
                        Mat::O(0),
                        Mat::RouterDown(0),
                        Mat::ExpertGu(0, 0),
                        Mat::ExpertDown(0, 0),
                        Mat::Qkvd(39),
                    ] {
                        let (_, k) = mat.shape(&w.cfg);
                        let rows: Vec<Vec<f32>> =
                            (0..38).map(|_| (0..k).map(|_| rnd()).collect()).collect();
                        let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
                        let yc = ex.gemm(&w, mat, &refs);
                        let yg = g.gemm(&w, mat, &refs);
                        let y1: Vec<Vec<f32>> = rows.iter().map(|r| g.gemv(&w, mat, r)).collect();
                        let (mut mb, mut mr, mut mb1, mut mr1) = (0f32, 0f64, 0f32, 0f64);
                        for i in 0..38 {
                            mb = mb.max(mx(&yg[i], &yc[i]));
                            mr = mr.max(rel(&yg[i], &yc[i]));
                            mb1 = mb1.max(mx(&y1[i], &yc[i]));
                            mr1 = mr1.max(rel(&y1[i], &yc[i]));
                        }
                        emit(serde_json::json!({
                            "stage": "selftest", "control": "gemm", "mat": mat.tensor(), "b": 38, "k": k,
                            "batch_vs_cpu_max_abs": mb, "batch_vs_cpu_rel_rms": mr,
                            "single_vs_cpu_max_abs": mb1, "single_vs_cpu_rel_rms": mr1,
                        }));
                    }
                }
                let mut c4 = forward::ZayaCache::new(&w.cfg, cap);
                let hidden = w.cfg.hidden;
                let mut hg: Vec<Vec<f32>> = Vec::new();
                let gh = forward::forward_with_hook(
                    &w,
                    &mut g,
                    &mut c4,
                    &ids,
                    Some(&mut |_, h| {
                        hg.push(h[h.len() - hidden..].to_vec());
                    }),
                );
                // layer by layer, the same prompt on the CPU face: where do the backends part?
                if cpu_ref.is_some() {
                    let mut ex = forward::CpuExec;
                    let mut c7 = forward::ZayaCache::new(&w.cfg, cap);
                    let mut hc: Vec<Vec<f32>> = Vec::new();
                    forward::forward_with_hook(
                        &w,
                        &mut ex,
                        &mut c7,
                        &ids,
                        Some(&mut |_, h| {
                            hc.push(h[h.len() - hidden..].to_vec());
                        }),
                    );
                    let layer_rel: Vec<f64> = hc.iter().zip(&hg).map(|(a, b)| rel(b, a)).collect();
                    let layer_rms: Vec<f64> = hc
                        .iter()
                        .map(|a| {
                            (a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
                                / a.len() as f64)
                                .sqrt()
                        })
                        .collect();
                    emit(serde_json::json!({
                        "stage": "selftest", "control": "gpu vs cpu per layer",
                        "layer_rel_rms": layer_rel, "cpu_layer_rms": layer_rms,
                    }));
                }
                // the same prompt on the device, token at a time (the single-row path only)
                let mut c6 = forward::ZayaCache::new(&w.cfg, cap);
                let mut gstep = Vec::new();
                for &t in &ids {
                    gstep = forward::forward(&w, &mut g, &mut c6, &[t]);
                }
                emit(serde_json::json!({
                    "stage": "selftest", "control": "gpu batch vs gpu stepwise",
                    "prompt_tokens": ids.len(), "max_abs": mx(&gh, &gstep), "rel_rms": rel(&gh, &gstep),
                    "argmax_batch": forward::argmax(&forward::logits(&w, &mut g, &gh)),
                    "argmax_stepwise": forward::argmax(&forward::logits(&w, &mut g, &gstep)),
                }));
                let gl = forward::logits(&w, &mut g, &gh);
                // one decode step, from the same token the CPU side took
                let nt = forward::argmax(&lg_whole);
                let c5g = forward::forward(&w, &mut g, &mut c4, &[nt]);
                let l5g = forward::logits(&w, &mut g, &c5g);
                let top = |v: &[f32], n: usize| -> Vec<usize> {
                    let mut idx: Vec<usize> = (0..v.len()).collect();
                    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
                    idx.truncate(n);
                    idx
                };
                let (th, tg) = (top(&lg_whole, 5), top(&gl, 5));
                emit(serde_json::json!({
                    "stage": "selftest", "control": "gpu vs cpu", "device": g.device_name(),
                    "device_bytes": g.device_bytes, "prompt_tokens": ids.len(),
                    "hidden_max_abs": mx(&gh, &whole), "hidden_rel_rms": rel(&gh, &whole),
                    "logits_max_abs": mx(&gl, &lg_whole), "logits_rel_rms": rel(&gl, &lg_whole),
                    "argmax_cpu": forward::argmax(&lg_whole), "argmax_gpu": forward::argmax(&gl),
                    "top5_cpu": th, "top5_gpu": tg,
                    "decode_step_hidden_max_abs": mx(&c5g, &c5h), "decode_step_hidden_rel_rms": rel(&c5g, &c5h),
                    "decode_step_argmax_cpu": forward::argmax(&l5h), "decode_step_argmax_gpu": forward::argmax(&l5g),
                    "round_trips": g.round_trips, "bytes_up": g.bytes_up, "bytes_down": g.bytes_down,
                    "rss_kib": rss().0, "hwm_kib": rss().1,
                }));
            }
        }
        "serve" => {
            // The loopback, one-slot OpenAI-compatible arm. The artifact is hashed before it is
            // served, and the digest rides every response (system_fingerprint) and the identity line.
            let f = file.expect("FILE");
            let backend = flag(&args, "--backend").unwrap_or_else(|| "cpu".into());
            let gpu = backend == "gpu";
            let addr = flag(&args, "--addr").unwrap_or_else(|| "127.0.0.1:8423".into());
            let max_new = flagu(&args, "--max", 128);
            let chunk = flagu(&args, "--chunk", if gpu { 128 } else { 512 });
            let ctx = flagu(&args, "--ctx", 4096);
            let t0 = Instant::now();
            let srv = ZayaServer::open(
                &f,
                if gpu { Backend::Gpu } else { Backend::Cpu },
                &tok_dir(&args).unwrap_or_else(|e| {
                    note(&e);
                    std::process::exit(64);
                }),
                ctx,
                max_new,
                chunk,
                std::sync::Arc::new(|s: &str| note(s)),
            )
            .unwrap_or_else(|e| {
                note(&format!("serve: {e}"));
                std::process::exit(1);
            });
            note(&format!(
                "opened in {:.1}s: {} on {}, context {} tokens, default max_tokens {max_new}",
                t0.elapsed().as_secs_f64(),
                srv.model_id,
                srv.backend,
                srv.context_tokens
            ));
            if let Err(e) = serve::serve_zaya(std::sync::Arc::new(srv), &addr) {
                note(&format!("serve: {e}"));
                std::process::exit(1);
            }
        }
        "mkreq" => {
            // An OpenAI chat-completion request body for a scored fixture, with the fixture's
            // prompt verbatim: --name arithmetic|format|coding [--stop S]... [--json-mode] [--max N]
            // [--system TEXT] [--raw]. The endpoint script sends these bodies with curl.
            let name = flag(&args, "--name").expect("--name arithmetic|format|coding");
            let fx = template::scored_prompts()
                .into_iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| {
                    note(&format!("no fixture '{name}'"));
                    std::process::exit(64);
                });
            let mut msgs = vec![serde_json::json!({"role": "user", "content": fx.user})];
            if let Some(s) = flag(&args, "--system") {
                msgs.insert(0, serde_json::json!({"role": "system", "content": s}));
            }
            let mut req =
                serde_json::json!({"messages": msgs, "max_tokens": flagu(&args, "--max", 128)});
            let stops: Vec<String> = args
                .iter()
                .enumerate()
                .filter(|(_, a)| *a == "--stop")
                .filter_map(|(i, _)| args.get(i + 1).cloned())
                .collect();
            match stops.len() {
                0 => {}
                1 => req["stop"] = serde_json::Value::String(stops[0].clone()),
                _ => req["stop"] = serde_json::json!(stops),
            }
            if has(&args, "--json-mode") {
                req["response_format"] = serde_json::json!({"type": "json_object"});
            }
            println!("{req}");
        }
        "score" => {
            // Score saved chat-completion bodies with the SAME expected outputs the bench uses.
            // DIR/<backend>-<mechanism>-<fixture>.json, one body per file.
            let dir = flag(&args, "--dir").expect("--dir DIR");
            let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
                .unwrap_or_else(|e| {
                    note(&format!("--dir {dir}: {e}"));
                    std::process::exit(66);
                })
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "json" || x == "resp"))
                .collect();
            paths.sort();
            let fixtures = template::scored_prompts();
            for p in paths {
                let stem = p
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                let name = stem.rsplit('-').next().unwrap_or("").to_string();
                let Some(fx) = fixtures.iter().find(|f| f.name == name) else {
                    note(&format!("{}: no fixture '{name}'", p.display()));
                    continue;
                };
                let body = std::fs::read_to_string(&p).unwrap_or_default();
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) else {
                    note(&format!("{}: not a JSON body (skipped)", p.display()));
                    continue;
                };
                let content = v
                    .pointer("/choices/0/message/content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("");
                let (pass, diag) = template::score(content.trim(), &fx.expect);
                emit(serde_json::json!({
                    "kind": "served",
                    "file": stem,
                    "name": fx.name,
                    "backend": v.pointer("/x_item523/backend"),
                    "mechanism": v.pointer("/x_item523/mechanism"),
                    "finish_reason": v.pointer("/choices/0/finish_reason"),
                    "strict_pass": pass,
                    "strict_diag": diag,
                    "content": content,
                    "usage": v.get("usage"),
                    "ttft_ms": v.pointer("/x_item523/ttft_ms"),
                    "decode_tok_s": v.pointer("/x_item523/decode_tok_s"),
                    "system_fingerprint": v.get("system_fingerprint"),
                }));
            }
        }
        "tokens" => {
            // The native template + tokenizer, id by id — for a token-by-token diff against
            // the reference tokenizer (the parity check behind the 38/35 counts).
            let tok = tokenizer(&args);
            let p = flag(&args, "--prompt").unwrap_or_else(|| template::ARITHMETIC_USER.into());
            let s = template::render_chat(&p, has(&args, "--thinking"));
            let ids = tok.encode(&s);
            let pieces: Vec<String> = ids.iter().map(|&i| tok.decode(&[i])).collect();
            emit(
                serde_json::json!({"count": ids.len(), "prompt": s, "ids": ids, "pieces": pieces}),
            );
        }
        "gen" | "bench" => {
            let f = file.expect("FILE");
            let backend = flag(&args, "--backend").unwrap_or_else(|| "cpu".into());
            let gpu = backend == "gpu";
            let max_new = flagu(&args, "--max-new", 128);
            let default_chunk = if gpu { 128 } else { 512 };
            let chunk = flagu(&args, "--chunk", default_chunk);
            let face = if gpu { Face::Device } else { Face::Cpu };
            let t0 = Instant::now();
            let w = ZayaWeights::open(&f, face).unwrap_or_else(|e| {
                note(&format!("open: {e}"));
                std::process::exit(1);
            });
            note(&format!(
                "loaded {} ({face:?}) in {:.1}s; cpu face {:.1} MiB",
                f.display(),
                t0.elapsed().as_secs_f64(),
                w.cpu_face_bytes() as f64 / 1048576.0
            ));
            let tok = tokenizer(&args);
            let mut ex_cpu = forward::CpuExec;
            #[cfg(feature = "gpu")]
            let mut ex_gpu: Option<ZayaGpu> = None;
            #[cfg(not(feature = "gpu"))]
            let mut ex_gpu: Option<()> = None;
            if gpu {
                #[cfg(feature = "gpu")]
                {
                    let mut prog = |s: &str| note(s);
                    let t0 = Instant::now();
                    let g = ZayaGpu::new(&w, &mut prog).unwrap_or_else(|e| {
                        note(&format!("gpu: {e}"));
                        std::process::exit(2);
                    });
                    note(&format!(
                        "device upload took {:.1}s, {:.1} MiB on {}",
                        t0.elapsed().as_secs_f64(),
                        g.device_bytes as f64 / 1048576.0,
                        g.device_name()
                    ));
                    ex_gpu = Some(g);
                }
                #[cfg(not(feature = "gpu"))]
                {
                    note("--backend gpu needs the `gpu` feature");
                    std::process::exit(2);
                }
            }
            // one boxed executor so the loops below are written once
            let mut ex: Box<dyn forward::Projections> = match (&mut ex_gpu, gpu) {
                #[cfg(feature = "gpu")]
                (Some(g), true) => Box::new(ProxyGpu(g)),
                _ => Box::new(ProxyCpu(&mut ex_cpu)),
            };
            let backend_name = ex.name().to_string();
            let cap = 64
                + if cmd == "gen" {
                    flag(&args, "--prompt")
                        .map(|p| {
                            tok.encode(&template::render_chat(&p, has(&args, "--thinking")))
                                .len()
                        })
                        .unwrap_or(0)
                        + max_new
                } else {
                    flag(&args, "--ctx")
                        .map(|c| {
                            c.split(',')
                                .filter_map(|v| v.parse::<usize>().ok())
                                .max()
                                .unwrap_or(256)
                        })
                        .unwrap_or(256)
                        + max_new
                };
            let mut cache = forward::ZayaCache::new(&w.cfg, cap.max(64));
            let row = |g: &generate::Generation,
                       kind: &str,
                       name: &str,
                       strict: Option<(bool, String)>,
                       lenient: Option<String>,
                       repeat: usize| {
                let vis = template::visible(&g.text);
                emit(serde_json::json!({
                    "kind": kind, "name": name, "repeat": repeat, "backend": backend_name,
                    "prompt_tokens": g.prompt_tokens, "out_tokens": g.out_tokens.len(), "decode_steps": g.decode_steps,
                    "stopped_eos": g.stopped_eos, "prefill_chunk": g.prefill_chunk,
                    "prefill_s": g.prefill_s, "prefill_tok_s": g.prefill_tok_s(),
                    "decode_s": g.decode_s, "decode_tok_s": g.decode_tok_s(),
                    "ttft_ms": g.ttft_s * 1e3, "first_visible_ms": g.first_visible_s.map(|v| v * 1e3),
                    "decode_step_ms_median": median(&g.step_ms),
                    "decode_step_ms_max": g.step_ms.iter().cloned().fold(0.0, f64::max),
                    "round_trips": g.round_trips, "answer_visible": vis,
                    "strict_pass": strict.as_ref().map(|s| s.0),
                    "strict_diag": strict.as_ref().map(|s| s.1.clone()),
                    "lenient": lenient, "out_ids": ids_to_string(&g.out_tokens),
                }));
            };
            if cmd == "gen" {
                let p = flag(&args, "--prompt").unwrap_or_else(|| template::ARITHMETIC_USER.into());
                let ids = tok.encode(&template::render_chat(&p, has(&args, "--thinking")));
                let g = generate::greedy(
                    &w,
                    ex.as_mut(),
                    &mut cache,
                    &ids,
                    max_new,
                    chunk,
                    Some(&tok),
                    None,
                );
                let vis = template::visible(&g.text);
                let sc = template::scored_prompts().into_iter().find(|s| s.user == p);
                let strict = sc.as_ref().map(|s| template::score(&vis, &s.expect));
                row(
                    &g,
                    "gen",
                    "prompt",
                    strict,
                    template::lenient_json(&vis).map(|v| v.to_string()),
                    0,
                );
                let (rss_kib, hwm_kib) = rss();
                emit(
                    serde_json::json!({"stage": "done", "backend": backend_name, "rss_kib": rss_kib, "hwm_kib": hwm_kib,
                    "cpu_face_bytes": w.cpu_face_bytes(), "cache_bytes": cache.bytes()}),
                );
                return;
            }
            let repeats = flagu(&args, "--repeats", 3);
            let ctxs: Vec<usize> = flag(&args, "--ctx")
                .map(|c| {
                    c.split(',')
                        .filter_map(|v| v.parse::<usize>().ok())
                        .collect()
                })
                .unwrap_or_else(|| vec![256, 2048]);
            let scored = template::scored_prompts();
            let mut longs = Vec::new();
            for &c in &ctxs {
                let (user, n) = template::long_prompt(&tok, c, template::ARITHMETIC_USER);
                let ids = tok.encode(&template::render_chat(&user, false));
                note(&format!("length fixture target {c}: {n} prompt tokens"));
                longs.push((c, ids));
            }
            let mut passes = vec![0usize; scored.len()];
            for r in 0..repeats {
                for (i, s) in scored.iter().enumerate() {
                    let ids = tok.encode(&template::render_chat(&s.user, false));
                    let g = generate::greedy(
                        &w,
                        ex.as_mut(),
                        &mut cache,
                        &ids,
                        max_new,
                        chunk,
                        Some(&tok),
                        None,
                    );
                    let vis = template::visible(&g.text);
                    let strict = template::score(&vis, &s.expect);
                    if strict.0 {
                        passes[i] += 1;
                    }
                    row(
                        &g,
                        "scored",
                        s.name,
                        Some(strict),
                        template::lenient_json(&vis).map(|v| v.to_string()),
                        r,
                    );
                }
                for (c, ids) in &longs {
                    let g = generate::greedy(
                        &w,
                        ex.as_mut(),
                        &mut cache,
                        ids,
                        max_new,
                        chunk,
                        Some(&tok),
                        None,
                    );
                    let vis = template::visible(&g.text);
                    let strict = template::score(&vis, &scored[0].expect);
                    row(
                        &g,
                        "length",
                        &format!("ctx{c}"),
                        Some(strict),
                        template::lenient_json(&vis).map(|v| v.to_string()),
                        r,
                    );
                }
            }
            let (rss_kib, hwm_kib) = rss();
            emit(
                serde_json::json!({"stage": "done", "backend": backend_name, "repeats": repeats,
                "strict_passes": scored.iter().enumerate().map(|(i, s)| (s.name, passes[i])).collect::<std::collections::BTreeMap<_, _>>(),
                "cpu_face_bytes": w.cpu_face_bytes(), "cache_bytes": cache.bytes(),
                "max_new": max_new, "chunk": chunk, "rss_kib": rss_kib, "hwm_kib": hwm_kib,
                "round_trips_total": ex.round_trips()}),
            );
        }
        _ => {
            eprintln!("zaya1 convert start|shard|finish | info | verify | selftest | gen | bench — see the file header");
            std::process::exit(64);
        }
    }
}

fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    Some(s[s.len() / 2])
}

/// A `&mut` adapter so the bench can hold one boxed executor over either backend.
struct ProxyCpu<'a>(&'a mut forward::CpuExec);
impl forward::Projections for ProxyCpu<'_> {
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32> {
        self.0.gemv(w, mat, x)
    }
    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        self.0.gemm(w, mat, xs)
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
}

#[cfg(feature = "gpu")]
struct ProxyGpu<'a>(&'a mut ZayaGpu);
#[cfg(feature = "gpu")]
impl forward::Projections for ProxyGpu<'_> {
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32> {
        self.0.gemv(w, mat, x)
    }
    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        self.0.gemm(w, mat, xs)
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn round_trips(&self) -> u64 {
        self.0.round_trips()
    }
}
