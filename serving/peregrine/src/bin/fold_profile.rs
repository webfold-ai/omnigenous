//! Unsloth-simple CLI for one-pass MoE fold capture, corpus mixing/unfolding,
//! planning (REAP saliency tiering + ridge layer-ahead heads + `.wfprof` sidecar),
//! held-out evaluation, and fail-closed serving verification.

use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::model::{
    begin_capture_session, begin_trace_capture, capture_begin_trajectory, compute_file_sha256,
    detect_quant_tag, finish_capture_session, finish_trace_capture, fit_route_heads, hex_encode,
    peak_rss_bytes, replan_all_layers, replan_layer, route_heads_to_sfhead01, tier_caps,
    tier_counters_reset, trace_capture_begin_trajectory, EvalRouteRecord, FoldShard,
    LayerProfileState, PrefillRequestTally, TierOpts, TierWeightMode, WfProfile,
    DEFAULT_COUNTLM_ORDER, FORMAT_CARRIER_NAMES, TIER_CACHE_HITS, TIER_FETCHES,
    TIER_FETCH_MISSES, TIER_PREFETCH_HITS, TIER_PREFETCH_READS, TIER_PREFETCH_WASTED,
};
use peregrine::serve::{Engine, GenParams, Precision};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write as _;
use std::time::Instant;

const QWEN4_EXPERT_BYTES_DEFAULT: u64 = 1_966_080;

fn usage() -> ! {
    eprintln!(
        "fold-profile — one-pass MoE serving profile & corpus-as-a-dial CLI\n\n\
         Subcommands:\n\
           capture      --model <gguf> --corpus <jsonl|txt> --corpus-id <id> --out <shard.wfshard>\n\
                        [--quant-tag <tag>] [--max-trajs N] [--max-tokens-per-traj T]\n\
                        [--chunk 64] [--prefill-rows 256] [--order 4] [--prec q4]\n\
           mix          --out <out.wfshard> --corpus-id <id> <w1>:<shard1> [<w2>:<shard2> ...]\n\
           unfold       --from <combined.wfshard> --subtract <sub.wfshard> --out <out.wfshard>\n\
                        [--corpus-id <id>]\n\
           verify-equal <a.wfshard> <b.wfshard>\n\
           plan         --shard <in.wfshard> --out <model.wfprof> [--mode saliency|count|hybrid:N]\n\
                        [--lambda 10.0] [--heads-f16] [--moe-dff 512] [--cold-bound 500]\n\
                        [--export-tally <tally.txt>] [--export-heads <heads.sfhead>]\n\
           eval         --model <gguf> --heldout <jsonl|txt> --profile <model.wfprof> --shard <cal.wfshard>\n\
                        [--mixed-profile <mix.wfprof>] [--caps 26,64,120] [--max-trajs N]\n\
                        [--max-tokens-per-traj T] [--chunk 64] [--prefill-rows 256]\n\
                        [--replan-alpha 0.5] [--lambdas 0.1,1,10,100] [--prec q4]\n\
           inspect      <file.wfshard|file.wfprof>\n\
           verify-serve --model <gguf> --profile <model.wfprof> --prompt-file <txt>\n\
                        [--gen-tokens 16] [--tier-bytes 52428800] [--chunk 64] [--prefill-rows 256] [--prec q4]"
    );
    std::process::exit(2);
}

fn take_opt(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn require_opt(args: &[String], flag: &str) -> String {
    take_opt(args, flag).unwrap_or_else(|| {
        eprintln!("missing required flag {flag}");
        usage();
    })
}

fn parse_prec(s: Option<String>) -> Precision {
    match s.as_deref() {
        Some("q4") | None => Precision::Q4,
        Some("q8") => Precision::Q8,
        Some("q2") => Precision::Q2,
        Some("f16") => Precision::F16,
        Some(other) => panic!("unknown --prec {other} (expected f16|q8|q4|q2)"),
    }
}

/// Minimal dependency-free JSON string extractor supporting escapes and `\uXXXX` surrogate pairs.
fn extract_json_string_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = line[search_from..].find(&needle) {
        let idx = search_from + rel;
        let after_key = idx + needle.len();
        let rest = line[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(after_quote) = val.strip_prefix('"') {
                return decode_json_string(after_quote);
            }
            return None;
        }
        search_from = after_key;
    }
    None
}

fn decode_json_string(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let u1 = read_hex4(&mut chars)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if chars.next() == Some('\\') && chars.next() == Some('u') {
                            let u2 = read_hex4(&mut chars)?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp = 0x10000
                                    + (((u32::from(u1) - 0xD800) << 10)
                                        | (u32::from(u2) - 0xDC00));
                                if let Some(c) = char::from_u32(cp) {
                                    out.push(c);
                                }
                            }
                        }
                    } else if let Some(c) = char::from_u32(u32::from(u1)) {
                        out.push(c);
                    }
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

fn read_hex4<I: Iterator<Item = char>>(it: &mut I) -> Option<u16> {
    let mut val = 0u16;
    for _ in 0..4 {
        let d = it.next()?.to_digit(16)? as u16;
        val = (val << 4) | d;
    }
    Some(val)
}

#[derive(Clone, Debug)]
struct TrajectoryText {
    prompt: String,
    full: String,
}

fn read_trajectories(path: &str, max_trajs: usize) -> Vec<TrajectoryText> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read corpus {path}: {e}"));
    let mut out = Vec::new();
    if !path.ends_with(".jsonl") && !raw.trim_start().starts_with('{') {
        out.push(TrajectoryText {
            prompt: raw.clone(),
            full: raw,
        });
        return out;
    }
    for (line_no, line) in raw.lines().enumerate() {
        if out.len() >= max_trajs {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let prompt = extract_json_string_field(t, "prompt")
            .or_else(|| extract_json_string_field(t, "question"))
            .unwrap_or_default();
        let response = extract_json_string_field(t, "response")
            .or_else(|| extract_json_string_field(t, "response_text"))
            .or_else(|| extract_json_string_field(t, "completion"))
            .or_else(|| extract_json_string_field(t, "answer"))
            .unwrap_or_default();
        let full = extract_json_string_field(t, "full_text")
            .or_else(|| extract_json_string_field(t, "text"))
            .unwrap_or_else(|| {
                if !prompt.is_empty() && !response.is_empty() {
                    format!("{prompt}\n{response}")
                } else if !prompt.is_empty() {
                    prompt.clone()
                } else {
                    response.clone()
                }
            });
        if full.is_empty() {
            panic!("corpus {path} line {}: could not extract trajectory text", line_no + 1);
        }
        let prompt_clean = if prompt.is_empty() {
            full.clone()
        } else {
            prompt
        };
        out.push(TrajectoryText {
            prompt: prompt_clean,
            full,
        });
    }
    assert!(!out.is_empty(), "corpus {path} yielded 0 trajectories");
    out
}

fn cmd_capture(args: &[String]) {
    let model_path = require_opt(args, "--model");
    let corpus_path = require_opt(args, "--corpus");
    let corpus_id = require_opt(args, "--corpus-id");
    let out_path = require_opt(args, "--out");
    let quant_tag = take_opt(args, "--quant-tag").unwrap_or_else(|| detect_quant_tag(&model_path));
    let max_trajs: usize = take_opt(args, "--max-trajs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let max_tokens_per_traj: usize = take_opt(args, "--max-tokens-per-traj")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let chunk: usize = take_opt(args, "--chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let prefill_rows: usize = take_opt(args, "--prefill-rows")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let order: usize = take_opt(args, "--order")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_COUNTLM_ORDER);
    let prec = parse_prec(take_opt(args, "--prec"));

    let t_hash = Instant::now();
    let weights_sha256 = compute_file_sha256(&model_path)
        .unwrap_or_else(|e| panic!("sha256({model_path}): {e}"));
    println!(
        "[capture] model={} sha256={} quant={} ({:.2} s)",
        model_path,
        hex_encode(&weights_sha256),
        quant_tag,
        t_hash.elapsed().as_secs_f64()
    );

    let t_load = Instant::now();
    let engine = Engine::load_qwen4_with_profile(&model_path, prec, None, None)
        .unwrap_or_else(|e| panic!("load {model_path}: {e}"));
    let cfg = engine.config();
    println!(
        "[capture] loaded layers={} experts={} top_k={} hidden={} in {:.2} s · peak_rss={:.2} GiB",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        t_load.elapsed().as_secs_f64(),
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );

    let tk = tokenizer_for(&model_path);
    let trajs = read_trajectories(&corpus_path, max_trajs);
    let mut tok_trajs: Vec<Vec<usize>> = Vec::with_capacity(trajs.len());
    for tr in &trajs {
        let mut ids = tk.encode(&tr.full);
        if ids.len() > max_tokens_per_traj {
            ids.truncate(max_tokens_per_traj);
        }
        if !ids.is_empty() {
            tok_trajs.push(ids);
        }
    }
    let total_tokens: usize = tok_trajs.iter().map(Vec::len).sum();
    println!(
        "[capture] corpus={corpus_id} trajectories={} tokens={total_tokens} chunk={chunk} prefill_rows={prefill_rows}",
        tok_trajs.len()
    );

    let shard = FoldShard::new(
        weights_sha256,
        quant_tag,
        corpus_id,
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        order,
    );
    begin_capture_session(shard);

    let t_all = Instant::now();
    let mut total_chunks = 0usize;
    for (ti, toks) in tok_trajs.iter().enumerate() {
        let t_tr = Instant::now();
        capture_begin_trajectory(toks.len());
        let _logits = engine.prefill_qwen4_chunked(toks, chunk, prefill_rows);
        let n_chunks = toks.len().div_ceil(prefill_rows.max(chunk).max(1));
        total_chunks += n_chunks;
        let dt = t_tr.elapsed().as_secs_f64().max(1e-9);
        println!(
            "  [traj {}/{}] tokens={} chunks={} in {:.2} s ({:.2} tok/s, {:.2} s/chunk)",
            ti + 1,
            tok_trajs.len(),
            toks.len(),
            n_chunks,
            dt,
            toks.len() as f64 / dt,
            dt / n_chunks as f64
        );
        let _ = std::io::stdout().flush();
    }
    let total_dt = t_all.elapsed().as_secs_f64().max(1e-9);
    let shard = finish_capture_session().expect("capture session active");
    let (bytes, shard_sha) = shard
        .save(&out_path)
        .unwrap_or_else(|e| panic!("save {out_path}: {e}"));
    println!(
        "[capture] DONE tokens={} in {:.2} s = {:.2} tok/s ({:.2} s/chunk) · shard={} ({bytes} B, sha256={}) · peak_rss={:.2} GiB",
        total_tokens,
        total_dt,
        total_tokens as f64 / total_dt,
        total_dt / total_chunks.max(1) as f64,
        out_path,
        hex_encode(&shard_sha),
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );
}

fn cmd_mix(args: &[String]) {
    let out_path = require_opt(args, "--out");
    let corpus_id = require_opt(args, "--corpus-id");
    let mut items_spec = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--out" || args[i] == "--corpus-id" {
            i += 2;
        } else {
            items_spec.push(args[i].clone());
            i += 1;
        }
    }
    if items_spec.is_empty() {
        usage();
    }
    let mut loaded: Vec<(i64, FoldShard)> = Vec::new();
    for spec in &items_spec {
        let (w_str, path) = spec
            .split_once(':')
            .unwrap_or_else(|| panic!("expected <weight>:<shard_path>, got {spec:?}"));
        let weight: i64 = w_str
            .parse()
            .unwrap_or_else(|_| panic!("bad integer weight in {spec:?}"));
        let shard = FoldShard::load(path).unwrap_or_else(|e| panic!("load {path}: {e}"));
        loaded.push((weight, shard));
    }
    let refs: Vec<(i64, &FoldShard)> = loaded.iter().map(|(w, s)| (*w, s)).collect();
    let mixed = FoldShard::mix(&refs, &corpus_id).unwrap_or_else(|e| panic!("mix failed: {e}"));
    let (bytes, sum) = mixed
        .save(&out_path)
        .unwrap_or_else(|e| panic!("save {out_path}: {e}"));
    println!(
        "[mix] corpus_id={} trajs={} tokens={} bytes={bytes} sha256={}",
        mixed.corpus_id,
        mixed.trajectory_count,
        mixed.token_count,
        hex_encode(&sum)
    );
}

fn cmd_unfold(args: &[String]) {
    let from_path = require_opt(args, "--from");
    let sub_path = require_opt(args, "--subtract");
    let out_path = require_opt(args, "--out");
    let mut combined = FoldShard::load(&from_path).unwrap_or_else(|e| panic!("load {from_path}: {e}"));
    let sub = FoldShard::load(&sub_path).unwrap_or_else(|e| panic!("load {sub_path}: {e}"));
    combined
        .unfold(&sub)
        .unwrap_or_else(|e| panic!("unfold failed: {e}"));
    if let Some(cid) = take_opt(args, "--corpus-id") {
        combined.corpus_id = cid;
    }
    let (bytes, sum) = combined
        .save(&out_path)
        .unwrap_or_else(|e| panic!("save {out_path}: {e}"));
    println!(
        "[unfold] corpus_id={} trajs={} tokens={} bytes={bytes} sha256={}",
        combined.corpus_id,
        combined.trajectory_count,
        combined.token_count,
        hex_encode(&sum)
    );
}

fn cmd_verify_equal(args: &[String]) {
    if args.len() != 2 {
        usage();
    }
    let a = FoldShard::load(&args[0]).unwrap_or_else(|e| panic!("load {}: {e}", args[0]));
    let b = FoldShard::load(&args[1]).unwrap_or_else(|e| panic!("load {}: {e}", args[1]));
    match FoldShard::verify_equal(&a, &b) {
        Ok(()) => {
            println!(
                "[verify-equal] IDENTICAL across all 6 folds & canonical bytes · sha256={}",
                hex_encode(&a.canonical_sha256())
            );
        }
        Err(e) => {
            eprintln!("[verify-equal] DIVERGED: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_plan(args: &[String]) {
    let shard_path = require_opt(args, "--shard");
    let out_path = require_opt(args, "--out");
    let mode_str = take_opt(args, "--mode").unwrap_or_else(|| "saliency".to_string());
    let mode = TierWeightMode::parse(&mode_str).unwrap_or_else(|e| panic!("{e}"));
    let lambda: f64 = take_opt(args, "--lambda")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    let heads_f16 = has_flag(args, "--heads-f16");
    let moe_dff: usize = take_opt(args, "--moe-dff")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let cold_bound: i64 = take_opt(args, "--cold-bound")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);

    let shard = FoldShard::load(&shard_path).unwrap_or_else(|e| panic!("load {shard_path}: {e}"));
    let (prof, ridge_rep, cold) =
        WfProfile::from_shard(&shard, mode, lambda, heads_f16, moe_dff, cold_bound)
            .unwrap_or_else(|e| panic!("plan failed: {e}"));
    let bytes = prof
        .save(&out_path)
        .unwrap_or_else(|e| panic!("save {out_path}: {e}"));

    let mut hist = [0usize; 4];
    for lc in &cold {
        let h = lc.carrier_histogram();
        for i in 0..4 {
            hist[i] += h[i];
        }
    }
    println!(
        "[plan] sidecar={out_path} bytes={bytes} ({:.2} MiB) · weights_sha256={} · quant={} · mode={} · lambda={lambda} · heads_f16={heads_f16}",
        bytes as f64 / (1024.0 * 1024.0),
        hex_encode(&prof.weights_sha256),
        prof.quant_tag,
        prof.weight_mode.label(),
    );
    println!(
        "[plan] ridge pairs={} mean_nonzero_var_experts={:.1}/{} mean_eff_rank_df={:.2}",
        ridge_rep.pairs.len(),
        ridge_rep.mean_nonzero_var,
        prof.n_experts,
        ridge_rep.mean_eff_rank_df
    );
    println!(
        "[plan] cold format histogram (choose_expert_format + Lloyd act2): f16={} q8={} q4={} q2={}",
        hist[0], hist[1], hist[2], hist[3]
    );
    if let Some(lc0) = cold.first() {
        let bottom3: Vec<String> = lc0
            .prune_order
            .iter()
            .take(3)
            .map(|(e, s)| format!("e{e}:{s:.4}"))
            .collect();
        let top3: Vec<String> = lc0
            .prune_order
            .iter()
            .rev()
            .take(3)
            .map(|(e, s)| format!("e{e}:{s:.4}"))
            .collect();
        println!(
            "[plan] layer 0 lloyd_ppm(q8={},q4={},q2={}) · prune-first=[{}] · highest-reap=[{}]",
            lc0.lloyd_q8_ppm,
            lc0.lloyd_q4_ppm,
            lc0.lloyd_q2_ppm,
            bottom3.join(", "),
            top3.join(", "),
        );
    }

    if let Some(tally_path) = take_opt(args, "--export-tally") {
        let traffic = prof.tier_traffic(None);
        let mut txt = format!("{} {}\n", prof.n_layers, prof.n_experts);
        for (l, row) in traffic.iter().enumerate() {
            for (e, &c) in row.iter().enumerate() {
                if c > 0 {
                    txt.push_str(&format!("{l} {e} {c}\n"));
                }
            }
        }
        std::fs::write(&tally_path, txt).unwrap_or_else(|e| panic!("write {tally_path}: {e}"));
        println!("[plan] exported tally to {tally_path}");
    }
    if let Some(heads_path) = take_opt(args, "--export-heads") {
        let hb = route_heads_to_sfhead01(&prof.heads);
        std::fs::write(&heads_path, &hb).unwrap_or_else(|e| panic!("write {heads_path}: {e}"));
        println!("[plan] exported SFHEAD01 ({} B) to {heads_path}", hb.len());
    }
}

fn cmd_inspect(args: &[String]) {
    if args.len() != 1 {
        usage();
    }
    let path = &args[0];
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    if bytes.starts_with(b"WFSHRD01") {
        let s = FoldShard::from_bytes(&bytes).unwrap_or_else(|e| panic!("parse shard: {e}"));
        let t1_sum: i64 = s.t1.iter().flat_map(|r| r.iter()).sum();
        let reap_sum: f64 = s
            .reap
            .iter()
            .flat_map(|r| r.iter())
            .map(|a| a.total_saliency(s.reap_q_shift))
            .sum();
        println!(
            "WFSHRD01 path={path} bytes={} sha256={}\n  weights_sha256={} quant={} corpus_id={} recipe={:?}\n  trajs={} tokens={} shape={}x{} top_k={} hidden={} t1_uses={} reap_total={:.4}",
            bytes.len(),
            hex_encode(&s.canonical_sha256()),
            hex_encode(&s.weights_sha256),
            s.quant_tag,
            s.corpus_id,
            s.source_recipe,
            s.trajectory_count,
            s.token_count,
            s.n_layers,
            s.n_experts,
            s.top_k,
            s.hidden,
            t1_sum,
            reap_sum
        );
    } else if bytes.starts_with(b"WFPROF01") {
        let p = WfProfile::from_bytes(&bytes).unwrap_or_else(|e| panic!("parse profile: {e}"));
        let mut hist = [0usize; 4];
        for r in &p.cold_carrier {
            for &c in r {
                hist[(c as usize).min(3)] += 1;
            }
        }
        println!(
            "WFPROF01 path={path} bytes={} ({:.2} MiB)\n  weights_sha256={} quant={} corpus_id={} trajs={} tokens={}\n  shape={}x{} top_k={} mode={} lambda={} heads_f16={} pairs={}\n  cold_carriers: {}={} {}={} {}={} {}={}",
            bytes.len(),
            bytes.len() as f64 / (1024.0 * 1024.0),
            hex_encode(&p.weights_sha256),
            p.quant_tag,
            p.corpus_id,
            p.trajectory_count,
            p.token_count,
            p.n_layers,
            p.n_experts,
            p.top_k,
            p.weight_mode.label(),
            p.ridge_lambda,
            p.heads_f16,
            p.heads.pairs.len(),
            FORMAT_CARRIER_NAMES[0],
            hist[0],
            FORMAT_CARRIER_NAMES[1],
            hist[1],
            FORMAT_CARRIER_NAMES[2],
            hist[2],
            FORMAT_CARRIER_NAMES[3],
            hist[3],
        );
    } else {
        panic!("unknown file format at {path}");
    }
}

// ── HELD-OUT SIMULATION ENGINE FOR ALL 5 ARMS ───────────────────────────────────────────────────

#[derive(Default, Clone, Debug)]
struct ArmStats {
    uses: u64,
    hits: u64,
    misses: u64,
    prefetch_reads: u64,
    prefetch_hits: u64,
    total_saliency: f64,
    hit_saliency: f64,
    decode_uses: u64,
    decode_hits: u64,
    decode_misses: u64,
    decode_total_sal: f64,
    decode_hit_sal: f64,
}

impl ArmStats {
    fn hit_pct(&self) -> f64 {
        if self.uses == 0 {
            0.0
        } else {
            100.0 * self.hits as f64 / self.uses as f64
        }
    }
    fn reap_hit_pct(&self) -> f64 {
        if self.total_saliency <= 0.0 {
            0.0
        } else {
            100.0 * self.hit_saliency / self.total_saliency
        }
    }
    fn decode_hit_pct(&self) -> f64 {
        if self.decode_uses == 0 {
            0.0
        } else {
            100.0 * self.decode_hits as f64 / self.decode_uses as f64
        }
    }
    fn decode_reap_hit_pct(&self) -> f64 {
        if self.decode_total_sal <= 0.0 {
            0.0
        } else {
            100.0 * self.decode_hit_sal / self.decode_total_sal
        }
    }
    fn miss_per_tok(&self, n_tok: usize) -> f64 {
        self.misses as f64 / n_tok.max(1) as f64
    }
    fn mb_per_tok(&self, n_tok: usize, expert_bytes: u64) -> f64 {
        self.miss_per_tok(n_tok) * (expert_bytes as f64) / 1e6
    }
    fn pf_reads_per_tok(&self, n_tok: usize) -> f64 {
        self.prefetch_reads as f64 / n_tok.max(1) as f64
    }
}

/// Fixed-capacity `cap` cache per layer: `pinned` permanent hot residents (`<= cap`) + `lru`
/// dynamic cache (`dyn_cap = cap - pinned.len()`), so total resident slots == `cap` across all arms.
struct LayerCacheSim {
    pinned: Vec<bool>,
    dyn_cap: usize,
    lru: VecDeque<usize>,
    pending_pf: Vec<usize>,
}

impl LayerCacheSim {
    fn new(n_experts: usize, cap: usize, pinned_ids: &[usize], warm_lru_ids: &[usize]) -> Self {
        let mut pinned = vec![false; n_experts];
        let mut pinned_count = 0usize;
        for &e in pinned_ids {
            if pinned_count >= cap {
                break;
            }
            if e < n_experts && !pinned[e] {
                pinned[e] = true;
                pinned_count += 1;
            }
        }
        let dyn_cap = cap.saturating_sub(pinned_count);
        let mut lru = VecDeque::with_capacity(dyn_cap);
        for &e in warm_lru_ids {
            if lru.len() >= dyn_cap {
                break;
            }
            if e < n_experts && !pinned[e] && !lru.contains(&e) {
                lru.push_back(e);
            }
        }
        Self {
            pinned,
            dyn_cap,
            lru,
            pending_pf: Vec::new(),
        }
    }

    fn touch_demand(&mut self, e: usize) -> (bool, bool) {
        if self.pinned.get(e).copied().unwrap_or(false) {
            return (true, false);
        }
        let pf_hit = if let Some(pos) = self.pending_pf.iter().position(|&x| x == e) {
            self.pending_pf.remove(pos);
            true
        } else {
            false
        };
        if let Some(pos) = self.lru.iter().position(|&x| x == e) {
            self.lru.remove(pos);
            self.lru.push_back(e);
            return (true, pf_hit);
        }
        if self.dyn_cap > 0 {
            if self.lru.len() >= self.dyn_cap {
                self.lru.pop_front();
            }
            self.lru.push_back(e);
        }
        (false, pf_hit)
    }

    fn issue_prefetch(&mut self, candidates: &[usize]) -> usize {
        if self.dyn_cap == 0 {
            return 0;
        }
        let mut reads = 0usize;
        for &e in candidates {
            if self.pinned.get(e).copied().unwrap_or(false) {
                continue;
            }
            if let Some(pos) = self.lru.iter().position(|&x| x == e) {
                self.lru.remove(pos);
                self.lru.push_back(e);
            } else {
                if self.lru.len() >= self.dyn_cap {
                    self.lru.pop_front();
                }
                self.lru.push_back(e);
                if !self.pending_pf.contains(&e) {
                    self.pending_pf.push(e);
                }
                reads += 1;
            }
        }
        reads
    }

    fn settle_prefetch(&mut self) {
        self.pending_pf.clear();
    }

    fn reconfigure(&mut self, cap: usize, pinned_ids: &[usize], warm_lru_ids: &[usize]) {
        self.pinned.fill(false);
        let mut pinned_count = 0usize;
        for &e in pinned_ids {
            if pinned_count >= cap {
                break;
            }
            if e < self.pinned.len() && !self.pinned[e] {
                self.pinned[e] = true;
                pinned_count += 1;
            }
        }
        self.dyn_cap = cap.saturating_sub(pinned_count);
        // Keep existing LRU residents that are not pinned, then fill remaining slots by priority.
        let mut kept: VecDeque<usize> = self
            .lru
            .iter()
            .copied()
            .filter(|&e| !self.pinned[e])
            .collect();
        while kept.len() > self.dyn_cap {
            kept.pop_front();
        }
        for &e in warm_lru_ids {
            if kept.len() >= self.dyn_cap {
                break;
            }
            if e < self.pinned.len() && !self.pinned[e] && !kept.contains(&e) {
                kept.push_front(e);
            }
        }
        self.lru = kept;
        self.pending_pf.clear();
    }
}

fn ranked_experts_by_traffic(traffic: &[u64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..traffic.len()).collect();
    idx.sort_by(|&a, &b| traffic[b].cmp(&traffic[a]).then_with(|| a.cmp(&b)));
    idx
}

fn score_ridge_pair(head: &peregrine::serve::model::RouteHeadsPair, logits: &[f32], top_k: usize) -> Vec<usize> {
    let n = head.mean.len();
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        x.push((logits[i] - head.mean[i]) / head.scale[i]);
    }
    let mut scores = Vec::with_capacity(n);
    for o in 0..n {
        let row = &head.w[o * n..(o + 1) * n];
        let mut acc = head.bias[o];
        for i in 0..n {
            acc += row[i] * x[i];
        }
        scores.push(acc);
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    idx.truncate(top_k);
    idx
}

#[allow(clippy::too_many_arguments)]
fn run_sim_arm(
    trajs: &[Vec<Vec<&EvalRouteRecord>>], // [traj][tok][layer]
    n_layers: usize,
    n_experts: usize,
    cap: usize,
    pin_frac_num: usize,
    pin_frac_den: usize,
    traffic: Option<&[Vec<u64>]>,
    heads: Option<&peregrine::serve::model::RouteHeads>,
    clm_readers: Option<&[peregrine::countlm::Reader]>,
    replan_states: Option<&[LayerProfileState]>,
    replan_alpha: f64,
) -> ArmStats {
    let pin_k = (cap * pin_frac_num) / pin_frac_den;
    let mut caches: Vec<LayerCacheSim> = (0..n_layers)
        .map(|l| match traffic {
            None => LayerCacheSim::new(n_experts, cap, &[], &[]),
            Some(tr) => {
                let ord = ranked_experts_by_traffic(&tr[l]);
                LayerCacheSim::new(n_experts, cap, &ord[..pin_k.min(ord.len())], &ord[pin_k.min(ord.len())..])
            }
        })
        .collect();

    let mut stats = ArmStats::default();
    let expert_bytes = vec![QWEN4_EXPERT_BYTES_DEFAULT; n_experts];

    for traj in trajs {
        // Optional per-request prefill->decode replan resets at end of prefill
        let mut replanned = false;
        let mut prefill_tally = PrefillRequestTally::new(n_layers, n_experts);
        let mut clm_hist: Vec<Vec<u8>> = vec![Vec::new(); n_layers];

        for tok_recs in traj {
            let is_dec = tok_recs.first().map(|r| r.is_decode_region).unwrap_or(false);
            if is_dec && !replanned {
                replanned = true;
                if let Some(states) = replan_states {
                    let caps = tier_caps(0, (cap as u64) * QWEN4_EXPERT_BYTES_DEFAULT);
                    for l in 0..n_layers {
                        if let Ok((_plan, prio)) = replan_layer(
                            &states[l].prior_traffic,
                            &prefill_tally.counts[l],
                            &prefill_tally.saliency[l],
                            &states[l].coact_top8,
                            &expert_bytes,
                            &caps,
                            replan_alpha,
                        ) {
                            let ord = ranked_experts_by_traffic(&prio);
                            caches[l].reconfigure(
                                cap,
                                &ord[..pin_k.min(ord.len())],
                                &ord[pin_k.min(ord.len())..],
                            );
                        }
                    }
                }
            }

            let mut next_pf: Option<Vec<usize>> = None;
            for rec in tok_recs {
                let l = rec.layer;
                if let Some(pf) = next_pf.take() {
                    stats.prefetch_reads += caches[l].issue_prefetch(&pf) as u64;
                }

                for &(e, g, y_norm) in &rec.sel {
                    let sal = g * y_norm;
                    let (hit, pf_hit) = caches[l].touch_demand(e);
                    stats.uses += 1;
                    stats.total_saliency += sal;
                    if hit {
                        stats.hits += 1;
                        stats.hit_saliency += sal;
                    } else {
                        stats.misses += 1;
                    }
                    if pf_hit {
                        stats.prefetch_hits += 1;
                    }
                    if is_dec {
                        stats.decode_uses += 1;
                        stats.decode_total_sal += sal;
                        if hit {
                            stats.decode_hits += 1;
                            stats.decode_hit_sal += sal;
                        } else {
                            stats.decode_misses += 1;
                        }
                    }
                }
                caches[l].settle_prefetch();

                if !is_dec {
                    prefill_tally.observe(l, &rec.sel);
                }

                // Compute layer-ahead prefetch (or blended with CountLM token-ahead signal)
                if l + 1 < n_layers {
                    if let Some(hds) = heads {
                        if let Some(pair) = hds.pairs.get(l) {
                            let mut pf = score_ridge_pair(pair, &rec.logits, 8);
                            if let Some(readers) = clm_readers {
                                let nl = l + 1;
                                let ctx = &clm_hist[nl];
                                if !ctx.is_empty() {
                                    let dist = readers[nl].dist(ctx);
                                    let mut best_clm = (0..n_experts.min(256))
                                        .max_by(|&a, &b| dist[a].total_cmp(&dist[b]))
                                        .unwrap_or(0);
                                    if dist[best_clm] > 0.05 && !pf.contains(&best_clm) {
                                        if let Some(last) = pf.last_mut() {
                                            *last = best_clm;
                                        }
                                    }
                                    let _ = &mut best_clm;
                                }
                            }
                            next_pf = Some(pf);
                        }
                    }
                }
                if let Some(&(top1, _, _)) = rec.sel.first() {
                    if top1 < 256 {
                        clm_hist[l].push(top1 as u8);
                        if clm_hist[l].len() > 8 {
                            clm_hist[l].remove(0);
                        }
                    }
                }
            }
        }
    }
    stats
}

fn cmd_eval(args: &[String]) {
    let model_path = require_opt(args, "--model");
    let heldout_path = require_opt(args, "--heldout");
    let profile_path = require_opt(args, "--profile");
    let shard_path = require_opt(args, "--shard");
    let mixed_prof_path = take_opt(args, "--mixed-profile");
    let caps: Vec<usize> = take_opt(args, "--caps")
        .unwrap_or_else(|| "26,64,120".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let lambdas: Vec<f64> = take_opt(args, "--lambdas")
        .unwrap_or_else(|| "0.1,1,10,100".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let max_trajs: usize = take_opt(args, "--max-trajs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let max_tokens_per_traj: usize = take_opt(args, "--max-tokens-per-traj")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let chunk: usize = take_opt(args, "--chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let prefill_rows: usize = take_opt(args, "--prefill-rows")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let replan_alpha: f64 = take_opt(args, "--replan-alpha")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.5);
    let prec = parse_prec(take_opt(args, "--prec"));

    let profile = WfProfile::load(&profile_path)
        .unwrap_or_else(|e| panic!("load {profile_path}: {e}"));
    let shard = FoldShard::load(&shard_path)
        .unwrap_or_else(|e| panic!("load {shard_path}: {e}"));
    let mixed_profile = mixed_prof_path
        .as_ref()
        .map(|p| WfProfile::load(p).unwrap_or_else(|e| panic!("load {p}: {e}")));

    let engine = Engine::load_qwen4_with_profile(&model_path, prec, None, Some(&profile))
        .unwrap_or_else(|e| panic!("load {model_path} with profile: {e}"));
    let cfg = engine.config();
    let n_layers = cfg.layers;
    let n_experts = cfg.n_experts;

    let tk = tokenizer_for(&model_path);
    let trajs = read_trajectories(&heldout_path, max_trajs);
    let mut tok_trajs: Vec<(usize, Vec<usize>)> = Vec::with_capacity(trajs.len());
    for tr in &trajs {
        let p_ids = tk.encode(&tr.prompt);
        let mut full_ids = tk.encode(&tr.full);
        if full_ids.len() > max_tokens_per_traj {
            full_ids.truncate(max_tokens_per_traj);
        }
        let split = if p_ids.len() < full_ids.len() {
            p_ids.len()
        } else {
            (full_ids.len() / 2).max(1)
        };
        if !full_ids.is_empty() {
            tok_trajs.push((split, full_ids));
        }
    }
    let total_tokens: usize = tok_trajs.iter().map(|(_, t)| t.len()).sum();
    let decode_tokens: usize = tok_trajs
        .iter()
        .map(|(sp, t)| t.len().saturating_sub(*sp))
        .sum();
    println!(
        "[eval] heldout={} trajs={} total_tokens={} decode_region_tokens={}",
        heldout_path,
        tok_trajs.len(),
        total_tokens,
        decode_tokens
    );

    begin_trace_capture();
    let t_fwd = Instant::now();
    for (ti, (prompt_len, toks)) in tok_trajs.iter().enumerate() {
        trace_capture_begin_trajectory(ti, *prompt_len);
        let _ = engine.prefill_qwen4_chunked(toks, chunk, prefill_rows);
    }
    let fwd_s = t_fwd.elapsed().as_secs_f64().max(1e-9);
    let records = finish_trace_capture();
    println!(
        "[eval] forward trace captured {} records ({} tok in {:.2} s = {:.2} tok/s)",
        records.len(),
        total_tokens,
        fwd_s,
        total_tokens as f64 / fwd_s
    );

    // Group records into [traj][tok][layer]
    let mut by_traj: Vec<BTreeMap<usize, Vec<&EvalRouteRecord>>> =
        vec![BTreeMap::new(); tok_trajs.len()];
    for rec in &records {
        by_traj[rec.traj_idx]
            .entry(rec.tok_in_traj)
            .or_default()
            .push(rec);
    }
    let grouped: Vec<Vec<Vec<&EvalRouteRecord>>> = by_traj
        .into_iter()
        .map(|m| {
            m.into_values()
                .map(|mut v| {
                    v.sort_by_key(|r| r.layer);
                    v
                })
                .collect()
        })
        .collect();

    // 1. Measure real O(E^2 + E*T) prefill-to-decode re-plan latency at model shape (L=40, E=256)
    let layer_states: Vec<LayerProfileState> = (0..n_layers)
        .map(|l| profile.layer_profile_state(l, Some(TierWeightMode::ReapSaliency)))
        .collect();
    let state_refs: Vec<Option<&LayerProfileState>> =
        layer_states.iter().map(Some).collect();
    let mut bench_tally = PrefillRequestTally::new(n_layers, n_experts);
    if let Some(first_traj) = grouped.first() {
        for tok in first_traj {
            for r in tok {
                if !r.is_decode_region {
                    bench_tally.observe(r.layer, &r.sel);
                }
            }
        }
    }
    let exp_bytes = vec![QWEN4_EXPERT_BYTES_DEFAULT; n_experts];
    let bytes_refs: Vec<&[u64]> = vec![exp_bytes.as_slice(); n_layers];
    let caps_vec = vec![tier_caps(0, 64 * QWEN4_EXPERT_BYTES_DEFAULT); n_layers];
    let mut replan_us = Vec::with_capacity(50);
    for _ in 0..50 {
        let rr = replan_all_layers(&state_refs, &bench_tally, &bytes_refs, &caps_vec, replan_alpha)
            .expect("replan benchmark");
        replan_us.push(rr.elapsed_us);
    }
    replan_us.sort_unstable();
    println!(
        "[eval] O(E^2 + E*T) replan latency at E={n_experts}, L={n_layers}: min={:.3} ms · median={:.3} ms · p95={:.3} ms",
        replan_us[0] as f64 / 1000.0,
        replan_us[replan_us.len() / 2] as f64 / 1000.0,
        replan_us[(replan_us.len() * 95) / 100] as f64 / 1000.0
    );

    // 2. Ridge head lambda sweep + CountLM recall@8/16/32 on heldout
    let clm_readers = shard.countlm_readers();
    println!("\n== Ridge lambda sweep & CountLM recall on held-out ==");
    for &lam in &lambdas {
        if let Ok((heads, rep)) = fit_route_heads(&shard, lam) {
            let (mut r8, mut r16, mut r32, mut cnt) = (0usize, 0usize, 0usize, 0usize);
            for traj in &grouped {
                for tok in traj {
                    for w in tok.windows(2) {
                        let (cur, nxt) = (w[0], w[1]);
                        if cur.layer + 1 != nxt.layer {
                            continue;
                        }
                        if let Some(pair) = heads.pairs.get(cur.layer) {
                            let top32 = score_ridge_pair(pair, &cur.logits, 32);
                            let truth: Vec<usize> = nxt.sel.iter().map(|&(e, _, _)| e).collect();
                            for &te in &truth {
                                cnt += 1;
                                if top32[..8.min(top32.len())].contains(&te) {
                                    r8 += 1;
                                }
                                if top32[..16.min(top32.len())].contains(&te) {
                                    r16 += 1;
                                }
                                if top32.contains(&te) {
                                    r32 += 1;
                                }
                            }
                        }
                    }
                }
            }
            let d = cnt.max(1) as f64;
            println!(
                "  lam={lam:<6} eff_rank_df={:6.2}/{}  recall@8={:5.2}%  recall@16={:5.2}%  recall@32={:5.2}%",
                rep.mean_eff_rank_df,
                n_experts,
                100.0 * r8 as f64 / d,
                100.0 * r16 as f64 / d,
                100.0 * r32 as f64 / d
            );
        }
    }

    // Measure standalone CountLM token-ahead recall@8
    let (mut clm_r8, mut clm_tot) = (0usize, 0usize);
    for traj in &grouped {
        let mut hist = vec![Vec::<u8>::new(); n_layers];
        for tok in traj {
            for rec in tok {
                let l = rec.layer;
                if !hist[l].is_empty() {
                    let dist = clm_readers[l].dist(&hist[l]);
                    let mut idx: Vec<usize> = (0..n_experts.min(256)).collect();
                    idx.sort_unstable_by(|&a, &b| dist[b].total_cmp(&dist[a]));
                    let top8 = &idx[..8.min(idx.len())];
                    for &(e, _, _) in &rec.sel {
                        clm_tot += 1;
                        if top8.contains(&e) {
                            clm_r8 += 1;
                        }
                    }
                }
                if let Some(&(top1, _, _)) = rec.sel.first() {
                    if top1 < 256 {
                        hist[l].push(top1 as u8);
                        if hist[l].len() > shard.countlm_order {
                            hist[l].remove(0);
                        }
                    }
                }
            }
        }
    }
    println!(
        "  CountLM(order={}) token-ahead recall@8={:.2}% ({}/{})",
        shard.countlm_order,
        100.0 * clm_r8 as f64 / clm_tot.max(1) as f64,
        clm_r8,
        clm_tot
    );

    // Measure static-only expert coverage + prefill sweep (distinct experts touched)
    let mut touched_per_layer: Vec<std::collections::HashSet<usize>> =
        vec![std::collections::HashSet::new(); n_layers];
    for traj in &grouped {
        for tok in traj {
            for rec in tok {
                for &(e, _, _) in &rec.sel {
                    touched_per_layer[rec.layer].insert(e);
                }
            }
        }
    }
    let mean_touched = touched_per_layer
        .iter()
        .map(std::collections::HashSet::len)
        .sum::<usize>() as f64
        / n_layers.max(1) as f64;
    println!(
        "\n[eval] heldout distinct experts touched per layer: mean={:.1}/{} ({:.1}%)",
        mean_touched,
        n_experts,
        100.0 * mean_touched / n_experts as f64
    );

    // 3. Five-arm held-out comparison table (plus optional off-policy mixed arm)
    let t1_traffic = profile.tier_traffic(Some(TierWeightMode::Count));
    let reap_traffic = profile.tier_traffic(Some(TierWeightMode::ReapSaliency));

    println!(
        "\n== HELD-OUT 5-ARM COMPARISON (total_slots=cap per layer: half pinned + half LRU for profiled arms; 1.966 MB/expert) =="
    );
    println!(
        "  cap  arm                                   hit%   reap%   dec_hit%  dec_reap%  miss/tok   MB/tok   pf/tok"
    );

    // Use static-50% pin + 50% dynamic LRU for tiered arms so total RAM = cap strictly.
    for &cap in &caps {
        let arms: Vec<(&str, ArmStats)> = vec![
            (
                "(i)  No profile / LRU baseline",
                run_sim_arm(&grouped, n_layers, n_experts, cap, 0, 1, None, None, None, None, 0.0),
            ),
            (
                "(ii) T1 raw-count tier plan",
                run_sim_arm(
                    &grouped,
                    n_layers,
                    n_experts,
                    cap,
                    1,
                    2,
                    Some(&t1_traffic),
                    None,
                    None,
                    None,
                    0.0,
                ),
            ),
            (
                "(iii) REAP saliency tier plan",
                run_sim_arm(
                    &grouped,
                    n_layers,
                    n_experts,
                    cap,
                    1,
                    2,
                    Some(&reap_traffic),
                    None,
                    None,
                    None,
                    0.0,
                ),
            ),
            (
                "(iv) + Ridge heads + CountLM",
                run_sim_arm(
                    &grouped,
                    n_layers,
                    n_experts,
                    cap,
                    1,
                    2,
                    Some(&reap_traffic),
                    Some(&profile.heads),
                    Some(&clm_readers),
                    None,
                    0.0,
                ),
            ),
            (
                "(v)  + Prefill->decode replan",
                run_sim_arm(
                    &grouped,
                    n_layers,
                    n_experts,
                    cap,
                    1,
                    2,
                    Some(&reap_traffic),
                    Some(&profile.heads),
                    Some(&clm_readers),
                    Some(&layer_states),
                    replan_alpha,
                ),
            ),
        ];
        for (label, st) in arms {
            println!(
                "  {cap:3}  {label:<36}  {:5.2}   {:5.2}   {:7.2}   {:8.2}  {:8.2}  {:7.2}  {:7.2}",
                st.hit_pct(),
                st.reap_hit_pct(),
                st.decode_hit_pct(),
                st.decode_reap_hit_pct(),
                st.miss_per_tok(total_tokens),
                st.mb_per_tok(total_tokens, QWEN4_EXPERT_BYTES_DEFAULT),
                st.pf_reads_per_tok(total_tokens),
            );
        }
        if let Some(mp) = &mixed_profile {
            let m_traffic = mp.tier_traffic(Some(TierWeightMode::ReapSaliency));
            let st_m = run_sim_arm(
                &grouped,
                n_layers,
                n_experts,
                cap,
                1,
                2,
                Some(&m_traffic),
                Some(&mp.heads),
                None,
                None,
                0.0,
            );
            println!(
                "  {cap:3}  {:<36}  {:5.2}   {:5.2}   {:7.2}   {:8.2}  {:8.2}  {:7.2}  {:7.2}",
                "(dial) Mixed C1+C2 REAP + Ridge",
                st_m.hit_pct(),
                st_m.reap_hit_pct(),
                st_m.decode_hit_pct(),
                st_m.decode_reap_hit_pct(),
                st_m.miss_per_tok(total_tokens),
                st_m.mb_per_tok(total_tokens, QWEN4_EXPERT_BYTES_DEFAULT),
                st_m.pf_reads_per_tok(total_tokens),
            );
        }
        println!();
    }
    let _ = HashMap::<usize, usize>::new();
}

fn cmd_verify_serve(args: &[String]) {
    let model_path = require_opt(args, "--model");
    let profile_path = require_opt(args, "--profile");
    let prompt_file = require_opt(args, "--prompt-file");
    let gen_tokens: usize = take_opt(args, "--gen-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let tier_bytes: u64 = take_opt(args, "--tier-bytes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(52_428_800);
    let chunk: usize = take_opt(args, "--chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let prefill_rows: usize = take_opt(args, "--prefill-rows")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let prec = parse_prec(take_opt(args, "--prec"));

    let prof = WfProfile::load(&profile_path).unwrap_or_else(|e| panic!("load {profile_path}: {e}"));

    let mut bad_prof =
        WfProfile::load(&profile_path).unwrap_or_else(|e| panic!("reparse {profile_path}: {e}"));
    bad_prof.weights_sha256[0] ^= 0xff;
    let err = Engine::load_qwen4_with_profile(&model_path, prec, None, Some(&bad_prof))
        .err()
        .expect("mismatched weights_sha256 MUST fail closed");
    println!("[verify-serve] fail-closed hash check PASSED: {err}");

    // 2. Real serving load with valid .wfprof + TierOpts (cpu_budget = tier_bytes, tier0 = 0)
    let t_load = Instant::now();
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: tier_bytes,
        traffic: None, // comes directly from verified WfProfile
    };
    let engine = Engine::load_qwen4_with_profile(&model_path, prec, Some(opts), Some(&prof))
        .unwrap_or_else(|e| panic!("valid wfprof load refused: {e}"));
    println!(
        "[verify-serve] loaded with valid .wfprof in {:.2} s (tier1_budget={} B/layer) · peak_rss={:.2} GiB",
        t_load.elapsed().as_secs_f64(),
        tier_bytes,
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );

    if chunk > 0 {
        peregrine::serve::model::set_chunked_prefill(chunk);
        peregrine::serve::model::set_prefill_rows(prefill_rows);
    }

    let tk = tokenizer_for(&model_path);
    let prompt_txt = std::fs::read_to_string(&prompt_file)
        .unwrap_or_else(|e| panic!("read {prompt_file}: {e}"));
    let prompt = tk.encode(&prompt_txt);
    let p_pre = GenParams {
        max_tokens: 0,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    let p_dec = GenParams {
        max_tokens: gen_tokens,
        ..p_pre
    };

    // Pass A: profile + ridge heads, no replan
    let mut sess_a = engine.new_session(&p_dec);
    let t_pre_a = Instant::now();
    engine.session_generate_stream(&mut sess_a, &prompt, &p_pre, |_| true);
    let pre_a_s = t_pre_a.elapsed().as_secs_f64().max(1e-9);
    tier_counters_reset();
    let t_dec_a = Instant::now();
    let out_a = engine.session_generate_stream(&mut sess_a, &prompt, &p_dec, |_| true);
    let dec_a_s = t_dec_a.elapsed().as_secs_f64().max(1e-9);
    let bill_a = (
        TIER_FETCHES.load(std::sync::atomic::Ordering::Relaxed),
        TIER_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_FETCH_MISSES.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_READS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_HITS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_WASTED.load(std::sync::atomic::Ordering::Relaxed),
    );
    println!(
        "[verify-serve] arm=wfprof prefill={:.2} tok/s decode={:.2} tok/s tokens={:?} fetches={} hits={} misses={} pf_reads={} pf_hits={} pf_wasted={}",
        prompt.len() as f64 / pre_a_s,
        out_a.len() as f64 / dec_a_s,
        out_a,
        bill_a.0,
        bill_a.1,
        bill_a.2,
        bill_a.3,
        bill_a.4,
        bill_a.5
    );

    // Pass B: profile + ridge heads + prefill-to-decode replan
    std::env::set_var("SERVEFOLD_REPLAN", "1");
    let mut sess_b = engine.new_session(&p_dec);
    let t_pre_b = Instant::now();
    engine.session_generate_stream(&mut sess_b, &prompt, &p_pre, |_| true);
    let pre_b_s = t_pre_b.elapsed().as_secs_f64().max(1e-9);
    tier_counters_reset();
    let t_dec_b = Instant::now();
    let out_b = engine.session_generate_stream(&mut sess_b, &prompt, &p_dec, |_| true);
    let dec_b_s = t_dec_b.elapsed().as_secs_f64().max(1e-9);
    std::env::remove_var("SERVEFOLD_REPLAN");
    assert_eq!(
        out_a, out_b,
        "replan must preserve greedy decode tokens bit-for-bit"
    );
    let bill_b = (
        TIER_FETCHES.load(std::sync::atomic::Ordering::Relaxed),
        TIER_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_FETCH_MISSES.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_READS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_HITS.load(std::sync::atomic::Ordering::Relaxed),
        TIER_PREFETCH_WASTED.load(std::sync::atomic::Ordering::Relaxed),
    );
    println!(
        "[verify-serve] arm=wfprof+replan prefill={:.2} tok/s decode={:.2} tok/s bit_identical=true text={:?} fetches={} hits={} misses={} pf_reads={} pf_hits={} pf_wasted={}",
        prompt.len() as f64 / pre_b_s,
        out_b.len() as f64 / dec_b_s,
        tk.decode(&out_b),
        bill_b.0,
        bill_b.1,
        bill_b.2,
        bill_b.3,
        bill_b.4,
        bill_b.5
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
    };
    let rest = &args[1..];
    match cmd {
        "capture" => cmd_capture(rest),
        "mix" => cmd_mix(rest),
        "unfold" => cmd_unfold(rest),
        "verify-equal" => cmd_verify_equal(rest),
        "plan" | "fit-heads" => cmd_plan(rest),
        "eval" => cmd_eval(rest),
        "inspect" => cmd_inspect(rest),
        "verify-serve" => cmd_verify_serve(rest),
        _ => usage(),
    }
}
