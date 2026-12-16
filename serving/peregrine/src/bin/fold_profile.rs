//! Unsloth-simple CLI for one-pass MoE fold capture, corpus mixing/unfolding,
//! planning (REAP saliency tiering + the pruned expert format + ridge layer-ahead heads +
//! `.wfprof` sidecar), held-out evaluation, and fail-closed serving verification.
//!
//! The one pass is Unsloth-simple: ONE teacher-forced prefill per corpus, counting each expert's
//! uses (the naive usage-count statistic) and, on the same rows, the exact REAP saliency; the
//! 25/50/75% pruning table then contrasts what the two statistics keep.

use apeiron::gpu::simt::Carrier;
use peregrine::countlm::Reader;
use peregrine::serve::gguf::tokenizer_for;
use peregrine::serve::model as pm;
use peregrine::serve::{Engine, GenParams, Precision};
use pm::{
    begin_capture_session, begin_prefill_replan_tally, begin_trace_capture,
    capture_begin_trajectory, comparison_table, compute_file_sha256, detect_quant_tag,
    finish_capture_session, finish_prefill_replan_tally, finish_trace_capture, fit_route_heads,
    heldout_count_tally, hex_encode, measure_heldout, peak_rss_bytes, replan_all_layers,
    replan_layer, route_heads_to_sfhead01, tier_caps, tier_counters_reset,
    trace_capture_begin_trajectory, EvalRouteRecord, FoldShard, LayerProfileState, LayerPrunePlan,
    PrefillRequestTally, PruneSignal, PruneTableRow, ReapObservation, RouteHeads, RouteHeadsPair,
    TierOpts, TierWeightMode, WfProfile, DEFAULT_COUNTLM_ORDER, FORMAT_CARRIER_NAMES,
    PRUNE_FRACTIONS, QSA_BLOCK_SIZES, TIER_CACHE_HITS, TIER_EVICTIONS, TIER_FETCHES,
    TIER_FETCH_BYTES, TIER_FETCH_MISSES, TIER_PREFETCH_HITS, TIER_PREFETCH_READS,
    TIER_PREFETCH_WASTED, WFSHARD_VERSION,
};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::Write as _;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const QWEN4_EXPERT_BYTES_DEFAULT: u64 = 1_966_080;

fn usage() -> ! {
    eprintln!(
        "fold-profile — one-pass MoE serving profile & corpus-as-a-dial CLI\n\n\
         Subcommands:\n\
           capture      --model <gguf> --corpus <jsonl|txt> --corpus-id <id> --out <shard.wfshard>\n\
                        [--quant-tag <tag>] [--max-trajs N] [--max-tokens-per-traj T]\n\
                        [--chunk 64] [--prefill-rows 256] [--order 4] [--prec q4] [--kv-bytes-elem 2]\n\
                        [--tiered --tier-cap 64]\n\
           mix          --out <out.wfshard> --corpus-id <id> <w1>:<shard1> [<w2>:<shard2> ...]\n\
           unfold       --from <combined.wfshard> --subtract <sub.wfshard> --out <out.wfshard>\n\
                        [--corpus-id <id>]\n\
           verify-equal <a.wfshard> <b.wfshard>\n\
           plan         --shard <in.wfshard> --out <model.wfprof> [--mode saliency|count|hybrid:N]\n\
                        [--lambda 10.0] [--heads-f16] [--moe-dff 512] [--cold-bound 500]\n\
                        [--prune-json <table.json>] [--export-tally <tally.txt>] [--export-heads <heads.sfhead>]\n\
           eval         --model <gguf> --heldout <jsonl|txt> --profile <model.wfprof> --shard <cal.wfshard>\n\
                        [--mixed-profile <mix.wfprof>] [--caps 26,64,120] [--max-trajs N]\n\
                        [--max-tokens-per-traj T] [--chunk 64] [--prefill-rows 256]\n\
                        [--replan-alpha 0.5] [--lambdas 0.1,1,10,100] [--prec q4] [--tiered --tier-cap 64]\n\
                        [--moe-dff 512] [--cold-bound 500]\n\
           inspect      <file.wfshard|file.wfprof>\n\
           verify-serve --model <gguf> --profile <model.wfprof> --prompt-file <txt>\n\
                        [--gen-tokens 16] [--tier-bytes 52428800] [--prec q4]"
    );
    std::process::exit(2);
}

fn take_opt(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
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

/// The saliency audit needs the expert outputs on the host, which the VRAM pool never produces:
/// refuse the pool rather than record zero norms.
fn refuse_vram_pool() {
    if cfg!(feature = "gpu") && std::env::var("SERVEFOLD_VRAM_POOL").as_deref() == Ok("1") {
        panic!("fold-profile capture/eval needs every expert output on the host: unset SERVEFOLD_VRAM_POOL");
    }
}

/// The model identity guards, before any weight is read: a `*Qwen3*` path refuses with exit
/// 64; a GGUF whose own `general.architecture` is not `qwen4exp` refuses with exit 66 (the
/// Qwen3.6 digest is refused by the box script, exit 65). Returns the arch and the shape the
/// GGUF metadata states, which the capture then checks against the loaded config.
fn guard_model_identity(model_path: &str) -> (String, i64, i64, i64) {
    if model_path.to_ascii_lowercase().contains("qwen3") {
        eprintln!(
            "REFUSING (exit 64): {model_path} names a Qwen3.x checkpoint; this CLI measures Qwen4-35B-A3B (arch qwen4exp) only."
        );
        std::process::exit(64);
    }
    let g = peregrine::serve::gguf::Gguf::open(model_path)
        .unwrap_or_else(|e| panic!("gguf open {model_path}: {e}"));
    let arch = g.arch().to_string();
    let mi = |k: &str| g.meta_i64(&format!("{arch}.{k}"));
    let (blocks, nextn, experts) = (
        mi("block_count").unwrap_or(-1),
        mi("nextn_predict_layers").unwrap_or(0),
        mi("expert_count").unwrap_or(-1),
    );
    println!(
        "[identity] GGUF arch={arch} block_count={blocks} nextn_predict_layers={nextn} trunk_layers={} expert_count={experts}",
        blocks - nextn
    );
    if arch != "qwen4exp" {
        eprintln!("REFUSING (exit 66): arch {arch:?} is not qwen4exp (Qwen4-35B-A3B).");
        std::process::exit(66);
    }
    (arch, blocks, nextn, experts)
}

/// A `--tiered --tier-cap N` load: the loader's tier plan with `N` experts resident per layer
/// (tier 0 off, tier 1 = `N` × the planner's bytes per expert, tier 2 unbounded) over uniform
/// traffic. The per-layer LRU fetch cache is bounded by the same budget, so a tiered engine
/// holds at most `2N` experts per layer beside the non-expert weights; a fetched expert is the
/// resident one bitwise (the same slab read and the same pack body), which is why a tiered
/// capture is the untiered capture's shard exactly (pinned by test on the tiny fixture).
struct TieredLoad {
    opts: TierOpts,
    cap: usize,
    plan_bytes: u64,
    hidden: usize,
    moe_dff: usize,
}

impl TieredLoad {
    /// The bytes per expert come from the GGUF's own metadata (`embedding_length`,
    /// `expert_feed_forward_length`), read the way the loader reads them, so the budget is
    /// known before any tensor is: `expert_plan_bytes` at Q4, the denomination `eval`'s tiered
    /// pass and the loader's plan share.
    fn new(model_path: &str, cap: usize) -> Self {
        assert!(cap > 0, "--tier-cap must be above zero");
        let g = peregrine::serve::gguf::Gguf::open(model_path)
            .unwrap_or_else(|e| panic!("gguf open {model_path}: {e}"));
        let arch = g.arch().to_string();
        let hidden = g
            .meta_i64(&format!("{arch}.embedding_length"))
            .expect("embedding_length") as usize;
        let moe_dff = g
            .meta(&format!("{arch}.expert_feed_forward_length"))
            .and_then(peregrine::serve::gguf::GVal::as_arr)
            .map(|arr| arr[0].as_i64().unwrap() as usize)
            .or_else(|| {
                g.meta_i64(&format!("{arch}.expert_feed_forward_length"))
                    .map(|v| v as usize)
            })
            .expect("expert_feed_forward_length");
        let plan_bytes = pm::expert_plan_bytes(Carrier::Q4, &[], hidden, moe_dff);
        Self {
            opts: TierOpts {
                device_budget: 0,
                cpu_budget: cap as u64 * plan_bytes,
                traffic: None,
            },
            cap,
            plan_bytes,
            hidden,
            moe_dff,
        }
    }

    /// The one line every tiered load prints: what is resident and what is not.
    fn describe(&self) -> String {
        format!(
            "tiered engine cpu_budget={} B/layer = {} experts of {} B at Q4 (hidden {}, moe_dff {}) resident; every other expert stays on file and is fetched on demand through the per-layer LRU (bounded by the same budget)",
            self.opts.cpu_budget, self.cap, self.plan_bytes, self.hidden, self.moe_dff
        )
    }
}

/// The tier plan of a loaded engine: `on_disk[layer][expert]`, `true` for every expert the
/// planner left in tier 2 (an untiered engine has none).
fn on_disk_plan(engine: &Engine) -> Vec<Vec<bool>> {
    engine
        .model
        .layers
        .iter()
        .map(|lw| match &lw.tiers {
            None => vec![false; lw.experts.len()],
            Some(t) => t.tier.iter().map(|&x| x == 2).collect(),
        })
        .collect()
}

/// The `TIER_*` counters of a tiered pass against its routed uses. `non_resident` is the
/// pass's own count of uses of tier-2 experts — from the fold it captured, not from the
/// counters, which in the super-chunked prefill commit once per DISTINCT non-resident expert
/// per layer (`fetch_events`), not once per row's use. The resident hit rate is the per-USE
/// share; the cold bytes price every fetch event at the expert's plan bytes, the measure the
/// planner prices traffic in.
fn print_tier_bill(
    tag: &str,
    hit_label: &str,
    cold_label: &str,
    uses: u64,
    non_resident: u64,
    tokens: usize,
    plan_bytes: u64,
) {
    let (events, hits, misses, fb, ev) = (
        TIER_FETCHES.load(Relaxed),
        TIER_CACHE_HITS.load(Relaxed),
        TIER_FETCH_MISSES.load(Relaxed),
        TIER_FETCH_BYTES.load(Relaxed),
        TIER_EVICTIONS.load(Relaxed),
    );
    let pct = |a: u64, b: u64| {
        if b == 0 {
            0.0
        } else {
            100.0 * a as f64 / b as f64
        }
    };
    println!(
        "[{tag}] {hit_label} routed_uses={uses} resident_hit={:.4}% non_resident_uses={non_resident} ({:.4}%) · fetch_events={events} (one per distinct non-resident expert per layer per super-chunk) of which lru_hits={hits} disk_misses={misses} evictions={ev}",
        100.0 - pct(non_resident, uses),
        pct(non_resident, uses)
    );
    println!(
        "[{tag}] {cold_label} non_resident_priced={fb} B = {:.2} B/tok (fetch_events x plan_bytes {plan_bytes} B); disk_misses x plan_bytes={} B = {:.2} B/tok",
        fb as f64 / tokens.max(1) as f64,
        misses * plan_bytes,
        (misses * plan_bytes) as f64 / tokens.max(1) as f64
    );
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
                                    + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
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
            panic!(
                "corpus {path} line {}: could not extract trajectory text",
                line_no + 1
            );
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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

// ── THE AUDIT READ-OUTS SHARED BY capture AND inspect ───────────────────────────────────────────

fn print_audits(s: &FoldShard) {
    let (events, violations) = s.gate_violations();
    println!(
        "[audit] routing norm_topk_prob={} routed_scale={} top_k={} · per-layer vmax (|x| on the Q32.32 grid, read as f64)",
        s.routing_norm,
        s.routed_scale(),
        s.top_k
    );
    let mut worst_v = (0usize, 0.0f64);
    for l in 0..s.n_layers {
        let (h, lg, y) = s.vmax_f64(l);
        if h > worst_v.1 {
            worst_v = (l, h);
        }
        println!(
            "  layer {l:3} vmax_h2={h:.6} vmax_logit={lg:.6} vmax_y={y:.6e} gate_max_ulp_dev={:.4} gate_violations={}",
            s.gate.max_ulp_dev_q16[l] as f64 / 65536.0,
            s.gate.violations[l]
        );
    }
    match s.gate_worst_ulp() {
        Some((l, u)) => println!(
            "[audit] top-k gate renormalisation events={events} within_k_ulp_violations={violations} (bound k={} ulp) worst={u:.4} ulp at layer {l} → {}",
            s.top_k,
            if violations == 0 {
                "WITHIN k ulp of unity at every event"
            } else {
                "BOUND VIOLATED"
            }
        ),
        None => println!(
            "[audit] top-k gate renormalisation not applicable (norm_topk_prob=false keeps the softmax mass over all experts)"
        ),
    }
    println!(
        "[audit] largest MoE-input absmax vmax_h2={:.6} at layer {}",
        worst_v.1, worst_v.0
    );

    let q = s.qsa_summary();
    let qsa_layers: Vec<usize> = s.qsa_layers().collect();
    if qsa_layers.is_empty() {
        println!(
            "[audit] QSA indexer no attention layer with a compress ratio above 1 in this shard"
        );
    } else {
        println!(
            "[audit] QSA indexer kpool={} top_k={} kv_heads={} head_dim={} · overall churn_jaccard_dist={:.6} churn_replaced_frac={:.6} attended_frac={:.6}",
            s.qsa_kpool[qsa_layers[0]],
            s.qsa_top_k,
            s.kv_heads,
            s.kv_head_dim,
            q.churn_jaccard_dist,
            q.churn_replaced_frac_overall,
            q.attended_frac
        );
        for ls in &q.layers {
            let l = ls.layer;
            let skip: Vec<String> = ls
                .block_skip_frac
                .iter()
                .zip(QSA_BLOCK_SIZES)
                .map(|(&x, b)| format!("block{b}:{x:.4}"))
                .collect();
            println!(
                "  layer {l:3} selects={} mean_pools_visible={:.1} mean_pools_kept={:.1} pool_select_frac={:.6} churn_jaccard={:.6} churn_replaced={:.6} skip=[{}] max_ctx_cells={}",
                ls.selects,
                ls.mean_visible_pools,
                ls.mean_top_pools,
                ls.pool_select_frac,
                ls.churn_jaccard_dist,
                ls.churn_replaced_frac,
                skip.join(" "),
                ls.max_visible_cells
            );
        }
        let max_ctx = q
            .layers
            .iter()
            .map(|l| l.max_visible_cells)
            .max()
            .unwrap_or(0);
        println!(
            "[audit] i8 block-summary storage over the longest context ({} cells; KV at {} B/elem, K and V)",
            max_ctx, s.kv_bytes_per_elem
        );
        for &blk in QSA_BLOCK_SIZES.iter() {
            for (min_max, scaled) in [(false, false), (true, false), (true, true)] {
                let b = s.block_summary_bytes(blk, max_ctx, min_max, scaled);
                println!(
                    "  block-{blk:3} {:<12} per_block={} B n_blocks={} summary={} B vs kv={} B overhead={:.4}%",
                    if min_max { "min/max i8" } else { "mean i8" },
                    b.per_block_bytes,
                    b.n_blocks,
                    b.summary_bytes,
                    b.kv_bytes,
                    b.overhead_pct
                );
            }
        }
    }
}

fn cmd_capture(args: &[String]) {
    refuse_vram_pool();
    let model_path = require_opt(args, "--model");
    let (arch, blocks, nextn, experts) = guard_model_identity(&model_path);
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
    let kv_bytes_per_elem: u16 = take_opt(args, "--kv-bytes-elem")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let prec = parse_prec(take_opt(args, "--prec"));
    let tier_cap: usize = take_opt(args, "--tier-cap")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let tiered_load = has_flag(args, "--tiered").then(|| TieredLoad::new(&model_path, tier_cap));

    let t_hash = Instant::now();
    let weights_sha256 =
        compute_file_sha256(&model_path).unwrap_or_else(|e| panic!("sha256({model_path}): {e}"));
    println!(
        "[capture] gguf={} sha256={} quant={} ({:.2} s)",
        model_path,
        hex_encode(&weights_sha256),
        quant_tag,
        t_hash.elapsed().as_secs_f64()
    );

    let t_load = Instant::now();
    let engine = Engine::load_qwen4_with_profile(
        &model_path,
        prec,
        tiered_load.as_ref().map(|t| t.opts.clone()),
        None,
    )
    .unwrap_or_else(|e| panic!("load {model_path}: {e}"));
    let cfg = engine.config();
    if let Some(t) = &tiered_load {
        assert_eq!(
            (t.hidden, t.moe_dff),
            (cfg.hidden, cfg.moe_dff),
            "the tier budget was derived from the GGUF metadata; the loaded config must agree"
        );
        println!("[capture] {}", t.describe());
    }
    assert_eq!(
        cfg.layers as i64,
        blocks - nextn,
        "the loader's trunk layer count must be block_count - nextn_predict_layers (the MTP draft tail excluded)"
    );
    assert_eq!(
        cfg.n_experts as i64, experts,
        "expert_count as the GGUF states it"
    );
    println!(
        "[capture] loaded arch={arch} layers={} experts={} top_k={} hidden={} moe_dff={} norm_topk_prob={} scoring={:?} idx_top_k={} nkv={} hd={} compress={:?} in {:.2} s peak_rss={:.2} GiB",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        cfg.moe_dff,
        cfg.norm_topk_prob,
        cfg.scoring,
        cfg.idx_top_k,
        cfg.nkv,
        cfg.hd,
        cfg.compress,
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

    let mut shard = FoldShard::new(
        weights_sha256,
        quant_tag,
        corpus_id,
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        order,
    );
    shard.set_routing(cfg.norm_topk_prob, cfg.routed_scale);
    shard.set_kv_shape(
        &cfg.compress,
        cfg.idx_top_k,
        cfg.nkv,
        cfg.hd,
        kv_bytes_per_elem,
    );
    begin_capture_session(shard);
    if tiered_load.is_some() {
        tier_counters_reset();
    }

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
        "[capture] DONE tokens={} in {:.2} s = {:.2} tok/s ({:.2} s/chunk) shard={} ({} B, sha256={}) peak_rss={:.2} GiB",
        total_tokens,
        total_dt,
        total_tokens as f64 / total_dt,
        total_dt / total_chunks.max(1) as f64,
        out_path,
        bytes,
        hex_encode(&shard_sha),
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );
    let total_sigma: i128 = shard
        .reap
        .iter()
        .flat_map(|r| r.iter())
        .map(|a| a.saliency_q32)
        .sum();
    let total_gate: i128 = shard
        .reap
        .iter()
        .flat_map(|r| r.iter())
        .map(|a| a.gate_q32)
        .sum();
    println!(
        "[capture] exact REAP sigma={} gate_mass={} (both Q32.32 integers) over {} routed observations",
        total_sigma,
        total_gate,
        shard.t1.iter().flat_map(|r| r.iter()).sum::<i64>()
    );
    if let Some(t) = tiered_load.as_ref() {
        let on_disk = on_disk_plan(&engine);
        let (uses, nr): (i64, i64) = shard
            .t1
            .iter()
            .zip(&on_disk)
            .flat_map(|(row, disk)| row.iter().zip(disk))
            .fold((0, 0), |(u, n), (&c, &d)| {
                (u + c, n + if d { c } else { 0 })
            });
        print_tier_bill(
            "capture",
            "TIERED BILL",
            "TIERED BILL cold bytes/token",
            uses.max(0) as u64,
            nr.max(0) as u64,
            total_tokens,
            t.plan_bytes,
        );
    }
    print_audits(&shard);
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
    let mut combined =
        FoldShard::load(&from_path).unwrap_or_else(|e| panic!("load {from_path}: {e}"));
    let sub = FoldShard::load(&sub_path).unwrap_or_else(|e| panic!("load {sub_path}: {e}"));
    let before_sha = combined.canonical_sha256();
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
        "[unfold] from={} (sha256={}) minus {} corpus_id={} trajs={} tokens={} bytes={bytes} sha256={}",
        from_path,
        hex_encode(&before_sha),
        sub_path,
        combined.corpus_id,
        combined.trajectory_count,
        combined.token_count,
        hex_encode(&sum)
    );
}

// ── THE MAXIMA THAT DIFFER BETWEEN TWO ABELIAN-IDENTICAL SHARDS ─────────────────────────────────

/// The non-Abelian entries that differ between two shards, named: `(layer, what, a, b)` over
/// fold 7's three maxima, fold 8's worst deviation and fold 9's longest context. After an
/// unfold these are exactly the entries that kept the removed corpus's larger value.
fn vmax_diffs(a: &FoldShard, b: &FoldShard) -> Vec<(usize, &'static str, i128, i128)> {
    let mut out = Vec::new();
    for l in 0..a.n_layers {
        for (what, x, y) in [
            ("vmax_h2", a.vmax.h2_q32[l], b.vmax.h2_q32[l]),
            ("vmax_logit", a.vmax.logit_q32[l], b.vmax.logit_q32[l]),
            ("vmax_y", a.vmax.y_q32[l], b.vmax.y_q32[l]),
            (
                "gate_max_ulp_dev",
                a.gate.max_ulp_dev_q16[l],
                b.gate.max_ulp_dev_q16[l],
            ),
            (
                "qsa_max_visible_cells",
                a.qsa.max_visible_cells[l],
                b.qsa.max_visible_cells[l],
            ),
        ] {
            if x != y {
                out.push((l, what, x, y));
            }
        }
    }
    out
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
                "[verify-equal] IDENTICAL across all 9 folds and canonical bytes sha256={}",
                hex_encode(&a.canonical_sha256())
            );
        }
        Err(e) => {
            eprintln!("[verify-equal] NOT IDENTICAL: {e}");
            match FoldShard::verify_abelian_equal(&a, &b) {
                Ok(()) => {
                    // the group identity holds; only a maximum (an upper bound after an unfold)
                    // or the provenance differs — exit 2, not a failure of the group law
                    match a.vmax_dominates(&b).and_then(|_| b.vmax_dominates(&a)) {
                        Ok(()) => eprintln!(
                            "[verify-equal] ABELIAN-IDENTICAL (exit 2): every additive fold equal; the maxima agree"
                        ),
                        Err(_) => {
                            eprintln!(
                                "[verify-equal] ABELIAN-IDENTICAL (exit 2): every additive fold equal; the maxima differ only as an upper bound after unfold"
                            );
                            for (l, what, x, y) in vmax_diffs(&a, &b) {
                                let units = match what {
                                    "vmax_h2" | "vmax_logit" | "vmax_y" => format!(
                                        " (Q32.32 words; as f64 {:.6e} vs {:.6e})",
                                        x as f64 / 4294967296.0,
                                        y as f64 / 4294967296.0
                                    ),
                                    "gate_max_ulp_dev" => format!(
                                        " (Q16.16; {:.4} vs {:.4} ulp)",
                                        x as f64 / 65536.0,
                                        y as f64 / 65536.0
                                    ),
                                    _ => " (cells)".to_string(),
                                };
                                eprintln!(
                                    "[verify-equal]   layer {l} {what}: {} ({}) vs {} ({}){units}",
                                    x,
                                    args[0],
                                    y,
                                    args[1]
                                );
                            }
                        }
                    }
                    std::process::exit(2);
                }
                Err(e2) => {
                    eprintln!("[verify-equal] ABELIAN FOLDS DIFFER (exit 1): {e2}");
                    std::process::exit(1);
                }
            }
        }
    }
}

// ── THE 25/50/75 PRUNING TABLE ───────────────────────────────────────────────────────────────────

/// The per-layer pruning inputs, carrier tables and tier caps for the 25/50/75 table.
struct PruneSetup {
    saliency: Vec<Vec<i128>>,
    counts: Vec<Vec<i64>>,
    traffic: Vec<Vec<u64>>,
    carrier_err: Vec<Vec<i64>>,
    carrier_bytes: [u64; 4],
    caps: Vec<u64>,
}

impl PruneSetup {
    /// `[carrier][layer]` as `comparison_table` takes it.
    fn carrier_err_by_layer(&self) -> [Vec<i64>; 4] {
        let n_layers = self.carrier_err.len();
        let mut out = [
            vec![0i64; n_layers],
            vec![0; n_layers],
            vec![0; n_layers],
            vec![0; n_layers],
        ];
        for (l, row) in self.carrier_err.iter().enumerate() {
            for j in 0..4 {
                out[j][l] = row[j];
            }
        }
        out
    }
}

fn prune_setup(
    shard: &FoldShard,
    mode: TierWeightMode,
    moe_dff: usize,
    cold_bound: i64,
) -> PruneSetup {
    let (saliency, counts, traffic) = shard.prune_inputs(mode);
    let (carrier_err, carrier_bytes) = shard
        .carrier_tables(moe_dff, cold_bound)
        .unwrap_or_else(|e| panic!("carrier tables: {e}"));
    PruneSetup {
        saliency,
        counts,
        traffic,
        carrier_err,
        carrier_bytes,
        caps: tier_caps(0, u64::MAX).to_vec(),
    }
}

fn build_plans(
    shard: &FoldShard,
    mode: TierWeightMode,
    moe_dff: usize,
    cold_bound: i64,
) -> (Vec<PruneTableRow>, Vec<Vec<Vec<LayerPrunePlan>>>) {
    let setup = prune_setup(shard, mode, moe_dff, cold_bound);
    comparison_table(
        &setup.saliency,
        &setup.counts,
        &setup.traffic,
        &setup.carrier_err_by_layer(),
        &setup.carrier_bytes,
        cold_bound,
        &setup.caps,
        &PRUNE_FRACTIONS,
    )
    .unwrap_or_else(|e| panic!("prune table: {e}"))
}

fn print_prune_table(rows: &[PruneTableRow], title: &str) {
    println!("\n== {title} ==");
    println!(
        "  layer   %  arm            eps_ppm     pruned  kept_sal%  kept_cnt%  overlap  pruned_B  resident_B"
    );
    for r in rows {
        let total = r.layer == usize::MAX;
        println!(
            "  {}{}  {:3}  {:<13} {:>9}  {:>7}  {:>8.4}  {:>8.4}  {:>6.3}  {:>8}  {:>10}",
            if total { "TOTAL" } else { "  l=" },
            if total {
                "".to_string()
            } else {
                r.layer.to_string()
            },
            r.target_pct,
            r.signal.label(),
            r.epsilon_ppm,
            r.pruned,
            r.retained_saliency_pct,
            r.retained_count_pct,
            r.overlap_with_other_arm,
            r.pruned_bytes,
            r.resident_bytes
        );
    }
}

/// TOTAL rows per (arm, fraction) over the shard's own integers: the kept percentages are
/// `Σ_{retained} σ / Σ σ` over EVERY layer's exact `i128` sums (a ratio of sums, never a mean of
/// per-layer rates); the overlap is the Jaccard of the two arms' whole-model pruned sets.
fn total_prune_rows(shard: &FoldShard, plans: &[Vec<Vec<LayerPrunePlan>>]) -> Vec<PruneTableRow> {
    let (saliency, counts, _) = shard.prune_inputs(TierWeightMode::ReapSaliency);
    let mut out = Vec::new();
    for (arm, per_layer) in plans.iter().enumerate() {
        for (fi, &pct) in PRUNE_FRACTIONS.iter().enumerate() {
            let (mut sig_tot, mut sig_ret, mut cnt_tot, mut cnt_ret) = (0i128, 0i128, 0i128, 0i128);
            let (mut pruned, mut n, mut pb, mut rb, mut eps_max) =
                (0usize, 0usize, 0u64, 0u64, 0i64);
            let mut signal = PruneSignal::ReapSaliency;
            let (mut inter, mut union) = (0usize, 0usize);
            for (l, row) in per_layer.iter().enumerate() {
                let p = &row[fi];
                let other = &plans[1 - arm][l][fi];
                signal = p.signal;
                eps_max = eps_max.max(p.epsilon_ppm);
                pruned += p.pruned;
                n += p.formats.len();
                pb += p.pruned_bytes;
                rb += p.resident_bytes;
                for e in 0..p.formats.len() {
                    let a = p.is_pruned(e);
                    let b = other.is_pruned(e);
                    inter += usize::from(a && b);
                    union += usize::from(a || b);
                    sig_tot += saliency[l][e].max(0);
                    cnt_tot += i128::from(counts[l][e].max(0));
                    if !a {
                        sig_ret += saliency[l][e].max(0);
                        cnt_ret += i128::from(counts[l][e].max(0));
                    }
                }
            }
            let frac = |a: i128, b: i128| {
                if b > 0 {
                    100.0 * a as f64 / b as f64
                } else {
                    0.0
                }
            };
            out.push(PruneTableRow {
                layer: usize::MAX,
                target_pct: pct,
                signal,
                epsilon_ppm: eps_max,
                pruned,
                n_experts: n,
                retained_saliency_pct: frac(sig_ret, sig_tot),
                retained_count_pct: frac(cnt_ret, cnt_tot),
                overlap_with_other_arm: if union == 0 {
                    1.0
                } else {
                    inter as f64 / union as f64
                },
                pruned_bytes: pb,
                resident_bytes: rb,
            });
        }
    }
    out
}

fn prune_rows_json(
    shard: &FoldShard,
    setup: &PruneSetup,
    rows: &[PruneTableRow],
    totals: &[PruneTableRow],
) -> String {
    let mut j = String::from("{\n  \"weights_sha256\": ");
    j.push_str(&json_escape(&hex_encode(&shard.weights_sha256)));
    j.push_str(",\n  \"quant_tag\": ");
    j.push_str(&json_escape(&shard.quant_tag));
    j.push_str(",\n  \"corpus_id\": ");
    j.push_str(&json_escape(&shard.corpus_id));
    j.push_str(",\n  \"signals\": [\"reap_saliency\", \"usage_count\"],\n  \"fractions_pct\": [");
    j.push_str(
        &PRUNE_FRACTIONS
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", "),
    );
    j.push_str("],\n  \"carrier_bytes\": {");
    for (i, name) in FORMAT_CARRIER_NAMES.iter().enumerate() {
        if i > 0 {
            j.push_str(", ");
        }
        let b = if i < 4 { setup.carrier_bytes[i] } else { 0 };
        j.push_str(&format!("{}: {b}", json_escape(name)));
    }
    j.push_str("},\n  \"rows\": [\n");
    let all: Vec<&PruneTableRow> = rows.iter().chain(totals.iter()).collect();
    for (i, r) in all.iter().enumerate() {
        if i > 0 {
            j.push_str(",\n");
        }
        j.push_str(&format!(
            "    {{\"layer\": {}, \"pct\": {}, \"arm\": {}, \"epsilon_ppm\": {}, \"pruned\": {}, \"n_experts\": {}, \"kept_saliency_pct\": {}, \"kept_count_pct\": {}, \"overlap\": {}, \"pruned_bytes\": {}, \"resident_bytes\": {}}}",
            if r.layer == usize::MAX { "null".to_string() } else { r.layer.to_string() },
            r.target_pct,
            json_escape(r.signal.label()),
            r.epsilon_ppm,
            r.pruned,
            r.n_experts,
            json_num(r.retained_saliency_pct),
            json_num(r.retained_count_pct),
            json_num(r.overlap_with_other_arm),
            r.pruned_bytes,
            r.resident_bytes
        ));
    }
    j.push_str("\n  ]\n}\n");
    j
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
    let sidecar_bytes = prof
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
        "[plan] sidecar={out_path} bytes={sidecar_bytes} ({:.3} MiB) weights_sha256={} quant={} mode={} lambda={lambda} heads_f16={heads_f16}",
        sidecar_bytes as f64 / (1024.0 * 1024.0),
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
        "[plan] cold format histogram (choose_expert_format + Lloyd act2) {}={} {}={} {}={} {}={}",
        FORMAT_CARRIER_NAMES[0],
        hist[0],
        FORMAT_CARRIER_NAMES[1],
        hist[1],
        FORMAT_CARRIER_NAMES[2],
        hist[2],
        FORMAT_CARRIER_NAMES[3],
        hist[3]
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
            "[plan] layer 0 lloyd_ppm(q8={},q4={},q2={}) prune-first=[{}] highest-reap=[{}]",
            lc0.lloyd_q8_ppm,
            lc0.lloyd_q4_ppm,
            lc0.lloyd_q2_ppm,
            bottom3.join(", "),
            top3.join(", "),
        );
    }

    // The 25/50/75 pruning table: both arms, every layer, plus totals.
    let setup = prune_setup(&shard, mode, moe_dff, cold_bound);
    let (rows, plans) = build_plans(&shard, mode, moe_dff, cold_bound);
    let totals = total_prune_rows(&shard, &plans);
    print_prune_table(
        &rows,
        "25/50/75% PRUNED per layer: exact REAP saliency vs naive usage count (law C with the 0-byte pruned row; eps by bisection)",
    );
    print_prune_table(
        &totals,
        "25/50/75% PRUNED totals over every layer (ratios of exact integer sums)",
    );
    println!(
        "[plan] bytes of one expert by carrier {}={} {}={} {}={} {}={} pruned=0",
        FORMAT_CARRIER_NAMES[0],
        setup.carrier_bytes[0],
        FORMAT_CARRIER_NAMES[1],
        setup.carrier_bytes[1],
        FORMAT_CARRIER_NAMES[2],
        setup.carrier_bytes[2],
        FORMAT_CARRIER_NAMES[3],
        setup.carrier_bytes[3]
    );

    if let Some(json_path) = take_opt(args, "--prune-json") {
        let j = prune_rows_json(&shard, &setup, &rows, &totals);
        std::fs::write(&json_path, j).unwrap_or_else(|e| panic!("write {json_path}: {e}"));
        println!("[plan] prune table JSON written to {json_path}");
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
        let reap_sum: i128 = s
            .reap
            .iter()
            .flat_map(|r| r.iter())
            .map(|a| a.saliency_q32)
            .sum();
        println!(
            "WFSHRD01 v{} path={path} bytes={} sha256={}\n  weights_sha256={} quant={} corpus_id={} recipe={:?}\n  trajs={} tokens={} shape={}x{} top_k={} hidden={} routing_norm={} routed_scale={} kv=({}h x {}d, {} B/elem, idx_top_k {}) kpool={:?}\n  t1_uses={} reap_sigma={} (Q32.32)",
            WFSHARD_VERSION,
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
            s.routing_norm,
            s.routed_scale(),
            s.kv_heads,
            s.kv_head_dim,
            s.kv_bytes_per_elem,
            s.qsa_top_k,
            s.qsa_kpool,
            t1_sum,
            reap_sum
        );
        print_audits(&s);
    } else if bytes.starts_with(b"WFPROF01") {
        let p = WfProfile::from_bytes(&bytes).unwrap_or_else(|e| panic!("parse profile: {e}"));
        let mut hist = [0usize; 4];
        for r in &p.cold_carrier {
            for &c in r {
                hist[(c as usize).min(3)] += 1;
            }
        }
        println!(
            "WFPROF01 path={path} bytes={} ({:.3} MiB)\n  weights_sha256={} quant={} corpus_id={} trajs={} tokens={}\n  shape={}x{} top_k={} mode={} lambda={} heads_f16={} pairs={}\n  cold_carriers {}={} {}={} {}={} {}={}",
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

fn score_ridge_pair(head: &RouteHeadsPair, logits: &[f32], top_k: usize) -> Vec<usize> {
    let n = head.mean.len();
    let x: Vec<f32> = logits
        .iter()
        .zip(&head.mean)
        .zip(&head.scale)
        .take(n)
        .map(|((&lv, &m), &s)| (lv - m) / s)
        .collect();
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
    heads: Option<&RouteHeads>,
    clm_readers: Option<&[Reader]>,
    replan_states: Option<&[LayerProfileState]>,
    replan_alpha: f64,
) -> ArmStats {
    let pin_k = (cap * pin_frac_num) / pin_frac_den;
    let mut caches: Vec<LayerCacheSim> = (0..n_layers)
        .map(|l| match traffic {
            None => LayerCacheSim::new(n_experts, cap, &[], &[]),
            Some(tr) => {
                let ord = ranked_experts_by_traffic(&tr[l]);
                let k = pin_k.min(ord.len());
                LayerCacheSim::new(n_experts, cap, &ord[..k], &ord[k..])
            }
        })
        .collect();

    let mut stats = ArmStats::default();
    let expert_bytes = vec![QWEN4_EXPERT_BYTES_DEFAULT; n_experts];

    for traj in trajs {
        let mut replanned = false;
        let mut prefill_tally = PrefillRequestTally::new(n_layers, n_experts);
        let mut clm_hist: Vec<Vec<u8>> = vec![Vec::new(); n_layers];

        for tok_recs in traj {
            let is_dec = tok_recs
                .first()
                .map(|r| r.is_decode_region)
                .unwrap_or(false);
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
                            let k = pin_k.min(ord.len());
                            caches[l].reconfigure(cap, &ord[..k], &ord[k..]);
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

                for o in &rec.sel {
                    let sal = o.saliency_f64();
                    let (hit, pf_hit) = caches[l].touch_demand(o.expert);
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

                if l + 1 < n_layers {
                    if let Some(hds) = heads {
                        if let Some(pair) = hds.pairs.get(l) {
                            let mut pf = score_ridge_pair(pair, &rec.logits, 8);
                            if let Some(readers) = clm_readers {
                                let nl = l + 1;
                                let ctx = &clm_hist[nl];
                                if !ctx.is_empty() {
                                    let dist = readers[nl].dist(ctx);
                                    let best_clm = (0..n_experts.min(256))
                                        .max_by(|&a, &b| dist[a].total_cmp(&dist[b]))
                                        .unwrap_or(0);
                                    if dist[best_clm] > 0.05 && !pf.contains(&best_clm) {
                                        if let Some(last) = pf.last_mut() {
                                            *last = best_clm;
                                        }
                                    }
                                }
                            }
                            next_pf = Some(pf);
                        }
                    }
                }
                if let Some(top1) = rec.sel.first() {
                    if top1.expert < 256 {
                        clm_hist[l].push(top1.expert as u8);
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

/// `[layer][token]` routed observations of the whole held-out trace, for the prune measurement.
fn records_by_layer(
    records: &[EvalRouteRecord],
    n_layers: usize,
) -> Vec<Vec<Vec<ReapObservation>>> {
    let mut out = vec![Vec::new(); n_layers];
    for rec in records {
        out[rec.layer].push(rec.sel.clone());
    }
    out
}

fn cmd_eval(args: &[String]) {
    refuse_vram_pool();
    let model_path = require_opt(args, "--model");
    let _ = guard_model_identity(&model_path);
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
    let moe_dff: usize = take_opt(args, "--moe-dff")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let cold_bound: i64 = take_opt(args, "--cold-bound")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    // `--tiered`: BOTH passes run on a tiered engine (the trace pass that feeds the prune
    // impact and the simulated arms, then the measured pass reading the TIER_* counters) — the
    // router is resident and a fetched expert is the resident one bitwise, so the trace is the
    // untiered engine's. Without it, the one trace pass is the untiered reference and no
    // measured tiered pass follows.
    let tier_cap: usize = take_opt(args, "--tier-cap")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let tiered_load = has_flag(args, "--tiered").then(|| TieredLoad::new(&model_path, tier_cap));

    let profile =
        WfProfile::load(&profile_path).unwrap_or_else(|e| panic!("load {profile_path}: {e}"));
    let sidecar_bytes = profile.to_bytes().len();
    println!(
        "[eval] sidecar={profile_path} bytes={sidecar_bytes} ({:.3} MiB) weights_sha256={} quant={}",
        sidecar_bytes as f64 / (1024.0 * 1024.0),
        hex_encode(&profile.weights_sha256),
        profile.quant_tag
    );
    let shard = FoldShard::load(&shard_path).unwrap_or_else(|e| panic!("load {shard_path}: {e}"));
    let mixed_profile = mixed_prof_path
        .as_ref()
        .map(|p| WfProfile::load(p).unwrap_or_else(|e| panic!("load {p}: {e}")));

    let engine = Engine::load_qwen4_with_profile(
        &model_path,
        prec,
        tiered_load.as_ref().map(|t| t.opts.clone()),
        Some(&profile),
    )
    .unwrap_or_else(|e| panic!("load {model_path} with profile: {e}"));
    let cfg = engine.config();
    if let Some(t) = &tiered_load {
        assert_eq!(
            (t.hidden, t.moe_dff),
            (cfg.hidden, cfg.moe_dff),
            "the tier budget was derived from the GGUF metadata; the loaded config must agree"
        );
        println!("[eval] {}", t.describe());
    }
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

    if tiered_load.is_some() {
        tier_counters_reset();
    }
    begin_trace_capture();
    let t_fwd = Instant::now();
    for (ti, (prompt_len, toks)) in tok_trajs.iter().enumerate() {
        trace_capture_begin_trajectory(ti, *prompt_len);
        let _ = engine.prefill_qwen4_chunked(toks, chunk, prefill_rows);
    }
    let fwd_s = t_fwd.elapsed().as_secs_f64().max(1e-9);
    let records = finish_trace_capture();
    println!(
        "[eval] MEASURED prefill throughput ({}) {} tokens in {:.2} s = {:.2} tok/s, {} route records",
        if tiered_load.is_some() {
            format!("tiered trace pass, cap {tier_cap}")
        } else {
            "untiered reference".to_string()
        },
        total_tokens,
        fwd_s,
        total_tokens as f64 / fwd_s,
        records.len()
    );
    if let Some(t) = tiered_load.as_ref() {
        let on_disk = on_disk_plan(&engine);
        let uses: u64 = records.iter().map(|r| r.sel.len() as u64).sum();
        let nr: u64 = records
            .iter()
            .map(|r| r.sel.iter().filter(|o| on_disk[r.layer][o.expert]).count() as u64)
            .sum();
        print_tier_bill(
            "eval",
            "TIERED BILL (trace pass)",
            "TIERED BILL (trace pass) cold bytes/token",
            uses,
            nr,
            total_tokens,
            t.plan_bytes,
        );
    }

    // Group records into [traj][tok][layer]
    let mut by_traj: Vec<BTreeMap<usize, Vec<&EvalRouteRecord>>> =
        vec![BTreeMap::new(); tok_trajs.len()];
    for rec in &records {
        if rec.traj_idx < by_traj.len() {
            by_traj[rec.traj_idx]
                .entry(rec.tok_in_traj)
                .or_default()
                .push(rec);
        }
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

    // 0. The held-out pruning impact of both arms at 25/50/75: exact integer sums over the trace
    {
        let setup = prune_setup(&shard, TierWeightMode::ReapSaliency, moe_dff, cold_bound);
        let (_rows, plans) = build_plans(&shard, TierWeightMode::ReapSaliency, moe_dff, cold_bound);
        let by_layer = records_by_layer(&records, n_layers);
        let held_counts = heldout_count_tally(&by_layer, n_experts);
        let held_total: u64 = held_counts.iter().flat_map(|r| r.iter()).sum();
        println!(
            "\n== HELD-OUT PRUNING IMPACT, MEASURED on the whole held-out trajectories (law-T tally of {held_total} routed uses; exact integer sums) =="
        );
        println!(
            "  arm            %   events_hit%   obs_hit%   gate_mass_dropped%   saliency_dropped%"
        );
        for per_layer in &plans {
            for (fi, &pct) in PRUNE_FRACTIONS.iter().enumerate() {
                let plan_row: Vec<LayerPrunePlan> =
                    per_layer.iter().map(|r| r[fi].clone()).collect();
                let st = measure_heldout(&by_layer, &plan_row);
                println!(
                    "  {:<13} {:3}  {:>11.4}  {:>9.4}  {:>19.4}  {:>18.4}",
                    plan_row[0].signal.label(),
                    pct,
                    st.event_hit_pct(),
                    st.observation_hit_pct(),
                    st.gate_mass_dropped_pct(),
                    st.saliency_dropped_pct()
                );
            }
        }
        let totals = total_prune_rows(&shard, &plans);
        print_prune_table(
            &totals,
            "the calibration's own view of the same arms (ratios of exact integer sums)",
        );
        let _ = setup.caps;
    }

    // 1. Measure real O(E^2 + E*T) prefill-to-decode re-plan latency at model shape (L=40, E=256)
    let layer_states: Vec<LayerProfileState> = (0..n_layers)
        .map(|l| profile.layer_profile_state(l, Some(TierWeightMode::ReapSaliency)))
        .collect();
    let state_refs: Vec<Option<&LayerProfileState>> = layer_states.iter().map(Some).collect();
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
        let rr = replan_all_layers(
            &state_refs,
            &bench_tally,
            &bytes_refs,
            &caps_vec,
            replan_alpha,
        )
        .expect("replan benchmark");
        replan_us.push(rr.elapsed_us);
    }
    replan_us.sort_unstable();
    println!(
        "\n[eval] O(E^2 + E*T) replan latency at E={n_experts}, L={n_layers} min={:.3} ms median={:.3} ms p95={:.3} ms",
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
                            for o in &nxt.sel {
                                let te = o.expert;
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
                    for o in &rec.sel {
                        clm_tot += 1;
                        if top8.contains(&o.expert) {
                            clm_r8 += 1;
                        }
                    }
                }
                if let Some(top1) = rec.sel.first() {
                    if top1.expert < 256 {
                        hist[l].push(top1.expert as u8);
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

    let mut touched_per_layer: Vec<HashSet<usize>> = vec![HashSet::new(); n_layers];
    for traj in &grouped {
        for tok in traj {
            for rec in tok {
                for o in &rec.sel {
                    touched_per_layer[rec.layer].insert(o.expert);
                }
            }
        }
    }
    let mean_touched =
        touched_per_layer.iter().map(HashSet::len).sum::<usize>() as f64 / n_layers.max(1) as f64;
    println!(
        "\n[eval] heldout distinct experts touched per layer mean={:.1}/{} ({:.1}%)",
        mean_touched,
        n_experts,
        100.0 * mean_touched / n_experts as f64
    );

    // 3. Five-arm held-out comparison table (SIMULATED: trace replay under a slot cap)
    let t1_traffic = profile.tier_traffic(Some(TierWeightMode::Count));
    let reap_traffic = profile.tier_traffic(Some(TierWeightMode::ReapSaliency));

    println!(
        "\n== HELD-OUT 5-ARM COMPARISON, SIMULATED trace replay (total_slots=cap per layer: half pinned + half LRU for profiled arms; {} B/expert) ==",
        QWEN4_EXPERT_BYTES_DEFAULT
    );
    println!(
        "  cap  arm                                   hit%   reap%   dec_hit%  dec_reap%  miss/tok   MB/tok   pf/tok"
    );
    for &cap in &caps {
        let arms: Vec<(&str, ArmStats)> = vec![
            (
                "(i)  No profile / LRU baseline",
                run_sim_arm(
                    &grouped, n_layers, n_experts, cap, 0, 1, None, None, None, None, 0.0,
                ),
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
                st.pf_reads_per_tok(total_tokens)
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
                st_m.pf_reads_per_tok(total_tokens)
            );
        }
        println!();
    }

    // 4. MEASURED tiered held-out pass: a fresh tiered load (a cold fetch cache), the profile's
    // plan, the TIER_* counters
    if let Some(t) = tiered_load.as_ref() {
        let plan_bytes = t.plan_bytes;
        drop(engine);
        drop(records);
        let t_load = Instant::now();
        let eng_t = Engine::load_qwen4_with_profile(
            &model_path,
            prec,
            Some(t.opts.clone()),
            Some(&profile),
        )
        .unwrap_or_else(|e| panic!("tiered load: {e}"));
        println!(
            "\n== HELD-OUT TIERED PASS, MEASURED ({}; loaded in {:.1} s) ==",
            t.describe(),
            t_load.elapsed().as_secs_f64()
        );
        tier_counters_reset();
        begin_prefill_replan_tally(n_layers, n_experts);
        let t_t = Instant::now();
        for (_, toks) in &tok_trajs {
            let _ = eng_t.prefill_qwen4_chunked(toks, chunk, prefill_rows);
        }
        let tiered_s = t_t.elapsed().as_secs_f64().max(1e-9);
        let tally = finish_prefill_replan_tally().expect("tally armed");
        let on_disk = on_disk_plan(&eng_t);
        let (uses, nr): (u64, u64) = tally
            .counts
            .iter()
            .zip(&on_disk)
            .flat_map(|(row, disk)| row.iter().zip(disk))
            .fold((0, 0), |(u, n), (&c, &d)| {
                (u + c, n + if d { c } else { 0 })
            });
        let pf = (
            TIER_PREFETCH_READS.load(Relaxed),
            TIER_PREFETCH_HITS.load(Relaxed),
            TIER_PREFETCH_WASTED.load(Relaxed),
        );
        println!(
            "[eval] MEASURED tiered prefill throughput {} tokens in {:.2} s = {:.2} tok/s",
            total_tokens,
            tiered_s,
            total_tokens as f64 / tiered_s
        );
        print_tier_bill(
            "eval",
            "MEASURED held-out hit rate",
            "MEASURED cold bytes/token",
            uses,
            nr,
            total_tokens,
            plan_bytes,
        );
        println!(
            "[eval] MEASURED prefetch reads={} hits={} wasted={}",
            pf.0, pf.1, pf.2
        );
    }
}

fn cmd_verify_serve(args: &[String]) {
    let model_path = require_opt(args, "--model");
    let _ = guard_model_identity(&model_path);
    let profile_path = require_opt(args, "--profile");
    let prompt_file = require_opt(args, "--prompt-file");
    let gen_tokens: usize = take_opt(args, "--gen-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let tier_bytes: u64 = take_opt(args, "--tier-bytes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(52_428_800);
    let prec = parse_prec(take_opt(args, "--prec"));

    let prof =
        WfProfile::load(&profile_path).unwrap_or_else(|e| panic!("load {profile_path}: {e}"));
    let sidecar_bytes = prof.to_bytes().len();

    let mut bad_prof =
        WfProfile::load(&profile_path).unwrap_or_else(|e| panic!("reparse {profile_path}: {e}"));
    bad_prof.weights_sha256[0] ^= 0xff;
    let err = Engine::load_qwen4_with_profile(&model_path, prec, None, Some(&bad_prof))
        .err()
        .expect("mismatched weights_sha256 MUST fail closed");
    println!("[verify-serve] fail-closed hash check PASSED: {err}");

    let t_load = Instant::now();
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: tier_bytes,
        traffic: None,
    };
    let engine = Engine::load_qwen4_with_profile(&model_path, prec, Some(opts), Some(&prof))
        .unwrap_or_else(|e| panic!("valid wfprof load refused: {e}"));
    println!(
        "[verify-serve] loaded with valid .wfprof ({sidecar_bytes} B) in {:.2} s (tier1_budget={} B/layer) peak_rss={:.2} GiB",
        t_load.elapsed().as_secs_f64(),
        tier_bytes,
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );

    let tk = tokenizer_for(&model_path);
    let prompt_txt =
        std::fs::read_to_string(&prompt_file).unwrap_or_else(|e| panic!("read {prompt_file}: {e}"));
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

    let bill = || {
        (
            TIER_FETCHES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_PREFETCH_READS.load(Relaxed),
            TIER_PREFETCH_HITS.load(Relaxed),
            TIER_PREFETCH_WASTED.load(Relaxed),
        )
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
    let bill_a = bill();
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
    let bill_b = bill();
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
