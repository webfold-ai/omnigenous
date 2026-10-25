// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of calculon/llm/validation.py (github.com/calculon-ai/calculon commit
// caa4b11f8fe1fee3ba57adaacb7590d7deabd053), Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0. The published
// targets are transcribed from Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models",
// arXiv 2205.05198 (Figure 1, Figure 7, Table 5), exactly as upstream hard-codes them; the execution JSONs are upstream's.
//
//! The three published-number checks (`seqsel_fig1`, `seqsel_fig7`, `seqsel_tab5`), run against the embedded upstream
//! inputs. Upstream never shipped its own measured errors; this module computes ours and reports them honestly.

use crate::assemble::evaluate;
use crate::json::Res;
use crate::model::ModelSpec;
use crate::strategy::Strategy;
use crate::system::SystemSpec;

const GIB: f64 = 1073741824.0;

const MODELS: [(&str, &str); 4] = [
    ("megatron-22B", include_str!("../upstream/models/megatron-22B.json")),
    ("gpt3-175B", include_str!("../upstream/models/gpt3-175B.json")),
    ("turing-530B", include_str!("../upstream/models/turing-530B.json")),
    ("megatron-1T", include_str!("../upstream/models/megatron-1T.json")),
];

const EXES: &[(&str, &str, &str)] = &[
    ("fig1", "gpt3-175B_none", include_str!("../upstream/validation/seqsel/fig1/gpt3-175B_none.json")),
    ("fig1", "gpt3-175B_seqsel", include_str!("../upstream/validation/seqsel/fig1/gpt3-175B_seqsel.json")),
    ("fig1", "megatron-1T_none", include_str!("../upstream/validation/seqsel/fig1/megatron-1T_none.json")),
    ("fig1", "megatron-1T_seqsel", include_str!("../upstream/validation/seqsel/fig1/megatron-1T_seqsel.json")),
    ("fig1", "megatron-22B_none", include_str!("../upstream/validation/seqsel/fig1/megatron-22B_none.json")),
    ("fig1", "megatron-22B_seqsel", include_str!("../upstream/validation/seqsel/fig1/megatron-22B_seqsel.json")),
    ("fig1", "turing-530B_none", include_str!("../upstream/validation/seqsel/fig1/turing-530B_none.json")),
    ("fig1", "turing-530B_seqsel", include_str!("../upstream/validation/seqsel/fig1/turing-530B_seqsel.json")),
    ("fig7", "gpt3-175B_full", include_str!("../upstream/validation/seqsel/fig7/gpt3-175B_full.json")),
    ("fig7", "gpt3-175B_none", include_str!("../upstream/validation/seqsel/fig7/gpt3-175B_none.json")),
    ("fig7", "gpt3-175B_sel", include_str!("../upstream/validation/seqsel/fig7/gpt3-175B_sel.json")),
    ("fig7", "gpt3-175B_seq", include_str!("../upstream/validation/seqsel/fig7/gpt3-175B_seq.json")),
    ("fig7", "gpt3-175B_seqsel", include_str!("../upstream/validation/seqsel/fig7/gpt3-175B_seqsel.json")),
    ("fig7", "megatron-1T_full", include_str!("../upstream/validation/seqsel/fig7/megatron-1T_full.json")),
    ("fig7", "megatron-1T_none", include_str!("../upstream/validation/seqsel/fig7/megatron-1T_none.json")),
    ("fig7", "megatron-1T_sel", include_str!("../upstream/validation/seqsel/fig7/megatron-1T_sel.json")),
    ("fig7", "megatron-1T_seq", include_str!("../upstream/validation/seqsel/fig7/megatron-1T_seq.json")),
    ("fig7", "megatron-1T_seqsel", include_str!("../upstream/validation/seqsel/fig7/megatron-1T_seqsel.json")),
    ("fig7", "megatron-22B_full", include_str!("../upstream/validation/seqsel/fig7/megatron-22B_full.json")),
    ("fig7", "megatron-22B_none", include_str!("../upstream/validation/seqsel/fig7/megatron-22B_none.json")),
    ("fig7", "megatron-22B_sel", include_str!("../upstream/validation/seqsel/fig7/megatron-22B_sel.json")),
    ("fig7", "megatron-22B_seq", include_str!("../upstream/validation/seqsel/fig7/megatron-22B_seq.json")),
    ("fig7", "megatron-22B_seqsel", include_str!("../upstream/validation/seqsel/fig7/megatron-22B_seqsel.json")),
    ("fig7", "turing-530B_full", include_str!("../upstream/validation/seqsel/fig7/turing-530B_full.json")),
    ("fig7", "turing-530B_none", include_str!("../upstream/validation/seqsel/fig7/turing-530B_none.json")),
    ("fig7", "turing-530B_sel", include_str!("../upstream/validation/seqsel/fig7/turing-530B_sel.json")),
    ("fig7", "turing-530B_seq", include_str!("../upstream/validation/seqsel/fig7/turing-530B_seq.json")),
    ("fig7", "turing-530B_seqsel", include_str!("../upstream/validation/seqsel/fig7/turing-530B_seqsel.json")),
    ("tab5", "gpt3-175B_full", include_str!("../upstream/validation/seqsel/tab5/gpt3-175B_full.json")),
    ("tab5", "gpt3-175B_seqsel", include_str!("../upstream/validation/seqsel/tab5/gpt3-175B_seqsel.json")),
    ("tab5", "megatron-1T_full", include_str!("../upstream/validation/seqsel/tab5/megatron-1T_full.json")),
    ("tab5", "megatron-1T_seqsel", include_str!("../upstream/validation/seqsel/tab5/megatron-1T_seqsel.json")),
    ("tab5", "megatron-22B_full", include_str!("../upstream/validation/seqsel/tab5/megatron-22B_full.json")),
    ("tab5", "megatron-22B_seqsel", include_str!("../upstream/validation/seqsel/tab5/megatron-22B_seqsel.json")),
    ("tab5", "turing-530B_full", include_str!("../upstream/validation/seqsel/tab5/turing-530B_full.json")),
    ("tab5", "turing-530B_seqsel", include_str!("../upstream/validation/seqsel/tab5/turing-530B_seqsel.json")),
];

pub const SYSTEM_80E: &str = include_str!("../upstream/systems/a100_80e.json");
pub const SYSTEM_80G: &str = include_str!("../upstream/systems/a100_80g.json");

/// Figure 1 profiled GiB: (model, mode, parameters+optimizer, activations). Transcribed from upstream `kProfile`.
pub const FIG1: [(&str, &str, f64, f64); 8] = [
    ("megatron-22B", "none", 45.5625, 59.25),
    ("megatron-22B", "seqsel", 45.5625, 9.5625),
    ("gpt3-175B", "none", 45.5625, 66.84375),
    ("gpt3-175B", "seqsel", 45.5625, 12.3515625),
    ("turing-530B", "none", 31.640625, 114.0234375),
    ("turing-530B", "seqsel", 31.640625, 23.076171875),
    ("megatron-1T", "none", 32.958984375, 131.25),
    ("megatron-1T", "seqsel", 32.958984375, 26.5625),
];

/// Figure 7 relative activation memory in percent of `none`: (model, mode, percent).
pub const FIG7: [(&str, &str, f64); 20] = [
    ("megatron-22B", "none", 100.00),
    ("megatron-22B", "seq", 66.84),
    ("megatron-22B", "sel", 49.42),
    ("megatron-22B", "seqsel", 16.18),
    ("megatron-22B", "full", 7.64),
    ("gpt3-175B", "none", 100.00),
    ("gpt3-175B", "seq", 62.04),
    ("gpt3-175B", "sel", 56.53),
    ("gpt3-175B", "seqsel", 18.49),
    ("gpt3-175B", "full", 8.71),
    ("turing-530B", "none", 100.00),
    ("turing-530B", "seq", 58.31),
    ("turing-530B", "sel", 62.04),
    ("turing-530B", "seqsel", 20.27),
    ("turing-530B", "full", 9.42),
    ("megatron-1T", "none", 100.00),
    ("megatron-1T", "seq", 58.31),
    ("megatron-1T", "sel", 62.04),
    ("megatron-1T", "seqsel", 20.27),
    ("megatron-1T", "full", 9.42),
];

/// Table 5 batch time in seconds: (model, mode, seconds).
pub const TAB5: [(&str, &str, f64); 8] = [
    ("megatron-22B", "full", 1.42),
    ("megatron-22B", "seqsel", 1.10),
    ("gpt3-175B", "full", 18.13),
    ("gpt3-175B", "seqsel", 13.75),
    ("turing-530B", "full", 49.05),
    ("turing-530B", "seqsel", 37.83),
    ("megatron-1T", "full", 94.42),
    ("megatron-1T", "seqsel", 71.49),
];

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub suite: &'static str,
    pub metric: &'static str,
    pub model: &'static str,
    pub mode: &'static str,
    pub published: f64,
    pub computed: f64,
    /// Signed percent error, (computed - published) / published * 100. (Upstream prints 100*(1-computed/published).)
    pub err_pct: f64,
    /// Tier-1 memory requirement in GiB (Table 5 only).
    pub mem_gib: Option<f64>,
}

fn exe(suite: &str, model: &str, mode: &str) -> Res<Strategy> {
    let key = format!("{model}_{mode}");
    let (_, _, text) = EXES.iter().find(|(s, k, _)| *s == suite && *k == key).ok_or_else(|| format!("no execution {suite}/{key}"))?;
    Strategy::from_json(text)
}

fn app(model: &str) -> Res<ModelSpec> {
    let (_, text) = MODELS.iter().find(|(n, _)| *n == model).ok_or_else(|| format!("no model {model}"))?;
    ModelSpec::from_calculon_json(text, model)
}

fn row(
    suite: &'static str,
    metric: &'static str,
    model: &'static str,
    mode: &'static str,
    published: f64,
    computed: f64,
    mem_gib: Option<f64>,
) -> Row {
    Row { suite, metric, model, mode, published, computed, err_pct: (computed - published) / published * 100.0, mem_gib }
}

/// Figure 1: parameters+optimizer and activation GiB, none vs sequence-parallel+selective, on the `a100_80e` system.
pub fn fig1() -> Res<Vec<Row>> {
    let sys = SystemSpec::from_json(SYSTEM_80E, "a100_80e")?;
    let mut rows = Vec::new();
    for (model, mode, par_opt, act) in FIG1 {
        let s = evaluate(&app(model)?, &sys, &exe("fig1", model, mode)?).map_err(|e| e.to_string())?;
        rows.push(row("fig1", "par_opt_gib", model, mode, par_opt, (s.weight_space + s.weight_grad_space + s.optimizer_space) / GIB, None));
        rows.push(row("fig1", "act_gib", model, mode, act, s.act_space / GIB, None));
    }
    Ok(rows)
}

/// Figure 7: activation memory (stored plus checkpoints) relative to `none`, five modes.
pub fn fig7() -> Res<Vec<Row>> {
    let sys = SystemSpec::from_json(SYSTEM_80E, "a100_80e")?;
    let mut rows = Vec::new();
    let mut base = 0.0;
    for (model, mode, pct) in FIG7 {
        let s = evaluate(&app(model)?, &sys, &exe("fig7", model, mode)?).map_err(|e| e.to_string())?;
        let raw = s.act_space + s.act_checkpoint;
        if mode == "none" {
            base = raw;
        }
        rows.push(row("fig7", "act_rel_pct", model, mode, pct, raw / base * 100.0, None));
    }
    Ok(rows)
}

/// Table 5: end-to-end batch time on the `a100_80g` system.
pub fn tab5() -> Res<Vec<Row>> {
    let sys = SystemSpec::from_json(SYSTEM_80G, "a100_80g")?;
    let mut rows = Vec::new();
    for (model, mode, secs) in TAB5 {
        let s = evaluate(&app(model)?, &sys, &exe("tab5", model, mode)?).map_err(|e| e.to_string())?;
        rows.push(row("tab5", "batch_time_s", model, mode, secs, s.total_time, Some(s.tier1_req / GIB)));
    }
    Ok(rows)
}

pub fn run_all() -> Res<Vec<Row>> {
    let mut v = fig1()?;
    v.extend(fig7()?);
    v.extend(tab5()?);
    Ok(v)
}

/// (mean absolute, max absolute) percent error over the rows.
pub fn summary(rows: &[Row]) -> (f64, f64) {
    if rows.is_empty() {
        return (0.0, 0.0);
    }
    let abs: Vec<f64> = rows.iter().map(|r| r.err_pct.abs()).collect();
    (abs.iter().sum::<f64>() / abs.len() as f64, abs.iter().cloned().fold(0.0, f64::max))
}
