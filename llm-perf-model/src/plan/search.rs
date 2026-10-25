// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of `OptimalExecution.search`, `update_list` and the candidate generators
// (`Llm.get_all_tensor_parallelisms`, `get_all_pipeline_parallelisms`, `get_valid_pipeline_interleavings`,
// `get_valid_microbatch_sizes`, `get_batch_size`) from calculon/llm/optimal_execution.py and llm.py
// (github.com/calculon-ai/calculon commit caa4b11f8fe1fee3ba57adaacb7590d7deabd053), Copyright 2022 Michael Isaev,
// Nic McDonald, Apache-2.0. See NOTICE. Modifications: std::thread::scope instead of multiprocessing.Pool; cheap pruning
// before the full evaluation (divisibility, network fit, a closed-form memory lower bound, an ideal-FLOPs time lower
// bound); a deterministic order (step time, then memory headroom, then the strategy text); `all` mode (upstream's
// `llm-all-executions`); the WAN tiers are never offered to TP/PP/DP; kv-head divisibility.
//
//! Strategy search: the inner loop of a planner. Hardware is fixed, the strategy varies.

use crate::assemble::{check_network_assignments, evaluate, Stats};
use crate::model::ModelSpec;
use crate::strategy::{AttnKind, Overlap, PerfError, Recompute, Strategy, SyncPolicy, TpComm};
use crate::system::{Dtype, SystemSpec};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// A result with its rank in the final order (0 is best).
#[derive(Clone, Debug)]
pub struct Ranked<T> {
    pub rank: usize,
    /// Seconds per global batch.
    pub step_s: f64,
    /// Free tier-1 bytes; the tie-break after step time.
    pub headroom: f64,
    pub item: T,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub strategy: Strategy,
    pub stats: Stats,
}

#[derive(Clone, Debug)]
pub struct SearchSpace {
    pub num_procs: u64,
    /// Upstream: the batch is the largest multiple of dp not above this.
    pub max_batch: u64,
    /// When set, every candidate uses exactly this global batch (skipped if dp does not divide it).
    pub fixed_batch: Option<u64>,
    pub dtype: Dtype,
    pub fused: Vec<bool>,
    pub flash_attn: Vec<bool>,
    pub allow_tp_overlap: bool,
    pub allow_dp_overlap: bool,
    /// Upstream `--mbs-break`: stop growing the microbatch once a size yields no feasible strategy.
    pub mbs_break: bool,
    pub sync: SyncPolicy,
    pub threads: usize,
}

impl SearchSpace {
    pub fn new(num_procs: u64, max_batch: u64, dtype: Dtype) -> SearchSpace {
        SearchSpace {
            num_procs,
            max_batch,
            fixed_batch: None,
            dtype,
            fused: vec![true],
            flash_attn: vec![false],
            allow_tp_overlap: true,
            allow_dp_overlap: true,
            mbs_break: false,
            sync: SyncPolicy::Sync,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Every strategy considered after the (tp, pp, interleaving) generators.
    pub considered: u64,
    pub pruned_network: u64,
    pub pruned_memory_bound: u64,
    pub pruned_time_bound: u64,
    pub evaluated: u64,
    pub good: u64,
    pub bad: u64,
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.considered += o.considered;
        self.pruned_network += o.pruned_network;
        self.pruned_memory_bound += o.pruned_memory_bound;
        self.pruned_time_bound += o.pruned_time_bound;
        self.evaluated += o.evaluated;
        self.good += o.good;
        self.bad += o.bad;
    }
}

#[derive(Clone, Debug)]
pub struct SearchOutcome {
    pub results: Vec<Ranked<Candidate>>,
    pub counts: Counts,
}

fn factors(x: u64) -> Vec<u64> {
    (1..=x).filter(|c| x % c == 0).collect()
}

/// `get_batch_size`: the largest multiple of `dp` not above `max`.
pub fn batch_for(dp: u64, max: u64) -> Option<u64> {
    if dp > max {
        None
    } else {
        Some(max / dp * dp)
    }
}

/// Closed-form lower bound on tier-1 bytes for a training rank: weights + gradients + optimizer state, ignoring activations.
pub fn memory_lower_bound(m: &ModelSpec, st: &Strategy) -> f64 {
    let blocks = m.layers.div_ceil(st.pp) as f64;
    let params = blocks * (m.block_params() as f64 / st.tp as f64);
    let bpe = st.dtype.bytes();
    let shard = if st.opt_shard { st.dp as f64 } else { 1.0 };
    let opt = if bpe < 4.0 { 12.0 } else { 8.0 };
    params * (bpe + if st.training { bpe / shard + opt / shard } else { 0.0 })
}

/// Seconds a rank cannot beat: the matmul FLOPs of its share of the step at the engine's peak, with no efficiency loss.
pub fn time_lower_bound(m: &ModelSpec, sys: &SystemSpec, st: &Strategy) -> f64 {
    let per_token = m.flops_per_token_closed_form() - 6.0 * m.vocab as f64 * m.hidden as f64;
    let factor = if st.training { 1.0 } else { 1.0 / 3.0 };
    let tokens = (st.global_batch * m.seq) as f64;
    let peak = sys.matrix.flops(st.dtype).unwrap_or(f64::INFINITY);
    per_token * factor * tokens / st.num_procs as f64 / peak
}

fn kv_ok(m: &ModelSpec, tp: u64) -> bool {
    let kv = m.kv_heads;
    if kv >= tp {
        kv % tp == 0
    } else {
        tp % kv == 0
    }
}

struct Work {
    tp: u64,
    pp: u64,
    ppint: u64,
}

fn work_items(m: &ModelSpec, sp: &SearchSpace) -> Vec<Work> {
    let mut v = Vec::new();
    for tp in factors(sp.num_procs) {
        if m.hidden % tp != 0 || m.heads % tp != 0 || !kv_ok(m, tp) {
            continue;
        }
        let max_pp = (sp.num_procs / tp).min(m.layers);
        for pp in factors(max_pp) {
            if sp.num_procs % (tp * pp) != 0 || m.layers % pp != 0 {
                continue;
            }
            let ints = if pp == 1 { vec![1] } else { factors(m.layers / pp) };
            for ppint in ints {
                v.push(Work { tp, pp, ppint });
            }
        }
    }
    v
}

/// Keeps the best `cap` (or everything when `cap` is `None`), in the deterministic order.
struct Keep {
    cap: Option<usize>,
    items: Vec<Ranked<Candidate>>,
}

fn order(a: &Ranked<Candidate>, b: &Ranked<Candidate>) -> std::cmp::Ordering {
    a.step_s
        .total_cmp(&b.step_s)
        .then(b.headroom.total_cmp(&a.headroom))
        .then_with(|| a.item.strategy.summary().cmp(&b.item.strategy.summary()))
}

impl Keep {
    fn push(&mut self, r: Ranked<Candidate>) {
        self.items.push(r);
        if let Some(c) = self.cap {
            if self.items.len() > 4 * c.max(8) {
                self.trim();
            }
        }
    }
    fn trim(&mut self) {
        self.items.sort_by(order);
        if let Some(c) = self.cap {
            self.items.truncate(c);
        }
    }
    /// Time of the current n-th best, once n are held.
    fn bound(&mut self) -> Option<f64> {
        let c = self.cap?;
        self.trim();
        (self.items.len() >= c).then(|| self.items[c - 1].step_s)
    }
}

fn search_one(m: &ModelSpec, sys: &SystemSpec, sp: &SearchSpace, w: &Work, keep: &mut Keep, counts: &mut Counts) {
    let dp = sp.num_procs / (w.tp * w.pp);
    let batch = match sp.fixed_batch {
        Some(b) if b % dp == 0 => b,
        Some(_) => return,
        None => match batch_for(dp, sp.max_batch) {
            Some(b) => b,
            None => return,
        },
    };
    let lan: Vec<usize> = (0..sys.num_networks()).filter(|i| !sys.nets[*i].wan).collect();
    let sync = sp.sync != SyncPolicy::Sync;
    let has_mem2 = sys.mem2.capacity > 0.0;
    let local = batch / dp;
    let mbs_list: Vec<u64> = factors(local).into_iter().filter(|c| (c * m.seq) % w.tp == 0).collect();
    let bools = |on: bool| if on { vec![true, false] } else { vec![false] };
    for recompute in [Recompute::Full, Recompute::AttnOnly, Recompute::None] {
        for opt_shard in bools(dp > 1 && !sync) {
            for tp_comm in [TpComm::Ar, TpComm::P2pRsAg, TpComm::RsAg] {
                let can_redo = tp_comm == TpComm::RsAg && recompute != Recompute::Full;
                for redo in bools(can_redo) {
                    for dp_overlap in bools(dp > 1 && sp.allow_dp_overlap && !sync) {
                        let tp_ovs: &[Overlap] =
                            if w.tp > 1 && sp.allow_tp_overlap { &[Overlap::None, Overlap::Ring, Overlap::Pipe] } else { &[Overlap::None] };
                        for &tp_overlap in tp_ovs {
                            for weight_off in bools(has_mem2) {
                                let act_offs = if recompute == Recompute::Full || !has_mem2 { vec![false] } else { vec![true, false] };
                                for act_off in act_offs {
                                    for opt_off in bools(has_mem2) {
                                        for &fused in &sp.fused {
                                            for &flash in &sp.flash_attn {
                                                for &mbs in &mbs_list {
                                                    let good_before = counts.good;
                                                    let nets = |on: bool| if on { lan.clone() } else { vec![0] };
                                                    for tn in nets(w.tp > 1) {
                                                        for pn in nets(w.pp > 1) {
                                                            for dn in nets(dp > 1 && !sync) {
                                                                let st = Strategy {
                                                                    num_procs: sp.num_procs,
                                                                    tp: w.tp,
                                                                    pp: w.pp,
                                                                    dp,
                                                                    tp_net: tn,
                                                                    pp_net: pn,
                                                                    dp_net: dn,
                                                                    global_batch: batch,
                                                                    micro_batch: mbs,
                                                                    dtype: sp.dtype,
                                                                    fused_activation: fused,
                                                                    attention: AttnKind::Model,
                                                                    recompute,
                                                                    pp_interleave: w.ppint,
                                                                    opt_shard,
                                                                    tp_comm,
                                                                    tp_overlap,
                                                                    seq_par_ag_redo: redo,
                                                                    dp_overlap,
                                                                    weight_offload: weight_off,
                                                                    act_offload: act_off,
                                                                    opt_offload: opt_off,
                                                                    training: true,
                                                                    flash_attn: flash,
                                                                    sync: sp.sync.clone(),
                                                                };
                                                                counts.considered += 1;
                                                                if st.validate().is_err() {
                                                                    counts.bad += 1;
                                                                    continue;
                                                                }
                                                                if check_network_assignments(sys, &st).is_err() {
                                                                    counts.pruned_network += 1;
                                                                    continue;
                                                                }
                                                                let offloads = weight_off || act_off || opt_off;
                                                                if !offloads && memory_lower_bound(m, &st) > sys.mem1.capacity {
                                                                    counts.pruned_memory_bound += 1;
                                                                    continue;
                                                                }
                                                                if let Some(b) = keep.bound() {
                                                                    if time_lower_bound(m, sys, &st) > b {
                                                                        counts.pruned_time_bound += 1;
                                                                        continue;
                                                                    }
                                                                }
                                                                counts.evaluated += 1;
                                                                match evaluate(m, sys, &st) {
                                                                    Ok(stats) => {
                                                                        counts.good += 1;
                                                                        keep.push(Ranked {
                                                                            rank: 0,
                                                                            step_s: stats.total_time,
                                                                            headroom: stats.tier1_cap - stats.tier1_req,
                                                                            item: Candidate { strategy: st, stats },
                                                                        });
                                                                    }
                                                                    Err(PerfError::Infeasible(_)) | Err(PerfError::Invalid(_)) => {
                                                                        counts.bad += 1
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if sp.mbs_break && counts.good == good_before {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Searches every strategy of `space` on `sys`. `top_n = Some(n)` keeps the best n and prunes by an ideal-FLOPs bound
/// (strictly worse than the n-th best, so ties are still evaluated and the result does not depend on thread timing);
/// `None` returns every feasible strategy (`--all`).
pub fn search(m: &ModelSpec, sys: &SystemSpec, space: &SearchSpace, top_n: Option<usize>) -> Result<SearchOutcome, String> {
    m.validate()?;
    if space.num_procs == 0 || space.max_batch == 0 || top_n == Some(0) {
        return Err("search: num_procs, max_batch and top_n must be positive".into());
    }
    if let SyncPolicy::LocalSgd { wan_net, .. } | SyncPolicy::Distro { wan_net, .. } = &space.sync {
        if !sys.nets.get(*wan_net).is_some_and(|t| t.wan) {
            return Err(format!("search: sync policy needs network tier {wan_net} to exist and be flagged wan"));
        }
    }
    let work = work_items(m, space);
    let next = AtomicUsize::new(0);
    let merged: Mutex<(Vec<Ranked<Candidate>>, Counts)> = Mutex::new((Vec::new(), Counts::default()));
    let threads = space.threads.clamp(1, work.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut keep = Keep { cap: top_n, items: Vec::new() };
                let mut counts = Counts::default();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(w) = work.get(i) else { break };
                    search_one(m, sys, space, w, &mut keep, &mut counts);
                }
                keep.trim();
                let mut g = merged.lock().expect("search merge lock");
                g.0.extend(keep.items);
                g.1.add(&counts);
            });
        }
    });
    let (mut all, counts) = merged.into_inner().map_err(|_| "search: a worker panicked".to_string())?;
    all.sort_by(order);
    if let Some(n) = top_n {
        all.truncate(n);
    }
    for (i, r) in all.iter_mut().enumerate() {
        r.rank = i;
    }
    Ok(SearchOutcome { results: all, counts })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a100() -> SystemSpec {
        SystemSpec::from_json(include_str!("../../upstream/systems/a100_80g.json"), "a100").unwrap()
    }
    fn small() -> ModelSpec {
        ModelSpec::from_calculon_json(include_str!("../../upstream/models/megatron-5B.json"), "5B").unwrap()
    }

    #[test]
    fn batch_is_the_largest_multiple_of_dp() {
        assert_eq!(batch_for(8, 100), Some(96));
        assert_eq!(batch_for(8, 7), None);
    }

    #[test]
    fn top_n_equals_the_head_of_the_exhaustive_list() {
        let (m, s) = (small(), a100());
        let mut sp = SearchSpace::new(16, 64, Dtype::Float16);
        sp.threads = 3;
        let all = search(&m, &s, &sp, None).unwrap();
        let top = search(&m, &s, &sp, Some(5)).unwrap();
        assert!(all.results.len() > 5 && top.results.len() == 5);
        for (a, b) in all.results.iter().zip(top.results.iter()) {
            assert_eq!(a.item.strategy.summary(), b.item.strategy.summary());
            assert_eq!(a.step_s, b.step_s);
        }
        assert!(top.counts.evaluated <= all.counts.evaluated, "pruning never evaluates more");
        assert!(all.results.windows(2).all(|w| w[0].step_s <= w[1].step_s));
        assert_eq!(all.counts.good as usize, all.results.len());
    }

    #[test]
    fn result_does_not_depend_on_the_thread_count() {
        let (m, s) = (small(), a100());
        let mut a = SearchSpace::new(8, 32, Dtype::Float16);
        a.threads = 1;
        let mut b = a.clone();
        b.threads = 4;
        let ra = search(&m, &s, &a, Some(3)).unwrap();
        let rb = search(&m, &s, &b, Some(3)).unwrap();
        let key = |o: &SearchOutcome| o.results.iter().map(|r| (r.item.strategy.summary(), r.step_s)).collect::<Vec<_>>();
        assert_eq!(key(&ra), key(&rb));
    }

    #[test]
    fn every_result_is_feasible_and_respects_the_invariants() {
        let (m, s) = (small(), a100());
        let sp = SearchSpace::new(8, 16, Dtype::Float16);
        for r in search(&m, &s, &sp, None).unwrap().results {
            let st = &r.item.strategy;
            assert_eq!(st.tp * st.pp * st.dp, 8);
            assert!(r.item.stats.tier1_req <= s.mem1.capacity);
        }
    }

    #[test]
    fn bounds_are_true_lower_bounds() {
        let (m, s) = (small(), a100());
        let sp = SearchSpace::new(8, 16, Dtype::Float16);
        for r in search(&m, &s, &sp, None).unwrap().results.iter().take(200) {
            let st = &r.item.strategy;
            assert!(time_lower_bound(&m, &s, st) <= r.step_s, "{}", st.summary());
            assert!(memory_lower_bound(&m, st) <= r.item.stats.tier1_req, "{}", st.summary());
        }
    }

    #[test]
    fn wan_sync_requires_a_wan_tier() {
        let (m, s) = (small(), a100());
        let mut sp = SearchSpace::new(4, 8, Dtype::Float16);
        sp.sync = SyncPolicy::LocalSgd { h: 8, wan_net: 1, overlap: false, sync_bytes: 2.0 };
        assert!(search(&m, &s, &sp, Some(1)).is_err());
    }
}
