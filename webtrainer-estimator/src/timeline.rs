//! The 3D-parallel (PP x TP x DP) batch timeline: paper Eq. 7 and its stage assembly.
//!
//! Method: Zhang et al., arXiv:2509.22832, Section III-D, Eq. 3-7.
//! Logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT), `Estimator/mml_3d_prediction.py`
//! (`get_operator_statistics`, `all_F_all_B`, `noninterleaved_1F1B`, `pp_partitions`). Rust port, modified.
//!
//! ```text
//! T_step = (m - 1 + p) * (maxStageFwd + maxStageBwd)          m = micro-batches per update, p = pipeline stages
//!        + DPAllReduce(first-stage parameters)                 only stage 1's gradient sync is exposed
//!        + max over stages [ Optimizer_s + DPAllGather(params_s / dp) ]
//! ```
//! Fixes relative to upstream (each has a test): the optimizer step is kept when `dp == 1` (upstream zeroes it);
//! `pp == 1` and `pp == 2` have the stages they have (upstream invents a middle stage, and subtracts layers it does not
//! have); layers are conserved when upstream's partition formula loses them; vocabulary is an input; full activation
//! recompute (baked into upstream: `encoder_bwd += encoder_fwd`) is a switch that defaults to upstream's behaviour.
//!
//! Everything is in microseconds, as in upstream, so the parity test can compare digit for digit.

use crate::comm::{self, bucketed_allgather, bucketed_allreduce, Coll, Fabric, Group};
use crate::compute::{analytic_op_us, analytic_optimizer_us, Gpu, Prop};
use crate::model::{stage_layout, stage_params, Arch};
use crate::ops::{features, layer_input, EncCfg};
use crate::Res;

/// A duration with its standard deviation in the same unit, and whether it came from a fitted regressor.
/// Within one class (compute, comm, update) standard deviations add linearly: errors of operators in one layer move
/// together (paper Table IX: encoder errors share a sign), which is the conservative reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timed {
    pub us: f64,
    pub sd_us: f64,
    pub regressed: bool,
}

impl Timed {
    pub fn zero() -> Timed {
        Timed { us: 0.0, sd_us: 0.0, regressed: true }
    }

    pub fn new(us: f64, rel_sigma: f64, regressed: bool) -> Res<Timed> {
        if !(us.is_finite() && us >= 0.0 && rel_sigma.is_finite() && rel_sigma >= 0.0) {
            return Err(format!("Timed: us={us} rel_sigma={rel_sigma} must be finite and >= 0"));
        }
        Ok(Timed { us, sd_us: us * rel_sigma, regressed })
    }

    pub fn plus(self, o: Timed) -> Timed {
        Timed { us: self.us + o.us, sd_us: self.sd_us + o.sd_us, regressed: self.regressed && o.regressed }
    }

    pub fn times(self, k: f64) -> Timed {
        Timed { us: self.us * k, sd_us: self.sd_us * k, regressed: self.regressed }
    }
}

/// Where operator, optimizer and collective times come from.
pub trait Source {
    fn operator(&self, op: &str, prop: Prop, cfg: &EncCfg, vocab: u64) -> Res<Timed>;
    /// `kind` is `firstStage_optimizer`, `middleStage_optimizer` or `lastStage_optimizer`; `params` is the stage's
    /// parameter count per tensor-parallel shard.
    fn optimizer(&self, kind: &str, mp: u64, dim: u64, layers: u64, params: u64) -> Res<Timed>;
    fn collective(&self, c: Coll, elems: u64, g: Group) -> Res<Timed>;
}

/// Pipeline schedule for the pipeline term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    /// Eq. 7 as upstream implements it (`all_F_all_B`): `(m - 1 + p)(maxF + maxB)`. For equal stages this equals 1F1B.
    AllFAllB,
    /// Upstream's unused `noninterleaved_1F1B` helper generalised to a stage list: first-microbatch fill and drain plus
    /// `(m - 1)` repeats of the last stage's forward + backward.
    OneF1B,
    /// Interleaved 1F1B with `v` virtual stages per device: bubble divided by `v`. Not in upstream (UNVERIFIED against
    /// Narayanan et al. 2021 here); `v = 1` is Eq. 7.
    Interleaved(u32),
}

/// The pipeline term in microseconds. `fwd` and `bwd` are per-stage times including the p2p send.
pub fn pipeline_term_us(s: Schedule, fwd: &[f64], bwd: &[f64], m: u64, p: u64) -> Res<f64> {
    if fwd.is_empty() || fwd.len() != bwd.len() || m == 0 || p == 0 {
        return Err("pipeline_term_us: need equal non-empty stage lists, m >= 1, p >= 1".into());
    }
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    Ok(match s {
        Schedule::AllFAllB => (m - 1 + p) as f64 * (max(fwd) + max(bwd)),
        Schedule::OneF1B => {
            let last = fwd.len() - 1;
            fwd.iter().sum::<f64>() + (fwd[last] + bwd[last]) * (m - 1) as f64 + bwd.iter().sum::<f64>()
        }
        Schedule::Interleaved(v) => {
            if v == 0 {
                return Err("Interleaved(0): virtual stages must be >= 1".into());
            }
            (m as f64 + (p - 1) as f64 / f64::from(v)) * (max(fwd) + max(bwd))
        }
    })
}

/// Eq. 7 in full from already-priced pieces: pipeline term + first-stage gradient sync + slowest update.
pub fn compose_eq7(s: Schedule, fwd: &[f64], bwd: &[f64], m: u64, p: u64, first_sync: f64, update: &[f64]) -> Res<f64> {
    Ok(pipeline_term_us(s, fwd, bwd, m, p)? + first_sync + update.iter().copied().fold(0.0, f64::max))
}

/// What a job is.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub arch: Arch,
    pub pp: u64,
    pub mp: u64,
    pub dp: u64,
    /// Micro-batch size per GPU (upstream `b`).
    pub micro_batch: u64,
    /// Micro-batches per parameter update (upstream `steps_per_update`).
    pub micro_batches: u64,
    pub gpus_per_node: u64,
    /// Gradient bucket in elements (upstream `comm_bucket`).
    pub comm_bucket: u64,
    /// Backward includes a second forward (upstream behaviour).
    pub full_recompute: bool,
    pub schedule: Schedule,
}

impl Job {
    pub fn validate(&self) -> Res<()> {
        self.arch.validate()?;
        if self.pp == 0
            || self.mp == 0
            || self.dp == 0
            || self.micro_batch == 0
            || self.micro_batches == 0
            || self.gpus_per_node == 0
            || self.comm_bucket == 0
        {
            return Err("job: pp, mp, dp, micro_batch, micro_batches, gpus_per_node and comm_bucket must all be > 0".into());
        }
        if self.arch.heads % self.mp != 0 {
            return Err(format!("job: heads {} not divisible by mp {}", self.arch.heads, self.mp));
        }
        if self.arch.layers < self.pp {
            return Err(format!("job: {} layers cannot fill {} pipeline stages", self.arch.layers, self.pp));
        }
        Ok(())
    }

    pub fn world(&self) -> u64 {
        self.pp * self.mp * self.dp
    }
}

/// Everything `assemble` computed, in microseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Breakdown {
    pub layers: Vec<u64>,
    pub encoder_fwd: f64,
    pub encoder_bwd: f64,
    pub mp_allreduce: f64,
    pub pp_p2p: f64,
    /// Per stage, before the p2p send is added.
    pub stage_fwd: Vec<f64>,
    pub stage_bwd: Vec<f64>,
    pub dp_allreduce: Vec<f64>,
    pub dp_allgather: Vec<f64>,
    pub optimizer: Vec<f64>,
    pub update: Vec<f64>,
    pub pipeline_us: f64,
    pub first_sync_us: f64,
    pub max_update_us: f64,
    pub step_us: f64,
    /// Share of the pipeline term that is fill and drain, `(p-1)/(m-1+p)` for Eq. 7.
    pub bubble_us: f64,
    /// Critical-path attribution with spreads: compute operators, communication, optimizer update.
    pub compute: Timed,
    pub comm: Timed,
    pub update_t: Timed,
}

struct Pair {
    comp: Timed,
    comm: Timed,
}

impl Pair {
    fn us(&self) -> f64 {
        self.comp.us + self.comm.us
    }

    fn plus(&self, o: &Pair) -> Pair {
        Pair { comp: self.comp.plus(o.comp), comm: self.comm.plus(o.comm) }
    }

    fn times(&self, k: f64) -> Pair {
        Pair { comp: self.comp.times(k), comm: self.comm.times(k) }
    }
}

fn argmax(v: &[f64]) -> usize {
    let mut b = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b
}

/// Prices a job from a [`Source`]: per-operator times -> encoder -> stages -> Eq. 7.
pub fn assemble(src: &dyn Source, j: &Job) -> Res<Breakdown> {
    j.validate()?;
    let a = &j.arch;
    let (pp, mp, dp, gpn) = (j.pp, j.mp, j.dp, j.gpus_per_node);
    let cfg = EncCfg { mp: mp as f64, b: j.micro_batch as f64, h: a.heads as f64, l: a.seq as f64, dim: a.hidden as f64 };
    let layout = stage_layout(a.layers, pp)?;
    let n = layout.layers.len();
    let op = |name: &str, p: Prop| src.operator(name, p, &cfg, a.vocab);

    let act_elems = j.micro_batch * a.seq * a.hidden;
    let mp_ar = if mp > 1 { src.collective(Coll::MpAllReduce, act_elems, comm::mp_group(mp, gpn))? } else { Timed::zero() };
    let p2p = if pp > 1 { src.collective(Coll::P2p, act_elems / mp, comm::p2p_group(mp, dp, pp, gpn))? } else { Timed::zero() };

    // Encoder layer: sum of operators plus the tensor-parallel syncs; backward optionally repeats the forward.
    let (mut ef, mut eb) = (Timed::zero(), Timed::zero());
    for name in a.encoder_ops() {
        ef = ef.plus(op(name, Prop::Fwd)?);
        eb = eb.plus(op(name, Prop::Bwd)?);
    }
    let enc_f = Pair { comp: ef, comm: mp_ar.times(f64::from(a.fwd_syncs)) };
    let mut enc_b = Pair { comp: eb, comm: mp_ar.times(f64::from(a.bwd_syncs)) };
    if j.full_recompute {
        enc_b = enc_b.plus(&enc_f);
    }

    let (emb_f, emb_b) = (op("embedding", Prop::Fwd)?, op("embedding", Prop::Bwd)?);
    let norm = a.norm_op();
    let tail_f = op(norm, Prop::Fwd)?.plus(op("linear_final", Prop::Fwd)?).plus(op("parallel_cross_entropy_128", Prop::Fwd)?);
    let tail_b = op(norm, Prop::Bwd)?.plus(op("linear_final", Prop::Bwd)?).plus(op("parallel_cross_entropy_128", Prop::Bwd)?);

    let mut fwd: Vec<Pair> = vec![];
    let mut bwd: Vec<Pair> = vec![];
    for (i, &l) in layout.layers.iter().enumerate() {
        let mut f = enc_f.times(l as f64);
        let mut b = enc_b.times(l as f64);
        if i == 0 {
            f = f.plus(&Pair { comp: emb_f, comm: mp_ar });
            b = b.plus(&Pair { comp: emb_b, comm: Timed::zero() });
        }
        if i == n - 1 {
            f = f.plus(&Pair { comp: tail_f, comm: Timed::zero() });
            b = b.plus(&Pair { comp: tail_b, comm: Timed::zero() });
        }
        fwd.push(f);
        bwd.push(b);
    }
    // The p2p send belongs to the sender: forward from every stage but the last, backward from every stage but the first.
    let fwd_p: Vec<Pair> = fwd
        .iter()
        .enumerate()
        .map(|(i, f)| if i + 1 < n { f.plus(&Pair { comp: Timed::zero(), comm: p2p }) } else { Pair { comp: f.comp, comm: f.comm } })
        .collect();
    let bwd_p: Vec<Pair> = bwd
        .iter()
        .enumerate()
        .map(|(i, b)| if i > 0 { b.plus(&Pair { comp: Timed::zero(), comm: p2p }) } else { Pair { comp: b.comp, comm: b.comm } })
        .collect();

    // Data-parallel gradient sync and ZeRO-1 update per stage.
    let params = stage_params(a, &layout, mp);
    let dg = comm::dp_group(mp, dp, gpn);
    let mut ar = vec![];
    let mut ag = vec![];
    let mut opt = vec![];
    let mut upd: Vec<Timed> = vec![];
    let mut ar_t = vec![];
    for (i, &p) in params.iter().enumerate() {
        let allreduce = if dp > 1 {
            sum_chunks(|c| src.collective(Coll::DpAllReduce, c, dg), |f| bucketed_allreduce(p, j.comm_bucket, f))?
        } else {
            Timed::zero()
        };
        let allgather = if dp > 1 {
            sum_chunks(|c| src.collective(Coll::DpAllGather, c, dg), |f| bucketed_allgather(p, dp, j.comm_bucket, f))?
        } else {
            Timed::zero()
        };
        let kind = if i == 0 {
            "firstStage_optimizer"
        } else if i == n - 1 {
            "lastStage_optimizer"
        } else {
            "middleStage_optimizer"
        };
        // Fix: upstream multiplies this by `dp > 1`, so a pure TP/PP job would have no optimizer step.
        let o = src.optimizer(kind, mp, a.hidden, layout.layers[i], p)?;
        upd.push(allgather.plus(o));
        ar.push(allreduce.us);
        ag.push(allgather.us);
        opt.push(o.us);
        ar_t.push(allreduce);
    }

    let f_us: Vec<f64> = fwd_p.iter().map(Pair::us).collect();
    let b_us: Vec<f64> = bwd_p.iter().map(Pair::us).collect();
    let u_us: Vec<f64> = upd.iter().map(|t| t.us).collect();
    let pipeline_us = pipeline_term_us(j.schedule, &f_us, &b_us, j.micro_batches, pp)?;
    let first_sync_us = ar[0];
    let max_update_us = u_us.iter().copied().fold(0.0, f64::max);
    let step_us = pipeline_us + first_sync_us + max_update_us;

    // Attribution of the pipeline term to the slowest forward and backward stage.
    let k = pipeline_us / (f_us[argmax(&f_us)] + b_us[argmax(&b_us)]).max(f64::MIN_POSITIVE);
    let crit = fwd_p[argmax(&f_us)].plus(&bwd_p[argmax(&b_us)]).times(k);
    let um = upd[argmax(&u_us)];
    let bubble_us = if j.schedule == Schedule::AllFAllB { pipeline_us * (pp - 1) as f64 / (j.micro_batches - 1 + pp) as f64 } else { 0.0 };
    Ok(Breakdown {
        layers: layout.layers,
        encoder_fwd: enc_f.us(),
        encoder_bwd: enc_b.us(),
        mp_allreduce: mp_ar.us,
        pp_p2p: p2p.us,
        stage_fwd: fwd.iter().map(Pair::us).collect(),
        stage_bwd: bwd.iter().map(Pair::us).collect(),
        dp_allreduce: ar,
        dp_allgather: ag,
        optimizer: opt,
        update: u_us,
        pipeline_us,
        first_sync_us,
        max_update_us,
        step_us,
        bubble_us,
        compute: crit.comp,
        comm: crit.comm.plus(ar_t[0]),
        update_t: um,
    })
}

/// Runs a bucketed-sum helper while keeping spreads: prices each chunk through `price`, summing us and sd.
fn sum_chunks(price: impl Fn(u64) -> Res<Timed>, run: impl FnOnce(&mut dyn FnMut(u64) -> Res<f64>) -> Res<f64>) -> Res<Timed> {
    let acc = std::cell::Cell::new(Timed::zero());
    let mut f = |c: u64| -> Res<f64> {
        let t = price(c)?;
        acc.set(acc.get().plus(t));
        Ok(t.us)
    };
    run(&mut f)?;
    Ok(acc.get())
}

/// Roofline + alpha-beta source for hardware with no samples. Relative spreads are priors (guesses): 0.35 for
/// operators, 0.35 for collectives, to be replaced by calibration.
pub struct AnalyticSource {
    pub gpu: Gpu,
    pub fabric: Fabric,
    pub op_sigma: f64,
    pub comm_sigma: f64,
}

impl AnalyticSource {
    pub fn new(gpu: Gpu, fabric: Fabric) -> AnalyticSource {
        AnalyticSource { gpu, fabric, op_sigma: 0.35, comm_sigma: 0.35 }
    }
}

impl Source for AnalyticSource {
    fn operator(&self, op: &str, prop: Prop, cfg: &EncCfg, vocab: u64) -> Res<Timed> {
        let f = features(op, &layer_input(op, cfg)?, vocab as f64)?;
        Timed::new(analytic_op_us(&self.gpu, op, prop, &f)?, self.op_sigma, false)
    }

    fn optimizer(&self, _kind: &str, _mp: u64, _dim: u64, _layers: u64, params: u64) -> Res<Timed> {
        Timed::new(analytic_optimizer_us(&self.gpu, params), self.op_sigma, false)
    }

    fn collective(&self, c: Coll, elems: u64, g: Group) -> Res<Timed> {
        Timed::new(comm::analytic_us(&self.fabric, c, elems, g), self.comm_sigma, false)
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    //! A `Source` that replays the numbers upstream shipped in `results/llemma_7b_4_2_2_P.csv`.
    use super::*;
    use std::collections::HashMap;

    pub struct Replay {
        ops: HashMap<String, f64>,
        coll: HashMap<(Coll, u64), f64>,
        opt: HashMap<&'static str, f64>,
    }

    fn nums(s: &str) -> Vec<f64> {
        s.trim_matches(|c| c == '"' || c == '[' || c == ']' || c == ' ')
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .collect()
    }

    impl Replay {
        pub fn load() -> (Replay, Vec<(String, String, String)>) {
            let text =
                std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dte/results/llemma_7b_4_2_2_P.csv")).unwrap();
            let mut rows = vec![];
            for line in text.lines().skip(1) {
                let (name, rest) = line.split_once(',').unwrap();
                let cut = rest.rfind(']').map(|i| i + 1).unwrap_or(0);
                let (param, val) = if rest.starts_with('"') {
                    // "[..]","[..]" or "(..)",value
                    let end = rest.strip_prefix('"').and_then(|t| t.find('"')).unwrap() + 2;
                    (rest[..end].to_string(), rest[end + 1..].to_string())
                } else {
                    (rest[..cut].to_string(), rest[cut + 1..].to_string())
                };
                rows.push((name.to_string(), param, val));
            }
            let mut r = Replay { ops: HashMap::new(), coll: HashMap::new(), opt: HashMap::new() };
            for (n, p, v) in &rows {
                match n.as_str() {
                    "pp_p2p" => {
                        r.coll.insert((Coll::P2p, nums(p)[0] as u64), nums(v)[0]);
                    }
                    "mp_allreduce" => {
                        r.coll.insert((Coll::MpAllReduce, nums(p)[0] as u64), nums(v)[0]);
                    }
                    "dp_allreduce" | "dp_allgather" => {
                        let c = if n == "dp_allreduce" { Coll::DpAllReduce } else { Coll::DpAllGather };
                        for (e, t) in nums(p).iter().zip(nums(v)) {
                            r.coll.insert((c, *e as u64), t);
                        }
                    }
                    "optimizer" => {
                        let v = nums(v);
                        r.opt.insert("firstStage_optimizer", v[0]);
                        r.opt.insert("middleStage_optimizer", v[1]);
                        r.opt.insert("lastStage_optimizer", v[2]);
                    }
                    n if (n.ends_with("_fwd") || n.ends_with("_bwd")) && !n.starts_with("encoder") && !n.starts_with("stage") => {
                        r.ops.insert(n.to_string(), nums(v)[0]);
                    }
                    _ => {}
                }
            }
            (r, rows)
        }
    }

    impl Source for Replay {
        fn operator(&self, op: &str, prop: Prop, _c: &EncCfg, _v: u64) -> Res<Timed> {
            let key = format!("{op}_{}", prop.label());
            Timed::new(*self.ops.get(&key).ok_or(format!("replay: no row {key}"))?, 0.0, true)
        }

        fn optimizer(&self, kind: &str, _mp: u64, _d: u64, _l: u64, _p: u64) -> Res<Timed> {
            Timed::new(*self.opt.get(kind).ok_or("replay: no optimizer row")?, 0.0, true)
        }

        fn collective(&self, c: Coll, elems: u64, _g: Group) -> Res<Timed> {
            Timed::new(*self.coll.get(&(c, elems)).ok_or(format!("replay: no {c:?} row for {elems} elements"))?, 0.0, true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::Replay;
    use super::*;

    fn llemma() -> Job {
        Job {
            arch: Arch::llemma_7b(),
            pp: 4,
            mp: 2,
            dp: 2,
            micro_batch: 4,
            micro_batches: 8,
            gpus_per_node: 4,
            comm_bucket: 1_260_000_000,
            full_recompute: true,
            schedule: Schedule::AllFAllB,
        }
    }

    #[test]
    fn eq7_from_the_shipped_stage_rows_is_reproduced_to_the_last_digit() {
        // Provenance: upstream results/llemma_7b_4_2_2_P.csv, `all_F_all_B_max_optimizer` = 9465235.013464015 us for
        // pp-mp-dp 4-2-2, b=4, m=8. Inputs below are that file's stage_fwd / stage_bwd / pp_p2p / dp_allreduce / update rows.
        let fwd = [
            179054.90494750303 + 23223.435999999972,
            198054.87224966407 + 23223.435999999972,
            198054.87224966407 + 23223.435999999972,
            149611.2975814074,
        ];
        let bwd = [
            544223.9577706823,
            609930.4279170176 + 23223.435999999972,
            609930.4279170176 + 23223.435999999972,
            435202.8343372751 + 23223.435999999972,
        ];
        let t = compose_eq7(
            Schedule::AllFAllB,
            &fwd,
            &bwd,
            8,
            4,
            24404.514295104902,
            &[42076.60533541249, 40636.17699763619, 38434.31866179782],
        )
        .unwrap();
        assert!((t - 9465235.013464015).abs() < 1e-3, "{t}");
    }

    #[test]
    fn full_assembly_from_operator_rows_matches_upstream_end_to_end() {
        // Same file, but starting from the per-operator rows: this pins the encoder sum, the syncs, the recompute
        // term, the 8/9/9/6 partition, the per-stage parameter counts, p2p ownership and the update max, not just Eq. 7.
        let (r, rows) = Replay::load();
        let b = assemble(&r, &llemma()).unwrap();
        let want = |name: &str| rows.iter().find(|x| x.0 == name).map(|x| x.2.clone()).unwrap();
        let num = |s: String| {
            s.trim_matches(|c: char| c == '"' || c == '[' || c == ']' || c == ' ')
                .split(", ")
                .map(|t| t.trim().parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        assert!((b.encoder_fwd - num(want("encoder_fwd"))[0]).abs() < 1e-6, "{}", b.encoder_fwd);
        assert!((b.encoder_bwd - num(want("encoder_bwd"))[0]).abs() < 1e-6);
        let sf = num(want("stage_fwd"));
        assert!((b.stage_fwd[0] - sf[0]).abs() < 1e-6 && (b.stage_fwd[1] - sf[1]).abs() < 1e-6 && (b.stage_fwd[3] - sf[2]).abs() < 1e-6);
        let sb = num(want("stage_bwd"));
        assert!((b.stage_bwd[0] - sb[0]).abs() < 1e-6 && (b.stage_bwd[1] - sb[1]).abs() < 1e-6 && (b.stage_bwd[3] - sb[2]).abs() < 1e-6);
        let total = num(want("all_F_all_B_max_optimizer"))[0];
        assert!((b.step_us - total).abs() < 1e-3, "{} vs {total}", b.step_us);
        assert_eq!(b.layers, vec![8, 9, 9, 6]);
        // The paper's measured minimum for this config is 9.57 s (Table VIII, Perlmutter), so the shipped number is -1.1%.
        assert!((b.step_us / 1e6 / 9.57 - 1.0).abs() < 0.02);
    }

    #[test]
    fn bubble_fraction_and_monotonicity() {
        let s = AnalyticSource::new(Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
        let mut j = llemma();
        let base = assemble(&s, &j).unwrap();
        assert!((base.bubble_us / base.pipeline_us - 3.0 / 11.0).abs() < 1e-12, "(p-1)/(m-1+p)");
        // more micro-batches per update -> a longer step but a smaller bubble share
        j.micro_batches = 16;
        let more = assemble(&s, &j).unwrap();
        assert!(more.step_us > base.step_us);
        assert!(more.bubble_us / more.pipeline_us < base.bubble_us / base.pipeline_us);
        // 1F1B helper and interleaving: interleaving shrinks the pipeline term, v = 1 equals Eq. 7
        j.micro_batches = 8;
        j.schedule = Schedule::Interleaved(1);
        assert!((assemble(&s, &j).unwrap().step_us - base.step_us).abs() < 1e-6);
        j.schedule = Schedule::Interleaved(4);
        assert!(assemble(&s, &j).unwrap().step_us < base.step_us);
        j.schedule = Schedule::OneF1B;
        assert!(assemble(&s, &j).unwrap().step_us > 0.0);
    }

    #[test]
    fn dp_one_keeps_its_optimizer_step_unlike_upstream() {
        let s = AnalyticSource::new(Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
        let mut j = llemma();
        j.dp = 1;
        let b = assemble(&s, &j).unwrap();
        assert!(b.optimizer.iter().all(|&o| o > 0.0) && b.max_update_us > 0.0, "{:?}", b.optimizer);
        assert!(b.dp_allreduce.iter().all(|&x| x == 0.0) && b.dp_allgather.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn single_and_two_stage_pipelines_work_and_conserve_layers() {
        let s = AnalyticSource::new(Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
        for pp in [1u64, 2, 3] {
            let mut j = llemma();
            j.pp = pp;
            let b = assemble(&s, &j).unwrap();
            assert_eq!(b.layers.iter().sum::<u64>(), 32);
            assert_eq!(b.stage_fwd.len() as u64, pp);
            assert!(b.step_us.is_finite() && b.step_us > 0.0);
            if pp == 1 {
                assert_eq!(b.pp_p2p, 0.0);
            }
        }
    }

    #[test]
    fn invalid_jobs_are_refused() {
        let s = AnalyticSource::new(Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
        let mut j = llemma();
        j.mp = 3;
        assert!(assemble(&s, &j).is_err(), "32 heads do not split 3 ways");
        let mut j = llemma();
        j.pp = 64;
        assert!(assemble(&s, &j).is_err());
        let mut j = llemma();
        j.micro_batches = 0;
        assert!(assemble(&s, &j).is_err());
        assert!(pipeline_term_us(Schedule::Interleaved(0), &[1.0], &[1.0], 1, 1).is_err());
        assert!(pipeline_term_us(Schedule::AllFAllB, &[1.0], &[], 1, 1).is_err());
    }
}
