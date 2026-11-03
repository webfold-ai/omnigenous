// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of `Llm.Execution` (calculon/llm/llm.py, github.com/calculon-ai/calculon commit
// caa4b11f8fe1fee3ba57adaacb7590d7deabd053, Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0). The 23 upstream fields
// and their invariants are kept. New work: `flash_attn`, `attention` override, and `SyncPolicy` (report rows 7b, 20).
//
//! `Strategy`: how one training step is laid out on the machine, and `SyncPolicy`: how replicas agree.

use crate::json::{self, Res};
use crate::system::Dtype;
use cost_estimate::wire::TermExt;

/// Why a strategy produced no estimate. `Infeasible` is Calculon's `Llm.Error` (counted as a bad execution by the search);
/// `Invalid` is an assert (the strategy contradicts itself).
#[derive(Clone, Debug, PartialEq)]
pub enum PerfError {
    Invalid(String),
    Infeasible(String),
}

impl std::fmt::Display for PerfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PerfError::Invalid(s) => write!(f, "invalid strategy: {s}"),
            PerfError::Infeasible(s) => write!(f, "infeasible: {s}"),
        }
    }
}

impl From<String> for PerfError {
    fn from(s: String) -> Self {
        PerfError::Invalid(s)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recompute {
    Full,
    AttnOnly,
    None,
}

impl Recompute {
    pub fn key(self) -> &'static str {
        match self {
            Recompute::Full => "full",
            Recompute::AttnOnly => "attn_only",
            Recompute::None => "none",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpComm {
    Ar,
    P2pRsAg,
    RsAg,
}

impl TpComm {
    pub fn key(self) -> &'static str {
        match self {
            TpComm::Ar => "ar",
            TpComm::P2pRsAg => "p2p_rs_ag",
            TpComm::RsAg => "rs_ag",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlap {
    None,
    Ring,
    Pipe,
}

impl Overlap {
    pub fn key(self) -> &'static str {
        match self {
            Overlap::None => "none",
            Overlap::Ring => "ring",
            Overlap::Pipe => "pipe",
        }
    }
}

/// Upstream's `attention_type`. `Model` (new) takes the model's own `kv_heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    Model,
    Multihead,
    Multiquery,
}

/// How data-parallel replicas agree on weights (new work, report row 7b).
#[derive(Clone, Debug, PartialEq)]
pub enum SyncPolicy {
    /// Calculon's data parallelism: a datacentre collective on `data_par_net` every step.
    Sync,
    /// Local SGD / DiLoCo: `h` local steps, then a parameter average over the WAN tier `wan_net`. `overlap` hides the
    /// exchange behind the next round's compute (streaming DiLoCo). `sync_bytes` is bytes per parameter on the wire.
    LocalSgd { h: u32, wan_net: usize, overlap: bool, sync_bytes: f64 },
    /// DisTrO-style compressed deltas every step over `wan_net`: per chunk of `chunk` values keep `topk`, optionally
    /// 1-bit values. The wire size is an ASSUMPTION until measured (see `sync_policy`).
    Distro { topk: u32, chunk: u32, quantize_1bit: bool, wan_net: usize },
}

impl SyncPolicy {
    pub fn label(&self) -> String {
        match self {
            SyncPolicy::Sync => "sync".into(),
            SyncPolicy::LocalSgd { h, .. } => format!("local-sgd(h={h})"),
            SyncPolicy::Distro { topk, chunk, quantize_1bit, .. } => format!("distro(topk={topk},chunk={chunk},1bit={quantize_1bit})"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Strategy {
    pub num_procs: u64,
    pub tp: u64,
    pub pp: u64,
    pub dp: u64,
    pub tp_net: usize,
    pub pp_net: usize,
    pub dp_net: usize,
    pub global_batch: u64,
    pub micro_batch: u64,
    pub dtype: Dtype,
    pub fused_activation: bool,
    pub attention: AttnKind,
    pub recompute: Recompute,
    pub pp_interleave: u64,
    pub opt_shard: bool,
    pub tp_comm: TpComm,
    pub tp_overlap: Overlap,
    pub seq_par_ag_redo: bool,
    pub dp_overlap: bool,
    pub weight_offload: bool,
    pub act_offload: bool,
    pub opt_offload: bool,
    pub training: bool,
    /// FlashAttention-style fused attention: no s^2 activation storage, lower memory traffic (new work).
    pub flash_attn: bool,
    pub sync: SyncPolicy,
}

const FIELDS: [&str; 23] = [
    "num_procs",
    "tensor_par",
    "pipeline_par",
    "data_par",
    "tensor_par_net",
    "pipeline_par_net",
    "data_par_net",
    "batch_size",
    "microbatch_size",
    "datatype",
    "fused_activation",
    "attention_type",
    "activation_recompute",
    "pipeline_interleaving",
    "optimizer_sharding",
    "tensor_par_comm_type",
    "tensor_par_overlap",
    "seq_par_ag_redo",
    "data_par_overlap",
    "weight_offload",
    "activations_offload",
    "optimizer_offload",
    "training",
];

impl Strategy {
    /// Upstream execution JSON: exactly the 23 fields (`Execution.from_json`). An optional `flash_attn` boolean is accepted.
    pub fn from_json(text: &str) -> Res<Strategy> {
        let t = json::parse(text, "execution")?;
        let mut keys = FIELDS.to_vec();
        if t.get("flash_attn").is_some() {
            keys.push("flash_attn");
        }
        json::exact_keys(&t, &keys, "execution")?;
        let u = |k: &str| json::uint(&t, k, "execution");
        let b = |k: &str| json::boolean(&t, k, "execution");
        let s = |k: &str| json::text(&t, k, "execution");
        let attention = match s("attention_type")? {
            "multihead" => AttnKind::Multihead,
            "multiquery" => AttnKind::Multiquery,
            o => return Err(format!("execution: attention_type '{o}' is not multihead or multiquery")),
        };
        let recompute = match s("activation_recompute")? {
            "full" => Recompute::Full,
            "attn_only" => Recompute::AttnOnly,
            "none" => Recompute::None,
            o => return Err(format!("execution: activation_recompute '{o}' is not full, attn_only or none")),
        };
        let tp_comm = match s("tensor_par_comm_type")? {
            "ar" => TpComm::Ar,
            "p2p_rs_ag" => TpComm::P2pRsAg,
            "rs_ag" => TpComm::RsAg,
            o => return Err(format!("execution: tensor_par_comm_type '{o}' is not ar, p2p_rs_ag or rs_ag")),
        };
        let tp_overlap = match s("tensor_par_overlap")? {
            "none" => Overlap::None,
            "ring" => Overlap::Ring,
            "pipe" => Overlap::Pipe,
            o => return Err(format!("execution: tensor_par_overlap '{o}' is not none, ring or pipe")),
        };
        let st = Strategy {
            num_procs: u("num_procs")?,
            tp: u("tensor_par")?,
            pp: u("pipeline_par")?,
            dp: u("data_par")?,
            tp_net: u("tensor_par_net")? as usize,
            pp_net: u("pipeline_par_net")? as usize,
            dp_net: u("data_par_net")? as usize,
            global_batch: u("batch_size")?,
            micro_batch: u("microbatch_size")?,
            dtype: Dtype::parse(s("datatype")?)?,
            fused_activation: b("fused_activation")?,
            attention,
            recompute,
            pp_interleave: u("pipeline_interleaving")?,
            opt_shard: b("optimizer_sharding")?,
            tp_comm,
            tp_overlap,
            seq_par_ag_redo: b("seq_par_ag_redo")?,
            dp_overlap: b("data_par_overlap")?,
            weight_offload: b("weight_offload")?,
            act_offload: b("activations_offload")?,
            opt_offload: b("optimizer_offload")?,
            training: b("training")?,
            flash_attn: if t.get("flash_attn").is_some() { b("flash_attn")? } else { false },
            sync: SyncPolicy::Sync,
        };
        st.validate()?;
        Ok(st)
    }

    /// The constructor-time asserts of `Execution.__init__`, as errors, plus the sync-policy rules.
    pub fn validate(&self) -> Res<()> {
        let bad = |m: &str| Err(format!("execution: {m}"));
        if self.num_procs == 0 || self.tp == 0 || self.pp == 0 || self.dp == 0 {
            return bad("num_procs, tensor_par, pipeline_par and data_par must be positive");
        }
        if self.num_procs != self.tp * self.pp * self.dp {
            return bad("tensor * pipeline * data parallelism != num_procs");
        }
        if self.global_batch == 0 || self.micro_batch == 0 {
            return bad("batch_size and microbatch_size must be positive");
        }
        if self.global_batch % self.dp != 0 {
            return bad("batch_size must be divisible by data_par");
        }
        if (self.global_batch / self.dp) % self.micro_batch != 0 {
            return bad("local batch must be divisible by microbatch_size");
        }
        if self.recompute != Recompute::None && !self.training {
            return bad("we only perform recompute during training");
        }
        if self.pp_interleave == 0 || (self.pp == 1 && self.pp_interleave != 1) {
            return bad("bad pipeline interleaving");
        }
        if self.opt_shard && self.dp <= 1 {
            return bad("we perform optimizer sharding with DP > 1");
        }
        if self.tp_overlap != Overlap::None && self.tp <= 1 {
            return bad("we perform TP comm overlap with TP > 1");
        }
        if self.seq_par_ag_redo && (self.tp_comm != TpComm::RsAg || self.recompute == Recompute::Full) {
            return bad("AG redo needs rs_ag and no full recompute");
        }
        if self.dp_overlap && (!self.training || self.dp <= 1) {
            return bad("DP comm overlap needs training and DP > 1");
        }
        if self.opt_offload && !self.training {
            return bad("we only perform optimizer offloading during training");
        }
        match &self.sync {
            SyncPolicy::Sync => {}
            SyncPolicy::LocalSgd { h, sync_bytes, .. } => {
                if *h == 0 || sync_bytes.is_nan() || *sync_bytes <= 0.0 {
                    return bad("local sgd needs h >= 1 and sync_bytes > 0");
                }
            }
            SyncPolicy::Distro { topk, chunk, .. } => {
                if *topk == 0 || *chunk == 0 || topk > chunk {
                    return bad("distro needs 1 <= topk <= chunk");
                }
            }
        }
        if self.sync != SyncPolicy::Sync && (self.opt_shard || self.dp_overlap || !self.training) {
            return bad("local-sgd and distro replace the per-step DP collective: no optimizer sharding, no dp overlap, training only");
        }
        Ok(())
    }

    pub fn local_batch(&self) -> u64 {
        self.global_batch / self.dp
    }

    pub fn num_microbatches(&self) -> u64 {
        self.local_batch() / self.micro_batch
    }

    pub fn sequence_par(&self) -> bool {
        self.tp_comm == TpComm::RsAg
    }

    pub fn pipeline_par_rs_ag(&self) -> bool {
        matches!(self.tp_comm, TpComm::P2pRsAg | TpComm::RsAg)
    }

    /// One line, stable, usable as a tie-break key and as the human summary.
    pub fn summary(&self) -> String {
        format!(
            "tp{} pp{} dp{} ppint{} gbs{} mbs{} {} recompute={} comm={} tp_overlap={} dp_overlap={} shard={} redo={} off(w{}a{}o{}) nets({},{},{}) flash={} fused={} sync={}",
            self.tp,
            self.pp,
            self.dp,
            self.pp_interleave,
            self.global_batch,
            self.micro_batch,
            self.dtype.key(),
            self.recompute.key(),
            self.tp_comm.key(),
            self.tp_overlap.key(),
            self.dp_overlap as u8,
            self.opt_shard as u8,
            self.seq_par_ag_redo as u8,
            self.weight_offload as u8,
            self.act_offload as u8,
            self.opt_offload as u8,
            self.tp_net,
            self.pp_net,
            self.dp_net,
            self.flash_attn as u8,
            self.fused_activation as u8,
            self.sync.label()
        )
    }

    /// A plain data-parallel starting point for tests and the estimator: tp=pp=1.
    pub fn simple(dp: u64, global_batch: u64, micro_batch: u64, dtype: Dtype, recompute: Recompute) -> Strategy {
        Strategy {
            num_procs: dp,
            tp: 1,
            pp: 1,
            dp,
            tp_net: 0,
            pp_net: 0,
            dp_net: 0,
            global_batch,
            micro_batch,
            dtype,
            fused_activation: false,
            attention: AttnKind::Model,
            recompute,
            pp_interleave: 1,
            opt_shard: false,
            tp_comm: TpComm::Ar,
            tp_overlap: Overlap::None,
            seq_par_ag_redo: false,
            dp_overlap: false,
            weight_offload: false,
            act_offload: false,
            opt_offload: false,
            training: true,
            flash_attn: false,
            sync: SyncPolicy::Sync,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXE: &str = include_str!("../upstream/validation/seqsel/tab5/megatron-22B_full.json");

    #[test]
    fn reads_an_upstream_execution_and_enforces_its_asserts() {
        let s = Strategy::from_json(EXE).unwrap();
        assert_eq!((s.tp, s.pp, s.dp, s.num_microbatches()), (8, 1, 1, 1));
        assert_eq!(s.recompute, Recompute::Full);
        assert!(Strategy::from_json(&EXE.replace("\"data_par\": 1", "\"data_par\": 2")).is_err(), "np != tp*pp*dp");
        assert!(Strategy::from_json(&EXE.replace("\"training\": true", "\"training\": false")).is_err(), "recompute needs training");
        assert!(Strategy::from_json(&EXE.replace("\"num_procs\": 8,", "")).is_err());
        assert!(Strategy::from_json(&EXE.replace("\"pipeline_interleaving\": 1", "\"pipeline_interleaving\": 2")).is_err());
    }

    #[test]
    fn sync_policies_exclude_per_step_collective_features() {
        let mut s = Strategy::simple(4, 8, 2, Dtype::Bfloat16, Recompute::None);
        s.sync = SyncPolicy::LocalSgd { h: 16, wan_net: 1, overlap: false, sync_bytes: 2.0 };
        assert!(s.validate().is_ok());
        s.opt_shard = true;
        assert!(s.validate().is_err());
        s.opt_shard = false;
        s.sync = SyncPolicy::Distro { topk: 8, chunk: 4, quantize_1bit: false, wan_net: 1 };
        assert!(s.validate().is_err(), "topk > chunk");
    }
}
