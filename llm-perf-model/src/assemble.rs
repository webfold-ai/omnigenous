// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of `Llm.compile` (pipeline layout), `Llm._check_network_assignments`, `Llm._compute_batch_stats`,
// `_check_mem_caps`, `_misc_sanity_checks`, the offload helpers and `get_total_time` and the efficiency getters from
// calculon/llm/llm.py (github.com/calculon-ai/calculon commit caa4b11f8fe1fee3ba57adaacb7590d7deabd053),
// Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0. See NOTICE.
// Modifications (new work): embedding, LM head, final norm and softmax cross-entropy terms (report rows 19-20); the WAN
// `SyncPolicy` replacing the per-step DP collective (row 7b); `a // b` on floats keeps Python's floor semantics.
//
//! Assembly of a full training step: TP/PP/DP communication, pipeline bubble, offload, and memory accounting.
//!
//! `evaluate` is the equivalent of `Llm(app).compile(sys, exe); run(sys)`. Time is reported for one pipeline rank (rank 0 of
//! an uneven split, as upstream), for one global batch.

use crate::block::{block_stats, build_block, sizes, BlockStats};
use crate::layers::{Ctx, Layer, Stage};
use crate::model::{ModelSpec, Norm};
use crate::strategy::{PerfError, Recompute, Strategy, SyncPolicy};
use crate::sync_policy::{sync_cost, SyncCost};
use crate::system::{NetOp, SystemSpec};

type R<T> = Result<T, PerfError>;

/// Everything `Llm.get_stats_json` reports that this crate uses, plus the new terms.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub blocks_per_proc: u64,
    pub num_microbatches: u64,
    pub block: BlockStats,
    // time, seconds per global batch
    pub fw_time: f64,
    pub bw_time: f64,
    pub optim_time: f64,
    pub fw_offload_overhead: f64,
    pub bw_offload_overhead: f64,
    pub recompute_time: f64,
    pub recomm_exposed: f64,
    pub bubble: f64,
    pub tp_exposed: f64,
    pub pp_exposed: f64,
    pub dp_exposed: f64,
    /// Embedding, LM head, final norm and loss: compute, their tensor-parallel gather, optimiser step and gradient sync.
    pub vocab_time: f64,
    /// Exposed time of the WAN sync policy (zero for `Sync`).
    pub sync_exposed: f64,
    pub total_time: f64,
    // time on the links regardless of overlap
    pub tp_link: f64,
    pub pp_link: f64,
    pub dp_link: f64,
    pub recomm_link: f64,
    pub sync_link: f64,
    pub sync_payload_bytes: f64,
    // memory, bytes
    pub weight_space: f64,
    pub act_space: f64,
    pub act_checkpoint: f64,
    pub weight_grad_space: f64,
    pub act_grad_space: f64,
    pub optimizer_space: f64,
    /// Embedding/head/logit memory on the heaviest stage, and the sync policy's extra state.
    pub vocab_mem: f64,
    pub sync_mem: f64,
    pub tier1_req: f64,
    pub tier2_req: f64,
    pub tier1_cap: f64,
    pub tier2_cap: f64,
    // offload bandwidth requirements, bytes/s
    pub act_offload_bw_req: f64,
    pub weight_offload_bw_req: f64,
    pub optim_offload_bw_req: f64,
    pub offload_mem_bw_req: f64,
    // efficiencies
    pub useful_flops: f64,
    pub compute_efficiency: f64,
    pub system_efficiency: f64,
    pub total_efficiency: f64,
    pub sample_rate: f64,
    pub tokens_per_step: f64,
    pub params_per_rank: f64,
}

impl Stats {
    pub fn binding(&self) -> &'static str {
        let compute = self.fw_time + self.bw_time + self.optim_time + self.recompute_time;
        let comm = self.tp_exposed + self.pp_exposed + self.dp_exposed + self.recomm_exposed + self.sync_exposed;
        if self.bubble > compute.max(comm) {
            "pipeline"
        } else if comm > compute {
            "network"
        } else if self.block.fw_mem_time > self.block.fw_flops_time {
            "memory-bandwidth"
        } else {
            "compute"
        }
    }
}

/// `Llm._check_network_assignments`.
pub fn check_network_assignments(sys: &SystemSpec, st: &Strategy) -> R<()> {
    let n = sys.num_networks();
    let dp_wan = st.sync != SyncPolicy::Sync;
    for (what, id) in [("tensor_par_net", st.tp_net), ("pipeline_par_net", st.pp_net), ("data_par_net", st.dp_net)] {
        if id >= n {
            return Err(PerfError::Invalid(format!("{what} {id} is not a network tier (have {n})")));
        }
    }
    let mut used = vec![false; n];
    let mut size = vec![1u64; n];
    if st.tp > 1 {
        used[st.tp_net] = true;
        size[st.tp_net] *= st.tp;
    }
    if st.pp > 1 {
        used[st.pp_net] = true;
        size[st.pp_net] *= st.pp;
    }
    if st.dp > 1 && !dp_wan {
        used[st.dp_net] = true;
        size[st.dp_net] *= st.dp;
    }
    for (tier, (u, s)) in used.iter().zip(size.iter()).enumerate() {
        if *u {
            let t = &sys.nets[tier];
            if *s > t.size {
                return Err(PerfError::Infeasible(format!("network tier{tier} isn't big enough")));
            }
            if t.must_be_filled && t.size % *s != 0 {
                return Err(PerfError::Infeasible(format!("network tier{tier} isn't fully used")));
            }
        }
    }
    Ok(())
}

struct Vocab {
    time_per_mb: f64,
    optim_time: f64,
    dp_bytes: f64,
    params: f64,
    flops_per_mb: f64,
    mem: f64,
    head_flops_ideal: f64,
}

/// Embedding, final norm, LM head and cross-entropy for one microbatch (new work). The vocabulary is sharded over TP.
/// Stage placement: the embedding sits on the first pipeline rank, the head and loss on the last. Upstream-style single
/// rank reporting charges the slower of the two when `pp > 1` (they run in lockstep), both when `pp == 1`.
fn vocab_terms(m: &ModelSpec, st: &Strategy, cx: &Ctx, sys: &SystemSpec) -> R<Option<Vocab>> {
    if m.vocab == 0 {
        return Ok(None);
    }
    let bpe = st.dtype.bytes();
    let tokens = (st.micro_batch * m.seq) as f64;
    let h = m.hidden as f64;
    let vocab_r = m.vocab.div_ceil(st.tp) as f64;
    let sz = sizes(m, st)?;
    let norm_act = if st.sequence_par() { sz.seq_par_activation } else { sz.activation };
    let table = vocab_r * h + if m.learned_pos { m.seq as f64 * h } else { 0.0 };
    let mut emb = Layer::embedding("Embedding", tokens, h, table);
    let mut norm = match m.norm {
        Norm::LayerNorm => Layer::layer_norm("FinalNorm", norm_act, h),
        Norm::RmsNorm => Layer::rms_norm("FinalNorm", norm_act, h),
    };
    let mut head = Layer::linear("LMHead", tokens, h, vocab_r);
    if m.tied_emb {
        head = head.unowned();
    }
    // Logits are upcast to fp32 for the loss: fold the factor into the element count (the layer sizes in `bpe` units).
    let mut loss = Layer::cross_entropy("CrossEntropy", tokens * vocab_r * 4.0 / bpe);
    for l in [&mut emb, &mut norm, &mut head, &mut loss] {
        l.set_bytes_per_element(bpe);
        if st.opt_shard {
            l.shard_optimizer(st.dp as f64);
        }
    }
    let sum = |ls: &[&Layer], stages: &[Stage]| -> R<f64> {
        let mut t = 0.0;
        for l in ls {
            for s in stages {
                t += l.processing(*s, cx)?.0;
            }
        }
        Ok(t)
    };
    let stages = [Stage::Fw, Stage::Agrad, Stage::Wgrad];
    let train_stages: &[Stage] = if st.training { &stages } else { &stages[..1] };
    let mut emb_cost = sum(&[&emb], train_stages)?;
    if st.tp > 1 {
        // vocab-parallel embedding sums partial rows across the TP group (forward only)
        emb_cost += cx.net(st.tp_net)?.time(NetOp::AllReduce, tokens * h * bpe, st.tp);
    }
    let head_cost = sum(&[&norm, &head, &loss], train_stages)?;
    let time_per_mb = if st.pp > 1 { emb_cost.max(head_cost) } else { emb_cost + head_cost };
    let mut optim_time = 0.0;
    if st.training {
        optim_time = sum(&[&emb, &norm, &head], &[Stage::Optim])?;
    }
    let owned: [&Layer; 3] = [&emb, &norm, &head];
    let params: f64 = owned.iter().filter(|l| l.owns_params).map(|l| l.weight_space).sum();
    let dp_bytes = params * bpe;
    let flops_per_mb: f64 =
        [&norm, &head, &loss].iter().map(|l| l.fw_flops + if st.training { l.agrad_flops + l.wgrad_flops } else { 0.0 }).sum();
    let ideal = [&norm, &head].iter().map(|l| l.fw_flops + if st.training { l.agrad_flops + l.wgrad_flops } else { 0.0 }).sum::<f64>();
    let side = |ls: &[&Layer]| -> f64 {
        ls.iter().map(|l| l.weight() + if st.training { l.weight_grad(true) + l.optimizer() } else { 0.0 }).sum()
    };
    let first = side(&[&emb]);
    let mut last =
        side(&[&norm, &head]) + head.activation() + head.activation_grad() + loss.activation() + loss.activation_grad() + norm.activation();
    if m.tied_emb && st.pp > 1 {
        last += emb.weight(); // the last stage holds a copy of the tied table (its gradient sync is not modelled)
    }
    let mem = if st.pp > 1 { first.max(last) } else { first + last };
    let _ = sys;
    Ok(Some(Vocab { time_per_mb, optim_time, dp_bytes, params, flops_per_mb, mem, head_flops_ideal: ideal }))
}

/// `Llm.compile` + `run` for one strategy on one system.
pub fn evaluate(m: &ModelSpec, sys: &SystemSpec, st: &Strategy) -> R<Stats> {
    m.validate()?;
    st.validate()?;
    check_network_assignments(sys, st)?;
    let cx = Ctx { sys, dtype: st.dtype };
    let tp_net = st.tp_net;
    let dp_net_id = st.dp_net;
    let pp_net = sys.network(st.pp_net)?;

    // ---- pipeline layout (Llm.compile) ----
    let mut blocks_per_proc = m.layers / st.pp;
    let bubble_reduction_blocks = if m.layers % st.pp != 0 {
        blocks_per_proc += 1;
        (st.pp - m.layers % st.pp) as f64
    } else {
        0.0
    };
    if st.pp_interleave > blocks_per_proc {
        return Err(PerfError::Infeasible("pipeline interleaving must be less than or equal to the number of blocks per processor".into()));
    }
    if blocks_per_proc % st.pp_interleave != 0 {
        return Err(PerfError::Infeasible("pipeline interleaving must be a factor value of the number of blocks per processor".into()));
    }
    if (st.weight_offload || st.act_offload || st.opt_offload) && blocks_per_proc <= 2 {
        return Err(PerfError::Infeasible("offloading requires each processor to handle at least 3 blocks".into()));
    }
    let blocks_per_chunk = blocks_per_proc / st.pp_interleave;
    let chunks_per_proc = blocks_per_proc / blocks_per_chunk;
    let baseblocks_per_chunk = (blocks_per_chunk - 1) as f64;
    let edgeblocks_per_chunk = 1.0;
    let bpp = blocks_per_proc as f64;
    let bpc = blocks_per_chunk as f64;
    let cpp = chunks_per_proc as f64;

    let layers = build_block(m, st)?;
    let b = block_stats(&layers, m, st, &cx)?;
    let nmb = st.num_microbatches() as f64;
    let training = st.training;

    // ---- compute totals ----
    let mult = bpp * nmb;
    let fw_time = mult * b.fw_time;
    let re_time = mult * b.re_time;
    let agrad_time = mult * b.agrad_time;
    let wgrad_time = mult * b.wgrad_time;
    let optim_time = bpp * b.optim_time;

    // ---- tensor-parallel totals (all blocks in all chunks) ----
    let per_chunk = |base: f64, edge: f64| nmb * cpp * (baseblocks_per_chunk * base + edgeblocks_per_chunk * edge);
    let tp_fw_comm = per_chunk(b.base_fw_tp_time, b.edge_fw_tp_time);
    let tp_fw_exposed = per_chunk(b.base_fw_tp_exposed, b.edge_fw_tp_exposed);
    let tp_bw_comm = per_chunk(b.base_agrad_tp_time, b.edge_agrad_tp_time);
    let tp_bw_exposed = per_chunk(b.base_agrad_tp_exposed, b.edge_agrad_tp_exposed);
    let tp_recomm = per_chunk(b.base_recomm_time, b.edge_recomm_time);
    let tp_recomm_exposed = per_chunk(b.base_recomm_exposed, b.edge_recomm_exposed);

    // ---- pipeline p2p; computed even for pp == 1 (zero bytes: one latency), as upstream does ----
    let chunk_fw_pp = pp_net.time(NetOp::P2p, b.fw_pp_size, 2);
    let chunk_bw_pp = pp_net.time(NetOp::P2p, b.bw_pp_size, 2);
    let (n_fw_p2p, n_bw_p2p) = if st.pp > 1 { (cpp, if training { cpp } else { 0.0 }) } else { (0.0, 0.0) };
    let pp_fw_comm = nmb * n_fw_p2p * chunk_fw_pp;
    let pp_bw_comm = nmb * n_bw_p2p * chunk_bw_pp;
    let tp_comm_link = tp_fw_comm + tp_bw_comm;
    let tp_comm_exposed = tp_fw_exposed + tp_bw_exposed;
    let pp_comm_link = pp_fw_comm + pp_bw_comm;
    let pp_comm_exposed = pp_comm_link;

    // ---- offload helpers ----
    let fw_offload_size = {
        let w = if st.weight_offload { b.weight_space } else { 0.0 };
        let a = if st.act_offload {
            if st.recompute != Recompute::Full {
                b.act_storage_space
            } else {
                b.act_checkpoint_size
            }
        } else {
            0.0
        };
        w.max(a)
    };
    let bw_offload_size = if training {
        (if st.weight_offload { b.weight_space } else { 0.0 })
            + (if st.act_offload {
                if st.recompute != Recompute::Full {
                    b.act_storage_space
                } else {
                    b.act_checkpoint_size
                }
            } else {
                0.0
            })
            + (if st.opt_offload { b.optimizer_space } else { 0.0 })
    } else {
        0.0
    };
    let fw_offload_time = sys.offload_time(fw_offload_size)?;
    let bw_offload_time = if training { sys.offload_time(bw_offload_size)? } else { 0.0 };

    // ---- block times with offload overhead ----
    let base_fw_no_off = b.fw_time + b.base_fw_tp_exposed;
    let edge_fw_no_off = b.fw_time + b.edge_fw_tp_exposed + chunk_fw_pp;
    let base_fw_off = (fw_offload_time + b.fw_mem_time - base_fw_no_off).max(0.0);
    let edge_fw_off = (fw_offload_time + b.fw_mem_time - edge_fw_no_off).max(0.0);
    let base_fw_time = base_fw_no_off + base_fw_off;
    let edge_fw_time = edge_fw_no_off + edge_fw_off;
    let base_bw_no_off = b.re_time + b.base_recomm_exposed + b.agrad_time + b.wgrad_time + b.base_agrad_tp_exposed;
    let edge_bw_no_off = b.re_time + b.edge_recomm_exposed + b.agrad_time + b.wgrad_time + b.edge_agrad_tp_exposed + chunk_bw_pp;
    let bw_mem = b.agrad_mem_time + b.wgrad_mem_time;
    let base_bw_off = (bw_offload_time + bw_mem - base_bw_no_off).max(0.0);
    let edge_bw_off = (bw_offload_time + bw_mem - edge_bw_no_off).max(0.0);
    let base_bw_time = base_bw_no_off + base_bw_off;
    let edge_bw_time = edge_bw_no_off + edge_bw_off;
    let chunk_fw_time = baseblocks_per_chunk * base_fw_time + edgeblocks_per_chunk * edge_fw_time;
    let chunk_bw_time = baseblocks_per_chunk * base_bw_time + edgeblocks_per_chunk * edge_bw_time;
    let fw_offload_overhead = nmb * cpp * (baseblocks_per_chunk * base_fw_off + edgeblocks_per_chunk * edge_fw_off);
    let bw_offload_overhead =
        if training { nmb * cpp * (baseblocks_per_chunk * base_bw_off + edgeblocks_per_chunk * edge_bw_off) } else { 0.0 };

    // ---- DP overlap windows ----
    let mem_no_overlap = b.agrad_mem_time + b.wgrad_mem_time + b.re_mem_time;
    let mut base_dp_window = base_bw_time - mem_no_overlap;
    let mut edge_dp_window = edge_bw_time - mem_no_overlap;
    let mut block_dp_compute = b.agrad_flops_time + b.wgrad_flops_time + b.re_flops_time;
    if !st.opt_shard {
        base_dp_window += b.optim_time - b.optim_mem_time;
        edge_dp_window += b.optim_time - b.optim_mem_time;
        block_dp_compute += b.optim_flops_time;
    }
    if dp_net_id == tp_net {
        base_dp_window -= b.base_recomm_time + b.base_agrad_tp_time;
        edge_dp_window -= b.edge_recomm_time + b.edge_agrad_tp_time;
    }
    let chunk_dp_window = baseblocks_per_chunk * base_dp_window + edgeblocks_per_chunk * edge_dp_window;
    let chunk_dp_compute = bpc * block_dp_compute;
    let chunk_time = chunk_fw_time + chunk_bw_time;

    // ---- pipeline bubble ----
    let bubble_reduction = if baseblocks_per_chunk > 0.0 {
        bubble_reduction_blocks * (base_fw_time + edge_fw_time + base_bw_time + edge_bw_time) / 2.0
    } else {
        bubble_reduction_blocks * (edge_fw_time + edge_bw_time)
    };
    let chunks_in_bubble = (st.pp - 1) as f64;
    let num_overlappable_chunks = (st.pp_interleave - 1) as f64;
    let shortage = (st.pp - st.num_microbatches() % st.pp) as f64;
    let extra_interleaving_bubbles = if st.num_microbatches() % st.pp != 0 { num_overlappable_chunks * shortage } else { 0.0 };
    let bubble = chunks_in_bubble * chunk_time + (extra_interleaving_bubbles * chunk_time - bubble_reduction);

    // ---- data parallelism (Sync = Calculon's collective) ----
    let sync_dp = st.sync == SyncPolicy::Sync;
    let dp_net = sys.network(dp_net_id)?;
    let (_block_dp_size, block_dp_time) = if st.dp > 1 && training && sync_dp {
        let size = b.weight_space;
        let t = if st.opt_shard {
            dp_net.time(NetOp::ReduceScatter, size, st.dp) + dp_net.time(NetOp::AllGather, size, st.dp)
        } else {
            dp_net.time(NetOp::AllReduce, size, st.dp)
        };
        (size, t)
    } else {
        (0.0, 0.0)
    };
    let (mut dp_exposed, mut dp_link) = (0.0, 0.0);
    if st.dp > 1 && training && sync_dp {
        if st.dp_overlap {
            let last_chunk_overlap_size = bpc - 1.0;
            let overlap_window = st.pp as f64 * chunk_dp_window;
            let overlap_compute = st.pp as f64 * chunk_dp_compute;
            let chunk_dp_time = bpc * block_dp_time;
            let same_pp = dp_net_id == st.pp_net;
            let num_overlapped_pp = if same_pp {
                let cap = if st.num_microbatches() % st.pp != 0 { (st.num_microbatches() % st.pp) as f64 } else { st.pp as f64 };
                (chunk_dp_time / chunk_bw_time).floor().min(cap)
            } else {
                0.0
            };
            let inflection = chunk_dp_time - (overlap_window - num_overlapped_pp * chunk_bw_pp) + overlap_compute * dp_net.processor_usage;
            let overlappable_exposed = if inflection > 0.0 {
                num_overlappable_chunks * inflection
            } else {
                num_overlappable_chunks * chunk_dp_time * dp_net.processor_usage
            };
            let last_chunk_window = if baseblocks_per_chunk > 0.0 {
                let mut w = chunk_dp_window - chunk_bw_pp - (base_bw_time + edge_bw_time) / 2.0;
                if !st.opt_shard {
                    w += b.optim_time - b.optim_mem_time;
                }
                w
            } else {
                0.0
            };
            let last_inflection = last_chunk_overlap_size * block_dp_time + (block_dp_compute * dp_net.processor_usage - last_chunk_window);
            let last_exposed =
                if last_inflection > 0.0 { last_inflection } else { last_chunk_overlap_size * block_dp_time * dp_net.processor_usage };
            dp_exposed = block_dp_time + overlappable_exposed + last_exposed;
            dp_link = bpp * block_dp_time;
        } else {
            dp_exposed = bpp * block_dp_time;
            dp_link = dp_exposed;
        }
    }

    // ---- memory capacity (compile-time part of _compute_batch_stats) ----
    let weight_space = b.weight_space * bpp;
    let (act_space, act_checkpoint, act_grad_space);
    if training {
        let mem_mb = (st.num_microbatches() as f64).min(st.pp as f64);
        let pp_factor =
            if st.pp_interleave > 1 { mem_mb * (1.0 + (st.pp as f64 - 1.0) / (st.pp_interleave as f64 * st.pp as f64)) } else { mem_mb };
        if st.recompute == Recompute::Full {
            act_space = b.act_working_space;
            act_checkpoint = bpp * b.act_checkpoint_size * pp_factor;
        } else {
            act_checkpoint = 0.0;
            act_space = b.act_working_space + b.act_storage_space * (bpp * pp_factor - 1.0);
        }
        act_grad_space = b.act_grad_space;
    } else {
        act_space = b.act_working_space;
        act_checkpoint = 0.0;
        act_grad_space = 0.0;
    }
    let (weight_grad_space, optimizer_space) = if training {
        let wg = if blocks_per_proc == 1 {
            b.weight_grad_space_no_sharding
        } else {
            b.weight_grad_space_no_sharding + b.weight_grad_space * (bpp - 1.0)
        };
        (wg, b.optimizer_space * bpp)
    } else {
        (0.0, 0.0)
    };

    // ---- vocabulary terms (new) ----
    let voc = vocab_terms(m, st, &cx, sys)?;
    let mut vocab_time = 0.0;
    let mut vocab_mem = 0.0;
    let mut vocab_flops = 0.0;
    let mut vocab_ideal = 0.0;
    let mut extra_params = 0.0;
    if let Some(v) = &voc {
        vocab_time = nmb * v.time_per_mb + v.optim_time;
        if st.dp > 1 && training && sync_dp && v.dp_bytes > 0.0 {
            // gradients of the embedding and head are ready last: their collective is not overlapped
            vocab_time += if st.opt_shard {
                dp_net.time(NetOp::ReduceScatter, v.dp_bytes, st.dp) + dp_net.time(NetOp::AllGather, v.dp_bytes, st.dp)
            } else {
                dp_net.time(NetOp::AllReduce, v.dp_bytes, st.dp)
            };
        }
        vocab_mem = v.mem;
        vocab_flops = nmb * v.flops_per_mb;
        vocab_ideal = nmb * v.head_flops_ideal;
        extra_params = v.params;
    }
    let params_per_rank = bpp * b.params + extra_params;

    // ---- WAN synchronisation policy (new) ----
    let mut step_compute = fw_time + agrad_time + wgrad_time + optim_time + fw_offload_overhead + bw_offload_overhead + re_time;
    step_compute += tp_recomm_exposed + bubble + tp_comm_exposed + pp_comm_exposed + vocab_time;
    let sc: SyncCost = sync_cost(&st.sync, sys, params_per_rank, st.dp, st.dtype.bytes(), step_compute)?;
    let sync_mem = sc.extra_mem;

    // ---- capacity ----
    let (mut tier1, mut tier2) = (0.0, 0.0);
    let weight_space_min = b.weight_space * 2.0;
    let act_space_min = if st.recompute != Recompute::Full { b.act_working_space + b.act_storage_space } else { b.act_working_space };
    let act_ckpt_min = if training && st.recompute == Recompute::Full { b.act_checkpoint_size * 2.0 } else { 0.0 };
    let weight_grad_min = if training { b.weight_grad_space_no_sharding + b.weight_grad_space } else { 0.0 };
    let optim_min = if training { b.optimizer_space * 2.0 } else { 0.0 };
    if st.weight_offload {
        tier1 += weight_space_min;
        tier2 += weight_space;
    } else {
        tier1 += weight_space;
    }
    if st.act_offload {
        if st.recompute != Recompute::Full {
            tier1 += act_space_min;
            tier2 += act_space;
        } else {
            tier1 += act_space_min + act_ckpt_min;
            tier2 += act_checkpoint;
        }
    } else {
        tier1 += act_space + act_checkpoint;
    }
    if st.opt_offload {
        tier1 += weight_grad_min + optim_min;
        tier2 += b.weight_grad_space * bpp + optimizer_space;
    } else {
        tier1 += weight_grad_space + optimizer_space;
    }
    tier1 += act_grad_space + vocab_mem + sync_mem;
    if tier1 > sys.mem1.capacity {
        return Err(PerfError::Infeasible(format!(
            "mem tier1 needs {:.2} GiB but only has {:.2} GiB",
            tier1 / 1073741824.0,
            sys.mem1.capacity / 1073741824.0
        )));
    }
    if tier2 > sys.mem2.capacity {
        return Err(PerfError::Infeasible(format!(
            "mem tier2 needs {:.2} GiB but only has {:.2} GiB",
            tier2 / 1073741824.0,
            sys.mem2.capacity / 1073741824.0
        )));
    }

    // ---- offload bandwidth requirements ----
    let fw_win = (base_fw_no_off - b.fw_mem_time).min(edge_fw_no_off - b.fw_mem_time);
    let bw_win = (base_bw_no_off - bw_mem).min(edge_bw_no_off - bw_mem);
    let act_off_size = if st.recompute != Recompute::Full { b.act_storage_space } else { b.act_checkpoint_size };
    let act_offload_bw_req = act_off_size / fw_win;
    let weight_offload_bw_req = b.weight_space / fw_win;
    let optim_offload_bw_req = if training { (b.weight_grad_space + b.optimizer_space) / bw_win } else { 0.0 };
    let offload_mem_bw_req = if training { (fw_offload_size / fw_win).max(bw_offload_size / bw_win) } else { fw_offload_size / fw_win };

    // ---- totals ----
    let recomm_exposed = if training { tp_recomm_exposed } else { 0.0 };
    let recomm_link = if training { tp_recomm } else { 0.0 };
    let bw_time = agrad_time + wgrad_time;
    let dp_exposed_out = if training { dp_exposed } else { 0.0 };
    let total_time = fw_time
        + bw_time
        + optim_time
        + fw_offload_overhead
        + bw_offload_overhead
        + re_time
        + recomm_exposed
        + bubble
        + tp_comm_exposed
        + pp_comm_exposed
        + dp_exposed_out
        + vocab_time
        + sc.exposed_s;
    let useful = b.useful_flops * mult + vocab_flops;
    let matrix_peak = sys.matrix.flops(st.dtype)?;
    let perfect_time = (bpp * nmb * b.useful_flops + vocab_ideal) / matrix_peak;
    let compute_time = fw_time + bw_time + optim_time;
    let tokens_per_step = (st.global_batch * m.seq) as f64;

    let stats = Stats {
        blocks_per_proc,
        num_microbatches: st.num_microbatches(),
        block: b.clone(),
        fw_time,
        bw_time,
        optim_time,
        fw_offload_overhead,
        bw_offload_overhead,
        recompute_time: re_time,
        recomm_exposed,
        bubble,
        tp_exposed: tp_comm_exposed,
        pp_exposed: pp_comm_exposed,
        dp_exposed: dp_exposed_out,
        vocab_time,
        sync_exposed: sc.exposed_s,
        total_time,
        tp_link: tp_comm_link,
        pp_link: pp_comm_link,
        dp_link: if training { dp_link } else { 0.0 },
        recomm_link,
        sync_link: sc.link_s,
        sync_payload_bytes: sc.payload_bytes,
        weight_space,
        act_space,
        act_checkpoint,
        weight_grad_space,
        act_grad_space,
        optimizer_space,
        vocab_mem,
        sync_mem,
        tier1_req: tier1,
        tier2_req: tier2,
        tier1_cap: sys.mem1.capacity,
        tier2_cap: sys.mem2.capacity,
        act_offload_bw_req,
        weight_offload_bw_req,
        optim_offload_bw_req,
        offload_mem_bw_req,
        useful_flops: useful,
        compute_efficiency: perfect_time / (compute_time + vocab_time).max(f64::MIN_POSITIVE),
        system_efficiency: (compute_time + vocab_time) / total_time,
        total_efficiency: perfect_time / total_time,
        sample_rate: st.global_batch as f64 / total_time,
        tokens_per_step,
        params_per_rank,
    };
    sanity_checks(st, &stats)?;
    Ok(stats)
}

/// `_misc_sanity_checks`: invariants that must hold for every evaluation. A failure is a bug in the model, not in the input.
pub fn sanity_checks(st: &Strategy, s: &Stats) -> R<()> {
    let fail = |m: &str| Err(PerfError::Invalid(format!("model invariant broken: {m}")));
    if !(s.total_time.is_finite() && s.total_time > 0.0) {
        return fail("total_time is not finite and positive");
    }
    if st.tp == 1 && (s.tp_exposed != 0.0 || s.tp_link != 0.0) {
        return fail("tp == 1 but tensor-parallel time is nonzero");
    }
    if st.pp == 1 && (s.pp_exposed != 0.0 || s.pp_link != 0.0) {
        return fail("pp == 1 but pipeline time is nonzero");
    }
    if st.dp == 1 && (s.dp_exposed != 0.0 || s.dp_link != 0.0 || s.sync_exposed != 0.0) {
        return fail("dp == 1 but data-parallel time is nonzero");
    }
    let b = &s.block;
    let ge = |tot: f64, blk: f64| tot >= blk;
    if !(ge(s.fw_time, b.fw_time)
        && ge(s.recompute_time, b.re_time)
        && ge(s.optim_time, b.optim_time)
        && ge(s.weight_space, b.weight_space))
    {
        return fail("a batch total is smaller than its per-block value");
    }
    if !(s.act_space >= b.act_working_space && s.act_grad_space == b.act_grad_space * (st.training as u8 as f64)) {
        return fail("activation accounting");
    }
    if !st.training {
        if s.bw_time != 0.0 || s.optim_time != 0.0 || s.recompute_time != 0.0 || s.act_checkpoint != 0.0 || s.dp_exposed != 0.0 {
            return fail("inference run has backward-pass terms");
        }
    } else {
        if !(s.bw_time > 0.0 && s.optim_time > 0.0) {
            return fail("training run has no backward or optimizer time");
        }
        match st.recompute {
            Recompute::Full if !(s.recompute_time > 0.0 && s.act_checkpoint > 0.0) => {
                return fail("full recompute without recompute time or checkpoints")
            }
            Recompute::AttnOnly if !(s.recompute_time > 0.0 && s.act_checkpoint == 0.0) => return fail("attn_only recompute accounting"),
            Recompute::None if (!st.seq_par_ag_redo && s.recompute_time != 0.0) || s.act_checkpoint != 0.0 => {
                return fail("no recompute but recompute terms are nonzero")
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Dtype;

    fn a100() -> SystemSpec {
        SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap()
    }

    #[test]
    fn network_assignment_checks_size_and_fill() {
        let s = a100();
        let mut st = Strategy::simple(1, 4, 4, Dtype::Float16, Recompute::None);
        st.tp = 16;
        st.num_procs = 16;
        assert!(matches!(check_network_assignments(&s, &st), Err(PerfError::Infeasible(_))), "16 > tier size 8");
        st.tp = 3;
        st.num_procs = 3;
        assert!(matches!(check_network_assignments(&s, &st), Err(PerfError::Infeasible(_))), "must_be_filled: 8 % 3 != 0");
        st.tp = 4;
        st.num_procs = 4;
        assert!(check_network_assignments(&s, &st).is_ok(), "8 % 4 == 0");
    }
}
