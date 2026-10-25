// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of `Llm._build_attn_block`, `Llm._build_mlp_block`, `Llm.compile` (block part) and
// `Llm._compute_block_stats` from calculon/llm/llm.py (github.com/calculon-ai/calculon commit
// caa4b11f8fe1fee3ba57adaacb7590d7deabd053), Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0. See NOTICE.
// Modifications: grouped-query attention, SwiGLU, RMSNorm, RoPE, optional dropout and FlashAttention (new work, rows 19-20);
// the recompute accumulators add each recomputed layer's own cost, where upstream adds the running forward prefix sum
// (`self._block_re_flops += self._block_fw_flops`, a bug that inflates the stats and the DP-overlap window).
//
//! One transformer block for one microbatch: the layer list and its accumulated statistics.

use crate::layers::{Ctx, Layer, Stage};
use crate::model::{Mlp, ModelSpec, Norm};
use crate::strategy::{AttnKind, Overlap, PerfError, Recompute, Strategy};

type R<T> = Result<T, PerfError>;

fn norm_layer(m: &ModelSpec, name: &str, act: f64) -> Layer {
    match m.norm {
        Norm::LayerNorm => Layer::layer_norm(name, act, m.hidden as f64),
        Norm::RmsNorm => Layer::rms_norm(name, act, m.hidden as f64),
    }
}

/// Key/value heads on one rank and the effective count for this strategy.
pub fn kv_heads_for(m: &ModelSpec, st: &Strategy) -> u64 {
    match st.attention {
        AttnKind::Model => m.kv_heads,
        AttnKind::Multihead => m.heads,
        AttnKind::Multiquery => 1,
    }
}

fn kv_per_rank(kv: u64, tp: u64) -> R<u64> {
    if kv >= tp {
        if kv % tp != 0 {
            return Err(PerfError::Invalid(format!("kv_heads {kv} must be divisible by tensor_par {tp}")));
        }
        Ok(kv / tp)
    } else {
        if tp % kv != 0 {
            return Err(PerfError::Invalid(format!("tensor_par {tp} must be a multiple of kv_heads {kv}")));
        }
        Ok(1)
    }
}

/// Sizes shared by the layer builders (`Llm.compile`).
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub batch_seq: f64,
    pub activation: f64,
    pub seq_par_activation: f64,
}

pub fn sizes(m: &ModelSpec, st: &Strategy) -> R<Sizes> {
    let batch_seq = st.micro_batch * m.seq;
    if (st.sequence_par() || st.pipeline_par_rs_ag()) && batch_seq % st.tp != 0 {
        return Err(PerfError::Invalid(format!("batch_seq {batch_seq} must be divisible by tensor_par {}", st.tp)));
    }
    Ok(Sizes {
        batch_seq: batch_seq as f64,
        activation: (batch_seq * m.hidden) as f64,
        seq_par_activation: ((batch_seq / st.tp) * m.hidden) as f64,
    })
}

/// The layers of one block, attention then MLP, with bytes-per-element and optimizer sharding applied.
pub fn build_block(m: &ModelSpec, st: &Strategy) -> R<Vec<Layer>> {
    let tp = st.tp;
    for (what, v) in [("hidden", m.hidden), ("feedforward", m.ffn), ("attn_heads", m.heads)] {
        if v % tp != 0 {
            return Err(PerfError::Invalid(format!("we should split {what}={v} between {tp} TP partitions evenly")));
        }
    }
    let sz = sizes(m, st)?;
    let kv = kv_heads_for(m, st);
    let kv_r = kv_per_rank(kv, tp)?;
    let mut v: Vec<Layer> = Vec::new();
    attn_block(m, st, &sz, kv, kv_r, &mut v)?;
    mlp_block(m, st, &sz, &mut v)?;
    for l in v.iter_mut() {
        l.set_bytes_per_element(st.dtype.bytes());
        if st.opt_shard {
            l.shard_optimizer(st.dp as f64);
        }
    }
    Ok(v)
}

fn attn_block(m: &ModelSpec, st: &Strategy, sz: &Sizes, kv: u64, kv_r: u64, v: &mut Vec<Layer>) -> R<()> {
    let full = st.recompute == Recompute::Full;
    let attn_flag = matches!(st.recompute, Recompute::Full | Recompute::AttnOnly);
    let ag_flag = attn_flag || st.seq_par_ag_redo;
    let tp = st.tp;
    let shard_act = if st.sequence_par() { sz.seq_par_activation } else { sz.activation };
    let (h, hd) = (m.hidden as f64, m.head_dim as f64);
    let q_out = (m.heads * m.head_dim / tp) as f64;
    let kv_out = (kv_r * m.head_dim) as f64;

    v.push(Layer::fork("AttnBlock_Fork", shard_act, 2.0).recompute(full));
    v.push(norm_layer(m, "AttnBlock_LayerNorm", shard_act).recompute(full).act_stored(false).reused());
    if st.tp_overlap == Overlap::None {
        v.push(Layer::tp_comm("AttnBlock_F", sz.activation, st.tp_net, tp, st.tp_comm, false, false).recomm(ag_flag));
        v.push(Layer::fork("AttnBlock_Multihead_Fork", sz.activation, 3.0).recompute(ag_flag).act_stored(!ag_flag));
        for (name, out) in [("AttnBlock_Query", q_out), ("AttnBlock_Key", kv_out), ("AttnBlock_Value", kv_out)] {
            v.push(Layer::linear(name, sz.batch_seq, h, out).recompute(full).act_stored(false).reused());
        }
    } else {
        let total = (m.heads + 2 * kv) * m.head_dim;
        v.push(
            Layer::linear_overlapped(
                "AttnBlock_QKV_AG",
                st.micro_batch * m.seq,
                m.hidden,
                total,
                st.tp_comm,
                tp,
                st.tp_net,
                tp,
                false,
                st.tp_overlap,
            )?
            .recompute(full)
            .recomm(ag_flag),
        );
    }
    if !m.learned_pos {
        let elems = sz.batch_seq * (q_out + kv_out);
        v.push(Layer::rope("AttnBlock_RoPE", elems).recompute(full));
    }
    let mbs = st.micro_batch as f64;
    let hq_r = (m.heads / tp) as f64;
    let seq = m.seq as f64;
    if st.flash_attn {
        // The fused kernel recomputes its own scores in the backward pass, so selective recompute adds nothing for it.
        v.push(Layer::flash_attention("AttnBlock_Flash", mbs, seq, hq_r, kv_r as f64, hd).recompute(full));
    } else {
        v.push(Layer::batch_matmul("AttnBlock_Multihead_Key_Query", mbs * hq_r, seq, hd, seq).recompute(attn_flag).out_stored(!attn_flag));
        v.push(Layer::softmax("AttnBlock_Multihead_SoftMax", hq_r * seq * seq * mbs).recompute(attn_flag).out_stored(!attn_flag));
        if m.dropout {
            v.push(Layer::dropout("AttnBlock_Multihead_DropOut", hq_r * seq * seq * mbs).recompute(attn_flag).act_stored(!attn_flag));
        }
        v.push(Layer::batch_matmul("AttnBlock_Multihead_Attn", mbs * hq_r, seq, seq, hd).recompute(full));
    }
    if st.tp_overlap == Overlap::None {
        v.push(Layer::linear("AttnBlock_MLP", sz.batch_seq, (m.heads * m.head_dim / tp) as f64, h).recompute(full));
        v.push(Layer::tp_comm("AttnBlock_G", sz.activation, st.tp_net, tp, st.tp_comm, true, false).recomm(full).act_stored(false));
    } else {
        v.push(
            Layer::linear_overlapped(
                "AttnBlock_MLP_RS",
                st.micro_batch * m.seq,
                m.heads * m.head_dim,
                m.hidden,
                st.tp_comm,
                tp,
                st.tp_net,
                tp,
                true,
                st.tp_overlap,
            )?
            .recompute(full)
            .recomm(full),
        );
    }
    if m.dropout {
        v.push(Layer::dropout("AttnBlock_DropOut", shard_act).recompute(full));
    }
    v.push(Layer::elementwise("AttnBlock_Residual", shard_act, shard_act).recompute(full).act_stored(false).reused());
    Ok(())
}

fn mlp_block(m: &ModelSpec, st: &Strategy, sz: &Sizes, v: &mut Vec<Layer>) -> R<()> {
    let full = st.recompute == Recompute::Full;
    let ag_flag = full || st.seq_par_ag_redo;
    let tp = st.tp;
    let shard_act = if st.sequence_par() { sz.seq_par_activation } else { sz.activation };
    let h = m.hidden as f64;
    let (up_mult, act_elems) = match m.mlp {
        Mlp::Gelu => (1, (m.ffn as f64) * sz.batch_seq / tp as f64),
        Mlp::SwiGlu => (2, (m.ffn as f64) * sz.batch_seq / tp as f64),
    };
    v.push(Layer::fork("MlpBlock_Fork", shard_act, 2.0).recompute(full));
    v.push(norm_layer(m, "MlpBlock_LayerNorm", shard_act).recompute(full).act_stored(false).reused());
    if st.tp_overlap == Overlap::None {
        v.push(Layer::tp_comm("MlpBlock_F", sz.activation, st.tp_net, tp, st.tp_comm, false, false).recomm(ag_flag));
        v.push(Layer::linear("MlpBlock_Mlp1", sz.batch_seq, h, (up_mult * m.ffn / tp) as f64).recompute(full).act_stored(!ag_flag));
    } else {
        v.push(
            Layer::linear_overlapped(
                "MlpBlock_Mlp1_AG",
                st.micro_batch * m.seq,
                m.hidden,
                up_mult * m.ffn,
                st.tp_comm,
                tp,
                st.tp_net,
                tp,
                false,
                st.tp_overlap,
            )?
            .recompute(full)
            .recomm(ag_flag),
        );
    }
    match m.mlp {
        Mlp::Gelu => v.push(Layer::gelu("MlpBlock_GeLU", act_elems, st.fused_activation).recompute(full)),
        Mlp::SwiGlu => v.push(Layer::silu_gate("MlpBlock_SiluGate", act_elems, st.fused_activation).recompute(full)),
    }
    if st.tp_overlap == Overlap::None {
        v.push(Layer::linear("MlpBlock_Mlp2", sz.batch_seq, (m.ffn / tp) as f64, h).recompute(full));
        v.push(Layer::tp_comm("MlpBlock_G", sz.activation, st.tp_net, tp, st.tp_comm, true, false).recomm(full).act_stored(false));
    } else {
        v.push(
            Layer::linear_overlapped(
                "MlpBlock_Mlp2_RS",
                st.micro_batch * m.seq,
                m.ffn,
                m.hidden,
                st.tp_comm,
                tp,
                st.tp_net,
                tp,
                true,
                st.tp_overlap,
            )?
            .recompute(full)
            .recomm(full),
        );
    }
    if m.dropout {
        v.push(Layer::dropout("MlpBlock_DropOut", shard_act).recompute(full));
    }
    v.push(Layer::elementwise("MlpBlock_Residual", shard_act, shard_act).recompute(full).act_stored(false).reused());
    Ok(())
}

/// Statistics of one block for one microbatch (`_compute_block_stats`). "base" and "edge" differ only for `p2p_rs_ag`.
#[derive(Clone, Debug, Default)]
pub struct BlockStats {
    pub fw_flops: f64,
    pub fw_flops_time: f64,
    pub fw_mem_accessed: f64,
    pub fw_mem_time: f64,
    pub fw_time: f64,
    pub base_fw_tp_size: f64,
    pub edge_fw_tp_size: f64,
    pub base_fw_tp_time: f64,
    pub edge_fw_tp_time: f64,
    pub base_fw_tp_exposed: f64,
    pub edge_fw_tp_exposed: f64,
    pub re_flops: f64,
    pub re_flops_time: f64,
    pub re_mem_accessed: f64,
    pub re_mem_time: f64,
    pub re_time: f64,
    pub base_recomm_size: f64,
    pub edge_recomm_size: f64,
    pub base_recomm_time: f64,
    pub edge_recomm_time: f64,
    pub base_recomm_exposed: f64,
    pub edge_recomm_exposed: f64,
    pub agrad_flops: f64,
    pub agrad_flops_time: f64,
    pub agrad_mem_accessed: f64,
    pub agrad_mem_time: f64,
    pub agrad_time: f64,
    pub base_agrad_tp_size: f64,
    pub edge_agrad_tp_size: f64,
    pub base_agrad_tp_time: f64,
    pub edge_agrad_tp_time: f64,
    pub base_agrad_tp_exposed: f64,
    pub edge_agrad_tp_exposed: f64,
    pub wgrad_flops: f64,
    pub wgrad_flops_time: f64,
    pub wgrad_mem_accessed: f64,
    pub wgrad_mem_time: f64,
    pub wgrad_time: f64,
    pub optim_flops: f64,
    pub optim_flops_time: f64,
    pub optim_mem_accessed: f64,
    pub optim_mem_time: f64,
    pub optim_time: f64,
    pub weight_space: f64,
    pub act_working_space: f64,
    pub act_storage_space: f64,
    pub act_checkpoint_size: f64,
    pub weight_grad_space: f64,
    pub weight_grad_space_no_sharding: f64,
    pub act_grad_space: f64,
    pub optimizer_space: f64,
    pub fw_pp_size: f64,
    pub bw_pp_size: f64,
    pub tp_bw_overlap_req: f64,
    /// Sum of fw (+ agrad + wgrad + optim when training) FLOPs over the layers: `get_useful_flops`.
    pub useful_flops: f64,
    pub params: f64,
}

/// `_compute_block_stats`.
pub fn block_stats(layers: &[Layer], m: &ModelSpec, st: &Strategy, cx: &Ctx) -> R<BlockStats> {
    let sz = sizes(m, st)?;
    let mut b = BlockStats::default();
    let bpe = st.dtype.bytes();
    if st.training && st.recompute == Recompute::Full {
        b.act_checkpoint_size = sz.activation * bpe;
    }
    for l in layers {
        b.fw_flops += l.fw_flops;
        b.fw_flops_time += l.flops_time(Stage::Fw, cx)?;
        b.fw_mem_accessed += l.fw_mem_accessed();
        b.fw_mem_time += l.mem_time(Stage::Fw, cx)?;
        let (fw_t, fw_exp) = l.processing(Stage::Fw, cx)?;
        b.fw_time += fw_t;
        b.base_fw_tp_size += l.comm_bytes(Stage::Fw, true);
        b.edge_fw_tp_size += l.comm_bytes(Stage::Fw, false);
        b.base_fw_tp_time += l.net_time(Stage::Fw, true, cx)?;
        b.edge_fw_tp_time += l.net_time(Stage::Fw, false, cx)?;
        // TPComm exposes its whole link time; a LinearOverlapped exposes what its tiling leaves (same for base and edge).
        let exposed = |stage: Stage, base: bool, own: f64| -> R<f64> {
            if l.kind == crate::layers::Kind::TpComm {
                l.net_time(stage, base, cx)
            } else {
                Ok(own)
            }
        };
        b.base_fw_tp_exposed += exposed(Stage::Fw, true, fw_exp)?;
        b.edge_fw_tp_exposed += exposed(Stage::Fw, false, fw_exp)?;
        b.tp_bw_overlap_req =
            b.tp_bw_overlap_req.max(l.required_bandwidth(Stage::Fw, true, cx)?).max(l.required_bandwidth(Stage::Fw, false, cx)?);
        if st.training {
            if l.needs_recompute {
                b.re_flops += l.fw_flops;
                b.re_flops_time += l.flops_time(Stage::Fw, cx)?;
                b.re_mem_accessed += l.fw_mem_accessed();
                b.re_mem_time += l.mem_time(Stage::Fw, cx)?;
                b.re_time += fw_t;
            }
            if l.needs_recomm {
                b.base_recomm_size += l.comm_bytes(Stage::Wgrad, true);
                b.edge_recomm_size += l.comm_bytes(Stage::Wgrad, false);
                b.base_recomm_time += l.net_time(Stage::Wgrad, true, cx)?;
                b.edge_recomm_time += l.net_time(Stage::Wgrad, false, cx)?;
                // upstream reads the exposure left by the most recent processing call, which for a LinearOverlapped is the forward one
                b.base_recomm_exposed += exposed(Stage::Wgrad, true, fw_exp)?;
                b.edge_recomm_exposed += exposed(Stage::Wgrad, false, fw_exp)?;
            }
            b.agrad_flops += l.agrad_flops;
            b.agrad_flops_time += l.flops_time(Stage::Agrad, cx)?;
            b.agrad_mem_accessed += l.agrad_mem_accessed();
            b.agrad_mem_time += l.mem_time(Stage::Agrad, cx)?;
            let (ag_t, ag_exp) = l.processing(Stage::Agrad, cx)?;
            b.agrad_time += ag_t;
            b.base_agrad_tp_size += l.comm_bytes(Stage::Agrad, true);
            b.edge_agrad_tp_size += l.comm_bytes(Stage::Agrad, false);
            b.base_agrad_tp_time += l.net_time(Stage::Agrad, true, cx)?;
            b.edge_agrad_tp_time += l.net_time(Stage::Agrad, false, cx)?;
            b.base_agrad_tp_exposed += exposed(Stage::Agrad, true, ag_exp)?;
            b.edge_agrad_tp_exposed += exposed(Stage::Agrad, false, ag_exp)?;
            b.tp_bw_overlap_req = b.tp_bw_overlap_req.max(l.required_bandwidth(Stage::Agrad, true, cx)?).max(l.required_bandwidth(
                Stage::Agrad,
                false,
                cx,
            )?);
            b.wgrad_flops += l.wgrad_flops;
            b.wgrad_flops_time += l.flops_time(Stage::Wgrad, cx)?;
            b.wgrad_mem_accessed += l.wgrad_mem_accessed();
            b.wgrad_mem_time += l.mem_time(Stage::Wgrad, cx)?;
            b.wgrad_time += l.processing(Stage::Wgrad, cx)?.0;
            b.optim_flops += l.optim_step_flops();
            b.optim_flops_time += l.flops_time(Stage::Optim, cx)?;
            b.optim_mem_accessed += l.optim_step_mem_accessed();
            b.optim_mem_time += l.mem_time(Stage::Optim, cx)?;
            b.optim_time += l.processing(Stage::Optim, cx)?.0;
        }
        b.weight_space += l.weight();
        if !l.activation_reused {
            b.act_working_space += l.activation();
        }
        b.act_storage_space += l.activation();
        if st.training {
            if !l.output_stored {
                b.act_storage_space -= l.output();
            }
            if !l.activation_stored {
                b.act_storage_space -= l.activation();
            }
            b.weight_grad_space += l.weight_grad(true);
            b.weight_grad_space_no_sharding += l.weight_grad(false);
            b.act_grad_space += l.activation_grad();
            b.optimizer_space += l.optimizer();
        }
        b.useful_flops += l.fw_flops;
        if st.training {
            b.useful_flops += l.agrad_flops + l.wgrad_flops + l.optim_step_flops();
        }
        if l.owns_params {
            b.params += l.weight_space;
        }
    }
    if st.recompute == Recompute::Full {
        b.act_storage_space = 0.0;
    }
    b.fw_pp_size = if st.pp > 1 { (if st.pipeline_par_rs_ag() { sz.seq_par_activation } else { sz.activation }) * bpe } else { 0.0 };
    b.bw_pp_size = if st.training { b.fw_pp_size } else { 0.0 };
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::SystemSpec;

    fn setup(app: &str, exe: &str) -> (ModelSpec, Strategy, SystemSpec) {
        (
            ModelSpec::from_calculon_json(app, "m").unwrap(),
            Strategy::from_json(exe).unwrap(),
            SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap(),
        )
    }

    #[test]
    fn upstream_block_has_the_calculon_layer_list() {
        let (m, st, _) = setup(
            include_str!("../upstream/models/megatron-22B.json"),
            include_str!("../upstream/validation/seqsel/tab5/megatron-22B_full.json"),
        );
        let names: Vec<_> = build_block(&m, &st).unwrap().iter().map(|l| l.name.clone()).collect();
        assert_eq!(names.len(), 24);
        assert_eq!(names[0], "AttnBlock_Fork");
        assert!(names.contains(&"AttnBlock_Multihead_SoftMax".to_string()) && names.contains(&"MlpBlock_GeLU".to_string()));
    }

    #[test]
    fn block_parameters_match_the_closed_form_without_biases() {
        let (mut m, st, sys) = setup(
            include_str!("../upstream/models/megatron-22B.json"),
            include_str!("../upstream/validation/seqsel/tab5/megatron-22B_full.json"),
        );
        let layers = build_block(&m, &st).unwrap();
        let cx = Ctx { sys: &sys, dtype: st.dtype };
        let b = block_stats(&layers, &m, &st, &cx).unwrap();
        m.bias = false;
        // params on one TP rank: matmuls are split 8 ways, the two norms (2*2*hidden) are replicated.
        let (h, a, f) = (m.hidden as f64, (m.heads * m.head_dim) as f64, m.ffn as f64);
        let want = (4.0 * h * a + 2.0 * h * f) / 8.0 + 4.0 * h;
        assert_eq!(b.params, want);
    }

    #[test]
    fn block_forward_flops_are_the_two_n_per_token_closed_form_plus_attention() {
        // TP=1 so there is no split: fw matmul flops per block = 2*tokens*(4*h*a + 2*h*f) + 4*b*heads*s*s*d (QK^T and PV).
        let m = ModelSpec::from_calculon_json(include_str!("../upstream/models/megatron-5B.json"), "5B").unwrap();
        let st = Strategy::simple(1, 2, 2, crate::system::Dtype::Float16, Recompute::None);
        let sys = SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap();
        let layers = build_block(&m, &st).unwrap();
        let cx = Ctx { sys: &sys, dtype: st.dtype };
        let b = block_stats(&layers, &m, &st, &cx).unwrap();
        let tokens = (2 * m.seq) as f64;
        let (h, a, f) = (m.hidden as f64, (m.heads * m.head_dim) as f64, m.ffn as f64);
        let matmul = 2.0 * tokens * (4.0 * h * a + 2.0 * h * f) + 4.0 * 2.0 * m.heads as f64 * (m.seq * m.seq) as f64 * m.head_dim as f64;
        let non_matmul = b.fw_flops - matmul;
        assert!(
            non_matmul > 0.0 && non_matmul / b.fw_flops < 0.02,
            "norm/softmax/gelu/dropout/residual add under 2 percent: {}",
            non_matmul / b.fw_flops
        );
    }
}
