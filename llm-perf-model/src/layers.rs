// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of calculon/llm/layers.py (github.com/calculon-ai/calculon commit
// caa4b11f8fe1fee3ba57adaacb7590d7deabd053), Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0. See NOTICE.
// `Layer`, `Linear`, `LinearOverlapped`, `BatchMatMul`, `LayerNorm`, `DropOut`, `GeLU`, `SoftMax`, `ElementWise`, `Fork` and
// `TPComm` keep their FLOP/byte/parameter/activation formulas and constants (9/14/7, 8/13, 5/8, 11 per weight-grad element).
// Modifications: one struct with a `Kind` instead of a class hierarchy; no mutable processing-time cache (processing time
// returns its exposed-communication time as a pair). NEW layers, not from Calculon (report rows 19, 20), whose constants are
// this crate's own estimates and are marked as such: RMSNorm, SiLU-gate, RoPE, FlashAttention, Embedding, softmax cross-entropy.
//
//! Per-layer cost of one microbatch on one rank: FLOPs, bytes moved, parameters, activations, TP communication.

use crate::strategy::{Overlap, PerfError, TpComm};
use crate::system::{Dtype, NetOp, NetTier, SystemSpec};

type R<T> = Result<T, PerfError>;

/// The system plus the datatype the run uses (`System.set_datatype`).
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub sys: &'a SystemSpec,
    pub dtype: Dtype,
}

impl<'a> Ctx<'a> {
    pub fn matrix_tp(&self, flops: f64) -> R<f64> {
        Ok(self.sys.matrix.throughput(self.dtype, flops)?)
    }
    pub fn vector_tp(&self, flops: f64) -> R<f64> {
        Ok(self.sys.vector.throughput(self.dtype, flops)?)
    }
    pub fn mem1_tp(&self, bytes: f64) -> R<f64> {
        Ok(self.sys.mem1.throughput(bytes)?)
    }
    pub fn net(&self, id: usize) -> R<&'a NetTier> {
        Ok(self.sys.network(id)?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Fw,
    Agrad,
    Wgrad,
    Optim,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Plain,
    DropOut,
    /// GeLU, SoftMax and the new activation-like layers: backward memory traffic equals forward traffic.
    Pointwise,
    Fork,
    TpComm,
    LinearOverlapped,
    Embedding,
}

#[derive(Clone, Debug)]
pub struct Comm {
    pub net_id: usize,
    pub peers: u64,
    pub ctype: TpComm,
    pub conjugate: bool,
    pub in_network_reduction: bool,
    pub num_tiles: u64,
    pub overlap: Overlap,
    /// `TPComm.comm_size`: the activation element count it moves.
    pub comm_size: f64,
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub name: String,
    pub kind: Kind,
    pub matrix: bool,
    pub fw_flops: f64,
    pub agrad_flops: f64,
    pub wgrad_flops: f64,
    pub inputs_size: f64,
    pub output_size: f64,
    pub activation_space: f64,
    pub activation_grads: f64,
    pub weight_space: f64,
    pub weight_grads: f64,
    pub optim_space: f64,
    pub optim_shard: f64,
    pub needs_recompute: bool,
    pub needs_recomm: bool,
    pub activation_reused: bool,
    pub activation_stored: bool,
    pub output_stored: bool,
    pub bpe: f64,
    /// False for a tied LM head: its weights are the embedding's, counted once (new work).
    pub owns_params: bool,
    pub num_users: f64,
    pub comm: Option<Comm>,
}

impl Layer {
    fn base(name: &str, kind: Kind) -> Layer {
        Layer {
            name: name.to_string(),
            kind,
            matrix: false,
            fw_flops: 0.0,
            agrad_flops: 0.0,
            wgrad_flops: 0.0,
            inputs_size: 0.0,
            output_size: 0.0,
            activation_space: 0.0,
            activation_grads: 0.0,
            weight_space: 0.0,
            weight_grads: 0.0,
            optim_space: 0.0,
            optim_shard: 1.0,
            needs_recompute: false,
            needs_recomm: false,
            activation_reused: false,
            activation_stored: true,
            output_stored: true,
            bpe: 1.0,
            owns_params: true,
            num_users: 0.0,
            comm: None,
        }
    }

    // ---- builder flags (the keyword arguments of the Python constructors) ----
    pub fn recompute(mut self, v: bool) -> Layer {
        self.needs_recompute = v;
        self
    }
    pub fn recomm(mut self, v: bool) -> Layer {
        self.needs_recomm = v;
        self
    }
    pub fn reused(mut self) -> Layer {
        self.activation_reused = true;
        self
    }
    pub fn act_stored(mut self, v: bool) -> Layer {
        self.activation_stored = v;
        self
    }
    pub fn out_stored(mut self, v: bool) -> Layer {
        self.output_stored = v;
        self
    }
    pub fn unowned(mut self) -> Layer {
        self.owns_params = false;
        self
    }

    // ---- Calculon layers ----

    pub fn linear(name: &str, m: f64, n: f64, k: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Plain);
        l.matrix = true;
        l.fw_flops = 2.0 * m * n * k;
        l.agrad_flops = 2.0 * m * n * k;
        l.wgrad_flops = 2.0 * m * n * k;
        l.inputs_size = m * n;
        l.output_size = m * k;
        l.weight_space = n * k;
        l.weight_grads = n * k;
        l.activation_space = m * n;
        l.activation_grads = m * k;
        l.optim_space = 2.0 * n * k;
        l
    }

    /// `LinearOverlapped`: a Linear whose TP collective is tiled against the GEMM. `m,n,k` are the unsharded dims.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_overlapped(
        name: &str,
        m: u64,
        n: u64,
        k: u64,
        ctype: TpComm,
        num_tiles: u64,
        net_id: usize,
        peers: u64,
        conjugate: bool,
        overlap: Overlap,
    ) -> R<Layer> {
        let (mut n, mut k) = (n, k);
        let (act_space, act_grad_space, act_net_buffer, act_grad_net_buffer);
        let bad = |what: &str| PerfError::Invalid(format!("{name}: {what} must be divisible by tensor_par"));
        if ctype == TpComm::RsAg {
            if !conjugate {
                if k % peers != 0 {
                    return Err(bad("k"));
                }
                k /= peers;
                act_space = m * n / num_tiles;
                act_grad_space = m * k;
                act_net_buffer = m * n / num_tiles;
                act_grad_net_buffer = 0;
            } else {
                if n % peers != 0 {
                    return Err(bad("n"));
                }
                n /= peers;
                act_space = m * n;
                act_grad_space = m * k / num_tiles;
                act_net_buffer = 0;
                act_grad_net_buffer = m * k / num_tiles;
            }
        } else if !conjugate {
            if k % peers != 0 {
                return Err(bad("k"));
            }
            k /= peers;
            act_space = m * n;
            act_grad_space = 0;
            act_net_buffer = m * n / num_tiles;
            act_grad_net_buffer = 0;
        } else {
            if n % peers != 0 {
                return Err(bad("n"));
            }
            n /= peers;
            act_space = 0;
            act_grad_space = m * k;
            act_net_buffer = 0;
            act_grad_net_buffer = m * k;
        }
        let _ = act_net_buffer; // upstream computes it and leaves it out of activation_space ("# + act_net_buffer")
        let mut l = Layer::linear(name, m as f64, n as f64, k as f64);
        l.kind = Kind::LinearOverlapped;
        l.activation_space = act_space as f64;
        l.activation_grads = (act_grad_space + act_grad_net_buffer) as f64;
        l.comm = Some(Comm { net_id, peers, ctype, conjugate, in_network_reduction: false, num_tiles, overlap, comm_size: 0.0 });
        Ok(l)
    }

    pub fn batch_matmul(name: &str, batch: f64, size_a: f64, contraction: f64, size_b: f64) -> Layer {
        let (m, n, k) = (size_a, contraction, size_b);
        let mut l = Layer::base(name, Kind::Plain);
        l.matrix = true;
        l.fw_flops = batch * 2.0 * m * n * k;
        l.agrad_flops = batch * 2.0 * 2.0 * m * n * k;
        l.inputs_size = batch * (m * n + n * k);
        l.output_size = batch * m * k;
        l.activation_space = batch * (m * n + n * k);
        l.activation_grads = batch * m * k;
        l
    }

    pub fn layer_norm(name: &str, act_size: f64, hidden: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Plain);
        l.fw_flops = 9.0 * act_size;
        l.agrad_flops = 14.0 * act_size;
        l.wgrad_flops = 7.0 * act_size;
        l.inputs_size = act_size;
        l.output_size = act_size;
        l.activation_space = act_size;
        l.activation_grads = act_size;
        l.weight_space = 2.0 * hidden;
        l.weight_grads = 2.0 * hidden;
        l.optim_space = 2.0 * 2.0 * hidden;
        l
    }

    pub fn dropout(name: &str, act_size: f64) -> Layer {
        let mut l = Layer::base(name, Kind::DropOut);
        l.fw_flops = act_size;
        l.agrad_flops = act_size;
        l.inputs_size = act_size;
        l.output_size = act_size;
        l.activation_space = act_size;
        l.activation_grads = act_size;
        l
    }

    pub fn gelu(name: &str, act_size: f64, fused: bool) -> Layer {
        let mut l = Layer::base(name, Kind::Pointwise);
        l.fw_flops = 8.0 * act_size;
        l.agrad_flops = 13.0 * act_size;
        l.inputs_size = act_size;
        l.output_size = act_size;
        if !fused {
            l.activation_space = act_size;
            l.activation_grads = act_size;
        }
        l
    }

    pub fn softmax(name: &str, act_size: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Pointwise);
        l.fw_flops = 5.0 * act_size;
        l.agrad_flops = 8.0 * act_size;
        l.inputs_size = act_size;
        l.output_size = act_size;
        l.activation_space = act_size;
        l.activation_grads = act_size;
        l
    }

    pub fn elementwise(name: &str, op1: f64, op2: f64) -> Layer {
        let act = op1.max(op2);
        let mut l = Layer::base(name, Kind::Plain);
        l.fw_flops = act;
        l.agrad_flops = op1 + op2;
        l.inputs_size = op1 + op2;
        l.output_size = act;
        l.activation_space = op1 + op2;
        l.activation_grads = act;
        l
    }

    pub fn fork(name: &str, act_size: f64, num_users: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Fork);
        l.inputs_size = act_size;
        l.agrad_flops = num_users * act_size;
        l.activation_space = act_size;
        l.activation_grads = 0.0;
        l.num_users = num_users;
        l
    }

    /// `TPComm`: the "f" (identity forward / all-reduce backward) and "g" (conjugate) operators.
    #[allow(clippy::too_many_arguments)]
    pub fn tp_comm(
        name: &str,
        act_size: f64,
        net_id: usize,
        peers: u64,
        ctype: TpComm,
        conjugate: bool,
        in_network_reduction: bool,
    ) -> Layer {
        let (fw_flops, bw_flops, in_size, out_size) = if peers == 1 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let red = act_size * (peers - 1) as f64 / peers as f64;
            let r = if in_network_reduction { 0.0 } else { red };
            if !conjugate {
                (0.0, r, act_size, act_size)
            } else {
                (r, 0.0, act_size, act_size)
            }
        };
        let mut l = Layer::base(name, Kind::TpComm);
        l.fw_flops = fw_flops;
        l.agrad_flops = bw_flops;
        l.inputs_size = in_size;
        l.output_size = out_size;
        l.activation_space = in_size;
        l.activation_grads = out_size;
        l.comm =
            Some(Comm { net_id, peers, ctype, conjugate, in_network_reduction, num_tiles: 1, overlap: Overlap::None, comm_size: act_size });
        l
    }

    // ---- NEW layers (this crate's constants, not Calculon's) ----

    /// RMSNorm: square, mean, rsqrt, scale, weight. Constants 5/9/4 per element are an ESTIMATE (LayerNorm is 9/14/7).
    pub fn rms_norm(name: &str, act_size: f64, hidden: f64) -> Layer {
        let mut l = Layer::layer_norm(name, act_size, hidden);
        l.fw_flops = 5.0 * act_size;
        l.agrad_flops = 9.0 * act_size;
        l.wgrad_flops = 4.0 * act_size;
        l.weight_space = hidden;
        l.weight_grads = hidden;
        l.optim_space = 2.0 * hidden;
        l
    }

    /// silu(gate) * up over `n` output elements: reads 2n, writes n. Constants 6/11 per output element are an ESTIMATE
    /// (GeLU is 8/13 for one input). Fused: nothing stored, as Calculon's fused GeLU.
    pub fn silu_gate(name: &str, n: f64, fused: bool) -> Layer {
        let mut l = Layer::base(name, Kind::Pointwise);
        l.fw_flops = 6.0 * n;
        l.agrad_flops = 11.0 * n;
        l.inputs_size = 2.0 * n;
        l.output_size = n;
        if !fused {
            l.activation_space = 2.0 * n;
            l.activation_grads = 2.0 * n;
        }
        l
    }

    /// Rotary embedding over `elems` query+key elements: 6 flops each (two multiplies and an add per rotated pair, both
    /// directions), nothing stored (cos/sin are recomputed). An ESTIMATE.
    pub fn rope(name: &str, elems: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Pointwise);
        l.fw_flops = 6.0 * elems;
        l.agrad_flops = 6.0 * elems;
        l.inputs_size = elems;
        l.output_size = elems;
        l.activation_grads = elems;
        l
    }

    /// FlashAttention-style fused attention for `b` sequences of `s` tokens with `hq` query and `hkv` key/value heads of
    /// width `d` on this rank. FLOPs equal the two batched matmuls (2 * 2*b*hq*s*s*d, full non-causal as Calculon counts);
    /// backward is 5 matmul-equivalents (recompute QK^T, dV, dP, dQ, dK) = 2.5x forward; only Q, K, V, O and the
    /// log-sum-exp are stored, no s^2 tensor.
    pub fn flash_attention(name: &str, b: f64, s: f64, hq: f64, hkv: f64, d: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Plain);
        l.matrix = true;
        let qkv = b * s * (hq + 2.0 * hkv) * d;
        let o = b * s * hq * d;
        l.fw_flops = 4.0 * b * hq * s * s * d;
        l.agrad_flops = 2.5 * l.fw_flops;
        l.inputs_size = qkv;
        l.output_size = o;
        l.activation_space = qkv + o + b * hq * s;
        l.activation_grads = o;
        l
    }

    /// Token (and position) embedding on this rank: a gather, no FLOPs. `table` parameters live here (vocab sharded by TP).
    /// Backward writes a dense table-sized gradient plus the scattered rows.
    pub fn embedding(name: &str, tokens: f64, hidden: f64, table: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Embedding);
        l.output_size = tokens * hidden;
        l.activation_grads = tokens * hidden;
        l.weight_space = table;
        l.weight_grads = table;
        l.optim_space = 2.0 * table;
        l
    }

    /// Softmax cross-entropy over `n` logits (fp32 upcast is folded into `n` by the caller). Constants 6/3 are an ESTIMATE.
    pub fn cross_entropy(name: &str, n: f64) -> Layer {
        let mut l = Layer::base(name, Kind::Pointwise);
        l.fw_flops = 6.0 * n;
        l.agrad_flops = 3.0 * n;
        l.inputs_size = n;
        l.output_size = 0.0;
        l.activation_space = n;
        l.activation_grads = n;
        l
    }

    // ---- configuration ----

    pub fn set_bytes_per_element(&mut self, b: f64) {
        self.bpe = b;
    }

    pub fn shard_optimizer(&mut self, num_procs: f64) {
        self.optim_shard = num_procs;
    }

    // ---- getters (Layer base class and its overrides) ----

    pub fn uses_matrix_engine(&self) -> bool {
        self.matrix
    }

    pub fn flops(&self, st: Stage) -> f64 {
        match st {
            Stage::Fw => self.fw_flops,
            Stage::Agrad => self.agrad_flops,
            Stage::Wgrad => self.wgrad_flops,
            Stage::Optim => self.optim_step_flops(),
        }
    }

    /// Adam: 11 flops per weight-grad element, divided by the sharding degree.
    pub fn optim_step_flops(&self) -> f64 {
        if self.owns_params {
            self.weight_grads / self.optim_shard * 11.0
        } else {
            0.0
        }
    }

    pub fn fw_mem_accessed(&self) -> f64 {
        match self.kind {
            Kind::DropOut => (self.inputs_size + self.output_size) * self.bpe + self.activation_space,
            Kind::Fork => 0.0,
            Kind::TpComm => {
                let c = self.comm.as_ref().expect("tp comm");
                if c.ctype != TpComm::RsAg && !c.conjugate {
                    0.0
                } else {
                    (self.inputs_size + self.output_size + self.weight_space) * self.bpe
                }
            }
            Kind::Embedding => 2.0 * self.output_size * self.bpe,
            _ => (self.inputs_size + self.output_size + self.weight_space) * self.bpe,
        }
    }

    pub fn agrad_mem_accessed(&self) -> f64 {
        match self.kind {
            Kind::DropOut | Kind::Pointwise => self.fw_mem_accessed(),
            Kind::Fork => self.activation_space * self.bpe * (self.num_users + 1.0),
            Kind::TpComm => {
                let c = self.comm.as_ref().expect("tp comm");
                if c.ctype != TpComm::RsAg && c.conjugate {
                    0.0
                } else {
                    (self.weight_space + self.activation_space + self.activation_grads) * self.bpe
                }
            }
            Kind::Embedding => 0.0,
            _ => (self.weight_space + self.activation_space + self.activation_grads) * self.bpe,
        }
    }

    pub fn wgrad_mem_accessed(&self) -> f64 {
        if self.weight_space == 0.0 {
            return 0.0;
        }
        if self.kind == Kind::Embedding {
            return (self.weight_grads + 2.0 * self.output_size) * self.bpe;
        }
        (self.weight_grads + self.activation_space + self.activation_grads) * self.bpe
    }

    pub fn optim_step_mem_accessed(&self) -> f64 {
        self.optimizer()
    }

    pub fn mem_accessed(&self, st: Stage) -> f64 {
        match st {
            Stage::Fw => self.fw_mem_accessed(),
            Stage::Agrad => self.agrad_mem_accessed(),
            Stage::Wgrad => self.wgrad_mem_accessed(),
            Stage::Optim => self.optim_step_mem_accessed(),
        }
    }

    pub fn weight(&self) -> f64 {
        if self.owns_params {
            self.weight_space * self.bpe
        } else {
            0.0
        }
    }

    pub fn activation(&self) -> f64 {
        match self.kind {
            Kind::DropOut => self.activation_space,
            Kind::TpComm => {
                let c = self.comm.as_ref().expect("tp comm");
                if c.ctype == TpComm::RsAg {
                    self.activation_space * self.bpe / c.peers as f64
                } else if c.conjugate {
                    self.activation_space * self.bpe
                } else {
                    0.0
                }
            }
            _ => self.activation_space * self.bpe,
        }
    }

    pub fn output(&self) -> f64 {
        self.output_size * self.bpe
    }

    pub fn weight_grad(&self, sharded: bool) -> f64 {
        if !self.owns_params {
            return 0.0;
        }
        if sharded {
            self.weight_grads * self.bpe / self.optim_shard
        } else {
            self.weight_grads * 4.0
        }
    }

    pub fn activation_grad(&self) -> f64 {
        match self.kind {
            Kind::DropOut => self.activation_grads,
            Kind::TpComm => {
                let c = self.comm.as_ref().expect("tp comm");
                if c.ctype == TpComm::RsAg {
                    self.activation_space * self.bpe / c.peers as f64
                } else if !c.conjugate {
                    self.activation_grads * self.bpe
                } else {
                    0.0
                }
            }
            _ => self.activation_grads * self.bpe,
        }
    }

    /// fp32 moments plus, when the working precision is below 32 bit, an fp32 master copy; divided by the sharding degree.
    pub fn optimizer(&self) -> f64 {
        if !self.owns_params {
            return 0.0;
        }
        let moments = self.optim_space * 4.0;
        let master = if self.bpe < 4.0 { self.weight_space * 4.0 } else { 0.0 };
        (master + moments) / self.optim_shard
    }

    // ---- communication ----

    fn split_comm(c: &Comm, baseblock: bool) -> bool {
        c.ctype == TpComm::RsAg || (c.ctype == TpComm::P2pRsAg && !baseblock)
    }

    pub fn comm_bytes(&self, st: Stage, baseblock: bool) -> f64 {
        let Some(c) = &self.comm else { return 0.0 };
        if c.peers == 1 {
            return 0.0;
        }
        let split = Layer::split_comm(c, baseblock);
        match self.kind {
            Kind::LinearOverlapped => {
                let ag = self.inputs_size * self.bpe;
                let ar_rs = self.output_size * self.bpe;
                match st {
                    Stage::Fw => {
                        if c.conjugate {
                            ar_rs
                        } else if split {
                            ag
                        } else {
                            0.0
                        }
                    }
                    Stage::Agrad => {
                        if !c.conjugate {
                            ag
                        } else if split {
                            ar_rs
                        } else {
                            0.0
                        }
                    }
                    Stage::Wgrad => {
                        if self.needs_recomm {
                            self.comm_bytes(Stage::Fw, baseblock)
                        } else {
                            0.0
                        }
                    }
                    Stage::Optim => 0.0,
                }
            }
            Kind::TpComm => {
                if !split && ((c.conjugate && st == Stage::Agrad) || (!c.conjugate && st == Stage::Fw)) {
                    return 0.0;
                }
                match st {
                    Stage::Fw | Stage::Agrad => c.comm_size * self.bpe,
                    Stage::Wgrad if self.needs_recomm && (split || c.conjugate) => c.comm_size * self.bpe,
                    _ => 0.0,
                }
            }
            _ => 0.0,
        }
    }

    pub fn comm_tile(&self, st: Stage, baseblock: bool) -> f64 {
        let tiles = self.comm.as_ref().map_or(1, |c| if self.kind == Kind::LinearOverlapped { c.num_tiles } else { 1 });
        self.comm_bytes(st, baseblock) / tiles as f64
    }

    // ---- time ----

    pub fn flops_time(&self, st: Stage, cx: &Ctx) -> R<f64> {
        let f = self.flops(st);
        let tp = if self.matrix && st != Stage::Optim { cx.matrix_tp(f)? } else { cx.vector_tp(f)? };
        Ok(f / tp)
    }

    pub fn mem_time(&self, st: Stage, cx: &Ctx) -> R<f64> {
        let m = self.mem_accessed(st);
        Ok(m / cx.mem1_tp(m)?)
    }

    /// `Layer.compute_processing_time`: the generic compute+memory time, no communication.
    fn generic_processing(&self, st: Stage, cx: &Ctx) -> R<f64> {
        Ok(cx.sys.processing_time(self.flops_time(st, cx)?, self.mem_time(st, cx)?))
    }

    /// `compute_net_time`: communication time on the link, including the reduction arithmetic.
    pub fn net_time(&self, st: Stage, baseblock: bool, cx: &Ctx) -> R<f64> {
        let Some(c) = &self.comm else { return Ok(0.0) };
        if c.peers == 1 {
            return Ok(0.0);
        }
        let net = cx.net(c.net_id)?;
        let split = Layer::split_comm(c, baseblock);
        let peers = c.peers;
        match self.kind {
            Kind::LinearOverlapped => {
                let red = |cx: &Ctx| -> R<f64> {
                    if c.in_network_reduction {
                        return Ok(0.0);
                    }
                    let flops = self.comm_bytes(st, baseblock) / self.bpe * (peers - 1) as f64 / peers as f64;
                    Ok(flops / cx.vector_tp(flops)?)
                };
                let (fw_type, bw_type, fw_flop_time, bw_flop_time) = if c.conjugate {
                    let fw = if split { Some(NetOp::ReduceScatter) } else { Some(NetOp::AllReduce) };
                    let bw = if split { Some(NetOp::AllGather) } else { None };
                    (fw, bw, red(cx)?, 0.0)
                } else {
                    let fw = if split { Some(NetOp::AllGather) } else { None };
                    let bw = if split { Some(NetOp::ReduceScatter) } else { Some(NetOp::AllReduce) };
                    (fw, bw, 0.0, red(cx)?)
                };
                let bytes = self.comm_bytes(st, baseblock);
                Ok(match st {
                    Stage::Fw => fw_type.map_or(0.0, |t| net.time(t, bytes, peers) + fw_flop_time),
                    Stage::Agrad => bw_type.map_or(0.0, |t| net.time(t, bytes, peers) + bw_flop_time),
                    Stage::Wgrad => match (self.needs_recomm, fw_type) {
                        (true, Some(t)) => net.time(t, bytes, peers),
                        _ => 0.0,
                    },
                    Stage::Optim => 0.0,
                })
            }
            Kind::TpComm => {
                let net_compute = self.generic_processing(st, cx)?;
                let bytes = self.comm_bytes(st, baseblock);
                let (fw_net, bw_net) = if split {
                    if c.conjugate {
                        (net.time(NetOp::ReduceScatter, bytes, peers), net.time(NetOp::AllGather, bytes, peers))
                    } else {
                        (net.time(NetOp::AllGather, bytes, peers), net.time(NetOp::ReduceScatter, bytes, peers))
                    }
                } else if c.conjugate {
                    (net.time(NetOp::AllReduce, bytes, peers), 0.0)
                } else {
                    (0.0, net.time(NetOp::AllReduce, bytes, peers))
                };
                Ok(match st {
                    Stage::Fw => fw_net + net_compute,
                    Stage::Agrad => bw_net + net_compute,
                    Stage::Wgrad => {
                        if self.needs_recomm {
                            fw_net + net_compute
                        } else {
                            0.0
                        }
                    }
                    Stage::Optim => 0.0,
                })
            }
            _ => Ok(0.0),
        }
    }

    /// `compute_processing_time` and the exposed communication time it leaves behind (`get_exposed_net_time`).
    /// For a `TPComm` the processing time is 0 and all of its link time is exposed.
    pub fn processing(&self, st: Stage, cx: &Ctx) -> R<(f64, f64)> {
        match self.kind {
            Kind::TpComm => Ok((0.0, self.net_time(st, true, cx)?)),
            Kind::LinearOverlapped => {
                let c = self.comm.as_ref().expect("overlapped comm");
                let net = cx.net(c.net_id)?;
                let flop_time = self.flops_time(st, cx)?;
                let slowed = flop_time / (1.0 - net.processor_usage);
                let mem_time = self.mem_time(st, cx)?;
                let net_time = self.net_time(st, true, cx)?;
                let compute = cx.sys.processing_time(flop_time, mem_time);
                if net_time == 0.0 {
                    return Ok((compute, 0.0));
                }
                let compute_slowed = cx.sys.processing_time(slowed, mem_time);
                let tiles = c.num_tiles as f64;
                let flop_tile_slowed = slowed / tiles;
                let net_tile = net_time / tiles;
                let compute_tile = compute / tiles;
                let compute_tile_slowed = compute_slowed / tiles;
                let inflection = net_tile - flop_tile_slowed;
                let (mut time, mut exposed) = if inflection > 0.0 {
                    (compute_tile + (tiles - 1.0) * compute_tile_slowed, (tiles - 1.0) * inflection)
                } else {
                    (compute_tile + (tiles - 1.0) * compute_tile + (tiles - 1.0) * net_tile * net.processor_usage, 0.0)
                };
                if c.overlap == Overlap::Pipe {
                    exposed += net_tile;
                    time += net_tile;
                }
                Ok((time, exposed))
            }
            _ => Ok((self.generic_processing(st, cx)?, 0.0)),
        }
    }

    pub fn required_bandwidth(&self, st: Stage, baseblock: bool, cx: &Ctx) -> R<f64> {
        if self.kind != Kind::LinearOverlapped {
            return Ok(0.0);
        }
        let c = self.comm.as_ref().expect("overlapped comm");
        let net = cx.net(c.net_id)?;
        let slowed = self.flops_time(st, cx)? / (1.0 - net.processor_usage);
        Ok(self.comm_tile(st, baseblock) / (slowed / c.num_tiles as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sys() -> SystemSpec {
        SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap()
    }

    #[test]
    fn linear_flops_and_bytes_are_the_calculon_formulas() {
        let l = Layer::linear("l", 4096.0, 1024.0, 2048.0);
        assert_eq!(l.fw_flops, 2.0 * 4096.0 * 1024.0 * 2048.0);
        assert_eq!((l.agrad_flops, l.wgrad_flops), (l.fw_flops, l.fw_flops));
        let mut l = l;
        l.set_bytes_per_element(2.0);
        assert_eq!(l.fw_mem_accessed(), (4096.0 * 1024.0 + 4096.0 * 2048.0 + 1024.0 * 2048.0) * 2.0);
        // master copy fp32 + two fp32 moments for a 2-byte layer.
        assert_eq!(l.optimizer(), 1024.0 * 2048.0 * 4.0 + 2.0 * 1024.0 * 2048.0 * 4.0);
        assert_eq!(l.optim_step_flops(), 11.0 * 1024.0 * 2048.0);
        l.shard_optimizer(4.0);
        assert_eq!(l.optim_step_flops(), 11.0 * 1024.0 * 2048.0 / 4.0);
        assert_eq!(l.weight_grad(true), 1024.0 * 2048.0 * 2.0 / 4.0);
        assert_eq!(l.weight_grad(false), 1024.0 * 2048.0 * 4.0);
    }

    #[test]
    fn the_elementwise_constants_are_the_published_ones() {
        let n = 1000.0;
        let ln = Layer::layer_norm("ln", n, 10.0);
        assert_eq!((ln.fw_flops, ln.agrad_flops, ln.wgrad_flops), (9000.0, 14000.0, 7000.0));
        let g = Layer::gelu("g", n, false);
        assert_eq!((g.fw_flops, g.agrad_flops), (8000.0, 13000.0));
        assert_eq!(Layer::gelu("g", n, true).activation_space, 0.0);
        let s = Layer::softmax("s", n);
        assert_eq!((s.fw_flops, s.agrad_flops), (5000.0, 8000.0));
        let b = Layer::batch_matmul("b", 3.0, 4.0, 5.0, 6.0);
        assert_eq!((b.fw_flops, b.agrad_flops), (3.0 * 2.0 * 120.0, 3.0 * 4.0 * 120.0));
    }

    #[test]
    fn dropout_mask_is_one_byte_per_element() {
        let mut d = Layer::dropout("d", 100.0);
        d.set_bytes_per_element(2.0);
        assert_eq!(d.activation(), 100.0);
        assert_eq!(d.fw_mem_accessed(), 200.0 * 2.0 + 100.0);
    }

    #[test]
    fn tp_comm_identity_and_split_cases() {
        let mut f = Layer::tp_comm("f", 1000.0, 0, 8, TpComm::Ar, false, false);
        f.set_bytes_per_element(2.0);
        assert_eq!(f.comm_bytes(Stage::Fw, true), 0.0, "identity forward");
        assert_eq!(f.comm_bytes(Stage::Agrad, true), 2000.0, "all-reduce backward");
        assert_eq!(f.fw_mem_accessed(), 0.0);
        let mut f2 = Layer::tp_comm("f", 1000.0, 0, 8, TpComm::RsAg, false, false);
        f2.set_bytes_per_element(2.0);
        assert_eq!(f2.comm_bytes(Stage::Fw, true), 2000.0, "all-gather forward under sequence parallelism");
        assert_eq!(f2.activation(), 2000.0 / 8.0);
        let single = Layer::tp_comm("f", 1000.0, 0, 1, TpComm::Ar, false, false);
        assert_eq!(single.comm_bytes(Stage::Agrad, true), 0.0);
    }

    #[test]
    fn processing_time_is_flops_plus_memory_in_no_overlap_mode() {
        let s = sys();
        let cx = Ctx { sys: &s, dtype: Dtype::Float16 };
        let mut l = Layer::linear("l", 8192.0, 8192.0, 8192.0);
        l.set_bytes_per_element(2.0);
        let (t, exposed) = l.processing(Stage::Fw, &cx).unwrap();
        let flops = l.fw_flops;
        let want_f = flops / (312e12 * 0.95);
        let mem = l.fw_mem_accessed();
        let want_m = mem / (2048e9 * 0.90);
        assert!((t - (want_f + want_m)).abs() < 1e-12 && exposed == 0.0);
    }

    #[test]
    fn overlapped_linear_hides_comm_behind_compute_and_pipe_adds_a_tile() {
        let s = sys();
        let cx = Ctx { sys: &s, dtype: Dtype::Float16 };
        let mk = |ov| {
            let mut l = Layer::linear_overlapped("o", 4096, 8192, 8192, TpComm::Ar, 8, 0, 8, false, ov).unwrap();
            l.set_bytes_per_element(2.0);
            l
        };
        // A non-conjugate all-reduce-style linear has no forward comm: time equals the plain compute time.
        let (t, e) = mk(Overlap::Ring).processing(Stage::Fw, &cx).unwrap();
        assert_eq!(e, 0.0);
        assert!(t > 0.0);
        // Conjugate (all-reduce on forward): ring exposes at most the un-hidden part; pipe exposes one extra tile.
        let conj = |ov| {
            let mut l = Layer::linear_overlapped("o", 4096, 8192, 8192, TpComm::Ar, 8, 0, 8, true, ov).unwrap();
            l.set_bytes_per_element(2.0);
            l
        };
        let (tr, er) = conj(Overlap::Ring).processing(Stage::Fw, &cx).unwrap();
        let (tp, ep) = conj(Overlap::Pipe).processing(Stage::Fw, &cx).unwrap();
        let net = conj(Overlap::Ring).net_time(Stage::Fw, true, &cx).unwrap();
        assert!((tp - tr - net / 8.0).abs() < 1e-12 && (ep - er - net / 8.0).abs() < 1e-12);
        assert!(Layer::linear_overlapped("o", 4096, 8190, 8192, TpComm::Ar, 8, 0, 8, true, Overlap::Ring).is_err());
    }
}
