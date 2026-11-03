// SPDX-License-Identifier: Apache-2.0
//
// Rust port, modified, of calculon/{system,processor,memory,network}.py from github.com/calculon-ai/calculon
// (commit caa4b11f8fe1fee3ba57adaacb7590d7deabd053), Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0.
// See NOTICE. Modifications: Rust types instead of Python classes; errors instead of asserts; bfloat16 falls back to the
// float16 curve when a system file lists only float16 (A100/H100 tensor cores run both at the same rate); an optional
// `wan`/`jitter` extension on a network tier (new work, see `sync_policy`); calibration overlays (new work, see `calibrate`).
//
//! `SystemSpec`: engines (matrix and vector) with size-dependent efficiency, two memory tiers, and ordered network tiers.
//! Reads upstream system JSON as is.

use crate::json::{self, Res};
use cost_estimate::sha256_hex;
use cost_estimate::wire::{TermExt, T};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    Float8,
    Float16,
    Bfloat16,
    Float32,
}

impl Dtype {
    /// `System.TypeSizes`.
    pub fn bytes(self) -> f64 {
        match self {
            Dtype::Float8 => 1.0,
            Dtype::Float16 | Dtype::Bfloat16 => 2.0,
            Dtype::Float32 => 4.0,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Dtype::Float8 => "float8",
            Dtype::Float16 => "float16",
            Dtype::Bfloat16 => "bfloat16",
            Dtype::Float32 => "float32",
        }
    }

    pub fn parse(x: &str) -> Res<Dtype> {
        [Dtype::Float8, Dtype::Float16, Dtype::Bfloat16, Dtype::Float32]
            .into_iter()
            .find(|d| d.key() == x)
            .ok_or_else(|| format!("datatype '{x}' is not one of float8, float16, bfloat16, float32"))
    }
}

/// Step table `[threshold, efficiency]`, thresholds strictly descending; the first entry whose threshold is `<=` the
/// operation size wins (`Processor.efficiency`, `Memory.efficiency`). Thresholds are in the unit the owner converts to.
#[derive(Clone, Debug, PartialEq)]
pub struct EffCurve {
    steps: Vec<(f64, f64)>,
}

impl EffCurve {
    pub fn new(steps: Vec<(f64, f64)>, what: &str) -> Res<EffCurve> {
        if steps.is_empty() {
            return Err(format!("{what}: empty efficiency curve"));
        }
        let mut last: Option<f64> = None;
        for &(t, e) in &steps {
            if !(e > 0.0 && e <= 1.0) {
                return Err(format!("{what}: efficiency {e} must be in (0, 1]"));
            }
            if let Some(l) = last {
                if t >= l {
                    return Err(format!("{what}: thresholds must be strictly descending"));
                }
            }
            last = Some(t);
        }
        Ok(EffCurve { steps })
    }

    pub fn eff(&self, x: f64) -> Res<f64> {
        self.steps.iter().find(|(t, _)| x >= *t).map(|(_, e)| *e).ok_or_else(|| format!("operation size {x} was not covered by the curve"))
    }

    pub fn steps(&self) -> &[(f64, f64)] {
        &self.steps
    }

    /// Every efficiency multiplied by `k`, clamped to `(0, 1]`. Preserves the ordering of the steps' relative shape.
    pub fn scaled(&self, k: f64) -> EffCurve {
        EffCurve { steps: self.steps.iter().map(|&(t, e)| (t, (e * k).clamp(1e-6, 1.0))).collect() }
    }

    fn read(t: &T, unit: f64, what: &str) -> Res<EffCurve> {
        let rows = t.as_arr().ok_or_else(|| format!("{what}: expected a list of [threshold, efficiency]"))?;
        let mut steps = Vec::new();
        for r in rows {
            let (a, b) = json::pair(r, what)?;
            steps.push((a * unit, b.ok_or_else(|| format!("{what}: efficiency is null"))?));
        }
        EffCurve::new(steps, what)
    }
}

/// A processing engine (`Processor`): per datatype a peak and an efficiency curve over operation FLOPs.
#[derive(Clone, Debug, PartialEq)]
pub struct Engine {
    types: Vec<(String, f64, EffCurve)>,
}

impl Engine {
    fn read(t: &T, what: &str) -> Res<Engine> {
        let fields = t.as_fields().ok_or_else(|| format!("{what}: expected an object keyed by datatype"))?;
        let mut types = Vec::new();
        for (k, v) in fields {
            Dtype::parse(k).map_err(|e| format!("{what}: {e}"))?;
            let tflops = json::num(v, "tflops", what)?;
            if tflops <= 0.0 {
                return Err(format!("{what}.{k}: tflops must be positive"));
            }
            let curve = EffCurve::read(json::field(v, "gflops_efficiency", what)?, 1e9, what)?;
            types.push((k.clone(), tflops * 1e12, curve));
        }
        Ok(Engine { types })
    }

    fn entry(&self, d: Dtype) -> Res<&(String, f64, EffCurve)> {
        let find = |k: &str| self.types.iter().find(|(n, _, _)| n == k);
        find(d.key())
            .or_else(|| if d == Dtype::Bfloat16 { find("float16") } else { None })
            .ok_or_else(|| format!("unsupported datatype {} for this engine", d.key()))
    }

    pub fn flops(&self, d: Dtype) -> Res<f64> {
        Ok(self.entry(d)?.1)
    }

    pub fn efficiency(&self, d: Dtype, op_flops: f64) -> Res<f64> {
        self.entry(d)?.2.eff(op_flops)
    }

    pub fn throughput(&self, d: Dtype, op_flops: f64) -> Res<f64> {
        let e = self.entry(d)?;
        Ok(e.1 * e.2.eff(op_flops)?)
    }

    pub fn scaled(&self, k: f64) -> Engine {
        Engine { types: self.types.iter().map(|(n, f, c)| (n.clone(), *f, c.scaled(k))).collect() }
    }
}

/// A memory tier (`Memory`). Capacity is kept as f64 because upstream's `a100_80e.json` has `"GiB": 80000000000`, which
/// overflows u64 once multiplied by 1024^3.
#[derive(Clone, Debug, PartialEq)]
pub struct Mem {
    pub capacity: f64,
    pub bandwidth: f64,
    eff: EffCurve,
}

impl Mem {
    fn read(t: &T, what: &str) -> Res<Mem> {
        let gib = json::num(t, "GiB", what)?;
        let gbps = json::num(t, "GBps", what)?;
        if gib < 0.0 || gbps <= 0.0 {
            return Err(format!("{what}: GiB must be >= 0 and GBps > 0"));
        }
        Ok(Mem {
            capacity: gib * 1024.0 * 1024.0 * 1024.0,
            bandwidth: gbps * 1e9,
            eff: EffCurve::read(json::field(t, "MB_efficiency", what)?, 1e6, what)?,
        })
    }

    pub fn efficiency(&self, op_bytes: f64) -> Res<f64> {
        self.eff.eff(op_bytes)
    }

    pub fn throughput(&self, op_bytes: f64) -> Res<f64> {
        Ok(self.bandwidth * self.eff.eff(op_bytes)?)
    }

    pub fn scaled(&self, k: f64) -> Mem {
        Mem { capacity: self.capacity, bandwidth: self.bandwidth, eff: self.eff.scaled(k) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetOp {
    P2p,
    ReduceScatter,
    AllGather,
    AllReduce,
}

impl NetOp {
    fn key(self) -> &'static str {
        match self {
            NetOp::P2p => "p2p",
            NetOp::ReduceScatter => "reduce_scatter",
            NetOp::AllGather => "all_gather",
            NetOp::AllReduce => "all_reduce",
        }
    }
}

/// One tier of the network (`Network`). `ops[op] = (scalar, offset)`: time = latency + size*scalar*(1 + offset/n) / (bw*eff).
#[derive(Clone, Debug, PartialEq)]
pub struct NetTier {
    pub bandwidth: f64,
    pub efficiency: f64,
    pub size: u64,
    pub latency: f64,
    ops: [(f64, f64); 4],
    pub must_be_filled: bool,
    pub processor_usage: f64,
    /// New work (not Calculon): this tier is a wide-area link between sites, used by `SyncPolicy::{LocalSgd, Distro}`.
    pub wan: bool,
    /// New work: expected fractional slowdown of the transfer from WAN jitter and loss (0.0 = none).
    pub jitter: f64,
}

impl NetTier {
    const KEYS: [&'static str; 7] = ["bandwidth", "efficiency", "size", "latency", "ops", "must_be_filled", "processor_usage"];

    fn read(t: &T, what: &str) -> Res<NetTier> {
        let mut allowed: Vec<&str> = Self::KEYS.to_vec();
        allowed.extend(["wan", "jitter"]);
        let fields = t.as_fields().ok_or_else(|| format!("{what}: expected an object"))?;
        for (k, _) in fields {
            if !allowed.contains(&k.as_str()) {
                return Err(format!("{what}: unknown key '{k}'"));
            }
        }
        for k in Self::KEYS {
            json::field(t, k, what)?;
        }
        let ops_t = json::field(t, "ops", what)?;
        let mut ops = [(0.0, 0.0); 4];
        for (i, op) in [NetOp::P2p, NetOp::ReduceScatter, NetOp::AllGather, NetOp::AllReduce].into_iter().enumerate() {
            let (scalar, offset) = json::pair(json::field(ops_t, op.key(), what)?, what)?;
            if scalar <= 0.0 {
                return Err(format!("{what}: invalid network scalar for {}: {scalar}", op.key()));
            }
            ops[i] = match (op, offset) {
                (NetOp::P2p, None) => (scalar, 0.0),
                (NetOp::P2p, Some(_)) => return Err(format!("{what}: can't give offset for p2p")),
                (_, Some(o)) => (scalar, o),
                (_, None) => return Err(format!("{what}: must give offset for {}", op.key())),
            };
        }
        if ops_t.as_fields().map_or(0, |f| f.len()) != 4 {
            return Err(format!("{what}: ops must be exactly p2p, reduce_scatter, all_gather, all_reduce"));
        }
        let bw = json::num(t, "bandwidth", what)? * 1e9;
        let eff = json::num(t, "efficiency", what)?;
        let usage = json::num(t, "processor_usage", what)?;
        if bw <= 0.0 || !(eff > 0.0 && eff <= 1.0) || !(0.0..1.0).contains(&usage) {
            return Err(format!("{what}: need bandwidth > 0, 0 < efficiency <= 1, 0 <= processor_usage < 1"));
        }
        let wan = match t.get("wan") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| format!("{what}: 'wan' is not a boolean"))?,
        };
        let jitter = match t.get("jitter") {
            None => 0.0,
            Some(v) => {
                v.as_f64().filter(|j| j.is_finite() && *j >= 0.0).ok_or_else(|| format!("{what}: 'jitter' must be a number >= 0"))?
            }
        };
        Ok(NetTier {
            bandwidth: bw,
            efficiency: eff,
            size: json::uint(t, "size", what)?,
            latency: json::num(t, "latency", what)?,
            ops,
            must_be_filled: json::boolean(t, "must_be_filled", what)?,
            processor_usage: usage,
            wan,
            jitter,
        })
    }

    /// A wide-area tier between sites (new work). Ring collectives: all-reduce 2(n-1)/n, reduce-scatter and all-gather (n-1)/n.
    pub fn wan(bandwidth_gbps: f64, latency_s: f64, efficiency: f64, jitter: f64) -> Res<NetTier> {
        if !(bandwidth_gbps > 0.0 && latency_s >= 0.0 && efficiency > 0.0 && efficiency <= 1.0 && jitter >= 0.0) {
            return Err("wan tier: need bandwidth > 0, latency >= 0, 0 < efficiency <= 1, jitter >= 0".into());
        }
        Ok(NetTier {
            bandwidth: bandwidth_gbps * 1e9,
            efficiency,
            size: 1 << 20,
            latency: latency_s,
            ops: [(1.0, 0.0), (1.0, -1.0), (1.0, -1.0), (2.0, -1.0)],
            must_be_filled: false,
            processor_usage: 0.0,
            wan: true,
            jitter,
        })
    }

    pub fn scalar(&self, op: NetOp) -> f64 {
        self.ops[op as usize].0
    }

    /// `Network.time`. Collectives need at least two participants, p2p exactly two.
    pub fn time(&self, op: NetOp, op_size: f64, comm_size: u64) -> f64 {
        debug_assert!(if op == NetOp::P2p { comm_size == 2 } else { comm_size >= 2 }, "bad participants for {:?}", op);
        debug_assert!(op_size >= 0.0);
        let (scalar, offset) = self.ops[op as usize];
        let mut size = op_size * scalar;
        let chunk = size / comm_size as f64;
        size += chunk * offset;
        (self.latency + size / (self.bandwidth * self.efficiency)) * (1.0 + self.jitter)
    }

    pub fn with_efficiency_scaled(&self, k: f64) -> NetTier {
        NetTier { efficiency: (self.efficiency * k).clamp(1e-6, 1.0), ..self.clone() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcMode {
    Roofline,
    NoOverlap,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SystemSpec {
    pub name: String,
    pub matrix: Engine,
    pub vector: Engine,
    pub mem1: Mem,
    pub mem2: Mem,
    pub mode: ProcMode,
    pub nets: Vec<NetTier>,
    /// sha256 of the source text this was read from (or of its canonical rebuild), for `Estimate.provenance.inputs_sha`.
    pub source_sha: String,
}

impl SystemSpec {
    /// Reads upstream system JSON as is (`System.__init__`). `name` is only a label.
    pub fn from_json(text: &str, name: &str) -> Res<SystemSpec> {
        let t = json::parse(text, "system")?;
        for k in ["matrix", "vector", "mem1", "mem2", "processing_mode", "networks"] {
            json::field(&t, k, "system")?;
        }
        let mode = match json::text(&t, "processing_mode", "system")? {
            "roofline" => ProcMode::Roofline,
            "no_overlap" => ProcMode::NoOverlap,
            o => return Err(format!("system: processing_mode '{o}' is not roofline or no_overlap")),
        };
        let nets = json::list(&t, "networks", "system")?
            .iter()
            .enumerate()
            .map(|(i, n)| NetTier::read(n, &format!("system.networks[{i}]")))
            .collect::<Res<Vec<_>>>()?;
        if nets.is_empty() {
            return Err("system: at least one network tier is required".into());
        }
        Ok(SystemSpec {
            name: name.to_string(),
            matrix: Engine::read(json::field(&t, "matrix", "system")?, "system.matrix")?,
            vector: Engine::read(json::field(&t, "vector", "system")?, "system.vector")?,
            mem1: Mem::read(json::field(&t, "mem1", "system")?, "system.mem1")?,
            mem2: Mem::read(json::field(&t, "mem2", "system")?, "system.mem2")?,
            mode,
            nets,
            source_sha: sha256_hex(text.as_bytes()),
        })
    }

    pub fn num_networks(&self) -> usize {
        self.nets.len()
    }

    pub fn network(&self, tier: usize) -> Res<&NetTier> {
        self.nets.get(tier).ok_or_else(|| format!("bad network tier id {tier}"))
    }

    /// `System.get_processing_time`.
    pub fn processing_time(&self, flops_time: f64, mem_time: f64) -> f64 {
        match self.mode {
            ProcMode::Roofline => flops_time.max(mem_time),
            ProcMode::NoOverlap => flops_time + mem_time,
        }
    }

    /// `System.compute_offload_time`. Zero bytes take zero time (upstream would divide 0 by the smallest-size efficiency).
    pub fn offload_time(&self, size: f64) -> Res<f64> {
        Ok(size / self.mem2.throughput(size)?)
    }

    /// A copy with the given multipliers on efficiency (new work, used by `calibrate`). `net` is per tier; missing tiers keep 1.0.
    pub fn with_multipliers(&self, matrix: f64, vector: f64, mem1: f64, net: &[f64]) -> SystemSpec {
        let mut s = self.clone();
        s.matrix = self.matrix.scaled(matrix);
        s.vector = self.vector.scaled(vector);
        s.mem1 = self.mem1.scaled(mem1);
        for (i, n) in s.nets.iter_mut().enumerate() {
            *n = n.with_efficiency_scaled(net.get(i).copied().unwrap_or(1.0));
        }
        s
    }

    /// Adds a WAN tier and returns its index.
    pub fn push_tier(&mut self, tier: NetTier) -> usize {
        self.nets.push(tier);
        self.nets.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const A100: &str = include_str!("../upstream/systems/a100_80g.json");

    #[test]
    fn reads_the_upstream_a100_file_as_is() {
        let s = SystemSpec::from_json(A100, "a100").unwrap();
        assert_eq!(s.nets.len(), 2);
        assert_eq!(s.matrix.flops(Dtype::Float16).unwrap(), 312e12);
        // 128 GFLOP and up is 0.95; 16..128 is 0.9; the table is a step function, not an interpolation.
        assert_eq!(s.matrix.efficiency(Dtype::Float16, 128e9).unwrap(), 0.95);
        assert_eq!(s.matrix.efficiency(Dtype::Float16, 127e9).unwrap(), 0.9);
        assert_eq!(s.matrix.efficiency(Dtype::Float16, 0.0).unwrap(), 0.1);
        assert_eq!(s.mem1.efficiency(100e6).unwrap(), 0.90);
        assert_eq!(s.mem1.capacity, 80.0 * 1073741824.0);
        assert_eq!(s.mode, ProcMode::NoOverlap);
        assert!(!s.nets[0].wan && s.nets[0].must_be_filled);
        // bf16 is not in the file; it falls back to the float16 curve (documented deviation).
        assert_eq!(s.matrix.flops(Dtype::Bfloat16).unwrap(), 312e12);
        assert!(s.matrix.flops(Dtype::Float8).is_err());
    }

    #[test]
    fn network_time_is_the_upstream_formula() {
        let s = SystemSpec::from_json(A100, "a100").unwrap();
        let nv = &s.nets[0];
        // all_reduce [2.0, -1] on 8 ranks: 2*size*(1 - 1/8) bytes at 300 GB/s * 0.65, plus latency 10 us.
        let size = 1.0e9;
        let want = 1e-5 + size * 2.0 * (1.0 - 1.0 / 8.0) / (300e9 * 0.65);
        assert!((nv.time(NetOp::AllReduce, size, 8) - want).abs() < 1e-12);
        // p2p [1.0, null] has no offset.
        assert!((nv.time(NetOp::P2p, size, 2) - (1e-5 + size / (300e9 * 0.65))).abs() < 1e-12);
    }

    #[test]
    fn rejects_malformed_files() {
        assert!(SystemSpec::from_json("{}", "x").is_err());
        let bad_mode = A100.replace("no_overlap", "magic");
        assert!(SystemSpec::from_json(&bad_mode, "x").unwrap_err().contains("processing_mode"));
        let bad_eff = A100.replace("[0, 0.1]", "[0, 1.5]");
        assert!(SystemSpec::from_json(&bad_eff, "x").is_err());
        let extra = A100.replace("\"latency\": 0.00001,", "\"latency\": 0.00001, \"bogus\": 1,");
        assert!(SystemSpec::from_json(&extra, "x").unwrap_err().contains("bogus"));
    }

    #[test]
    fn the_80e_unit_slip_reads_without_overflow() {
        let s = SystemSpec::from_json(include_str!("../upstream/systems/a100_80e.json"), "80e").unwrap();
        assert!(s.mem1.capacity > 1e19, "upstream's 80000000000 GiB is kept as written, in f64");
    }

    #[test]
    fn wan_tier_applies_jitter_and_ring_factors() {
        let w = NetTier::wan(1.0, 0.05, 0.8, 0.25).unwrap();
        let t = w.time(NetOp::AllReduce, 1e9, 4);
        let want = (0.05 + 1e9 * 2.0 * (1.0 - 0.25) / (1e9 * 0.8)) * 1.25;
        assert!((t - want).abs() < 1e-9);
        assert!(NetTier::wan(0.0, 0.0, 1.0, 0.0).is_err());
    }
}
