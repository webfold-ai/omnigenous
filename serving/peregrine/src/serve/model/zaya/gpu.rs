//! The device projection executor for ZAYA1 (feature `gpu`): every Q4 chart resident on the
//! Vulkan device in the Omnigenous `Carrier::Q4` layout, served by the existing kernels —
//! `gemv_dp4a` (one activation) and `gemv_dp4a_batch` (a prefill batch) over
//! `quantize_vec` / `quantize_batch` activations.
//!
//! This module is the projection seam ONLY. The architecture ([`super::forward`]) runs on the
//! host and asks for `W·x`; each answer is one host↔device round trip (`staged_dispatch`: the
//! activation up, the result written straight into a host-visible buffer, one queue drain). The
//! charts are uploaded once from the container's mapping — the file's bytes go to the device
//! without a host copy — and every descriptor set is bound ONCE: the runtime's `bind` allocates a
//! fresh descriptor pool per call and never frees it, so a decode step that bound per dispatch
//! would leak ~600 pools per token.
//!
//! Nothing here is a new kernel: the weights are in the layout `pack_proj` has always produced,
//! the activation quantization is the one both the CPU row kernels and the device gemv already
//! assume, and a GPU/CPU differential is the proof the seam composes (the example's `selftest`).

use std::collections::HashMap;

use modelfold::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
use modelfold::simt::{gemv_dp4a_batch_bytes, gemv_dp4a_dyn_bytes, Carrier};
use modelfold::simt_nn::{quantize_batch_bytes, quantize_vec_bytes};

use super::forward::Projections;
use super::Mat;
use super::ZayaWeights;

/// Threads per workgroup of the gemv kernels (the decode path's own default).
pub const LOCAL: u32 = 128;
/// Batch tile of the prefill gemm (the caller zero-pads the batch to a multiple of it).
pub const BT: u32 = 16;
/// Largest prefill batch one projection takes (bounds every activation buffer).
pub const BMAX: usize = 128;
/// `Carrier::Q4.pack() / 4` — the activation deinterleave the quantizers are built for.
const DPW: u32 = 2;
/// Binding count of the gemv kernels (W, XQ, OUT, DM, XS, SX) and the quantizers (in, xq, sx, xs).
const GEMV_BINDS: u32 = 6;
const QUANT_BINDS: u32 = 4;

/// `ZAYA_GEMV_AUDIT=1`: recompute every projection this executor returns on the CPU row
/// kernels (the load must hold a CPU face) and log the per-call error — the in-situ differential
/// that named the layer where the two backends part. Off by default; costs nothing when off.
fn audit(w: &ZayaWeights, mat: Mat, x: &[f32], yg: &[f32], tag: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("ZAYA_GEMV_AUDIT").is_some()) {
        return;
    }
    let p = w.proj(mat);
    if p.rowq.is_empty() {
        return;
    }
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let yc = crate::serve::model::cpu_matvec_f32(p, &xd);
    let mut mx = 0f32;
    let (mut se, mut sv) = (0f64, 0f64);
    for (a, b) in yg.iter().zip(&yc) {
        let e = *a as f64 - *b as f64;
        mx = mx.max(e.abs() as f32);
        se += e * e;
        sv += (*b as f64) * (*b as f64);
    }
    let rel = (se / sv.max(1e-30)).sqrt();
    eprintln!(
        "zaya-audit {tag} {} m={} |x|max={:.3e} max_abs={mx:.3e} rel_rms={rel:.3e}",
        mat.tensor(),
        yg.len(),
        x.iter().fold(0f32, |m, &v| m.max(v.abs()))
    );
}

fn bytes_of<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// One chart on the device: its two faces and its two pre-bound descriptor sets.
struct Chart {
    w: Buffer,
    dm: Buffer,
    m: usize,
    k: usize,
    d_dec: DescriptorSet,
    d_bat: DescriptorSet,
}

/// The activation buffers for one input width, and the two quantize pipelines over them.
struct Act {
    k: usize,
    x: Buffer,
    xq: Buffer,
    sx: Buffer,
    xs: Buffer,
    p_qvec: Pipeline,
    p_qbat: Pipeline,
    d_qvec: DescriptorSet,
    d_qbat: DescriptorSet,
}

/// The device executor.
pub struct ZayaGpu {
    g: Gpu,
    embed: Chart,
    /// layer `l`: `[0]` = fused qkvd, `[1]` = o, `[2]` = router down, `[3 + e]` = expert `e`
    /// gate_up, `[3 + E + e]` = expert `e` down.
    layers: Vec<Vec<Chart>>,
    n_experts: usize,
    p_dec: HashMap<(usize, usize), Pipeline>,
    p_bat: HashMap<(usize, usize), Pipeline>,
    /// `[0]` for the hidden width, `[1]` for the attention width (`nh·hd`).
    act: [Act; 2],
    out: Buffer,
    out_ptr: *mut u8,
    out_n: usize,
    /// host↔device round trips so far.
    pub round_trips: u64,
    /// bytes sent up / brought back so far.
    pub bytes_up: u64,
    pub bytes_down: u64,
    /// bytes of charts on the device.
    pub device_bytes: usize,
}

impl ZayaGpu {
    /// Upload every chart and bind every descriptor set. `Err` is an honest skip (no Vulkan
    /// compute device) or a named failure (an allocation that did not fit).
    pub fn new(w: &ZayaWeights, progress: &mut dyn FnMut(&str)) -> Result<ZayaGpu, String> {
        if w.bytes().is_none() {
            return Err("ZayaGpu: the weights hold no mapping — open the container with Face::Device or Face::Both".into());
        }
        let g = Gpu::new()?;
        let cfg = &w.cfg;
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for r in &w.manifest.tensors {
            let shape = (r.shape[0], r.shape[1]);
            if r.kind == "q4" && !shapes.contains(&shape) {
                shapes.push(shape);
            }
        }
        let mut p_dec = HashMap::new();
        let mut p_bat = HashMap::new();
        for &(m, k) in &shapes {
            let (mu, ku) = (m as u32, k as u32);
            p_dec.insert(
                (m, k),
                g.pipeline(
                    &gemv_dp4a_dyn_bytes(mu, ku, LOCAL, 1, Carrier::Q4),
                    GEMV_BINDS,
                ),
            );
            p_bat.insert(
                (m, k),
                g.pipeline(
                    &gemv_dp4a_batch_bytes(mu, ku, LOCAL, Carrier::Q4, BT),
                    GEMV_BINDS,
                ),
            );
        }
        let out_n = (BMAX * 2 * cfg.moe_dff).max(cfg.vocab);
        let (out, out_ptr) = g.host_read_buffer(out_n * 4);
        let act = [
            Self::act(&g, cfg.hidden, &out),
            Self::act(&g, cfg.nh * cfg.hd, &out),
        ];
        let pick = |k: usize| -> &Act {
            if k == cfg.hidden {
                &act[0]
            } else {
                assert_eq!(k, cfg.nh * cfg.hd, "no activation buffers for width {k}");
                &act[1]
            }
        };
        let device_bytes = std::cell::Cell::new(0usize);
        let n_charts = std::cell::Cell::new(0usize);
        let mk = |name: &str| -> Result<Chart, String> {
            let (words, dm, m, k) = w.q4(name);
            let wb = g.upload(words);
            let dmb = g.upload(dm);
            let a = pick(k);
            let pd = p_dec
                .get(&(m, k))
                .ok_or_else(|| format!("{name}: no decode pipeline for {m}x{k}"))?;
            let pb = p_bat
                .get(&(m, k))
                .ok_or_else(|| format!("{name}: no batch pipeline for {m}x{k}"))?;
            let d_dec = g.bind(pd, &[&wb, &a.xq, &out, &dmb, &a.xs, &a.sx]);
            let d_bat = g.bind(pb, &[&wb, &a.xq, &out, &dmb, &a.xs, &a.sx]);
            device_bytes.set(device_bytes.get() + (words.len() + dm.len()) * 4);
            n_charts.set(n_charts.get() + 1);
            Ok(Chart {
                w: wb,
                dm: dmb,
                m,
                k,
                d_dec,
                d_bat,
            })
        };
        let embed = mk("model.embed_tokens.weight")?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let mut v = Vec::with_capacity(3 + 2 * cfg.experts);
            v.push(mk(&Mat::Qkvd(l).tensor())?);
            v.push(mk(&Mat::O(l).tensor())?);
            v.push(mk(&Mat::RouterDown(l).tensor())?);
            for e in 0..cfg.experts {
                v.push(mk(&Mat::ExpertGu(l, e).tensor())?);
            }
            for e in 0..cfg.experts {
                v.push(mk(&Mat::ExpertDown(l, e).tensor())?);
            }
            layers.push(v);
            if l % 8 == 7 || l + 1 == cfg.layers {
                progress(&format!(
                    "uploaded layer {}/{}: {} charts, {:.1} MiB on device",
                    l + 1,
                    cfg.layers,
                    n_charts.get(),
                    device_bytes.get() as f64 / 1048576.0
                ));
            }
        }
        progress(&format!("device: {}", g.device_name()));
        Ok(ZayaGpu {
            g,
            embed,
            layers,
            n_experts: cfg.experts,
            p_dec,
            p_bat,
            act,
            out,
            out_ptr,
            out_n,
            round_trips: 0,
            bytes_up: 0,
            bytes_down: 0,
            device_bytes: device_bytes.get(),
        })
    }

    fn act(g: &Gpu, k: usize, _out: &Buffer) -> Act {
        let x = g.device_buffer(BMAX * k * 4);
        let xq = g.device_buffer(BMAX * (k / 4) * 4);
        let sx = g.device_buffer(BMAX * (k / 32) * 4);
        let xs = g.device_buffer(BMAX * (k / 32) * 4);
        let p_qvec = g.pipeline(&quantize_vec_bytes(k as u32, DPW), QUANT_BINDS);
        let p_qbat = g.pipeline(&quantize_batch_bytes(k as u32, DPW), QUANT_BINDS);
        let d_qvec = g.bind(&p_qvec, &[&x, &xq, &sx, &xs]);
        let d_qbat = g.bind(&p_qbat, &[&x, &xq, &sx, &xs]);
        Act {
            k,
            x,
            xq,
            sx,
            xs,
            p_qvec,
            p_qbat,
            d_qvec,
            d_qbat,
        }
    }

    fn locate(&self, mat: Mat) -> (&Act, &Chart) {
        let ch = match mat {
            Mat::Embed => &self.embed,
            Mat::Qkvd(l) => &self.layers[l][0],
            Mat::O(l) => &self.layers[l][1],
            Mat::RouterDown(l) => &self.layers[l][2],
            Mat::ExpertGu(l, e) => &self.layers[l][3 + e],
            Mat::ExpertDown(l, e) => &self.layers[l][3 + self.n_experts + e],
        };
        let a = if ch.k == self.act[0].k {
            &self.act[0]
        } else {
            &self.act[1]
        };
        (a, ch)
    }

    fn read(&self, off: usize, n: usize) -> Vec<f32> {
        assert!(off + n <= self.out_n, "readback past the output buffer");
        unsafe { std::slice::from_raw_parts(self.out_ptr.add(off * 4) as *const f32, n) }.to_vec()
    }

    pub fn device_name(&self) -> &str {
        self.g.device_name()
    }
}

impl Projections for ZayaGpu {
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32> {
        let (a, ch) = self.locate(mat);
        let (m, k) = (ch.m, ch.k);
        assert_eq!(x.len(), k, "{}: activation width", mat.tensor());
        let pipe = self.p_dec[&(m, k)];
        self.g.staged_dispatch(
            &[(&a.x, bytes_of(x))],
            &[
                Dispatch {
                    pipe: a.p_qvec,
                    dset: a.d_qvec,
                    groups: (1, 1),
                },
                Dispatch {
                    pipe,
                    dset: ch.d_dec,
                    groups: ((m as u32).div_ceil(LOCAL), 1),
                },
            ],
        );
        self.round_trips += 1;
        self.bytes_up += (k * 4) as u64;
        self.bytes_down += (m * 4) as u64;
        let y = self.read(0, m);
        audit(w, mat, x, &y, "gemv");
        y
    }

    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        if xs.len() == 1 {
            return vec![self.gemv(w, mat, xs[0])];
        }
        let (a, ch) = self.locate(mat);
        let (m, k) = (ch.m, ch.k);
        let b = xs.len();
        let audit_on = std::env::var_os("ZAYA_GEMV_AUDIT").is_some();
        let bp = b.div_ceil(BT as usize) * BT as usize;
        assert!(
            bp <= BMAX,
            "prefill batch {b} (padded {bp}) over BMAX {BMAX}"
        );
        let mut buf = vec![0f32; bp * k];
        for (i, r) in xs.iter().enumerate() {
            assert_eq!(r.len(), k);
            buf[i * k..(i + 1) * k].copy_from_slice(r);
        }
        let pipe = self.p_bat[&(m, k)];
        self.g.staged_dispatch(
            &[(&a.x, bytes_of(&buf))],
            &[
                Dispatch {
                    pipe: a.p_qbat,
                    dset: a.d_qbat,
                    groups: (1, bp as u32),
                },
                Dispatch {
                    pipe,
                    dset: ch.d_bat,
                    groups: ((m as u32).div_ceil(LOCAL), (bp as u32) / BT),
                },
            ],
        );
        self.round_trips += 1;
        self.bytes_up += (buf.len() * 4) as u64;
        self.bytes_down += (b * m * 4) as u64;
        let out: Vec<Vec<f32>> = (0..b).map(|i| self.read(i * m, m)).collect();
        if audit_on {
            for (i, (y, x)) in out.iter().zip(xs).enumerate() {
                audit(w, mat, x, y, &format!("gemm[{i}/{b}]"));
            }
        }
        out
    }

    fn name(&self) -> &'static str {
        "gpu (modelfold Vulkan: Q4 charts on device, gemv_dp4a / gemv_dp4a_batch)"
    }

    fn round_trips(&self) -> u64 {
        self.round_trips
    }
}
