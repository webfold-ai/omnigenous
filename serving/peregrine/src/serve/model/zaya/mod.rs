//! ZAYA1 — `ZayaForCausalLM` (Zyphra/ZAYA1-8B, base revision [`BASE_REVISION`]) served natively.
//!
//! The architecture lives HERE, at the serving layer, in its own graph: it is not forced through
//! the Qwen/Llama `Model`/`LayerW` shapes, and no loader renames another family to reach it. What
//! it reuses is the substrate the other models already serve on:
//!
//! * the Omnigenous `Carrier::Q4` chart ([`super::Proj`] `words`/`dm`, `rowq`/`dfr`/`lofr`) —
//!   [`chart`] packs, dequantizes and builds the CPU row face of that exact encoding;
//! * the CPU row kernels through [`super::cpu_matvec_f32`] / [`super::cpu_matmat_f32`] (apeiron's
//!   `chart_native` Q8-activation plan under them);
//! * the device `gemv_dp4a` / `gemv_dp4a_batch` kernels over `quantize_vec` / `quantize_batch`
//!   activations (feature `gpu`, [`gpu`]).
//!
//! The weight artifact is a packed container ([`Manifest`]): every matrix with ≥ 0.5 M parameters
//! is a Q4 chart, the small tensors are f32 widened from the checkpoint's BF16, and the record of
//! each — base revision, converter, layout, hashes, the per-tensor layout check — travels in the
//! file. Nothing holds a float mirror of a chart.
//!
//! Reference semantics (read off the installed `transformers` 5.15.0 `models/zaya` and the
//! modules it imports, not off the architecture name): Compressed Convolutional Attention with a
//! 2-tap depthwise + 2-tap grouped causal conv over the raw q|k projection and a residual q/k
//! path, an L2 q/k norm with a learned per-KV-head key temperature, partial rotary on the first
//! half of the head, a value head split current/delayed, a cross-layer router state with an MLP
//! router and a no-compute "skip" class, top-1 experts with the softmax weight, and per-block
//! learned residual scaling in an f32 residual stream.

use std::collections::HashMap;
use std::path::Path;

use super::{ExpertW, Proj};

pub mod chart;
pub mod convert;
pub mod forward;
pub mod generate;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod serve;
pub mod template;
#[cfg(test)]
mod tests;

/// The official base repository.
pub const BASE_REPO: &str = "Zyphra/ZAYA1-8B";
/// The pinned base revision.
pub const BASE_REVISION: &str = "67d34da515b30409ee8daa67c3605c4402d03f6f";
/// The four official BF16 shards at the pinned revision: `(file, bytes, sha256)` — the pins the
/// item's BF16 smoke verified and this converter re-verifies before reading a shard.
pub const BASE_SHARDS: [(&str, u64, &str); 4] = [
    (
        "model-00001-of-00004.safetensors",
        5_225_951_004,
        "4bd392be96c2e58f332246ce767f69804bce3ccb8e5cb96e3d52bcb192fd931d",
    ),
    (
        "model-00002-of-00004.safetensors",
        4_982_058_288,
        "22852fd86b31271426067619fd4e4c3e6488c3e59b15f0fb97987254b15bba28",
    ),
    (
        "model-00003-of-00004.safetensors",
        4_982_058_208,
        "6147c66cbe6ef18906a32a4c1c35883ed22545ba9ea2624e0055249500307eb1",
    ),
    (
        "model-00004-of-00004.safetensors",
        2_491_071_244,
        "9f50221aeed836e3942fbd38ad9dd10840bbc0e8e622680591c862510333096d",
    ),
];

pub const CONTAINER_MAGIC: &[u8; 8] = b"ZQ4ZAYA1";
pub const CONTAINER_VERSION: u32 = 1;
/// `Manifest::format` — anything else is refused by name at open.
pub const FORMAT: &str = "omnigenous-q4-chart";
/// Header: magic (8) + version (4) + manifest length (8) + manifest sha256 (32).
pub const HEADER_FIXED: usize = 8 + 4 + 8 + 32;
/// Data starts at the first 256-byte boundary after the manifest; every tensor blob is 256-aligned.
pub const ALIGN: u64 = 256;
/// The converter reserves this much room for the manifest so the header can be rewritten in place.
pub const MANIFEST_ROOM: u64 = 4 << 20;

// ── the config ───────────────────────────────────────────────────────────────────────────────────

/// The checkpoint geometry, read off `config.json` and checked against what this graph implements.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ZayaConfig {
    pub hidden: usize,
    pub layers: usize,
    /// query heads (`num_attention_heads`).
    pub nh: usize,
    /// KV heads (`num_key_value_heads`): head 0 carries the current-token value, head 1 the
    /// previous token's delayed projection.
    pub nkv: usize,
    pub hd: usize,
    pub vocab: usize,
    pub moe_dff: usize,
    pub experts: usize,
    pub top_k: usize,
    pub router_hidden: usize,
    pub eps: f32,
    pub rope_theta: f64,
    /// rotary dims = `partial_rotary_factor · hd` (64 at hd = 128).
    pub rope_dims: usize,
    /// `cca_time0` — the depthwise conv's kernel size.
    pub cca_time0: usize,
    /// `cca_time1` — the grouped conv's kernel size.
    pub cca_time1: usize,
    pub bos: usize,
    pub eos: usize,
    pub pad: usize,
}

impl ZayaConfig {
    /// The geometry of the pinned base, for a record that must name it.
    pub fn zaya1_8b() -> ZayaConfig {
        ZayaConfig {
            hidden: 2048,
            layers: 40,
            nh: 8,
            nkv: 2,
            hd: 128,
            vocab: 262_272,
            moe_dff: 2048,
            experts: 16,
            top_k: 1,
            router_hidden: 256,
            eps: 1e-5,
            rope_theta: 5_000_000.0,
            rope_dims: 64,
            cca_time0: 2,
            cca_time1: 2,
            bos: 2,
            eos: 106,
            pad: 0,
        }
    }

    /// Parse `config.json`, refusing every shape this graph does not implement — by name, never by
    /// falling into another family's loader.
    pub fn from_config_json(s: &str) -> Result<ZayaConfig, String> {
        let v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        let num = |k: &str| -> Result<usize, String> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| format!("config.json: missing unsigned `{k}`"))
        };
        let fnum = |k: &str| -> Result<f64, String> {
            v.get(k)
                .and_then(|x| x.as_f64())
                .ok_or_else(|| format!("config.json: missing number `{k}`"))
        };
        let strf = |k: &str| -> Result<String, String> {
            v.get(k)
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .ok_or_else(|| format!("config.json: missing string `{k}`"))
        };
        if strf("model_type")? != "zaya" {
            return Err(format!(
                "config.json: model_type {} is not `zaya` — this loader serves ZAYA1 only",
                strf("model_type")?
            ));
        }
        let archs = v
            .get("architectures")
            .and_then(|x| x.as_array())
            .ok_or("config.json: no architectures")?;
        if !archs.iter().any(|a| a.as_str() == Some("ZayaForCausalLM")) {
            return Err("config.json: architectures does not name ZayaForCausalLM".into());
        }
        if strf("hidden_act")? != "silu" {
            return Err(format!("hidden_act {} is not silu", strf("hidden_act")?));
        }
        for (k, want) in [
            ("attention_bias", false),
            ("lm_head_bias", false),
            ("tie_word_embeddings", true),
        ] {
            let got = v
                .get(k)
                .and_then(|x| x.as_bool())
                .ok_or(format!("config.json: missing bool `{k}`"))?;
            if got != want {
                return Err(format!(
                    "config.json: {k} = {got}, this graph implements {want}"
                ));
            }
        }
        let types = v
            .get("layer_types")
            .and_then(|x| x.as_array())
            .ok_or("config.json: no layer_types")?;
        for t in types {
            if t.as_str() != Some("hybrid") {
                return Err(format!(
                    "config.json: layer type {:?} (sliding-window attention) is not implemented",
                    t.as_str()
                ));
            }
        }
        let rope = &v["rope_parameters"]["hybrid"];
        if rope.get("rope_type").and_then(|x| x.as_str()) != Some("default") {
            return Err("config.json: rope_parameters.hybrid.rope_type is not `default`".into());
        }
        let hd = num("head_dim")?;
        let prf = rope
            .get("partial_rotary_factor")
            .and_then(|x| x.as_f64())
            .ok_or("config.json: rope_parameters.hybrid.partial_rotary_factor")?;
        let nkv = num("num_key_value_heads")?;
        let cfg = ZayaConfig {
            hidden: num("hidden_size")?,
            layers: num("num_hidden_layers")?,
            nh: num("num_attention_heads")?,
            nkv,
            hd,
            vocab: num("vocab_size")?,
            moe_dff: num("moe_intermediate_size")?,
            experts: num("num_experts")?,
            top_k: num("num_experts_per_tok")?,
            router_hidden: num("router_hidden_size")?,
            eps: fnum("rms_norm_eps")? as f32,
            rope_theta: rope
                .get("rope_theta")
                .and_then(|x| x.as_f64())
                .ok_or("config.json: rope_parameters.hybrid.rope_theta")?,
            rope_dims: (hd as f64 * prf) as usize,
            cca_time0: num("cca_time0")?,
            cca_time1: num("cca_time1")?,
            bos: num("bos_token_id")?,
            eos: num("eos_token_id")?,
            pad: num("pad_token_id")?,
        };
        // ── what the FORWARD below implements, checked rather than assumed ─────────────────────
        if cfg.layers != types.len() {
            return Err("config.json: layer_types length != num_hidden_layers".into());
        }
        if cfg.top_k != 1 {
            return Err("ZAYA top-k must be 1 (the reference's own constraint)".into());
        }
        if !cfg.nh.is_multiple_of(cfg.nkv) || cfg.nkv != 2 {
            return Err(format!(
                "ZAYA: 2 KV heads (current/delayed) are implemented, got {nkv}"
            ));
        }
        if !cfg.hd.is_multiple_of(2) || !cfg.rope_dims.is_multiple_of(2) || cfg.rope_dims > cfg.hd {
            return Err("ZAYA: head_dim and rotary dims must be even".into());
        }
        if !((cfg.nh + cfg.nkv) * cfg.hd).is_multiple_of(128) || cfg.nkv * cfg.hd / 2 != 128 {
            return Err("ZAYA: the conv head block must be 128 channels (head_dim 128)".into());
        }
        if cfg.cca_time0 != 2 || cfg.cca_time1 != 2 {
            return Err(
                "ZAYA: the 2-tap depthwise + 2-tap grouped CCA conv is what is implemented".into(),
            );
        }
        for (name, k) in [
            ("hidden", cfg.hidden),
            ("o_proj", cfg.nh * cfg.hd),
            ("router", cfg.router_hidden),
            ("expert down", cfg.moe_dff),
        ] {
            if !k.is_multiple_of(32) {
                return Err(format!(
                    "ZAYA: {name} width {k} is not a whole number of 32-weight blocks"
                ));
            }
        }
        Ok(cfg)
    }

    /// `q|k` channels through the conv (`(nh + nkv) · hd`, 1280 at the pinned shape).
    pub fn conv_ch(&self) -> usize {
        (self.nh + self.nkv) * self.hd
    }
    /// Rows of the fused `q | k | v_current | v_delayed` projection.
    pub fn qkvd_rows(&self) -> usize {
        (self.nh + 2 * self.nkv) * self.hd
    }
    /// Router classes: the experts plus the no-compute skip.
    pub fn router_classes(&self) -> usize {
        self.experts + 1
    }
}

// ── the container record ────────────────────────────────────────────────────────────────────────

/// What the packed charts are, stated once so nothing downstream has to infer it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QuantSpec {
    pub carrier: String,
    pub block: usize,
    pub bits: usize,
    pub reconstruction: String,
    pub words_layout: String,
    pub dm_layout: String,
    pub cpu_face: String,
    pub activation: String,
}

impl Default for QuantSpec {
    fn default() -> QuantSpec {
        QuantSpec {
            carrier: "modelfold::simt::Carrier::Q4 (Omnigenous Q4 chart)".into(),
            block: 32,
            bits: 4,
            reconstruction: "per 32-weight block along k: lo = min, hi = max, d = (hi - lo)/15, \
 both rounded to f16 (d16, lo16); q = clamp(round((w - lo)/d), 0, 15); w = d16*q + lo16. A block \
 whose step rounds to f16 zero keeps the smallest f16 subnormal (2^-24) where the generic packer \
 would substitute a unit step; counted per tensor as flat_blocks"
                .into(),
            words_layout: "column-major u32 words[(kk/8)*m + r], nibble kk%8 = code of weight kk \
 (PyTorch row-major [out, in] with r = out channel, kk = input channel)"
                .into(),
            dm_layout: "u32 dm[b*m + r] = f16(d16) | f16(lo16) << 16, one per (32-block, row)"
                .into(),
            cpu_face: "row-major rowq[r*k/2 + b*16 + j] = q(b*32+j) | q(b*32+16+j)<<4 with the \
 same two f16 as dfr/lofr (row_chart_of), served by row_dot_q4_avx2"
                .into(),
            activation:
                "int8 per 32-block, dynamic scale absmax/127 (apeiron chart_native ActPlan \
 on the CPU kernels; quantize_vec/quantize_batch on the device)"
                    .into(),
        }
    }
}

/// The exact source this artifact was cut from.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BasePin {
    pub repo: String,
    pub revision: String,
    pub shards: Vec<ShardPin>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ShardPin {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// The converter identity, so an artifact names what made it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConverterPin {
    pub name: String,
    pub version: String,
    /// The webtrainer/peregrine revision the converter binary was built from (`UNKNOWN` when the
    /// build did not say).
    pub source_revision: String,
    pub apeiron_revision: String,
    pub modelfold_revision: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TensorCheck {
    /// rows the check compared (the chart's m = every row).
    pub rows: usize,
    pub max_abs_err: f32,
    pub rel_rms: f32,
    /// 32-blocks whose step fell below f16 resolution and kept the smallest f16 subnormal.
    pub flat_blocks: u64,
}

/// One tensor of the container.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TensorRec {
    pub name: String,
    /// `q4` (a chart: code words at `off`, scales at `dm_off`) or `f32`.
    pub kind: String,
    /// `[rows, width]`: for a chart the PyTorch `[out, in]`; for f32 the stored 2-D shape
    /// (`[1, n]` for a vector).
    pub shape: [usize; 2],
    pub off: u64,
    pub len: u64,
    pub dm_off: Option<u64>,
    pub dm_len: Option<u64>,
    /// The checkpoint tensors this record was cut from, in row order for a fused chart.
    pub sources: Vec<String>,
    /// A layout note where the stored shape is not the checkpoint's.
    pub layout: Option<String>,
    pub sha256: Option<String>,
    pub dm_sha256: Option<String>,
    pub check: Option<TensorCheck>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Totals {
    pub params_q4: u64,
    pub params_f32: u64,
    pub bytes_q4: u64,
    pub bytes_f32: u64,
}

/// The container's manifest — the provenance and the tensor map.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    pub quant: QuantSpec,
    pub base: BasePin,
    pub converter: ConverterPin,
    pub config: ZayaConfig,
    pub config_json: String,
    pub tensors: Vec<TensorRec>,
    pub totals: Totals,
}

// ── the weights on the host ─────────────────────────────────────────────────────────────────────

/// Which packed faces a load keeps: the CPU row charts, the file's device charts (feature `gpu`
/// uploads them), or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    Cpu,
    Device,
    Both,
}

/// The four learned per-channel terms of `ZayaResidualScaling`:
/// `out = (h + hs_bias) · hs_scale + (res + res_bias) · res_scale`.
#[derive(Clone, Debug, Default)]
pub struct ResidualScale {
    pub hs_scale: Vec<f32>,
    pub hs_bias: Vec<f32>,
    pub res_scale: Vec<f32>,
    pub res_bias: Vec<f32>,
}

impl ResidualScale {
    #[inline]
    pub fn apply(&self, h: &[f32], res: &[f32], out: &mut [f32]) {
        for (((o, &hv), &rv), i) in out.iter_mut().zip(h).zip(res).zip(0..self.hs_scale.len()) {
            let hs = (hv + self.hs_bias[i]) * self.hs_scale[i];
            let rs = (rv + self.res_bias[i]) * self.res_scale[i];
            *o = hs + rs;
        }
    }
}

/// One decoder layer.
pub struct ZayaLayer {
    /// fused `[q | k | v_current | v_delayed]`, `[qkvd_rows, hidden]`.
    pub qkvd: Proj,
    /// `[hidden, nh·hd]`.
    pub o: Proj,
    /// depthwise taps `[conv_ch][2]`: `[c][0]` multiplies the older frame, `[c][1]` the newer.
    pub conv_dw: Vec<f32>,
    pub conv_dw_b: Vec<f32>,
    /// the grouped conv as `[conv_ch][256]`: row `c` dots `[d_prev block (128) | d_new block (128)]`.
    pub conv_g: Vec<f32>,
    pub conv_g_b: Vec<f32>,
    /// `qk_norm.temp`, `[nkv]` — the per-KV-head key scale.
    pub qk_temp: Vec<f32>,
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub rs_attn: ResidualScale,
    pub rs_mlp: ResidualScale,
    /// router `down_proj`, `[router_hidden, hidden]`.
    pub router_down: Proj,
    pub router_down_b: Vec<f32>,
    /// `router_states_scale` — `None` on layer 0 (no cross-layer state is added there).
    pub router_states_scale: Option<Vec<f32>>,
    pub router_norm: Vec<f32>,
    /// `[router_hidden, router_hidden]` row-major.
    pub fc1: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2: Vec<f32>,
    pub fc2_b: Vec<f32>,
    /// `[classes, router_hidden]` row-major.
    pub out_proj: Vec<f32>,
    pub balancing_biases: Vec<f32>,
    /// `[experts]` of `{ gateup: [2·moe_dff, hidden], down: [hidden, moe_dff] }`.
    pub experts: Vec<ExpertW>,
}

/// Which chart a projection call reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mat {
    Embed,
    Qkvd(usize),
    O(usize),
    RouterDown(usize),
    ExpertGu(usize, usize),
    ExpertDown(usize, usize),
}

impl Mat {
    /// The container tensor this chart is stored as.
    pub fn tensor(&self) -> String {
        match self {
            Mat::Embed => "model.embed_tokens.weight".into(),
            Mat::Qkvd(l) => format!("model.layers.{l}.self_attn.qkv_proj.fused_qkvd"),
            Mat::O(l) => format!("model.layers.{l}.self_attn.o_proj.weight"),
            Mat::RouterDown(l) => format!("model.layers.{l}.mlp.gate.down_proj.weight"),
            Mat::ExpertGu(l, e) => format!("model.layers.{l}.mlp.experts.gate_up_proj.{e}"),
            Mat::ExpertDown(l, e) => format!("model.layers.{l}.mlp.experts.down_proj.{e}"),
        }
    }
    /// `(rows, width)` of the chart.
    pub fn shape(&self, c: &ZayaConfig) -> (usize, usize) {
        match self {
            Mat::Embed => (c.vocab, c.hidden),
            Mat::Qkvd(_) => (c.qkvd_rows(), c.hidden),
            Mat::O(_) => (c.hidden, c.nh * c.hd),
            Mat::RouterDown(_) => (c.router_hidden, c.hidden),
            Mat::ExpertGu(_, _) => (2 * c.moe_dff, c.hidden),
            Mat::ExpertDown(_, _) => (c.hidden, c.moe_dff),
        }
    }
}

/// The model on the host.
pub struct ZayaWeights {
    pub cfg: ZayaConfig,
    pub manifest: Manifest,
    /// `[vocab, hidden]` — the embedding AND (tied) the lm head.
    pub embed: Proj,
    pub in_scale: Vec<f32>,
    pub in_bias: Vec<f32>,
    pub layers: Vec<ZayaLayer>,
    pub final_norm: Vec<f32>,
    pub face: Face,
    map: Option<memmap2::Mmap>,
    index: HashMap<String, usize>,
    path: std::path::PathBuf,
}

/// Container tensor names — the checkpoint's own, except the fused and re-laid records, which say
/// so in `TensorRec::sources`/`layout`.
pub mod names {
    pub fn layer(l: usize, suffix: &str) -> String {
        format!("model.layers.{l}.{suffix}")
    }
    pub const EMBED: &str = "model.embed_tokens.weight";
    pub const IN_SCALE: &str = "model.input_hidden_states_scale";
    pub const IN_BIAS: &str = "model.input_hidden_states_bias";
    pub const FINAL_NORM: &str = "model.norm.weight";
    pub fn qkvd(l: usize) -> String {
        layer(l, "self_attn.qkv_proj.fused_qkvd")
    }
    pub fn o(l: usize) -> String {
        layer(l, "self_attn.o_proj.weight")
    }
    pub fn conv_dw_w(l: usize) -> String {
        layer(l, "self_attn.qkv_proj.conv_qk_depthwise.weight")
    }
    pub fn conv_dw_b(l: usize) -> String {
        layer(l, "self_attn.qkv_proj.conv_qk_depthwise.bias")
    }
    pub fn conv_g_w(l: usize) -> String {
        layer(l, "self_attn.qkv_proj.conv_qk_grouped.weight")
    }
    pub fn conv_g_b(l: usize) -> String {
        layer(l, "self_attn.qkv_proj.conv_qk_grouped.bias")
    }
    pub fn qk_temp(l: usize) -> String {
        layer(l, "self_attn.qk_norm.temp")
    }
    pub fn ln1(l: usize) -> String {
        layer(l, "input_layernorm.weight")
    }
    pub fn ln2(l: usize) -> String {
        layer(l, "post_attention_layernorm.weight")
    }
    fn rs(l: usize, which: &str, f: &str) -> String {
        layer(l, &format!("{which}.{f}"))
    }
    pub const RS_FIELDS: [&str; 4] = [
        "hidden_states_scale",
        "hidden_states_bias",
        "residual_scale",
        "residual_bias",
    ];
    pub fn rs_attn(l: usize, f: &str) -> String {
        rs(l, "post_attention_residual_scale", f)
    }
    pub fn rs_mlp(l: usize, f: &str) -> String {
        rs(l, "post_mlp_residual_scale", f)
    }
    pub fn router_down(l: usize) -> String {
        layer(l, "mlp.gate.down_proj.weight")
    }
    pub fn router_down_b(l: usize) -> String {
        layer(l, "mlp.gate.down_proj.bias")
    }
    pub fn router_states_scale(l: usize) -> String {
        layer(l, "mlp.gate.router_states_scale")
    }
    pub fn router_norm(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.norm.weight")
    }
    pub fn fc1(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.fc1.weight")
    }
    pub fn fc1_b(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.fc1.bias")
    }
    pub fn fc2(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.fc2.weight")
    }
    pub fn fc2_b(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.fc2.bias")
    }
    pub fn out_proj(l: usize) -> String {
        layer(l, "mlp.gate.router_mlp.out_proj.weight")
    }
    pub fn balancing(l: usize) -> String {
        layer(l, "mlp.gate.balancing_biases")
    }
    pub fn expert_gu(l: usize, e: usize) -> String {
        layer(l, &format!("mlp.experts.gate_up_proj.{e}"))
    }
    pub fn expert_down(l: usize, e: usize) -> String {
        layer(l, &format!("mlp.experts.down_proj.{e}"))
    }
}

/// `count` values of a 4-byte type read out of a mapped file — `u32` and `f32` are both 4
/// bytes and every tensor offset is 256-aligned, so the cast is aligned.
///
/// # Safety
/// `off + 4·count` must lie inside `bytes` — the open() length check guarantees it for every record.
unsafe fn view4<T>(bytes: &[u8], off: u64, count: usize) -> &[T] {
    let ptr = bytes.as_ptr().add(off as usize);
    std::slice::from_raw_parts(ptr.cast::<T>(), count)
}

fn residual(w: &ZayaWeights, f: impl Fn(&str) -> String) -> ResidualScale {
    ResidualScale {
        hs_scale: w.f32(&f(names::RS_FIELDS[0])).to_vec(),
        hs_bias: w.f32(&f(names::RS_FIELDS[1])).to_vec(),
        res_scale: w.f32(&f(names::RS_FIELDS[2])).to_vec(),
        res_bias: w.f32(&f(names::RS_FIELDS[3])).to_vec(),
    }
}

impl ZayaWeights {
    /// Open a container. Verifies the magic, version, format name and the manifest's own hash;
    /// builds the CPU row charts for [`Face::Cpu`]/[`Face::Both`].
    pub fn open(path: &Path, face: Face) -> Result<ZayaWeights, String> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let flen = file.metadata().map_err(|e| e.to_string())?.len();
        let mut head = [0u8; HEADER_FIXED];
        file.read_exact(&mut head)
            .map_err(|e| format!("{}: header: {e}", path.display()))?;
        if &head[0..8] != CONTAINER_MAGIC {
            return Err(format!(
                "{}: not a {FORMAT} container (magic {:?})",
                path.display(),
                &head[0..8]
            ));
        }
        let version = u32::from_le_bytes(head[8..12].try_into().unwrap());
        if version != CONTAINER_VERSION {
            return Err(format!(
                "{}: container version {version}, this build reads {CONTAINER_VERSION}",
                path.display()
            ));
        }
        let mlen = u64::from_le_bytes(head[12..20].try_into().unwrap());
        let mhash = &head[20..52];
        if mlen > 64 << 20 {
            return Err(format!(
                "{}: manifest length {mlen} is not sane",
                path.display()
            ));
        }
        let mut mbuf = vec![0u8; mlen as usize];
        file.read_exact(&mut mbuf)
            .map_err(|e| format!("{}: manifest: {e}", path.display()))?;
        if apeiron::crypto::sha256::sha256(&mbuf).as_slice() != mhash {
            return Err(format!("{}: manifest sha256 mismatch", path.display()));
        }
        let manifest: Manifest = serde_json::from_slice(&mbuf)
            .map_err(|e| format!("{}: manifest: {e}", path.display()))?;
        if manifest.format != FORMAT {
            return Err(format!(
                "{}: format {:?} is not {FORMAT:?}",
                path.display(),
                manifest.format
            ));
        }
        let data_start = (HEADER_FIXED as u64 + mlen).div_ceil(ALIGN) * ALIGN;
        if manifest.base.revision != BASE_REVISION || manifest.base.repo != BASE_REPO {
            return Err(format!(
                "{}: artifact names base {}/{} — this build serves {BASE_REPO}@{BASE_REVISION}",
                path.display(),
                manifest.base.repo,
                manifest.base.revision
            ));
        }
        if manifest.config != ZayaConfig::zaya1_8b() {
            return Err(format!(
                "{}: artifact geometry differs from the pinned ZAYA1-8B config",
                path.display()
            ));
        }
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("{}: mmap: {e}", path.display()))?;
        if (map.len() as u64) < flen {
            return Err(format!("{}: map shorter than the file", path.display()));
        }
        drop(file);
        let mut index = HashMap::with_capacity(manifest.tensors.len());
        for (i, r) in manifest.tensors.iter().enumerate() {
            if index.insert(r.name.clone(), i).is_some() {
                return Err(format!("{}: duplicate tensor {}", path.display(), r.name));
            }
            if r.off < data_start {
                return Err(format!(
                    "{}: tensor {} starts inside the header room",
                    path.display(),
                    r.name
                ));
            }
            let end = r.off + r.len;
            let end = r.dm_off.map_or(end, |d| d + r.dm_len.unwrap_or(0)).max(end);
            if end > flen {
                return Err(format!(
                    "{}: tensor {} ends at {end}, past the file ({flen})",
                    path.display(),
                    r.name
                ));
            }
        }
        let cfg = manifest.config.clone();
        let mut w = ZayaWeights {
            cfg: cfg.clone(),
            manifest,
            embed: Proj::empty(),
            in_scale: Vec::new(),
            in_bias: Vec::new(),
            layers: Vec::with_capacity(cfg.layers),
            final_norm: Vec::new(),
            face,
            map: Some(map),
            index,
            path: path.to_path_buf(),
        };
        let embed = w.proj_of("model.embed_tokens.weight", cfg.vocab, cfg.hidden);
        w.embed = embed;
        let in_scale = w.f32(names::IN_SCALE).to_vec();
        w.in_scale = in_scale;
        let in_bias = w.f32(names::IN_BIAS).to_vec();
        w.in_bias = in_bias;
        let final_norm = w.f32(names::FINAL_NORM).to_vec();
        w.final_norm = final_norm;
        for l in 0..cfg.layers {
            let conv_ch = cfg.conv_ch();
            let gw = w.f32(&names::conv_g_w(l)).to_vec();
            if gw.len() != conv_ch * 2 * 128 {
                return Err(format!(
                    "{}: grouped conv has {} weights",
                    names::conv_g_w(l),
                    gw.len()
                ));
            }
            let rss = if l == 0 {
                if w.index.contains_key(&names::router_states_scale(l)) {
                    return Err("layer 0 must not carry router_states_scale".into());
                }
                None
            } else {
                Some(w.f32(&names::router_states_scale(l)).to_vec())
            };
            let mut experts = Vec::with_capacity(cfg.experts);
            for e in 0..cfg.experts {
                let gu = w.proj_of(&names::expert_gu(l, e), 2 * cfg.moe_dff, cfg.hidden);
                let dn = w.proj_of(&names::expert_down(l, e), cfg.hidden, cfg.moe_dff);
                experts.push(ExpertW {
                    gateup: gu,
                    down: dn,
                });
            }
            let rs_attn = residual(&w, |f| names::rs_attn(l, f));
            let rs_mlp = residual(&w, |f| names::rs_mlp(l, f));
            let conv_dw = w.f32(&names::conv_dw_w(l)).to_vec();
            let conv_dw_b = w.f32(&names::conv_dw_b(l)).to_vec();
            let conv_g_b = w.f32(&names::conv_g_b(l)).to_vec();
            let qk_temp = w.f32(&names::qk_temp(l)).to_vec();
            let ln1 = w.f32(&names::ln1(l)).to_vec();
            let ln2 = w.f32(&names::ln2(l)).to_vec();
            let router_down_b = w.f32(&names::router_down_b(l)).to_vec();
            let router_norm = w.f32(&names::router_norm(l)).to_vec();
            let fc1 = w.f32(&names::fc1(l)).to_vec();
            let fc1_b = w.f32(&names::fc1_b(l)).to_vec();
            let fc2 = w.f32(&names::fc2(l)).to_vec();
            let fc2_b = w.f32(&names::fc2_b(l)).to_vec();
            let out_proj = w.f32(&names::out_proj(l)).to_vec();
            let balancing_biases = w.f32(&names::balancing(l)).to_vec();
            let qkvd = w.proj_of(&names::qkvd(l), cfg.qkvd_rows(), cfg.hidden);
            let o = w.proj_of(&names::o(l), cfg.hidden, cfg.nh * cfg.hd);
            let router_down = w.proj_of(&names::router_down(l), cfg.router_hidden, cfg.hidden);
            w.layers.push(ZayaLayer {
                qkvd,
                o,
                conv_dw,
                conv_dw_b,
                conv_g: gw,
                conv_g_b,
                qk_temp,
                ln1,
                ln2,
                rs_attn,
                rs_mlp,
                router_down,
                router_down_b,
                router_states_scale: rss,
                router_norm,
                fc1,
                fc1_b,
                fc2,
                fc2_b,
                out_proj,
                balancing_biases,
                experts,
            });
        }
        // Every shape the forward indexes is checked once, here, rather than trusted.
        w.check_shapes()?;
        if face == Face::Cpu {
            // The row charts are the whole resident face now; the mapping only pinned the tmpfs
            // pages a second time.
            w.map = None;
        }
        Ok(w)
    }

    fn check_shapes(&self) -> Result<(), String> {
        let c = &self.cfg;
        let ck = |what: &str, got: usize, want: usize| -> Result<(), String> {
            if got == want {
                Ok(())
            } else {
                Err(format!("{what}: {got} elements, expected {want}"))
            }
        };
        ck("in_scale", self.in_scale.len(), c.hidden)?;
        ck("in_bias", self.in_bias.len(), c.hidden)?;
        ck("final_norm", self.final_norm.len(), c.hidden)?;
        for (l, lw) in self.layers.iter().enumerate() {
            let tag = format!("layer {l}");
            ck(
                &format!("{tag} qkvd rows"),
                lw.qkvd.m * lw.qkvd.k,
                c.qkvd_rows() * c.hidden,
            )?;
            ck(&format!("{tag} o"), lw.o.m * lw.o.k, c.hidden * c.nh * c.hd)?;
            ck(&format!("{tag} conv_dw"), lw.conv_dw.len(), c.conv_ch() * 2)?;
            ck(&format!("{tag} conv_dw_b"), lw.conv_dw_b.len(), c.conv_ch())?;
            ck(&format!("{tag} conv_g_b"), lw.conv_g_b.len(), c.conv_ch())?;
            ck(&format!("{tag} qk_temp"), lw.qk_temp.len(), c.nkv)?;
            ck(&format!("{tag} ln1"), lw.ln1.len(), c.hidden)?;
            ck(&format!("{tag} ln2"), lw.ln2.len(), c.hidden)?;
            for r in [&lw.rs_attn, &lw.rs_mlp] {
                for v in [&r.hs_scale, &r.hs_bias, &r.res_scale, &r.res_bias] {
                    ck(&format!("{tag} residual scale"), v.len(), c.hidden)?;
                }
            }
            ck(
                &format!("{tag} router_down"),
                lw.router_down.m * lw.router_down.k,
                c.router_hidden * c.hidden,
            )?;
            ck(
                &format!("{tag} router_down_b"),
                lw.router_down_b.len(),
                c.router_hidden,
            )?;
            if let Some(s) = &lw.router_states_scale {
                ck(
                    &format!("{tag} router_states_scale"),
                    s.len(),
                    c.router_hidden,
                )?;
            }
            ck(
                &format!("{tag} router_norm"),
                lw.router_norm.len(),
                c.router_hidden,
            )?;
            ck(
                &format!("{tag} fc1"),
                lw.fc1.len(),
                c.router_hidden * c.router_hidden,
            )?;
            ck(
                &format!("{tag} fc2"),
                lw.fc2.len(),
                c.router_hidden * c.router_hidden,
            )?;
            ck(&format!("{tag} fc1_b"), lw.fc1_b.len(), c.router_hidden)?;
            ck(&format!("{tag} fc2_b"), lw.fc2_b.len(), c.router_hidden)?;
            ck(
                &format!("{tag} out_proj"),
                lw.out_proj.len(),
                c.router_classes() * c.router_hidden,
            )?;
            ck(
                &format!("{tag} balancing"),
                lw.balancing_biases.len(),
                c.router_classes(),
            )?;
            ck(&format!("{tag} experts"), lw.experts.len(), c.experts)?;
            for e in &lw.experts {
                ck(
                    &format!("{tag} gateup"),
                    e.gateup.m * e.gateup.k,
                    2 * c.moe_dff * c.hidden,
                )?;
                ck(
                    &format!("{tag} down"),
                    e.down.m * e.down.k,
                    c.hidden * c.moe_dff,
                )?;
            }
        }
        Ok(())
    }

    fn rec(&self, name: &str) -> &TensorRec {
        let i = *self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("{}: no tensor {name}", self.path.display()));
        &self.manifest.tensors[i]
    }

    /// The file's bytes, when a mapping is held ([`Face::Cpu`] drops it after building the row
    /// charts).
    pub fn bytes(&self) -> Option<&[u8]> {
        self.map.as_deref()
    }

    /// `(words, dm, m, k)` of a chart straight off the mapping.
    pub fn q4(&self, name: &str) -> (&[u32], &[u32], usize, usize) {
        let r = self.rec(name);
        assert_eq!(r.kind, "q4", "{name} is {}", r.kind);
        let bytes = self
            .map
            .as_deref()
            .unwrap_or_else(|| panic!("{name}: this load holds no mapping (CPU face only)"));
        let (m, k) = (r.shape[0], r.shape[1]);
        unsafe {
            (
                view4::<u32>(bytes, r.off, r.len as usize / 4),
                view4::<u32>(
                    bytes,
                    r.dm_off.expect("q4 dm"),
                    r.dm_len.unwrap() as usize / 4,
                ),
                m,
                k,
            )
        }
    }

    /// An f32 tensor off the mapping.
    pub fn f32(&self, name: &str) -> &[f32] {
        let r = self.rec(name);
        assert_eq!(r.kind, "f32", "{name} is {}", r.kind);
        let bytes = self
            .map
            .as_deref()
            .unwrap_or_else(|| panic!("{name}: this load holds no mapping"));
        unsafe { view4::<f32>(bytes, r.off, r.len as usize / 4) }
    }

    /// The `Proj` for a chart name: CPU row charts when the face asks for them, otherwise an
    /// empty `Proj` that still knows its `(m, k)`.
    fn proj_of(&self, name: &str, m: usize, k: usize) -> Proj {
        let r = self.rec(name);
        if r.shape != [m, k] {
            panic!("{name}: stored {:?}, expected [{m}, {k}]", r.shape);
        }
        if self.face == Face::Device {
            let mut p = Proj::empty();
            p.m = m;
            p.k = k;
            return p;
        }
        let (words, dm, _, _) = self.q4(name);
        chart::cpu_face(words, dm, m, k)
    }

    /// The chart of a projection: `(words, dm, m, k)`.
    pub fn chart(&self, mat: Mat) -> (&[u32], &[u32], usize, usize) {
        self.q4(&mat.tensor())
    }

    /// The `Proj` a projection serves on (CPU face).
    pub fn proj(&self, mat: Mat) -> &Proj {
        match mat {
            Mat::Embed => &self.embed,
            Mat::Qkvd(l) => &self.layers[l].qkvd,
            Mat::O(l) => &self.layers[l].o,
            Mat::RouterDown(l) => &self.layers[l].router_down,
            Mat::ExpertGu(l, e) => &self.layers[l].experts[e].gateup,
            Mat::ExpertDown(l, e) => &self.layers[l].experts[e].down,
        }
    }

    /// Dequantize embedding row `tok` — the tied lm head's row — from whichever face this load
    /// holds: the CPU row chart, or the file's chart through the mapping.
    pub fn embed_row(&self, tok: usize, out: &mut [f32]) {
        if !self.embed.rowq.is_empty() {
            chart::dequant_row_cpu(&self.embed, tok, out);
        } else {
            let (words, dm, m, k) = self.q4(names::EMBED);
            chart::dequant_row(words, dm, m, k, tok, out);
        }
    }

    /// `(q4 params, f32 params, q4 bytes, f32 bytes)` as recorded.
    pub fn totals(&self) -> Totals {
        self.manifest.totals.clone()
    }

    /// Bytes of CPU row charts this load holds.
    pub fn cpu_face_bytes(&self) -> usize {
        let mut b = self.embed.served_bytes();
        for l in &self.layers {
            b += l.qkvd.served_bytes() + l.o.served_bytes() + l.router_down.served_bytes();
            for e in &l.experts {
                b += e.gateup.served_bytes() + e.down.served_bytes();
            }
        }
        b
    }
}
