//! The checkpoint as the device path reads it: the PrismML GGUF opened once, the fold's contract,
//! the geometry, the small float tensors (norms, the GDN's conv/decay/norm vectors) and the
//! embedding's raw PQ2_0 bytes — everything EXCEPT the big projections, which [`super::chart`]
//! lays out for the gemv straight off the file's bytes and [`super::gpu`] uploads. No de-rotated
//! weight is materialized anywhere on this path.

use crate::serve::gguf::{Gguf, GGML_TYPE_F32, GGML_TYPE_PQ2_0};
use crate::serve::HadamardFold;

/// The gated delta net's shape, read off the `ssm.*` keys (the loader's own defaults).
#[derive(Clone, Copy, Debug)]
pub struct DnShape {
    pub head_dim: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_conv: usize,
    /// `prism.hadamard.gdn_v_grouped`: the `ssm_out` fold lives in the grouped value-head order
    pub gdn_v_grouped: bool,
}

impl DnShape {
    pub fn key_dim(&self) -> usize {
        self.head_dim * self.n_k_heads
    }
    pub fn value_dim(&self) -> usize {
        self.head_dim * self.n_v_heads
    }
    pub fn conv_dim(&self) -> usize {
        self.key_dim() * 2 + self.value_dim()
    }
    pub fn conv_len(&self) -> usize {
        self.conv_dim() * self.d_conv.saturating_sub(1)
    }
    pub fn state_len(&self) -> usize {
        self.value_dim() * self.head_dim
    }
    /// The grouped-GDN gather `(head_dim, n_k_heads, rep)` for `ssm_out`, under `gdn_v_grouped`.
    pub fn grouped(&self) -> Option<(usize, usize, usize)> {
        (self.n_v_heads.is_multiple_of(self.n_k_heads) && self.gdn_v_grouped).then(|| {
            (
                self.head_dim,
                self.n_k_heads,
                self.n_v_heads / self.n_k_heads,
            )
        })
    }
}

/// One trunk block's kind and its float tensors.
pub struct Layer {
    pub gdn: bool,
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    /// attention blocks: the per-head QK norms
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// GDN blocks: the conv taps (channel-major), the dt bias, `-exp(A_log)` as stored, the
    /// gated readout's norm gain
    pub conv1d: Option<Vec<f32>>,
    pub dt_bias: Option<Vec<f32>>,
    pub a: Option<Vec<f32>>,
    pub gdn_norm: Option<Vec<f32>>,
    /// GDN blocks: the beta and alpha projections, F32 in the file (not folded, not ternary)
    pub beta: Option<Vec<f32>>,
    pub alpha: Option<Vec<f32>>,
}

pub struct AsStoredModel {
    pub path: String,
    pub hidden: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub dff: usize,
    pub layers: Vec<Layer>,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
    pub rope_dims: usize,
    pub dn: Option<DnShape>,
    pub out_norm: Vec<f32>,
    /// `token_embd.weight` as stored: PQ2_0, `vocab` rows of `hidden/128` blocks — latent rows the
    /// fold's inverse is applied to after the lookup, one row per token
    pub embed_raw: Vec<u8>,
    pub embed_blocks: usize,
    pub fold: HadamardFold,
    pub eos: u32,
}

impl AsStoredModel {
    /// Open and read everything but the projections. Refused by name: an unrotated GGUF (this path
    /// is the rotated one), a manifest the fold refuses, a projection of a type other than PQ2_0.
    pub fn load(path: &str) -> Result<AsStoredModel, String> {
        let g = Gguf::open(path)?;
        let a = g.arch().to_string();
        if a != "qwen35" && a != "qwen35moe" {
            return Err(format!("{path}: architecture {a} is not qwen35"));
        }
        let mi = |k: &str| g.meta_i64(&format!("{a}.{k}"));
        let fold = HadamardFold::from_gguf(&g)?
            .ok_or_else(|| format!("{path}: carries no prism.hadamard.* — the as-stored path serves the rotated format only; the plain qwen35 loader is for this file"))?;
        let hidden = mi("embedding_length").ok_or("embedding_length")? as usize;
        let nh = mi("attention.head_count").ok_or("attention.head_count")? as usize;
        let nkv = mi("attention.head_count_kv").ok_or("attention.head_count_kv")? as usize;
        let hd = mi("attention.key_length").unwrap_or((hidden / nh) as i64) as usize;
        let dff = mi("feed_forward_length").ok_or("feed_forward_length")? as usize;
        let eps = g
            .meta_f64(&format!("{a}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let theta = g.meta_f64(&format!("{a}.rope.freq_base")).unwrap_or(1e7) as f32;
        let rope_dims = mi("rope.dimension_count").unwrap_or(hd as i64) as usize;
        let blocks = mi("block_count").ok_or("block_count")? as usize;
        let nextn = mi("nextn_predict_layers").unwrap_or(0) as usize;
        let n = blocks - nextn;
        let dn = DnShape {
            head_dim: mi("ssm.state_size").unwrap_or(128) as usize,
            n_k_heads: mi("ssm.group_count").unwrap_or(16) as usize,
            n_v_heads: mi("ssm.time_step_rank").unwrap_or(16) as usize,
            d_conv: mi("ssm.conv_kernel").unwrap_or(4) as usize,
            gdn_v_grouped: g
                .meta("prism.hadamard.gdn_v_grouped")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                != 0,
        };
        let f32t = |name: &str| -> Result<Vec<f32>, String> {
            let t = g
                .tensor(name)
                .ok_or_else(|| format!("{name}: no such tensor"))?;
            if t.ggml_type != GGML_TYPE_F32 {
                return Err(format!("{name}: ggml type {} is not F32", t.ggml_type));
            }
            g.dequant(name)
        };
        let pq = |name: &str| -> Result<(usize, usize), String> {
            let t = g
                .tensor(name)
                .ok_or_else(|| format!("{name}: no such tensor"))?;
            if t.ggml_type != GGML_TYPE_PQ2_0 {
                return Err(format!("{name}: ggml type {} is not PQ2_0", t.ggml_type));
            }
            Ok((t.dims[0] as usize, t.dims[1] as usize))
        };
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let p = format!("blk.{i}.");
            let gdn = g.tensor(&format!("{p}ssm_out.weight")).is_some();
            let ln1 = f32t(&format!("{p}attn_norm.weight"))?;
            let ln2 = f32t(&format!("{p}post_attention_norm.weight"))?;
            for w in ["ffn_gate", "ffn_up", "ffn_down"] {
                pq(&format!("{p}{w}.weight"))?;
            }
            let layer = if gdn {
                for w in ["attn_qkv", "attn_gate", "ssm_out"] {
                    pq(&format!("{p}{w}.weight"))?;
                }
                Layer {
                    gdn,
                    ln1,
                    ln2,
                    q_norm: None,
                    k_norm: None,
                    conv1d: Some(f32t(&format!("{p}ssm_conv1d.weight"))?),
                    dt_bias: Some(f32t(&format!("{p}ssm_dt.bias"))?),
                    a: Some(f32t(&format!("{p}ssm_a"))?),
                    gdn_norm: Some(f32t(&format!("{p}ssm_norm.weight"))?),
                    beta: Some(f32t(&format!("{p}ssm_beta.weight"))?),
                    alpha: Some(f32t(&format!("{p}ssm_alpha.weight"))?),
                }
            } else {
                for w in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                    pq(&format!("{p}{w}.weight"))?;
                }
                Layer {
                    gdn,
                    ln1,
                    ln2,
                    q_norm: Some(f32t(&format!("{p}attn_q_norm.weight"))?),
                    k_norm: Some(f32t(&format!("{p}attn_k_norm.weight"))?),
                    conv1d: None,
                    dt_bias: None,
                    a: None,
                    gdn_norm: None,
                    beta: None,
                    alpha: None,
                }
            };
            layers.push(layer);
        }
        let (eh, ev) = pq("token_embd.weight")?;
        if eh != hidden {
            return Err(format!(
                "token_embd.weight: width {eh} is not the hidden width {hidden}"
            ));
        }
        let out_norm = f32t("output_norm.weight")?;
        let (oh, ov) = pq("output.weight")?;
        if oh != hidden || ov != ev {
            return Err(format!(
                "output.weight is {ov}×{oh}; the embedding is {ev}×{eh}"
            ));
        }
        let et = g.tensor("token_embd.weight").expect("checked");
        let embed_raw = g.tensor_bytes(et)?;
        let eos = g.meta_i64("tokenizer.ggml.eos_token_id").unwrap_or(0) as u32;
        Ok(AsStoredModel {
            path: path.to_string(),
            hidden,
            nh,
            nkv,
            hd,
            dff,
            layers,
            vocab: ev,
            eps,
            theta,
            rope_dims,
            dn: Some(dn),
            out_norm,
            embed_raw,
            embed_blocks: eh / 128,
            fold,
            eos,
        })
    }

    /// The looked-up row in the model's space: the token's LATENT activation as the file stores
    /// it (`token_embd.weight`, PQ2_0, in the rotated basis — the lookup is the one place a
    /// vector is read straight off the blocks, as the reference's own graph does), then the
    /// fold's inverse applied to that row — `e = s ⊙ (H·e')` — as the SIGNED FOLD over the
    /// transform's rows ([`HadamardFold::inverse_lookup_stored`]): no `(q−1)·d` is formed, the
    /// block scale multiplies a signed sum of transformed activations (Orca item 523).
    pub fn embed_row(&self, token: usize, out: &mut [f32]) -> Result<(), String> {
        let kb = self.embed_blocks;
        if token >= self.vocab || out.len() != self.hidden {
            return Err(format!(
                "token {token} out of range or output of width {} for hidden {}",
                out.len(),
                self.hidden
            ));
        }
        let rb = kb * crate::serve::gguf::PQ2_0_BLOCK_BYTES;
        let row = &self.embed_raw[token * rb..(token + 1) * rb];
        self.fold
            .inverse_lookup_stored("token_embd.weight", self.hidden, row, out)
    }
}
