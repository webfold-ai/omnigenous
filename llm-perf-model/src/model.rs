// SPDX-License-Identifier: Apache-2.0
//
// The application half of Calculon's `Llm.Application` (calculon/llm/llm.py, github.com/calculon-ai/calculon commit
// caa4b11f8fe1fee3ba57adaacb7590d7deabd053, Copyright 2022 Michael Isaev, Nic McDonald, Apache-2.0), Rust port, modified.
// Modifications (new work, report rows 15, 17, 19, 20): vocabulary, grouped-query attention, SwiGLU, RMSNorm, tied
// embeddings, biases and learned positions are fields; the parameter count is exact for the architecture instead of
// upstream's hard-coded 51200 vocabulary.
//
//! `ModelSpec`: the transformer being trained. Reads the 13 upstream model JSONs, a `LlamaConfig`-shaped struct, and
//! HuggingFace `config.json` (llama and gpt2 families).

use crate::json::{self, Res};
use cost_estimate::wire::TermExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mlp {
    /// Two matrices (h->ffn, ffn->h) and a GeLU: Calculon's only MLP.
    Gelu,
    /// Three matrices (gate, up, down) and silu(gate)*up: the Llama family (new work).
    SwiGlu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    LayerNorm,
    RmsNorm,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    pub name: String,
    pub hidden: u64,
    pub ffn: u64,
    pub layers: u64,
    pub heads: u64,
    /// Key/value heads: `heads` is multi-head, 1 is multi-query, in between is grouped-query.
    pub kv_heads: u64,
    /// Calculon's `attn_size`.
    pub head_dim: u64,
    /// 0 means "no embedding, LM head or loss terms", which is exactly what Calculon models.
    pub vocab: u64,
    pub seq: u64,
    pub mlp: Mlp,
    pub norm: Norm,
    pub tied_emb: bool,
    /// Linear-layer biases (GPT-2 yes, Llama no). Counted in parameters; their compute is negligible and not modelled,
    /// as in Calculon.
    pub bias: bool,
    /// Learned absolute position table of `seq` rows (GPT-2 yes, RoPE models no).
    pub learned_pos: bool,
    /// Dropout layers (activation-mask memory and element-wise work). Calculon always has them; Llama has none.
    pub dropout: bool,
}

/// The fields of `shared/modeling`'s `LlamaConfig` that matter for cost, so callers can map without a dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaShape {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub vocab_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: Option<u64>,
    pub max_position_embeddings: u64,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    /// `head_dim` when the config states one (Llama 3.2 does); otherwise hidden / heads.
    pub head_dim: Option<u64>,
}

impl ModelSpec {
    pub fn validate(&self) -> Res<()> {
        let nz = [
            ("hidden", self.hidden),
            ("ffn", self.ffn),
            ("layers", self.layers),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("seq", self.seq),
        ];
        for (n, v) in nz {
            if v == 0 {
                return Err(format!("model {}: {n} must be positive", self.name));
            }
        }
        if self.heads % self.kv_heads != 0 {
            return Err(format!("model {}: heads {} must be a multiple of kv_heads {}", self.name, self.heads, self.kv_heads));
        }
        Ok(())
    }

    /// Upstream application JSON: `hidden, feedforward, seq_size, attn_heads, attn_size, num_blocks`, exactly.
    pub fn from_calculon_json(text: &str, name: &str) -> Res<ModelSpec> {
        let t = json::parse(text, "application")?;
        json::exact_keys(&t, &["hidden", "feedforward", "seq_size", "attn_heads", "attn_size", "num_blocks"], "application")?;
        let heads = json::uint(&t, "attn_heads", "application")?;
        let m = ModelSpec {
            name: name.to_string(),
            hidden: json::uint(&t, "hidden", "application")?,
            ffn: json::uint(&t, "feedforward", "application")?,
            layers: json::uint(&t, "num_blocks", "application")?,
            heads,
            kv_heads: heads,
            head_dim: json::uint(&t, "attn_size", "application")?,
            vocab: 0,
            seq: json::uint(&t, "seq_size", "application")?,
            mlp: Mlp::Gelu,
            norm: Norm::LayerNorm,
            tied_emb: false,
            bias: true,
            learned_pos: true,
            dropout: true,
        };
        m.validate()?;
        Ok(m)
    }

    pub fn from_llama(name: &str, c: &LlamaShape, seq: u64) -> Res<ModelSpec> {
        if c.num_attention_heads == 0 {
            return Err("llama shape: num_attention_heads is 0".into());
        }
        let m = ModelSpec {
            name: name.to_string(),
            hidden: c.hidden_size,
            ffn: c.intermediate_size,
            layers: c.num_hidden_layers,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads.unwrap_or(c.num_attention_heads),
            head_dim: c.head_dim.unwrap_or(c.hidden_size / c.num_attention_heads),
            vocab: c.vocab_size,
            seq: if seq == 0 { c.max_position_embeddings } else { seq },
            mlp: Mlp::SwiGlu,
            norm: Norm::RmsNorm,
            tied_emb: c.tie_word_embeddings,
            bias: c.attention_bias,
            learned_pos: false,
            dropout: false,
        };
        m.validate()?;
        Ok(m)
    }

    /// HuggingFace `config.json` for `model_type` llama (and the Llama-shaped families) or gpt2.
    pub fn from_hf_config(text: &str, name: &str, seq: u64) -> Res<ModelSpec> {
        let t = json::parse(text, "hf config")?;
        let kind = json::text(&t, "model_type", "hf config")?;
        match kind {
            "llama" => {
                let opt = |k: &str| t.get(k).and_then(|v| v.as_u64());
                let shape = LlamaShape {
                    hidden_size: json::uint(&t, "hidden_size", "hf config")?,
                    intermediate_size: json::uint(&t, "intermediate_size", "hf config")?,
                    vocab_size: json::uint(&t, "vocab_size", "hf config")?,
                    num_hidden_layers: json::uint(&t, "num_hidden_layers", "hf config")?,
                    num_attention_heads: json::uint(&t, "num_attention_heads", "hf config")?,
                    num_key_value_heads: opt("num_key_value_heads"),
                    max_position_embeddings: json::uint(&t, "max_position_embeddings", "hf config")?,
                    tie_word_embeddings: t.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false),
                    attention_bias: t.get("attention_bias").and_then(|v| v.as_bool()).unwrap_or(false),
                    head_dim: opt("head_dim"),
                };
                ModelSpec::from_llama(name, &shape, seq)
            }
            "gpt2" => {
                let h = json::uint(&t, "n_embd", "hf config")?;
                let heads = json::uint(&t, "n_head", "hf config")?;
                let m = ModelSpec {
                    name: name.to_string(),
                    hidden: h,
                    ffn: 4 * h,
                    layers: json::uint(&t, "n_layer", "hf config")?,
                    heads,
                    kv_heads: heads,
                    head_dim: h / heads.max(1),
                    vocab: json::uint(&t, "vocab_size", "hf config")?,
                    seq: if seq == 0 { json::uint(&t, "n_positions", "hf config")? } else { seq },
                    mlp: Mlp::Gelu,
                    norm: Norm::LayerNorm,
                    tied_emb: true,
                    bias: true,
                    learned_pos: true,
                    dropout: true,
                };
                m.validate()?;
                Ok(m)
            }
            other => Err(format!("hf config: model_type '{other}' is not supported (llama, gpt2)")),
        }
    }

    fn norm_params(&self) -> u64 {
        match self.norm {
            Norm::LayerNorm => 2 * self.hidden,
            Norm::RmsNorm => self.hidden,
        }
    }

    pub fn q_dim(&self) -> u64 {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> u64 {
        self.kv_heads * self.head_dim
    }

    /// Parameters of one transformer block: attention (q, k, v, o), MLP, two norms, biases if any.
    pub fn block_params(&self) -> u64 {
        let h = self.hidden;
        let attn = h * self.q_dim() + 2 * h * self.kv_dim() + self.q_dim() * h;
        let (mlp, mlp_bias) = match self.mlp {
            Mlp::Gelu => (2 * h * self.ffn, self.ffn + h),
            Mlp::SwiGlu => (3 * h * self.ffn, 2 * self.ffn + h),
        };
        let bias = if self.bias { self.q_dim() + 2 * self.kv_dim() + h + mlp_bias } else { 0 };
        attn + mlp + bias + 2 * self.norm_params()
    }

    /// Token (and, if learned, position) embedding table.
    pub fn embedding_params(&self) -> u64 {
        self.vocab * self.hidden + if self.learned_pos { self.seq * self.hidden } else { 0 }
    }

    /// Output projection, absent when tied to the embedding.
    pub fn head_params(&self) -> u64 {
        if self.tied_emb {
            0
        } else {
            self.vocab * self.hidden
        }
    }

    /// Everything: blocks, embeddings, head, final norm. Exact for the architecture (checked against HF headers).
    pub fn num_parameters(&self) -> u64 {
        self.layers * self.block_params()
            + self.embedding_params()
            + self.head_params()
            + if self.vocab > 0 { self.norm_params() } else { 0 }
    }

    /// Calculon's own `Application.num_parameters` (Narayanan et al. SC'21 Eq. 2, hard-coded 51200 vocabulary).
    pub fn num_parameters_calculon(&self) -> u64 {
        let (h, f, a, s) = (self.hidden, self.ffn, self.heads * self.head_dim, self.seq);
        let mut p = 2 * h * f + 4 * h * a + h + f + 3 * a + h + 2 * 2 * h;
        p *= self.layers;
        p + (51200 + s) * h
    }

    /// FLOPs of one training token by the standard closed form: 6 * (non-embedding matmul parameters) plus the attention
    /// score terms 12 * layers * seq * q_dim (fw+bw of QK^T and PV, full non-causal s^2 as Calculon counts it), plus the
    /// LM head 6 * vocab * hidden. Used by the closed-form tests, not by the model itself.
    pub fn flops_per_token_closed_form(&self) -> f64 {
        let h = self.hidden as f64;
        let attn_w = h * self.q_dim() as f64 * 2.0 + h * self.kv_dim() as f64 * 2.0;
        let mlp_w = match self.mlp {
            Mlp::Gelu => 2.0,
            Mlp::SwiGlu => 3.0,
        } * h
            * self.ffn as f64;
        let per_layer = 6.0 * (attn_w + mlp_w) + 12.0 * self.seq as f64 * self.q_dim() as f64;
        self.layers as f64 * per_layer + 6.0 * self.vocab as f64 * h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_json_must_have_exactly_the_six_keys() {
        let ok = r#"{"hidden":768,"feedforward":3072,"seq_size":2048,"attn_heads":16,"attn_size":48,"num_blocks":12}"#;
        let m = ModelSpec::from_calculon_json(ok, "megatron-126M").unwrap();
        assert_eq!((m.kv_heads, m.vocab), (16, 0));
        assert!(ModelSpec::from_calculon_json(&ok.replace("12}", "12,\"vocab\":5}"), "x").is_err());
        assert!(ModelSpec::from_calculon_json(&ok.replace("\"hidden\":768,", ""), "x").is_err());
    }

    #[test]
    fn calculon_parameter_formula_is_reproduced() {
        // Megatron 1T is nominally 1T; upstream's formula (vocab 51200) gives about 1.008e12. Computed by hand below.
        let m = ModelSpec::from_calculon_json(include_str!("../upstream/models/megatron-1T.json"), "1T").unwrap();
        let (h, f, a) = (25600u64, 102400u64, 160u64 * 160);
        let per = 2 * h * f + 4 * h * a + h + f + 3 * a + h + 4 * h;
        assert_eq!(m.num_parameters_calculon(), per * 128 + (51200 + 2048) * h);
        assert!((m.num_parameters_calculon() as f64 / 1e12 - 1.008).abs() < 0.002);
    }

    #[test]
    fn gqa_must_divide_heads() {
        let mut m = ModelSpec::from_calculon_json(include_str!("../upstream/models/megatron-5B.json"), "5B").unwrap();
        m.kv_heads = 5;
        assert!(m.validate().is_err());
    }
}
