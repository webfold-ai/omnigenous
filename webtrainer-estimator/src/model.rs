//! Architecture presets and parameter counts.
//!
//! Method: Zhang et al., arXiv:2509.22832, Table IV (presets), Table III and Eq. 3-6 (partition and parameter counts).
//! Formula/logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT), `Estimator/mml_3d_prediction.py`
//! (`get_encoder_parameters`, `get_embedding_parameters`, `pp_partitions`). Rust port, modified.
//!
//! Upstream models a GPT-NeoX-style block only: multi-head attention, a 4d GELU MLP, two norms per layer. The paper's
//! "LLaMA-13B" and "Llemma-7B" are that block at those widths and depths (see the research report, 2.6); so are the presets here.

use crate::Res;

/// Hidden-size and depth description of one transformer language model.
#[derive(Clone, Debug, PartialEq)]
pub struct Arch {
    pub name: String,
    /// Number of encoder layers (paper "#Encoders").
    pub layers: u64,
    /// d.
    pub hidden: u64,
    /// h.
    pub heads: u64,
    /// l, the sequence length.
    pub seq: u64,
    /// Vocabulary size before padding to a multiple of 128 x mp (paper Eq. 1-2). Upstream hard-codes 50257; here it is an input.
    pub vocab: u64,
    /// Tensor-parallel all-reduces per encoder forward / backward (paper Table IV).
    pub fwd_syncs: u32,
    pub bwd_syncs: u32,
    pub flash_attention: bool,
    pub fused_softmax: bool,
    pub rms_norm: bool,
}

pub const NEOX_VOCAB: u64 = 50257;

impl Arch {
    /// Paper Table IV, GPT-20B column.
    pub fn gpt_20b() -> Arch {
        Arch {
            name: "gpt-20b".into(),
            layers: 44,
            hidden: 6144,
            heads: 64,
            seq: 2048,
            vocab: NEOX_VOCAB,
            fwd_syncs: 1,
            bwd_syncs: 2,
            flash_attention: false,
            fused_softmax: true,
            rms_norm: false,
        }
    }

    /// Paper Table IV, LLaMA-13B column (GPT-NeoX block at LLaMA-13B width: 4d GELU MLP, not 13824).
    pub fn llama_13b() -> Arch {
        Arch {
            name: "llama-13b".into(),
            layers: 40,
            hidden: 5120,
            heads: 40,
            seq: 2048,
            vocab: NEOX_VOCAB,
            fwd_syncs: 2,
            bwd_syncs: 2,
            flash_attention: false,
            fused_softmax: true,
            rms_norm: true,
        }
    }

    /// Paper Table IV, Llemma-7B column.
    pub fn llemma_7b() -> Arch {
        Arch {
            name: "llemma-7b".into(),
            layers: 32,
            hidden: 4096,
            heads: 32,
            seq: 4096,
            vocab: NEOX_VOCAB,
            fwd_syncs: 2,
            bwd_syncs: 2,
            flash_attention: true,
            fused_softmax: false,
            rms_norm: true,
        }
    }

    pub fn preset(name: &str) -> Res<Arch> {
        match name {
            "gpt-20b" => Ok(Arch::gpt_20b()),
            "llama-13b" => Ok(Arch::llama_13b()),
            "llemma-7b" => Ok(Arch::llemma_7b()),
            other => Err(format!("architecture preset '{other}' is not known (gpt-20b, llama-13b, llemma-7b)")),
        }
    }

    pub fn preset_names() -> [&'static str; 3] {
        ["gpt-20b", "llama-13b", "llemma-7b"]
    }

    pub fn validate(&self) -> Res<()> {
        if self.layers == 0 || self.hidden == 0 || self.heads == 0 || self.seq == 0 || self.vocab == 0 {
            return Err(format!("arch {}: layers, hidden, heads, seq and vocab must all be > 0", self.name));
        }
        if self.hidden % self.heads != 0 {
            return Err(format!("arch {}: hidden {} is not divisible by heads {}", self.name, self.hidden, self.heads));
        }
        Ok(())
    }

    /// Name of the norm operator in the sampled operator set.
    pub fn norm_op(&self) -> &'static str {
        if self.rms_norm {
            "RMSlayernorm"
        } else {
            "layernorm"
        }
    }

    /// Operators of one encoder layer, in order (upstream `encoder_function_list`).
    /// The flash-attention list is the one in upstream's shipped `llemma_7b_4_2_2_*.yml`. The two non-flash lists are
    /// UNVERIFIED: upstream ships no config for them; they follow the sampled operator set (baddbmm, softmax, bmm).
    pub fn encoder_ops(&self) -> Vec<&'static str> {
        let n = self.norm_op();
        let attn: Vec<&'static str> = if self.flash_attention {
            vec!["flash_atten"]
        } else if self.fused_softmax {
            vec!["baddbmm", "ScaledUpperTriangMaskedSoftmax", "bmm"]
        } else {
            vec!["baddbmm", "fillmask", "softmax", "bmm"]
        };
        let mut v = vec![n, "linear1", "RoPE"];
        v.extend(attn);
        v.extend(["linear2", n, "res_add", "linear3", "gelu", "linear4", "res_add"]);
        v
    }

    /// Operators outside the encoder stack (upstream `function_list` minus the encoder ones): embedding and the tail.
    pub fn outer_ops(&self) -> Vec<&'static str> {
        vec!["embedding", "linear_final", "parallel_cross_entropy_128", self.norm_op()]
    }

    /// Padded vocabulary shard: `ceil(v / (128 mp)) * 128` (paper Eq. 1-2).
    pub fn vocab_shard(&self, mp: u64) -> u64 {
        self.vocab.div_ceil(128 * mp) * 128
    }

    /// Paper Eq. 6, with upstream's per-term integer division: `4d + 8d(d+1)/mp + d(4d+1)/mp`, computed as
    /// `2*(2d) + 3d(d+1)//mp + d(d+1)//mp + 4d(d+1)//mp + d(4d+1)//mp` exactly as `get_encoder_parameters` does.
    pub fn encoder_params(&self, mp: u64) -> u64 {
        let d = self.hidden;
        let ln = 2 * d;
        2 * ln + 3 * d * (d + 1) / mp + d * (d + 1) / mp + 4 * d * (d + 1) / mp + d * (4 * d + 1) / mp
    }

    /// Embedding shard parameters, `vocab_shard x d` (Table III).
    pub fn embedding_params(&self, mp: u64) -> u64 {
        self.vocab_shard(mp) * self.hidden
    }

    /// Final linear shard, same size as the embedding (Table III; the head is not tied in upstream).
    pub fn final_linear_params(&self, mp: u64) -> u64 {
        self.vocab_shard(mp) * self.hidden
    }

    /// Final norm parameters, `2d` (Table III "2d").
    pub fn final_norm_params(&self) -> u64 {
        2 * self.hidden
    }

    /// Whole-model parameters with no sharding (used for FLOPs and memory).
    pub fn total_params(&self) -> u64 {
        self.layers * self.encoder_params(1) + self.embedding_params(1) + self.final_linear_params(1) + self.final_norm_params()
    }
}

/// How many encoder layers each pipeline stage holds, and how the stage is built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageLayout {
    /// Encoder layers per stage, head first. Length is `pp`.
    pub layers: Vec<u64>,
}

/// Upstream `pp_partitions` verbatim: `[ceil((E+5)/pp)-2, floor((E+5)/pp), floor((E+5)/pp)-3]` for (head, middle, tail).
/// The two blocks before the encoders and three after them are why the +5 and the -2/-3 are there (paper Eq. 3-5).
/// It does not always sum to `E` (for example E=40, pp=8) and is meaningless for pp < 3, see [`balanced_partition`].
pub fn upstream_partition(encoders: u64, pp: u64) -> [i64; 3] {
    let layers = (encoders + 5) as i64;
    let pp = pp as i64;
    [(layers + pp - 1).div_euclid(pp) - 2, layers.div_euclid(pp), layers.div_euclid(pp) - 3]
}

/// Layout used by default: upstream's formula when it conserves layers (pp >= 3 and the sum is E), otherwise a
/// balanced split of the same cost model (head costs `layers+2`, tail `layers+3`, middle `layers`) that always sums
/// to E and handles pp = 1 and pp = 2 (upstream's formula breaks there: defect (b) in the research report).
pub fn stage_layout(encoders: u64, pp: u64) -> Res<StageLayout> {
    if pp == 0 || encoders == 0 {
        return Err("stage_layout: pp and encoders must be > 0".into());
    }
    if pp == 1 {
        return Ok(StageLayout { layers: vec![encoders] });
    }
    if pp >= 3 {
        let [h, m, t] = upstream_partition(encoders, pp);
        if h >= 0 && m >= 0 && t >= 0 && (h + t + m * (pp as i64 - 2)) as u64 == encoders {
            let mut v = vec![h as u64];
            v.extend(std::iter::repeat_n(m as u64, pp as usize - 2));
            v.push(t as u64);
            return Ok(StageLayout { layers: v });
        }
    }
    balanced_partition(encoders, pp)
}

/// Conserving split: `pp` stages, head carries 2 extra cost units and tail 3, minimise the maximum stage cost.
pub fn balanced_partition(encoders: u64, pp: u64) -> Res<StageLayout> {
    if pp == 0 {
        return Err("balanced_partition: pp must be > 0".into());
    }
    let n = pp as usize;
    let extra = |i: usize| -> u64 {
        if n == 1 {
            5
        } else if i == 0 {
            2
        } else if i == n - 1 {
            3
        } else {
            0
        }
    };
    // Smallest cost cap T such that stage capacities (T - extra, floored at 0) hold all layers.
    let mut cap = 0u64;
    loop {
        let total: u64 = (0..n).map(|i| cap.saturating_sub(extra(i))).sum();
        if total >= encoders {
            break;
        }
        cap += 1;
    }
    let mut layers: Vec<u64> = (0..n).map(|i| cap.saturating_sub(extra(i))).collect();
    let mut excess: u64 = layers.iter().sum::<u64>() - encoders;
    while excess > 0 {
        // Remove from the currently most expensive stage (ties: the later one, which is cheaper to drain at the tail).
        let i =
            (0..n).filter(|&i| layers[i] > 0).max_by_key(|&i| (layers[i] + extra(i), i)).ok_or("balanced_partition: no stage to drain")?;
        layers[i] -= 1;
        excess -= 1;
    }
    Ok(StageLayout { layers })
}

/// Parameters held by each stage, per tensor-parallel shard (paper Table III). Head holds the embedding; tail holds
/// the final norm and the final linear; pp == 1 holds all of them.
pub fn stage_params(a: &Arch, layout: &StageLayout, mp: u64) -> Vec<u64> {
    let enc = a.encoder_params(mp);
    let n = layout.layers.len();
    layout
        .layers
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let mut p = l * enc;
            if i == 0 {
                p += a.embedding_params(mp);
            }
            if i == n - 1 {
                p += a.final_norm_params() + a.final_linear_params(mp);
            }
            p
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llemma_stage_partition_and_params_match_the_shipped_results_csv() {
        // Provenance: tests/fixtures/dte/results/llemma_7b_4_2_2_P.csv rows `dp_allreduce` / `dp_allgather` /
        // `optimizer` carry the per-stage parameter counts upstream computed: 908869632, 906283008, 707481600.
        let a = Arch::llemma_7b();
        assert_eq!(upstream_partition(32, 4), [8, 9, 6]);
        let lay = stage_layout(32, 4).unwrap();
        assert_eq!(lay.layers, vec![8, 9, 9, 6]);
        let p = stage_params(&a, &lay, 2);
        assert_eq!(p[0], 908_869_632);
        assert_eq!(p[1], 906_283_008);
        assert_eq!(p[3], 707_481_600);
        // Table III: tail = layers*enc + 2d + v*d/mp (the upstream CSV's tail count includes the 2d norm and the final linear).
        assert_eq!(a.vocab_shard(2), 25216);
    }

    #[test]
    fn encoder_params_matches_eq6() {
        // Eq. 6: 4d + 8d(d+1)/mp + d(4d+1)/mp at d=4096, mp=2 (all divisions exact here).
        let a = Arch::llemma_7b();
        let d = 4096u64;
        assert_eq!(a.encoder_params(2), 4 * d + 8 * d * (d + 1) / 2 + d * (4 * d + 1) / 2);
    }

    #[test]
    fn partition_always_conserves_layers_and_fixes_pp_1_and_2() {
        for e in [8u64, 32, 40, 44, 5, 1] {
            for pp in 1..=12u64 {
                let l = stage_layout(e, pp).unwrap();
                assert_eq!(l.layers.len() as u64, pp);
                assert_eq!(l.layers.iter().sum::<u64>(), e, "E={e} pp={pp}: {:?}", l.layers);
            }
        }
        // The upstream formula alone loses layers for E=40, pp=8 (4 + 6*5 + 2 = 36); the default layout does not.
        let [h, m, t] = upstream_partition(40, 8);
        assert_eq!(h + 6 * m + t, 36);
        assert_eq!(stage_layout(40, 8).unwrap().layers.iter().sum::<u64>(), 40);
        assert_eq!(stage_layout(44, 4).unwrap().layers, vec![11, 12, 12, 9]);
        assert!(stage_layout(0, 2).is_err() && stage_layout(4, 0).is_err());
    }

    #[test]
    fn presets_validate_and_unknown_names_are_errors() {
        for n in Arch::preset_names() {
            Arch::preset(n).unwrap().validate().unwrap();
        }
        assert!(Arch::preset("nope").is_err());
        let mut bad = Arch::llemma_7b();
        bad.heads = 5;
        assert!(bad.validate().is_err());
    }
}
