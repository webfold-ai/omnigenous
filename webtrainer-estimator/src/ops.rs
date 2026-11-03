//! Operator decomposition of a transformer block: encoder configuration -> per-operator layer input -> regressor features.
//!
//! Method: Zhang et al., arXiv:2509.22832, Section III-A and Table I.
//! Logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT):
//! `Estimator/encoder_config_to_layer_input.py` (-> [`layer_input`]) and `Estimator/layer_input_to_predictor_input.py`
//! (-> [`features`]). Rust port, modified: vocabulary size is a parameter (upstream hard-codes 50257), Python's
//! floor division on floats is kept as `floor(a / b)` so shapes read from the sample CSVs (stored as floats) map identically.

use crate::Res;

/// Upstream `encoder_config = (mp, b, h, l, dim)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncCfg {
    pub mp: f64,
    pub b: f64,
    pub h: f64,
    pub l: f64,
    pub dim: f64,
}

/// Python `a // b` on floats.
fn fdiv(a: f64, b: f64) -> f64 {
    (a / b).floor()
}

/// `ceil(vocab / (128 mp)) * 128` (paper Eq. 1-2).
pub fn vocab_shard(vocab: f64, mp: f64) -> f64 {
    (vocab / (128.0 * mp)).ceil() * 128.0
}

/// Every operator name the sampled data set knows (upstream `Kernel_sampling/target_functions.py`, minus MoE).
pub const OPERATORS: [&str; 20] = [
    "baddbmm",
    "bmm",
    "embedding",
    "fillmask",
    "flash_atten",
    "gelu",
    "layernorm",
    "RMSlayernorm",
    "res_add",
    "linear_final",
    "linear1",
    "linear2",
    "linear3",
    "linear4",
    "parallel_cross_entropy_128",
    "RoPE",
    "softmax",
    "ScaledUpperTriangMaskedSoftmax",
    "optimizer",
    "firstStage_optimizer",
];

pub fn is_optimizer(op: &str) -> bool {
    matches!(op, "optimizer" | "firstStage_optimizer" | "middleStage_optimizer" | "lastStage_optimizer")
}

/// `encoder_config_to_layer_input.py`: the columns the sample CSV of `op` carries before its timing columns.
pub fn layer_input(op: &str, c: &EncCfg) -> Res<Vec<f64>> {
    Ok(match op {
        "baddbmm" | "bmm" | "fillmask" | "flash_atten" | "RoPE" => vec![c.mp, c.b, c.h, c.l, c.dim],
        "embedding" | "gelu" | "linear_final" | "linear1" | "linear2" | "linear3" | "linear4" => vec![c.mp, c.b, c.l, c.dim],
        "layernorm" | "RMSlayernorm" | "res_add" => vec![c.b, c.l, c.dim],
        "parallel_cross_entropy_128" => vec![c.mp, c.b, c.l],
        "softmax" | "ScaledUpperTriangMaskedSoftmax" => vec![c.mp, c.b, c.h, c.l],
        other => return Err(format!("ops::layer_input: operator '{other}' has no layer-input map")),
    })
}

/// `layer_input_to_predictor_input.py`: regressor features from the layer input.
pub fn features(op: &str, x: &[f64], vocab: f64) -> Res<Vec<f64>> {
    let need = |n: usize| -> Res<()> {
        if x.len() == n {
            Ok(())
        } else {
            Err(format!("ops::features: operator '{op}' takes {n} input columns, got {}", x.len()))
        }
    };
    Ok(match op {
        "baddbmm" => {
            need(5)?;
            let (mp, b, h, l, dim) = (x[0], x[1], x[2], x[3], x[4]);
            vec![b * fdiv(h, mp), l, fdiv(dim, h), l]
        }
        "bmm" => {
            need(5)?;
            let (mp, b, h, l, dim) = (x[0], x[1], x[2], x[3], x[4]);
            vec![b * fdiv(h, mp), l, l, fdiv(dim, h)]
        }
        "embedding" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![b * l, vocab_shard(vocab, mp), dim]
        }
        "fillmask" => {
            need(5)?;
            let (mp, b, h, l, dim) = (x[0], x[1], x[2], x[3], x[4]);
            vec![b, fdiv(h, mp), l, dim]
        }
        "flash_atten" => {
            need(5)?;
            let (mp, b, h, l, dim) = (x[0], x[1], x[2], x[3], x[4]);
            vec![b, l, fdiv(h, mp), fdiv(dim, h)]
        }
        "gelu" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l, b, fdiv(dim * 4.0, mp)]
        }
        "layernorm" | "RMSlayernorm" | "res_add" => {
            need(3)?;
            x.to_vec()
        }
        "linear_final" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l * b, dim, vocab_shard(vocab, mp)]
        }
        "linear1" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l * b, dim, fdiv(dim * 3.0, mp)]
        }
        "linear2" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l * b, fdiv(dim, mp), dim]
        }
        "linear3" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l * b, dim, fdiv(dim * 4.0, mp)]
        }
        "linear4" => {
            need(4)?;
            let (mp, b, l, dim) = (x[0], x[1], x[2], x[3]);
            vec![l * b, fdiv(dim * 4.0, mp), dim]
        }
        "parallel_cross_entropy_128" => {
            need(3)?;
            let (mp, b, l) = (x[0], x[1], x[2]);
            vec![b, l, vocab_shard(vocab, mp)]
        }
        "RoPE" => {
            need(5)?;
            let (mp, b, h, l, dim) = (x[0], x[1], x[2], x[3], x[4]);
            vec![l, b, fdiv(h, mp), fdiv(dim, h)]
        }
        "softmax" => {
            need(4)?;
            let (mp, b, h, l) = (x[0], x[1], x[2], x[3]);
            vec![b, fdiv(h, mp), l, l]
        }
        "ScaledUpperTriangMaskedSoftmax" => {
            need(4)?;
            let (mp, b, h, l) = (x[0], x[1], x[2], x[3]);
            vec![fdiv(b * h, mp), l, l]
        }
        "optimizer" | "firstStage_optimizer" | "middleStage_optimizer" | "lastStage_optimizer" => x.to_vec(),
        other => return Err(format!("ops::features: operator '{other}' is not known")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Provenance for every vector below: tests/fixtures/dte/results/llemma_7b_4_2_2_P.csv, column `parameter`, produced by
    // upstream for pp-mp-dp 4-2-2, b=4, h=32, l=4096, dim=4096 (upstream commit 712a46f, shipped file).
    fn cfg() -> EncCfg {
        EncCfg { mp: 2.0, b: 4.0, h: 32.0, l: 4096.0, dim: 4096.0 }
    }

    fn feat(op: &str) -> Vec<f64> {
        features(op, &layer_input(op, &cfg()).unwrap(), 50257.0).unwrap()
    }

    #[test]
    fn features_equal_the_parameter_column_of_the_shipped_results() {
        assert_eq!(feat("embedding"), vec![16384.0, 25216.0, 4096.0]);
        assert_eq!(feat("RMSlayernorm"), vec![4.0, 4096.0, 4096.0]);
        assert_eq!(feat("linear1"), vec![16384.0, 4096.0, 6144.0]);
        assert_eq!(feat("RoPE"), vec![4096.0, 4.0, 16.0, 128.0]);
        assert_eq!(feat("flash_atten"), vec![4.0, 4096.0, 16.0, 128.0]);
        assert_eq!(feat("linear2"), vec![16384.0, 2048.0, 4096.0]);
        assert_eq!(feat("linear3"), vec![16384.0, 4096.0, 8192.0]);
        assert_eq!(feat("gelu"), vec![4096.0, 4.0, 8192.0]);
        assert_eq!(feat("linear4"), vec![16384.0, 8192.0, 4096.0]);
        assert_eq!(feat("linear_final"), vec![16384.0, 4096.0, 25216.0]);
        assert_eq!(feat("parallel_cross_entropy_128"), vec![4.0, 4096.0, 25216.0]);
        assert_eq!(feat("res_add"), vec![4.0, 4096.0, 4096.0]);
    }

    #[test]
    fn unknown_operator_and_wrong_arity_are_errors_not_zeros() {
        assert!(layer_input("nope", &cfg()).is_err());
        assert!(features("linear1", &[1.0, 2.0], 50257.0).is_err());
        assert!(features("nope", &[1.0], 50257.0).is_err());
        for op in OPERATORS.iter().filter(|o| !is_optimizer(o)) {
            let li = layer_input(op, &cfg()).unwrap_or_else(|e| panic!("{e}"));
            assert!(features(op, &li, 50257.0).unwrap().iter().all(|v| v.is_finite() && *v > 0.0), "{op}");
        }
    }

    #[test]
    fn vocab_is_a_parameter_not_a_constant() {
        let a = features("embedding", &[2.0, 4.0, 4096.0, 4096.0], 50257.0).unwrap();
        let b = features("embedding", &[2.0, 4.0, 4096.0, 4096.0], 128_256.0).unwrap();
        assert_eq!(a[1], 25216.0);
        assert_eq!(b[1], 64128.0); // ceil(128256 / 256) * 128 = 501 * 128
    }
}
