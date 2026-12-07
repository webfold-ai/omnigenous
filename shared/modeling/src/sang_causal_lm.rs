//! `CausalLM` backed by `sang model` — no `libtorch` compute, `tch::Tensor` used only as the
//! wire type this trait's boundary demands (see `CausalLM::forward`'s signature: it returns
//! `tch::Tensor` directly, so the crate keeps `tch`/`torch-sys` linked at the type level even
//! though this impl never calls a libtorch kernel to produce a value).
//!
//! The forward pass is `sang model logits <seed> <tok-file> <out-file>` (a real forward through
//! the architecture-agnostic native transformer engine — `Runtime/Model.lean`'s "universal model
//! path", gated against real torch output, `theory/SEED_SPEC.md`), read back and wrapped into a
//! `Tensor` at the boundary. `sang model seal` (once, ahead of time, from the same `.cfg`/`.sidx`
//! `emit_cfg.py`/`emit_sidx.py` produce with no torch) turns a real HF checkpoint into the `.seed`
//! this reads from.
//!
//! Inference-only, by construction: [`CausalLM::variables`]/[`CausalLM::clip_grad_norm`]/
//! [`CausalLM::prepare_for_training`] are no-ops (there is nothing here to train — `sang` has its
//! own, separate closed-form training path, `Substrate/Algebra/TrainingCollapse.lean`'s proven
//! ridge/rotor fold, not gradient descent through this struct). A caller that needs the full
//! backprop training loop (DisTrO, AdamW over every parameter) still needs `LocalTrainer`/
//! `LlamaForCausalLM` — this struct is the inference/eval swap-in, not a training replacement.

use crate::{CausalLM, EosToks, StableVariableIterator};
use std::path::PathBuf;
use std::process::Command;
use tch::{Device, Kind, Tensor};

fn sang_bin() -> std::ffi::OsString {
    std::env::var_os("SANG_BIN").unwrap_or_else(|| "sang".into())
}

/// A `CausalLM` whose forward pass runs through a `.seed`-sealed model via the `sang` binary.
#[derive(Debug)]
pub struct SangCausalLM {
    seed_path: PathBuf,
    vocab_size: i64,
    bos_token_id: Option<i64>,
    eos_token_ids: Option<EosToks>,
    max_context_length: usize,
}

impl SangCausalLM {
    /// `vocab_size`/`bos_token_id`/`eos_token_ids`/`max_context_length` come from the same
    /// `config.json`/`generation_config.json` the caller already has on hand (the `emit_cfg.py`
    /// derivation reads `config.json` too, but doesn't surface these specific fields back out —
    /// no reason to round-trip them through a file when the caller has them in memory already).
    pub fn new(
        seed_path: impl Into<PathBuf>,
        vocab_size: i64,
        bos_token_id: Option<i64>,
        eos_token_ids: Option<EosToks>,
        max_context_length: usize,
    ) -> Self {
        Self {
            seed_path: seed_path.into(),
            vocab_size,
            bos_token_id,
            eos_token_ids,
            max_context_length,
        }
    }
}

impl CausalLM for SangCausalLM {
    fn forward(
        &self,
        x: &Tensor,
        labels: Option<&Tensor>,
        position_ids: Option<&Tensor>,
        _sequence_lengths: Option<&Vec<Vec<i32>>>,
        _num_logits_to_keep: Option<i64>,
        loss_scale: Option<f64>,
    ) -> (Option<Tensor>, Option<Tensor>) {
        assert!(
            position_ids.is_none(),
            "SangCausalLM: custom position_ids not supported (sequential positions only)"
        );
        let (batch, seq) = match x.size()[..] {
            [b, s] => (b, s),
            [s] => (1, s),
            ref other => panic!("SangCausalLM::forward: expected a [batch, seq] or [seq] token tensor, got {other:?}"),
        };
        assert_eq!(batch, 1, "SangCausalLM::forward: batch>1 not yet wired (sang model logits is one sequence at a time)");

        let tokens =
            Vec::<i64>::try_from(x.reshape([seq])).expect("token tensor must be i64-convertible");
        let tok_text = tokens
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(" ");

        let dir = tempfile::tempdir()
            .expect("SangCausalLM: failed to create a scratch dir for sang model logits");
        let tok_path = dir.path().join("tok.txt");
        let out_path = dir.path().join("logits.txt");
        std::fs::write(&tok_path, tok_text).expect("SangCausalLM: failed to write the token file");

        let status = Command::new(sang_bin())
            .args(["model", "logits"])
            .arg(&self.seed_path)
            .arg(&tok_path)
            .arg(&out_path)
            .status()
            .expect(
                "SangCausalLM: failed to spawn `sang model logits` — is SANG_BIN/`sang` on PATH?",
            );
        assert!(
            status.success(),
            "SangCausalLM: `sang model logits` exited with {status}"
        );

        let body = std::fs::read_to_string(&out_path)
            .expect("SangCausalLM: failed to read the logits file");
        let flat: Vec<f32> = body
            .lines()
            .flat_map(|line| {
                line.split_whitespace()
                    .map(|v| v.parse::<f32>().expect("logits file: non-float value"))
            })
            .collect();
        assert_eq!(
            flat.len() as i64,
            seq * self.vocab_size,
            "SangCausalLM: logits file has {} values, expected seq({seq}) * vocab({})",
            flat.len(),
            self.vocab_size
        );
        let logits = Tensor::from_slice(&flat)
            .reshape([1, seq, self.vocab_size])
            .to_kind(Kind::Float);

        // A forward-only cross-entropy score, matching how `harness.rs` computes log-likelihoods
        // OUTSIDE the model already (via `log_softmax`/`gather` on the returned logits) — no
        // backward pass; `labels` here is a scoring convenience, not a gradient target.
        let loss = labels.map(|labels| {
            let flat_logits = logits.reshape([seq, self.vocab_size]);
            let flat_labels = labels.reshape([seq]);
            let loss = flat_logits.cross_entropy_loss::<Tensor>(
                &flat_labels,
                None,
                tch::Reduction::Mean,
                -100,
                0.0,
            );
            match loss_scale {
                Some(s) => loss / s,
                None => loss,
            }
        });

        (Some(logits), loss)
    }

    fn bos_token_id(&self) -> Option<i64> {
        self.bos_token_id
    }

    fn eos_token_ids(&self) -> Option<EosToks> {
        self.eos_token_ids.clone()
    }

    fn device(&self) -> Device {
        Device::Cpu // `sang model logits` runs on CPU today (see Song/Transformer.lean's
                    // spirvFwd doc: the GPU/SPIR-V substrate is a real, in-progress seam, not
                    // yet the default path `sang model` dispatches to).
    }

    fn max_context_length(&self) -> usize {
        self.max_context_length
    }

    fn variables(&self) -> StableVariableIterator {
        Box::new(std::iter::empty())
    }

    fn communicator(&self) -> Option<std::sync::Arc<crate::Communicator>> {
        None
    }

    fn prepare_for_training(&self) {}

    fn clip_grad_norm(&self, _max_grad_norm: f64) {}

    fn convert(
        &self,
        state_dict: Option<std::collections::HashMap<String, Tensor>>,
    ) -> std::collections::HashMap<String, Tensor> {
        state_dict.unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real end-to-end against a real `.seed` (built by `sang model seal` from an actual HF
    /// checkpoint) and the real `sang` binary — not mocked. Ignored by default (needs
    /// `SANG_SEED_PATH` pointing at a sealed model and `SANG_VOCAB_SIZE` matching its
    /// `config.json`); run with `SANG_BIN=/path/to/sang SANG_SEED_PATH=/path/to/m.seed
    /// SANG_VOCAB_SIZE=151936 cargo test -p peregrine-modeling -- --ignored sang_causal_lm`.
    #[test]
    #[ignore]
    fn forward_returns_real_logits_from_a_real_sealed_model() {
        let Ok(seed_path) = std::env::var("SANG_SEED_PATH") else {
            return;
        };
        let vocab_size: i64 = std::env::var("SANG_VOCAB_SIZE")
            .expect("SANG_VOCAB_SIZE must be set alongside SANG_SEED_PATH")
            .parse()
            .unwrap();

        let model = SangCausalLM::new(seed_path, vocab_size, None, None, 4096);
        let tokens = Tensor::from_slice(&[785i64, 1917, 315, 220]).unsqueeze(0);
        let (logits, loss) = model.forward(&tokens, None, None, None, None, None);

        let logits = logits.expect("forward must return logits");
        assert_eq!(
            logits.size(),
            vec![1, 4, vocab_size],
            "logits shape must be [batch=1, seq=4, vocab]"
        );
        assert!(
            loss.is_none(),
            "no labels were passed, so no loss should be computed"
        );

        // the model's own top prediction for the next token after the 4-token prompt must be a
        // real, finite, in-vocabulary logit distribution -- not zeros, not NaN.
        let last_token_logits = logits.select(1, 3);
        let max_logit: f64 = last_token_logits.max().try_into().unwrap();
        assert!(
            max_logit.is_finite() && max_logit != 0.0,
            "logits must be real model output, not a stub"
        );
    }

    #[test]
    #[ignore]
    fn forward_computes_a_real_loss_when_labels_are_given() {
        let Ok(seed_path) = std::env::var("SANG_SEED_PATH") else {
            return;
        };
        let vocab_size: i64 = std::env::var("SANG_VOCAB_SIZE")
            .expect("SANG_VOCAB_SIZE must be set alongside SANG_SEED_PATH")
            .parse()
            .unwrap();

        let model = SangCausalLM::new(seed_path, vocab_size, None, None, 4096);
        let tokens = Tensor::from_slice(&[785i64, 1917, 315, 220]).unsqueeze(0);
        let labels = Tensor::from_slice(&[1917i64, 315, 220, 785]).unsqueeze(0);
        let (_, loss) = model.forward(&tokens, Some(&labels), None, None, None, None);

        let loss: f64 = loss
            .expect("labels were given, loss must be computed")
            .try_into()
            .unwrap();
        assert!(
            loss.is_finite() && loss > 0.0,
            "cross-entropy loss must be a real positive finite number, got {loss}"
        );
    }
}
