//! **The qwen4exp cold form's in-lib pins** — [`Qwen4Cold`] beside [`Qwen4State`], the same
//! tradition as [`super::qwen4_prefill_tests`]: the code-built equivalence stack runs the chunked
//! cold prefill against sequential cold steps (the attention quarter through the cold store at
//! the positions the sequential steps write), and the form's shape is pinned where the state is
//! visible.
//!
//! The tier itself (bit-identity across a seal boundary, verify mode, the release accounting and
//! the physical `MADV_DONTNEED`) is pinned in `tests/qwen4_cold_tier.rs`, in its own process —
//! those pins need `set_kv_cap` before the first `CpuState` exists so a released span rounds to
//! whole pages, and that gate refuses to move once any state in the process is built.

use super::qwen4_prefill_tests::{equiv_model, max_abs_delta, prompt};
use super::*;

/// The chunked cold prefill agrees with sequential cold steps within the composed kernel's
/// tolerance — the same bound [`super::chunk_prefill_tests`] and
/// [`super::qwen4_prefill_tests`] pin for the plain stacks, because the delta-net quarter is
/// the SAME composed call here and the attention quarter (the only thing this form changes) is
/// bit-consistent between the two schedules: same positions written, same seals, same reads.
#[test]
fn qwen4_cold_chunked_prefill_matches_the_sequential_cold_steps() {
    let m = equiv_model();
    let toks = prompt(); // 37 tokens: chunk 16 crosses chunk boundaries, block 4 many seals

    let mut seq = Qwen4Cold::new(&m, 4, 8);
    let want: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen4exp_cold(&m, &mut seq, t))
        .collect();

    let mut chk = Qwen4Cold::new(&m, 4, 8);
    let got = cpu_prefill_qwen4_cold_chunked_with(&m, &mut chk, &toks, 16);

    let max_dl = max_abs_delta(want.last().expect("a prompt has rows"), &got);
    eprintln!(
        "[qwen4-cold-chunk16] max |Δlogit| = {max_dl:.3e} against the sequential cold oracle"
    );
    assert_eq!(
        seq.st.base.pos, chk.st.base.pos,
        "both schedules walked every position"
    );
    assert!(
        max_dl < 5e-3,
        "cold chunked logits drifted {max_dl:.3e} from the sequential cold oracle"
    );
    // the form: the plain state's growing KV vectors stayed empty — the KV lives in the cold
    // store (the tier is OFF here, so the cold store is the RAM int8 arrays and the claim is
    // about WHERE the KV lives, not about the file)
    for (l, k) in chk.st.base.k.iter().enumerate() {
        assert!(
            k.is_empty() && chk.st.base.v[l].is_empty(),
            "layer {l}: the plain state's KV vectors must stay empty on the cold form"
        );
    }
}

/// The cold form runs the SAME carry the plain state runs — the delta-net states, the hc
/// streams' schedule, the position, the PLE window — and the QSA selection reads the SAME raw
/// indexer keys. On the equivalence stack the attention layer sits LAST, so layer 3's block
/// input is reached through three delta-net layers the two forms run identically: the raw
/// indexer keys (and therefore the selection) must be BIT-IDENTICAL between the forms, and the
/// logits within the int8 store's rounding of the f64 KV.
#[test]
fn qwen4_cold_form_shares_the_plain_state_carry_and_selection_input() {
    let m = equiv_model();
    let toks = prompt();
    let attn = 3usize; // the equivalence stack's attention layer

    let mut plain = Qwen4State::new(&m.cfg);
    let want: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen4exp(&m, &mut plain, t))
        .collect();
    let mut cold = Qwen4Cold::new(&m, 8, 4);
    let got: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen4exp_cold(&m, &mut cold, t))
        .collect();

    assert_eq!(cold.st.base.pos, plain.base.pos, "position");
    assert_eq!(cold.attn_layers(), 1, "one attention layer holds a KV");
    // the selection's input, bit for bit: the indexer keys joined the resident state from the
    // same block inputs (identical until the attention delta lands, and layer {attn} is last)
    assert_eq!(
        cold.st.base.idx_k[attn].len(),
        plain.base.idx_k[attn].len(),
        "one raw indexer key per position per attention layer"
    );
    for (i, (a, b)) in cold.st.base.idx_k[attn]
        .iter()
        .zip(&plain.base.idx_k[attn])
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "raw indexer key {i} differs between the forms — the selection would differ"
        );
    }
    // the hc streams schedule: both states hold the LAST position's residual, same shape
    assert_eq!(
        cold.st.hc.len(),
        plain.hc.len(),
        "the hc streams ride along"
    );

    // the int8 store's price, measured and bounded (not hidden): the cold form reads quantized
    // keys/values back, so its logits sit within the store's rounding of the plain state's
    let max_d = want
        .iter()
        .zip(&got)
        .map(|(a, b)| max_abs_delta(a, b))
        .fold(0.0f64, f64::max);
    eprintln!(
        "[qwen4-cold-vs-plain] max |Δlogit| = {max_d:.3e} over {} positions (int8 KV vs f64 KV)",
        toks.len()
    );
    assert!(
        max_d < 5e-2,
        "the cold form's logits drifted {max_d:.3e} from the plain state — beyond the int8 \
         store's rounding at this fixture scale"
    );
}
