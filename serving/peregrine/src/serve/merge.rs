//! merge — **the closed-form checkpoint MERGE, as the fold's own normal equations.**
//!
//! Several same-architecture checkpoints are folded into ONE weight set by precision-weighted least
//! squares. For a matmul with input activations `X_m` under checkpoint `m`, ask for the single `W`
//! whose OUTPUT deviates least from every checkpoint's own output on that checkpoint's own
//! activations:
//!
//! ```text
//!   minimise  Σ_m  ‖X_m·(W − W_m)ᵀ‖²_F        ⇒        W·(Σ_m G_m) = Σ_m W_m·G_m ,   G_m = X_mᵀX_m
//! ```
//!
//! That is `x = B/U` at the matrix applicative — the boundary `B = Σ W_m G_m` over the drag
//! `U = Σ G_m` — i.e. the SAME object `TrainingCollapse` proves the trainer is:
//!
//! - `gram_stack` / `boundary_stack` — the Gram and boundary of stacked data are the SUM of the
//!   blocks', so folding checkpoint after checkpoint is a monoid accumulate;
//! - `drag_posDef` + `ridgeHead_unique` — with the ridge floor `λ` the drag is SPD, so the solve
//!   exists and there is exactly ONE answer (no search, no tuning);
//! - `normal_equations_order_free` — the merge cannot depend on the order the checkpoints arrive in;
//! - `gram_replicate` — a stage WEIGHT is exact repetition, not a heuristic;
//! - `stage_removal_exact` — subtracting a stage's ledger IS never having folded it, so a merge is
//!   exactly UNDOABLE ([`fold_merge`]'s `remove` list). A gradient merge has none of these.
//!
//! We keep only the DIAGONAL of `G` ([`crate::serve::DiagGrams`], `calibrate_diag`): the full Gram is
//! 5.01 GB and O(k²)/token at Qwen2.5-0.5B, the diagonal is 1.46 MB and O(k)/token, and the merge
//! reads nothing else. Diagonal `G` collapses the solve to the elementwise
//! `W[i,j] = (Σ_m g_m[j]·W_m[i,j] + λ·w̄[i,j]) / (Σ_m g_m[j] + λ)`.
//!
//! Cost: one calibration forward per checkpoint (minutes at 0.5B) plus one streaming pass over the
//! weights. No gradients, no epochs — the whole merge is seconds of arithmetic on top of the
//! calibration. Checkpoints are processed ONE AT A TIME, so peak RAM is one model plus the
//! accumulators, not `M` models.

use crate::serve::model::{bf16_to_f32, Config, DiagGrams};
use crate::serve::{calibrate_diag, load_model, Shards};
use apeiron::gpu::simt::Carrier;
use std::io::Write;

/// One checkpoint in the merge, at a stage weight (`gram_replicate`: weight = repetition).
#[derive(Clone, Debug)]
pub struct Stage {
    /// Checkpoint directory (safetensors + config.json).
    pub dir: String,
    /// Stage weight — `w` folds this checkpoint as if seen `w` times.
    pub weight: f64,
}

/// What a merge did, for the ledger line (`log`-verb shaped: the stages, their sizes, the cost).
#[derive(Debug)]
pub struct MergeReport {
    /// `(dir, weight, sign)` per folded stage — sign `-1` for a removal.
    pub stages: Vec<(String, f64, i32)>,
    /// Tensors written.
    pub tensors: usize,
    /// Parameters written.
    pub params: usize,
    /// Seconds spent calibrating (the only non-trivial cost).
    pub calib_s: f64,
    /// Seconds spent folding + solving + writing.
    pub fold_s: f64,
    /// Diagonal-Gram bytes held per checkpoint.
    pub gram_bytes: usize,
}

/// The diagonal Gram a tensor's INPUT dimension is weighted by. A weight `[out, in]` is precision-
/// weighted per input column `j`; a 1-D tensor (norm gain, bias) has no input Gram and is folded at
/// the stage weight alone. Norm gains take the Gram of the matmul they feed — a stated PROXY (the
/// gain's own input is the pre-norm residual, whose Gram this walk does not collect), not a claim.
fn gram_for<'a>(name: &str, g: &'a DiagGrams, c: &Config) -> Option<&'a [f64]> {
    let layer = name
        .strip_prefix("model.layers.")
        .and_then(|r| r.split('.').next())
        .and_then(|n| n.parse::<usize>().ok());
    let l = layer.unwrap_or(0);
    if l >= c.layers && layer.is_some() {
        return None;
    }
    let s: &[f64] = if name.contains(".self_attn.q_proj.")
        || name.contains(".self_attn.k_proj.")
        || name.contains(".self_attn.v_proj.")
    {
        &g.qkv[l]
    } else if name.contains(".self_attn.o_proj.") {
        &g.o[l]
    } else if name.contains(".mlp.gate_proj.") || name.contains(".mlp.up_proj.") {
        &g.gateup[l]
    } else if name.contains(".mlp.down_proj.") {
        &g.down[l]
    } else if name.contains(".input_layernorm.") {
        &g.qkv[l] // PROXY: the gain feeds the qkv matmul
    } else if name.contains(".post_attention_layernorm.") {
        &g.gateup[l] // PROXY: the gain feeds the mlp matmul
    } else if name == "model.embed_tokens.weight"
        || name == "lm_head.weight"
        || name == "model.norm.weight"
    {
        &g.lm
    } else {
        return None; // q_norm/k_norm (per-head), biases — no input Gram, fold at the stage weight
    };
    Some(s)
}

/// Fold `stages` into one checkpoint at `out_dir`, optionally SUBTRACTING `remove` (the exact
/// unmerge, `stage_removal_exact`). `ncalib` tokens of on-distribution calibration per checkpoint;
/// `lam` is the ridge floor on the drag (`drag_posDef`) — it also decides what happens on input
/// channels no checkpoint ever activated, where the precision-weighted solve is undetermined and the
/// answer falls back to the stage-weighted MEAN.
pub fn fold_merge(
    stages: &[Stage],
    remove: &[Stage],
    out_dir: &str,
    ncalib: usize,
    lam: f64,
) -> MergeReport {
    assert!(!stages.is_empty(), "a merge needs at least one stage");
    let t_all = std::time::Instant::now();
    let mut calib_s = 0.0;
    let mut gram_bytes = 0usize;

    // the layout comes from the FIRST stage; every other stage must match it tensor-for-tensor.
    let mut sh0 = Shards::open(&stages[0].dir);
    let names = sh0.names();
    let shapes: Vec<Vec<usize>> = names.iter().map(|n| sh0.shape(n)).collect();
    drop(sh0);

    // The LEDGER — boundary `B = Σ ± w·(g+λ)⊙W` per tensor, drag `U = Σ ± w·(g+λ)` per input column.
    // f64, deliberately: `stage_removal_exact` is a GROUP fact, and f32 is not a group under `+` —
    // an f32 ledger loses the unmerge to cancellation where the numerator is near zero (measured:
    // 285 of 134.5 M bf16 words moved). Float belongs in the SOLVE (`Model.lean` §1's discipline),
    // not in the accumulate. The ridge `λ` rides IN as a per-stage floor, so a channel no checkpoint
    // activated (`g = 0`) falls back to the stage-weighted MEAN, and a tensor with no input Gram at
    // all (norm gains per head, biases) is that mean by construction — no second buffer needed.
    let mut num: Vec<Vec<f64>> = shapes
        .iter()
        .map(|s| vec![0f64; s.iter().product::<usize>()])
        .collect();
    let mut den: Vec<Vec<f64>> = shapes
        .iter()
        .map(|s| vec![0f64; *s.last().unwrap_or(&1)])
        .collect();

    let all: Vec<(&Stage, i32)> = stages
        .iter()
        .map(|s| (s, 1))
        .chain(remove.iter().map(|s| (s, -1)))
        .collect();
    let mut ledger = Vec::new();
    for (st, sign) in &all {
        let sgn = *sign as f64;
        ledger.push((st.dir.clone(), st.weight, *sign));
        // one calibration forward — the only real cost, and it is per checkpoint, not per token pair
        let t0 = std::time::Instant::now();
        let m16 = load_model(&st.dir, Carrier::F16, true);
        let g = calibrate_diag(&m16, ncalib);
        let cfg = m16.cfg.clone();
        drop(m16); // the f32 mirror is 2 GB at 0.5B — do not hold two checkpoints at once
        calib_s += t0.elapsed().as_secs_f64();
        gram_bytes = gram_bytes.max(g.bytes());

        let mut sh = Shards::open(&st.dir);
        for (ti, name) in names.iter().enumerate() {
            let raw = sh.get(name);
            let n = num[ti].len();
            assert_eq!(
                raw.len(),
                n,
                "tensor {name} shape differs between checkpoints — not the same architecture"
            );
            let cols = *shapes[ti].last().unwrap_or(&1);
            let gd = gram_for(name, &g, &cfg);
            let w = sgn * st.weight;
            for (i, &h) in raw.iter().enumerate() {
                let gj = gd.map_or(0.0, |s| s[i % cols]) + lam;
                num[ti][i] += w * gj * bf16_to_f32(h) as f64;
            }
            for j in 0..cols {
                den[ti][j] += w * (gd.map_or(0.0, |s| s[j]) + lam);
            }
        }
    }

    // The SOLVE: `W = B/U`. One division per weight — `ridgeHead_unique` says there is exactly one
    // answer, and with `λ > 0` the drag is strictly positive so it always exists. This is the ONLY
    // step float is allowed to be lossy in (the ledger above is exact-as-f64-gets).
    let mut params = 0usize;
    let mut out: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ti in 0..names.len() {
        let cols = *shapes[ti].last().unwrap_or(&1);
        let mut v = vec![0u16; num[ti].len()];
        for i in 0..num[ti].len() {
            let u = den[ti][i % cols];
            v[i] = f32_to_bf16(if u.abs() > 1e-30 {
                (num[ti][i] / u) as f32
            } else {
                0.0
            });
        }
        params += v.len();
        out.push(v);
    }

    write_safetensors(out_dir, &names, &shapes, &out);
    copy_sidecars(&stages[0].dir, out_dir);
    MergeReport {
        stages: ledger,
        tensors: names.len(),
        params,
        calib_s,
        fold_s: t_all.elapsed().as_secs_f64() - calib_s,
        gram_bytes,
    }
}

/// f32 → bf16 with round-to-nearest-even (truncation biases every merged weight toward zero).
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0; // NaN
    }
    let round = ((b >> 16) & 1) + 0x7fff;
    ((b + round) >> 16) as u16
}

/// Write a single-file BF16 safetensors checkpoint (the dtype [`Shards::get`] requires).
fn write_safetensors(dir: &str, names: &[String], shapes: &[Vec<usize>], data: &[Vec<u16>]) {
    std::fs::create_dir_all(dir).expect("create out dir");
    let mut header = String::from("{");
    let mut off = 0usize;
    for (i, name) in names.iter().enumerate() {
        let bytes = data[i].len() * 2;
        let shape: Vec<String> = shapes[i].iter().map(|d| d.to_string()).collect();
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            r#""{name}":{{"dtype":"BF16","shape":[{}],"data_offsets":[{off},{}]}}"#,
            shape.join(","),
            off + bytes
        ));
        off += bytes;
    }
    header.push('}');
    while (8 + header.len()) % 8 != 0 {
        header.push(' '); // safetensors wants the data blob 8-byte aligned
    }
    let path = format!("{dir}/model.safetensors");
    let f = std::fs::File::create(&path).expect("create safetensors");
    let mut w = std::io::BufWriter::with_capacity(1 << 22, f);
    w.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    w.write_all(header.as_bytes()).unwrap();
    for t in data {
        let mut buf = Vec::with_capacity(t.len() * 2);
        for &h in t {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        w.write_all(&buf).unwrap();
    }
    w.flush().unwrap();
}

/// Copy the config/tokenizer sidecars so the merged directory loads and grades like any checkpoint.
fn copy_sidecars(from: &str, to: &str) {
    for f in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ] {
        let (a, b) = (format!("{from}/{f}"), format!("{to}/{f}"));
        if std::path::Path::new(&a).exists() {
            let _ = std::fs::copy(&a, &b);
        }
    }
}
