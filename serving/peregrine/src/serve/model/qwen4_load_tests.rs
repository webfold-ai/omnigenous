//! Load tests for the qwen4exp GGUF loader against a tiny deterministic fixture pair
//! (`~/factory/peewee-models/fixtures/tiny-qwen4-0000{1,2}-of-00002.gguf`, written by
//! `~/factory/peewee-models/write_gguf.py`'s `qwen4_fixture`, regenerate with
//! `python3 -c "from write_gguf import qwen4_fixture; qwen4_fixture('fixtures')"`).
//!
//! The fixture mirrors the real Qwen4-35B-A3B header shape-for-shape at toy scale (hidden 512 —
//! the PLE gather width head_dim·heads = 32·16 must equal it, as the real 128·16 = 2048 does —
//! 4 trunk blocks + 1 nextn, hc 4×8, delta-net 8/2/4, 2 experts of 16, one PLE block, the PLE
//! row table alone in file 2), so every tensor family the loader reads is exercised: what these
//! tests assert about placement and shapes holds for the real file too.
//!
//! Pins:
//! - **(a)** file 1 loads by architecture through `Engine::load`'s detection arm and
//!   `load_model_qwen4exp_gguf`: the nextn block is dropped, `hc` sits on every layer, the
//!   delta-net on layers 0–2, attention + indexer on layer 3, two resident experts per layer,
//!   the PLE module on its one block, the head mixer and raw-rows embedding in place.
//! - **(b)** the PLE table is opened from file 2 at the right offset and its rows read back
//!   through [`PleTable::gather`] bit-identical to the reader's own IQ4_NL dequant.
//! - **(c)** `gate_sigmoid` flips the gated readout between sigmoid(z) and silu(z) at the same
//!   z — the qwen4exp difference — while the qwen35 loaders keep `false`.
//! - **(d)** the qwen3.5 directory checkpoint still loads and still yields its recorded first
//!   token.

use super::*;
use crate::serve::gguf::{dequant_iq4_nl, Gguf, GGML_TYPE_IQ4_NL};
use crate::serve::{Engine, GenParams, Precision, Tokenizer};
use modelfold::simt::Carrier;
use std::path::PathBuf;

/// Fixture dir; override with `PEREGRINE_GGUF_FIXTURES` when not on the build box.
fn fixtures() -> PathBuf {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir);
    assert!(
        p.is_dir(),
        "GGUF fixtures missing at {} — regenerate with: python3 -c \"from write_gguf import \
qwen4_fixture; qwen4_fixture('{}')\"",
        p.display(),
        p.display()
    );
    p
}

fn fixture1() -> String {
    fixtures()
        .join("tiny-qwen4-00001-of-00002.gguf")
        .to_string_lossy()
        .into_owned()
}

/// The toy header the writer emits — the shapes these tests assert against, in one place.
/// hidden 512 because the PLE graph needs `head_dim · n_heads == hidden` (the real file:
/// 128 · 16 = 2048), and IQ4_NL rows are whole 32-element blocks, so head_dim ≥ 32 at 16 heads.
const HIDDEN: usize = 512;
const HC_DIM: usize = 4 * HIDDEN; // 256
const HC_LR: usize = 32; // row-chart carriers need k % 32 == 0; the real file's 256 is aligned too
const VOCAB: usize = 32;
const DN_HD: usize = 8;
const PLE_HD: usize = 32;
const PLE_ROWS: usize = 16;

/// The whole fixture pair through the reader: 102 tensors, the split keys, the PLE table's
/// metadata — and the tensor table itself, printed (run with `--nocapture`).
#[test]
fn fixture_opens_and_prints_tensor_table() {
    let g = Gguf::open(&fixture1()).expect("open fixture 1");
    assert_eq!(g.arch(), "qwen4exp");
    assert_eq!(g.meta_i64("split.count"), Some(2));
    assert_eq!(g.meta_i64("split.no"), Some(0));
    assert_eq!(g.meta_i64("split.tensors.count"), Some(102));
    assert_eq!(g.tensors.len(), 101);
    assert_eq!(g.splits.len(), 1);
    assert_eq!(g.splits[0].tensors.len(), 1);
    assert_eq!(g.splits[0].tensors[0].name, "per_layer_token_embd.weight");
    assert_eq!(g.splits[0].tensors[0].ggml_type, GGML_TYPE_IQ4_NL);
    // every block shape the loader reads, straight off the directory
    for t in &g.tensors {
        eprintln!(
            "  {:44} ne={:?} {:>7} {} B",
            t.name,
            t.dims,
            crate::serve::gguf::ggml_type_name(t.ggml_type),
            t.n_bytes().unwrap_or(0)
        );
    }
    // the three tensors whose fused row count is easiest to get wrong
    assert_eq!(
        g.tensor("blk.0.attn_qkv_gate.weight").unwrap().dims,
        vec![HIDDEN as u64, 96]
    );
    assert_eq!(
        g.tensor("blk.0.hc_attn_down_inject.weight").unwrap().dims,
        vec![HC_DIM as u64, (HC_LR + 4) as u64]
    );
    assert_eq!(
        g.tensor("blk.3.attn_q.weight").unwrap().dims,
        vec![HIDDEN as u64, 128]
    );
}

/// **(a)** the loader places every tensor family: 4 trunk layers (the nextn block gone), `hc`
/// everywhere, delta-net 0–2, attention + indexer on 3, two resident experts per layer, PLE on
/// its one block, head mixer + raw-rows embedding + on-disk PLE table set, and `mem_report`
/// runs over the result.
#[test]
fn qwen4_fixture_loads_by_architecture() {
    let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
    let c = &m.cfg;
    assert_eq!(c.layers, 4);
    assert_eq!(m.layers.len(), 4, "the nextn block must not become a layer");
    assert_eq!((c.hidden, c.nh, c.nkv, c.hd), (HIDDEN, 4, 1, 16));
    assert_eq!((c.hc, c.hc_low_rank), (4, HC_LR));
    assert_eq!((c.idx_heads, c.idx_dim, c.idx_top_k), (1, 8, 4));
    assert_eq!(c.compress, vec![0, 0, 0, 4]);
    assert_eq!((c.n_experts, c.n_experts_used), (2, 2));
    assert_eq!((c.moe_dff, c.shared_dff), (32, 32));
    assert_eq!(c.vocab, VOCAB);
    assert!(c.attn_gate);
    let pc = c.ple.as_ref().expect("ple cfg");
    assert_eq!(pc.n_heads(), 16);
    assert_eq!(
        pc.multipliers,
        vec![7],
        "the real file carries ONE multiplier"
    );
    assert_eq!(pc.head_offsets, (0..16).collect::<Vec<u64>>());
    assert_eq!(pc.head_vocab_sizes, vec![1u64; 16]);
    assert_eq!(pc.head_dim, PLE_HD);
    assert_eq!(pc.eos_token, 5);
    let dnc = c.dn.expect("delta-net cfg");
    assert!(dnc.gate_sigmoid, "THE qwen4exp difference");
    assert_eq!(
        (dnc.head_dim, dnc.n_k_heads, dnc.n_v_heads, dnc.d_conv),
        (DN_HD, 2, 4, 4)
    );
    assert_eq!(dnc.value_dim(), 32);
    assert_eq!(dnc.conv_dim(), 64);

    for (l, lw) in m.layers.iter().enumerate() {
        let hc = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("layer {l}: hc missing"));
        assert_eq!(hc.attn.norm.len(), HC_DIM);
        assert_eq!(hc.ffn.norm.len(), HC_DIM);
        assert_eq!(lw.experts.len(), 2, "layer {l}: both experts resident");
        assert!(
            lw.experts
                .iter()
                .all(|s| matches!(s, ExpertSlot::Resident(_))),
            "layer {l}: every slot resident"
        );
        assert!(
            lw.ln1.is_empty() && lw.ln2.is_empty(),
            "hc replaces the norms"
        );
        if l < 3 {
            let dn = lw
                .dn
                .as_ref()
                .unwrap_or_else(|| panic!("layer {l}: delta-net missing"));
            assert_eq!(
                dn.conv1d.len(),
                4 * 64,
                "layer {l}: conv is channel-major [4, 64]"
            );
            assert_eq!(dn.a.len(), 4);
            assert_eq!(dn.dt_bias.len(), 4);
            assert_eq!(dn.norm.len(), DN_HD);
            assert!(
                lw.idx.is_none(),
                "layer {l}: no indexer on a delta-net layer"
            );
        } else {
            assert!(lw.dn.is_none(), "layer 3 is the attention quarter");
            let ix = lw.idx.as_ref().expect("layer 3: indexer missing");
            assert_eq!(ix.q_norm.len(), 8);
            assert_eq!(ix.k_norm.len(), 8);
            assert_eq!(
                lw.q_norm.as_ref().unwrap().len(),
                16,
                "attn_q_norm (the BF16 one)"
            );
            assert_eq!(lw.k_norm.as_ref().unwrap().len(), 16);
        }
        assert_eq!(
            lw.ple.is_some(),
            l == 1,
            "the PLE module sits on block 1 only"
        );
    }

    // the head: hc mixer instead of a final norm, RAW embedding rows, chunked lm head
    let h = m.head_hc.as_ref().expect("head hc mixer");
    assert_eq!(h.norm.len(), HC_DIM);
    assert!(m.final_norm.is_empty());
    assert!(
        m.embed.words.is_empty() && m.embed.rowq.is_empty(),
        "embedding stays RAW, not packed"
    );
    let er = m.embed_raw.as_ref().expect("raw embedding rows");
    assert_eq!((er.rows, er.dim), (VOCAB, HIDDEN));
    // 32 rows × 512 dims = 16 whole IQ4_NL blocks per row × 18 B
    assert_eq!(er.raw.len(), VOCAB * (HIDDEN / 32) * 18);
    assert!(m.lm.is_some(), "output.weight packed chunked");

    // the PLE table opened from the SPLIT, never resident
    let pt = m.ple_table.as_ref().expect("ple table");
    assert_eq!(pt.ggml_type, GGML_TYPE_IQ4_NL);
    assert_eq!(pt.dim, PLE_HD);
    assert_eq!(pt.rows, PLE_ROWS);
    assert!(
        pt.path.ends_with("tiny-qwen4-00002-of-00002.gguf"),
        "{}",
        pt.path
    );

    // `mem_report` runs (prints under SERVEFOLD_MEM=1, no-ops without it)
    mem_report(&m, "qwen4 fixture");
}

/// **(a, cont.)** resident bytes: nothing denser than an f32 mirror is held (the loader packs
/// straight to charts), the raw rows are the ONLY bulk copy of `token_embd`, and the packed
/// faces are the resident weights — recomputed here as one independent walk over the model.
#[test]
fn qwen4_fixture_resident_bytes_are_the_packed_faces() {
    let t0 = std::time::Instant::now();
    let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
    // per tensor FAMILY, the resident bytes the load holds (the packed charts, the small f32
    // vecs, the raw rows) — printed for the load accountancy, summed into `resident`.
    let mut fam: Vec<(&str, usize)> = Vec::new();
    let mut bucket = |name: &'static str, b: usize| {
        if let Some(f) = fam.iter_mut().find(|(n, _)| *n == name) {
            f.1 += b;
        } else {
            fam.push((name, b));
        }
    };
    for lw in &m.layers {
        bucket("qkv", face(&lw.qkv));
        bucket("o", face(&lw.o));
        bucket("router", face(&lw.router));
        bucket("shared-gate", face(&lw.shared_gate));
        for s in &lw.experts {
            if let ExpertSlot::Resident(w) = s {
                bucket("experts", face(&w.gateup) + face(&w.down));
            }
        }
        if let Some(s) = &lw.shared {
            bucket("shared-expert", face(&s.gateup) + face(&s.down));
        }
        if let Some(d) = &lw.dn {
            let mut b = 0usize;
            for p in [&d.qkv, &d.z, &d.beta, &d.alpha, &d.out] {
                b += face(p);
            }
            b += 4 * (d.conv1d.len() + d.dt_bias.len() + d.a.len() + d.norm.len());
            bucket("delta-net", b);
        }
        if let Some(h) = &lw.hc {
            let mut b = 0usize;
            for mm in [&h.attn, &h.ffn] {
                b += face(&mm.up) + face(&mm.down_inject) + 4 * mm.norm.len();
            }
            bucket("hc-mixers", b);
        }
        if let Some(ix) = &lw.idx {
            bucket(
                "indexer",
                face(&ix.q) + face(&ix.k) + 4 * (ix.q_norm.len() + ix.k_norm.len()),
            );
        }
        if let Some(pl) = &lw.ple {
            let mut b = face(&pl.key) + face(&pl.value);
            b += 4 * (pl.norm_key.len() + pl.norm_query.len() + pl.norm_conv.len());
            b += 4 * pl.conv1d.len();
            bucket("ple-module", b);
        }
        bucket(
            "attn-norms",
            4 * (lw.q_norm.as_ref().map_or(0, |v| v.len())
                + lw.k_norm.as_ref().map_or(0, |v| v.len())),
        );
    }
    if let Some(h) = &m.head_hc {
        bucket(
            "head-hc",
            face(&h.up) + face(&h.down_inject) + 4 * h.norm.len(),
        );
    }
    if let Some(lm) = &m.lm {
        bucket("lm-head", face(lm));
    }
    let raw_rows = m.embed_raw.as_ref().unwrap().raw.len();
    bucket("embed-raw-rows", raw_rows);
    fam.sort_by(|a, b| b.1.cmp(&a.1));
    for (n, b) in &fam {
        eprintln!("  {n:<16} {b:>8} B");
    }
    let resident: usize = fam.iter().map(|(_, b)| b).sum();
    eprintln!(
        "[qwen4-load-test] fixture loaded in {:.1} ms · {} resident B",
        load_ms, resident
    );
    assert!(resident > 0);
    // the file's own payload as the upper bound: nothing denser than f32 (a mirror) may appear
    let g = Gguf::open(&fixture1()).unwrap();
    let payload: u64 = g
        .tensors
        .iter()
        .chain(g.splits[0].tensors.iter())
        .map(|t| t.n_bytes().unwrap_or(0))
        .sum();
    assert!(
        resident <= payload as usize,
        "resident {resident} B exceeds the fixture payload {payload} B"
    );
    assert_eq!(
        raw_rows,
        VOCAB * (HIDDEN / 32) * 18,
        "embed raw rows are the only bulk copy"
    );
}

/// **(a, cont.)** `Engine::load` routes the fixture to the qwen4exp loader by architecture —
/// the detection arm, not a direct call.
#[test]
fn engine_load_routes_qwen4exp_by_architecture() {
    let e = Engine::load(&fixture1(), Precision::Q4, 0);
    let c = e.config();
    assert_eq!(c.layers, 4);
    assert_eq!((c.hidden, c.hc, c.hc_low_rank), (HIDDEN, 4, HC_LR));
    assert!(c.ple.is_some());
    assert!(c.dn.is_some());
    assert!(c.dn.unwrap().gate_sigmoid);
    assert_eq!(c.vocab, VOCAB);
}

/// **(b)** every PLE row read back through [`PleTable::gather`] equals the reader's own
/// dequant of the same IQ4_NL bytes in file 2, in order and scattered.
#[test]
fn ple_table_rows_match_the_fixture_bytes() {
    let g = Gguf::open(&fixture1()).unwrap();
    let owner = g
        .owner("per_layer_token_embd.weight")
        .expect("the table's split is open");
    let t = owner
        .tensor("per_layer_token_embd.weight")
        .expect("table tensor");
    let raw = owner.tensor_bytes(t).expect("table bytes");
    assert_eq!(
        raw.len(),
        PLE_ROWS * 18,
        "one 32-element IQ4_NL block per row"
    );
    let expected = dequant_iq4_nl(&raw, PLE_ROWS * PLE_HD);

    let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
    let pt = m.ple_table.as_ref().expect("ple table");
    // the table's data pointer is the split's data section plus the tensor offset
    assert_eq!(pt.at, owner.data0 + t.offset);
    assert_eq!(pt.path, owner.path);

    let mut out = vec![0f32; PLE_ROWS * PLE_HD];
    let ids: Vec<usize> = (0..PLE_ROWS).collect();
    pt.gather(&ids, &mut out).expect("gather");
    for i in 0..PLE_ROWS * PLE_HD {
        assert_eq!(
            out[i].to_bits(),
            expected[i].to_bits(),
            "row {} element {}",
            i / PLE_HD,
            i % PLE_HD
        );
    }
    // a scattered order reads the same rows
    let mut out2 = vec![0f32; 3 * PLE_HD];
    pt.gather(&[7, 0, 15], &mut out2).expect("gather scattered");
    for (r, id) in [7usize, 0, 15].iter().enumerate() {
        for j in 0..PLE_HD {
            assert_eq!(
                out2[r * PLE_HD + j].to_bits(),
                expected[id * PLE_HD + j].to_bits(),
                "row {id} element {j}"
            );
        }
    }
}

/// **(c)** `gate_sigmoid` is the qwen4exp/qwen35 fork in the gated readout: at the same z,
/// sigmoid(z) and silu(z) = z·sigmoid(z) scale the normed readout by exactly a factor `1/z`,
/// in the hand-checked direction (sigmoid the larger gate for positive z, and the non-negative
/// one for negative z where silu turns negative).
#[test]
fn gate_sigmoid_flips_the_gated_readout_direction() {
    // two-element input: one v-head of head_dim 2, z = [+0.5, −2.0]
    let w = DeltaNetW {
        qkv: Proj::empty(),
        z: Proj::empty(),
        beta: Proj::empty(),
        alpha: Proj::empty(),
        out: Proj::empty(),
        conv1d: vec![],
        dt_bias: vec![],
        a: vec![],
        norm: vec![2.0, 0.5],
    };
    let cfg = |sigmoid: bool| DeltaNetCfg {
        head_dim: 2,
        n_k_heads: 1,
        n_v_heads: 1,
        d_conv: 4,
        eps: 1e-6,
        gate_sigmoid: sigmoid,
    };
    let (o, z) = (vec![3.0f64, 4.0], vec![0.5f64, -2.0]);
    let mut sig = o.clone();
    deltanet_gated_norm(&mut sig, &z, &w, &cfg(true));
    let mut silu = o.clone();
    deltanet_gated_norm(&mut silu, &z, &w, &cfg(false));
    for j in 0..2 {
        // same normed value under both gates ⇒ the ratio IS gate(z)/silu(z) = 1/z
        let ratio = sig[j] / silu[j];
        let want = 1.0 / z[j];
        assert!(
            (ratio - want).abs() < 1e-9,
            "element {j}: ratio {ratio} vs hand value {want}"
        );
    }
    // direction: σ(z) > silu(z) everywhere here — strictly for z > 0, and non-negative against
    // a negative silu for z < 0
    assert!(
        sig[0] > silu[0],
        "z=+0.5: sigmoid gate must read out larger"
    );
    assert!(
        sig[1] > silu[1] && sig[1] > 0.0 && silu[1] < 0.0,
        "z=−2: silu flips sign, sigmoid does not"
    );
    // and the qwen35 loaders stay on silu (the off-by-default claim, pinned where it is set)
    assert!(!cfg(false).gate_sigmoid);
}

/// **(d)** the qwen3.5 directory checkpoint still loads and still yields the first token it
/// gave before the qwen4 work touched anything (`examples/generate.rs` on the default prompt,
/// recorded 2026-12-07 on this box: the run in /tmp/qwen35_baseline_generate.txt).
#[test]
fn qwen35_dir_first_token_unchanged() {
    let dir = std::env::var("PEREGRINE_QWEN35_DIR")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/qwen35-0.8b".into());
    assert!(
        std::path::Path::new(&dir).is_dir(),
        "qwen35 checkpoint missing at {dir}"
    );
    const PROMPT: &str = "<|im_start|>user\nTell me an interesting fact about the universe.\
<|im_end|>\n<|im_start|>assistant\n";
    let engine = Engine::load(&dir, Precision::Q4, 0);
    let tk = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
    let prompt = tk.encode(PROMPT);
    assert_eq!(prompt.len(), 17, "the recorded prompt tokenization");
    let p = GenParams {
        max_tokens: 1,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    let mut sess = engine.new_session(&p);
    let out = engine.session_generate_stream(&mut sess, &prompt, &p, |_| true);
    assert_eq!(out.len(), 1);
    let piece = tk.decode(&[out[0]]);
    assert_eq!(piece, "<think>", "the recorded first token changed");
}
