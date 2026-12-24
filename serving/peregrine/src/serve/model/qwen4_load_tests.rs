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
use crate::serve::gguf::{
    dequant_iq4_nl, GVal, Gguf, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    GGML_TYPE_PQ2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use crate::serve::{Engine, GenParams, Precision, Tokenizer};
use nous::gpu::simt::Carrier;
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

/// The measured residency walk over a loaded model: per tensor FAMILY, the bytes the load
/// holds — the packed charts (`Proj::face_bytes` summed), the small f32 vecs at 4 B per
/// element, the raw embedding rows. The SAME bucketing the loader's `LoadResidency` reports
/// per layer and the table projection below predicts, so all three agree by construction.
fn measured_family_bytes(m: &Model) -> Vec<(&'static str, usize)> {
    let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
    let mut fam: Vec<(&'static str, usize)> = Vec::new();
    let mut bucket = |name: &'static str, b: usize| {
        if b == 0 {
            return; // an absent module (no shared expert, no indexer) must not appear as a row
        }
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
    if let Some(er) = &m.embed_raw {
        bucket("embed-raw-rows", er.raw.len());
    }
    fam.sort_by_key(|x| std::cmp::Reverse(x.1));
    fam
}

/// **(a, cont.)** resident bytes: nothing denser than an f32 mirror is held (the loader packs
/// straight to charts), the raw rows are the ONLY bulk copy of `token_embd`, and the packed
/// faces are the resident weights — recomputed here as one independent walk over the model.
#[test]
fn qwen4_fixture_resident_bytes_are_the_packed_faces() {
    let t0 = std::time::Instant::now();
    let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let fam = measured_family_bytes(&m);
    for (n, b) in &fam {
        eprintln!("  {n:<16} {b:>8} B");
    }
    let resident: usize = fam.iter().map(|(_, b)| b).sum();
    eprintln!(
        "[qwen4-load-test] fixture loaded in {:.1} ms · {} resident B",
        load_ms, resident
    );
    let raw_rows = m.embed_raw.as_ref().unwrap().raw.len();
    assert!(resident > 0);
    // The file payload is NO LONGER an upper bound: file-precision serving keeps Q8_0/Q6_K/Q5_K
    // families on the f16 row chart (2 B/weight), which exceeds their file bytes — the deliberate
    // price of serving the file's own precision without native Q8_0/Q6_K/Q5_K row kernels (the
    // handoff note). The byte-exact residency pin is
    // `qwen4_fixture_residency_projection_matches_the_measured_walk`, which prices every family
    // the way `pack_serve` packs it.
    assert_eq!(
        raw_rows,
        VOCAB * (HIDDEN / 32) * 18,
        "embed raw rows are the only bulk copy"
    );
}

/// **NO WEIGHT VALUE IS FORMED WHERE THE AS-STORED FACE SERVES** (Orca item 523, the owner's
/// law: quantized weights are never loaded into another quantization and nothing dequantizes on
/// the serving path). A serving load of the fixture forms NO `Q8_0` and NO `Q6_K` element — every
/// such tensor is cut from the file's own bytes as the native face — and NO `IQ4_NL` element: the
/// embedding stays raw rows and the PLE table stays on disk. It forms exactly the elements of the
/// tensors that take the f16 row chart or the role chart, each once, whole: the `F32`/`BF16`
/// tensors and the `Q4_K` `ffn_down_exps` (the role chart; the passthrough is gate/up only). The
/// reference load (`mirror = true`) forms every packed tensor once — the verbatim oracle it must
/// serve — and still leaves the raw rows raw.
#[test]
fn native_faces_dequantize_nothing_at_load() {
    use crate::serve::gguf::{
        dequant_formed_take, ggml_type_name, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    };
    let g = Gguf::open(&fixture1()).expect("open fixture 1");
    // the trunk the loader keeps: the MTP draft block (`blk.<layers>.nextn.*`) is skipped by design
    let blocks = g.meta_i64("qwen4exp.block_count").unwrap() as usize;
    let trunk = blocks - g.meta_i64("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
    let skipped = format!("blk.{trunk}.");
    // what a SERVING load forms, per type, by the loader's own rule for each trunk tensor:
    // the native-able types (Q8_0/Q5_K/Q6_K) and the Q4_K gate/up experts (the passthrough)
    // form nothing; the raw embedding rows form nothing; everything else forms once, whole.
    let native = |ty: u32| matches!(ty, GGML_TYPE_Q8_0 | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K);
    let passthrough = |name: &str, ty: u32| {
        ty == GGML_TYPE_Q4_K && (name.contains("ffn_gate_exps") || name.contains("ffn_up_exps"))
    };
    let mut file = std::collections::BTreeMap::<u32, u64>::new();
    let mut expected = std::collections::BTreeMap::<u32, u64>::new();
    for t in &g.tensors {
        if t.name.starts_with(&skipped) {
            continue;
        }
        let (ty, n) = (t.ggml_type, t.n_elements());
        *file.entry(ty).or_insert(0) += n;
        if !native(ty) && t.name != "token_embd.weight" && !passthrough(&t.name, ty) {
            *expected.entry(ty).or_insert(0) += n;
        }
    }
    assert!(file.contains_key(&GGML_TYPE_Q8_0) && file.contains_key(&GGML_TYPE_Q6_K));
    // token_embd is IQ4_NL in the fixture: raw rows, never dequantized at load
    assert_eq!(file[&GGML_TYPE_IQ4_NL], 32 * 512);
    // the passthrough experts are on the file: the pin below would be vacuous without them
    assert!(expected.get(&GGML_TYPE_Q4_K).copied().unwrap_or(0) < file[&GGML_TYPE_Q4_K]);

    dequant_formed_take();
    let _served = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
    let formed = dequant_formed_take();
    for (ty, n) in &formed {
        eprintln!("  formed at load: {} {n} elements", ggml_type_name(*ty));
    }
    for ty in [
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_NL,
    ] {
        assert_eq!(
            formed.get(&ty).copied().unwrap_or(0),
            0,
            "{}: the native face is the file's own bytes — a serving load forms none of it",
            ggml_type_name(ty)
        );
    }
    assert_eq!(
        formed, expected,
        "a serving load dequantizes exactly the tensors that take a chart or an f16 row, each once, whole"
    );

    dequant_formed_take();
    let _reference = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, true);
    let mirror = dequant_formed_take();
    // the raw rows are raw in the reference load too: the embedding is not a packed tensor there
    assert_eq!(mirror.get(&GGML_TYPE_IQ4_NL).copied().unwrap_or(0), 0);
    file.remove(&GGML_TYPE_IQ4_NL);
    assert_eq!(
        mirror, file,
        "the reference load forms every packed tensor once, verbatim, and leaves the raw rows raw"
    );
}

/// Walk a GGUF v3 header to its tensor directory and return, per tensor name, the byte offset of
/// its `type` field (header parsing only — the same reader rules `Gguf::open` applies).
fn gguf_tensor_type_offsets(bytes: &[u8]) -> std::collections::BTreeMap<String, usize> {
    assert_eq!(&bytes[..4], b"GGUF", "magic");
    let mut p = 4usize;
    let u32at = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bytes[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let u64at = |p: &mut usize| -> u64 {
        let v = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v
    };
    fn skip_str(bytes: &[u8], p: &mut usize) -> String {
        let n = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap()) as usize;
        *p += 8;
        let s = String::from_utf8_lossy(&bytes[*p..*p + n]).into_owned();
        *p += n;
        s
    }
    fn skip_val(bytes: &[u8], p: &mut usize, vt: u32) {
        let rd_u32 = |p: &mut usize| u32::from_le_bytes(bytes[*p..*p + 4].try_into().unwrap());
        let rd_u64 = |p: &mut usize| u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap());
        match vt {
            0 | 1 | 7 => *p += 1,
            2 | 3 => *p += 2,
            4..=6 => *p += 4,
            8 => {
                skip_str(bytes, p);
            }
            9 => {
                let et = rd_u32(p);
                *p += 4;
                let n = rd_u64(p);
                *p += 8;
                for _ in 0..n {
                    skip_val(bytes, p, et);
                }
            }
            10..=12 => *p += 8,
            other => panic!("ggml kv type {other}"),
        }
    }
    let _version = u32at(&mut p);
    let n_tensors = u64at(&mut p);
    let n_kv = u64at(&mut p);
    for _ in 0..n_kv {
        let _key = skip_str(bytes, &mut p);
        let vt = u32at(&mut p);
        skip_val(bytes, &mut p, vt);
    }
    let mut out = std::collections::BTreeMap::new();
    for _ in 0..n_tensors {
        let name = skip_str(bytes, &mut p);
        let n_dims = u32at(&mut p);
        p += 8 * n_dims as usize;
        let ty_off = p;
        p += 4;
        p += 8; // the offset field
        out.insert(name, ty_off);
    }
    out
}

/// **A STORED TYPE WITH NO AS-STORED FORM IS REFUSED BY NAME — never dequantized and re-charted**
/// (the owner law of Orca item 523; the owner's ruling on PR 104, the basis-derived list of Orca
/// item 700). The fixture carries none of the refused types, so the refusal is asserted on a copy
/// of it whose `blk.0.ffn_gate_exps.weight` directory entry is retyped (one `u32` in the header;
/// the bytes are never read): `refused_as_stored` names it on the directory alone, the loader
/// returns `Err` naming the tensor and the type before any weight is read, the reference load
/// refuses it too, and `refuse_rechart` refuses it at the chart branch. One test per type is
/// generated below.
fn assert_refused_type(ty: u32, type_name: &str) {
    let dir = std::env::temp_dir().join(format!(
        "item700-refused-{type_name}-{}-{ty}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let cleanup = |d: &std::path::Path| {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let _ = std::fs::remove_file(e.path());
            }
        }
        let _ = std::fs::remove_dir(d);
    };
    // the untouched fixture: nothing refused, by the directory alone
    let g = Gguf::open(&fixture1()).expect("open fixture 1");
    assert_eq!(
        refused_as_stored(&g),
        None,
        "the fixture has no refused type"
    );
    // the retyped copy: file 2 verbatim beside it (the PLE table stays IQ4_NL — a row read, not refused)
    let f1 = std::fs::read(fixture1()).expect("read fixture 1");
    let f2 =
        std::fs::read(fixtures().join("tiny-qwen4-00002-of-00002.gguf")).expect("read fixture 2");
    let offs = gguf_tensor_type_offsets(&f1);
    let ty_off = *offs
        .get("blk.0.ffn_gate_exps.weight")
        .expect("the fixture names the gate experts tensor");
    assert_eq!(
        u32::from_le_bytes(f1[ty_off..ty_off + 4].try_into().unwrap()),
        GGML_TYPE_Q4_K,
        "the fixture's gate experts are Q4_K (the passthrough type)"
    );
    let mut f1 = f1;
    f1[ty_off..ty_off + 4].copy_from_slice(&ty.to_le_bytes());
    let p1 = dir.join("tiny-qwen4-00001-of-00002.gguf");
    let p2 = dir.join("tiny-qwen4-00002-of-00002.gguf");
    std::fs::write(&p1, &f1).expect("write the retyped copy");
    std::fs::write(&p2, &f2).expect("write file 2");
    // the directory alone names it
    let g2 = Gguf::open(p1.to_string_lossy().as_ref()).expect("open the retyped copy");
    assert_eq!(
        refused_as_stored(&g2),
        Some(("blk.0.ffn_gate_exps.weight", ty))
    );
    // the loader refuses the whole file by name, before a weight byte is read
    let err = load_model_qwen4exp_gguf_with_profile(
        p1.to_string_lossy().as_ref(),
        Carrier::Q4,
        false,
        None,
        None,
    )
    .err()
    .unwrap_or_else(|| panic!("a {type_name} tensor must be refused by name"));
    for needle in [
        "REFUSED",
        type_name,
        "blk.0.ffn_gate_exps.weight",
        "as-stored",
    ] {
        assert!(err.contains(needle), "refusal {err:?} must name {needle:?}");
    }
    eprintln!("refusal ({type_name}): {err}");
    // the reference load refuses too: the mirror is no licence to dequantize a refused type
    assert!(load_model_qwen4exp_gguf_with_profile(
        p1.to_string_lossy().as_ref(),
        Carrier::Q4,
        true,
        None,
        None
    )
    .is_err());
    // and the refusal holds at the chart branch in any build path that would form the weight
    let held = std::panic::catch_unwind(|| refuse_rechart("t.weight", ty));
    assert!(held.is_err(), "refuse_rechart refuses {type_name} by name");
    cleanup(&dir);
}

/// One `#[test]` per refused type: the refusal is per type, by name, not one generic error.
macro_rules! refused_type_tests {
    ($($case:ident: $ty:expr, $name:literal;)*) => {$(
        #[test]
        fn $case() {
            assert_refused_type($ty, $name);
        }
    )*};
}

refused_type_tests! {
    // At v0.5.0 Q3_K is the one packed type no as-stored entry serves: the CPU chart carries
    // Q2_K/Q4_K/Q5_K/Q6_K/Q8_0, and the DP4A table plus the iq4 carrier carry the nine lattice
    // types (the derivation test above is the table). The lattice types' own tests are gone with
    // their refusal.
    q3_k_tensors_are_refused_by_name: GGML_TYPE_Q3_K, "Q3_K";
}

/// **A refused type inside a SPLIT file is refused by name too** (Orca item 700, the review's
/// non-gating finding): the fixture's file 2 holds only the IQ4_NL PLE table. File 1 is copied
/// verbatim (every type in it is served) and the PLE tensor's directory entry in file 2 is
/// retyped Q3_K - one `u32` in the header, the bytes never read - so only
/// `refused_as_stored`'s `g.splits` branch can find it. It does, and the loader refuses the
/// whole split set by name.
#[test]
fn a_refused_type_in_a_split_file_is_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("item700-split-refusal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let cleanup = |d: &std::path::Path| {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let _ = std::fs::remove_file(e.path());
            }
        }
        let _ = std::fs::remove_dir(d);
    };
    let f1 = std::fs::read(fixture1()).expect("read fixture 1");
    let mut f2 =
        std::fs::read(fixtures().join("tiny-qwen4-00002-of-00002.gguf")).expect("read fixture 2");
    let offs = gguf_tensor_type_offsets(&f2);
    let ty_off = *offs
        .get("per_layer_token_embd.weight")
        .expect("file 2 names the PLE table");
    assert_eq!(
        u32::from_le_bytes(f2[ty_off..ty_off + 4].try_into().unwrap()),
        GGML_TYPE_IQ4_NL,
        "the split tensor is IQ4_NL before the retype"
    );
    f2[ty_off..ty_off + 4].copy_from_slice(&GGML_TYPE_Q3_K.to_le_bytes());
    let p1 = dir.join("tiny-qwen4-00001-of-00002.gguf");
    let p2 = dir.join("tiny-qwen4-00002-of-00002.gguf");
    std::fs::write(&p1, &f1).expect("write file 1");
    std::fs::write(&p2, &f2).expect("write the retyped split");
    let g = Gguf::open(p1.to_string_lossy().as_ref()).expect("open the split set");
    assert_eq!(
        refused_as_stored(&g),
        Some(("per_layer_token_embd.weight", GGML_TYPE_Q3_K)),
        "the split's tensor directory alone names the refused type"
    );
    let err = load_model_qwen4exp_gguf_with_profile(
        p1.to_string_lossy().as_ref(),
        Carrier::Q4,
        false,
        None,
        None,
    )
    .err()
    .unwrap_or_else(|| panic!("a refused type in a split must refuse the file by name"));
    for needle in ["REFUSED", "Q3_K", "per_layer_token_embd.weight"] {
        assert!(err.contains(needle), "refusal {err:?} must name {needle:?}");
    }
    cleanup(&dir);
}

/// **The `IQ4_NL` exemption is BY ROLE, not by type** (Orca item 700; the owner's disposition on
/// PR 104): the embedding and the PLE table are the two row-gather tables read through the crate
/// decoder - the audit's OPEN violation 3, whose carrier is the research chat's item 676 - and
/// every other `IQ4_NL` tensor is refused (the packed-weight test above retypes one). Each exempt
/// table logs one stderr line per load, so a load is never silent about the open violation.
#[test]
fn the_iq4_nl_gather_tables_are_exempt_by_role_not_by_type() {
    use crate::serve::gguf::{
        iq4_nl_exempt_log_line, iq4_nl_gather_exempt, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K,
        IQ4_NL_GATHER_TABLES,
    };
    for name in IQ4_NL_GATHER_TABLES {
        assert!(iq4_nl_gather_exempt(name, GGML_TYPE_IQ4_NL), "{name}");
        assert!(
            iq4_nl_gather_exempt(&format!("model.{name}"), GGML_TYPE_IQ4_NL),
            "the exemption is a name suffix: {name}"
        );
    }
    // the same type on a packed weight is not exempt (and the packed-weight test refuses it)
    assert!(!iq4_nl_gather_exempt(
        "blk.0.ffn_gate_exps.weight",
        GGML_TYPE_IQ4_NL
    ));
    // and the exemption is IQ4_NL's alone
    assert!(!iq4_nl_gather_exempt("token_embd.weight", GGML_TYPE_Q4_K));
    assert_eq!(
        iq4_nl_exempt_log_line("token_embd.weight"),
        "IQ4_NL gather table token_embd.weight: read through the crate decoder - open violation 3, carrier item 676"
    );
    // the untouched fixture holds IQ4_NL in both gather tables and is not refused; it loads.
    let g = Gguf::open(&fixture1()).expect("open fixture 1");
    assert_eq!(
        refused_as_stored(&g),
        None,
        "the gather tables are exempt, not refused"
    );
    let _ = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
}

/// **The refusal list is DERIVED from the basis, not typed by hand** (Orca item 700). The probe
/// asks EVERY as-stored serving entry of the pinned basis about each type in the GGUF type table
/// with empty payloads - the CPU chart table's exact and bounded-error row dots, the DP4A table
/// (`Carrier::lattice_of_ggml_type`) and the IQ4 carrier (`lattice_rows`). `Unsupported` is the
/// one answer that means that entry has no family for it, so every other answer (a geometry
/// refusal, an unproven range, a zero-length dot) means the entry serves it from stored blocks.
/// A type served by ANY table is served. A new tag that adds a form flips a probe and this test
/// fails until `REFUSED_AS_STORED` shrinks; one that removes a form fails until it grows.
/// `BASIS_AS_STORED` is held to the same probes, and the chain's native face to the basis.
#[test]
fn refused_as_stored_is_derived_from_the_basis() {
    use crate::serve::gguf::{
        ggml_type_name, BASIS_AS_STORED, GGUF_PACKED_WEIGHT_TYPES, REFUSED_AS_STORED,
    };
    use nous::engine::chart_native::{row_dot_fast, row_dot_native, ActPlan, ChartNativeError};
    use nous::engine::iq4_carrier::{lattice_rows, Q8Activation};
    use nous::engine::MatvecError;
    use nous::gpu::simt::Carrier;
    let empty = ActPlan {
        codes: vec![],
        act_scales: vec![],
        xsums: vec![],
    };
    let act = Q8Activation::quantize(&[1i64; 32]).expect("a 32-wide activation");
    // One probe per as-stored serving entry, by type id.
    let entries: [(&str, Box<dyn Fn(u32) -> bool>); 4] = [
        (
            "row_dot_native",
            Box::new(|t| {
                !matches!(
                    row_dot_native(t, &[], 0, &[], &[], &[], false),
                    Err(ChartNativeError::UnsupportedType { .. })
                )
            }),
        ),
        (
            "row_dot_fast",
            Box::new(|t| {
                !matches!(
                    row_dot_fast(t, &[], 0, &empty, false),
                    Err(ChartNativeError::UnsupportedType { .. })
                )
            }),
        ),
        (
            "dp4a_table",
            Box::new(|t| Carrier::lattice_of_ggml_type(t).is_some()),
        ),
        (
            "iq4_carrier",
            Box::new(|t| {
                !matches!(
                    lattice_rows(t, &[], 0, 0, &act),
                    Err(MatvecError::UnsupportedQuant { .. })
                )
            }),
        ),
    ];
    let serves =
        |t: u32| -> Vec<(&str, bool)> { entries.iter().map(|(name, f)| (*name, f(t))).collect() };
    for &(t, name) in GGUF_PACKED_WEIGHT_TYPES {
        assert_eq!(ggml_type_name(t), name, "the type table's name for {t}");
        let per = serves(t);
        let basis = per.iter().any(|(_, ok)| *ok);
        eprintln!("  {name:<8} {per:?} -> basis serves: {basis}");
        assert_eq!(
            BASIS_AS_STORED.iter().any(|(b, _)| *b == t),
            basis,
            "{name}: BASIS_AS_STORED is stale against the pinned apeiron {per:?}"
        );
        assert_eq!(
            crate::serve::gguf::is_refused_as_stored(t),
            !basis,
            "{name}: REFUSED_AS_STORED must hold exactly the types no native entry serves {per:?}"
        );
        if super::loaders::chain_native_able(t) {
            assert!(
                basis,
                "{name}: the chain's native face must be a subset of the basis's"
            );
        }
    }
    assert_eq!(
        BASIS_AS_STORED.len() + REFUSED_AS_STORED.len(),
        GGUF_PACKED_WEIGHT_TYPES.len(),
        "the two tables partition the type table: no gap, no overlap"
    );
}

/// The probes, entry by entry, so a change in either face is named: the exact face serves the
/// four `family_table` families; the fast face serves Q2_K as stored (it is why Q2_K is not
/// refused) and does not serve Q3_K or Q4_K (Q4_K is the exact face's).
#[test]
fn each_basis_native_entry_serves_only_its_own_families() {
    use crate::serve::gguf::{
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
    use nous::engine::chart_native::{row_dot_fast, row_dot_native, ActPlan, ChartNativeError};
    let empty = ActPlan {
        codes: vec![],
        act_scales: vec![],
        xsums: vec![],
    };
    let exact = |t: u32| {
        !matches!(
            row_dot_native(t, &[], 0, &[], &[], &[], false),
            Err(ChartNativeError::UnsupportedType { .. })
        )
    };
    let fast = |t: u32| {
        !matches!(
            row_dot_fast(t, &[], 0, &empty, false),
            Err(ChartNativeError::UnsupportedType { .. })
        )
    };
    for t in [
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
    ] {
        assert!(exact(t), "row_dot_native serves ggml type {t}");
    }
    for t in [
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
    ] {
        assert!(fast(t), "row_dot_fast serves ggml type {t}");
    }
    assert!(
        !exact(GGML_TYPE_Q2_K),
        "Q2_K is the fast face's, not the exact one"
    );
    assert!(
        !fast(GGML_TYPE_Q4_K),
        "Q4_K is the exact face's, not the fast one"
    );
    assert!(!exact(GGML_TYPE_Q3_K) && !fast(GGML_TYPE_Q3_K));
}

/// **The negative control**: a type the basis serves as stored is NOT refused. `Q2_K` is the
/// finding G2's case (the fast face serves it); `Q4_K` is the exact face's.
#[test]
fn basis_served_types_are_not_refused() {
    use crate::serve::gguf::{is_refused_as_stored, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K};
    for (t, name) in [(GGML_TYPE_Q2_K, "Q2_K"), (GGML_TYPE_Q4_K, "Q4_K")] {
        assert!(
            !is_refused_as_stored(t),
            "{name}: the basis serves it as stored, so REFUSED_AS_STORED must not hold it"
        );
    }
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

// ── the REAL pair: table probe, the residency projection, the qwen4 tokenizer ────────────────

/// File 1 (and 2) of the real pair; `None` off the build box (or override the directory with
/// `PEREGRINE_QWEN4_GGUF`).
fn real_pair() -> Option<(String, String)> {
    let dir = std::env::var("PEREGRINE_QWEN4_GGUF")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/qwen4".into());
    let one = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let two = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    std::path::Path::new(&one).is_file().then_some((one, two))
}

/// The loader's residency arithmetic, run from the TENSOR TABLE alone (metadata-only reads):
/// every packed projection priced the way [`super::loaders::pack_serve`] packs it — finer than
/// the 4-bit chart (F32/F16/BF16/Q8_0/Q5_K/Q6_K) on the f16 row chart at 2 B/weight, everything
/// coarser on the Q4 row chart at 5 B/8 weights — every norm/small vec at 4 B per element, the
/// embedding at its checkpoint bytes; the PLE table and the whole nextn block excluded exactly as
/// the loader excludes them. Pinned against the measured walk on the fixture pair (the next
/// test), so the real pair's projection is the loader's own arithmetic, not a parallel guess.
/// Returns the per-trunk-layer totals and the tail families (head mixer, chunked lm head, raw
/// embedding rows).
fn project_qwen4exp_residency(g: &Gguf) -> (Vec<usize>, Vec<(&'static str, usize)>) {
    let a = g.arch().to_string();
    let mi = |k: &str| g.meta_i64(&format!("{a}.{k}"));
    let hidden = mi("embedding_length").unwrap() as usize;
    let nh = mi("attention.head_count").unwrap() as usize;
    let hd = mi("attention.key_length").unwrap_or((hidden / nh) as i64) as usize;
    let blocks = mi("block_count").unwrap() as usize;
    let nextn = mi("nextn_predict_layers").unwrap_or(0) as usize;
    let layers = blocks - nextn;
    let n_experts = mi("expert_count").unwrap_or(0) as usize;
    let moe_dff = g
        .meta(&format!("{a}.expert_feed_forward_length"))
        .and_then(GVal::as_arr)
        .map(|arr| arr[0].as_i64().unwrap() as usize)
        .or_else(|| mi("expert_feed_forward_length").map(|v| v as usize))
        .unwrap();
    let shared_dff = mi("expert_shared_feed_forward_length").unwrap_or(moe_dff as i64) as usize;
    let hc = mi("hyper_connection.count").unwrap_or(0) as usize;
    let hc_lr = mi("hyper_connection.low_rank").unwrap_or(0) as usize;
    let hc_dim = hc * hidden;
    let dn_hd = mi("ssm.state_size").unwrap_or(128) as usize;
    let n_k = mi("ssm.group_count").unwrap_or(16) as usize;
    let n_v = mi("ssm.time_step_rank").unwrap_or(16) as usize;
    let key_dim = n_k * dn_hd;
    let value_dim = n_v * dn_hd;
    let kv_dim = 2 * key_dim + value_dim; // `DeltaNetCfg::conv_dim`
    let interval = mi("full_attention_interval").unwrap_or(4) as usize;
    let recurrent_arr: Option<Vec<bool>> = g
        .meta(&format!("{a}.attention.recurrent_layers"))
        .and_then(GVal::as_arr)
        .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(1) != 0).collect());
    let is_recurrent = |l: usize| match &recurrent_arr {
        Some(v) => v[l],
        None => !(l + 1).is_multiple_of(interval),
    };
    let ple_layers: Vec<usize> = g
        .meta(&format!("{a}.ple.layers"))
        .and_then(GVal::as_arr)
        .map(|arr| arr.iter().map(|v| v.as_i64().unwrap() as usize).collect())
        .unwrap_or_default();

    let elems = |name: &str| -> usize { g.tensor(name).map_or(0, |t| t.n_elements() as usize) };
    // The resident bytes of ONE Q4 row chart exactly as `row_chart_of` lays it out: `rowq`
    // m·k/2 code bytes + `dfr`/`lofr` m·k/32 scale bytes each — `5·elems/8` total (the pack
    // kernel's own "5.0 streamed bits/weight"), for `k` the WIDTH the loader's pack call
    // passes and m = elems/k. `chart_bytes` (the planner's roofline formula) prices the
    // traffic stream and stays with the planner; this projection must match the HEAP, which
    // `Proj::face_bytes` sums — the fixture cross-check below pins the two.
    let chart = |k: usize, elems: usize| -> usize {
        assert!(
            k.is_multiple_of(32) && elems.is_multiple_of(k),
            "q4 chart: width {k} vs {elems} elems"
        );
        5 * elems / 8
    };
    // `pack_serve`'s finer-than-chart decision, mirrored from the TENSOR TABLE: a ggml type
    // finer than the 4-bit row chart serves on the f16 row chart — 2 B/weight, no scale
    // sidecars (`f16_row_proj`). Everything coarser takes the Q4 chart above. Without this the
    // projection priced the f16-served families at 0.625 B/weight and under-shot the measured
    // walk by ~3.2x on every Q8_0/Q6_K/Q5_K family (the 2026-12-08 fixture pin caught it).
    let serves_f16 = |name: &str| -> bool {
        use crate::serve::gguf::{
            GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
            GGML_TYPE_Q8_0,
        };
        matches!(
            g.tensor(name).map(|t| t.ggml_type),
            Some(
                GGML_TYPE_F32
                    | GGML_TYPE_F16
                    | GGML_TYPE_BF16
                    | GGML_TYPE_Q8_0
                    | GGML_TYPE_Q5_K
                    | GGML_TYPE_Q6_K
            )
        )
    };
    let served = |name: &str, k: usize, elems: usize| -> usize {
        use crate::serve::gguf::{block_geom, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
        // SERVING (mirror=false) native faces first: a native-able type serves on its OWN
        // block bytes — `native_face_proj` keeps them verbatim, `m·(k/qk)·bb` B, no sidecars
        // (5.5/6.6/8.5 bits/weight). The reference load serves the verbatim f32 mirror
        // instead, but these pins price the SERVED walk.
        if matches!(
            g.tensor(name).map(|t| t.ggml_type),
            Some(GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_Q8_0)
        ) {
            let ty = g.tensor(name).map(|t| t.ggml_type).unwrap();
            let (qk, bb) = block_geom(ty).expect("native-able types have block geometry");
            (elems / k) * (k / qk) * bb
        } else if serves_f16(name) {
            2 * elems
        } else {
            chart(k, elems)
        }
    };
    let mut fam: Vec<(&'static str, usize)> = Vec::new();
    fn add(fam: &mut Vec<(&'static str, usize)>, name: &'static str, b: usize) {
        if b == 0 {
            return;
        }
        if let Some(f) = fam.iter_mut().find(|(n, _)| *n == name) {
            f.1 += b;
        } else {
            fam.push((name, b));
        }
    }
    let total = |fam: &[(&'static str, usize)]| fam.iter().map(|(_, b)| *b).sum::<usize>();

    let mut per_layer = Vec::with_capacity(layers);
    for l in 0..layers {
        let before = total(&fam);
        let p = format!("blk.{l}.");
        // hc mixers, every layer: up packs width hc_lr, down_inject width hc_dim
        for nm in ["hc_attn", "hc_ffn"] {
            let up = elems(&format!("{p}{nm}_up.weight"));
            let down = elems(&format!("{p}{nm}_down_inject.weight"));
            assert!(
                up % hc_lr == 0 && down % hc_dim == 0,
                "{p}{nm}: hc ne vs hc_lr/hc_dim"
            );
            add(
                &mut fam,
                "hc-mixers",
                served(&format!("{p}{nm}_up.weight"), hc_lr, up)
                    + served(&format!("{p}{nm}_down_inject.weight"), hc_dim, down)
                    + 4 * elems(&format!("{p}{nm}_norm.weight")),
            );
        }
        if is_recurrent(l) {
            let qkvz = elems(&format!("{p}attn_qkv_gate.weight"));
            assert!(qkvz % hidden == 0 && qkvz > kv_dim * hidden, "{p}qkv_gate");
            let ba = elems(&format!("{p}ssm_beta_alpha.weight"));
            assert!(ba == 2 * n_v * hidden, "{p}ssm_beta_alpha");
            let out_e = elems(&format!("{p}ssm_out.weight"));
            add(
                &mut fam,
                "delta-net",
                served(&format!("{p}attn_qkv_gate.weight"), hidden, kv_dim * hidden)
                    + served(&format!("{p}attn_qkv_gate.weight"), hidden, qkvz - kv_dim * hidden) // z: the rows past qkv
                    + 2 * served(&format!("{p}ssm_beta_alpha.weight"), hidden, ba / 2) // beta, alpha
                    + served(&format!("{p}ssm_out.weight"), value_dim, out_e)
                    + 4 * (elems(&format!("{p}ssm_conv1d.weight"))
                        + elems(&format!("{p}ssm_dt.bias"))
                        + elems(&format!("{p}ssm_a"))
                        + elems(&format!("{p}ssm_norm.weight"))),
            );
        } else {
            let q = elems(&format!("{p}attn_q.weight"));
            let k = elems(&format!("{p}attn_k.weight"));
            let v = elems(&format!("{p}attn_v.weight"));
            let oe = elems(&format!("{p}attn_output.weight"));
            add(
                &mut fam,
                "qkv",
                served(&format!("{p}attn_q.weight"), hidden, q + k + v),
            );
            add(
                &mut fam,
                "o",
                served(&format!("{p}attn_output.weight"), nh * hd, oe),
            );
            add(
                &mut fam,
                "attn-norms",
                4 * (elems(&format!("{p}attn_q_norm.weight"))
                    + elems(&format!("{p}attn_k_norm.weight"))),
            );
            let iq = elems(&format!("{p}indexer.q_proj.weight"));
            if iq > 0 {
                let ik = elems(&format!("{p}indexer.k_proj.weight"));
                add(
                    &mut fam,
                    "indexer",
                    served(&format!("{p}indexer.q_proj.weight"), hidden, iq)
                        + served(&format!("{p}indexer.k_proj.weight"), hidden, ik)
                        + 4 * (elems(&format!("{p}indexer.q_norm.weight"))
                            + elems(&format!("{p}indexer.k_norm.weight"))),
                );
            }
        }
        let router_e = elems(&format!("{p}ffn_gate_inp.weight"));
        add(
            &mut fam,
            "router",
            served(&format!("{p}ffn_gate_inp.weight"), hidden, router_e),
        );
        let gate_e = elems(&format!("{p}ffn_gate_exps.weight"));
        if gate_e > 0 {
            let up_e = elems(&format!("{p}ffn_up_exps.weight"));
            let down_e = elems(&format!("{p}ffn_down_exps.weight"));
            assert!(
                gate_e == n_experts * hidden * moe_dff
                    && up_e == gate_e
                    && down_e == n_experts * moe_dff * hidden,
                "{p}experts: {gate_e}/{up_e}/{down_e} vs {n_experts}·{hidden}·{moe_dff}"
            );
            // the gateup slab NEVER serves f16: the loader packs it as the file's own Q4_K
            // passthrough chart when the file is Q4_K (same 5 B/8 weights) and as the Q4 role
            // chart otherwise — only the down slab takes the finer-than-chart f16 face
            let per = chart(hidden, (gate_e + up_e) / n_experts)
                + served(
                    &format!("{p}ffn_down_exps.weight"),
                    moe_dff,
                    down_e / n_experts,
                );
            add(&mut fam, "experts", per * n_experts);
        }
        let sh = elems(&format!("{p}ffn_gate_shexp.weight"));
        if sh > 0 {
            let shu = elems(&format!("{p}ffn_up_shexp.weight"));
            let shd = elems(&format!("{p}ffn_down_shexp.weight"));
            add(
                &mut fam,
                "shared-expert",
                served(&format!("{p}ffn_gate_shexp.weight"), hidden, sh + shu)
                    + served(&format!("{p}ffn_down_shexp.weight"), shared_dff, shd),
            );
        }
        let shg = elems(&format!("{p}ffn_gate_inp_shexp.weight"));
        if shg > 0 {
            add(
                &mut fam,
                "shared-gate",
                served(&format!("{p}ffn_gate_inp_shexp.weight"), hidden, shg),
            );
        }
        per_layer.push(total(&fam) - before);
    }
    // the PLE module, on its block(s) — a module, not the table (which stays file-backed)
    for &l in &ple_layers {
        if l >= layers {
            continue;
        }
        let p = format!("blk.{l}.");
        let key = elems(&format!("{p}ple_key.weight"));
        if key == 0 {
            continue;
        }
        let value = elems(&format!("{p}ple_value.weight"));
        add(
            &mut fam,
            "ple-module",
            served(&format!("{p}ple_key.weight"), hidden, key)
                + served(&format!("{p}ple_value.weight"), hidden, value)
                + 4 * (elems(&format!("{p}ple_norm_key.weight"))
                    + elems(&format!("{p}ple_norm_query.weight"))
                    + elems(&format!("{p}ple_norm_conv.weight"))
                    + elems(&format!("{p}ple_conv1d.weight"))),
        );
    }
    // the head: hc mixer, chunked lm head (packed at Q4 REGARDLESS of the model carrier), raw rows
    let up = elems("output_hc_up.weight");
    let down = elems("output_hc_down.weight");
    assert!(up % hc_lr == 0 && down % hc_dim == 0, "output_hc ne");
    add(
        &mut fam,
        "head-hc",
        served("output_hc_up.weight", hc_lr, up)
            + served("output_hc_down.weight", hc_dim, down)
            + 4 * elems("output_hc_norm.weight"),
    );
    // the head's rows are cfg.vocab — the FILE's own output.weight, not the embedding table's
    // (the real file: 151 936 embedding rows vs a 248 320-row head)
    add(
        &mut fam,
        "lm-head",
        served("output.weight", hidden, elems("output.weight")),
    );
    add(
        &mut fam,
        "embed-raw-rows",
        g.tensor("token_embd.weight")
            .map_or(0, |t| t.n_bytes().unwrap_or(0)) as usize,
    );
    fam.sort_by_key(|x| std::cmp::Reverse(x.1));
    (per_layer, fam)
}

/// The projection IS the loader's arithmetic, pinned: on the fixture pair it must equal the
/// measured walk family-for-family — that is the license for trusting it on the real pair.
#[test]
fn qwen4_fixture_residency_projection_matches_the_measured_walk() {
    let g = Gguf::open(&fixture1()).unwrap();
    let (_, mut proj) = project_qwen4exp_residency(&g);
    proj.sort_by_key(|x| std::cmp::Reverse(x.1));
    let measured =
        measured_family_bytes(&load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false));
    assert_eq!(proj, measured, "table projection vs measured walk");
}

/// The REAL pair through the reader: header table, per-type counts (every type in the reader's
/// dequant set), the per-layer layout at the three distinct blocks, the expert tensors and their
/// slab arithmetic, the split PLE table, the dropped nextn block — and the residency projection
/// against the measured anchors of the 2026-12-08 file-precision walk (31,779,142,400 B resident
/// through block 32; 39,819,694,592 B total resident / 40,713,273,344 B peak; the fresh-tree
/// runs, /home/ctown-admin/factory/qwen4-gen-probe.log).
#[test]
fn qwen4_real_pair_probe_and_residency() {
    let Some((one, _two)) = real_pair() else {
        eprintln!("skipping: the real Qwen4 pair is not on this machine");
        return;
    };
    let g = Gguf::open(&one).expect("open real file 1");
    assert_eq!(g.arch(), "qwen4exp");
    let mi = |k: &str| g.meta_i64(&format!("qwen4exp.{k}"));
    let kv_usize = |k: &str| mi(k).unwrap() as usize;
    let arr = |k: &str| -> Vec<u64> {
        g.meta(&format!("qwen4exp.{k}"))
            .and_then(GVal::as_arr)
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(0) as u64).collect())
            .unwrap_or_default()
    };
    let fmt_arr = |v: &[u64]| -> String {
        let head: Vec<String> = v.iter().take(8).map(|x| x.to_string()).collect();
        if v.len() > 8 {
            format!("[{}, … {}]", head.join(", "), v.len())
        } else {
            format!("[{}]", head.join(", "))
        }
    };

    eprintln!("== header");
    for (k, v) in [
        ("block_count", kv_usize("block_count").to_string()),
        (
            "nextn_predict_layers",
            kv_usize("nextn_predict_layers").to_string(),
        ),
        ("embedding_length", kv_usize("embedding_length").to_string()),
        (
            "attention.head_count",
            kv_usize("attention.head_count").to_string(),
        ),
        (
            "attention.head_count_kv",
            kv_usize("attention.head_count_kv").to_string(),
        ),
        (
            "attention.key_length",
            kv_usize("attention.key_length").to_string(),
        ),
        (
            "attention.value_length",
            kv_usize("attention.value_length").to_string(),
        ),
        (
            "attention.indexer.head_count",
            kv_usize("attention.indexer.head_count").to_string(),
        ),
        (
            "attention.indexer.key_length",
            kv_usize("attention.indexer.key_length").to_string(),
        ),
        (
            "attention.indexer.top_k",
            kv_usize("attention.indexer.top_k").to_string(),
        ),
        (
            "full_attention_interval",
            kv_usize("full_attention_interval").to_string(),
        ),
        ("expert_count", kv_usize("expert_count").to_string()),
        (
            "expert_used_count",
            kv_usize("expert_used_count").to_string(),
        ),
        (
            "expert_feed_forward_length",
            kv_usize("expert_feed_forward_length").to_string(),
        ),
        (
            "hyper_connection.count",
            kv_usize("hyper_connection.count").to_string(),
        ),
        (
            "hyper_connection.low_rank",
            kv_usize("hyper_connection.low_rank").to_string(),
        ),
        ("ssm.state_size", kv_usize("ssm.state_size").to_string()),
        ("ssm.group_count", kv_usize("ssm.group_count").to_string()),
        (
            "ssm.time_step_rank",
            kv_usize("ssm.time_step_rank").to_string(),
        ),
        ("ssm.inner_size", kv_usize("ssm.inner_size").to_string()),
        (
            "rope.dimension_count",
            kv_usize("rope.dimension_count").to_string(),
        ),
        (
            "rope.freq_base",
            format!("{:e}", g.meta_f64("qwen4exp.rope.freq_base").unwrap()),
        ),
        (
            "split.count",
            g.meta_i64("split.count").unwrap().to_string(),
        ),
        (
            "split.tensors.count",
            g.meta_i64("split.tensors.count").unwrap().to_string(),
        ),
        ("context_length", kv_usize("context_length").to_string()),
        (
            "tokenizer.ggml.model",
            g.meta_str("tokenizer.ggml.model").unwrap().to_string(),
        ),
        (
            "tokenizer.ggml.pre",
            g.meta_str("tokenizer.ggml.pre").unwrap().to_string(),
        ),
    ] {
        eprintln!("  {k:<28} {v}");
    }
    let recurrent = arr("attention.recurrent_layers");
    let marks: String = recurrent
        .iter()
        .map(|&r| if r != 0 { 'D' } else { 'A' })
        .collect();
    eprintln!(
        "  {:<28} {marks} (D delta-net, A attention)",
        "attention.recurrent_layers"
    );
    eprintln!(
        "  {:<28} {}",
        "attention.compress_ratios",
        fmt_arr(&arr("attention.compress_ratios"))
    );
    eprintln!(
        "  {:<28} {}",
        "rope.dimension_sections",
        fmt_arr(&arr("rope.dimension_sections"))
    );
    assert_eq!(
        recurrent.len(),
        kv_usize("block_count"),
        "one flag per block"
    );

    eprintln!("== tensor types");
    let mut types: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for t in g
        .tensors
        .iter()
        .chain(g.splits.iter().flat_map(|s| s.tensors.iter()))
    {
        let name = crate::serve::gguf::ggml_type_name(t.ggml_type);
        *types.entry(name).or_default() += 1;
        match t.ggml_type {
            GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_Q8_0 | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K | GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K
            | GGML_TYPE_IQ1_M | GGML_TYPE_IQ2_S | GGML_TYPE_IQ3_S | GGML_TYPE_IQ3_XXS
            | GGML_TYPE_IQ4_NL | GGML_TYPE_IQ4_XS | GGML_TYPE_PQ2_0 => {}
            other => panic!(
                "{}: ggml type {other} has no dequant in this reader",
                t.name
            ),
        }
    }
    for (name, n) in &types {
        eprintln!("  {name:<8} {n}");
    }

    for b in [0, 3, 40] {
        eprintln!(
            "== blk.{b} ({} tensors)",
            g.tensors
                .iter()
                .filter(|t| t.name.starts_with(&format!("blk.{b}.")))
                .count()
        );
        for t in g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with(&format!("blk.{b}.")))
        {
            eprintln!(
                "  {:<40} ne={:?} {:>7} {} B",
                t.name,
                t.dims,
                crate::serve::gguf::ggml_type_name(t.ggml_type),
                t.n_bytes().unwrap_or(0)
            );
        }
    }

    eprintln!("== experts (the routed MoE slabs)");
    for nm in [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ] {
        if let Some(t) = g.tensor(&format!("blk.0.{nm}")) {
            eprintln!(
                "  blk.0.{nm:<24} ne={:?} {:>7} {} B (one expert = {} B slab)",
                t.dims,
                crate::serve::gguf::ggml_type_name(t.ggml_type),
                t.n_bytes().unwrap_or(0),
                t.n_bytes().unwrap_or(0) / kv_usize("expert_count") as u64
            );
        }
    }

    eprintln!("== the per-layer embedding table (file 2, never resident)");
    assert_eq!(g.splits.len(), 1);
    let pt = &g.splits[0].tensors[0];
    assert_eq!(pt.name, "per_layer_token_embd.weight");
    assert_eq!(pt.ggml_type, GGML_TYPE_IQ4_NL);
    eprintln!(
        "  {} ne={:?} {} {} B",
        pt.name,
        pt.dims,
        crate::serve::gguf::ggml_type_name(pt.ggml_type),
        pt.n_bytes().unwrap_or(0)
    );
    let head_dim = kv_usize("embedding_length_per_layer_input");
    let rows = pt.n_elements() as usize / head_dim;
    let offsets = arr("ple.head_offsets");
    let sizes = arr("ple.head_vocab_sizes");
    let mult = arr("ple.layer_multipliers");
    let ngram = kv_usize("ple.ngram_size");
    let per_ngram = kv_usize("ple.heads_per_ngram");
    eprintln!("  rows {rows} (dim {head_dim}) · ngram {ngram} · heads/ngram {per_ngram}");
    eprintln!("  head_offsets       {}", fmt_arr(&offsets));
    eprintln!("  head_vocab_sizes   {}", fmt_arr(&sizes));
    eprintln!("  layer_multipliers  {}", fmt_arr(&mult));
    assert_eq!(
        (ngram - 1) * per_ngram,
        offsets.len(),
        "the loader's n_heads formula must match the file's table count"
    );
    assert!(
        !mult.is_empty() && mult.len() <= ngram,
        "the loader's multiplier assert"
    );
    let summed: u64 = sizes.iter().sum();
    eprintln!("  sum(head_vocab_sizes) {summed} vs rows {rows}");
    assert!(
        rows >= summed as usize,
        "the table must cover every head's range"
    );

    eprintln!("== residency projection (table arithmetic, Carrier::Q4 charts)");
    let (per_layer, tail) = project_qwen4exp_residency(&g);
    for (l, b) in per_layer.iter().enumerate() {
        let kind = if recurrent[l] != 0 {
            "delta-net"
        } else {
            "attention"
        };
        eprintln!("  blk {l:>2}: {b:>12} B ({kind})");
    }
    let blocks32: usize = per_layer[..=32].iter().sum();
    let full: usize = tail.iter().map(|(_, b)| b).sum(); // tail IS the whole family table
    let gib = (1 << 30) as f64;
    let b32 = blocks32 as f64;
    let fullb = full as f64;
    eprintln!(
        "  blocks 0..=32   {blocks32} B ({:.2} GiB) · measured RSS there 19_707_751_168 B",
        b32 / gib
    );
    eprintln!(
        "  full model      {full} B ({:.2} GiB) · measured total resident 24_877_478_400 B",
        fullb / gib
    );
    for (n, b) in &tail {
        eprintln!("    {n:<16} {b:>10} B");
    }
    assert!(
        b32 > 17.5 * gib && b32 < 19.2 * gib,
        "blocks 0..=32 projection {blocks32} B vs the 18.36 GiB measured RSS through block 32 \
         (2026-12-08 NATIVE-face walk, factory/qwen4-fourprompts6-native.log)"
    );
    assert!(
        fullb > 22.3 * gib && fullb < 24.0 * gib,
        "full projection {full} B vs the 23.17 GiB measured total resident (2026-12-08 \
         NATIVE-face walk, factory/qwen4-fourprompts6-native.log; peak RSS 23.95 GiB)"
    );
}

/// The real pair's tokenizer loads (the unpatched build refused it:
/// `tokenizer.ggml.pre = "qwen4"`) and splits the real prompt the way llama.cpp's qwen4
/// pre-tokenizer does: five pieces, ` Paris` one vocab token — the prompt stays under 12 tokens.
#[test]
fn qwen4_real_tokenizer_loads_and_splits() {
    let Some((one, _)) = real_pair() else {
        eprintln!("skipping: the real Qwen4 pair is not on this machine");
        return;
    };
    let tk = crate::serve::gguf::tokenizer_for(&one);
    let prompt = tk.encode("The capital of France is");
    let pieces: Vec<String> = prompt.iter().map(|&i| tk.decode(&[i])).collect();
    eprintln!("prompt {prompt:?} pieces {pieces:?}");
    assert!(prompt.len() <= 12, "the brief's prompt cap");
    assert_eq!(tk.decode(&prompt), "The capital of France is");
    let paris = tk.encode(" Paris");
    assert_eq!(
        paris.len(),
        1,
        "` Paris` must be one vocab token under qwen4"
    );
    assert_eq!(tk.decode(&paris), " Paris");
}

/// **(e) FILE-PRECISION SERVING — the Q4_K expert passthrough carries the file's own codes.**
/// The 2026-12-07 regression: the loader re-quantized every projection into the min/max 4-bit
/// chart regardless of the file's ggml type, adding ~9% weight RMS over the file's own ~1.5% on
/// these Q4_K experts — and at 35B that error alone flipped the boundary prediction to
/// whitespace (factory/qwen4-ref taps: exact file weights give ` known` with ` Paris` at rank 2;
/// through the chart, a newline at rank 1). The passthrough chart must reproduce the file values
/// through the row-chart decode arithmetic within the two f16 scale folds (~0.05% each).
#[test]
fn qwen4_q4k_expert_passthrough_matches_the_file() {
    let g = Gguf::open(&fixture1()).expect("fixture 1 opens");
    let k = 512usize;
    let per = (32 * k) as u64; // one expert slab: dff·hidden
    let name = "blk.0.ffn_gate_exps.weight";
    let p = crate::serve::model::quant::q4k_passthrough(&g, name, 0, per, k).expect("passthrough");
    let exact = g.dequant_range(name, 0, per).expect("dequant");
    assert_eq!(p.m, 32, "one slab's rows");
    assert!(
        !p.rowq.is_empty() && p.qsub.is_empty(),
        "row-chart faces, no two-level fold"
    );

    // decode the faces the way row_dot does: w = d_b·q + lo_b per 32-group
    let blocks = k / 32;
    let mut worst = 0f64;
    for r in 0..p.m {
        for b in 0..blocks {
            let d = f16_to_f32(p.dfr[r * blocks + b]) as f64;
            let lo = f16_to_f32(p.lofr[r * blocks + b]) as f64;
            for j in 0..16usize {
                let byte = p.rowq[r * (k / 2) + b * 16 + j];
                for (q, lane) in [
                    (u16::from(byte & 0xF), 0usize),
                    (u16::from(byte >> 4), 16usize),
                ] {
                    let w = d * f64::from(q) + lo;
                    let idx = r * k + b * 32 + j + lane;
                    let rel =
                        (w - f64::from(exact[idx])).abs() / f64::from(exact[idx]).abs().max(1e-3);
                    worst = worst.max(rel);
                }
            }
        }
    }
    assert!(
        worst < 2e-2,
        "passthrough reconstruction off the file by {worst} relative — the chart must carry the \
         file's own codes, not re-quantize them"
    );
}
