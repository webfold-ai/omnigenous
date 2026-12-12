//! **THE GGUF TIER SOURCE** — the on-disk half of [`TierSource`](super::TierSource) for GGUF
//! checkpoints, built by `load_model_qwen4exp_gguf_tiers` when `SERVEFOLD_MOE_TIERS` is set.
//!
//! The safetensors tier source (`tiers::SafetensorsSource`) walks a checkpoint DIRECTORY: one
//! whole tensor per expert, located through the shard index. A GGUF stores a whole LAYER's
//! experts fused into three tensors (`ffn_{gate,up,down}_exps.weight`), the 256 experts along
//! the LAST dimension with each expert's slab contiguous, so a fetch is a SLAB read: the byte
//! range the reader's own tensor table gives (`data0 + offset + elem_off/qk·bb`) pread from the
//! split file that OWNS the tensor (the file index comes with the tensor — the reader already
//! distributes whole tensors over whole files). What happens to the slab bytes is decided per
//! slab by `tiers::fetch_expert_gguf_body`, the resident loop's own dispatch: a Q4_K gate and
//! up slab goes through `q4k_passthrough_raw` and a Q5_K, Q6_K or Q8_0 slab through
//! `native_face_proj`, both keeping the file's own block bytes verbatim (no dequantization and
//! no repack: one read into the face); a slab of any other type is decoded with the reader's
//! own [`dequant_raw`](crate::serve::gguf::dequant_raw) block decoders and packed by the same
//! `pack_proj_f32` call at the same carriers the resident load used. A fetched `ExpertW` is
//! therefore built as the resident one is, slab for slab — the same claim
//! `tiers_tests::tiers_serving_with_fetches_is_bit_identical` makes for safetensors, at the
//! same evidence bar.
//!
//! File handles are opened on the first fetch that needs each file and stay open: a fetch is
//! one `pread` per tensor, never an open-seek-close per use, and never a resident copy of the
//! file (the [`PleTable`](super::PleTable) rule — the 11.5 GB second split stays on disk).

use crate::serve::gguf::{block_geom, dequant_raw, Gguf};
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

/// One fused expert tensor's fetch record, snapshotted from the reader's tensor table at load:
/// the split file that owns the tensor, the byte offset of its payload in THAT file
/// (`data0 + offset`), its ggml type, and the block geometry a slab read needs.
#[derive(Clone, Debug)]
struct GgufTensorRec {
    path: String,
    at: u64,
    ggml_type: u32,
    n_elem: u64,
    qk: u64,
    bb: u64,
}

/// The GGUF reader a GGUF fetch goes through: the loader's own expert body (`dequant_range`'s
/// read shape, the same block decoders, the same pack) but through per-expert slab preads on
/// handles kept open from the first fetch, so a fetch never opens a file per use and never
/// holds more than one expert's f32 slab.
pub struct GgufTierSource {
    /// the layer's three fused expert tensors, by name
    recs: HashMap<String, GgufTensorRec>,
    /// split file path → open handle, filled on first use
    files: HashMap<String, std::fs::File>,
}

/// One slab read plan: (path, byte offset, byte length, ggml type).
pub type SlabPlan = (String, u64, usize, u32);

/// The plans for one expert's three slabs: gate, up, down.
pub type SlabPlans = (SlabPlan, SlabPlan, SlabPlan);

impl GgufTierSource {
    /// Snapshots the three fused expert tensors out of the already-open reader: NO weight bytes
    /// and no file handle yet — the first fetch opens what it needs and keeps it open. Each
    /// tensor is recorded with the file that owns it (the main file or a sibling split), so a
    /// layer whose down tensor lives in the second split file is fetched from there.
    pub fn open(g: &Gguf, names: [&str; 3]) -> GgufTierSource {
        let mut recs = HashMap::new();
        for name in names {
            let t = g
                .tensor(name)
                .unwrap_or_else(|| panic!("tiers-gguf: no tensor {name} in {}", g.path));
            let (qk, bb) = block_geom(t.ggml_type).unwrap_or_else(|| {
                panic!(
                    "tiers-gguf: {name}: ggml type {} has no block geometry — it cannot be fetched",
                    t.ggml_type
                )
            });
            let owner = g
                .owner(name)
                .unwrap_or_else(|| panic!("tiers-gguf: no file carries {name}"));
            recs.insert(
                name.to_string(),
                GgufTensorRec {
                    path: owner.path.clone(),
                    at: owner.data0 + t.offset,
                    ggml_type: t.ggml_type,
                    n_elem: t.n_elements(),
                    qk: qk as u64,
                    bb: bb as u64,
                },
            );
        }
        GgufTierSource {
            recs,
            files: HashMap::new(),
        }
    }

    fn file(&mut self, path: &str) -> &mut std::fs::File {
        self.files.entry(path.to_string()).or_insert_with(|| {
            std::fs::File::open(path).unwrap_or_else(|e| panic!("tiers-gguf: open {path}: {e}"))
        })
    }

    /// The ggml type of one fetch record's tensor — what the fetch packs from a raw slab.
    pub fn ty_of(&self, name: &str) -> u32 {
        self.recs
            .get(name)
            .unwrap_or_else(|| panic!("tiers-gguf: no fetch record for {name}"))
            .ggml_type
    }

    /// The plan one raw slab read needs — (path, byte offset, byte length, ggml type) — read
    /// off the fetch records WITHOUT touching the file cache: the concurrent fetch phase
    /// ([`crate::serve::model::tiers::fetch_experts_parallel`]) opens its own per-thread
    /// handles and preads, so the source's `&mut` cache is not in the way. The same
    /// whole-block checks [`Self::slab_raw`] makes.
    pub fn slab_plan(&self, name: &str, elem_off: u64, n_elem: u64) -> SlabPlan {
        let r = self
            .recs
            .get(name)
            .unwrap_or_else(|| panic!("tiers-gguf: no fetch record for {name}"));
        assert!(
            elem_off.is_multiple_of(r.qk) && n_elem.is_multiple_of(r.qk),
            "tiers-gguf: {name}: slab [{elem_off}, {}) is not whole {}-blocks",
            elem_off + n_elem,
            r.qk
        );
        assert!(
            elem_off + n_elem <= r.n_elem,
            "tiers-gguf: {name}: slab [{elem_off}, {}) past the tensor's {} elements",
            elem_off + n_elem,
            r.n_elem
        );
        (
            r.path.clone(),
            r.at + elem_off / r.qk * r.bb,
            (n_elem / r.qk * r.bb) as usize,
            r.ggml_type,
        )
    }

    /// One expert slab's RAW block bytes, verbatim — the whole-block pread without the
    /// [`dequant_raw`] step, what the native face (`quant::native_face_proj`,
    /// `quant::q4k_passthrough_raw`) is built from. The same whole-block checks as [`Self::slab`].
    pub fn slab_raw(&mut self, name: &str, elem_off: u64, n_elem: u64) -> (u32, Vec<u8>) {
        let (path, at, ggml_type, n_elem_max, qk, bb) = {
            let r = self
                .recs
                .get(name)
                .unwrap_or_else(|| panic!("tiers-gguf: no fetch record for {name}"));
            (r.path.clone(), r.at, r.ggml_type, r.n_elem, r.qk, r.bb)
        };
        assert!(
            elem_off.is_multiple_of(qk) && n_elem.is_multiple_of(qk),
            "tiers-gguf: {name}: slab [{elem_off}, {}) is not whole {qk}-blocks",
            elem_off + n_elem
        );
        assert!(
            elem_off + n_elem <= n_elem_max,
            "tiers-gguf: {name}: slab [{elem_off}, {}) past the tensor's {n_elem_max} elements",
            elem_off + n_elem
        );
        let at = at + elem_off / qk * bb;
        let mut raw = vec![0u8; (n_elem / qk * bb) as usize];
        // the fetch path keeps the page-cache copy (warm re-fetch measured 1.35 ms against
        // 3.7 ms with a release — see gguf::read_at for where the release belongs)
        self.file(&path)
            .read_exact_at(&mut raw, at)
            .unwrap_or_else(|e| panic!("tiers-gguf: read {name} at {at}: {e}"));
        (ggml_type, raw)
    }

    /// One expert slab as f32, the [`Gguf::dequant_range`] read shape over a kept-open handle:
    /// `n_elem` worth of whole blocks pread at `data0 + offset + elem_off/qk·bb` from the file
    /// that owns the tensor, then [`dequant_raw`]. Whole-block checks mirror `dequant_range`'s —
    /// a slab that would split a block is a caller bug, refused here.
    pub fn slab(&mut self, name: &str, elem_off: u64, n_elem: u64) -> Vec<f32> {
        let (ggml_type, raw) = self.slab_raw(name, elem_off, n_elem);
        dequant_raw(name, ggml_type, &raw, n_elem as usize)
            .unwrap_or_else(|e| panic!("tiers-gguf: {name}: {e}"))
    }
}
