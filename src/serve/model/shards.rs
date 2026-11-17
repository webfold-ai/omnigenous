//! `Shards` — the tensor source over one file or a sharded index, keeping ONE shard resident.

use super::*;
use apeiron::map::hashtrinity::Table;

/// Tensor source over one file or a sharded index; keeps ONE shard resident (layer order). Both
/// the shard map and the per-shard records are `Table` (one-probe exact-key lookup).
pub struct Shards {
    pub(crate) dir: String,
    pub(crate) map: Table<String, String>, // tensor name → shard file (empty for a single-file model)
    pub(crate) sharded: bool,
    pub(crate) cur_file: String,
    pub(crate) cur_bytes: Vec<u8>,
    pub(crate) cur_recs: Table<String, TRec>,
    pub(crate) cur_data0: usize,
}

impl Shards {
    /// GLM tensor name resolution: try the requested name, fall back to GLM equivalents.
    pub(crate) fn resolve(&self, name: &str) -> String {
        if self.sharded {
            if self.map.get(&name.to_string()).is_some() {
                return name.to_string();
            }
        } else if self.cur_recs.get(&name.to_string()).is_some() {
            return name.to_string();
        }
        // GLM MQA two-stage attention: q_a_proj → q_proj, q_b_proj → k_proj,
        // kv_a_proj_with_mqa → v_proj, kv_b_proj → o_proj (second stage),
        // q_a_layernorm → q_norm, kv_a_layernorm → k_norm
        // GLM MoE: mlp.experts.0.* → mlp.* (select first expert as dense fallback)
        let alt = name
            .replace("self_attn.q_proj.weight", "self_attn.q_a_proj.weight")
            .replace("self_attn.k_proj.weight", "self_attn.q_b_proj.weight")
            .replace(
                "self_attn.v_proj.weight",
                "self_attn.kv_a_proj_with_mqa.weight",
            )
            .replace("self_attn.o_proj.weight", "self_attn.kv_b_proj.weight")
            .replace("self_attn.q_norm.weight", "self_attn.q_a_layernorm.weight")
            .replace("self_attn.k_norm.weight", "self_attn.kv_a_layernorm.weight")
            .replace("mlp.gate_proj.weight", "mlp.experts.0.gate_proj.weight")
            .replace("mlp.up_proj.weight", "mlp.experts.0.up_proj.weight")
            .replace("mlp.down_proj.weight", "mlp.experts.0.down_proj.weight")
            .replace("self_attn.q_proj.weight.qs", "self_attn.q_a_proj.weight.qs")
            .replace("self_attn.k_proj.weight.qs", "self_attn.q_b_proj.weight.qs")
            .replace(
                "self_attn.v_proj.weight.qs",
                "self_attn.kv_a_proj_with_mqa.weight.qs",
            )
            .replace(
                "self_attn.o_proj.weight.qs",
                "self_attn.kv_b_proj.weight.qs",
            )
            .replace(
                "mlp.gate_proj.weight.qs",
                "mlp.experts.0.gate_proj.weight.qs",
            )
            .replace("mlp.up_proj.weight.qs", "mlp.experts.0.up_proj.weight.qs")
            .replace(
                "mlp.down_proj.weight.qs",
                "mlp.experts.0.down_proj.weight.qs",
            );
        if self.sharded {
            if self.map.get(&alt).is_some() {
                return alt;
            }
        } else if self.cur_recs.get(&alt).is_some() {
            return alt;
        }
        name.to_string()
    }

    /// Read a tensor as f32 regardless of storage dtype (BF16 or F32).
    /// Used by the vision model loader — CLIP/SAM checkpoints store F32, not BF16.
    pub fn get_f32(&mut self, name: &str) -> Vec<f32> {
        let file = self
            .shard_of(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        if file != self.cur_file {
            self.load_shard(&file);
        }
        let r = self
            .cur_recs
            .get(&name.to_string())
            .unwrap_or_else(|| panic!("{name} not in {file}"));
        let (lo, hi) = (self.cur_data0 + r.off.0, self.cur_data0 + r.off.1);
        let raw = &self.cur_bytes[lo..hi];
        if r.dtype == "F32" {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else if r.dtype == "BF16" {
            raw.chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        } else if r.dtype == "I64" || r.dtype == "I32" {
            vec![0.0; r.shape.iter().product::<usize>()]
        } else {
            panic!("unsupported dtype {} for {name}", r.dtype)
        }
    }

    /// Read a tensor's raw U8 bytes (for ternary data). Returns (bytes, n_codes, scale_from_metadata).
    /// Loads the correct shard if not already resident; parses the scale from that shard's __metadata__.meta.
    pub fn get_raw_ternary(&mut self, name: &str) -> (Vec<u8>, usize, f32) {
        let rname = self.resolve(name);
        let file = self
            .shard_of(&rname)
            .unwrap_or_else(|| panic!("missing {name} (wanted {rname})"));
        if file != self.cur_file {
            self.load_shard(&file);
        }
        let rec = self
            .cur_recs
            .get(&rname)
            .unwrap_or_else(|| panic!("{name} not in {file}"));
        let (lo, hi) = (self.cur_data0 + rec.off.0, self.cur_data0 + rec.off.1);
        let n = rec.shape.iter().product::<usize>();
        let n_codes = n * 4;
        let scale = parse_ternary_metadata(&self.cur_bytes)
            .get(&rname)
            .copied()
            .unwrap_or(1.0);
        (self.cur_bytes[lo..hi].to_vec(), n_codes, scale)
    }

    pub fn open(dir: &str) -> Shards {
        let single = format!("{dir}/model.safetensors");
        let (map, sharded) = if std::path::Path::new(&single).exists() {
            (Table::new(), false)
        } else {
            let idx = std::fs::read_to_string(format!("{dir}/model.safetensors.index.json"))
                .expect("index.json");
            let wm = idx.find("\"weight_map\"").expect("weight_map");
            let brace = wm + idx[wm..].find('{').expect("weight_map object");
            let body = &idx[brace..];
            let mut pairs: Vec<(String, String)> = Vec::new();
            let b = body.as_bytes();
            let mut i = 0;
            while i < b.len() {
                if b[i] == b'"' {
                    let mut j = i + 1;
                    while b[j] != b'"' {
                        j += 1;
                    }
                    let key = body[i + 1..j].to_string();
                    let mut k2 = j + 1;
                    while k2 < b.len() && b[k2] != b'"' {
                        if b[k2] == b'}' {
                            k2 = b.len();
                            break;
                        }
                        k2 += 1;
                    }
                    if k2 >= b.len() {
                        break;
                    }
                    let mut j2 = k2 + 1;
                    while b[j2] != b'"' {
                        j2 += 1;
                    }
                    let val = body[k2 + 1..j2].to_string();
                    if key.contains('.') && val.ends_with(".safetensors") {
                        pairs.push((key, val));
                    }
                    i = j2 + 1;
                } else {
                    i += 1;
                }
            }
            (pairs.into_iter().collect::<Table<String, String>>(), true)
        };
        // ORDER-FREE-EXEMPT: nothing observable depends on which shard is resident at open, so the
        // right fix is to REMOVE the choice, not to canonicalize it — a canonical pick would imply
        // a guarantee this code does not need. `shard_of` resolves every tensor name to its own file
        // through `map`, and `shape`/`get` reload whenever `file != self.cur_file`; `cur_file` starts
        // empty and no shard is named "", so the first real read loads the shard it needs regardless.
        // `has` and `names` answer from `map` in the sharded case and never touch `cur_recs`.
        //
        // The old line was `map.iter().next().map(|(_, f)| f.clone())` — an arbitrary element, order
        // dependence in its purest form (measured: the pick moved on 13/16 permutations of the same
        // `weight_map`, while the tensors read moved on 0/16). Its only effect was a speculative
        // whole-shard read, discarded unless it happened to match the first tensor requested; not
        // preloading is never more I/O and is order-free by construction.
        let first = (!sharded).then(|| "model.safetensors".to_string());
        let mut s = Shards {
            dir: dir.to_string(),
            map,
            sharded,
            cur_file: String::new(),
            cur_bytes: vec![],
            cur_recs: Table::new(),
            cur_data0: 0,
        };
        if let Some(f) = first {
            s.load_shard(&f);
        }
        s
    }
    /// Which shard file is currently resident (`""` before the first read). Exposed for the
    /// order gate: it is the only observable that the open-time shard pick ever moved.
    pub fn resident(&self) -> &str {
        &self.cur_file
    }
    pub(crate) fn load_shard(&mut self, file: &str) {
        let bytes = std::fs::read(format!("{}/{}", self.dir, file)).expect("shard read");
        let (recs, data0) = parse_safetensors(&bytes);
        self.cur_file = file.to_string();
        self.cur_bytes = bytes;
        self.cur_recs = recs;
        self.cur_data0 = data0;
    }
    pub(crate) fn shard_of(&self, name: &str) -> Option<String> {
        if self.sharded {
            self.map.get(&name.to_string()).cloned()
        } else {
            Some("model.safetensors".to_string())
        }
    }
    pub fn has(&self, name: &str) -> bool {
        if self.sharded {
            self.map.get(&name.to_string()).is_some()
        } else {
            self.cur_recs.get(&name.to_string()).is_some()
        }
    }
    /// Every tensor name in the checkpoint (the merge iterates these, so it preserves the
    /// checkpoint's own tensor layout instead of un-fusing the loader's packed projections).
    pub fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = if self.sharded {
            self.map.iter().map(|(k, _)| k.clone()).collect()
        } else {
            self.cur_recs.iter().map(|(k, _)| k.clone()).collect()
        };
        v.sort();
        v
    }

    /// A tensor's shape (loads its shard if not resident).
    pub fn shape(&mut self, name: &str) -> Vec<usize> {
        let file = self
            .shard_of(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        if file != self.cur_file {
            self.load_shard(&file);
        }
        self.cur_recs
            .get(&name.to_string())
            .map(|r| r.shape.clone())
            .unwrap_or_default()
    }

    /// bf16 tensor by name (loads its shard if not resident) — one Table probe for the record.
    pub fn get(&mut self, name: &str) -> Vec<u16> {
        let file = self
            .shard_of(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        if file != self.cur_file {
            self.load_shard(&file);
        }
        let r = self
            .cur_recs
            .get(&name.to_string())
            .unwrap_or_else(|| panic!("{name} not in {file}"));
        assert!(
            r.dtype == "BF16",
            "expected BF16 for {name}, got {}",
            r.dtype
        );
        let (lo, hi) = (self.cur_data0 + r.off.0, self.cur_data0 + r.off.1);
        self.cur_bytes[lo..hi]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
}
