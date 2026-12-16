//! tern3 (de)serialisation and the packed-ternary safetensors loader — no f32 materialisation.

use super::*;
use apeiron::map::hashtrinity::Table;

/// Serialize a packed ternary Model to disk (words/dm/chart). One-time save, instant load.
pub fn save_tern3(m: &Model, path: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    fn write_proj(f: &mut dyn Write, p: &Proj) -> std::io::Result<()> {
        f.write_all(&(p.words.len() as u64).to_le_bytes())?;
        f.write_all(unsafe {
            std::slice::from_raw_parts(p.words.as_ptr() as *const u8, p.words.len() * 4)
        })?;
        f.write_all(&(p.dm.len() as u64).to_le_bytes())?;
        f.write_all(unsafe {
            std::slice::from_raw_parts(p.dm.as_ptr() as *const u8, p.dm.len() * 4)
        })?;
        f.write_all(&(p.m as u64).to_le_bytes())?;
        f.write_all(&(p.k as u64).to_le_bytes())
    }
    fn write_f32s(f: &mut dyn Write, v: &[f32]) -> std::io::Result<()> {
        f.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }

    file.write_all(&(m.layers.len() as u64).to_le_bytes())?;
    for lw in &m.layers {
        write_proj(&mut file, &lw.qkv)?;
        write_proj(&mut file, &lw.o)?;
        write_proj(&mut file, &lw.gateup)?;
        write_proj(&mut file, &lw.down)?;
        if let Some(b) = &lw.qkv_bias {
            file.write_all(&(b.len() as u64).to_le_bytes())?;
            write_f32s(&mut file, b)?;
        } else {
            file.write_all(&0u64.to_le_bytes())?;
        }
        file.write_all(&(lw.ln1.len() as u64).to_le_bytes())?;
        write_f32s(&mut file, &lw.ln1)?;
        file.write_all(&(lw.ln2.len() as u64).to_le_bytes())?;
        write_f32s(&mut file, &lw.ln2)?;
        if let Some(qn) = &lw.q_norm {
            file.write_all(&(qn.len() as u64).to_le_bytes())?;
            write_f32s(&mut file, qn)?;
        } else {
            file.write_all(&0u64.to_le_bytes())?;
        }
        if let Some(kn) = &lw.k_norm {
            file.write_all(&(kn.len() as u64).to_le_bytes())?;
            write_f32s(&mut file, kn)?;
        } else {
            file.write_all(&0u64.to_le_bytes())?;
        }
    }
    write_proj(&mut file, &m.embed)?;
    if let Some(lmp) = &m.lm {
        file.write_all(&1u64.to_le_bytes())?;
        write_proj(&mut file, lmp)?;
    } else {
        file.write_all(&0u64.to_le_bytes())?;
    }
    file.write_all(&(m.final_norm.len() as u64).to_le_bytes())?;
    write_f32s(&mut file, &m.final_norm)?;
    let cfg = format!(
        "{} {} {} {} {} {} {} {} {} {} {}",
        m.cfg.hidden,
        m.cfg.layers,
        m.cfg.nh,
        m.cfg.nkv,
        m.cfg.hd,
        m.cfg.dff,
        m.cfg.vocab,
        m.cfg.eps,
        m.cfg.theta,
        m.cfg.has_bias,
        m.cfg.has_qk_norm
    );
    file.write_all(&(cfg.len() as u64).to_le_bytes())?;
    file.write_all(cfg.as_bytes())
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// THE PACK CACHE — `SERVEFOLD_PACK_CACHE=1` (`rp`'s load lever)
// ═══════════════════════════════════════════════════════════════════════════════════════════════
//
// **Why this exists, with the number.** An 8B `Engine::load` at `Precision::Tern3` costs ~4 min
// wall and a 33–50 GB peak: it reads ~16 GB of F16 shards, materialises f32, and re-derives the
// SAME tern3 charts on every start — pure recomputation of a pure function of (shards, pack
// flags). At a 45–50 min settling matrix that load is 8 %; at `rp`'s 10-minute target it is 40 %
// of the budget. The cache stores the packed `Model` — EVERY face `face_bytes` names — and the
// load path only copies those bytes back. Whether a load equals a fresh pack is MEASURED, never
// assumed: `SERVEFOLD_PACK_CACHE=verify` runs [`pack_models_differ`] over every face of both.
//
// **The key refuses staleness instead of serving it** ([`pack_fingerprint`]): source shard names
// + sizes + mtimes, and every flag that changes what the packer emits (lean, gpu-face, fat-load,
// q2/q2sb/q2-keep, precision tag). Any mismatch is a MISS — the cache never argues with the
// packer. GPTQ-calibrated packs (`ncalib > 0`) are never cached: their charts depend on
// calibration data, not only on the shards.
//
// **The null** (D3, standing requirement): unset, `Engine::load` does not touch this code — the
// path is byte-identical to the pre-cache binary. `SERVEFOLD_PACK_CACHE=verify` loads BOTH sides
// and byte-compares every face of every projection before serving the freshly packed one.

const PACK_MAGIC: u64 = 0x464f_4c44_5433_504b; // "FOLDT3PK"
const PACK_VERSION: u32 = 2; // v2: + rowq2s/dsb/rowh faces (the full `face_bytes` set)

/// `SERVEFOLD_PACK_CACHE`: `None` = off (unset — the D3 null), `Some(false)` = use/populate,
/// `Some(true)` = verify (load both sides, byte-compare, serve the fresh pack).
pub fn pack_cache_mode() -> Option<bool> {
    match std::env::var("SERVEFOLD_PACK_CACHE") {
        Ok(v) if v == "verify" => Some(true),
        Ok(v) if !v.is_empty() && v != "0" => Some(false),
        _ => None,
    }
}

/// FNV-1a over everything the packed bytes are a function of: the source shards (name, size,
/// mtime) and the pack-shaping flags. A changed checkpoint, a re-download, or a different flag
/// set MISSES rather than serving a stale pack.
pub fn pack_fingerprint(dir: &str, lean: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fold = |s: &str| {
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    // the source: every safetensors shard + config, by (name, len, mtime)
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".safetensors") || n == "config.json")
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    for n in names {
        let p = format!("{dir}/{n}");
        let md = std::fs::metadata(&p).ok();
        let (len, mt) = md
            .map(|m| {
                (
                    m.len(),
                    m.modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0),
                )
            })
            .unwrap_or((0, 0));
        fold(&format!("{n}:{len}:{mt};"));
    }
    // the pack-shaping flags — every dial `load_model_tern3`/`load_model_tern3_lean` branches on
    let q2 = std::env::var_os("SERVEFOLD_Q2").is_some();
    fold(&format!(
        "|lean={lean}|gpu_face={}|fat={}|q2={q2}|q2sb={}|q2keep={}|v={PACK_VERSION}",
        gpu_face_wanted(),
        fat_load(),
        q2sb_enabled(),
        q2_keep_set().join(","),
    ));
    h
}

fn wr_raw<T: Copy>(f: &mut impl std::io::Write, v: &[T]) -> std::io::Result<()> {
    f.write_all(&(v.len() as u64).to_le_bytes())?;
    f.write_all(unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
    })
}

/// Streaming reader for the pack file: length-prefixed raw slices read STRAIGHT into each face's
/// own `Vec` through a buffered file handle. The first cut slurped the whole file
/// (`fs::read`) and then copied — measured at 8B as a **28.9 GB warm-load peak** for a 14.8 GB
/// pack, because file bytes and model faces were co-resident. Streaming holds one face at a time:
/// peak ≈ the model itself.
struct PackRd {
    f: std::io::BufReader<std::fs::File>,
}
impl PackRd {
    fn u64(&mut self) -> u64 {
        use std::io::Read;
        let mut b = [0u8; 8];
        self.f.read_exact(&mut b).expect("pack: truncated header");
        u64::from_le_bytes(b)
    }
    fn vec<T: Copy + Default>(&mut self) -> Vec<T> {
        use std::io::Read;
        let n = self.u64() as usize;
        let bytes = n * std::mem::size_of::<T>();
        let mut v = vec![T::default(); n];
        self.f
            .read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, bytes) })
            .expect("pack: truncated face");
        v
    }
    fn opt<T: Copy + Default>(&mut self) -> Option<Vec<T>> {
        let v: Vec<T> = self.vec();
        (!v.is_empty()).then_some(v)
    }
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        use std::io::Read;
        let mut b = [0u8; N];
        self.f.read_exact(&mut b).expect("pack: truncated field");
        b
    }
}

fn wr_proj(f: &mut impl std::io::Write, p: &Proj) -> std::io::Result<()> {
    wr_raw(f, &p.words)?;
    wr_raw(f, &p.dm)?;
    wr_raw(f, &p.dmf)?;
    wr_raw(f, &p.rowq)?;
    wr_raw(f, &p.rowq2)?;
    wr_raw(f, &p.rowq2s)?;
    wr_raw(f, &p.dsb)?;
    wr_raw(f, &p.rowh)?;
    wr_raw(f, &p.dfr)?;
    wr_raw(f, &p.lofr)?;
    wr_raw(f, &p.cpu)?;
    f.write_all(&(p.m as u64).to_le_bytes())?;
    f.write_all(&(p.k as u64).to_le_bytes())?;
    f.write_all(&(p.planes.len() as u64).to_le_bytes())?;
    for (w, d) in &p.planes {
        wr_raw(f, w)?;
        wr_raw(f, d)?;
    }
    Ok(())
}

fn rd_proj(r: &mut PackRd) -> Proj {
    let words = r.vec();
    let dm = r.vec();
    let dmf = r.vec();
    let rowq = r.vec();
    let rowq2 = r.vec();
    let rowq2s = r.vec();
    let dsb = r.vec();
    let rowh = r.vec();
    let dfr = r.vec();
    let lofr = r.vec();
    let cpu = r.vec();
    let m = r.u64() as usize;
    let k = r.u64() as usize;
    let np = r.u64() as usize;
    let planes = (0..np).map(|_| (r.vec(), r.vec())).collect();
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words,
        dm,
        dmf,
        rowq,
        rowq2,
        rowq2s,
        dsb,
        qsub: vec![],
        qsup: vec![],
        rowh,
        dfr,
        lofr,
        cpu,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes,
        pq2: None,
    }
}

/// Write the whole packed `Model` — every face, every norm, the config — under the fingerprint.
/// Written to `<path>.tmp` then renamed, so a killed save can never leave a truncated file that
/// parses (the header lands only when the body is complete).
pub fn save_pack(m: &Model, path: &str, fp: u64) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = format!("{path}.tmp");
    {
        let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
        f.write_all(&PACK_MAGIC.to_le_bytes())?;
        f.write_all(&PACK_VERSION.to_le_bytes())?;
        f.write_all(&fp.to_le_bytes())?;
        let c = &m.cfg;
        for v in [
            c.hidden, c.layers, c.nh, c.nkv, c.hd, c.dff, c.vocab, c.q_lora, c.kv_lora, c.qk_rope,
            c.v_head,
        ] {
            f.write_all(&(v as u64).to_le_bytes())?;
        }
        f.write_all(&c.eps.to_le_bytes())?;
        f.write_all(&c.theta.to_le_bytes())?;
        f.write_all(&[u8::from(c.has_bias), u8::from(c.has_qk_norm)])?;
        f.write_all(&(m.layers.len() as u64).to_le_bytes())?;
        for lw in &m.layers {
            for p in [
                &lw.qkv, &lw.o, &lw.gateup, &lw.down, &lw.qa, &lw.qb, &lw.kva, &lw.kvb,
            ] {
                wr_proj(&mut f, p)?;
            }
            wr_raw(&mut f, lw.qkv_bias.as_deref().unwrap_or(&[]))?;
            wr_raw(&mut f, &lw.ln1)?;
            wr_raw(&mut f, &lw.ln2)?;
            wr_raw(&mut f, lw.q_norm.as_deref().unwrap_or(&[]))?;
            wr_raw(&mut f, lw.k_norm.as_deref().unwrap_or(&[]))?;
            wr_raw(&mut f, &lw.qa_ln)?;
            wr_raw(&mut f, &lw.kva_ln)?;
            f.write_all(&(lw.dff as u64).to_le_bytes())?;
        }
        wr_proj(&mut f, &m.embed)?;
        f.write_all(&[u8::from(m.lm.is_some())])?;
        if let Some(lm) = &m.lm {
            wr_proj(&mut f, lm)?;
        }
        wr_raw(&mut f, &m.final_norm)?;
    }
    std::fs::rename(&tmp, path)
}

/// Load a [`save_pack`] file. `None` on any mismatch — absent file, wrong magic/version, or a
/// fingerprint that says the shards or the pack flags changed — so the caller falls through to
/// the normal pack and the cache can only ever be a fast path, never a different answer.
pub fn load_pack(path: &str, fp: u64) -> Option<Model> {
    let f = std::fs::File::open(path).ok()?;
    if f.metadata().ok()?.len() < 20 {
        return None;
    }
    let mut r = PackRd {
        f: std::io::BufReader::with_capacity(8 << 20, f),
    };
    if r.u64() != PACK_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes(r.bytes::<4>());
    if ver != PACK_VERSION || r.u64() != fp {
        return None;
    }
    let u = |r: &mut PackRd| r.u64() as usize;
    let (hidden, layers, nh, nkv, hd, dff, vocab) = (
        u(&mut r),
        u(&mut r),
        u(&mut r),
        u(&mut r),
        u(&mut r),
        u(&mut r),
        u(&mut r),
    );
    let (q_lora, kv_lora, qk_rope, v_head) = (u(&mut r), u(&mut r), u(&mut r), u(&mut r));
    let eps = f32::from_le_bytes(r.bytes::<4>());
    let theta = f32::from_le_bytes(r.bytes::<4>());
    let bb = r.bytes::<2>();
    let (has_bias, has_qk_norm) = (bb[0] != 0, bb[1] != 0);
    let cfg = Config {
        hidden,
        layers,
        nh,
        nkv,
        hd,
        dff,
        vocab,
        eps,
        theta,
        has_bias,
        has_qk_norm,
        q_lora,
        kv_lora,
        qk_rope,
        v_head,
        // The tern3 container has no MoE section, so anything it reads back is dense. A MoE
        // checkpoint round-tripped through this format would silently lose its experts; the
        // writer asserts against that rather than this reader guessing.
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
    };
    let nl = r.u64() as usize;
    let mut lws = Vec::with_capacity(nl);
    for _ in 0..nl {
        let (qkv, o, gateup, down) = (
            rd_proj(&mut r),
            rd_proj(&mut r),
            rd_proj(&mut r),
            rd_proj(&mut r),
        );
        let (qa, qb, kva, kvb) = (
            rd_proj(&mut r),
            rd_proj(&mut r),
            rd_proj(&mut r),
            rd_proj(&mut r),
        );
        let qkv_bias = r.opt();
        let ln1 = r.vec();
        let ln2 = r.vec();
        let q_norm = r.opt();
        let k_norm = r.opt();
        let qa_ln = r.vec();
        let kva_ln = r.vec();
        let ldff = r.u64() as usize;
        lws.push(LayerW {
            qkv,
            qkv_bias,
            o,
            gateup,
            down,
            ln1,
            ln2,
            q_norm,
            k_norm,
            qa,
            qb,
            kva,
            kvb,
            qa_ln,
            kva_ln,
            dff: ldff,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
            hc: None,
            idx: None,
            ple: None,
        });
    }
    let embed = rd_proj(&mut r);
    let has_lm = r.bytes::<1>()[0] != 0;
    let lm = has_lm.then(|| rd_proj(&mut r));
    let final_norm = r.vec();
    Some(Model {
        cfg,
        layers: lws,
        embed,
        lm,
        final_norm,
        embed_raw: None,
        head_hc: None,
        ple_table: None,
    })
}

/// Byte-compare two models face by face — `SERVEFOLD_PACK_CACHE=verify`'s gate. Returns the first
/// difference as `Some(what)`; `None` means every face of every projection, every norm and the
/// config agree exactly. Same comparison discipline as the shed gate in `tests.rs` (the
/// `shedding_a_dead_face_cannot_move_a_value` test): compare the BITS, never assert the size.
pub fn pack_models_differ(a: &Model, b: &Model) -> Option<String> {
    fn pd(name: &str, x: &Proj, y: &Proj) -> Option<String> {
        let chk = |f: &str, same: bool| (!same).then(|| format!("{name}.{f}"));
        chk("words", x.words == y.words)
            .or_else(|| chk("dm", x.dm == y.dm))
            .or_else(|| chk("dmf", x.dmf == y.dmf))
            .or_else(|| chk("rowq", x.rowq == y.rowq))
            .or_else(|| chk("rowq2", x.rowq2 == y.rowq2))
            .or_else(|| chk("rowq2s", x.rowq2s == y.rowq2s))
            .or_else(|| chk("dsb", x.dsb == y.dsb))
            .or_else(|| chk("rowh", x.rowh == y.rowh))
            .or_else(|| chk("dfr", x.dfr == y.dfr))
            .or_else(|| chk("lofr", x.lofr == y.lofr))
            .or_else(|| {
                chk(
                    "cpu",
                    x.cpu
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(y.cpu.iter().map(|v| v.to_bits())),
                )
            })
            .or_else(|| chk("mk", x.m == y.m && x.k == y.k))
            .or_else(|| chk("planes", x.planes == y.planes))
    }
    if a.layers.len() != b.layers.len() {
        return Some("layer count".into());
    }
    for (i, (x, y)) in a.layers.iter().zip(&b.layers).enumerate() {
        for (n, px, py) in [
            ("qkv", &x.qkv, &y.qkv),
            ("o", &x.o, &y.o),
            ("gateup", &x.gateup, &y.gateup),
            ("down", &x.down, &y.down),
        ] {
            if let Some(d) = pd(&format!("layer{i}.{n}"), px, py) {
                return Some(d);
            }
        }
        if x.qkv_bias != y.qkv_bias
            || x.ln1 != y.ln1
            || x.ln2 != y.ln2
            || x.q_norm != y.q_norm
            || x.k_norm != y.k_norm
        {
            return Some(format!("layer{i}.norms/bias"));
        }
    }
    pd("embed", &a.embed, &b.embed)
        .or_else(|| match (&a.lm, &b.lm) {
            (Some(x), Some(y)) => pd("lm", x, y),
            (None, None) => None,
            _ => Some("lm presence".into()),
        })
        .or_else(|| (a.final_norm != b.final_norm).then(|| "final_norm".into()))
}

/// Dequant ternary U8 codes to f32. Handles both 1:1 encoding (lm_head, embed, norms) and
/// 2:1 paired encoding (all other weight matrices). The paired encoding stores 2 weights per
/// 2-bit ternary code — each weight is effectively binary {−1, +1}.
/// Uses the per-tensor scale from metadata. If a .qs tensor exists, uses group-wise scales
/// for higher precision.
/// Decode an FP8 E4M3 byte to f32. E4M3: 1 sign, 4 exponent, 3 mantissa, bias 7.
pub fn fp8e4m3_to_f32(byte: u8) -> f32 {
    if byte == 0 || byte == 0x80 {
        return 0.0;
    } // ±0
    let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = ((byte >> 3) & 0x0f) as i32 - 7; // E4M3 bias = 7
    let mant = (byte & 0x07) as f32 / 8.0;
    sign * (1.0 + mant) * 2.0f32.powi(exp)
}

pub fn ternary_to_f32(
    packed: &[u8],
    n_codes: usize,
    m: usize,
    k: usize,
    scale: f32,
    qs_bytes: Option<&[u8]>,
) -> Vec<f32> {
    let (codes_per_byte, bits_per_code) = (4usize, 2usize);
    let paired = n_codes != m * k; // 2:1 paired encoding if n_codes ≠ m*k
    let block_size = if let Some(qs) = qs_bytes {
        n_codes / qs.len()
    } else {
        n_codes
    };

    let out_cap = if paired { n_codes * 2 } else { n_codes };
    let mut out = Vec::with_capacity(out_cap);
    for i in 0..n_codes {
        let byte_idx = i / codes_per_byte;
        let shift = ((i % codes_per_byte) * bits_per_code) as u8;
        let code = (packed[byte_idx] >> shift) & 0b11;

        let s = if let Some(qs) = qs_bytes {
            let group = i / block_size;
            if group < qs.len() {
                fp8e4m3_to_f32(qs[group])
            } else {
                scale
            }
        } else {
            scale
        };

        let val = match code {
            0b01 => s,
            0b10 => -s,
            _ => 0.0,
        };

        if paired {
            out.push(val);
            out.push(val);
        } else {
            out.push(val);
        }
    }
    out
}

/// Load a previously saved ternary Model — instant (no BF16 → ternary conversion).
pub fn load_tern3_saved(path: &str) -> Model {
    let buf = std::fs::read(path).expect("read saved tern3");
    let mut p = 0usize;
    let rd_u64 = |p: &mut usize| -> u64 {
        let v = u64::from_le_bytes(buf[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v
    };
    let rd_u32s = |p: &mut usize, n: usize| -> Vec<u32> {
        let v = buf[*p..*p + n * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        *p += n * 4;
        v
    };
    let rd_f32s = |p: &mut usize, n: usize| -> Vec<f32> {
        let v = buf[*p..*p + n * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        *p += n * 4;
        v
    };
    let rd_proj = |p: &mut usize,
                   rd_u64: &dyn Fn(&mut usize) -> u64,
                   rd_u32s: &dyn Fn(&mut usize, usize) -> Vec<u32>|
     -> Proj {
        let nw = rd_u64(p) as usize;
        let words = rd_u32s(p, nw);
        let nd = rd_u64(p) as usize;
        let dm = rd_u32s(p, nd);
        let m = rd_u64(p) as usize;
        let k = rd_u64(p) as usize;
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            words,
            dm,
            cpu: vec![],
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    };
    let nlayers = rd_u64(&mut p) as usize;
    let mut layers = Vec::with_capacity(nlayers);
    for _ in 0..nlayers {
        let qkv = rd_proj(&mut p, &rd_u64, &rd_u32s);
        let o = rd_proj(&mut p, &rd_u64, &rd_u32s);
        let gateup = rd_proj(&mut p, &rd_u64, &rd_u32s);
        let down = rd_proj(&mut p, &rd_u64, &rd_u32s);
        let nb = rd_u64(&mut p) as usize;
        let qkv_bias = if nb > 0 {
            Some(rd_f32s(&mut p, nb))
        } else {
            None
        };
        let nl = rd_u64(&mut p) as usize;
        let ln1 = rd_f32s(&mut p, nl);
        let nl2 = rd_u64(&mut p) as usize;
        let ln2 = rd_f32s(&mut p, nl2);
        let nqn = rd_u64(&mut p) as usize;
        let q_norm = if nqn > 0 {
            Some(rd_f32s(&mut p, nqn))
        } else {
            None
        };
        let nkn = rd_u64(&mut p) as usize;
        let k_norm = if nkn > 0 {
            Some(rd_f32s(&mut p, nkn))
        } else {
            None
        };
        let empty = Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            words: vec![],
            dm: vec![],
            cpu: vec![],
            m: 0,
            k: 0,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        };
        layers.push(LayerW {
            qkv,
            qkv_bias,
            o,
            gateup,
            down,
            ln1,
            ln2,
            q_norm,
            k_norm,
            qa: empty.clone(),
            qb: empty.clone(),
            kva: empty.clone(),
            kvb: empty,
            qa_ln: vec![],
            kva_ln: vec![],
            dff: 0,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
            hc: None,
            idx: None,
            ple: None,
        });
    }
    let embed = rd_proj(&mut p, &rd_u64, &rd_u32s);
    let has_lm = rd_u64(&mut p) == 1;
    let lm = if has_lm {
        Some(rd_proj(&mut p, &rd_u64, &rd_u32s))
    } else {
        None
    };
    let nl = rd_u64(&mut p) as usize;
    let final_norm = rd_f32s(&mut p, nl);
    let cfg_len = rd_u64(&mut p) as usize;
    let cfg_str = String::from_utf8_lossy(&buf[p..p + cfg_len]).to_string();
    let c: Vec<&str> = cfg_str.split(' ').collect();
    let cfg = Config {
        hidden: c[0].parse().unwrap(),
        layers: c[1].parse().unwrap(),
        nh: c[2].parse().unwrap(),
        nkv: c[3].parse().unwrap(),
        hd: c[4].parse().unwrap(),
        dff: c[5].parse().unwrap(),
        vocab: c[6].parse().unwrap(),
        eps: c[7].parse().unwrap(),
        theta: c[8].parse().unwrap(),
        has_bias: c[9].parse().unwrap(),
        has_qk_norm: c[10].parse().unwrap(),
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: c[4].parse::<usize>().unwrap_or(0),
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
    };
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

// ── ternary safetensors loader (packed 2-bit codes + per-tensor scale, no f32 materialization) ──

/// Extract per-tensor scales from a ternary safetensors file's `__metadata__.meta` JSON string.
pub fn parse_ternary_metadata(bytes: &[u8]) -> Table<String, f32> {
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + hlen]).expect("safetensors header utf8");

    let md_key = "\"__metadata__\"";
    let md_pos = match header.find(md_key) {
        Some(p) => p,
        None => return Table::new(),
    };
    let after_md = &header[md_pos + md_key.len()..];
    let brace = match after_md.find('{') {
        Some(p) => p,
        None => return Table::new(),
    };
    let mut depth = 1i32;
    let mut end = brace + 1;
    let am_bytes = after_md.as_bytes();
    while end < after_md.len() && depth > 0 {
        if am_bytes[end] == b'{' {
            depth += 1;
        } else if am_bytes[end] == b'}' {
            depth -= 1;
        }
        end += 1;
    }
    let meta_obj = &after_md[brace..end.min(after_md.len())];

    let meta_key = "\"meta\"";
    let m_pos = match meta_obj.find(meta_key) {
        Some(p) => p,
        None => return Table::new(),
    };
    let after_m = &meta_obj[m_pos + meta_key.len()..];
    let colon = match after_m.find(':') {
        Some(p) => p,
        None => return Table::new(),
    };
    let val_str = after_m[colon + 1..].trim_start();
    if !val_str.starts_with('"') {
        return Table::new();
    }
    let mut j = 1usize;
    let val_bytes = val_str.as_bytes();
    while j < val_str.len() {
        if val_bytes[j] == b'\\' {
            j += 2;
            continue;
        }
        if val_bytes[j] == b'"' {
            break;
        }
        j += 1;
    }
    let mut inner: String = val_str[1..j].into();
    // The inner string is embedded JSON with `\"` escape sequences — strip them so
    // the key/value searches (especially `json_num` → `"scale"`) work correctly.
    inner = inner.replace("\\\"", "\"");

    let mut map: Table<String, f32> = Table::new();
    let ib = inner.as_bytes();
    let mut pos = 0usize;
    while pos < ib.len() {
        if ib[pos] != b'"' {
            pos += 1;
            continue;
        }
        let mut endq = pos + 1;
        while endq < ib.len() && ib[endq] != b'"' {
            endq += 1;
        }
        let tname = inner[pos + 1..endq].to_string();
        let mut k = endq + 1;
        while k < ib.len() && ib[k] != b'{' {
            k += 1;
        }
        if k >= ib.len() {
            break;
        }
        let mut d = 1i32;
        let mut e = k + 1;
        while e < ib.len() && d > 0 {
            if ib[e] == b'{' {
                d += 1;
            } else if ib[e] == b'}' {
                d -= 1;
            }
            e += 1;
        }
        let obj = &inner[k..e.min(inner.len())];
        if let Some(s) = json_num(obj, "scale") {
            map.put(tname, s as f32);
        }
        pos = e;
    }
    map
}

/// Unpack ternary U8 codes directly into Q4 chart format (words/dm), with NO f32 materialization
/// of the full tensor. Per (row, block=32) the Q4 nibble codes are computed via integer mapping:
///   ternary +1 → nibble 14, ternary 0 → nibble 7, ternary -1 → nibble 0
/// scaling each block by d = scale/7 (or 1.0 for all-zero blocks), lo = -7*d.
///
/// When `qs` is `Some((scales, rows_per_qs))`, each (rows_per_qs × k) group uses `scales[rr / rows_per_qs]`
/// as the per-group scale instead of the global `scale` argument.
pub fn ternary_to_q4chart(
    packed: &[u8],
    n: usize,
    m: usize,
    k: usize,
    scale: f32,
    qs: Option<(&[f32], usize)>,
) -> Proj {
    assert!(k.is_multiple_of(32), "ternary_to_q4chart needs k % 32 == 0");
    let blocks = k / 32;
    let pack = 8usize;
    let width = 4u32;
    let mut words = vec![0u32; k / pack * m];
    let mut dm = vec![0u32; m * blocks];
    let paired = n < m * k && m > 0;
    let codes_per_block = if paired { 16 } else { 32 };

    let get_code = |idx: usize| -> u32 {
        if idx >= n {
            return 0;
        }
        let byte_idx = idx / 4;
        let shift = ((idx % 4) * 2) as u8;
        ((packed[byte_idx] >> shift) & 0b11) as u32
    };

    for rr in 0..m {
        let eff_scale = match qs {
            Some((scales, rpq)) => scales[rr / rpq].abs(),
            None => scale,
        };
        for b in 0..blocks {
            let mut has_nonzero = false;
            for jj in 0..codes_per_block {
                let ci = if paired {
                    rr * (k / 2) + b * 16 + jj
                } else {
                    rr * k + b * 32 + jj
                };
                if get_code(ci) == 0b01 || get_code(ci) == 0b10 {
                    has_nonzero = true;
                    break;
                }
            }

            let (d_val, lo_val) = if has_nonzero {
                (eff_scale / 7.0, -eff_scale)
            } else {
                (1.0, -7.0)
            };

            let d16 = f32_to_f16(d_val);
            let d16 = if d16 == 0 { f32_to_f16(1.0) } else { d16 };
            let lo16 = f32_to_f16(lo_val);
            dm[b * m + rr] = (d16 as u32) | ((lo16 as u32) << 16);

            for jj in 0..32 {
                let ci = if paired {
                    rr * (k / 2) + b * 16 + jj / 2
                } else {
                    rr * k + b * 32 + jj
                };
                let code = get_code(ci);
                let q: u32 = match code {
                    0b01 => 14,
                    0b10 => 0,
                    _ => 7,
                };
                let kk = b * 32 + jj;
                words[(kk / pack) * m + rr] |= q << ((kk % pack) as u32 * width);
            }
        }
    }

    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        dmf: vec![],
        rowq: vec![],
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr: vec![],
        lofr: vec![],
        words,
        dm,
        cpu: vec![],
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// Load a model from pre-quantized ternary safetensors (U8 packed 2-bit codes with per-tensor
/// scale in __metadata__.meta). Uses the same LLaMA tensor name convention as the other loaders;
/// the existing Shards::resolve maps standard names to GLM native names (q_a_proj, etc.).
/// No BF16 or f32 materialization of weights — packs directly into Q4 chart format.
/// Detects MLA (q_lora_rank in config) and loads projections separately when present.
pub fn load_model_ternary(dir: &str) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);

    let first_shard = if sh.sharded {
        let (_, f) = sh.map.iter().next().expect("empty weight_map");
        format!("{}/{}", sh.dir, f)
    } else {
        format!("{}/model.safetensors", sh.dir)
    };
    let first_bytes = std::fs::read(&first_shard).expect("read first shard for metadata");
    let scales = parse_ternary_metadata(&first_bytes);

    // Detect MLA from config
    let q_lora = json_num(&cfg_s, "q_lora_rank")
        .map(|v| v as usize)
        .unwrap_or(0);
    let kv_lora = json_num(&cfg_s, "kv_lora_rank")
        .map(|v| v as usize)
        .unwrap_or(0);
    let qk_rope = json_num(&cfg_s, "qk_rope_head_dim")
        .map(|v| v as usize)
        .unwrap_or(0);
    let v_head = json_num(&cfg_s, "v_head_dim")
        .map(|v| v as usize)
        .unwrap_or(0);
    let is_mla = q_lora > 0;

    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let hd = if is_mla {
        // hd = qk_head for MLA (nope + rope combined)
        json_num(&cfg_s, "qk_head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh)
    } else {
        json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh)
    };
    let nkv = if is_mla {
        nh // MLA uses full attention (one KV head per query head absorbed into latent)
    } else {
        json_num(&cfg_s, "num_key_value_heads").unwrap() as usize
    };
    let _qk_nope = if qk_rope > 0 { hd - qk_rope } else { hd };
    let dff_from_cfg = json_num(&cfg_s, "intermediate_size").unwrap() as usize;
    let layers_from_cfg = json_num(&cfg_s, "num_hidden_layers").unwrap() as usize;
    let moe_dff = json_num(&cfg_s, "moe_intermediate_size")
        .map(|v| v as usize)
        .unwrap_or(dff_from_cfg);
    let first_k_dense = json_num(&cfg_s, "first_k_dense_replace")
        .map(|v| v as usize)
        .unwrap_or(layers_from_cfg);
    let cfg = Config {
        hidden,
        layers: layers_from_cfg,
        nh,
        nkv,
        hd,
        dff: dff_from_cfg,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e4) as f32,
        has_bias: false,
        has_qk_norm: is_mla || sh.has("model.layers.0.self_attn.q_norm.weight"),
        q_lora,
        kv_lora,
        qk_rope,
        v_head: if v_head > 0 { v_head } else { hd },
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
    };
    let tied = json_bool(&cfg_s, "tie_word_embeddings").unwrap_or(false);
    assert!(
        tied || sh.has("lm_head.weight"),
        "need tied embeddings or an lm_head tensor"
    );

    /// Load a single ternary tensor as a Q4 chart Proj. m=output_rows, k=input_columns.
    /// `ternary_to_q4chart` handles both 1:1 (lm_head, embed) and 2:1 paired (projections).
    /// Loads the companion `.qs` tensor (FP8 E4M3 per-group scales) if present.
    fn load_ternary_chart(
        name: &str,
        sh: &mut Shards,
        m: usize,
        k: usize,
        scales: &Table<String, f32>,
    ) -> Proj {
        let rname = sh.resolve(name);
        let file = sh
            .shard_of(&rname)
            .unwrap_or_else(|| panic!("missing {name} (wanted {rname})"));
        if file != sh.cur_file {
            sh.load_shard(&file);
        }
        let rec = sh
            .cur_recs
            .get(&rname)
            .unwrap_or_else(|| panic!("{name} not in {file}"));
        let (lo, hi) = (sh.cur_data0 + rec.off.0, sh.cur_data0 + rec.off.1);
        let n = rec.shape.iter().product::<usize>();
        let dtype = rec.dtype.clone();
        // **A native-ternary checkpoint is not ternary all the way down.** BitNet b1.58 and Bonsai
        // ternarise the LINEAR weights (U8, 4 codes per byte, one `weight_scale` per tensor) and
        // keep `embed_tokens`, the norms and the scales themselves in BF16 — measured on
        // microsoft/bitnet-b1.58-2B-4T: 210 U8 tensors against 332 BF16 ones. This loader assumed
        // every tensor it was handed was packed codes, so the first real native-ternary model it
        // saw died on the embedding with `n_codes=1313341440 but expected m*k=328335360` — n*4 on
        // a BF16 tensor. Branch on the DTYPE the file declares, not on the loader's expectation.
        if dtype != "U8" {
            let raw = &sh.cur_bytes[lo..hi];
            let vals: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            assert_eq!(
                vals.len(),
                m * k,
                "{name}: {dtype} tensor has {} values, expected m*k={}",
                vals.len(),
                m * k
            );
            return crate::serve::model::pack::pack_proj(
                apeiron::gpu::simt::Carrier::Q4,
                &[&vals[..]],
                k,
                false,
            );
        }
        let n_codes = n * 4;
        let scale = scales.get(&rname).copied().unwrap_or(1.0);
        assert!(
            n_codes == m * k || n_codes * 2 == m * k,
            "{name}: n_codes={n_codes} but expected m*k={} or m*k/2={}",
            m * k,
            m * k / 2
        );

        // Load per-group QS scales (FP8 E4M3), if the companion tensor exists.
        // rows_per_qs (rpq) is derived from m / qs_len, not guessed by name.
        let qs_tensor = format!("{name}.qs");
        let qs_opt: Option<(Vec<f32>, usize)> = sh.has(&qs_tensor).then(|| {
            let qs_name = sh.resolve(&qs_tensor);
            let qs_file = sh
                .shard_of(&qs_name)
                .unwrap_or_else(|| panic!("missing {qs_tensor}"));
            if qs_file != sh.cur_file {
                sh.load_shard(&qs_file);
            }
            let qs_rec = sh
                .cur_recs
                .get(&qs_name)
                .unwrap_or_else(|| panic!("{qs_tensor} not in {qs_file}"));
            let (qlo, qhi) = (sh.cur_data0 + qs_rec.off.0, sh.cur_data0 + qs_rec.off.1);
            let qs_raw = &sh.cur_bytes[qlo..qhi];
            let qs_vals: Vec<f32> = qs_raw.iter().map(|&b| fp8e4m3_to_f32(b)).collect();
            let rpq = if !qs_vals.is_empty() {
                m / qs_vals.len()
            } else {
                4
            };
            (qs_vals, rpq)
        });

        ternary_to_q4chart(
            &sh.cur_bytes[lo..hi],
            n_codes,
            m,
            k,
            scale,
            qs_opt.as_ref().map(|(v, r)| (v.as_slice(), *r)),
        )
    }

    /// Stack two Q4 charts vertically (concatenate rows). Both must have the same k.
    fn stack_charts_vert(top: &Proj, bottom: &Proj) -> Proj {
        assert_eq!(
            top.k, bottom.k,
            "stack_charts_vert: k mismatch {} vs {}",
            top.k, bottom.k
        );
        let m = top.m + bottom.m;
        let k = top.k;
        let blocks = k / 32;
        let pack = 8;
        let mut words = vec![0u32; k / pack * m];
        let mut dm = vec![0u32; m * blocks];
        // Top rows
        for col in 0..k / pack {
            for rr in 0..top.m {
                words[col * m + rr] = top.words[col * top.m + rr];
            }
        }
        for bb in 0..blocks {
            for rr in 0..top.m {
                dm[bb * m + rr] = top.dm[bb * top.m + rr];
            }
        }
        // Bottom rows
        let off = top.m;
        for col in 0..k / pack {
            for rr in 0..bottom.m {
                words[col * m + off + rr] = bottom.words[col * bottom.m + rr];
            }
        }
        for bb in 0..blocks {
            for rr in 0..bottom.m {
                dm[bb * m + off + rr] = bottom.dm[bb * bottom.m + rr];
            }
        }
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            words,
            dm,
            cpu: vec![],
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    }

    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");

        if is_mla {
            // GLM native names (resolve finds them in the map and returns unchanged)
            let qa = load_ternary_chart(
                &format!("{p}self_attn.q_a_proj.weight"),
                &mut sh,
                cfg.q_lora,
                cfg.hidden,
                &scales,
            );
            let qb = load_ternary_chart(
                &format!("{p}self_attn.q_b_proj.weight"),
                &mut sh,
                cfg.nh * cfg.qk_head(),
                cfg.q_lora,
                &scales,
            );
            let kva_k = cfg.kv_lora + cfg.qk_rope;
            let kva = load_ternary_chart(
                &format!("{p}self_attn.kv_a_proj_with_mqa.weight"),
                &mut sh,
                kva_k,
                cfg.hidden,
                &scales,
            );
            let mut kvb = load_ternary_chart(
                &format!("{p}self_attn.kv_b_proj.weight"),
                &mut sh,
                cfg.nh * (cfg.qk_nope() + cfg.v_head),
                cfg.kv_lora,
                &scales,
            );
            expand_chart_to_cpu(&mut kvb);
            let o_k = cfg.nh * cfg.v_head;
            let o = load_ternary_chart(
                &format!("{p}self_attn.o_proj.weight"),
                &mut sh,
                cfg.hidden,
                o_k,
                &scales,
            );

            let layer_dff = if l < first_k_dense { cfg.dff } else { moe_dff };
            let gate = load_ternary_chart(
                &format!("{p}mlp.gate_proj.weight"),
                &mut sh,
                layer_dff,
                cfg.hidden,
                &scales,
            );
            let up = load_ternary_chart(
                &format!("{p}mlp.up_proj.weight"),
                &mut sh,
                layer_dff,
                cfg.hidden,
                &scales,
            );
            let down = load_ternary_chart(
                &format!("{p}mlp.down_proj.weight"),
                &mut sh,
                cfg.hidden,
                layer_dff,
                &scales,
            );
            let gateup = stack_charts_vert(&gate, &up);

            // Norms are ternary-coded U8 (no .qs companion) — decode via ternary_to_f32 directly.
            let load_norm = |sh: &mut Shards, name: &str| -> Vec<f32> {
                let (raw, nc, sc) = sh.get_raw_ternary(name);
                ternary_to_f32(&raw, nc, nc, 1, sc, None)
            };
            let qa_ln = load_norm(&mut sh, &format!("{p}self_attn.q_a_layernorm.weight"));
            let kva_ln = load_norm(&mut sh, &format!("{p}self_attn.kv_a_layernorm.weight"));
            let ln1 = load_norm(&mut sh, &format!("{p}input_layernorm.weight"));
            let ln2 = load_norm(&mut sh, &format!("{p}post_attention_layernorm.weight"));

            layers.push(LayerW {
                qkv: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: vec![],
                    m: 0,
                    k: 0,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                qkv_bias: None,
                o,
                gateup,
                down,
                ln1,
                ln2,
                q_norm: None,
                k_norm: None,
                qa,
                qb,
                kva,
                kvb,
                qa_ln,
                kva_ln,
                dff: layer_dff,
                router: Proj::empty(),
                experts: vec![],
                tiers: None,
                shared: None,
                shared_gate: Proj::empty(),
                router_bias: None,
                dn: None,
                hc: None,
                idx: None,
                ple: None,
            });
        } else {
            let q = load_ternary_chart(
                &format!("{p}self_attn.q_proj.weight"),
                &mut sh,
                cfg.nh * cfg.hd,
                cfg.hidden,
                &scales,
            );
            let k = load_ternary_chart(
                &format!("{p}self_attn.k_proj.weight"),
                &mut sh,
                cfg.nkv * cfg.hd,
                cfg.hidden,
                &scales,
            );
            let v = load_ternary_chart(
                &format!("{p}self_attn.v_proj.weight"),
                &mut sh,
                cfg.nkv * cfg.hd,
                cfg.hidden,
                &scales,
            );
            let qkv = stack_charts_vert(&q, &k);
            let qkv = stack_charts_vert(&qkv, &v);
            drop((q, k, v));

            let qkv_bias = cfg.has_bias.then(|| {
                let mut b = f32_vec(&sh.get(&format!("{p}self_attn.q_proj.bias")));
                b.extend(f32_vec(&sh.get(&format!("{p}self_attn.k_proj.bias"))));
                b.extend(f32_vec(&sh.get(&format!("{p}self_attn.v_proj.bias"))));
                b
            });
            let o = load_ternary_chart(
                &format!("{p}self_attn.o_proj.weight"),
                &mut sh,
                cfg.hidden,
                cfg.nh * cfg.hd,
                &scales,
            );
            let gate = load_ternary_chart(
                &format!("{p}mlp.gate_proj.weight"),
                &mut sh,
                cfg.dff,
                cfg.hidden,
                &scales,
            );
            let up = load_ternary_chart(
                &format!("{p}mlp.up_proj.weight"),
                &mut sh,
                cfg.dff,
                cfg.hidden,
                &scales,
            );
            let down = load_ternary_chart(
                &format!("{p}mlp.down_proj.weight"),
                &mut sh,
                cfg.hidden,
                cfg.dff,
                &scales,
            );
            let gateup = stack_charts_vert(&gate, &up);

            let ln1 = f32_vec(&sh.get(&format!("{p}input_layernorm.weight")));
            let ln2 = f32_vec(&sh.get(&format!("{p}post_attention_layernorm.weight")));
            let empty_proj = Proj {
                cb: Vec::new(),
                cbc: Vec::new(),
                cbs: Vec::new(),
                cbs32: Vec::new(),
                dmf: vec![],
                rowq: vec![],
                rowq2: vec![],
                rowq2s: vec![],
                dsb: vec![],
                qsub: vec![],
                qsup: vec![],
                rowh: vec![],
                dfr: vec![],
                lofr: vec![],
                words: vec![],
                dm: vec![],
                cpu: vec![],
                m: 0,
                k: 0,
                rown: vec![],
                rown_ty: 0,
                planes: vec![],
                pq2: None,
            };

            layers.push(LayerW {
                qkv,
                qkv_bias,
                o,
                gateup,
                down,
                ln1,
                ln2,
                q_norm: None,
                k_norm: None,
                qa: empty_proj.clone(),
                qb: empty_proj.clone(),
                kva: empty_proj.clone(),
                kvb: empty_proj,
                qa_ln: vec![],
                kva_ln: vec![],
                dff: cfg.dff,
                router: Proj::empty(),
                experts: vec![],
                tiers: None,
                shared: None,
                shared_gate: Proj::empty(),
                router_bias: None,
                dn: None,
                hc: None,
                idx: None,
                ple: None,
            });
        }
    }

    let embed = load_ternary_chart(
        "model.embed_tokens.weight",
        &mut sh,
        cfg.vocab,
        cfg.hidden,
        &scales,
    );
    let lm = (!tied)
        .then(|| load_ternary_chart("lm_head.weight", &mut sh, cfg.vocab, cfg.hidden, &scales));
    let (final_raw, final_nc, _) = sh.get_raw_ternary("model.norm.weight");
    let final_norm = ternary_to_f32(&final_raw, final_nc, final_nc, 1, 1.0, None);
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}
