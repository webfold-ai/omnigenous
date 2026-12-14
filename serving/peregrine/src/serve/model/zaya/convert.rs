//! The native, bounded, streaming conversion: the pinned BF16 safetensors shards → the packed
//! Q4 container.
//!
//! One shard at a time, one tensor at a time, one row chunk at a time: the shard is mmap'd (never
//! copied), every chart is packed row-parallel in [`super::chart`], and each chunk's column
//! segments are written straight into the output file's column-major regions. No model-wide float
//! exists at any moment — the largest transient is one row chunk of f32.
//!
//! Every shard is size- and sha256-checked against the item's pins before a byte of it is read.
//! Every chart is layout-checked as it is packed (the packed codes dequantized against the source
//! rows) and the record carries the result. At finish every blob is hashed; the manifest — which
//! carries them all — is hashed into the header, so the artifact's identity is the manifest's
//! sha256 plus the file's own (the launcher takes the latter with `sha256sum`). Unsupported
//! tensor names are refused: nothing is silently renamed into this graph.
//!
//! Resume: the state lives in `<out>.state.json`, rewritten after every shard, so the two shards
//! that must be fetched one at a time can be converted and released one at a time.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::chart::{self, BLOCK, PACK};
use super::{
    BasePin, ConverterPin, Manifest, QuantSpec, ShardPin, TensorCheck, TensorRec, Totals,
    ZayaConfig, ALIGN, BASE_REPO, BASE_REVISION, BASE_SHARDS, CONTAINER_MAGIC, CONTAINER_VERSION,
    FORMAT, HEADER_FIXED, MANIFEST_ROOM,
};

/// The apeiron and modelfold revisions the kernels that serve this chart are pinned at.
pub const APEIRON_REV: &str = "23b133b5e19c0744d3e95f31c567f2d87e9d0ccd";
pub const MODELFOLD_REV: &str = "729d4368088d9dab57c6bed709e2d7b81e1d266d";
pub const CONVERTER_NAME: &str =
    "peregrine zaya1 convert (serving/peregrine/src/serve/model/zaya/convert.rs)";
pub const CONVERTER_VERSION: &str = "1";

#[derive(Clone, Debug)]
pub struct ConvertOpts {
    /// f32 rows packed at once (the bounded transient: rows · k · 4 bytes).
    pub rows_per_chunk: usize,
    /// rows checked per chart for the layout check (usize::MAX = every row).
    pub check_rows: usize,
    /// The source revision the converter binary was built from.
    pub source_revision: String,
}

impl Default for ConvertOpts {
    fn default() -> ConvertOpts {
        ConvertOpts {
            rows_per_chunk: 8192,
            check_rows: usize::MAX,
            source_revision: option_env!("ZAYA_SOURCE_REVISION")
                .unwrap_or("UNKNOWN")
                .to_string(),
        }
    }
}

/// The resumable conversion state.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConvertState {
    pub manifest: Manifest,
    /// File offset one past the last written blob.
    pub data_end: u64,
    /// Shard names already converted.
    pub done: Vec<String>,
}

/// A checkpoint tensor: dtype, shape and byte range inside its shard.
#[derive(Clone, Debug)]
struct Src {
    dtype: String,
    shape: Vec<usize>,
    a: usize,
    b: usize,
}

/// What a shard's bytes live in: the whole file, mapped, or one whole-layer window read
/// sequentially (the streaming ingest — the file itself never exists).
enum Backing {
    Mmap(memmap2::Mmap),
    Owned(Vec<u8>),
}

struct Shard {
    name: String,
    backing: Backing,
    /// file offset of the data section (after the 8-byte length and the header).
    data: usize,
    /// file offset of backing byte 0 (0 for a mapping; the window's start for a window).
    win0: usize,
}

impl Shard {
    fn bytes(&self) -> &[u8] {
        match &self.backing {
            Backing::Mmap(m) => m,
            Backing::Owned(v) => v,
        }
    }
    /// The whole byte range of tensor `s`.
    fn tensor_bytes(&self, s: &Src) -> &[u8] {
        let a = self.data + s.a - self.win0;
        &self.bytes()[a..a + (s.b - s.a)]
    }
    /// A BF16 row `r` of a `[·, k]` tensor as f32. The row is read as a `u16` slice: safetensors
    /// aligns every tensor's data to 8 bytes and a row is `2·k` bytes, so the cast is aligned.
    fn row_f32(&self, s: &Src, r: usize, k: usize, out: &mut [f32]) {
        debug_assert!(s.dtype == "BF16");
        let base = self.data + s.a + r * k * 2 - self.win0;
        let h: &[u16] =
            unsafe { std::slice::from_raw_parts(self.bytes()[base..].as_ptr().cast::<u16>(), k) };
        for (o, &hb) in out.iter_mut().zip(h) {
            *o = super::super::bf16_to_f32(u16::from_le(hb));
        }
    }
}

fn align(x: u64) -> u64 {
    x.div_ceil(ALIGN) * ALIGN
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Where the data section starts: the manifest room is reserved in full so that rewriting the
/// header never moves a blob.
pub fn data_start() -> u64 {
    align(HEADER_FIXED as u64 + MANIFEST_ROOM)
}

/// Write (or rewrite) the header for `m`. The manifest must fit the reserved room.
pub fn write_header(f: &mut std::fs::File, m: &Manifest) -> Result<String, String> {
    let mbuf = serde_json::to_vec_pretty(m).map_err(|e| format!("manifest: {e}"))?;
    if mbuf.len() as u64 > MANIFEST_ROOM {
        return Err(format!(
            "manifest is {} bytes, over the {} reserved",
            mbuf.len(),
            MANIFEST_ROOM
        ));
    }
    let h = apeiron::crypto::sha256::sha256(&mbuf);
    let mut head = Vec::with_capacity(HEADER_FIXED);
    head.extend_from_slice(CONTAINER_MAGIC);
    head.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
    head.extend_from_slice(&(mbuf.len() as u64).to_le_bytes());
    head.extend_from_slice(&h);
    f.write_all_at(&head, 0).map_err(|e| e.to_string())?;
    f.write_all_at(&mbuf, HEADER_FIXED as u64)
        .map_err(|e| e.to_string())?;
    Ok(hex(&h))
}

/// Start a conversion: read the pinned config, create the file with a placeholder header.
pub fn start(src_dir: &Path, out: &Path, opts: &ConvertOpts) -> Result<ConvertState, String> {
    let cfg_text = std::fs::read_to_string(src_dir.join("config.json"))
        .map_err(|e| format!("{}: config.json: {e}", src_dir.display()))?;
    let cfg = ZayaConfig::from_config_json(&cfg_text)?;
    if cfg != ZayaConfig::zaya1_8b() {
        return Err(format!(
            "config.json describes {cfg:?}, not the pinned ZAYA1-8B geometry"
        ));
    }
    if out.exists() {
        return Err(format!(
            "{} exists — remove it to start over",
            out.display()
        ));
    }
    let base = BasePin {
        repo: BASE_REPO.into(),
        revision: BASE_REVISION.into(),
        shards: BASE_SHARDS
            .iter()
            .map(|(n, b, h)| ShardPin {
                name: (*n).into(),
                bytes: *b,
                sha256: (*h).into(),
            })
            .collect(),
    };
    let manifest = Manifest {
        format: FORMAT.into(),
        version: CONTAINER_VERSION,
        quant: QuantSpec::default(),
        base,
        converter: ConverterPin {
            name: CONVERTER_NAME.into(),
            version: CONVERTER_VERSION.into(),
            source_revision: opts.source_revision.clone(),
            apeiron_revision: APEIRON_REV.into(),
            modelfold_revision: MODELFOLD_REV.into(),
        },
        config: cfg,
        config_json: cfg_text,
        tensors: Vec::new(),
        totals: Totals::default(),
    };
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    f.set_len(data_start()).map_err(|e| e.to_string())?;
    write_header(&mut f, &manifest)?;
    f.sync_all().map_err(|e| e.to_string())?;
    let st = ConvertState {
        manifest,
        data_end: data_start(),
        done: Vec::new(),
    };
    save_state(out, &st)?;
    Ok(st)
}

pub fn state_path(out: &Path) -> PathBuf {
    let mut p = out.as_os_str().to_os_string();
    p.push(".state.json");
    PathBuf::from(p)
}

pub fn save_state(out: &Path, st: &ConvertState) -> Result<(), String> {
    let p = state_path(out);
    std::fs::write(
        &p,
        serde_json::to_vec_pretty(st).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", p.display()))
}

pub fn load_state(out: &Path) -> Result<ConvertState, String> {
    let p = state_path(out);
    let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))
}

/// Read a container's header: `(manifest, manifest sha256)`, no weights built.
pub fn read_manifest(path: &Path) -> Result<(Manifest, String), String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; HEADER_FIXED];
    f.read_exact(&mut head)
        .map_err(|e| format!("{}: header: {e}", path.display()))?;
    if &head[0..8] != CONTAINER_MAGIC {
        return Err(format!("{}: not a {FORMAT} container", path.display()));
    }
    let mlen = u64::from_le_bytes(head[12..20].try_into().unwrap());
    let mut mbuf = vec![0u8; mlen as usize];
    f.read_exact(&mut mbuf)
        .map_err(|e| format!("{}: manifest: {e}", path.display()))?;
    let got = apeiron::crypto::sha256::sha256(&mbuf);
    if got.as_slice() != &head[20..52] {
        return Err(format!("{}: manifest sha256 mismatch", path.display()));
    }
    let m: Manifest =
        serde_json::from_slice(&mbuf).map_err(|e| format!("{}: manifest: {e}", path.display()))?;
    Ok((m, hex(&got)))
}

fn read_index(src_dir: &Path) -> Result<BTreeMap<String, String>, String> {
    let t = std::fs::read_to_string(src_dir.join("model.safetensors.index.json"))
        .map_err(|e| format!("{}: model.safetensors.index.json: {e}", src_dir.display()))?;
    let v: Value = serde_json::from_str(&t).map_err(|e| e.to_string())?;
    let wm = v
        .get("weight_map")
        .and_then(|x| x.as_object())
        .ok_or("index: no weight_map")?;
    Ok(wm
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
        .collect())
}

/// Open and verify one pinned shard: size, then sha256 over the mapping.
fn open_shard(
    src_dir: &Path,
    shard: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<Shard, String> {
    let (name, bytes, sha) = BASE_SHARDS[shard];
    let p = src_dir.join(name);
    let f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let flen = f.metadata().map_err(|e| e.to_string())?.len();
    if flen != bytes {
        return Err(format!(
            "{}: {flen} bytes, the pinned shard is {bytes}",
            p.display()
        ));
    }
    let map =
        unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{}: mmap: {e}", p.display()))?;
    progress(&format!(
        "verifying {name} ({bytes} bytes, sha256 pinned {sha})"
    ));
    let got = hex(&apeiron::crypto::sha256::sha256(&map));
    if got != sha {
        return Err(format!(
            "{}: sha256 {got} is not the pinned {sha}",
            p.display()
        ));
    }
    let hlen = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
    Ok(Shard {
        name: name.into(),
        backing: Backing::Mmap(map),
        data: 8 + hlen,
        win0: 0,
    })
}

fn shard_tensors(sh: &Shard) -> Result<BTreeMap<String, Src>, String> {
    let b = sh.bytes();
    let hlen = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
    let header: Value =
        serde_json::from_slice(&b[8..8 + hlen]).map_err(|e| format!("{}: {e}", sh.name))?;
    let obj = header
        .as_object()
        .ok_or_else(|| format!("{}: header is not an object", sh.name))?;
    let mut out = BTreeMap::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("{name}: no dtype"))?
            .to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("{name}: no shape"))?
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect();
        let offs: Vec<usize> = v
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("{name}: no data_offsets"))?
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect();
        if offs.len() != 2 {
            return Err(format!("{name}: data_offsets"));
        }
        let n: usize = shape.iter().product();
        let elem = match dtype.as_str() {
            "BF16" => 2,
            _ => {
                return Err(format!(
                    "{name}: dtype {dtype} is not read by this converter"
                ))
            }
        };
        if offs[1] - offs[0] != n * elem {
            return Err(format!(
                "{name}: {} bytes for {n} × {dtype}",
                offs[1] - offs[0]
            ));
        }
        out.insert(
            name.clone(),
            Src {
                dtype,
                shape,
                a: offs[0],
                b: offs[1],
            },
        );
    }
    Ok(out)
}

/// The append-only writer: every tensor gets `[codes][scales]` (or one f32 blob) at the next
/// 256-byte boundary.
struct Writer<'a> {
    f: &'a mut std::fs::File,
    pos: u64,
}

/// The layout check of one chart: packed codes dequantized against the source rows they came
/// from, over an evenly spread sample of rows (every row by default); also counts the blocks
/// whose step fell below f16 resolution.
struct Check {
    rows: usize,
    m: usize,
    rows_seen: usize,
    max_abs: f32,
    se: f64,
    sv: f64,
    flat: u64,
}

impl Check {
    fn new(rows: usize, m: usize) -> Check {
        Check {
            rows: rows.min(m),
            m,
            rows_seen: 0,
            max_abs: 0.0,
            se: 0.0,
            sv: 0.0,
            flat: 0,
        }
    }
    fn absorb(
        &mut self,
        c: &chart::Q4Chunk,
        k: usize,
        r0: usize,
        row: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        if self.rows == 0 {
            return;
        }
        let blocks = k / BLOCK;
        let cw = k / PACK;
        let mut src = vec![0f32; k];
        let stride = (self.m / self.rows).max(1);
        for r in (0..self.m).step_by(stride) {
            if !(r0..r0 + c.n).contains(&r) {
                continue;
            }
            let i = r - r0;
            row(r, &mut src);
            self.rows_seen += 1;
            for b in 0..blocks {
                let w = c.dm[i * blocks + b];
                let d = super::super::f16_to_f32(w as u16);
                let lo = super::super::f16_to_f32((w >> 16) as u16);
                if (w & 0x7c00) == 0 && (w & 0x03ff) != 0 {
                    self.flat += 1;
                }
                for j in 0..BLOCK {
                    let kk = b * BLOCK + j;
                    let q = (c.words[i * cw + kk / PACK] >> ((kk % PACK) * 4)) & 0xF;
                    let wq = d * q as f32 + lo;
                    let e = (wq - src[kk]) as f64;
                    let a = e.abs() as f32;
                    if a > self.max_abs {
                        self.max_abs = a;
                    }
                    self.se += e * e;
                    self.sv += (src[kk] as f64) * (src[kk] as f64);
                }
            }
        }
    }
    fn finish(self) -> TensorCheck {
        let rel = if self.sv > 0.0 {
            (self.se / self.sv).sqrt()
        } else {
            0.0
        };
        TensorCheck {
            rows: self.rows_seen,
            max_abs_err: self.max_abs,
            rel_rms: rel as f32,
            flat_blocks: self.flat,
        }
    }
}

impl Writer<'_> {
    /// Pack a chart row-chunk by row-chunk into a fresh region and return its record.
    #[allow(clippy::too_many_arguments)]
    fn q4(
        &mut self,
        name: &str,
        m: usize,
        k: usize,
        sources: Vec<String>,
        layout: Option<String>,
        opts: &ConvertOpts,
        row: &(dyn Fn(usize, &mut [f32]) + Sync),
        progress: &mut dyn FnMut(&str),
    ) -> Result<TensorRec, String> {
        let words_off = align(self.pos);
        let words_len = (m * k / PACK) as u64 * 4;
        let dm_off = align(words_off + words_len);
        let dm_len = (m * (k / BLOCK)) as u64 * 4;
        self.pos = dm_off + dm_len;
        self.f
            .set_len(self.pos)
            .map_err(|e| format!("{name}: size the file: {e}"))?;
        let mut check = Check::new(opts.check_rows, m);
        let mut r0 = 0usize;
        while r0 < m {
            let n = opts.rows_per_chunk.min(m - r0);
            let chunk = chart::pack_chunk(m, k, r0, n, row);
            check.absorb(&chunk, k, r0, row);
            chunk
                .write_chunk(self.f, m, k, words_off, dm_off)
                .map_err(|e| format!("{name}: write: {e}"))?;
            r0 += n;
        }
        let check = check.finish();
        progress(&format!(
            "{name} {m}x{k}: q4 chart {words_len}+{dm_len} B; layout check {} rows, max_abs {:.3e}, rel_rms {:.3e}, {} flat blocks",
            check.rows, check.max_abs_err, check.rel_rms, check.flat_blocks
        ));
        // a 4-bit affine step on weights of this checkpoint (|w| <= ~2) is at most ~0.3, so a
        // larger error means a block did not reconstruct — never accepted
        if !check.max_abs_err.is_finite()
            || !check.rel_rms.is_finite()
            || check.rel_rms > 0.25
            || check.max_abs_err > 1.0
        {
            return Err(format!(
                "{name}: layout check failed (max_abs {:.3e}, rel_rms {:.3e}, {} flat blocks)",
                check.max_abs_err, check.rel_rms, check.flat_blocks
            ));
        }
        Ok(TensorRec {
            name: name.into(),
            kind: "q4".into(),
            shape: [m, k],
            off: words_off,
            len: words_len,
            dm_off: Some(dm_off),
            dm_len: Some(dm_len),
            sources,
            layout,
            sha256: None,
            dm_sha256: None,
            check: Some(check),
        })
    }

    /// Pack a chart whose source rows arrive sequentially from `feed(r0, n, buf)` — `n·k·2`
    /// bytes of BF16 for rows `r0..r0+n` — so a tensor far larger than the window budget (the
    /// embedding) never exists whole in memory.
    #[allow(clippy::too_many_arguments)]
    fn q4_streamed(
        &mut self,
        name: &str,
        m: usize,
        k: usize,
        sources: Vec<String>,
        opts: &ConvertOpts,
        feed: RowFeed<'_>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<TensorRec, String> {
        let words_off = align(self.pos);
        let words_len = (m * k / PACK) as u64 * 4;
        let dm_off = align(words_off + words_len);
        let dm_len = (m * (k / BLOCK)) as u64 * 4;
        self.pos = dm_off + dm_len;
        self.f
            .set_len(self.pos)
            .map_err(|e| format!("{name}: size the file: {e}"))?;
        let mut check = Check::new(opts.check_rows, m);
        let mut r0 = 0usize;
        let mut buf = Vec::new();
        while r0 < m {
            let n = opts.rows_per_chunk.min(m - r0);
            buf.clear();
            feed(r0, n, &mut buf).map_err(|e| format!("{name}: rows {r0}..{}: {e}", r0 + n))?;
            if buf.len() != n * k * 2 {
                return Err(format!(
                    "{name}: short read at row {r0}: {} bytes for {n} rows of {k}",
                    buf.len()
                ));
            }
            let chunk_shard = Shard {
                name: name.into(),
                backing: Backing::Owned(std::mem::take(&mut buf)),
                data: 0,
                win0: 0,
            };
            let chunk_src = Src {
                dtype: "BF16".into(),
                shape: vec![n, k],
                a: 0,
                b: n * k * 2,
            };
            let row = |r: usize, o: &mut [f32]| chunk_shard.row_f32(&chunk_src, r - r0, k, o);
            let chunk = chart::pack_chunk(m, k, r0, n, &row);
            check.absorb(&chunk, k, r0, &row);
            chunk
                .write_chunk(self.f, m, k, words_off, dm_off)
                .map_err(|e| format!("{name}: write: {e}"))?;
            buf = match chunk_shard.backing {
                Backing::Owned(v) => v,
                Backing::Mmap(_) => unreachable!(),
            };
            r0 += n;
        }
        let check = check.finish();
        progress(&format!(
            "{name} {m}x{k}: q4 chart {words_len}+{dm_len} B streamed; layout check {} rows, max_abs {:.3e}, rel_rms {:.3e}, {} flat blocks",
            check.rows, check.max_abs_err, check.rel_rms, check.flat_blocks
        ));
        if !check.max_abs_err.is_finite()
            || !check.rel_rms.is_finite()
            || check.rel_rms > 0.25
            || check.max_abs_err > 1.0
        {
            return Err(format!(
                "{name}: layout check failed (max_abs {:.3e}, rel_rms {:.3e}, {} flat blocks)",
                check.max_abs_err, check.rel_rms, check.flat_blocks
            ));
        }
        Ok(TensorRec {
            name: name.into(),
            kind: "q4".into(),
            shape: [m, k],
            off: words_off,
            len: words_len,
            dm_off: Some(dm_off),
            dm_len: Some(dm_len),
            sources,
            layout: None,
            sha256: None,
            dm_sha256: None,
            check: Some(check),
        })
    }

    fn f32(
        &mut self,
        name: &str,
        shape: [usize; 2],
        vals: &[f32],
        layout: Option<String>,
        source: &str,
        progress: &mut dyn FnMut(&str),
    ) -> Result<TensorRec, String> {
        let off = align(self.pos);
        let len = (vals.len() * 4) as u64;
        self.pos = off + len;
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4) };
        self.f
            .write_all_at(bytes, off)
            .map_err(|e| format!("{name}: write: {e}"))?;
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(format!("{name}: non-finite value"));
        }
        progress(&format!("{name}: f32, {} values", vals.len()));
        Ok(TensorRec {
            name: name.into(),
            kind: "f32".into(),
            shape,
            off,
            len,
            dm_off: None,
            dm_len: None,
            sources: vec![source.into()],
            layout,
            sha256: None,
            dm_sha256: None,
            check: None,
        })
    }
}

// ── the streaming ingest ────────────────────────────────────────────────────────────────────────

/// A whole-layer window may not exceed this (the peak transient besides the row chunk).
pub const MAX_WINDOW: usize = 512 << 20;

/// The row source of a streamed chart: `feed(r0, n, buf)` fills `buf` with the `n·k·2` BF16
/// bytes of rows `r0..r0+n`.
pub type RowFeed<'a> = &'a mut dyn FnMut(usize, usize, &mut Vec<u8>) -> Result<(), String>;

/// Incremental SHA-256 (FIPS 180-4), so a shard can be hashed as it streams past and verified
/// against its pin before any of its bytes are committed to the artifact.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    n: usize,
    len: u64,
}

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            n: 0,
            len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, ws) in w.iter_mut().enumerate().take(16) {
            *ws = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(v);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.n > 0 {
            let take = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
            if self.n == 64 {
                let b = self.buf;
                Self::compress(&mut self.h, &b);
                self.n = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for block in &mut chunks {
            Self::compress(&mut self.h, block);
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            self.buf[..rest.len()].copy_from_slice(rest);
            self.n = rest.len();
        }
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bitlen = self.len * 8;
        self.update(&[0x80]);
        while self.n != 56 {
            self.update(&[0]);
        }
        self.update(&bitlen.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, hv) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&hv.to_be_bytes());
        }
        out
    }
}

/// Group a shard's tensors into streaming windows: one per decoder layer (all its tensors are
/// adjacent in the checkpoint), one per top-level tensor; ordered by file offset and checked not
/// to interleave and not to exceed MAX_WINDOW unless they are a single 2-D tensor (which the
/// streamed pack reads row chunk by row chunk).
fn windows(tensors: &BTreeMap<String, Src>) -> Result<Vec<Vec<(String, Src)>>, String> {
    let mut groups: BTreeMap<String, Vec<(String, Src)>> = BTreeMap::new();
    for (n, s) in tensors {
        let key = match n
            .strip_prefix("model.layers.")
            .and_then(|r| r.split('.').next())
        {
            Some(l) => format!(
                "L{:06}",
                l.parse::<usize>().map_err(|_| format!("{n}: bad layer"))?
            ),
            None => n.clone(),
        };
        groups.entry(key).or_default().push((n.clone(), s.clone()));
    }
    let mut v: Vec<Vec<(String, Src)>> = groups.into_values().collect();
    for g in v.iter_mut() {
        g.sort_by_key(|t| t.1.a);
        let lo = g.first().map(|t| t.1.a).unwrap_or(0);
        let hi = g.iter().map(|t| t.1.b).max().unwrap_or(0);
        let single2d = g.len() == 1 && g[0].1.shape.len() == 2;
        if hi - lo > MAX_WINDOW && !single2d {
            return Err(format!(
                "{}: window spans {} bytes, over MAX_WINDOW and not a single 2-D tensor",
                g[0].0,
                hi - lo
            ));
        }
    }
    v.sort_by_key(|g| g[0].1.a);
    for pair in v.windows(2) {
        let hi = pair[0].iter().map(|t| t.1.b).max().unwrap_or(0);
        if hi > pair[1][0].1.a {
            return Err(format!(
                "{} and {} interleave in the shard — cannot stream in whole-layer windows",
                pair[0][0].0, pair[1][0].0
            ));
        }
    }
    Ok(v)
}

/// Convert one shard from a byte stream (stdin: a file on disk, or the download itself) — the
/// shard never exists on disk or in tmpfs. Whole-layer windows are read sequentially into at most
/// MAX_WINDOW; the one huge 2-D tensor streams row chunk by row chunk; the SHA-256 is computed
/// as the bytes pass and compared with the pin BEFORE the shard is committed — a mismatch leaves
/// the artifact truncated back to its committed end.
pub fn convert_shard_stream(
    st: &mut ConvertState,
    out: &Path,
    src_dir: &Path,
    shard: usize,
    mut r: impl Read,
    opts: &ConvertOpts,
    progress: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let (name, bytes_pin, sha) = BASE_SHARDS[shard];
    if st.done.iter().any(|d| d == name) {
        progress(&format!("{name}: already converted"));
        return Ok(());
    }
    let index = read_index(src_dir)?;
    let mut hasher = Sha256::new();
    let mut head = [0u8; 8];
    r.read_exact(&mut head)
        .map_err(|e| format!("{name}: header length: {e}"))?;
    let hlen = u64::from_le_bytes(head) as usize;
    if hlen == 0 || hlen > 64 << 20 {
        return Err(format!("{name}: header length {hlen} is not sane"));
    }
    let mut hdr = vec![0u8; 8 + hlen];
    hdr[..8].copy_from_slice(&head);
    r.read_exact(&mut hdr[8..])
        .map_err(|e| format!("{name}: header: {e}"))?;
    hasher.update(&head);
    hasher.update(&hdr[8..]);
    // every byte of the stream counts, the header included
    let mut total = 8 + hlen;
    let mut sh = Shard {
        name: name.into(),
        backing: Backing::Owned(hdr),
        data: 8 + hlen,
        win0: 0,
    };
    let tensors = shard_tensors(&sh)?;
    let cfg = st.manifest.config.clone();
    let groups = windows(&tensors)?;
    progress(&format!(
        "{name}: {} tensors in {} streaming window(s), pinned {bytes_pin} bytes sha256 {sha}",
        tensors.len(),
        groups.len()
    ));
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(out)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    let committed = st.data_end;
    f.set_len(committed).map_err(|e| e.to_string())?;
    let mut consumed: HashSet<String> = HashSet::new();
    let data_file = 8 + hlen;
    let mut cursor = data_file;
    let mut discard = vec![0u8; 1 << 20];
    let end = {
        let mut w = Writer {
            f: &mut f,
            pos: committed,
        };
        for g in &groups {
            let gmin = g.iter().map(|t| t.1.a).min().unwrap();
            let gmax = g.iter().map(|t| t.1.b).max().unwrap();
            let mut gap = data_file + gmin - cursor;
            while gap > 0 {
                let n = gap.min(discard.len());
                r.read_exact(&mut discard[..n]).map_err(|e| {
                    format!("{name}: the stream ended early at {total} bytes ({e})")
                })?;
                hasher.update(&discard[..n]);
                total += n;
                gap -= n;
            }
            if g.len() == 1 && g[0].1.shape.len() == 2 && gmax - gmin > MAX_WINDOW {
                let (tname, src) = &g[0];
                let (m, k) = (src.shape[0], src.shape[1]);
                let mut fed = 0usize;
                let mut feed = |r0: usize, n: usize, buf: &mut Vec<u8>| -> Result<(), String> {
                    buf.clear();
                    buf.resize(n * k * 2, 0);
                    r.read_exact(buf)
                        .map_err(|e| format!("{name}: rows {r0}..{}: {e}", r0 + n))?;
                    hasher.update(buf);
                    fed += buf.len();
                    Ok(())
                };
                let rec =
                    w.q4_streamed(tname, m, k, vec![tname.clone()], opts, &mut feed, progress)?;
                total += fed;
                cursor = data_file + gmax;
                consumed.insert(tname.clone());
                st.manifest.tensors.push(rec);
                continue;
            }
            let mut buf = vec![0u8; gmax - gmin];
            r.read_exact(&mut buf)
                .map_err(|e| format!("{name}: window {}: {e}", g[0].0))?;
            hasher.update(&buf);
            total += buf.len();
            cursor = data_file + gmax;
            sh.backing = Backing::Owned(buf);
            sh.win0 = data_file + gmin;
            let mut nwin = 0usize;
            for (tname, src) in g {
                if consumed.contains(tname) {
                    continue;
                }
                let recs = plan(
                    tname,
                    src,
                    &sh,
                    &tensors,
                    &index,
                    &cfg,
                    &mut w,
                    opts,
                    progress,
                    &mut consumed,
                )?;
                st.manifest.tensors.extend(recs);
                nwin += 1;
            }
            for (t, _) in g {
                if !consumed.contains(t) {
                    return Err(format!(
                        "{name}: tensor {t} was not converted — an unsupported layout"
                    ));
                }
            }
            progress(&format!(
                "{name}: window {} done ({nwin} source tensors, {total} bytes so far)",
                g[0].0
            ));
        }
        loop {
            let n = r
                .read(&mut discard)
                .map_err(|e| format!("{name}: trailing bytes: {e}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&discard[..n]);
            total += n;
        }
        align(w.pos)
    };
    let got = hex(&hasher.finish());
    if got != sha || total != bytes_pin as usize {
        f.set_len(committed).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        return Err(format!(
            "{name}: streamed {total} bytes, sha256 {got}; the pin is {bytes_pin} bytes {sha} — the region was discarded"
        ));
    }
    f.sync_all().map_err(|e| e.to_string())?;
    st.data_end = end;
    st.done.push(name.into());
    write_header(&mut f, &st.manifest)?;
    save_state(out, st)?;
    progress(&format!(
        "{name}: sha256 verified, committed; data now {} bytes",
        st.data_end
    ));
    Ok(())
}

/// Convert one shard (by index into [`BASE_SHARDS`]) and append its tensors.
pub fn convert_shard(
    st: &mut ConvertState,
    out: &Path,
    src_dir: &Path,
    shard: usize,
    opts: &ConvertOpts,
    progress: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let name = BASE_SHARDS[shard].0;
    if st.done.iter().any(|d| d == name) {
        progress(&format!("{name}: already converted"));
        return Ok(());
    }
    let index = read_index(src_dir)?;
    let sh = open_shard(src_dir, shard, progress)?;
    let tensors = shard_tensors(&sh)?;
    let cfg = st.manifest.config.clone();
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(out)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    let mut consumed: HashSet<String> = HashSet::new();
    let mut nconv = 0usize;
    let end = {
        let mut w = Writer {
            f: &mut f,
            pos: st.data_end,
        };
        for (tname, src) in &tensors {
            if consumed.contains(tname) {
                continue;
            }
            let recs = plan(
                tname,
                src,
                &sh,
                &tensors,
                &index,
                &cfg,
                &mut w,
                opts,
                progress,
                &mut consumed,
            )?;
            st.manifest.tensors.extend(recs);
            nconv += 1;
        }
        // Nothing in the shard may be left unaccounted for.
        for t in tensors.keys() {
            if !consumed.contains(t) {
                return Err(format!(
                    "{name}: tensor {t} was not converted — an unsupported layout"
                ));
            }
        }
        align(w.pos)
    };
    f.sync_all().map_err(|e| e.to_string())?;
    st.data_end = end;
    st.done.push(name.into());
    write_header(&mut f, &st.manifest)?;
    save_state(out, st)?;
    progress(&format!(
        "{name}: {nconv} source tensors converted, data now {} bytes",
        st.data_end
    ));
    Ok(())
}

/// Finish: hash every blob, fill the totals, write the final header. Returns the manifest's
/// sha256 (the artifact's content identity; every blob hash is inside it).
pub fn finish(
    st: &mut ConvertState,
    out: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<String, String> {
    if st.done.len() != BASE_SHARDS.len() {
        return Err(format!(
            "{} of {} shards converted",
            st.done.len(),
            BASE_SHARDS.len()
        ));
    }
    let flen = std::fs::metadata(out)
        .map_err(|e| format!("{}: {e}", out.display()))?
        .len();
    if flen != st.data_end {
        return Err(format!("file is {flen} bytes, state says {}", st.data_end));
    }
    let f = std::fs::File::open(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
    let mut totals = Totals::default();
    progress("hashing every blob");
    for r in st.manifest.tensors.iter_mut() {
        let h = apeiron::crypto::sha256::sha256(&map[r.off as usize..(r.off + r.len) as usize]);
        r.sha256 = Some(hex(&h));
        if r.kind == "q4" {
            let [m, k] = r.shape;
            let d = r.dm_off.unwrap();
            let dl = r.dm_len.unwrap();
            r.dm_sha256 = Some(hex(&apeiron::crypto::sha256::sha256(
                &map[d as usize..(d + dl) as usize],
            )));
            totals.params_q4 += (m * k) as u64;
            totals.bytes_q4 += r.len + dl;
        } else {
            totals.params_f32 += r.len / 4;
            totals.bytes_f32 += r.len;
        }
    }
    drop(map);
    drop(f);
    st.manifest.totals = totals;
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(out)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    let mh = write_header(&mut f, &st.manifest)?;
    f.sync_all().map_err(|e| e.to_string())?;
    save_state(out, st)?;
    Ok(mh)
}

/// Re-verify a finished container: every blob hash, every DM hash, and the manifest's.
pub fn verify(path: &Path, progress: &mut dyn FnMut(&str)) -> Result<(Manifest, usize), String> {
    let (m, mh) = read_manifest(path)?;
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
    let mut n = 0usize;
    for r in &m.tensors {
        let end = r.off + r.len;
        let end = r.dm_off.map_or(end, |d| d + r.dm_len.unwrap_or(0)).max(end);
        if end > map.len() as u64 {
            return Err(format!(
                "{}: tensor {} runs past the file",
                path.display(),
                r.name
            ));
        }
        if hex(&apeiron::crypto::sha256::sha256(
            &map[r.off as usize..(r.off + r.len) as usize],
        )) != r.sha256.as_deref().unwrap_or("")
        {
            return Err(format!(
                "{}: tensor {} hash mismatch",
                path.display(),
                r.name
            ));
        }
        if let (Some(d), Some(dl)) = (r.dm_off, r.dm_len) {
            if hex(&apeiron::crypto::sha256::sha256(
                &map[d as usize..(d + dl) as usize],
            )) != r.dm_sha256.as_deref().unwrap_or("")
            {
                return Err(format!(
                    "{}: tensor {} dm hash mismatch",
                    path.display(),
                    r.name
                ));
            }
        }
        n += 1;
    }
    progress(&format!(
        "verified {n} tensors, manifest sha256 {mh}, base {}@{}",
        m.base.repo, m.base.revision
    ));
    Ok((m, n))
}

fn shape2(s: &[usize]) -> Result<[usize; 2], String> {
    match s {
        [m, k] => Ok([*m, *k]),
        [n] => Ok([1, *n]),
        other => Err(format!("rank-{} shape {other:?}", other.len())),
    }
}

/// A single-source chart of the whole tensor.
#[allow(clippy::too_many_arguments)]
fn q4_single(
    w: &mut Writer,
    sh: &Shard,
    src: &Src,
    name: &str,
    tname: &str,
    opts: &ConvertOpts,
    progress: &mut dyn FnMut(&str),
) -> Result<TensorRec, String> {
    let [m, k] = shape2(&src.shape)?;
    let row = |r: usize, o: &mut [f32]| sh.row_f32(src, r, k, o);
    w.q4(name, m, k, vec![tname.into()], None, opts, &row, progress)
}

/// A widened BF16 tensor as f32.
#[allow(clippy::too_many_arguments)]
fn f32_tensor(
    w: &mut Writer,
    sh: &Shard,
    src: &Src,
    name: &str,
    tname: &str,
    shape: [usize; 2],
    relayout: Option<Vec<f32>>,
    layout: Option<String>,
    progress: &mut dyn FnMut(&str),
) -> Result<TensorRec, String> {
    let vals = match relayout {
        Some(v) => v,
        None => {
            let bytes = sh.tensor_bytes(src);
            bytes
                .chunks_exact(2)
                .map(|hb| super::super::bf16_to_f32(u16::from_le_bytes([hb[0], hb[1]])))
                .collect()
        }
    };
    w.f32(name, shape, &vals, layout, tname, progress)
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tname: &str,
    src: &Src,
    sh: &Shard,
    tensors: &BTreeMap<String, Src>,
    index: &BTreeMap<String, String>,
    cfg: &ZayaConfig,
    w: &mut Writer,
    opts: &ConvertOpts,
    progress: &mut dyn FnMut(&str),
    consumed: &mut HashSet<String>,
) -> Result<Vec<TensorRec>, String> {
    use super::names;
    let layer_of = |t: &str| -> Option<usize> {
        let rest = t.strip_prefix("model.layers.")?;
        rest.split('.').next()?.parse().ok()
    };
    let need = |n: &str| -> Result<Src, String> {
        tensors.get(n).cloned().ok_or_else(|| {
            format!(
                "{tname}: its sibling {n} is not in this shard (index says {:?}) — a fused chart needs all sources in one shard",
                index.get(n)
            )
        })
    };
    let expect = |s: &[usize], want: &[usize]| -> Result<(), String> {
        if s == want {
            Ok(())
        } else {
            Err(format!("{tname}: shape {s:?}, expected {want:?}"))
        }
    };
    let (hidden, nh, nkv, hd) = (cfg.hidden, cfg.nh, cfg.nkv, cfg.hd);
    let q_rows = nh * hd;
    let kv_rows = nkv * hd;
    let v_rows = nkv * hd / 2;
    let mut out = Vec::new();
    let l = layer_of(tname);

    // ── the fused attention projection ─────────────────────────────────────────────────────────
    // Triggered by ANY of its four members: the shard's tensors are walked in name order, and
    // k_proj sorts before q_proj.
    if let Some(l) = l {
        let kn = names::layer(l, "self_attn.qkv_proj.k_proj.weight");
        let qn = names::layer(l, "self_attn.qkv_proj.q_proj.weight");
        let vcn = names::layer(l, "self_attn.qkv_proj.v_proj_current.weight");
        let vdn = names::layer(l, "self_attn.qkv_proj.v_proj_delayed.weight");
        if [qn.as_str(), kn.as_str(), vcn.as_str(), vdn.as_str()].contains(&tname) {
            let q = need(&qn)?;
            let k = need(&kn)?;
            let vc = need(&vcn)?;
            let vd = need(&vdn)?;
            expect(&q.shape, &[q_rows, hidden])?;
            expect(&k.shape, &[kv_rows, hidden])?;
            expect(&vc.shape, &[v_rows, hidden])?;
            expect(&vd.shape, &[v_rows, hidden])?;
            let m = q_rows + kv_rows + 2 * v_rows;
            for s in [&qn, &kn, &vcn, &vdn] {
                consumed.insert(s.clone());
            }
            let row = |r: usize, o: &mut [f32]| {
                let (s, rr) = if r < q_rows {
                    (&q, r)
                } else if r < q_rows + kv_rows {
                    (&k, r - q_rows)
                } else if r < q_rows + kv_rows + v_rows {
                    (&vc, r - q_rows - kv_rows)
                } else {
                    (&vd, r - q_rows - kv_rows - v_rows)
                };
                sh.row_f32(s, rr, hidden, o);
            };
            let layout = Some(format!(
                "fused from four projections, one activation: rows [0..{q_rows}) q_proj, [{q_rows}..{}) k_proj, [..{}) v_proj_current, [..{m}) v_proj_delayed",
                q_rows + kv_rows,
                q_rows + kv_rows + v_rows
            ));
            let rec = w.q4(
                &names::qkvd(l),
                m,
                hidden,
                vec![qn, kn, vcn, vdn],
                layout,
                opts,
                &row,
                progress,
            )?;
            out.push(rec);
            return Ok(out);
        }
        // ── the experts: one chart per expert, per projection ──────────────────────────────────
        if tname == names::layer(l, "mlp.experts.gate_up_proj") {
            expect(&src.shape, &[cfg.experts, 2 * cfg.moe_dff, hidden])?;
            consumed.insert(tname.into());
            for e in 0..cfg.experts {
                let row =
                    |r: usize, o: &mut [f32]| sh.row_f32(src, e * 2 * cfg.moe_dff + r, hidden, o);
                let rec = w.q4(
                    &names::expert_gu(l, e),
                    2 * cfg.moe_dff,
                    hidden,
                    vec![format!("{tname}[{e}]")],
                    Some("rows [0..moe_dff) = gate, [moe_dff..2·moe_dff) = up (the reference's chunk(2))".into()),
                    opts,
                    &row,
                    progress,
                )?;
                out.push(rec);
            }
            return Ok(out);
        }
        if tname == names::layer(l, "mlp.experts.down_proj") {
            expect(&src.shape, &[cfg.experts, hidden, cfg.moe_dff])?;
            consumed.insert(tname.into());
            for e in 0..cfg.experts {
                let row = |r: usize, o: &mut [f32]| sh.row_f32(src, e * hidden + r, cfg.moe_dff, o);
                let rec = w.q4(
                    &names::expert_down(l, e),
                    hidden,
                    cfg.moe_dff,
                    vec![format!("{tname}[{e}]")],
                    None,
                    opts,
                    &row,
                    progress,
                )?;
                out.push(rec);
            }
            return Ok(out);
        }
        // ── single-source charts ───────────────────────────────────────────────────────────────
        if tname == names::o(l) {
            expect(&src.shape, &[hidden, nh * hd])?;
            consumed.insert(tname.into());
            out.push(q4_single(w, sh, src, &names::o(l), tname, opts, progress)?);
            return Ok(out);
        }
        if tname == names::router_down(l) {
            expect(&src.shape, &[cfg.router_hidden, hidden])?;
            consumed.insert(tname.into());
            out.push(q4_single(
                w,
                sh,
                src,
                &names::router_down(l),
                tname,
                opts,
                progress,
            )?);
            return Ok(out);
        }
    }
    if tname == names::EMBED {
        expect(&src.shape, &[cfg.vocab, hidden])?;
        consumed.insert(tname.into());
        out.push(q4_single(w, sh, src, names::EMBED, tname, opts, progress)?);
        return Ok(out);
    }

    // ── f32 tensors, widened from BF16 exactly ────────────────────────────────────────────────
    let conv_ch = cfg.conv_ch();
    let mut rec_of = |w: &mut Writer,
                      name: &str,
                      shape: [usize; 2],
                      relayout: Option<Vec<f32>>,
                      layout: Option<String>| {
        consumed.insert(tname.into());
        f32_tensor(w, sh, src, name, tname, shape, relayout, layout, progress)
    };
    if let Some(l) = l {
        let exact = |n: usize| -> Result<[usize; 2], String> {
            let s2 = shape2(&src.shape)?;
            if s2[0] * s2[1] == n {
                Ok(s2)
            } else {
                Err(format!("{tname}: {} values, expected {n}", s2[0] * s2[1]))
            }
        };
        if tname == names::conv_dw_w(l) {
            expect(&src.shape, &[conv_ch, 1, cfg.cca_time0])?;
            out.push(rec_of(
                w,
                &names::conv_dw_w(l),
                [conv_ch, 2],
                None,
                Some("the depthwise Conv1d weight [channel, 1, 2] as [channel][tap]; tap 0 multiplies the older frame".into()),
            )?);
            return Ok(out);
        }
        if tname == names::conv_g_w(l) {
            let cin = conv_ch / (nh + nkv);
            expect(&src.shape, &[conv_ch, cin, cfg.cca_time1])?;
            // [out][in][tap] → [out][in·tap]: row c = [tap 0 (d_prev block) | tap 1 (d_new block)].
            let mut re = vec![0f32; conv_ch * cin * 2];
            let bytes = sh.tensor_bytes(src);
            for (i, hb) in bytes.chunks_exact(2).enumerate() {
                let v = super::super::bf16_to_f32(u16::from_le_bytes([hb[0], hb[1]]));
                let (c, t) = (i / (cin * 2), i % 2);
                let j = (i % (cin * 2)) / 2;
                re[c * cin * 2 + t * cin + j] = v;
            }
            out.push(rec_of(
                w,
                &names::conv_g_w(l),
                [conv_ch, cin * 2],
                Some(re),
                Some(format!(
                    "the grouped Conv1d weight [out, in, 2] re-laid as [out][in·2]: row c dots [d_prev block ({cin}) | d_new block ({cin})], tap 0 on the older frame"
                )),
            )?);
            return Ok(out);
        }
        if tname == names::conv_dw_b(l) {
            expect(&src.shape, &[conv_ch])?;
            out.push(rec_of(w, &names::conv_dw_b(l), [1, conv_ch], None, None)?);
            return Ok(out);
        }
        if tname == names::conv_g_b(l) {
            expect(&src.shape, &[conv_ch])?;
            out.push(rec_of(w, &names::conv_g_b(l), [1, conv_ch], None, None)?);
            return Ok(out);
        }
        if tname == names::qk_temp(l) {
            expect(&src.shape, &[nkv])?;
            out.push(rec_of(w, &names::qk_temp(l), [1, nkv], None, None)?);
            return Ok(out);
        }
        if tname == names::ln1(l) || tname == names::ln2(l) {
            out.push(rec_of(w, tname, exact(hidden)?, None, None)?);
            return Ok(out);
        }
        for which in ["post_attention_residual_scale", "post_mlp_residual_scale"] {
            for f in names::RS_FIELDS {
                if tname == names::layer(l, &format!("{which}.{f}")) {
                    out.push(rec_of(w, tname, exact(hidden)?, None, None)?);
                    return Ok(out);
                }
            }
        }
        if tname == names::router_down_b(l) {
            out.push(rec_of(w, tname, exact(cfg.router_hidden)?, None, None)?);
            return Ok(out);
        }
        if tname == names::router_states_scale(l) {
            if l == 0 {
                return Err(
                    "layer 0 carries router_states_scale — the reference has no EDA there".into(),
                );
            }
            out.push(rec_of(w, tname, exact(cfg.router_hidden)?, None, None)?);
            return Ok(out);
        }
        for (n, len) in [
            (names::router_norm(l), cfg.router_hidden),
            (names::fc1(l), cfg.router_hidden * cfg.router_hidden),
            (names::fc1_b(l), cfg.router_hidden),
            (names::fc2(l), cfg.router_hidden * cfg.router_hidden),
            (names::fc2_b(l), cfg.router_hidden),
            (names::out_proj(l), cfg.router_classes() * cfg.router_hidden),
            (names::balancing(l), cfg.router_classes()),
        ] {
            if *tname == n {
                let s2 = shape2(&src.shape)?;
                out.push(rec_of(w, tname, s2, None, None)?);
                let _ = len;
                return Ok(out);
            }
        }
    }
    match tname {
        names::IN_SCALE | names::IN_BIAS | names::FINAL_NORM => {
            let s2 = shape2(&src.shape)?;
            if s2[0] * s2[1] != hidden {
                return Err(format!(
                    "{tname}: {} values, expected {hidden}",
                    s2[0] * s2[1]
                ));
            }
            out.push(rec_of(w, tname, s2, None, None)?);
            return Ok(out);
        }
        _ => {}
    }
    Err(format!(
        "{tname}: not a ZAYA1 tensor this converter knows (shape {:?}) — refusing rather than guessing",
        src.shape
    ))
}
