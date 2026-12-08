//! **THE COLD TIER ON DISK** (`SERVEFOLD_COLD_DISK=<dir>`) — sealed blocks of the cold decode's
//! int8 KV spilled to a file at seal time, gathered back by `pread` at read time, so the served
//! walker's sealed KV is file bytes and not resident RAM.
//!
//! This is the served-path half of what `disk_kv_bench` measured synthetically: the file layout is
//! the bench's (one `(layer, kv-head, block)` record CONTIGUOUS on disk, one `pread` per gathered
//! block), extended with the per-position scales so one read serves the whole score+softmax. The
//! record is written POSITION-major; the RAM store is dim-major — the transpose happens once, in
//! RAM, at spill time, which is what lets the gather be a single contiguous read.
//!
//! **Why the tier cannot move a value.** The gather set is chosen by the RAM-resident ball index
//! (`SparseSelection.ball_gather_complete` — selection never reads the tier), and the softmax over
//! the survivors is exact on its support (`AttentionSpinor.sparse_exact_on_support`) — the tier
//! changes where the survivor bytes are read from, never which bytes or how they are summed. The
//! per-accumulator addition order is preserved (ascending dim into each position's f32 accumulator),
//! so tier ON is bit-identical to tier OFF, and `SERVEFOLD_COLD_DISK_VERIFY=1` checks the byte
//! identity per gathered block instead of assuming it.
//!
//! **Residency.** A sealed-and-spilled block is never read from RAM again (the seal consumes it
//! exactly once, before the spill; rewind is to a block boundary — `Session::rewind_floor` — so a
//! partial block is never half-on-file). The dead RAM behind the seal is released with
//! `MADV_DONTNEED` in `SERVEFOLD_COLD_DISK_CHUNK`-position chunks (default 65536), which is what
//! makes the resident set genuinely drop rather than the file being a second copy.
//!
//! ⚠ `/tmp` on this box is tmpfs: a tier there is RAM wearing a disk label, and that failure looks
//! like a success. The constructor REFUSES a tmpfs/ramfs directory unless
//! `SERVEFOLD_COLD_DISK_TMPFS_OK=1` — a gate, not a warning, per the gates-are-refusals rule.

use super::*;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The file-backed cold tier of one [`ColdDecode`]: geometry, the file, the per-layer madvise
/// watermarks, and the traffic counters.
pub struct ColdTier {
    file: std::fs::File,
    path: std::path::PathBuf,
    layers: usize,
    nkv: usize,
    hd: usize,
    block: usize,
    maxblk: usize,
    /// Bytes per `(layer, kv-head, block)` record: `block·hd` K codes (position-major) +
    /// `block·hd` V codes + `block·4` key scales + `block·4` value scales.
    rec: usize,
    /// Positions below this have been `MADV_DONTNEED`-released, per layer. Reset downward on a
    /// rewind (a seal below the watermark) so re-advanced regions release again.
    mad_done: Vec<AtomicUsize>,
    /// `SERVEFOLD_COLD_DISK_CHUNK` positions between releases (default 65536). Chunking amortizes
    /// the per-row page rounding: a K row's slice for `n` positions is `n` bytes, so small chunks
    /// round to nothing.
    chunk: usize,
    verify: bool,
    pub spills: AtomicU64,
    pub spill_bytes: AtomicU64,
    pub preads: AtomicU64,
    pub pread_bytes: AtomicU64,
    pub verify_blocks: AtomicU64,
    /// Gathered blocks whose file bytes differed from the RAM reconstruction — MUST be 0. A tier
    /// that is fast and wrong is a negative result (`pack_lean`'s empty buffers at 867.5 tok/s).
    pub verify_bad: AtomicU64,
}

/// `statfs` magic for tmpfs / ramfs — the two filesystems where "disk" is RAM.
#[allow(unsafe_code)] // documented FFI probe (no safe std equivalent), same class as
                      // `disk_kv_bench`'s `posix_fadvise`: the path outlives the call, errors are reported by return.
fn is_ramback(path: &std::path::Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(cpath) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::statfs(cpath.as_ptr(), &mut st) };
    r == 0
        && (st.f_type == 0x0102_1994 /* TMPFS_MAGIC */ || st.f_type == 0x8584_58f6/* RAMFS_MAGIC */)
}

/// Release `[ptr, ptr+len)` rounded INWARD to page boundaries. Rounding inward means the call can
/// only ever touch pages fully inside the caller's own range, never a neighbouring allocation.
#[allow(unsafe_code)] // MADV_DONTNEED has no safe std equivalent; anonymous pages re-read as zero,
                      // and every released position is re-WRITTEN (by `kv_write` after a rewind) before it is ever read.
fn madv_dontneed(ptr: *const u8, len: usize) {
    const PAGE: usize = 4096;
    let start = ptr as usize;
    let a0 = (start + PAGE - 1) & !(PAGE - 1);
    let a1 = (start + len) & !(PAGE - 1);
    if a1 > a0 {
        unsafe {
            libc::madvise(a0 as *mut libc::c_void, a1 - a0, libc::MADV_DONTNEED);
        }
    }
}

impl ColdTier {
    /// Arm the tier from `SERVEFOLD_COLD_DISK=<dir>` — `None` (the default, flag unset) leaves every
    /// caller on the RAM path byte-for-byte (D3's standing null). The value is a DIRECTORY on real
    /// disk; tmpfs/ramfs is refused (see module doc).
    pub fn from_env(c: &Config, block: usize, maxblk: usize) -> Option<ColdTier> {
        let dir = std::env::var("SERVEFOLD_COLD_DISK").ok()?;
        if dir.is_empty() {
            return None;
        }
        let dirp = std::path::PathBuf::from(&dir);
        assert!(dirp.is_dir(), "SERVEFOLD_COLD_DISK={dir}: not a directory");
        if is_ramback(&dirp) && std::env::var("SERVEFOLD_COLD_DISK_TMPFS_OK").as_deref() != Ok("1")
        {
            panic!(
                "SERVEFOLD_COLD_DISK={dir} is tmpfs/ramfs — the cold tier would be RAM wearing a \
                 disk label and every number from it would be wrong in the convincing direction. \
                 Point it at real disk, or set SERVEFOLD_COLD_DISK_TMPFS_OK=1 if that is the point."
            );
        }
        assert!(
            !sel_diag_enabled(),
            "SEL_DIAG=1 with SERVEFOLD_COLD_DISK: the selector diagnostic dense-rescores ALL blocks \
             from RAM, and the tier releases sealed RAM — the rescore would silently read zeros. \
             Run the diagnostic without the tier."
        );
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = dirp.join(format!(
            "coldtier_{}_{}.bin",
            std::process::id(),
            SEQ.fetch_add(1, Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap_or_else(|e| {
                panic!("SERVEFOLD_COLD_DISK: cannot create {}: {e}", path.display())
            });
        let rec = block * (2 * c.hd + 8);
        // preallocated SPARSE — holes cost nothing until a block is spilled.
        file.set_len((c.layers * c.nkv * maxblk * rec) as u64)
            .expect("cold tier set_len");
        let chunk = std::env::var("SERVEFOLD_COLD_DISK_CHUNK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65536usize)
            .max(block);
        Some(ColdTier {
            file,
            path,
            layers: c.layers,
            nkv: c.nkv,
            hd: c.hd,
            block,
            maxblk,
            rec,
            mad_done: (0..c.layers).map(|_| AtomicUsize::new(0)).collect(),
            chunk,
            verify: std::env::var("SERVEFOLD_COLD_DISK_VERIFY").as_deref() == Ok("1"),
            spills: AtomicU64::new(0),
            spill_bytes: AtomicU64::new(0),
            preads: AtomicU64::new(0),
            pread_bytes: AtomicU64::new(0),
            verify_blocks: AtomicU64::new(0),
            verify_bad: AtomicU64::new(0),
        })
    }

    /// Bytes per gathered record — the scratch a reader must hand [`ColdTier::read_block`].
    pub fn rec_bytes(&self) -> usize {
        self.rec
    }

    /// The tier file's full (sparse) extent in bytes.
    pub fn file_bytes(&self) -> u64 {
        (self.layers * self.nkv * self.maxblk * self.rec) as u64
    }

    fn offset(&self, l: usize, kvh: usize, b: usize) -> u64 {
        (((l * self.nkv + kvh) * self.maxblk + b) * self.rec) as u64
    }

    /// Build the position-major record for sealed block `b` from the RAM store — the one transpose,
    /// shared by the spill and the verifier so they cannot disagree.
    fn build_record(&self, st: &CpuState, l: usize, kvh: usize, b: usize, out: &mut [u8]) {
        let (block, hd, cap, nkv) = (self.block, self.hd, kv_cap(), self.nkv);
        let b0 = b * block;
        for j in 0..block {
            let s = b0 + j;
            for i in 0..hd {
                out[j * hd + i] = st.kc[l][(kvh * hd + i) * cap + s] as u8;
            }
            let vrow = &st.vc[l][(kvh * cap + s) * hd..(kvh * cap + s) * hd + hd];
            for i in 0..hd {
                out[block * hd + j * hd + i] = vrow[i] as u8;
            }
            out[2 * block * hd + 4 * j..2 * block * hd + 4 * j + 4]
                .copy_from_slice(&st.ks[l][s * nkv + kvh].to_le_bytes());
            out[2 * block * hd + 4 * block + 4 * j..2 * block * hd + 4 * block + 4 * j + 4]
                .copy_from_slice(&st.vs[l][s * nkv + kvh].to_le_bytes());
        }
    }

    /// Spill sealed block `b` of `(l, kvh)` — called by the seal, once, from codes that are already
    /// frozen (`cold_seal_range` is the only caller, so seal-before-spill holds by construction).
    /// A re-seal after a rewind overwrites the record in place at the same offset.
    pub fn spill(&self, st: &CpuState, l: usize, kvh: usize, b: usize) {
        let mut recb = vec![0u8; self.rec];
        self.build_record(st, l, kvh, b, &mut recb);
        // `write_all_at`, not `write_at`: a SHORT write is legal for the plain call and its count
        // was being ignored — a torn record whose tail reads as zeros, rarely, timing-dependent.
        self.file
            .write_all_at(&recb, self.offset(l, kvh, b))
            .expect("cold tier write");
        self.spills.fetch_add(1, Relaxed);
        self.spill_bytes.fetch_add(self.rec as u64, Relaxed);
    }

    /// Gather sealed block `b` of `(l, kvh)` into `out` (`rec_bytes()` long). Concurrent-safe
    /// (`pread` on a shared fd); the pool's `(position, head)` grid is what gives the device its
    /// queue depth — the lesson `GATHER_PAR` priced at 20 → 131–285 tok/s, here structural.
    pub fn read_block(&self, st: &CpuState, l: usize, kvh: usize, b: usize, out: &mut [u8]) {
        // `read_exact_at`, not `read_at`: a SHORT read is legal for the plain call, and ignoring
        // its count once left a record tail stale — measured as a one-run +12-key gather drift
        // (16384-depth cold keys 187370 against 187358 in 7 sibling runs). Exact-or-error closes
        // the class instead of the instance.
        self.file
            .read_exact_at(out, self.offset(l, kvh, b))
            .expect("cold tier read");
        self.preads.fetch_add(1, Relaxed);
        self.pread_bytes.fetch_add(self.rec as u64, Relaxed);
        if self.verify {
            // byte-identity against the RAM reconstruction — only meaningful while the RAM copy is
            // still resident, which is why verify mode disables the release (see `advise_layer`).
            let mut want = vec![0u8; self.rec];
            self.build_record(st, l, kvh, b, &mut want);
            self.verify_blocks.fetch_add(1, Relaxed);
            if want != out {
                self.verify_bad.fetch_add(1, Relaxed);
            }
        }
    }

    /// Release the RAM behind the sealed horizon of layer `l`, in `chunk`-position steps. Called by
    /// the seal after spilling; a no-op until a whole chunk is behind the horizon. On a rewind
    /// (horizon below the watermark) the watermark resets so the re-filled region releases again.
    pub fn advise_layer(&self, st: &CpuState, l: usize, sealed_end: usize) {
        if self.verify {
            return;
        }
        let mad = &self.mad_done[l];
        let cur = mad.load(Relaxed);
        if sealed_end < cur {
            mad.store(sealed_end, Relaxed);
            return;
        }
        if sealed_end < cur + self.chunk {
            return;
        }
        let (hd, cap, nkv) = (self.hd, kv_cap(), self.nkv);
        for row in 0..nkv * hd {
            let ks = &st.kc[l][row * cap + cur..row * cap + sealed_end];
            madv_dontneed(ks.as_ptr() as *const u8, ks.len());
        }
        for kvh in 0..nkv {
            let vs = &st.vc[l][(kvh * cap + cur) * hd..(kvh * cap + sealed_end) * hd];
            madv_dontneed(vs.as_ptr() as *const u8, vs.len());
        }
        let kscale = &st.ks[l][cur * nkv..sealed_end * nkv];
        madv_dontneed(kscale.as_ptr() as *const u8, std::mem::size_of_val(kscale));
        let vscale = &st.vs[l][cur * nkv..sealed_end * nkv];
        madv_dontneed(vscale.as_ptr() as *const u8, std::mem::size_of_val(vscale));
        mad.store(sealed_end, Relaxed);
    }

    /// Within a gathered record: byte offset of position-`j`'s K row.
    #[inline]
    pub fn k_at(&self, j: usize) -> usize {
        j * self.hd
    }

    /// Positions of layer `l` handed to `MADV_DONTNEED` so far — the release watermark the
    /// residency bound is stated against. After a release at horizon `H` the resident KV of a
    /// run at position `pos` is `pos − H`, and `H` only advances in `chunk`-position steps one
    /// seal behind the horizon (the ⚠ slack on [`Self::advise_layer`]), so
    /// `pos − released_positions(l) ≤ chunk + 2·block` while a run is under way — bounded by
    /// the CHUNK, never by the capacity the arrays were sized for. Zero with the tier off, in
    /// verify mode (verify never releases), and until a whole chunk sits behind the horizon.
    pub fn released_positions(&self, l: usize) -> usize {
        self.mad_done[l].load(Relaxed)
    }
    /// Within a gathered record: byte offset of position-`j`'s V row.
    #[inline]
    pub fn v_at(&self, j: usize) -> usize {
        self.block * self.hd + j * self.hd
    }
    /// Within a gathered record: position-`j`'s key scale.
    #[inline]
    pub fn ks_at(&self, rec: &[u8], j: usize) -> f32 {
        let o = 2 * self.block * self.hd + 4 * j;
        f32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]])
    }
    /// Within a gathered record: position-`j`'s value scale.
    #[inline]
    pub fn vs_at(&self, rec: &[u8], j: usize) -> f32 {
        let o = 2 * self.block * self.hd + 4 * self.block + 4 * j;
        f32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]])
    }
}

impl Drop for ColdTier {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
