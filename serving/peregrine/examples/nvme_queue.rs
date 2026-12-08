//! The NVMe queue-depth probe behind the route-trace verdict: whether the drive serves
//! expert-sized random reads faster as the queue deepens.
//!
//! ```sh
//! cargo run --release -p peregrine --example nvme_queue -- <file-on-the-drive> [seconds-per-depth]
//! ```
//!
//! Opens the file — the model file is the honest choice: same partition, the same extent mix
//! the tier fetch reads — advises the kernel to drop that file's page cache
//! (`posix_fadvise(POSIX_FADV_DONTNEED)`), then reads random expert-sized extents (1,966,080 B,
//! page-aligned, like the tier fetch's preads) with 8, 16, 32 and 64 concurrent reader threads,
//! ten seconds (or `seconds-per-depth`) each. Per depth it prints GB/s (decimal) and reads/s.
//! Afterwards it prints the drive's model from `/sys/block/<dev>/device/model` and the
//! `smartctl -i` output when smartctl is installed — read-only both. Nothing is written to the
//! drive; no new dependencies (std plus the crate's own `libc`).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One expert of this checkpoint: 1,966,080 B = 480 pages of 4 KiB.
const EXPERT_BYTES: u64 = 1_966_080;
/// The depths probed, one after another.
const DEPTHS: [usize; 4] = [8, 16, 32, 64];
const DEFAULT_SECONDS: u64 = 10;

/// Drops the file's page cache so a depth measures the drive, not the previous depth's cache.
fn fadvise_dontneed(file: &File, len: u64) -> bool {
    // SAFETY: libc's posix_fadvise on an open read-only fd; POSIX_FADV_DONTNEED is advice and
    // the call cannot move or truncate anything.
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            0,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        ) == 0
    }
}

/// `dev_t` → major/minor, glibc's new-style encoding (the same arithmetic `makedev` inverts).
fn dev_major(dev: u64) -> u64 {
    ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfffu64)
}
fn dev_minor(dev: u64) -> u64 {
    (dev & 0xff) | ((dev >> 12) & !0xffu64)
}

/// The block device backing `path`: the /sys directory name of the DISK. A partition's sysfs
/// dir carries no `device/model`, so the walk goes up to the parent that does.
fn block_device_of(path: &str) -> Option<String> {
    let dev = std::fs::metadata(path).ok()?.dev();
    let mut dir = std::fs::canonicalize(format!(
        "/sys/dev/block/{}:{}",
        dev_major(dev),
        dev_minor(dev)
    ))
    .ok()?;
    loop {
        if dir.join("device/model").exists() {
            break;
        }
        if !dir.pop() || dir == std::path::Path::new("/sys") || dir == std::path::Path::new("/") {
            return None;
        }
    }
    dir.file_name().map(|n| n.to_string_lossy().into_owned())
}

/// The drive's model string, trailing padding trimmed.
fn device_model(device: &str) -> Option<String> {
    let raw = std::fs::read_to_string(format!("/sys/block/{device}/device/model")).ok()?;
    Some(raw.trim().to_string())
}

/// `smartctl -i` output, or `None` when smartctl is absent or printed nothing (it needs the
/// privileges to talk to the drive).
fn smartctl(device: &str) -> Option<String> {
    let out = std::process::Command::new("smartctl")
        .arg("-i")
        .arg(format!("/dev/{device}"))
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    (text.trim().is_empty()).then_some(text)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: nvme_queue <file-on-the-drive> [seconds-per-depth]"));
    let seconds: u64 = args
        .get(1)
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_SECONDS)
        .max(1);
    let file =
        Arc::new(File::open(&path).unwrap_or_else(|err| panic!("nvme_queue: open {path}: {err}")));
    let len = file.metadata().expect("fstat").len();
    let extents = len / EXPERT_BYTES;
    if extents < 2 {
        panic!("nvme_queue: {path} is {len} B — smaller than two {EXPERT_BYTES} B extents");
    }
    println!("[drive] {path}: {len} B, {extents} expert extents of {EXPERT_BYTES} B");
    let device = block_device_of(&path);
    if let Some(device) = &device {
        let model = device_model(device).unwrap_or_else(|| String::from("(unknown)"));
        println!("[drive] /dev/{device}: model {model:?}");
    } else {
        println!("[drive] backing block device not resolved — no model line");
    }
    if !fadvise_dontneed(&file, len) {
        eprintln!(
            "[drive] posix_fadvise(POSIX_FADV_DONTNEED) failed — depths may ride the page cache"
        );
    }
    for &depth in &DEPTHS {
        // the previous depth warmed the cache; drop it again before this one
        fadvise_dontneed(&file, len);
        let deadline = Instant::now() + Duration::from_secs(seconds);
        let t0 = Instant::now();
        let threads: Vec<_> = (0..depth)
            .map(|t| {
                let file = Arc::clone(&file);
                std::thread::spawn(move || {
                    let mut buf = vec![0u8; EXPERT_BYTES as usize];
                    // xorshift64, seeded apart per thread
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64
                        ^ (t as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let (mut sum, mut reads) = (0u64, 0u64);
                    while Instant::now() < deadline {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let off = (rng % extents) * EXPERT_BYTES;
                        match file.read_at(&mut buf, off) {
                            Ok(n) if n > 0 => {
                                sum += n as u64;
                                reads += 1;
                                std::hint::black_box(buf[0] ^ buf[buf.len() - 1]);
                            }
                            _ => break,
                        }
                    }
                    (sum, reads)
                })
            })
            .collect();
        let (mut bytes, mut reads) = (0u64, 0u64);
        for thread in threads {
            let (s, r): (u64, u64) = thread.join().expect("reader thread panicked");
            bytes += s;
            reads += r;
        }
        let elapsed = t0.elapsed();
        let secs = elapsed.as_secs_f64().max(1e-9);
        println!(
            "[queue] depth {depth:>2}: {:>7.2} GB/s · {:>7.0} reads/s · {reads} reads of {EXPERT_BYTES} B in {:.2} s",
            bytes as f64 / 1e9 / secs,
            reads as f64 / secs,
            elapsed.as_secs_f64()
        );
    }
    match device.as_deref().and_then(smartctl) {
        Some(text) => print!("[smartctl] {text}"),
        None => println!("[smartctl] not present or printed nothing — rated speed unknown"),
    }
}
