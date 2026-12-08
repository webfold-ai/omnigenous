//! The gpuprof isolation bench: the delta rule (`deltanet_rule_module`) and the indexer's
//! scorer (`idx_score_module`), ALONE at the real shapes, recorded once and timed per
//! `submit_wait` rep — the receipt's method for "microseconds against byte cost".
//!
//! The dispatch shape is a CLI argument so ONE binary times both forms of each kernel:
//!
//! ```sh
//! cargo build --release -p peregrine --features gpu --offline --example qwen4_gpuprof_isolate
//! ~/.target/deltapar/release/examples/qwen4_gpuprof_isolate rule 1 200 score 193 30
//! ~/.target/deltapar/release/examples/qwen4_gpuprof_isolate rule 8 200 score 12289 30
//! ```
//!
//! `rule <row_blocks> [reps]`: `row_blocks` dispatch-x workgroups per v-head (gy = hv 16),
//! hd 128, hk 16, three DISTINCT q/k/v buffers with off (0, 0, 0) — the standalone form the
//! module doc names. One row block = 16 rows of the head's 128; the parallel form is 8.
//! `score <groups> [reps]`: `groups` dispatch-x workgroups of 64 lanes; the serial form is
//! nb/64 = 193 (one pool per lane), the parallel form nb = 12289 (one pool per workgroup).
//! pos 49153 → 12288 live pools of nb 12289 = ceil(tmax 49154 / kpool 4) — the profile
//! walk's shape. Values are a fixed pattern (timing is value-insensitive here); the finite /
//! max-magnitude print is a smoke signal that the kernel wrote, not an accuracy claim — the
//! accuracy grader is the device chain's own test and the `[gpuprof-acc]` walk.

use modelfold::gpu::*;
use modelfold::simt_nn::{deltanet_rule_bytes, idx_score_bytes};
use peregrine::serve::gpu::{make_step_named, rec_step, GpuCtx, Step, STAGE_CAP};
use std::cell::Cell;
use std::time::Instant;

const HD: u32 = 128; // delta-net head dim (the fixture's and the real model's)
const HV: u32 = 16; // delta-net v heads (one workgroup row per head's dispatch gy)
const HK: u32 = 16; // delta-net q/k heads
const NQH: u32 = 4; // indexer score heads
const IDXD: u32 = 128; // indexer idx_dim
const KPOOL: u32 = 4;
const NB: u32 = 12289; // ceil(tmax 49154 / kpool 4) — the scores row stride
const POS: u32 = 49153; // tmax 49154 - 1 → n = 49154 → n_pool = 12288 live pools

fn hostbuf(vk: &Vk, bytes: usize) -> (Handle, *mut u8) {
    let (b, m) = unsafe {
        vk.buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
    }
    .expect("host-visible alloc");
    let p = unsafe { vk.map(m) }.cast::<u8>();
    (b, p)
}

fn bench(name: &str, vk: &Vk, step: &Step, reps: usize) {
    let cb = unsafe { vk.reusable_command_buffer() };
    unsafe {
        vk.begin(cb);
        rec_step(vk, cb, step);
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
    }
    // warm the card: idle clocks read ~8× slow on this 3060 (receipt's idle-clock note), and
    // an isolation bench submitted cold measures its own idle state, not the kernel.
    for _ in 0..50 {
        unsafe { vk.submit_wait(cb) };
    }
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let mut acc = 0f64;
        for _ in 0..reps {
            let t0 = Instant::now();
            unsafe { vk.submit_wait(cb) };
            acc += t0.elapsed().as_secs_f64();
        }
        best = best.min(acc / reps as f64);
    }
    eprintln!(
        "[gpuprof-isolate] {name}: submit_wait {:.1} µs (min of 3×{reps} round-means)",
        best * 1e6
    );
}

fn f32_view<'a>(p: *mut u8, n: usize) -> &'a mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(p.cast::<f32>(), n) }
}

fn report_f32(what: &str, v: &[f32]) {
    let fin = v.iter().filter(|x| x.is_finite()).count();
    let mx = v.iter().fold(0f32, |a, &x| a.max(x.abs()));
    eprintln!(
        "[gpuprof-isolate] {what}: finite {fin}/{} max|·| {mx:.4}",
        v.len()
    );
}

fn rule_bench(vk: &Vk, g: &GpuCtx, blocks: u32, reps: usize, hd: u32, hv: u32, hk: u32) {
    // state and inputs in DEVICE-LOCAL memory, the chain's own placement (GpuCtx::up stages
    // them there) — BAR1 host-visible reads are uncached on the device side and would time the
    // mapping, not the kernel. Only `o` (8 KB written per step) is host-visible, to read back.
    // k (and q) small enough that beta·‖k‖² < 1 per head: the bench re-submits ONE recorded
    // rule step hundreds of times, and the rank-1 update must CONTRACT or the state overflows
    // to NaN within a hundred reps (heads 3 and 11 were the slowest to blow up in the first
    // cut of this bench — that was the bench's fill, not the kernel).
    let mv: Vec<f32> = (0..hv * hd * hd)
        .map(|i| -0.05 + (i % 997) as f32 / 997.0 * 0.1)
        .collect();
    let kv: Vec<f32> = (0..hk * hd)
        .map(|i| -0.06 + (i % 997) as f32 / 997.0 * 0.12)
        .collect();
    let qv: Vec<f32> = (0..hk * hd)
        .map(|i| -0.06 + ((i * 7 + 3) % 997) as f32 / 997.0 * 0.12)
        .collect();
    let vv: Vec<f32> = (0..hv * hd)
        .map(|i| -0.5 + (i % 131) as f32 / 131.0 * 0.5)
        .collect();
    let gv: Vec<f32> = (0..hv).map(|i| -0.025 - (i % 5) as f32 * 0.005).collect();
    let bv: Vec<f32> = (0..hv).map(|i| 0.6 + (i % 3) as f32 * 0.1).collect();
    let mb = unsafe { g.up_f32(&mv) };
    let kb = unsafe { g.up_f32(&kv) };
    let qb = unsafe { g.up_f32(&qv) };
    let vb = unsafe { g.up_f32(&vv) };
    let gb = unsafe { g.up_f32(&gv) };
    let bb = unsafe { g.up_f32(&bv) };
    let (ob, op) = hostbuf(vk, (hv * hd) as usize * 4);
    let step = unsafe {
        make_step_named(
            g,
            &deltanet_rule_bytes(hd, hv, hk, (0, 0, 0)),
            &[mb, kb, qb, vb, gb, bb, ob],
            blocks,
            hv,
            "dn_rule_isolate",
        )
    };
    let state_b = (hv * hd * hd * 4) as f64;
    eprintln!(
        "[gpuprof-isolate] rule shape: hd {hd} hv {hv} hk {hk} blocks {blocks} → {} workgroups of 256 | state {state_b:.3e} B, r+w {:.3e} B = {:.1} µs @300 GB/s",
        blocks * hv,
        state_b * 2.0,
        state_b * 2.0 / 300e9 * 1e6
    );
    bench("rule dn_rule", vk, &step, reps);
    let os = f32_view(op, (hv * hd) as usize);
    let fin: usize = os.iter().filter(|x| x.is_finite()).count();
    let mx = os.iter().fold(0f32, |a, &x| a.max(x.abs()));
    eprintln!(
        "[gpuprof-isolate] rule o: finite {fin}/{} max|·| {mx:.4}",
        os.len()
    );
}

fn score_bench(vk: &Vk, g: &GpuCtx, groups: u32, reps: usize, nqh: u32, d: u32, kpool: u32) {
    // iq and pooled in DEVICE-LOCAL memory (the chain's placement); only `scores` (49 KB
    // written) and `params` are host-visible, for the readback.
    let iq: Vec<f32> = (0..nqh * d)
        .map(|i| -1.0 + ((i * 13 + 5) % 997) as f32 / 997.0 * 2.0)
        .collect();
    let pooled: Vec<f32> = (0..NB * d)
        .map(|i| -1.0 + (i % 997) as f32 / 997.0 * 2.0)
        .collect();
    let iqb = unsafe { g.up_f32(&iq) };
    let pb = unsafe { g.up_f32(&pooled) };
    let (prb, prp) = hostbuf(vk, 8);
    let (sb, sp) = hostbuf(vk, NB as usize * 4);
    let ps = unsafe { std::slice::from_raw_parts_mut(prp.cast::<u32>(), 2) };
    ps[0] = POS;
    ps[1] = 7;
    let step = unsafe {
        make_step_named(
            g,
            &idx_score_bytes(nqh, d, kpool),
            &[iqb, pb, prb, sb],
            groups,
            1,
            "idx_score_isolate",
        )
    };
    let pooled_b = (NB * d * 4) as f64;
    eprintln!(
        "[gpuprof-isolate] score shape: nqh {nqh} idxd {d} kpool {kpool} groups {groups} of 64 lanes, pos {POS} → 12288 live pools | pooled read + scores write {:.3e} B = {:.1} µs @300 GB/s",
        pooled_b + (NB * 4) as f64,
        (pooled_b + (NB * 4) as f64) / 300e9 * 1e6
    );
    bench("score idx_score", vk, &step, reps);
    let n = (NB as usize).min(12288);
    let sv = f32_view(sp, NB as usize);
    let fin: usize = sv[..n].iter().filter(|x| x.is_finite()).count();
    let mx = sv[..n].iter().fold(0f32, |a, &x| a.max(x.abs()));
    eprintln!(
        "[gpuprof-isolate] score s: finite {fin}/{n} max|·| {mx:.4} s[0..4] = {:.4} {:.4} {:.4} {:.4}",
        sv[0], sv[1], sv[2], sv[3]
    );
}

fn main() {
    let vk = unsafe { Vk::load() }.expect("Vulkan device");
    // the stage buffer GpuCtx::up_* copies through (same setup as GpuDecode::new)
    let (stage_buf, stage_mem) = unsafe {
        vk.buffer(
            STAGE_CAP as u64,
            BUFFER_USAGE_TRANSFER_SRC,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
    }
    .expect("stage buffer");
    let g = GpuCtx {
        vk: &vk,
        stage_buf,
        stage_ptr: unsafe { vk.map(stage_mem) }.cast::<u8>(),
        alloc: Cell::new(0),
        charts: Cell::new(0),
        tl_taken: Cell::new(0),
        disk_bytes: Cell::new(0),
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |s: Option<&String>, what: &str| -> u32 {
        s.expect("missing argument")
            .parse()
            .unwrap_or_else(|_| panic!("{what} is a u32"))
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "rule" => {
                let blocks = num(args.get(i + 1), "row_blocks");
                let reps = args
                    .get(i + 2)
                    .map(|s| s.parse().expect("reps is a usize"))
                    .unwrap_or(200);
                let dims3 = args
                    .get(i + 3)
                    .map(|s| s.parse::<u32>().is_ok())
                    .unwrap_or(false);
                let (hd, hv, hk) = if dims3 {
                    (
                        num(args.get(i + 3), "hd"),
                        num(args.get(i + 4), "hv"),
                        num(args.get(i + 5), "hk"),
                    )
                } else {
                    (HD, HV, HK)
                };
                rule_bench(&vk, &g, blocks, reps, hd, hv, hk);
                i += if dims3 { 6 } else { 3 };
            }
            "score" => {
                let groups = num(args.get(i + 1), "groups");
                let reps = args
                    .get(i + 2)
                    .map(|s| s.parse().expect("reps is a usize"))
                    .unwrap_or(30);
                let dims3 = args
                    .get(i + 3)
                    .map(|s| s.parse::<u32>().is_ok())
                    .unwrap_or(false);
                let (nqh, d, kpool) = if dims3 {
                    (
                        num(args.get(i + 3), "nqh"),
                        num(args.get(i + 4), "d"),
                        num(args.get(i + 5), "kpool"),
                    )
                } else {
                    (NQH, IDXD, KPOOL)
                };
                score_bench(&vk, &g, groups, reps, nqh, d, kpool);
                i += if dims3 { 6 } else { 3 };
            }
            other => panic!(
                "usage: qwen4_gpuprof_isolate [rule <row_blocks> [reps] [hd hv hk]] \
[score <groups> [reps] [nqh d kpool]] — got {other:?}"
            ),
        }
    }
    if args.is_empty() {
        eprintln!("usage: qwen4_gpuprof_isolate [rule <row_blocks> [reps] [hd hv hk]] [score <groups> [reps] [nqh d kpool]]");
    }
}
