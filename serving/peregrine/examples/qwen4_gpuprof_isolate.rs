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
//! `score <groups> [reps]`: `groups` dispatch-x workgroups; the 64-lane one-pool-per-lane
//! form was nb/64 = 193, the 64-lane one-pool-per-workgroup form nb = 12289, and the STAGED
//! form (LOCAL 256, four pools per workgroup, the query copied once into shared) is
//! idx_score_groups(12289) = 3073 — its groups count comes from `idx_score_groups`, never
//! from the caller's arithmetic, or the tail pools never score.
//! pos 49153 → 12288 live pools of nb 12289 = ceil(tmax 49154 / kpool 4) — the profile
//! walk's shape. Values are a fixed pattern (timing is value-insensitive here); the finite /
//! max-magnitude print is a smoke signal that the kernel wrote, not an accuracy claim — the
//! accuracy grader is the device chain's own test and the `[gpuprof-acc]` walk.
//! `qkv <m> <k> <segments> [reps]` / `coop <m> <k> <local> <rpw> <sg> [reps]`: the chart
//! gemv at a decode shape, split-K (+ its F32 reduce) against the cooperative-row mapping —
//! the instrument the qkv-fault fix was picked with (dn qkv m 6144 k 2048 s 4; z/out m 2048;
//! the pool's gateup m 1024 and down m 2048 k 512).

use nous::gpu::nn::{deltanet_rule_rb_bytes, gemv_coop_bytes_sc, idx_score_bytes};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::*;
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
    bench_steps(name, vk, &[step], reps)
}

/// [`bench`] over a LIST of steps recorded into ONE command buffer — the split-K gemv's
/// stage 1 and its F32 reduce replay exactly the way `rec_gemv` records them.
fn bench_steps(name: &str, vk: &Vk, steps: &[&Step], reps: usize) {
    let cb = unsafe { vk.reusable_command_buffer() };
    unsafe {
        vk.begin(cb);
        for &step in steps {
            rec_step(vk, cb, step);
        }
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
            &deltanet_rule_rb_bytes(hd, hv, hk, (0, 0, 0)),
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
        "[gpuprof-isolate] score shape: nqh {nqh} idxd {d} kpool {kpool} groups {groups} workgroups, pos {POS} → 12288 live pools | pooled read + scores write {:.3e} B = {:.1} µs @300 GB/s",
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

/// **The split-K chart gemv at an EXPLICIT segment count** — stage 1 (`gemv_dp4a_dyn` at the
/// Q8 face) and its F32 reduce (`gemv_bytes` over the `[partials, ones, y]` set `make_gemv`'s
/// stage 2 builds) recorded into ONE command buffer: `rec_gemv`'s two dispatches. This prices
/// what the split costs at the served shapes; the head's achieved rate on the same card is
/// the bar the receipt holds every gemv against.
fn qkv_split_bench(vk: &Vk, g: &GpuCtx, m: u32, k: u32, s: u32, stage2: bool, reps: usize) {
    let words: Vec<u32> = vec![0x8181_8181u32; (m * (k / 4)) as usize];
    let dm: Vec<u32> = vec![0x0000_2800u32; ((k / 32) * m) as usize]; // f16 (d, lo) = (2^-5, 0)
    let xq: Vec<u32> = vec![0x0404_0404u32; (k / 4) as usize];
    let xs: Vec<f32> = vec![1.0; (k / 32) as usize];
    let sx: Vec<f32> = vec![1.0; (k / 32) as usize];
    let parts: Vec<f32> = vec![0.0; (s * m) as usize];
    let ones: Vec<f32> = vec![1.0; s as usize];
    unsafe {
        let wb = g.up_u32(&words);
        let dmb = g.up_u32(&dm);
        let xb = g.up_u32(&xq);
        let xsb = g.up_f32(&xs);
        let sxb = g.up_f32(&sx);
        let pb = g.up_f32(&parts);
        let ob = g.up_f32(&ones);
        let (yb, yp) = hostbuf(vk, m as usize * 4);
        let s1 = make_step_named(
            g,
            &gemv_dp4a_dyn_bytes_sc(m, k, 128, s, Carrier::Q8, false),
            &[wb, xb, pb, dmb, xsb, sxb],
            m.div_ceil(128),
            s,
            "qkv_split_s1",
        );
        let s2 = make_step_named(
            g,
            &gemv_bytes(m, s, 128, 1, Carrier::F32),
            &[pb, ob, yb],
            m.div_ceil(128),
            1,
            "qkv_split_s2",
        );
        let bytes = (m as u64 * (k / 4) as u64 + (k / 32) as u64 * m as u64) * 4;
        eprintln!(
            "[gpuprof-isolate] qkv split: m {m} k {k} s {s} local 128, groups ({}, {s}) + reduce ({}, 1) | chart {:.3e} B = {:.1} µs @300 GB/s",
            m.div_ceil(128),
            m.div_ceil(128),
            bytes as f64,
            bytes as f64 / 300e9 * 1e6
        );
        let steps: &[&Step] = if stage2 { &[&s1, &s2] } else { &[&s1] };
        bench_steps(
            if stage2 { "qkv_split" } else { "qkv_stage1" },
            vk,
            steps,
            reps,
        );
        report_f32("qkv_split y", f32_view(yp, m as usize));
    }
}

/// **The cooperative-row chart gemv** — ONE dispatch, `local/rows_per_wg` lanes per row, the
/// workgroup reduces; no partials, no stage 2. When the lanes per row land on NVIDIA's
/// subgroup width (32) the reduce is a shuffle with no barriers at all. Same Q8 face as
/// [`qkv_split_bench`], same chart bytes — the mapping is the only difference.
#[allow(clippy::too_many_arguments)] // bench lane: the chart's mapping knobs read clearest flat
fn coop_bench(vk: &Vk, g: &GpuCtx, m: u32, k: u32, local: u32, rpw: u32, sg: u32, reps: usize) {
    let words: Vec<u32> = vec![0x8181_8181u32; (m * (k / 4)) as usize];
    let dm: Vec<u32> = vec![0x0000_2800u32; ((k / 32) * m) as usize];
    let xq: Vec<u32> = vec![0x0404_0404u32; (k / 4) as usize];
    let xs: Vec<f32> = vec![1.0; (k / 32) as usize];
    let sx: Vec<f32> = vec![1.0; (k / 32) as usize];
    unsafe {
        let wb = g.up_u32(&words);
        let dmb = g.up_u32(&dm);
        let xb = g.up_u32(&xq);
        let xsb = g.up_f32(&xs);
        let sxb = g.up_f32(&sx);
        let (yb, yp) = hostbuf(vk, m as usize * 4);
        let step = make_step_named(
            g,
            &gemv_coop_bytes_sc(m, k, local, rpw, Carrier::Q8, sg, false),
            &[wb, xb, yb, dmb, xsb, sxb],
            m.div_ceil(rpw),
            1,
            "qkv_coop",
        );
        let bytes = (m as u64 * (k / 4) as u64 + (k / 32) as u64 * m as u64) * 4;
        eprintln!(
            "[gpuprof-isolate] qkv coop: m {m} k {k} local {local} rpw {rpw} sg {sg} → {} workgroups, {} lanes/row | chart {:.3e} B = {:.1} µs @300 GB/s",
            m.div_ceil(rpw),
            local / rpw,
            bytes as f64,
            bytes as f64 / 300e9 * 1e6
        );
        bench("qkv_coop", vk, &step, reps);
        report_f32("qkv_coop y", f32_view(yp, m as usize));
    }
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
        publish_level: false,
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
            "qkv" => {
                let m = num(args.get(i + 1), "m");
                let k = num(args.get(i + 2), "k");
                let s = num(args.get(i + 3), "segments");
                let reps = args
                    .get(i + 4)
                    .map(|v| v.parse().expect("reps is a usize"))
                    .unwrap_or(100);
                qkv_split_bench(&vk, &g, m, k, s, true, reps);
                i += 5;
            }
            "qkvs1" => {
                let m = num(args.get(i + 1), "m");
                let k = num(args.get(i + 2), "k");
                let s = num(args.get(i + 3), "segments");
                let reps = args
                    .get(i + 4)
                    .map(|v| v.parse().expect("reps is a usize"))
                    .unwrap_or(100);
                qkv_split_bench(&vk, &g, m, k, s, false, reps);
                i += 5;
            }
            "coop" => {
                let m = num(args.get(i + 1), "m");
                let k = num(args.get(i + 2), "k");
                let local = num(args.get(i + 3), "local");
                let rpw = num(args.get(i + 4), "rows_per_wg");
                let sg = num(args.get(i + 5), "subgroup");
                let reps = args
                    .get(i + 6)
                    .map(|v| v.parse().expect("reps is a usize"))
                    .unwrap_or(100);
                coop_bench(&vk, &g, m, k, local, rpw, sg, reps);
                i += 7;
            }
            other => panic!(
                "usage: qwen4_gpuprof_isolate [rule <row_blocks> [reps] [hd hv hk]] \
[score <groups> [reps] [nqh d kpool]] [qkv <m> <k> <segments> [reps]] \
[coop <m> <k> <local> <rpw> <sg> [reps]] — got {other:?}"
            ),
        }
    }
    if args.is_empty() {
        eprintln!("usage: qwen4_gpuprof_isolate [rule <row_blocks> [reps] [hd hv hk]] [score <groups> [reps] [nqh d kpool]] [qkv <m> <k> <segments> [reps]] [coop <m> <k> <local> <rpw> <sg> [reps]]");
    }
}
