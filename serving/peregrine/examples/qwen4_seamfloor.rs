//! The seam-floor bench: what ONE seam (a submit + queue drain, ± a read-back or an
//! upload) costs on this driver and card, so the hc chain's seam count can be priced
//! against a token. The chain's primitive today is `Vk::submit_wait` = `vkQueueSubmit`
//! (fence 0, no semaphores) + `vkQueueWaitIdle` — a WAIT-IDLE. The fence face the vendor
//! layer offers (one fence created once, submitted, `vkWaitForFences`, `vkResetFences`) is
//! measured as the alternative; the layer loads no timeline-semaphore entry points, so
//! there is no third arm to measure.
//!
//! Cases (per rep, 2000 reps, min + median, the card otherwise idle, pinned to one core
//! by the caller via `taskset`):
//!   `empty`  — a command buffer with no commands, submit + wait, no read-back;
//!   `step1d` — one trivial dispatch (argmax_finish, 1 workgroup), no read-back (the
//!              receipt-isolation floor's form, for continuity with the 47.9 µs figure);
//!   `rb32`   — the dispatch + a 32 B device→host copy (STAGE_TRANSFER→STAGE_HOST
//!              barrier) and the host read of the mapped bytes after the drain;
//!   `rb8k`   — the same with 8192 B (2048 f32: the residual/mixer-row shape);
//!   `up8k`   — the host writes 8192 B into the mapped input inside the timed rep and the
//!              submit DMA-copies them into a device-local buffer (the quant_act/upload
//!              seam's shape: host write, then a submit that consumes it).
//! Each case at k = 1, 2, 4 submits in flight: k command buffers submitted back-to-back
//! (k separate `vkQueueSubmit` calls, the chain's per-segment shape) and ONE
//! `vkQueueWaitIdle` — what a queue buys when the host does not need the result between
//! them. Read-back cases read the mapped bytes only after the drain.
//!
//! ```sh
//! cargo build --release -p peregrine --features gpu --offline --example qwen4_seamfloor \
//!   --target-dir ~/.target/seamfloor
//! taskset -c 2 nice -n 10 ~/.target/seamfloor/release/examples/qwen4_seamfloor
//! ```
//!
//! The numbers are THIS BOX's host times (the box's CPU was loaded by other agents'
//! builds during the run — minima over 2000 reps are reported for exactly that reason);
//! they say nothing about the desktop's wall.

use nous::gpu::nn::argmax_finish_bytes;
use nous::gpu::*;
use peregrine::serve::gpu::{make_step_named, rec_step, GpuCtx, Step, AMAX_P, STAGE_CAP};
use std::cell::Cell;
use std::time::Instant;

const REPS: usize = 2000;
const WARM: usize = 100;
const RB_SMALL: u64 = 32;
const RB_BIG: u64 = 8192;

fn mapped(vk: &Vk, bytes: u64) -> (Handle, *mut u8) {
    // the chain's readback window is HOST_CACHED first, plain coherent as the fallback
    // (gpu.rs's two-step preference) — an uncached BAR1 destination would time the host
    // read, not the seam (the receipt's own bench lesson)
    let cached = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED;
    let plain = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
    let (b, m) = match unsafe {
        vk.buffer(
            bytes,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
            cached,
        )
    } {
        Some((b, m)) => (b, m),
        None => unsafe {
            vk.buffer(
                bytes,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                plain,
            )
        }
        .expect("host-visible buffer"),
    };
    (b, unsafe { vk.map(m) }.cast::<u8>())
}

fn devlocal(vk: &Vk, bytes: u64) -> Handle {
    unsafe {
        vk.buffer(
            bytes,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_DEVICE_LOCAL,
        )
    }
    .expect("device-local buffer")
    .0
}

/// One recorded command buffer carrying: (optional host→device copy of `up` bytes recorded
/// FIRST, so the submit consumes the mapped write) + (optional dispatch) + (optional
/// device→host copy of `rb` bytes with the transfer→host barrier.
#[allow(clippy::too_many_arguments)] // the recorded copy+dispatch+copy chain is the point
fn record(
    vk: &Vk,
    step: Option<&Step>,
    up_src: Handle,
    up_dst: Handle,
    up: u64,
    rb_src: Handle,
    rb_dst: Handle,
    rb: u64,
) -> CommandBuffer {
    let cb = unsafe { vk.reusable_command_buffer() };
    unsafe {
        vk.begin(cb);
        if up > 0 {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: up,
            };
            (vk.copy_buffer)(cb, up_src, up_dst, 1, &region);
            vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            );
        }
        if let Some(s) = step {
            rec_step(vk, cb, s);
        }
        if rb > 0 {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: rb,
            };
            (vk.copy_buffer)(cb, rb_src, rb_dst, 1, &region);
            vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_HOST,
                ACCESS_TRANSFER_WRITE,
                ACCESS_HOST_READ,
            );
        }
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
    }
    cb
}

fn submit_infos(cbs: &[CommandBuffer]) -> (Vec<SubmitInfo>, Vec<CommandBuffer>) {
    // the SubmitInfo carries a POINTER into `owned` — a map closure's copy would dangle
    let owned: Vec<CommandBuffer> = cbs.to_vec();
    let infos = (0..owned.len())
        .map(|i| SubmitInfo {
            s_type: ST_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &owned[i],
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        })
        .collect();
    (infos, owned)
}

#[allow(clippy::too_many_arguments)] // the walk's knobs (name, cbs, write/read windows) stay flat
fn sample(
    name: &str,
    vk: &Vk,
    cbs: &[CommandBuffer],
    host_write: usize,
    hsrc_p: *mut u8,
    pattern: &[u8],
    rb_read: usize,
    hdst_p: *mut u8,
) {
    let (infos, _owned) = submit_infos(cbs);
    let k = cbs.len();
    let warm = || unsafe {
        for si in &infos {
            check((vk.submit)(vk.queue, 1, si, 0), "vkQueueSubmit");
        }
        check((vk.wait_idle)(vk.queue), "vkQueueWaitIdle");
    };
    let timed = || {
        if host_write > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(pattern.as_ptr(), hsrc_p, host_write);
            }
        }
        let t0 = Instant::now();
        unsafe {
            for si in &infos {
                check((vk.submit)(vk.queue, 1, si, 0), "vkQueueSubmit");
            }
            check((vk.wait_idle)(vk.queue), "vkQueueWaitIdle");
        }
        if rb_read > 0 {
            let s = unsafe { std::slice::from_raw_parts(hdst_p.cast::<f32>(), rb_read) };
            let mut acc = 0f32;
            for &v in s {
                acc += v;
            }
            std::hint::black_box(acc);
        }
        t0.elapsed().as_secs_f64() * 1e6 / k as f64
    };
    for _ in 0..WARM {
        warm();
    }
    let mut t: Vec<f64> = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        t.push(timed());
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = t[0];
    let med = (t[REPS / 2 - 1] + t[REPS / 2]) / 2.0;
    eprintln!(
        "[seamfloor] {name} k={k}: min {min:.1} µs median {med:.1} µs per submit ({REPS} reps)"
    );
}

fn fence_sample(name: &str, vk: &Vk, cb: CommandBuffer) {
    let fci = FenceCreateInfo {
        s_type: ST_FENCE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
    };
    let mut fence: Handle = 0;
    unsafe {
        check(
            (vk.create_fence)(vk.device, &fci, std::ptr::null(), &mut fence),
            "vkCreateFence",
        )
    };
    let (si, _owned) = submit_infos(&[cb]);
    let timed = || {
        let t0 = Instant::now();
        unsafe {
            check((vk.submit)(vk.queue, 1, &si[0], fence), "vkQueueSubmit");
            (vk.wait_fences)(vk.device, 1, &fence, 1, u64::MAX);
            (vk.reset_fences)(vk.device, 1, &fence);
        }
        t0.elapsed().as_secs_f64() * 1e6
    };
    for _ in 0..WARM {
        timed();
    }
    let mut t: Vec<f64> = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        t.push(timed());
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = t[0];
    let med = (t[REPS / 2 - 1] + t[REPS / 2]) / 2.0;
    eprintln!(
        "[seamfloor] {name} fence: min {min:.1} µs median {med:.1} µs per submit ({REPS} reps)"
    );
    unsafe { (vk.destroy_fence)(vk.device, fence, std::ptr::null()) };
}

fn main() {
    let vk = unsafe { Vk::load() }.expect("Vulkan device");
    eprintln!(
        "[seamfloor] device {} | primitive: vkQueueSubmit(fence 0, no semaphores) + \
         vkQueueWaitIdle (a WAIT-IDLE); fence arm = one reused vkFence, vkWaitForFences, \
         vkResetFences; the vendor layer loads no timeline-semaphore entry points",
        vk.device_name
    );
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
    // the trivial dispatch: the chain's own argmax finish (1 workgroup, reads 2·AMAX_P f32)
    let amaxp = unsafe { g.dev(2 * AMAX_P as usize * 4) };
    let amax_out = unsafe { g.dev(8) };
    let step = unsafe {
        make_step_named(
            &g,
            &argmax_finish_bytes(AMAX_P),
            &[amaxp, amax_out],
            1,
            1,
            "seamfloor_trivial",
        )
    };
    let dsrc = devlocal(&vk, RB_BIG + 4096); // device→host read-back source
    let (hdst, hdst_p) = mapped(&vk, RB_BIG + 4096); // its mapped destination
    let (hsrc, hsrc_p) = mapped(&vk, RB_BIG + 4096); // host→device upload source
    let ddst = devlocal(&vk, RB_BIG + 4096); // its device destination
                                             // patterned fills (the copies move real bytes)
    unsafe {
        let src = std::slice::from_raw_parts_mut(hsrc_p.cast::<f32>(), (RB_BIG / 4) as usize);
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i % 997) as f32 * 0.001;
        }
        let dst = std::slice::from_raw_parts_mut(hdst_p.cast::<f32>(), (RB_BIG / 4) as usize);
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (i % 13) as f32;
        }
    }
    let up8k: Vec<u8> = (0..RB_BIG as usize).map(|i| (i % 251) as u8).collect();

    // warm the card: 200 reps of the heaviest config before any sampling
    let warm_cb = record(&vk, Some(&step), hsrc, ddst, RB_BIG, dsrc, hdst, RB_BIG);
    for _ in 0..200 {
        unsafe { vk.submit_wait(warm_cb) };
    }

    // (name, dispatch, upload bytes, readback bytes)
    let cases: &[(&str, bool, u64, u64)] = &[
        ("empty", false, 0, 0),
        ("step1d", true, 0, 0),
        ("rb32", true, 0, RB_SMALL),
        ("rb8k", true, 0, RB_BIG),
        ("up8k", true, RB_BIG, 0),
    ];
    for k in [1usize, 2, 4] {
        for &(name, dispatch, up, rb) in cases {
            let (host_write, rb_read) = (up as usize, (rb / 4) as usize);
            let mut cbs = Vec::with_capacity(k);
            for _ in 0..k {
                let s = if dispatch { Some(&step) } else { None };
                cbs.push(record(&vk, s, hsrc, ddst, up, dsrc, hdst, rb));
            }
            sample(
                &format!("{name} (up {up} B rb {rb} B)"),
                &vk,
                &cbs,
                host_write,
                hsrc_p,
                &up8k,
                rb_read,
                hdst_p,
            );
        }
    }
    let empty_cb = record(&vk, None, hsrc, ddst, 0, dsrc, hdst, 0);
    fence_sample("empty", &vk, empty_cb);
    eprintln!("[seamfloor] done");
}
