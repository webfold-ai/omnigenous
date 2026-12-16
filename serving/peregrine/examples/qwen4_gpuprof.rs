//! The gpuprof driver: the qwen4 hc device chain stepped to chosen context positions with the
//! per-segment timers on (`SERVEFOLD_GPU_DEBUG=1` prints one `[gpuprof]` line per step). The
//! context fills with a repeated filler token; each target position is marked so its
//! `[gpuprof]` line lifts cleanly from the log, and a progress line every `PROGRESS` steps
//! gives the per-step cost.
//!
//! ```sh
//! cargo run --release -p peregrine --example qwen4_gpuprof -- <model.gguf> <tmax> <targets>
//! ```
//! `<targets>` is comma-separated context positions (the step decoding AT that position);
//! `jump:<pos>` reaches `<pos>` without walking every position in between (the device work at
//! a position is shape-bound — score and cut bound their loops by the pool count from
//! `params`, and nothing reads values the filler never wrote — so the jumped step does the
//! same work a walked step does; the receipt records which rows were jumped).
//!
//! `SERVEFOLD_GPUPROF_CPU=1` additionally steps the CPU reference (`cpu_step_qwen4exp`, the
//! grader `qwen4_device_tests` uses) beside the device chain and prints one `[gpuprof-acc]`
//! line per step: the worst |dev| against the CPU row and its scale. The bound those tests
//! enforce is worst |dev| ≤ 5% of the row scale; the summary line repeats it. (Timing runs
//! leave it off: the CPU arm's host time would inflate the submit_wait brackets.)

use apeiron::gpu::simt::Carrier;
use peregrine::serve::gpu::{GpuDecode, Qwen4Host};
use peregrine::serve::model::{cpu_step_qwen4exp, load_model_qwen4exp_gguf, Qwen4State};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .expect("usage: qwen4_gpuprof <model.gguf> <tmax> <targets e.g. 550,2154,jump:49152>");
    let tmax: u32 = args
        .get(1)
        .map(|s| s.parse().expect("tmax is a u32"))
        .unwrap_or(49154);
    let mut targets: Vec<(usize, bool)> = args
        .get(2)
        .map(|s| {
            s.split(',')
                .map(|p| {
                    if let Some(j) = p.strip_prefix("jump:") {
                        (j.parse().expect("jump target is a u32"), true)
                    } else {
                        (p.parse().expect("target is a position"), false)
                    }
                })
                .collect()
        })
        .unwrap_or_else(|| vec![(550, false), (2154, false), (49152, true)]);
    targets.sort_by_key(|&(p, _)| p);

    let t0 = std::time::Instant::now();
    let m = load_model_qwen4exp_gguf(&path, Carrier::Q4, false);
    eprintln!(
        "[gpuprof-run] model {path}: layers {} hc {} vocab {} in {:.1} s",
        m.layers.len(),
        m.cfg.hc,
        m.cfg.vocab,
        t0.elapsed().as_secs_f64()
    );
    let mut g = GpuDecode::new(&m, tmax).expect("the qwen4 device context builds");
    let mut host = Qwen4Host::new(&m.cfg);
    let vocab = m.cfg.vocab.max(1);
    let filler = 42 % vocab;
    eprintln!(
        "[gpuprof-run] tmax {tmax} targets {targets:?} filler {filler} debug {}",
        std::env::var("SERVEFOLD_GPU_DEBUG").unwrap_or_default()
    );

    let mut worst = 0f64;
    // SERVEFOLD_GPUPROF_HASH=1: one FNV-1a hash of each step's raw f32 logits, so a fix can be
    // proven bit-identical against a pre-fix walk (the receipt carries both hash runs).
    let hash = std::env::var("SERVEFOLD_GPUPROF_HASH")
        .map(|v| v != "0")
        .unwrap_or(false);
    let cpu_ref = std::env::var("SERVEFOLD_GPUPROF_CPU")
        .map(|v| v != "0")
        .unwrap_or(false);
    let mut reft = Qwen4State::new(&m.cfg);
    let (mut worst_abs, mut worst_rel, mut acc_steps) = (0f64, 0f64, 0usize);
    let mut marks: Vec<(usize, bool)> = targets;
    marks.sort_by_key(|&(p, _)| p);
    let mut mi = 0usize;
    let progress_every = 256usize;
    let mut since_progress = 0usize;
    let mut t_block = std::time::Instant::now();
    while mi < marks.len() {
        let (next_pos, jump) = marks[mi];
        mi += 1;
        // targets sorted; walk (or jump) to the next one
        if jump {
            assert!(next_pos < tmax as usize, "jump {next_pos} past tmax {tmax}");
            eprintln!(
                "[gpuprof-run] JUMP pos {} -> {next_pos} (state: filler; work is shape-bound)",
                host.pos
            );
            host.pos = next_pos;
        }
        while host.pos < next_pos {
            let t = if host.pos == 0 { 7 % vocab } else { filler };
            let logits = g.step_qwen4(&m, &mut host, t, true);
            let mut mx = 0f64;
            let mut bad = 0usize;
            for &v in logits {
                if v.is_finite() {
                    mx = mx.max(v.abs() as f64);
                } else {
                    bad += 1;
                }
            }
            worst = worst.max(mx);
            assert!(
                bad == 0,
                "non-finite logits at pos {}: {bad} lanes",
                host.pos - 1
            );
            if cpu_ref {
                let cpu = cpu_step_qwen4exp(&m, &mut reft, t);
                let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
                let worst = logits
                    .iter()
                    .zip(&cpu)
                    .map(|(&d, &c)| (f64::from(d) - c).abs())
                    .fold(0f64, f64::max);
                let rel = worst / scale.max(1e-9);
                worst_abs = worst_abs.max(worst);
                worst_rel = worst_rel.max(rel);
                acc_steps += 1;
                eprintln!(
                    "[gpuprof-acc] pos {} maxabs {worst:.3e} rel {rel:.3e} of scale {scale:.3e}",
                    host.pos - 1
                );
            }
            if hash {
                let mut h = 0xcbf29ce484222325u64;
                for v in logits {
                    for b in v.to_ne_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                eprintln!(
                    "[gpuprof-hash] pos {} hash {h:016x} n {}",
                    host.pos - 1,
                    logits.len()
                );
            }
            since_progress += 1;
            if since_progress >= progress_every {
                eprintln!(
                    "[gpuprof-run] pos {} |{progress_every} steps avg {:.0} ms/step, max|logit| {mx:.4}",
                    host.pos,
                    t_block.elapsed().as_secs_f64() * 1e3 / progress_every as f64
                );
                since_progress = 0;
                t_block = std::time::Instant::now();
            }
        }
        // the step AT the target: its own [gpuprof] line carries pos == target
        let t = if host.pos == 0 { 7 % vocab } else { filler };
        let ts = std::time::Instant::now();
        let logits = g.step_qwen4(&m, &mut host, t, true).to_vec();
        if cpu_ref {
            let cpu = cpu_step_qwen4exp(&m, &mut reft, t);
            let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = logits
                .iter()
                .zip(&cpu)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            let rel = worst / scale.max(1e-9);
            worst_abs = worst_abs.max(worst);
            worst_rel = worst_rel.max(rel);
            acc_steps += 1;
            eprintln!(
                "[gpuprof-acc] pos {next_pos} maxabs {worst:.3e} rel {rel:.3e} of scale {scale:.3e}"
            );
        }
        if hash {
            let mut h = 0xcbf29ce484222325u64;
            for v in &logits {
                for b in v.to_ne_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            eprintln!(
                "[gpuprof-hash] pos {} hash {h:016x} n {}",
                next_pos,
                logits.len()
            );
        }
        eprintln!(
            "[gpuprof-run] TARGET pos {} decoded in {:.0} ms wall, max|logit| {:.4}",
            next_pos,
            ts.elapsed().as_secs_f64() * 1e3,
            logits.iter().fold(0f32, |a: f32, &v| a.max(v.abs()))
        );
        worst = worst.max(logits.iter().map(|&v| v.abs() as f64).fold(0f64, f64::max));
    }
    eprintln!(
        "[gpuprof-run] done at pos {}, max|logit| over run {worst:.4}",
        host.pos
    );
    if cpu_ref {
        eprintln!(
            "[gpuprof-acc] done: {acc_steps} steps, worst maxabs {worst_abs:.3e}, worst rel \
{worst_rel:.3e} — device-test bound: worst |dev| ≤ 5% of the CPU row scale"
        );
    }
    // THE END-OF-RUN HOOKS: the route tally dump writes when `SERVEFOLD_ROUTE_TALLY_FILE`
    // names a file (a short run's tally feeds the pool's `SERVEFOLD_VRAM_POOL_PROFILE`); the
    // memory report prints under `SERVEFOLD_MEM=1` (the joint placement's per-layer lines and
    // bill included). Both no-op without their variables.
    peregrine::serve::model::route_tally_dump_if_armed();
    peregrine::serve::model::mem_report(&m, "gpuprof");
    // the clean shutdown (examples/qwen4_first_rank.rs has the note): skip the loader teardown.
    {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    unsafe { libc::_exit(0) };
}
