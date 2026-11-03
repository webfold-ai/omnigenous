//! Property tests through the public API: the pipeline frontier against brute force, determinism, and the CLI binary.

use energy_sched::pd::PdConfig;
use energy_sched::pipeline::{InstKind, PipelineFrontier, ScheduleKind, StageProfile};
use energy_sched::profile::{ExecOption, OpProfile};

/// Options lying on an exact exponential `a e^(b (t - t_min)) + c` at integer times (unit 1.0 s, no blocking power).
fn exp_profile(name: &str, t_min: u32, t_max: u32, a: f64, b: f64, c: f64) -> OpProfile {
    let opts: Vec<ExecOption> =
        (t_min..=t_max).map(|t| ExecOption::new(3000 - t, t as f64, a * (b * (t - t_min) as f64).exp() + c).unwrap()).collect();
    OpProfile::build(name, &opts, 1.0, 0.0, 1.0).unwrap()
}

fn tiny_stages(seed: u64) -> Vec<StageProfile> {
    let mut x = seed;
    let mut next = || {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        (x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..2)
        .map(|s| {
            let mut mk = |n: &str| {
                let t_min = 2 + (next() * 2.0) as u32; // 2..3
                exp_profile(&format!("s{s}{n}"), t_min, t_min + 2, 8.0 + 30.0 * next(), -(0.2 + 0.6 * next()), 1.0 + 3.0 * next())
            };
            StageProfile { forward: mk("f"), backward: mk("b") }
        })
        .collect()
}

/// 2 stages x 2 microbatches = 8 computations, 3 options each: 6,561 assignments to enumerate.
#[test]
fn pipeline_frontier_equals_brute_force_over_all_frequency_assignments() {
    for seed in [3u64, 7, 11, 19, 23, 31] {
        let stages = tiny_stages(seed.wrapping_mul(0x9E3779B97F4A7C15));
        let pf = PipelineFrontier::characterise(ScheduleKind::Sync1F1B, 2, stages.clone(), 0.0, &PdConfig::default()).unwrap();
        let aoa = pf.dag.dag.to_aoa().unwrap();
        let ins = &pf.dag.instructions;
        let profile = |k: usize| {
            let st = &stages[ins[k].stage];
            if ins[k].kind == InstKind::Forward {
                &st.forward
            } else {
                &st.backward
            }
        };
        let n = ins.len();
        assert_eq!(n, 8);
        for pt in &pf.frontier.points {
            let mut best = f64::INFINITY;
            let mut dur = vec![0i64; n + 2];
            let mut idx = vec![0i64; n];
            loop {
                for k in 0..n {
                    let p = profile(k);
                    dur[k] = p.min_duration() + idx[k];
                }
                if aoa.total_time(&dur) <= pt.quant_time {
                    let cost: f64 = (0..n).map(|k| profile(k).cost_at(dur[k])).sum();
                    best = best.min(cost);
                }
                let mut k = 0;
                loop {
                    if k == n {
                        break;
                    }
                    idx[k] += 1;
                    if idx[k] <= profile(k).max_duration() - profile(k).min_duration() {
                        break;
                    }
                    idx[k] = 0;
                    k += 1;
                }
                if k == n {
                    break;
                }
            }
            assert!(
                (pt.model_cost - best).abs() < 1e-4 * best.max(1.0),
                "seed {seed} T={} pd {} brute {best}",
                pt.quant_time,
                pt.model_cost
            );
        }
    }
}

#[test]
fn characterisation_is_deterministic() {
    let a = PipelineFrontier::characterise(ScheduleKind::Sync1F1B, 3, tiny_stages(5), 10.0, &PdConfig::default()).unwrap();
    let b = PipelineFrontier::characterise(ScheduleKind::Sync1F1B, 3, tiny_stages(5), 10.0, &PdConfig::default()).unwrap();
    assert_eq!(a.frontier.points, b.frontier.points);
    assert_eq!(a.plan_for(Some(9.0)).unwrap(), b.plan_for(Some(9.0)).unwrap());
}

#[test]
fn the_binary_prints_the_same_bytes_twice_and_fails_with_status_2() {
    let exe = env!("CARGO_BIN_EXE_energy-sched");
    let run = |args: &[&str]| std::process::Command::new(exe).args(args).output().unwrap();
    let dir = std::env::temp_dir().join(format!("energy-sched-bin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sample = run(&["example", "frontier"]);
    assert!(sample.status.success());
    let path = dir.join("frontier.json");
    std::fs::write(&path, &sample.stdout).unwrap();
    let p = path.to_str().unwrap();
    let a = run(&["frontier", p, "--json"]);
    let b = run(&["frontier", p, "--json"]);
    assert!(a.status.success() && a.stdout == b.stdout && !a.stdout.is_empty());
    let bad = run(&["frontier", "/nonexistent.json"]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).starts_with("error:"));
}
