use energy_sched::dag::AonDag;
use energy_sched::pd::*;
use energy_sched::profile::*;
fn exp_profile(t_min: u32, t_max: u32, a: f64, b: f64, c: f64) -> OpProfile {
    let opts: Vec<ExecOption> = (t_min..=t_max).map(|t| ExecOption::new(3000 - t, t as f64, a * (b * (t - t_min) as f64).exp() + c).unwrap()).collect();
    OpProfile::build("x", &opts, 1.0, 0.0, 1.0).unwrap()
}
#[test]
fn probe() {
    let mut x: u64 = 0xBEEF1234567;
    let mut r = move || { x ^= x >> 12; x ^= x << 25; x ^= x >> 27; (x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 };
    let mut found = 0;
    for _ in 0..150000 {
        let n = 4 + (r() * 2.0) as usize;
        let mut deps = vec![];
        for u in 0..n { for v in u + 1..n { if r() < 0.4 { deps.push((u, v)); } } }
        let params: Vec<(u32,u32,f64,f64)> = (0..n).map(|_| { let t_min = 2 + (r() * 3.0) as u32; (t_min, t_min + 3 + (r() * 4.0) as u32, ((1.0 + 200.0 * r() * r())*100.0).round()/100.0, -(((0.1 + 0.9 * r())*100.0).round()/100.0)) }).collect();
        let profiles: Vec<OpProfile> = params.iter().map(|&(a,b,c,d)| exp_profile(a,b,c,d,1.0)).collect();
        let dag = AonDag::with_source_and_sink(n, &deps).unwrap();
        let mut np: Vec<Option<usize>> = (0..n).map(Some).collect(); np.push(None); np.push(None);
        let pr = PdProblem { dag, node_profile: np, profiles: profiles.clone() };
        let f = solve(&pr, &PdConfig::default()).unwrap();
        let interior = f.points.windows(2).any(|w| (0..n).any(|i| w[1].durations[i] > w[0].durations[i] && w[0].durations[i] > profiles[i].min_duration()));
        if interior { found += 1; if found <= 3 { println!("CASE deps={deps:?} params={params:?}"); } }
    }
    println!("found {found}");
}
