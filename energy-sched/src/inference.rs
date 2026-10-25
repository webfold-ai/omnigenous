//! Inference energy accounting: energy per request and per token, the steady-state window, average power, throughput per
//! watt, electricity cost and carbon, report types, and the time-energy Pareto recommendation, as pure functions.
//!
//! The ML.ENERGY Benchmark (Chung et al., NeurIPS 2025 Datasets and Benchmarks, arXiv:2505.06371), read in full:
//! - Section 3.2, Eq. 1: diffusion models are batched as a whole, `Energy_request = Energy_batch / B`
//!   ([`energy_per_request_batched`]).
//! - Section 3.2, Eq. 2: for LLMs, `Energy_request = Energy_steady / Tokens_steady x mean_i(Tokens_request,i)`, the mean
//!   energy per token in the steady state times the output tokens of the request ([`energy_per_token`],
//!   [`energy_per_request`], [`mean_energy_per_request`]).
//! - Section 3.2 / Figure 2: the steady state is when the batch is saturated at the server's maximum batch size
//!   ([`steady_window`]).
//! - Section 3.3: the time-energy Pareto frontier of the swept configurations and the minimum-energy configuration that
//!   meets a latency constraint ([`pareto_frontier`], [`recommend`]).
//! - Section 3.4, "Metrics": average power (steady-state energy over its duration), throughput per watt, electricity cost
//!   (energy x price), operational carbon (energy x carbon intensity) ([`average_power_w`], [`throughput_per_watt`],
//!   [`electricity_cost`], [`operational_grams_co2`]).
//!
//! "Where Do the Joules Go? Diagnosing Inference Energy Consumption" (arXiv:2601.22076) Section 2, Table 1 and Section 5.5:
//! per-response energy is per-token energy times output tokens; throughput per watt is the inverse of energy per unit work
//! (`Throughput / Power = (Work / Time) / (Energy / Time) = Work / Energy`, [`throughput_per_watt`]).
//!
//! Rust port, modified, of `mlenergy/benchmark/llm/benchmark.py` (ml-energy/benchmark, Apache-2.0, commit c1d6557; see
//! NOTICE): the `RequestTracker` steady-state rule (starts when `max_num_seqs` requests have returned a first token; ends when
//! `num_requests - max_num_seqs - 1` requests have finished, the `-1` ending it slightly early so no ramp-down is included),
//! `steady_state_energy_per_token = steady_energy / max(steady_tokens, 1)`, and per-generation energy as that times the
//! generation's output length; and of `calculate_steady_state_stats` in `prometheus.py` (gauges averaged over the window).
//! Note the paper's text describes the window end as the moment `N - B` requests have sent their first token; the released
//! code ends it on the finish count above. The code is what is ported.
//!
//! Not reproduced: the paper's recommendation examples (Llama 3.1 8B at a 100 ms TPOT target lands at a 77 ms frontier point
//! with 44% less energy than the minimum-latency configuration; Stable Diffusion 2.1 at a 5 s target lands at 3.63 s with 21%
//! less, Section 4.3) come from measured sweeps that are not published as numbers in the text. [`recommend`] computes the same
//! two quantities for any sweep you give it.

use crate::Res;

/// Joules per kilowatt-hour.
pub const J_PER_KWH: f64 = 3.6e6;

fn check_pos(name: &str, x: f64) -> Res<()> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be finite and > 0, got {x}"))
    }
}

fn check_nonneg(name: &str, x: f64) -> Res<()> {
    if x.is_finite() && x >= 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be finite and >= 0, got {x}"))
    }
}

/// Eq. 1: `Energy_batch / B` for a batch of `B` image or video generation requests.
pub fn energy_per_request_batched(batch_energy_j: f64, batch_size: u32) -> Res<f64> {
    check_nonneg("batch energy", batch_energy_j)?;
    if batch_size == 0 {
        return Err("batch size must be >= 1".into());
    }
    Ok(batch_energy_j / batch_size as f64)
}

/// `steady_state_energy / max(steady_state_tokens, 1)` as in `benchmark.py`: the divisor is clamped to 1 so a run that
/// produced no steady-state tokens (an error) does not divide by zero.
pub fn energy_per_token(steady_energy_j: f64, steady_tokens: u64) -> Res<f64> {
    check_nonneg("steady-state energy", steady_energy_j)?;
    Ok(steady_energy_j / steady_tokens.max(1) as f64)
}

/// Eq. 2 for one request: energy per token times that request's output tokens.
pub fn energy_per_request(energy_per_token_j: f64, output_tokens: u64) -> f64 {
    energy_per_token_j * output_tokens as f64
}

/// Eq. 2: `Energy_steady / Tokens_steady x (1/N) sum_i Tokens_request,i`.
pub fn mean_energy_per_request(steady_energy_j: f64, steady_tokens: u64, output_tokens: &[u64]) -> Res<f64> {
    if output_tokens.is_empty() {
        return Err("no requests".into());
    }
    let e = energy_per_token(steady_energy_j, steady_tokens)?;
    let mean = output_tokens.iter().sum::<u64>() as f64 / output_tokens.len() as f64;
    Ok(e * mean)
}

/// Section 3.4: average power over the steady state, `energy / duration`.
pub fn average_power_w(energy_j: f64, seconds: f64) -> Res<f64> {
    check_nonneg("energy", energy_j)?;
    check_pos("duration", seconds)?;
    Ok(energy_j / seconds)
}

/// Throughput divided by average power: work per second per watt, which is work per joule.
pub fn throughput_per_watt(work_per_second: f64, avg_power_w: f64) -> Res<f64> {
    check_nonneg("throughput", work_per_second)?;
    check_pos("average power", avg_power_w)?;
    Ok(work_per_second / avg_power_w)
}

/// Section 3.4: energy times the electricity price (`price_per_kwh` in whatever currency unit the caller prices in).
pub fn electricity_cost(energy_j: f64, price_per_kwh: f64) -> Res<f64> {
    check_nonneg("energy", energy_j)?;
    check_nonneg("price", price_per_kwh)?;
    Ok(energy_j / J_PER_KWH * price_per_kwh)
}

/// Section 3.4: energy times carbon intensity, in gCO2e.
pub fn operational_grams_co2(energy_j: f64, g_per_kwh: f64) -> Res<f64> {
    check_nonneg("energy", energy_j)?;
    check_nonneg("carbon intensity", g_per_kwh)?;
    Ok(energy_j / J_PER_KWH * g_per_kwh)
}

/// The steady-state window of an LLM benchmark run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteadyWindow {
    pub start_s: f64,
    pub end_s: f64,
}

impl SteadyWindow {
    pub fn duration_s(&self) -> f64 {
        self.end_s - self.start_s
    }

    pub fn contains(&self, t: f64) -> bool {
        self.start_s <= t && t <= self.end_s
    }
}

/// The window of `benchmark.py`'s `RequestTracker`. `first_token_s` and `finish_s` are the times (any order) at which each
/// request returned its first token and finished; `max_num_seqs` is the server's maximum batch size and `num_requests` the
/// number submitted. Start: the instant the `max_num_seqs`-th first token arrived. End: the instant the
/// `(num_requests - max_num_seqs - 1)`-th request finished.
pub fn steady_window(first_token_s: &[f64], finish_s: &[f64], max_num_seqs: usize, num_requests: usize) -> Res<SteadyWindow> {
    if max_num_seqs == 0 || num_requests == 0 {
        return Err("steady window: max_num_seqs and num_requests must be >= 1".into());
    }
    if num_requests < 2 * max_num_seqs + 2 {
        return Err(format!(
            "steady window: {num_requests} requests cannot reach a steady state at batch size {max_num_seqs} (need at least {})",
            2 * max_num_seqs + 2
        ));
    }
    if first_token_s.len() < max_num_seqs || finish_s.len() < num_requests - max_num_seqs - 1 {
        return Err("steady window: fewer first-token / finish times than the rule needs".into());
    }
    if first_token_s.iter().chain(finish_s).any(|t| !t.is_finite()) {
        return Err("steady window: times must be finite".into());
    }
    let mut ft = first_token_s.to_vec();
    ft.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut fin = finish_s.to_vec();
    fin.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let start_s = ft[max_num_seqs - 1];
    let end_s = fin[num_requests - max_num_seqs - 2];
    if end_s <= start_s {
        return Err(format!("steady window: ends ({end_s}) before it starts ({start_s})"));
    }
    Ok(SteadyWindow { start_s, end_s })
}

/// `calculate_steady_state_stats`, gauges only: the mean of a sampled gauge (`vllm:kv_cache_usage_perc`,
/// `vllm:num_requests_running`, ...) over the snapshots whose timestamp lies in the window. `None` if none does.
pub fn gauge_mean_in_window(samples: &[(f64, f64)], window: &SteadyWindow) -> Option<f64> {
    let v: Vec<f64> = samples.iter().filter(|(t, _)| window.contains(*t)).map(|(_, x)| *x).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// What one LLM benchmark run measured.
#[derive(Clone, Debug, PartialEq)]
pub struct LlmRun {
    pub model: String,
    pub gpu_model: String,
    pub num_gpus: u32,
    /// `max_num_seqs`.
    pub max_batch: u32,
    /// GPU energy over the steady-state window, joules (summed over GPUs).
    pub steady_energy_j: f64,
    pub steady_seconds: f64,
    pub steady_tokens: u64,
    /// Output tokens of every completed request.
    pub output_tokens: Vec<u64>,
    /// Median inter-token latency, seconds, if recorded.
    pub median_itl_s: Option<f64>,
    /// Mean KV cache utilisation (0..1) and mean running requests inside the window, if recorded.
    pub kv_cache_util: Option<f64>,
    pub mean_running: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LlmReport {
    pub energy_per_token_j: f64,
    pub energy_per_response_j: f64,
    pub avg_power_w: f64,
    /// Steady-state output tokens per second, all GPUs.
    pub token_throughput: f64,
    pub tokens_per_s_per_w: f64,
    pub mean_output_tokens: f64,
}

pub fn report_llm(run: &LlmRun) -> Res<LlmReport> {
    let e_tok = energy_per_token(run.steady_energy_j, run.steady_tokens)?;
    let power = average_power_w(run.steady_energy_j, run.steady_seconds)?;
    let thr = run.steady_tokens as f64 / run.steady_seconds;
    let e_resp = mean_energy_per_request(run.steady_energy_j, run.steady_tokens, &run.output_tokens)?;
    let mean_tokens = run.output_tokens.iter().sum::<u64>() as f64 / run.output_tokens.len() as f64;
    Ok(LlmReport {
        energy_per_token_j: e_tok,
        energy_per_response_j: e_resp,
        avg_power_w: power,
        token_throughput: thr,
        tokens_per_s_per_w: throughput_per_watt(thr, power)?,
        mean_output_tokens: mean_tokens,
    })
}

/// What one diffusion benchmark run measured (whole batches).
#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionRun {
    pub model: String,
    pub gpu_model: String,
    pub num_gpus: u32,
    pub batch_size: u32,
    pub batch_energy_j: f64,
    /// Time to generate the whole batch.
    pub batch_seconds: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionReport {
    pub energy_per_request_j: f64,
    pub avg_power_w: f64,
    pub requests_per_s: f64,
    pub requests_per_s_per_w: f64,
}

pub fn report_diffusion(run: &DiffusionRun) -> Res<DiffusionReport> {
    let e = energy_per_request_batched(run.batch_energy_j, run.batch_size)?;
    let power = average_power_w(run.batch_energy_j, run.batch_seconds)?;
    let rps = run.batch_size as f64 / run.batch_seconds;
    Ok(DiffusionReport {
        energy_per_request_j: e,
        avg_power_w: power,
        requests_per_s: rps,
        requests_per_s_per_w: throughput_per_watt(rps, power)?,
    })
}

/// One swept configuration, reduced to what the frontier and the diagnosis need. "Work" is whatever the task's energy is
/// quoted per: a token for LLMs, a request for diffusion.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigPoint {
    pub label: String,
    pub gpu_model: String,
    pub num_gpus: u32,
    /// The configured batch size (`max_num_seqs`, or the diffusion batch).
    pub batch_size: u32,
    /// The latency the application constrains: median inter-token latency for chat, generation latency otherwise (Section 3.3).
    pub latency_s: f64,
    pub energy_per_work_j: f64,
    /// Work per second, all GPUs.
    pub throughput: f64,
    pub avg_power_w: f64,
    /// Mean KV cache utilisation (0..1), mean running requests, if measured.
    pub kv_cache_util: Option<f64>,
    pub mean_running: Option<f64>,
}

impl ConfigPoint {
    pub fn validate(&self) -> Res<()> {
        let w = format!("config '{}'", self.label);
        check_pos(&format!("{w}: latency"), self.latency_s)?;
        check_pos(&format!("{w}: energy per work"), self.energy_per_work_j)?;
        check_pos(&format!("{w}: throughput"), self.throughput)?;
        check_pos(&format!("{w}: average power"), self.avg_power_w)?;
        if self.batch_size == 0 || self.num_gpus == 0 {
            return Err(format!("{w}: batch size and GPU count must be >= 1"));
        }
        for (n, x) in [("kv cache util", self.kv_cache_util), ("mean running", self.mean_running)] {
            if let Some(v) = x {
                check_nonneg(&format!("{w}: {n}"), v)?;
            }
        }
        if self.kv_cache_util.is_some_and(|u| u > 1.0 + 1e-9) {
            return Err(format!("{w}: kv cache util is a fraction in [0, 1]"));
        }
        Ok(())
    }

    /// Throughput per watt of this point (Section 3.4, "Where Do the Joules Go?" Section 5.4).
    pub fn throughput_per_watt(&self) -> f64 {
        self.throughput / self.avg_power_w
    }
}

/// The Pareto frontier of (latency, energy per work): indices into `points`, ascending latency, strictly descending
/// energy. A configuration is dropped if another is at least as fast and at least as frugal and better in one of the two
/// (ties on both keep the first by index).
pub fn pareto_frontier(points: &[ConfigPoint]) -> Res<Vec<usize>> {
    for p in points {
        p.validate()?;
    }
    let mut idx: Vec<usize> = (0..points.len()).collect();
    idx.sort_by(|&a, &b| {
        points[a]
            .latency_s
            .partial_cmp(&points[b].latency_s)
            .unwrap()
            .then(points[a].energy_per_work_j.partial_cmp(&points[b].energy_per_work_j).unwrap())
            .then(a.cmp(&b))
    });
    let mut out: Vec<usize> = Vec::new();
    let mut best_e = f64::INFINITY;
    for i in idx {
        if points[i].energy_per_work_j < best_e {
            best_e = points[i].energy_per_work_j;
            out.push(i);
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recommendation {
    /// Index of the minimum-energy configuration meeting the latency target.
    pub chosen: usize,
    /// Index of the configuration that simply minimises latency.
    pub min_latency: usize,
    /// `1 - E(chosen) / E(min_latency)`.
    pub energy_savings: f64,
    pub frontier: Vec<usize>,
}

/// Section 3.3: the minimum-energy configuration whose latency is within `latency_target_s`, and its saving against the
/// configuration that minimises latency. `Err` if no configuration meets the target.
pub fn recommend(points: &[ConfigPoint], latency_target_s: f64) -> Res<Recommendation> {
    check_pos("latency target", latency_target_s)?;
    let frontier = pareto_frontier(points)?;
    if frontier.is_empty() {
        return Err("no configurations".into());
    }
    let min_latency = frontier[0];
    let chosen = frontier.iter().copied().rfind(|&i| points[i].latency_s <= latency_target_s).ok_or_else(|| {
        format!("no configuration meets the latency target {latency_target_s} s (fastest is {} s)", points[min_latency].latency_s)
    })?;
    let savings = 1.0 - points[chosen].energy_per_work_j / points[min_latency].energy_per_work_j;
    Ok(Recommendation { chosen, min_latency, energy_savings: savings, frontier })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxflow::testutil::Rng;

    fn pt(label: &str, batch: u32, lat: f64, e: f64) -> ConfigPoint {
        ConfigPoint {
            label: label.into(),
            gpu_model: "H100".into(),
            num_gpus: 1,
            batch_size: batch,
            latency_s: lat,
            energy_per_work_j: e,
            throughput: batch as f64 / lat,
            avg_power_w: 400.0,
            kv_cache_util: None,
            mean_running: None,
        }
    }

    // "Where Do the Joules Go?" (arXiv:2601.22076) Table 1, page 2: Qwen 3 32B on 1x B200. Per-response energy is energy per
    // token at the task's maximum batch size times the mean output tokens (Section 2 and Observation 1).
    //   Text Conversation:  max BS 512, 627 tokens,  0.151 J/token @ max BS, 95 J per response
    //   Problem Solving:    max BS 128, 7,035 tokens, 0.312 J/token @ max BS, 2,192 J per response
    //   ratios 11x tokens, 2.1x energy per token at max BS, 23x per response.
    // The table's energy/token figures are rounded to three decimals, so the products agree to rounding only.
    #[test]
    fn table_1_energy_per_response_is_energy_per_token_times_tokens() {
        let conv = energy_per_request(0.151, 627);
        let solving = energy_per_request(0.312, 7035);
        assert!((conv - 95.0).abs() / 95.0 < 0.005, "{conv}");
        assert!((solving - 2192.0).abs() / 2192.0 < 0.0025, "{solving}");
        assert!((7035.0f64 / 627.0 - 11.0).abs() < 0.3);
        assert!((0.312f64 / 0.151 - 2.1).abs() < 0.05);
        assert!((2192.0f64 / 95.0 - 23.0).abs() < 0.2);
        // Observation 1: mean 4,625 J against 184 J is the quoted 25x.
        assert!((4625.0f64 / 184.0 - 25.0).abs() < 0.2);
    }

    // Eq. 2 with the table's own pieces: a run whose steady state burned E joules over T tokens.
    #[test]
    fn equation_2_recovers_the_per_response_energy() {
        // Construct a steady state that gives 0.151 J/token exactly, then ask for the mean over requests averaging 627 tokens.
        let tokens = 1_000_000u64;
        let steady_e = 0.151 * tokens as f64;
        let outputs = [600u64, 654, 627, 627];
        let e = mean_energy_per_request(steady_e, tokens, &outputs).unwrap();
        assert!((e - 0.151 * 627.0).abs() < 1e-9);
        assert!(mean_energy_per_request(1.0, 1, &[]).is_err());
    }

    #[test]
    fn equation_1_divides_the_batch() {
        assert_eq!(energy_per_request_batched(1200.0, 8).unwrap(), 150.0);
        assert!(energy_per_request_batched(1.0, 0).is_err());
        assert!(energy_per_request_batched(-1.0, 2).is_err());
    }

    #[test]
    fn zero_steady_tokens_do_not_divide_by_zero() {
        // benchmark.py: max(steady_state_tokens, 1)
        assert_eq!(energy_per_token(5.0, 0).unwrap(), 5.0);
    }

    #[test]
    fn throughput_per_watt_is_the_inverse_of_energy_per_work() {
        // 5,000 tokens/s at 400 W is 12.5 tokens/s/W; energy per token is 400/5000 = 0.08 J, whose inverse is 12.5.
        let tpw = throughput_per_watt(5000.0, 400.0).unwrap();
        assert_eq!(tpw, 12.5);
        let e_per_token = average_power_w(400.0 * 10.0, 10.0).unwrap() / 5000.0;
        assert!((1.0 / e_per_token - tpw).abs() < 1e-12);
        assert!(throughput_per_watt(1.0, 0.0).is_err());
    }

    #[test]
    fn cost_and_carbon_scale_linearly() {
        assert!((electricity_cost(J_PER_KWH, 0.25).unwrap() - 0.25).abs() < 1e-12);
        assert!((operational_grams_co2(2.0 * J_PER_KWH, 300.0).unwrap() - 600.0).abs() < 1e-9);
        assert!(operational_grams_co2(1.0, -1.0).is_err());
    }

    #[test]
    fn steady_window_follows_the_request_tracker_rule() {
        // 10 requests, batch 2: start at the 2nd first token, end at the (10 - 2 - 1) = 7th finish.
        let first: Vec<f64> = (0..10).map(|i| i as f64).collect(); // first tokens at 0..9
        let fin: Vec<f64> = (0..10).map(|i| 10.0 + i as f64).collect(); // finishes at 10..19
        let w = steady_window(&first, &fin, 2, 10).unwrap();
        assert_eq!(w.start_s, 1.0);
        assert_eq!(w.end_s, 16.0);
        assert_eq!(w.duration_s(), 15.0);
        // order of the inputs does not matter
        let mut f2 = first.clone();
        f2.reverse();
        assert_eq!(steady_window(&f2, &fin, 2, 10).unwrap(), w);
    }

    #[test]
    fn steady_window_rejects_runs_too_short_to_saturate() {
        assert!(steady_window(&[0.0; 4], &[1.0; 4], 2, 4).is_err());
        assert!(steady_window(&[0.0], &[1.0], 0, 4).is_err());
        assert!(steady_window(&[1.0, 2.0], &[0.5; 10], 2, 10).is_err(), "finish before start");
        assert!(steady_window(&[f64::NAN; 10], &[1.0; 10], 2, 10).is_err());
    }

    #[test]
    fn gauge_mean_uses_the_window_inclusively() {
        let w = SteadyWindow { start_s: 2.0, end_s: 4.0 };
        let s = [(1.0, 100.0), (2.0, 10.0), (3.0, 20.0), (4.0, 30.0), (5.0, 999.0)];
        assert_eq!(gauge_mean_in_window(&s, &w), Some(20.0));
        assert_eq!(gauge_mean_in_window(&[(9.0, 1.0)], &w), None);
    }

    #[test]
    fn llm_report_ties_the_pieces_together() {
        let run = LlmRun {
            model: "m".into(),
            gpu_model: "B200".into(),
            num_gpus: 1,
            max_batch: 512,
            steady_energy_j: 15_100.0,
            steady_seconds: 50.0,
            steady_tokens: 100_000,
            output_tokens: vec![627, 627],
            median_itl_s: Some(0.02),
            kv_cache_util: Some(0.5),
            mean_running: Some(500.0),
        };
        let r = report_llm(&run).unwrap();
        assert!((r.energy_per_token_j - 0.151).abs() < 1e-12);
        assert!((r.energy_per_response_j - 0.151 * 627.0).abs() < 1e-9);
        assert!((r.avg_power_w - 302.0).abs() < 1e-9);
        assert!((r.token_throughput - 2000.0).abs() < 1e-9);
        assert!((r.tokens_per_s_per_w * r.avg_power_w - r.token_throughput).abs() < 1e-9);
        assert!((1.0 / r.energy_per_token_j - r.tokens_per_s_per_w).abs() / r.tokens_per_s_per_w < 1e-9, "inverse of energy per work");
        let bad = LlmRun { steady_seconds: 0.0, ..run };
        assert!(report_llm(&bad).is_err());
    }

    #[test]
    fn diffusion_report() {
        let r = report_diffusion(&DiffusionRun {
            model: "sd".into(),
            gpu_model: "H100".into(),
            num_gpus: 1,
            batch_size: 4,
            batch_energy_j: 2000.0,
            batch_seconds: 8.0,
        })
        .unwrap();
        assert_eq!(r.energy_per_request_j, 500.0);
        assert_eq!(r.avg_power_w, 250.0);
        assert_eq!(r.requests_per_s, 0.5);
        assert!((r.requests_per_s_per_w * r.energy_per_request_j - 1.0).abs() < 1e-12, "req/s/W is 1 / (J per request)");
    }

    #[test]
    fn frontier_drops_dominated_points() {
        let pts = vec![
            pt("a", 8, 0.02, 0.9),
            pt("b", 32, 0.04, 0.5),
            pt("c", 64, 0.05, 0.6), /* dominated by b */
            pt("d", 128, 0.09, 0.3),
            pt("e", 16, 0.02, 1.0),
        ];
        let f = pareto_frontier(&pts).unwrap();
        assert_eq!(f, vec![0, 1, 3]);
        // strictly increasing latency, strictly decreasing energy
        for w in f.windows(2) {
            assert!(pts[w[0]].latency_s < pts[w[1]].latency_s && pts[w[0]].energy_per_work_j > pts[w[1]].energy_per_work_j);
        }
    }

    #[test]
    fn recommend_picks_min_energy_within_the_target_and_reports_savings() {
        let pts = vec![pt("a", 8, 0.02, 0.9), pt("b", 32, 0.04, 0.5), pt("d", 128, 0.09, 0.3)];
        let r = recommend(&pts, 0.05).unwrap();
        assert_eq!((r.chosen, r.min_latency), (1, 0));
        assert!((r.energy_savings - (1.0 - 0.5 / 0.9)).abs() < 1e-12);
        let r2 = recommend(&pts, 1.0).unwrap();
        assert_eq!(r2.chosen, 2);
        let r3 = recommend(&pts, 0.02).unwrap();
        assert_eq!((r3.chosen, r3.energy_savings), (0, 0.0));
        assert!(recommend(&pts, 0.01).is_err());
        assert!(recommend(&[], 1.0).is_err());
        assert!(recommend(&pts, 0.0).is_err());
    }

    /// Against brute force: the recommendation is the lowest-energy feasible point in the whole sweep.
    #[test]
    fn recommendation_is_the_brute_force_minimum() {
        let mut rng = Rng(0xC2B2AE3D27D4EB4F);
        for _ in 0..300 {
            let n = 2 + rng.below(10) as usize;
            let pts: Vec<ConfigPoint> = (0..n).map(|i| pt(&format!("p{i}"), 1 + i as u32, 0.01 + rng.unit(), 0.05 + rng.unit())).collect();
            let target = 0.01 + 1.2 * rng.unit();
            let brute = pts.iter().filter(|p| p.latency_s <= target).map(|p| p.energy_per_work_j).fold(f64::INFINITY, f64::min);
            match recommend(&pts, target) {
                Ok(r) => assert_eq!(pts[r.chosen].energy_per_work_j, brute),
                Err(_) => assert!(brute.is_infinite()),
            }
        }
    }

    #[test]
    fn config_validation() {
        let mut p = pt("x", 8, 0.02, 0.5);
        assert!(p.validate().is_ok());
        p.kv_cache_util = Some(1.5);
        assert!(p.validate().is_err());
        p.kv_cache_util = None;
        p.batch_size = 0;
        assert!(p.validate().is_err());
        assert!(pareto_frontier(&[ConfigPoint { latency_s: 0.0, ..pt("y", 1, 1.0, 1.0) }]).is_err());
    }
}
