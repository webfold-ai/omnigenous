//! Gaussian Thompson sampling over batch sizes (paper section 4.3, Algorithms 1 and 2).
//!
//! Rust port, modified, of `zeus/optimizer/batch_size/server/mab.py::GaussianTS` (Apache-2.0, ml-energy/zeus).
//!
//! Model: the cost of a batch size is Gaussian with unknown mean; the belief about the mean is the conjugate Gaussian
//! `N(mu_b, sigma_b^2)`. Zeus works with rewards, `reward = -cost`, and picks the arm with the largest sampled expected
//! reward; that is Algorithm 1's "arm with the smallest mean cost sample" with the sign flipped.
//!
//! Algorithm 2 (Observe), in the precision form the code uses: with rewards `R_b`, population variance
//! `v = Var(R_b)` (numpy `np.var`, ddof 0), reward precision `1/v`, prior precision `p0` and prior mean `m0`:
//! `prec = p0 + |R_b| / v`, `mean = (p0 * m0 + sum(R_b) / v) / prec`. With a single observation, or identical
//! observations, `v = 0`: precision is infinite and the arm's sample is exactly its mean ("sampling yields that exact
//! observation"). The paper's default prior is flat (zero precision, "zero mean and infinite variance").
//!
//! Exploration: before any sampling, arms with fewer than `num_exploration` observations are tried first, in a random
//! order (random so that concurrent submissions do not duplicate each other, section 4.4).
//!
//! Differences: our own RNG (not bit-compatible with numpy); arms are kept sorted by batch size.

use crate::cost::Res;
use crate::rng::Xoshiro256pp;

#[derive(Clone, Debug, PartialEq)]
pub struct ArmState {
    pub batch_size: u32,
    pub param_mean: f64,
    /// May be infinite.
    pub param_precision: f64,
    /// May be infinite.
    pub reward_precision: f64,
    pub num_observations: usize,
}

/// Population variance (divide by n), as `np.var`.
pub fn population_variance(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n
}

/// Fit one arm from all its (windowed) rewards, from the prior. Zeus `GaussianTS._fit_arm`.
pub fn fit_arm(batch_size: u32, prior_mean: f64, prior_precision: f64, rewards: &[f64]) -> Res<ArmState> {
    if rewards.is_empty() {
        return Err("No rewards to fit the arm.".into());
    }
    if rewards.iter().any(|r| !r.is_finite()) {
        return Err("rewards must be finite".into());
    }
    let var = population_variance(rewards);
    let reward_precision = if var == 0.0 { f64::INFINITY } else { 1.0 / var };
    let (param_mean, param_precision) = if reward_precision.is_infinite() {
        (rewards.iter().sum::<f64>() / rewards.len() as f64, f64::INFINITY)
    } else {
        let prec = prior_precision + rewards.len() as f64 * reward_precision;
        (((prior_precision * prior_mean) + reward_precision * rewards.iter().sum::<f64>()) / prec, prec)
    };
    Ok(ArmState { batch_size, param_mean, param_precision, reward_precision, num_observations: rewards.len() })
}

/// The rewards an arm is refitted from after a new observation. History is oldest-first. With `window_size > 0` only the
/// most recent `window_size - 1` historic rewards plus the new one are kept (Zeus: the DB returns the newest
/// `window_size`, one is dropped to make room); `0` keeps everything. Section 4.4, "Handling data drift".
pub fn windowed_rewards(history_oldest_first: &[f64], new_reward: f64, window_size: usize) -> Vec<f64> {
    let keep = if window_size == 0 { history_oldest_first.len() } else { history_oldest_first.len().min(window_size - 1) };
    let mut v = history_oldest_first[history_oldest_first.len() - keep..].to_vec();
    v.push(new_reward);
    v
}

/// Choose the next batch size (Algorithm 1 in reward form).
pub fn predict(rng: &mut Xoshiro256pp, arms: &[ArmState], num_exploration: usize) -> Res<u32> {
    if arms.is_empty() {
        return Err("no arms to choose from".into());
    }
    // Exploration-only phase, in random order.
    let mut order: Vec<usize> = (0..arms.len()).collect();
    rng.shuffle(&mut order);
    for i in order {
        if arms[i].num_observations < num_exploration {
            return Ok(arms[i].batch_size);
        }
    }
    // Thompson sampling phase.
    let mut best: Option<(f64, u32)> = None;
    for a in arms {
        if a.param_precision == 0.0 || a.param_precision.is_nan() {
            return Err(format!("arm {} has no usable belief (precision {})", a.batch_size, a.param_precision));
        }
        let sample = rng.normal(a.param_mean, (1.0 / a.param_precision).sqrt());
        if best.is_none_or(|(s, _)| sample > s) {
            best = Some((sample, a.batch_size));
        }
    }
    Ok(best.unwrap().1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_is_population_variance() {
        assert_eq!(population_variance(&[-10.0, -12.0]), 1.0);
        assert_eq!(population_variance(&[3.0, 3.0, 3.0]), 0.0);
        assert!((population_variance(&[1.0, 2.0, 3.0, 4.0]) - 1.25).abs() < 1e-15);
    }

    // Hand-derived from Algorithm 2 in precision form (see module docs); not copied from any run.
    #[test]
    fn flat_prior_posterior_is_the_sample_mean_with_precision_n_over_var() {
        let a = fit_arm(64, 0.0, 0.0, &[-10.0, -12.0]).unwrap();
        assert_eq!((a.param_mean, a.param_precision, a.reward_precision, a.num_observations), (-11.0, 2.0, 1.0, 2));
    }

    #[test]
    fn informative_prior_shrinks_toward_the_prior_mean() {
        // prior N(-5, precision 1); rewards -10, -12 (var 1, precision 1): prec = 1 + 2 = 3; mean = (1*-5 + 1*-22)/3 = -9.
        let a = fit_arm(64, -5.0, 1.0, &[-10.0, -12.0]).unwrap();
        assert_eq!((a.param_mean, a.param_precision), (-9.0, 3.0));
    }

    #[test]
    fn matches_the_papers_algorithm_2_variance_form() {
        // Alg. 2: s2 = Var(C); post_var = (|C|/s2 + 1/s0^2)^-1; post_mean = post_var * (m0/s0^2 + sum(C)/s2).
        let (m0, p0) = (-3.0, 0.25); // prior variance 4
        let r = [-10.0, -12.5, -9.0, -11.0];
        let s2 = population_variance(&r);
        let post_var = 1.0 / (r.len() as f64 / s2 + 1.0 / 4.0);
        let post_mean = post_var * (m0 / 4.0 + r.iter().sum::<f64>() / s2);
        let a = fit_arm(1, m0, p0, &r).unwrap();
        assert!((1.0 / a.param_precision - post_var).abs() < 1e-12);
        assert!((a.param_mean - post_mean).abs() < 1e-12);
    }

    #[test]
    fn single_or_identical_observations_give_infinite_precision() {
        let a = fit_arm(8, 0.0, 0.0, &[-7.0]).unwrap();
        assert_eq!((a.param_mean, a.param_precision, a.reward_precision), (-7.0, f64::INFINITY, f64::INFINITY));
        let b = fit_arm(8, -100.0, 5.0, &[-7.0, -7.0, -7.0]).unwrap();
        assert_eq!((b.param_mean, b.param_precision), (-7.0, f64::INFINITY), "infinite reward precision overrides the prior");
        assert!(fit_arm(8, 0.0, 0.0, &[]).is_err());
        assert!(fit_arm(8, 0.0, 0.0, &[f64::NAN]).is_err());
    }

    #[test]
    fn window_keeps_the_newest_window_size_including_the_new_observation() {
        let h = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(windowed_rewards(&h, 6.0, 0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(windowed_rewards(&h, 6.0, 3), [4.0, 5.0, 6.0]);
        assert_eq!(windowed_rewards(&h, 6.0, 1), [6.0]);
        assert_eq!(windowed_rewards(&h, 6.0, 10), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(windowed_rewards(&[], 6.0, 5), [6.0]);
    }

    fn arm(bs: u32, mean: f64, prec: f64, n: usize) -> ArmState {
        ArmState { batch_size: bs, param_mean: mean, param_precision: prec, reward_precision: prec, num_observations: n }
    }

    #[test]
    fn exploration_phase_picks_under_observed_arms_in_random_order() {
        let arms = [arm(8, -1.0, 1.0, 2), arm(16, -1.0, 1.0, 1), arm(32, -1.0, 1.0, 0)];
        let mut r = Xoshiro256pp::from_seed(5);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..200 {
            let b = predict(&mut r, &arms, 2).unwrap();
            assert!(b == 16 || b == 32, "arm 8 already has 2 observations");
            seen.insert(b);
        }
        assert_eq!(seen.len(), 2, "random order reaches both under-explored arms");
    }

    #[test]
    fn well_separated_beliefs_always_pick_the_better_arm() {
        // rewards are negative costs: -10 beats -11 and both beliefs are tight (sd 0.1): P(wrong) ~ 1e-12.
        let arms = [arm(8, -11.0, 100.0, 5), arm(16, -10.0, 100.0, 5)];
        let mut r = Xoshiro256pp::from_seed(1);
        assert!((0..2000).all(|_| predict(&mut r, &arms, 2).unwrap() == 16));
    }

    #[test]
    fn close_beliefs_are_picked_in_proportion_to_the_probability_of_being_best() {
        // means -10 and -10.1, sd 0.1 each: P(A > B) = Phi(0.1 / (0.1 * sqrt 2)) = Phi(0.7071) = 0.7602.
        let arms = [arm(8, -10.0, 100.0, 5), arm(16, -10.1, 100.0, 5)];
        let mut r = Xoshiro256pp::from_seed(2024);
        let n = 40_000;
        let a = (0..n).filter(|_| predict(&mut r, &arms, 2).unwrap() == 8).count() as f64 / n as f64;
        assert!((a - 0.7602).abs() < 0.01, "{a}");
    }

    #[test]
    fn a_wide_belief_is_still_explored_sometimes() {
        // The first arm looks better on average but is uncertain (sd 2); the second is tight at a slightly worse mean.
        let arms = [arm(8, -10.0, 0.25, 3), arm(16, -10.5, 100.0, 3)];
        let mut r = Xoshiro256pp::from_seed(11);
        let n = 20_000;
        let a = (0..n).filter(|_| predict(&mut r, &arms, 2).unwrap() == 8).count() as f64 / n as f64;
        // P(N(-10, 2^2) > -10.5 + noise sd 0.1) ~ Phi(0.5/2.0025) = 0.599
        assert!((a - 0.599).abs() < 0.015, "{a}");
    }

    #[test]
    fn infinite_precision_arm_samples_exactly_its_mean_and_empty_input_errors() {
        let arms = [arm(8, -10.0, f64::INFINITY, 1), arm(16, -9.0, f64::INFINITY, 1)];
        let mut r = Xoshiro256pp::from_seed(3);
        assert!((0..50).all(|_| predict(&mut r, &arms, 1).unwrap() == 16));
        assert!(predict(&mut r, &[], 1).is_err());
        assert!(predict(&mut r, &[arm(8, 0.0, 0.0, 5)], 1).is_err());
    }

    #[test]
    fn same_seed_same_decisions() {
        let arms = [arm(8, -10.0, 4.0, 5), arm(16, -10.2, 4.0, 5), arm(32, -10.4, 4.0, 5)];
        let run = |seed| {
            let mut r = Xoshiro256pp::from_seed(seed);
            (0..50).map(|_| predict(&mut r, &arms, 2).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(9), run(9));
        assert_ne!(run(9), run(10));
    }
}
