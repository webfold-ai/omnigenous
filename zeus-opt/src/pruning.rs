//! Pruning exploration: the first stage of the batch-size optimiser (paper section 4.4, Algorithm 3 lines 1 to 9).
//!
//! Rust port, modified, of `zeus/optimizer/batch_size/server/explorer.py::PruningExploreManager.next_batch_size`
//! (Apache-2.0, ml-energy/zeus), with the database removed: the caller passes the exploration history.
//!
//! "We begin with the default batch size provided by the user and first try smaller batch sizes until we meet the
//! minimum batch size or a batch size that fails to reach the target metric before the early stopping threshold. The
//! same process is repeated for batch sizes larger than the default batch size. Then, only the batch sizes that reached
//! the target metric are kept ... After performing an initial round of pruning, the default batch size is updated to be
//! the one with the smallest cost observed, and we perform pruning once more starting from the new default batch size."
//! Two rounds by default (`num_pruning_rounds = 2`). The motivation is the convexity of the batch-size/energy curve
//! around its optimum (paper Figure 5).
//!
//! Order within a round: the default batch size, then smaller sizes descending, then larger sizes ascending; a size that
//! fails to converge ends its direction. A size already explored this round is skipped; one still dispatched means a
//! concurrent job: the caller gets [`PruneStep::Concurrent`] with the best-known batch size.

use crate::cost::{zeus_cost, Res};
use crate::trial::{Trial, TrialStatus};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PruneStep {
    /// Run this batch size next as an exploration trial.
    Explore(u32),
    /// An exploration for the next size is still running; run the best-known batch size instead.
    Concurrent,
    /// Pruning is over; these (sorted) batch sizes become the bandit's arms.
    Done(Vec<u32>),
}

/// `explorations`: non-failed exploration trials per batch size, in trial order.
pub fn next_batch_size(
    batch_sizes: &[u32],
    default_batch_size: u32,
    num_pruning_rounds: u32,
    eta: f64,
    max_power_w: f64,
    explorations: &BTreeMap<u32, Vec<Trial>>,
) -> Res<PruneStep> {
    let mut sizes: Vec<u32> = batch_sizes.to_vec();
    sizes.sort_unstable();
    let mut default_bs = default_batch_size;
    for round in 0..num_pruning_rounds as usize {
        sizes.sort_unstable();
        let mut converged: Vec<u32> = Vec::new();
        let mut min_cost = f64::INFINITY;
        let mut min_bs = 0u32;
        let idx = sizes
            .iter()
            .position(|&b| b == default_bs)
            .ok_or_else(|| format!("default batch size {default_bs} is not in the batch size list {sizes:?}"))?;
        let mut down: Vec<u32> = sizes[..=idx].to_vec();
        down.reverse();
        let up: Vec<u32> = sizes[idx + 1..].to_vec();
        for list in [&down, &up] {
            for &bs in list {
                match explorations.get(&bs).and_then(|v| v.get(round)) {
                    Some(t) => {
                        if t.status == TrialStatus::Dispatched {
                            return Ok(PruneStep::Concurrent);
                        }
                        if t.converged != Some(true) {
                            break; // failed to converge: end this direction
                        }
                        converged.push(bs);
                        let (e, time) = t.energy_j.zip(t.time_s).ok_or("Energy or time is not available for the exploration.")?;
                        let cost = zeus_cost(e, time, eta, max_power_w);
                        if cost < min_cost {
                            min_cost = cost;
                            min_bs = bs;
                        }
                    }
                    None => return Ok(PruneStep::Explore(bs)),
                }
            }
        }
        default_bs = min_bs;
        sizes = converged;
        if sizes.is_empty() {
            return Err("No converged batch sizes has observed. Reconfigure batch_sizes and re-launch the job.".into());
        }
    }
    sizes.sort_unstable();
    Ok(PruneStep::Done(sizes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::TrialKind;

    const BATCH_SIZES: [u32; 6] = [8, 16, 32, 64, 128, 256];
    const MAX_POWER: f64 = 3000.0; // zeus tests conftest: max_power = 3000

    /// Drive the explorer with a script of (batch size, cost, converged) the way zeus's test_explorer.py does: ask for
    /// the next batch size, assert it equals the script's, report the result (energy 1, time chosen so that the cost is
    /// exactly the scripted one), and finally check the surviving set.
    fn run(default_bs: u32, script: &[(u32, f64, bool)], expect_done: &[u32]) {
        let mut ex: BTreeMap<u32, Vec<Trial>> = BTreeMap::new();
        for (n, &(bs, cost, converged)) in script.iter().enumerate() {
            match next_batch_size(&BATCH_SIZES, default_bs, 2, 0.5, MAX_POWER, &ex).unwrap() {
                PruneStep::Explore(got) => assert_eq!(got, bs, "after {n} trials"),
                other => panic!("expected Explore({bs}), got {other:?}"),
            }
            let number = n as u64 + 1;
            ex.entry(bs).or_default().push(Trial {
                number,
                batch_size: bs,
                kind: TrialKind::Exploration,
                status: TrialStatus::Succeeded,
                time_s: Some((2.0 * cost - 1.0) / MAX_POWER),
                energy_j: Some(1.0),
                converged: Some(converged),
            });
        }
        assert_eq!(next_batch_size(&BATCH_SIZES, default_bs, 2, 0.5, MAX_POWER, &ex).unwrap(), PruneStep::Done(expect_done.to_vec()));
    }

    // The following five cases are the five tests of zeus tests/optimizer/batch_size/test_explorer.py
    // (test_normal, test_default_is_largest, test_default_is_smallest, test_all_converge, test_every_bs_is_bs),
    // with the same scripted (batch size, cost, converged) sequences and expected surviving batch sizes.
    #[test]
    fn zeus_test_normal() {
        run(
            128,
            &[
                (128, 10.0, true),
                (64, 9.0, true),
                (32, 8.0, true),
                (16, 12.0, true),
                (8, 21.0, false),
                (256, 15.0, true),
                (32, 8.0, true),
                (16, 12.0, false),
                (64, 9.0, true),
                (128, 10.0, true),
                (256, 17.0, false),
            ],
            &[32, 64, 128],
        );
    }

    #[test]
    fn zeus_test_default_is_largest() {
        run(
            256,
            &[
                (256, 7.0, true),
                (128, 8.0, true),
                (64, 9.0, true),
                (32, 13.0, true),
                (16, 22.0, false),
                (256, 8.0, true),
                (128, 8.5, true),
                (64, 9.0, true),
                (32, 12.0, true),
            ],
            &[32, 64, 128, 256],
        );
    }

    #[test]
    fn zeus_test_default_is_smallest() {
        run(8, &[(8, 10.0, true), (16, 17.0, true), (32, 20.0, true), (64, 25.0, false), (8, 10.0, true), (16, 21.0, false)], &[8]);
    }

    #[test]
    fn zeus_test_all_converge() {
        run(
            64,
            &[
                (64, 10.0, true),
                (32, 8.0, true),
                (16, 12.0, true),
                (8, 15.0, true),
                (128, 12.0, true),
                (256, 13.0, true),
                (32, 7.0, true),
                (16, 10.0, true),
                (8, 15.0, true),
                (64, 10.0, true),
                (128, 12.0, true),
                (256, 13.0, true),
            ],
            &BATCH_SIZES,
        );
    }

    #[test]
    fn zeus_test_every_bs_other_than_default_fails() {
        run(64, &[(64, 10.0, true), (32, 22.0, false), (128, 25.0, false), (64, 9.0, true)], &[64]);
    }

    fn trial(number: u64, bs: u32, status: TrialStatus, converged: Option<bool>) -> Trial {
        Trial { number, batch_size: bs, kind: TrialKind::Exploration, status, time_s: Some(1.0), energy_j: Some(1.0), converged }
    }

    #[test]
    fn a_dispatched_exploration_means_concurrent() {
        let mut ex = BTreeMap::new();
        ex.insert(64, vec![trial(1, 64, TrialStatus::Succeeded, Some(true))]);
        ex.insert(32, vec![trial(2, 32, TrialStatus::Dispatched, None)]);
        assert_eq!(next_batch_size(&BATCH_SIZES, 64, 2, 0.5, MAX_POWER, &ex).unwrap(), PruneStep::Concurrent);
    }

    #[test]
    fn nothing_converging_is_an_error_and_bad_default_is_an_error() {
        let mut ex = BTreeMap::new();
        for (i, bs) in [64u32, 32, 128].iter().enumerate() {
            ex.insert(*bs, vec![trial(i as u64 + 1, *bs, TrialStatus::Succeeded, Some(false))]);
        }
        // The default itself failed: the down direction ends at once, the up direction ends at 128 failing; nothing converged.
        assert!(next_batch_size(&BATCH_SIZES, 64, 2, 0.5, MAX_POWER, &ex).unwrap_err().contains("No converged"));
        assert!(next_batch_size(&BATCH_SIZES, 100, 2, 0.5, MAX_POWER, &BTreeMap::new()).is_err());
    }

    #[test]
    fn zero_pruning_rounds_goes_straight_to_the_bandit_with_all_sizes() {
        assert_eq!(next_batch_size(&[32, 8, 16], 16, 0, 0.5, MAX_POWER, &BTreeMap::new()).unwrap(), PruneStep::Done(vec![8, 16, 32]));
    }

    #[test]
    fn one_round_keeps_everything_that_converged_once() {
        let mut ex: BTreeMap<u32, Vec<Trial>> = BTreeMap::new();
        for (i, (bs, ok)) in [(16u32, true), (8, true), (32, false)].iter().enumerate() {
            ex.insert(*bs, vec![trial(i as u64 + 1, *bs, TrialStatus::Succeeded, Some(*ok))]);
        }
        assert_eq!(next_batch_size(&[8, 16, 32], 16, 1, 0.5, MAX_POWER, &ex).unwrap(), PruneStep::Done(vec![8, 16]));
    }
}
