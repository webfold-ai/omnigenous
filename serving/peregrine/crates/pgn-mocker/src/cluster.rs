// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A router in front of several engines, driven by a discrete-event loop. Written for this fork (upstream's replay
//! harness is tied to its async router and indexer); the routing decision itself is `pgn_kv_score::select_worker`.

use crate::engine::{Engine, EngineConfig, EngineError, SimRequest};
use pgn_kv_score::{
    Candidate, LowestKey, ScoreConfig, SplitMix64, TieSource, TierBlocks, WorkerKey, WorkerLoad,
    WorkerRole, WorkloadRequest, select_worker,
};

/// How requests are assigned to engines.
#[derive(Debug, Clone, PartialEq)]
pub enum Policy {
    /// Engines in turn.
    RoundRobin,
    /// Fewest active requests, then smallest prefill backlog, then lowest index.
    LeastLoaded,
    /// The `pgn-kv-score` cost function over each engine's cached prefix and load. `seed: None` breaks ties by lowest
    /// worker id; `Some(s)` uses a seeded reservoir draw.
    KvAware {
        /// Scoring weights.
        config: ScoreConfig,
        /// Tie-break seed.
        seed: Option<u64>,
    },
}

/// Outcome of one request.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestResult {
    /// The request's id.
    pub id: u64,
    /// Engine index it was routed to (`None` if rejected).
    pub worker: Option<usize>,
    /// Rejection reason, if any.
    pub rejected: Option<EngineError>,
    /// Arrival time.
    pub arrival_ms: f64,
    /// Time to first token (first token time minus arrival).
    pub ttft_ms: f64,
    /// Mean gap between consecutive output tokens (0 with a single token).
    pub itl_mean_ms: f64,
    /// Largest gap between consecutive output tokens.
    pub itl_max_ms: f64,
    /// Time of the last token.
    pub finish_ms: f64,
    /// Prompt tokens served from cache at first admission.
    pub cached_tokens: usize,
    /// Prompt length.
    pub prompt_tokens: usize,
    /// Times the request was preempted and recomputed.
    pub preemptions: usize,
}

/// Aggregates over completed requests.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Summary {
    /// Completed requests.
    pub completed: usize,
    /// Rejected requests.
    pub rejected: usize,
    /// Mean TTFT.
    pub ttft_mean_ms: f64,
    /// Median TTFT (nearest rank).
    pub ttft_p50_ms: f64,
    /// 99th percentile TTFT (nearest rank).
    pub ttft_p99_ms: f64,
    /// Mean of per-request mean ITL over requests with at least two tokens.
    pub itl_mean_ms: f64,
    /// Cached prompt tokens over all prompt tokens.
    pub kv_hit_rate: f64,
    /// Time of the last finish minus time of the first arrival.
    pub makespan_ms: f64,
    /// Total preemptions.
    pub preemptions: usize,
    /// Requests per engine.
    pub per_worker: Vec<usize>,
}

/// Results in request-id order of submission, plus aggregates.
#[derive(Debug, Clone, PartialEq)]
pub struct SimReport {
    /// One entry per input request, in input order.
    pub requests: Vec<RequestResult>,
    /// Aggregates.
    pub summary: Summary,
}

/// Engines plus a routing policy.
#[derive(Debug)]
pub struct Cluster {
    engines: Vec<Engine>,
    policy: Policy,
    rr: usize,
    rng: SplitMix64,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank.min(sorted.len()) - 1]
}

impl Cluster {
    /// `n` identical engines.
    pub fn new(n: usize, engine: EngineConfig, policy: Policy) -> Self {
        assert!(n > 0, "a cluster needs at least one engine");
        let seed = match &policy {
            Policy::KvAware { seed: Some(s), .. } => *s,
            _ => 0,
        };
        Self {
            engines: (0..n).map(|_| Engine::new(engine)).collect(),
            policy,
            rr: 0,
            rng: SplitMix64::new(seed),
        }
    }

    /// The engines, for inspection after a run.
    pub fn engines(&self) -> &[Engine] {
        &self.engines
    }

    fn route(&mut self, req: &SimRequest) -> usize {
        match self.policy.clone() {
            Policy::RoundRobin => {
                let i = self.rr % self.engines.len();
                self.rr += 1;
                i
            }
            Policy::LeastLoaded => (0..self.engines.len())
                .min_by_key(|&i| {
                    (
                        self.engines[i].active_requests(),
                        self.engines[i].pending_prefill_tokens(),
                        i,
                    )
                })
                .expect("non-empty"),
            Policy::KvAware { config, seed } => {
                let bs = self.engines[0].config().block_size;
                let total_blocks = req.prompt_tokens.div_ceil(bs);
                let mut wr = WorkloadRequest::new(req.prompt_tokens, bs as u32);
                wr.has_tier_overlap_blocks = true;
                wr.tracked_blocks = total_blocks;
                let cands: Vec<Candidate> = self
                    .engines
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let hits = e.cached_prefix_blocks(&req.prompt_hashes);
                        let load = WorkerLoad {
                            available: true,
                            active_prefill_tokens: e.pending_prefill_tokens(),
                            active_decode_blocks: e.decode_blocks(),
                            additional_active_blocks: e
                                .additional_active_blocks(&req.prompt_hashes, total_blocks),
                            active_requests: e.active_requests(),
                        };
                        Candidate::from_tiers(
                            WorkerKey::from_worker_id(i as u64),
                            TierBlocks {
                                device: hits,
                                host: 0,
                                disk: 0,
                            },
                            Some(load),
                            &config,
                            bs as u32,
                        )
                    })
                    .collect();
                let mut lowest = LowestKey;
                let ties: &mut dyn TieSource = if seed.is_some() {
                    &mut self.rng
                } else {
                    &mut lowest
                };
                let mut ties = DynTies(ties);
                select_worker(&config, WorkerRole::Prefill, &wr, &cands, &mut ties)
                    .map(|s| s.worker.worker_id as usize)
                    .unwrap_or(0)
            }
        }
    }

    /// Run the whole request stream to completion. Requests are routed in order of `(arrival_ms, input index)`; at equal
    /// times pass completions are processed before arrivals, then the lowest engine index first.
    pub fn run(&mut self, requests: &[SimRequest]) -> SimReport {
        let n = requests.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            requests[a]
                .arrival_ms
                .total_cmp(&requests[b].arrival_ms)
                .then(a.cmp(&b))
        });
        let mut results: Vec<Option<RequestResult>> = vec![None; n];
        let mut by_id: Vec<(u64, usize)> = Vec::new(); // (id, input index) for matching finished requests
        let mut assigned: Vec<Option<usize>> = vec![None; n];
        let mut pass_end: Vec<Option<f64>> = vec![None; self.engines.len()];
        let mut next = 0usize;

        loop {
            let next_arrival = order.get(next).map(|&i| requests[i].arrival_ms);
            let next_end = pass_end
                .iter()
                .enumerate()
                .filter_map(|(e, t)| t.map(|t| (t, e)))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            match (next_arrival, next_end) {
                (None, None) => break,
                (Some(ta), Some((te, e))) if te <= ta => self.complete(e, te, &mut pass_end),
                (None, Some((te, e))) => self.complete(e, te, &mut pass_end),
                (Some(ta), _) => {
                    let idx = order[next];
                    next += 1;
                    let req = &requests[idx];
                    let e = self.route(req);
                    match self.engines[e].submit(req.clone()) {
                        Ok(()) => {
                            assigned[idx] = Some(e);
                            by_id.push((req.id, idx));
                            if pass_end[e].is_none() {
                                self.begin(e, ta, &mut pass_end);
                            }
                        }
                        Err(err) => {
                            results[idx] = Some(RequestResult {
                                id: req.id,
                                worker: None,
                                rejected: Some(err),
                                arrival_ms: req.arrival_ms,
                                ttft_ms: 0.0,
                                itl_mean_ms: 0.0,
                                itl_max_ms: 0.0,
                                finish_ms: req.arrival_ms,
                                cached_tokens: 0,
                                prompt_tokens: req.prompt_tokens,
                                preemptions: 0,
                            });
                        }
                    }
                }
            }
        }

        // Collect finished requests. Ids may repeat in the input; match each to the earliest unfilled entry of that id.
        for (e, eng) in self.engines.iter_mut().enumerate() {
            for f in eng.take_finished() {
                let idx = by_id
                    .iter()
                    .find(|(id, i)| *id == f.id && assigned[*i] == Some(e) && results[*i].is_none())
                    .map(|(_, i)| *i)
                    .expect("finished request was submitted");
                let t = &f.token_times;
                let gaps: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
                results[idx] = Some(RequestResult {
                    id: f.id,
                    worker: Some(e),
                    rejected: None,
                    arrival_ms: f.arrival_ms,
                    ttft_ms: t[0] - f.arrival_ms,
                    itl_mean_ms: if gaps.is_empty() {
                        0.0
                    } else {
                        gaps.iter().sum::<f64>() / gaps.len() as f64
                    },
                    itl_max_ms: gaps.iter().cloned().fold(0.0, f64::max),
                    finish_ms: f.finish_ms,
                    cached_tokens: f.cached_tokens,
                    prompt_tokens: f.prompt_tokens,
                    preemptions: f.preemptions,
                });
            }
        }
        let requests_out: Vec<RequestResult> = results
            .into_iter()
            .map(|r| r.expect("every request resolved"))
            .collect();

        let done: Vec<&RequestResult> = requests_out
            .iter()
            .filter(|r| r.rejected.is_none())
            .collect();
        let mut ttft: Vec<f64> = done.iter().map(|r| r.ttft_ms).collect();
        ttft.sort_by(|a, b| a.total_cmp(b));
        let multi: Vec<&&RequestResult> = done.iter().filter(|r| r.itl_mean_ms > 0.0).collect();
        let prompt_total: usize = done.iter().map(|r| r.prompt_tokens).sum();
        let cached_total: usize = done.iter().map(|r| r.cached_tokens).sum();
        let first_arrival = requests
            .iter()
            .map(|r| r.arrival_ms)
            .fold(f64::INFINITY, f64::min);
        let last_finish = done
            .iter()
            .map(|r| r.finish_ms)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut per_worker = vec![0usize; self.engines.len()];
        for r in &done {
            per_worker[r.worker.expect("completed")] += 1;
        }
        let summary = Summary {
            completed: done.len(),
            rejected: requests_out.len() - done.len(),
            ttft_mean_ms: if ttft.is_empty() {
                0.0
            } else {
                ttft.iter().sum::<f64>() / ttft.len() as f64
            },
            ttft_p50_ms: percentile(&ttft, 50.0),
            ttft_p99_ms: percentile(&ttft, 99.0),
            itl_mean_ms: if multi.is_empty() {
                0.0
            } else {
                multi.iter().map(|r| r.itl_mean_ms).sum::<f64>() / multi.len() as f64
            },
            kv_hit_rate: if prompt_total == 0 {
                0.0
            } else {
                cached_total as f64 / prompt_total as f64
            },
            makespan_ms: if done.is_empty() {
                0.0
            } else {
                last_finish - first_arrival
            },
            preemptions: done.iter().map(|r| r.preemptions).sum(),
            per_worker,
        };
        SimReport {
            requests: requests_out,
            summary,
        }
    }

    fn begin(&mut self, e: usize, now: f64, pass_end: &mut [Option<f64>]) {
        let out = self.engines[e]
            .start_pass(now)
            .expect("scheduler made no progress");
        pass_end[e] = Some(out.end_ms);
    }

    fn complete(&mut self, e: usize, t: f64, pass_end: &mut [Option<f64>]) {
        self.engines[e].finish_pass();
        pass_end[e] = None;
        if !self.engines[e].is_idle() {
            self.begin(e, t, pass_end);
        }
    }
}

struct DynTies<'a>(&'a mut dyn TieSource);

impl TieSource for DynTies<'_> {
    fn below(&mut self, n: usize) -> usize {
        self.0.below(n)
    }
    fn unit(&mut self) -> f64 {
        self.0.unit()
    }
}
