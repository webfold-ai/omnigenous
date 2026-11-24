// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One simulated engine: a vLLM-style continuous-batching scheduler. Rewritten from the behaviour of aisimulate-core's
//! shared vLLM scheduler (`engine/scheduler/vllm/core.rs`): a per-pass token budget, running requests scheduled before
//! waiting ones, FIFO admission that is blocked (not skipped, and without preempting running work) when it does not
//! fit, chunked prefill, prefix-cache hits that leave at least one token to compute, recompute-style preemption of the
//! most recently admitted request, and a pass time of prefill batch time plus decode step time with one token emitted
//! per ready request at the end of the pass.

use crate::pool::BlockPool;
use crate::timing::Timing;

/// Engine parameters (the subset of upstream's `MockEngineArgs` the core algorithm reads).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineConfig {
    /// Tokens per KV block.
    pub block_size: usize,
    /// KV blocks in the pool.
    pub num_blocks: usize,
    /// Maximum concurrently running requests.
    pub max_num_seqs: usize,
    /// Token budget of one pass.
    pub max_num_batched_tokens: usize,
    /// Reuse cached prompt blocks across requests.
    pub prefix_caching: bool,
    /// Allow a prompt to be split across passes.
    pub chunked_prefill: bool,
    /// Pass timing model.
    pub timing: Timing,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            num_blocks: 1024,
            max_num_seqs: 32,
            max_num_batched_tokens: 4096,
            prefix_caching: true,
            chunked_prefill: true,
            timing: Timing::Polynomial,
        }
    }
}

/// A request as the engine sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct SimRequest {
    /// Caller's id, echoed in results.
    pub id: u64,
    /// Arrival time in ms.
    pub arrival_ms: f64,
    /// Chain hash of each full prompt block (leading blocks equal across requests means a shared prefix).
    pub prompt_hashes: Vec<u64>,
    /// Prompt length in tokens; may exceed `prompt_hashes.len() * block_size` by a partial last block.
    pub prompt_tokens: usize,
    /// Tokens to generate (at least 1).
    pub output_tokens: usize,
}

/// Why an engine refused something.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// The request could never fit in the pool (prompt plus output blocks exceed it).
    TooLarge,
    /// A pass scheduled nothing although work exists (a scheduler bug).
    Stalled,
    /// The request has no prompt tokens.
    EmptyPrompt,
}

#[derive(Debug, Clone)]
pub(crate) struct Finished {
    pub(crate) id: u64,
    pub(crate) arrival_ms: f64,
    pub(crate) token_times: Vec<f64>,
    pub(crate) finish_ms: f64,
    pub(crate) cached_tokens: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) preemptions: usize,
}

#[derive(Debug)]
struct Req {
    id: u64,
    arrival_ms: f64,
    hashes: Vec<u64>,
    prompt_tokens: usize,
    output_tokens: usize,
    generated: usize,
    computed: usize,
    blocks: Vec<usize>,
    token_times: Vec<f64>,
    cached_tokens: Option<usize>,
    preemptions: usize,
}

impl Req {
    fn seq_len(&self) -> usize {
        self.prompt_tokens + self.generated
    }
}

/// What one pass did.
#[derive(Debug, Clone, PartialEq)]
pub struct PassOutcome {
    /// Pass start time.
    pub start_ms: f64,
    /// Pass end time (tokens are emitted here).
    pub end_ms: f64,
    /// Requests that had prompt tokens computed in this pass.
    pub prefill_requests: usize,
    /// Prompt tokens computed in this pass.
    pub prefill_tokens: usize,
    /// Requests that emitted a token at `end_ms`.
    pub emitted: usize,
    /// Requests preempted while scheduling this pass.
    pub preempted: usize,
}

/// A simulated engine. Drive it with [`Engine::submit`], [`Engine::start_pass`], [`Engine::finish_pass`].
#[derive(Debug)]
pub struct Engine {
    cfg: EngineConfig,
    pool: BlockPool,
    waiting: Vec<Req>,
    running: Vec<Req>,
    emitting: Vec<u64>,
    pending_end: Option<f64>,
    done: Vec<Finished>,
}

impl Engine {
    /// An idle engine with an empty cache.
    pub fn new(cfg: EngineConfig) -> Self {
        assert!(
            cfg.block_size > 0
                && cfg.num_blocks > 0
                && cfg.max_num_seqs > 0
                && cfg.max_num_batched_tokens > 0
        );
        Self {
            pool: BlockPool::new(cfg.num_blocks),
            cfg,
            waiting: Vec::new(),
            running: Vec::new(),
            emitting: Vec::new(),
            pending_end: None,
            done: Vec::new(),
        }
    }

    /// The configuration.
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Queue a request (FIFO). Rejected if it could never fit.
    pub fn submit(&mut self, r: SimRequest) -> Result<(), EngineError> {
        if r.prompt_tokens == 0 {
            return Err(EngineError::EmptyPrompt);
        }
        if !self.cfg.chunked_prefill && r.prompt_tokens > self.cfg.max_num_batched_tokens {
            return Err(EngineError::TooLarge);
        }
        let output = r.output_tokens.max(1);
        let total_blocks = (r.prompt_tokens + output).div_ceil(self.cfg.block_size);
        if total_blocks > self.cfg.num_blocks {
            return Err(EngineError::TooLarge);
        }
        let full = r.prompt_tokens / self.cfg.block_size;
        let mut hashes = r.prompt_hashes;
        hashes.truncate(full);
        self.waiting.push(Req {
            id: r.id,
            arrival_ms: r.arrival_ms,
            hashes,
            prompt_tokens: r.prompt_tokens,
            output_tokens: output,
            generated: 0,
            computed: 0,
            blocks: Vec::new(),
            token_times: Vec::new(),
            cached_tokens: None,
            preemptions: 0,
        });
        Ok(())
    }

    /// True when nothing is waiting or running.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// True while a pass has started and not finished.
    pub fn pass_in_flight(&self) -> bool {
        self.pending_end.is_some()
    }

    /// Requests waiting or running.
    pub fn active_requests(&self) -> usize {
        self.waiting.len() + self.running.len()
    }

    /// Prompt tokens not yet computed across waiting and running requests (the router's prefill backlog).
    pub fn pending_prefill_tokens(&self) -> usize {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .map(|r| r.prompt_tokens.saturating_sub(r.computed))
            .sum()
    }

    /// Blocks held by running requests plus the blocks waiting requests will need (the router's decode estimate).
    pub fn decode_blocks(&self) -> usize {
        let bs = self.cfg.block_size;
        self.running
            .iter()
            .chain(self.waiting.iter())
            .map(|r| (r.seq_len()).div_ceil(bs))
            .sum()
    }

    /// Leading blocks of `hashes` currently in this engine's cache (what a zero-lag KV event index would report).
    pub fn cached_prefix_blocks(&self, hashes: &[u64]) -> usize {
        self.pool.leading_hits(hashes)
    }

    /// Blocks of `hashes` not held by an active request (new active blocks the request would add).
    pub fn additional_active_blocks(&self, hashes: &[u64], total_blocks: usize) -> usize {
        total_blocks - self.pool.leading_active_hits(hashes).min(total_blocks)
    }

    /// Pool occupancy: (free, inactive cached, active).
    pub fn pool_usage(&self) -> (usize, usize, usize) {
        (
            self.pool.free_blocks(),
            self.pool.inactive(),
            self.pool.active(),
        )
    }

    /// Structural invariants of the pool and of block ownership; for tests.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.pool.check()?;
        let held: usize = self.running.iter().map(|r| r.blocks.len()).sum();
        if held > self.pool.active() {
            return Err(format!(
                "requests hold {held} blocks but pool has {} active",
                self.pool.active()
            ));
        }
        if !self.waiting.iter().all(|r| r.blocks.is_empty()) {
            return Err("a waiting request holds blocks".into());
        }
        Ok(())
    }

    pub(crate) fn take_finished(&mut self) -> Vec<Finished> {
        std::mem::take(&mut self.done)
    }

    fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.cfg.block_size)
    }

    /// Grow `r.blocks` to hold `target_tokens`; false if the pool cannot supply them.
    fn grow(pool: &mut BlockPool, r: &mut Req, need_blocks: usize) -> bool {
        while r.blocks.len() < need_blocks {
            match pool.alloc() {
                Some(s) => r.blocks.push(s),
                None => return false,
            }
        }
        true
    }

    /// Make the prompt blocks completed by `computed` cache-visible.
    fn register_prompt_blocks(pool: &mut BlockPool, r: &Req, bs: usize) {
        let complete = (r.computed / bs).min(r.hashes.len());
        for (i, h) in r.hashes.iter().take(complete).enumerate() {
            pool.register(r.blocks[i], *h);
        }
    }

    fn preempt_last(&mut self) -> Option<u64> {
        let mut r = self.running.pop()?;
        let blocks = std::mem::take(&mut r.blocks);
        self.pool.release(blocks.into_iter().rev());
        r.computed = 0;
        r.preemptions += 1;
        let id = r.id;
        self.emitting.retain(|e| *e != id);
        self.waiting.insert(0, r);
        Some(id)
    }

    /// Schedule one pass starting at `now_ms` and return its outcome (with its end time). Allocation happens now;
    /// tokens are emitted by [`Engine::finish_pass`]. Errors with `Stalled` if work exists but nothing can run.
    pub fn start_pass(&mut self, now_ms: f64) -> Result<PassOutcome, EngineError> {
        assert!(
            self.pending_end.is_none(),
            "start_pass while a pass is in flight"
        );
        let bs = self.cfg.block_size;
        let mut budget = self.cfg.max_num_batched_tokens;
        let mut prefill_requests = 0usize;
        let mut prefill_tokens = 0usize;
        let mut preempted = 0usize;
        let mut scheduled: Vec<u64> = Vec::new();
        self.emitting.clear();

        // Running requests first, in admission order.
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let (id, remaining) = {
                let r = &self.running[i];
                (r.id, r.seq_len() - r.computed)
            };
            let n = remaining.min(budget);
            let need = self.blocks_for(self.running[i].computed + n);
            loop {
                let ok = {
                    let r = &mut self.running[i];
                    Self::grow(&mut self.pool, r, need)
                };
                if ok {
                    break;
                }
                // Out of blocks: preempt the most recently admitted running request (possibly this one).
                let Some(victim) = self.preempt_last() else {
                    break;
                };
                preempted += 1;
                scheduled.retain(|s| *s != victim);
                if victim == id {
                    break;
                }
            }
            if i >= self.running.len() || self.running[i].id != id {
                // This request itself was preempted; later ones were already behind it.
                break;
            }
            let r = &mut self.running[i];
            let prompt_before = r.computed.min(r.prompt_tokens);
            r.computed += n;
            let prompt_after = r.computed.min(r.prompt_tokens);
            if prompt_after > prompt_before {
                prefill_requests += 1;
                prefill_tokens += prompt_after - prompt_before;
            }
            Self::register_prompt_blocks(&mut self.pool, r, bs);
            budget -= n;
            scheduled.push(id);
            if r.computed == r.seq_len() {
                self.emitting.push(id);
            }
            i += 1;
        }

        // Waiting requests, FIFO. A request that does not fit blocks the queue.
        while preempted == 0
            && budget > 0
            && self.running.len() < self.cfg.max_num_seqs
            && !self.waiting.is_empty()
        {
            let (seq_len, hits) = {
                let r = &self.waiting[0];
                let hits = if self.cfg.prefix_caching && r.computed == 0 {
                    // Keep at least one token to compute, as vLLM does.
                    let cap = (r.seq_len() - 1) / bs;
                    self.pool.leading_hits(&r.hashes).min(cap)
                } else {
                    0
                };
                (r.seq_len(), hits)
            };
            let cached = hits * bs;
            let n = (seq_len - cached).min(budget);
            if !self.cfg.chunked_prefill && n < seq_len - cached {
                break;
            }
            let need_total = self.blocks_for(cached + n);
            let fresh = need_total.saturating_sub(hits);
            // Reactivating inactive hits removes them from the evictable set.
            let evictable =
                self.pool.inactive() - self.pool.inactive_among(&self.waiting[0].hashes[..hits]);
            if fresh > self.pool.free_blocks() + evictable {
                break;
            }
            let mut r = self.waiting.remove(0);
            for h in r.hashes.iter().take(hits) {
                let s = self.pool.acquire_cached(*h);
                r.blocks.push(s);
            }
            let ok = Self::grow(&mut self.pool, &mut r, need_total);
            debug_assert!(ok, "capacity was checked");
            r.computed = cached + n;
            if r.cached_tokens.is_none() {
                r.cached_tokens = Some(cached);
            }
            let prompt_after = r.computed.min(r.prompt_tokens);
            prefill_requests += 1;
            prefill_tokens += prompt_after - cached.min(r.prompt_tokens);
            Self::register_prompt_blocks(&mut self.pool, &r, bs);
            budget -= n;
            let id = r.id;
            scheduled.push(id);
            if r.computed == r.seq_len() {
                self.emitting.push(id);
            }
            self.running.push(r);
        }

        if scheduled.is_empty() && !self.is_idle() {
            return Err(EngineError::Stalled);
        }

        let prefill_ms = self.cfg.timing.prefill_ms(
            prefill_requests,
            if prefill_requests == 0 {
                0
            } else {
                prefill_tokens / prefill_requests
            },
        );
        let active_kv: usize = self.running.iter().map(|r| r.computed).sum();
        let decode_ms =
            self.cfg
                .timing
                .decode_ms(self.emitting.len(), active_kv, self.cfg.num_blocks * bs);
        let end_ms = now_ms + prefill_ms + decode_ms;
        self.pending_end = Some(end_ms);
        Ok(PassOutcome {
            start_ms: now_ms,
            end_ms,
            prefill_requests,
            prefill_tokens,
            emitted: self.emitting.len(),
            preempted,
        })
    }

    /// Complete the in-flight pass: emit one token per ready request at the pass end time and retire finished ones.
    pub fn finish_pass(&mut self) {
        let end = self
            .pending_end
            .take()
            .expect("finish_pass without a pass in flight");
        let emitting = std::mem::take(&mut self.emitting);
        for id in emitting {
            let idx = self
                .running
                .iter()
                .position(|r| r.id == id)
                .expect("emitting request is running");
            let r = &mut self.running[idx];
            r.generated += 1;
            r.token_times.push(end);
            if r.generated >= r.output_tokens {
                let mut r = self.running.remove(idx);
                let blocks = std::mem::take(&mut r.blocks);
                self.pool.release(blocks.into_iter().rev());
                self.done.push(Finished {
                    id: r.id,
                    arrival_ms: r.arrival_ms,
                    token_times: r.token_times,
                    finish_ms: end,
                    cached_tokens: r.cached_tokens.unwrap_or(0),
                    prompt_tokens: r.prompt_tokens,
                    preemptions: r.preemptions,
                });
            }
        }
    }
}
