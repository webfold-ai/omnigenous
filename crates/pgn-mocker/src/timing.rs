// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward-pass timing. The two polynomials and their floors are copied from aisimulate-core
//! (`engine/common/perf_model.rs`), where they are the default model; `Fixed` mirrors its `FixedTimingModel`.

/// How long one forward pass takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Timing {
    /// Upstream's fitted polynomials (prefill by batch tokens, decode by KV utilisation).
    Polynomial,
    /// Constant prefill and decode pass times in ms (zero when the batch is empty).
    Fixed {
        /// Time of any non-empty prefill batch.
        prefill_ms: f64,
        /// Time of any non-empty decode batch.
        decode_ms: f64,
    },
}

/// Prefill batch time in ms: quadratic in the total new tokens of the batch, 16.5 ms floor. Copied from upstream
/// (`polynomial_prefill_time`).
pub fn polynomial_prefill_ms(batch_size: usize, new_tokens_per_request: usize) -> f64 {
    if batch_size == 0 || new_tokens_per_request == 0 {
        return 0.0;
    }
    let tokens = (batch_size * new_tokens_per_request) as f64;
    4.209989e-07 * tokens.powi(2) + 1.518344e-02 * tokens + 1.650142e+01
}

/// Decode step time in ms as a function of KV utilisation (active over total KV tokens, capped at 1), at least 1 ms.
/// Copied from upstream (`polynomial_decode_time`); upstream logs a warning when `total_kv_tokens` is 0, here it is
/// treated as full utilisation silently.
pub fn polynomial_decode_ms(active_kv_tokens: usize, total_kv_tokens: usize) -> f64 {
    let active_perc = if total_kv_tokens > 0 {
        (active_kv_tokens as f64 / total_kv_tokens as f64).min(1.0)
    } else {
        1.0
    };
    (-25.74 * active_perc.powi(2) + 54.01 * active_perc + 5.74).max(1.0)
}

impl Timing {
    pub(crate) fn prefill_ms(&self, batch: usize, new_tokens_per_request: usize) -> f64 {
        match self {
            Timing::Polynomial => polynomial_prefill_ms(batch, new_tokens_per_request),
            Timing::Fixed { prefill_ms, .. } => {
                if batch == 0 {
                    0.0
                } else {
                    *prefill_ms
                }
            }
        }
    }

    pub(crate) fn decode_ms(
        &self,
        batch: usize,
        active_kv_tokens: usize,
        total_kv_tokens: usize,
    ) -> f64 {
        if batch == 0 {
            return 0.0;
        }
        match self {
            Timing::Polynomial => polynomial_decode_ms(active_kv_tokens, total_kv_tokens),
            Timing::Fixed { decode_ms, .. } => *decode_ms,
        }
    }
}
