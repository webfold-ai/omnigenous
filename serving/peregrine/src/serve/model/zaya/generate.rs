//! Greedy generation over the forward, with the measurements the benchmark reports: prefill and
//! decode timed separately, time to first token and to first VISIBLE content, per-step decode
//! times, early EOS. Prefill is chunked (the device batch is bounded; the CPU path benefits from
//! tiles either way); every chunk runs the whole depth before the next, so nothing but the K/V and
//! the recurrent state crosses a chunk boundary.

use std::time::Instant;

use super::forward::{argmax, forward, logits, Projections, ZayaCache};
use super::template;
use super::ZayaWeights;
use crate::serve::Tokenizer;

pub struct Generation {
    pub prompt_tokens: usize,
    pub out_tokens: Vec<usize>,
    pub text: String,
    pub prefill_s: f64,
    /// decode forward passes (every generated token after the first).
    pub decode_steps: usize,
    pub decode_s: f64,
    /// first token, prefill included.
    pub ttft_s: f64,
    /// first non-whitespace visible content, prefill included.
    pub first_visible_s: Option<f64>,
    pub step_ms: Vec<f64>,
    pub stopped_eos: bool,
    pub round_trips: u64,
    pub prefill_chunk: usize,
}

impl Generation {
    pub fn decode_tok_s(&self) -> Option<f64> {
        (self.decode_steps > 0 && self.decode_s > 0.0)
            .then(|| self.decode_steps as f64 / self.decode_s)
    }
    pub fn prefill_tok_s(&self) -> Option<f64> {
        (self.prefill_s > 0.0).then(|| self.prompt_tokens as f64 / self.prefill_s)
    }
}

/// A per-token observer for [`greedy`]: `on_token(index, out_tokens_so_far)`.
pub type TokenSink<'a> = Option<&'a mut dyn FnMut(usize, &[usize])>;

/// Greedy, one slot, no speculation, a fresh cache. `stop at eos`.
#[allow(clippy::too_many_arguments)]
pub fn greedy(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    cache: &mut ZayaCache,
    prompt: &[usize],
    max_new: usize,
    prefill_chunk: usize,
    tok: Option<&Tokenizer>,
    mut on_token: TokenSink<'_>,
) -> Generation {
    cache.reset();
    let t0 = Instant::now();
    let mut last = Vec::new();
    for part in prompt.chunks(prefill_chunk.max(1)) {
        last = forward(w, ex, cache, part);
    }
    let mut lg = logits(w, ex, &last);
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut next = argmax(&lg);
    let mut out = vec![next];
    let ttft = t0.elapsed().as_secs_f64();
    let mut first_visible: Option<f64> = None;
    let mut step_ms = Vec::new();
    let decode_t0 = Instant::now();
    while out.len() < max_new {
        if next == w.cfg.eos {
            break;
        }
        let ts = Instant::now();
        last = forward(w, ex, cache, &[next]);
        lg = logits(w, ex, &last);
        next = argmax(&lg);
        step_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        out.push(next);
        if let Some(f) = on_token.as_deref_mut() {
            f(out.len() - 1, &out);
        }
        if first_visible.is_none() {
            if let Some(tk) = tok {
                let text = tk.decode(&out);
                if !template::visible(&text).is_empty() {
                    first_visible = Some(t0.elapsed().as_secs_f64());
                }
            }
        }
    }
    let decode_s = decode_t0.elapsed().as_secs_f64();
    let text = tok.map(|tk| tk.decode(&out)).unwrap_or_default();
    if first_visible.is_none() && !template::visible(&text).is_empty() {
        first_visible = Some(t0.elapsed().as_secs_f64());
    }
    Generation {
        prompt_tokens: prompt.len(),
        stopped_eos: next == w.cfg.eos,
        decode_steps: out.len() - 1,
        decode_s,
        prefill_s,
        ttft_s: ttft,
        first_visible_s: first_visible,
        step_ms,
        out_tokens: out,
        text,
        round_trips: ex.round_trips(),
        prefill_chunk,
    }
}
