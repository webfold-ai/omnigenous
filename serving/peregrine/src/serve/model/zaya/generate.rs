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

#[derive(Debug)]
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

/// How a generation may end before `max_new`, decided on the decoded text so far.
#[derive(Clone, Debug, Default)]
pub enum Stop {
    /// Only the end-of-text token.
    #[default]
    Eos,
    /// The first of these strings in the decoded text — OpenAI's `stop`: the content EXCLUDES it.
    Sequences(Vec<String>),
    /// The first complete JSON value in the decoded text (a leading code-fence line is skipped):
    /// the content IS that value; the fence and anything after the value are dropped.
    JsonValue,
}

/// Why a generation ended, in OpenAI's `finish_reason` vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// EOS, a stop sequence, or a complete JSON value.
    Stop,
    /// `max_new` tokens.
    Length,
}

/// A generation plus what the stop policy kept of it.
#[derive(Debug)]
pub struct Served {
    pub gen: Generation,
    /// The text after the stop policy: up to (excluding) a stop sequence, or the first JSON value;
    /// with [`Stop::Eos`], the decode of every generated token but the EOS itself.
    pub text: String,
    pub finish: Finish,
    /// The stop sequence that ended it (`"json_value"` in JSON mode), if one did.
    pub hit: Option<String>,
}

/// Greedy, one slot, no speculation, a fresh cache. `stop at eos` — the benchmark's row.
#[allow(clippy::too_many_arguments)]
pub fn greedy(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    cache: &mut ZayaCache,
    prompt: &[usize],
    max_new: usize,
    prefill_chunk: usize,
    tok: Option<&Tokenizer>,
    on_token: TokenSink<'_>,
) -> Generation {
    let mut on_token = on_token;
    greedy_impl(
        w,
        ex,
        cache,
        prompt,
        max_new,
        prefill_chunk,
        tok,
        &Stop::Eos,
        &mut on_token,
    )
    .gen
}

/// [`greedy`] under a stop policy: the text is re-read after every token, so a stop sequence
/// or a complete JSON value ends the generation as soon as it exists.
#[allow(clippy::too_many_arguments)]
pub fn greedy_until(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    cache: &mut ZayaCache,
    prompt: &[usize],
    max_new: usize,
    prefill_chunk: usize,
    tok: &Tokenizer,
    stop: &Stop,
    on_token: TokenSink<'_>,
) -> Served {
    let mut on_token = on_token;
    greedy_impl(
        w,
        ex,
        cache,
        prompt,
        max_new,
        prefill_chunk,
        Some(tok),
        stop,
        &mut on_token,
    )
}

/// The one decode loop behind both: the range is what the stop policy KEEPS of the text.
#[allow(clippy::too_many_arguments)]
fn greedy_impl(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    cache: &mut ZayaCache,
    prompt: &[usize],
    max_new: usize,
    prefill_chunk: usize,
    tok: Option<&Tokenizer>,
    stop: &Stop,
    on_token: &mut TokenSink<'_>,
) -> Served {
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
    let mut cut: Option<(std::ops::Range<usize>, String)> = None;
    let check_stop = |out: &[usize]| -> Option<(std::ops::Range<usize>, String)> {
        let tk = tok?;
        match stop {
            Stop::Eos => None,
            Stop::Sequences(seqs) => {
                let text = tk.decode(out);
                let mut best: Option<(usize, String)> = None;
                for s in seqs.iter().filter(|s| !s.is_empty()) {
                    if let Some(p) = text.find(s.as_str()) {
                        if best.as_ref().is_none_or(|(bp, _)| p < *bp) {
                            best = Some((p, s.clone()));
                        }
                    }
                }
                best.map(|(p, s)| (0..p, s))
            }
            Stop::JsonValue => {
                template::first_json_value(&tk.decode(out)).map(|r| (r, "json_value".to_string()))
            }
        }
    };
    if next != w.cfg.eos {
        cut = check_stop(&out);
    }
    while out.len() < max_new && cut.is_none() {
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
        cut = check_stop(&out);
    }
    let decode_s = decode_t0.elapsed().as_secs_f64();
    let text = tok.map(|tk| tk.decode(&out)).unwrap_or_default();
    if first_visible.is_none() && !template::visible(&text).is_empty() {
        first_visible = Some(t0.elapsed().as_secs_f64());
    }
    let stopped_eos = next == w.cfg.eos && cut.is_none();
    let gen = Generation {
        prompt_tokens: prompt.len(),
        stopped_eos,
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
    };
    let (kept, finish, hit) = match (&cut, tok) {
        (Some((r, s)), _) => (
            gen.text[r.clone()].to_string(),
            Finish::Stop,
            Some(s.clone()),
        ),
        (None, Some(tk)) if stopped_eos => (
            tk.decode(&gen.out_tokens[..gen.out_tokens.len() - 1]),
            Finish::Stop,
            None,
        ),
        _ => (gen.text.clone(), Finish::Length, None),
    };
    Served {
        gen,
        text: kept,
        finish,
        hit,
    }
}
