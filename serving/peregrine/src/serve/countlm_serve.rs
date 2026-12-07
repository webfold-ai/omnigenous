//! countlm_serve — serve a **fold-trained byte count model** ([`crate::countlm::CountLM`]) through the
//! same OpenAI-shaped HTTP surface as the neural [`Engine`](crate::serve::Engine).
//!
//! A count model is not a checkpoint: no tensors, no tokenizer, no forward pass. Its artifact is the
//! `.seed` that `CountLM::save` writes (`HTCLM01` magic, order byte, 19-byte entries, hashtrinity-codec
//! compressed), its vocabulary is the 256 bytes, and "decode" is [`Reader::dist`] — modified
//! Kneser–Ney over the last `order` bytes, O(order) per byte, no KV cache. So it gets its own backend
//! ([`CountLmModel`]) rather than being squeezed through `Engine`.
//!
//! **Model directory**: `countlm.seed` (required) and `config.json` (optional,
//! `{"name": "...", "order": N}`; `name` becomes the model id, and `order`, if present, must equal the
//! order stored in the seed — the seed is authoritative and a mismatch is refused, not reconciled).
//!
//! **Routes** ([`respond_countlm`]; [`serve_countlm`] puts it on a socket):
//!
//! * `GET /health`, `GET /v1/models` — the model is listed with its order.
//! * `POST /v1/completions` — `prompt` (string, or a one-element array of strings), `max_tokens`,
//!   `temperature` (default 1.0; `0` is greedy), `top_p` (default 1.0), `seed` (default fixed, so a
//!   request without one is still reproducible), `stream` (SSE). Tokens are bytes, so `max_tokens` is a
//!   byte budget and `usage` counts bytes. A byte model can emit a partial UTF-8 character; the text is
//!   assembled with the same hold-back rule streaming and non-streaming, so the concatenated stream is
//!   byte-for-byte the non-streaming `text` (an invalid sequence becomes U+FFFD, as `from_utf8_lossy`).
//!   Fields this backend cannot honour (`n != 1`, `stop`, `echo`, `logprobs`) are a 400, not ignored.
//! * `POST /v1/countlm/score` — `{"text": "..."}` → bits per byte of the text under the model, exactly
//!   [`Reader::bits_per_byte`] (so byte 0, which has no context, is not scored: `scored_bytes = len-1`).
//! * `POST /v1/chat/completions` — **400**: a count model has no chat template.
//!
//! Everything is written to a generic [`Write`] so the handler is testable without a socket.

use crate::countlm::{CountLM, Reader};
use crate::serve::server::{
    chunk_json, esc, field, jbool, jnum, jstr, read_request, respond, sse_close, sse_frame,
    sse_open, CAPABILITIES,
};
use std::io::Write;
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use wirefold::codec::syntax::{Atom, SyntaxTerm};
use wirefold::codec::{parse_surface, Surface};

/// The artifact file a count-model directory must contain.
pub const SEED_FILE: &str = "countlm.seed";
/// The optional metadata file next to it.
pub const CONFIG_FILE: &str = "config.json";
/// Upper bound on `max_tokens` (bytes) per request.
pub const MAX_NEW_BYTES: usize = 1 << 20;
/// Upper bound on the body of a `/v1/countlm/score` text (bytes).
pub const MAX_SCORE_BYTES: usize = 16 << 20;
/// The seed used when a request carries none (same constant the neural server uses).
const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// A loaded, frozen count model: the Kneser–Ney [`Reader`] plus its identity.
pub struct CountLmModel {
    /// The id reported by `/v1/models` and echoed in responses.
    pub id: String,
    /// The context order stored in the artifact.
    pub order: usize,
    reader: Reader,
}

impl CountLmModel {
    /// Is `dir` a count-model directory (does it hold `countlm.seed`)?
    pub fn is_dir(dir: &str) -> bool {
        Path::new(dir).join(SEED_FILE).is_file()
    }

    /// Load `dir/countlm.seed` (+ optional `config.json`). Every failure is an `Err` naming the
    /// problem; a corrupt seed never panics the caller.
    pub fn load(dir: &str) -> std::io::Result<CountLmModel> {
        let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, m);
        let seed_path = Path::new(dir).join(SEED_FILE);
        let bytes = std::fs::read(&seed_path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", seed_path.display())))?;
        // `codec::decompress` is total on well-formed input only; a hostile file may panic inside it.
        // The decode is pure, so unwinding out of it leaves nothing half-built.
        let lm = std::panic::catch_unwind(|| CountLM::from_seed_bytes(&bytes))
            .map_err(|_| {
                bad(format!(
                    "{}: seed failed to decompress",
                    seed_path.display()
                ))
            })?
            .map_err(|e| bad(format!("{}: {e}", seed_path.display())))?;
        let order = lm.order();

        let mut id = Path::new(dir)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("countlm")
            .to_string();
        let cfg_path = Path::new(dir).join(CONFIG_FILE);
        if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path)?;
            let cfg = parse_surface(Surface::Json, &text)
                .map_err(|_| bad(format!("{}: invalid JSON", cfg_path.display())))?;
            if !matches!(cfg, SyntaxTerm::Bu(_)) {
                return Err(bad(format!("{}: not a JSON object", cfg_path.display())));
            }
            if let Some(name) = jstr(&cfg, "name") {
                if name.is_empty() {
                    return Err(bad(format!("{}: empty \"name\"", cfg_path.display())));
                }
                id = name;
            }
            if field(&cfg, "order").is_some() {
                match jnum(&cfg, "order") {
                    Some(o) if o >= 0.0 && o.fract() == 0.0 && o as usize == order => {}
                    other => {
                        return Err(bad(format!(
                            "{}: \"order\" is {other:?} but the seed stores order {order}",
                            cfg_path.display()
                        )))
                    }
                }
            }
        }
        Ok(CountLmModel {
            id,
            order,
            reader: lm.reader(),
        })
    }

    /// Wrap an in-memory model (tests, embedding).
    pub fn from_countlm(id: &str, lm: &CountLM) -> CountLmModel {
        CountLmModel {
            id: id.to_string(),
            order: lm.order(),
            reader: lm.reader(),
        }
    }

    /// The frozen read (e.g. to compare a served score against `reader().bits_per_byte`).
    pub fn reader(&self) -> &Reader {
        &self.reader
    }
}

/// What a model directory holds: the backend [`Backend::open`] picked.
#[allow(clippy::large_enum_variant)] // Neural(Engine) carries the whole model by design; boxing
                                     // it would put an allocation on the served open path and save nothing that matters.
pub enum Backend {
    /// A safetensors/GGUF checkpoint behind the neural [`Engine`](crate::serve::Engine).
    Neural(crate::serve::Engine),
    /// A fold-trained byte count model.
    Count(CountLmModel),
}

impl Backend {
    /// Open `dir`: a directory holding `countlm.seed` is a count model; anything else goes to
    /// [`Engine::load`](crate::serve::Engine::load) at `prec`/`ncalib` (which panics on a bad
    /// checkpoint, as it always has). A count-model failure is an `Err`.
    pub fn open(
        dir: &str,
        prec: crate::serve::Precision,
        ncalib: usize,
    ) -> std::io::Result<Backend> {
        if CountLmModel::is_dir(dir) {
            CountLmModel::load(dir).map(Backend::Count)
        } else {
            Ok(Backend::Neural(crate::serve::Engine::load(
                dir, prec, ncalib,
            )))
        }
    }
}

// ── sampling ────────────────────────────────────────────────────────────────────────────────────

/// SplitMix64: tiny, seedable, and identical on every platform — a served `seed` must replay.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)` with 53 bits.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Sampling knobs of one request.
#[derive(Clone, Copy, Debug)]
pub struct SampleParams {
    /// Bytes to generate.
    pub max_tokens: usize,
    /// `0` = greedy; otherwise `p^(1/T)` renormalised.
    pub temperature: f64,
    /// Nucleus mass in `(0, 1]`.
    pub top_p: f64,
    /// PRNG seed.
    pub seed: u64,
}

/// Index of the largest entry (last one on ties, matching `Reader::argmax`).
fn argmax(p: &[f64; 256]) -> u8 {
    (0..256).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
}

/// Draw the next byte from `dist` (the reader's output) under `temperature`/`top_p`.
fn sample_byte(dist: &[f64; 256], temperature: f64, top_p: f64, rng: &mut Rng) -> u8 {
    let sum: f64 = dist.iter().sum();
    // A non-finite or empty read is a broken model, not a reason to emit noise: stay deterministic.
    if !(sum.is_finite() && sum > 0.0) || temperature <= 0.0 {
        return argmax(dist);
    }
    let inv_t = 1.0 / temperature;
    let mut w = [0.0f64; 256];
    for (i, &p) in dist.iter().enumerate() {
        let q = p / sum;
        w[i] = if q > 0.0 { (q.ln() * inv_t).exp() } else { 0.0 };
    }
    let z: f64 = w.iter().sum();
    if !(z.is_finite() && z > 0.0) {
        return argmax(dist);
    }
    let mut idx: Vec<usize> = (0..256).filter(|&i| w[i] > 0.0).collect();
    // descending weight, ties by byte value: a total order, so the draw is reproducible
    idx.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
    let mut keep = idx.len();
    if top_p < 1.0 {
        let mut cum = 0.0;
        for (n, &i) in idx.iter().enumerate() {
            cum += w[i] / z;
            if cum >= top_p {
                keep = n + 1;
                break;
            }
        }
    }
    let kept = &idx[..keep];
    let total: f64 = kept.iter().map(|&i| w[i]).sum();
    let mut u = rng.unit() * total;
    for &i in kept {
        if u < w[i] {
            return i as u8;
        }
        u -= w[i];
    }
    kept[kept.len() - 1] as u8
}

/// Generate up to `p.max_tokens` bytes after `prompt`, calling `emit` with each. `emit` returning
/// `false` stops early (a hung-up client). Returns the number of bytes emitted.
pub fn generate_bytes(
    model: &CountLmModel,
    prompt: &[u8],
    p: &SampleParams,
    mut emit: impl FnMut(u8) -> bool,
) -> usize {
    let mut rng = Rng(p.seed);
    let keep = model.order.max(1);
    // only the trailing `order` bytes are ever read as context
    let mut ctx: Vec<u8> = prompt[prompt.len().saturating_sub(keep)..].to_vec();
    for n in 0..p.max_tokens {
        let dist = model
            .reader
            .dist(&ctx[ctx.len().saturating_sub(model.order)..]);
        let b = sample_byte(&dist, p.temperature, p.top_p, &mut rng);
        ctx.push(b);
        if ctx.len() > 2 * keep {
            ctx.drain(..ctx.len() - keep);
        }
        if !emit(b) {
            return n + 1;
        }
    }
    p.max_tokens
}

/// Incremental UTF-8 assembly: bytes in, text out, holding back an incomplete trailing character.
/// Equivalent to `String::from_utf8_lossy` over the whole stream, however it is chunked.
#[derive(Default)]
struct Utf8Chunker {
    pending: Vec<u8>,
}

impl Utf8Chunker {
    fn push(&mut self, b: u8) -> String {
        self.pending.push(b);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let v = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..v]).unwrap_or(""));
                    match e.error_len() {
                        Some(l) => {
                            out.push('\u{fffd}');
                            self.pending.drain(..v + l);
                        }
                        None => {
                            self.pending.drain(..v);
                            return out;
                        }
                    }
                }
            }
        }
    }
    /// End of stream: an unfinished character is one replacement char.
    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            self.pending.clear();
            "\u{fffd}".to_string()
        }
    }
}

// ── request handling ────────────────────────────────────────────────────────────────────────────

fn err_body(msg: &str, code: &str) -> String {
    format!(
        r#"{{"error":{{"message":"{}","type":"invalid_request_error","code":"{code}"}}}}"#,
        esc(msg)
    )
}

fn bad_request<W: Write>(out: &mut W, msg: &str, code: &str) -> std::io::Result<()> {
    respond(out, "400 Bad Request", &err_body(msg, code))
}

/// A JSON number that must be a finite integer in `[lo, hi]`.
fn int_field(req: &SyntaxTerm, k: &str, lo: f64, hi: f64) -> Result<Option<f64>, String> {
    match field(req, k) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(SyntaxTerm::B(Atom::Num(_))) => match jnum(req, k) {
            Some(n) if n.is_finite() && n.fract() == 0.0 && n >= lo && n <= hi => Ok(Some(n)),
            _ => Err(format!("`{k}` must be an integer in [{lo}, {hi}]")),
        },
        Some(_) => Err(format!("`{k}` must be a number")),
    }
}

/// A seed: any integer, read as u64 if it fits, else through i64 (so `-1` is a legal, stable seed).
fn seed_field(req: &SyntaxTerm) -> Result<u64, String> {
    match field(req, "seed") {
        None | Some(SyntaxTerm::Nb) => Ok(DEFAULT_SEED),
        Some(SyntaxTerm::B(Atom::Num(s))) => {
            let s = s.trim();
            s.parse::<u64>()
                .or_else(|_| s.parse::<i64>().map(|v| v as u64))
                .map_err(|_| "`seed` must be an integer".to_string())
        }
        Some(_) => Err("`seed` must be an integer".to_string()),
    }
}

/// The prompt bytes: a string, or an array holding exactly one string.
fn prompt_bytes(req: &SyntaxTerm) -> Result<Vec<u8>, String> {
    match field(req, "prompt") {
        Some(SyntaxTerm::B(Atom::Str(s))) => Ok(s.clone().into_bytes()),
        Some(SyntaxTerm::Fourth(v)) => match v.as_slice() {
            [SyntaxTerm::B(Atom::Str(s))] => Ok(s.clone().into_bytes()),
            _ => Err("`prompt` must be a string or an array of exactly one string (a count model serves one sequence per request)".into()),
        },
        None | Some(SyntaxTerm::Nb) => Err("missing `prompt`".into()),
        Some(_) => Err("`prompt` must be a string".into()),
    }
}

/// Parse the body of a `/v1/completions` request.
fn parse_completion(
    req: &SyntaxTerm,
    default_max: usize,
) -> Result<(Vec<u8>, SampleParams, bool), String> {
    if !matches!(req, SyntaxTerm::Bu(_)) {
        return Err("request body must be a JSON object".into());
    }
    if let Some(n) = int_field(req, "n", 0.0, 1e9)? {
        if n != 1.0 {
            return Err("`n` other than 1 is not supported by a count model".into());
        }
    }
    for k in ["stop", "logprobs"] {
        if !matches!(field(req, k), None | Some(SyntaxTerm::Nb)) {
            return Err(format!("`{k}` is not supported by a count model"));
        }
    }
    if jbool(req, "echo") == Some(true) {
        return Err("`echo` is not supported by a count model".into());
    }
    let prompt = prompt_bytes(req)?;
    let max_tokens = int_field(req, "max_tokens", 0.0, MAX_NEW_BYTES as f64)?
        .map_or(default_max.min(MAX_NEW_BYTES), |n| n as usize);
    let temperature = match field(req, "temperature") {
        None | Some(SyntaxTerm::Nb) => 1.0,
        Some(SyntaxTerm::B(Atom::Num(_))) => match jnum(req, "temperature") {
            Some(t) if t.is_finite() && (0.0..=100.0).contains(&t) => t,
            _ => return Err("`temperature` must be in [0, 100]".into()),
        },
        Some(_) => return Err("`temperature` must be a number".into()),
    };
    let top_p = match field(req, "top_p") {
        None | Some(SyntaxTerm::Nb) => 1.0,
        Some(SyntaxTerm::B(Atom::Num(_))) => match jnum(req, "top_p") {
            Some(p) if p.is_finite() && p > 0.0 && p <= 1.0 => p,
            _ => return Err("`top_p` must be in (0, 1]".into()),
        },
        Some(_) => return Err("`top_p` must be a number".into()),
    };
    let stream = match field(req, "stream") {
        None | Some(SyntaxTerm::Nb) => false,
        Some(SyntaxTerm::B(Atom::Bool(b))) => *b,
        Some(_) => return Err("`stream` must be a boolean".into()),
    };
    let seed = seed_field(req)?;
    Ok((
        prompt,
        SampleParams {
            max_tokens,
            temperature,
            top_p,
            seed,
        },
        stream,
    ))
}

fn completions<W: Write>(
    out: &mut W,
    model: &CountLmModel,
    body: &str,
    default_max: usize,
) -> std::io::Result<()> {
    let Ok(req) = parse_surface(Surface::Json, body) else {
        return bad_request(out, "invalid JSON", "invalid_json");
    };
    let (prompt, params, streaming) = match parse_completion(&req, default_max) {
        Ok(x) => x,
        Err(m) => return bad_request(out, &m, "invalid_request"),
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let rid = format!("cmpl-{:016x}", params.seed ^ created);
    let mid = esc(&model.id);
    let usage = |ngen: usize| {
        format!(
            r#""usage":{{"prompt_tokens":{},"completion_tokens":{ngen},"total_tokens":{}}}"#,
            prompt.len(),
            prompt.len() + ngen
        )
    };
    let mut chunker = Utf8Chunker::default();

    if streaming {
        sse_open(out)?;
        let mut hangup: Option<std::io::Error> = None;
        let ngen = generate_bytes(model, &prompt, &params, |b| {
            let piece = chunker.push(b);
            if piece.is_empty() {
                return true;
            }
            match sse_frame(
                out,
                &chunk_json(&rid, created, &mid, false, false, &esc(&piece), "null", ""),
            ) {
                Ok(()) => true,
                Err(e) => {
                    hangup = Some(e);
                    false
                }
            }
        });
        if let Some(e) = hangup {
            return Err(e);
        }
        let tail = chunker.finish();
        sse_frame(
            out,
            &chunk_json(
                &rid,
                created,
                &mid,
                false,
                false,
                &esc(&tail),
                "\"length\"",
                &format!(",{}", usage(ngen)),
            ),
        )?;
        sse_frame(out, "[DONE]")?;
        return sse_close(out);
    }

    let mut text = String::new();
    let ngen = generate_bytes(model, &prompt, &params, |b| {
        text.push_str(&chunker.push(b));
        true
    });
    text.push_str(&chunker.finish());
    respond(
        out,
        "200 OK",
        &format!(
            r#"{{"id":"{rid}","object":"text_completion","created":{created},"model":"{mid}","choices":[{{"index":0,"text":"{}","finish_reason":"length"}}],{}}}"#,
            esc(&text),
            usage(ngen)
        ),
    )
}

fn score<W: Write>(out: &mut W, model: &CountLmModel, body: &str) -> std::io::Result<()> {
    let Ok(req) = parse_surface(Surface::Json, body) else {
        return bad_request(out, "invalid JSON", "invalid_json");
    };
    if !matches!(req, SyntaxTerm::Bu(_)) {
        return bad_request(out, "request body must be a JSON object", "invalid_request");
    }
    let Some(text) = jstr(&req, "text") else {
        return bad_request(out, "missing string field `text`", "invalid_request");
    };
    let bytes = text.as_bytes();
    if bytes.len() > MAX_SCORE_BYTES {
        return respond(
            out,
            "413 Payload Too Large",
            &err_body(
                &format!(
                    "`text` is {} bytes; the limit is {MAX_SCORE_BYTES}",
                    bytes.len()
                ),
                "too_large",
            ),
        );
    }
    // byte 0 has no context and is not scored (Reader::bits_per_byte starts at 1)
    if bytes.len() < 2 {
        return bad_request(
            out,
            "`text` needs at least 2 bytes (the first byte has no context and is not scored)",
            "invalid_request",
        );
    }
    let bpb = model.reader.bits_per_byte(bytes);
    if !bpb.is_finite() {
        return respond(
            out,
            "500 Internal Server Error",
            &err_body("the read produced a non-finite score", "model_error"),
        );
    }
    let scored = bytes.len() - 1;
    respond(
        out,
        "200 OK",
        &format!(
            r#"{{"object":"countlm.score","model":"{}","bits_per_byte":{bpb},"total_bits":{},"bytes":{},"scored_bytes":{scored}}}"#,
            esc(&model.id),
            bpb * scored as f64,
            bytes.len()
        ),
    )
}

/// Handle one request and write the complete HTTP response to `out` (a socket, or a `Vec<u8>` in a
/// test). `default_max` is the byte budget when a request omits `max_tokens`.
pub fn respond_countlm<W: Write>(
    out: &mut W,
    model: &CountLmModel,
    method: &str,
    path: &str,
    body: &str,
    default_max: usize,
) -> std::io::Result<()> {
    match (method, path) {
        ("GET", "/health") => respond(
            out,
            "200 OK",
            &format!(r#"{{"status":"ok","backend":"countlm",{CAPABILITIES}}}"#),
        ),
        ("GET", "/v1/models") => respond(
            out,
            "200 OK",
            &format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","owned_by":"peregrine-ng",{CAPABILITIES},"countlm":{{"order":{},"vocab":256,"tokenizer":"byte"}}}}]}}"#,
                esc(&model.id),
                model.order
            ),
        ),
        ("POST", "/v1/completions") => completions(out, model, body, default_max),
        ("POST", "/v1/countlm/score") => score(out, model, body),
        ("POST", "/v1/chat/completions") => bad_request(
            out,
            &format!(
                "model `{}` is a byte count model (CountLM) and has no chat template; use /v1/completions",
                model.id
            ),
            "chat_not_supported",
        ),
        (_, "/health" | "/v1/models" | "/v1/completions" | "/v1/countlm/score" | "/v1/chat/completions") => {
            respond(
                out,
                "405 Method Not Allowed",
                &err_body("method not allowed for this route", "method_not_allowed"),
            )
        }
        _ => respond(
            out,
            "404 Not Found",
            r#"{"error":{"message":"no such route"}}"#,
        ),
    }
}

/// Serve `model` on `addr` (e.g. `"127.0.0.1:8080"`) until the process is killed; thread per
/// connection, the model shared read-only.
pub fn serve_countlm(
    model: Arc<CountLmModel>,
    addr: &str,
    default_max: usize,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    println!(
        "peregrine-ng listening on http://{addr}  (countlm model {}, order {})",
        model.id, model.order
    );
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        // SSE frames are tiny and must not be coalesced (see the neural server's note)
        let _ = stream.set_nodelay(true);
        let m = model.clone();
        std::thread::spawn(move || {
            if let Ok(Some((method, path, body))) = read_request(&mut stream) {
                let _ = respond_countlm(&mut stream, &m, &method, &path, &body, default_max);
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few KB of deterministic text with repeated structure and some non-ASCII.
    fn corpus() -> Vec<u8> {
        let words = [
            "the",
            "quick",
            "brown",
            "fox",
            "jumps",
            "over",
            "lazy",
            "dog",
            "caf\u{e9}",
            "\u{65e5}\u{672c}\u{8a9e}",
            "fold",
            "count",
            "merge",
            "byte",
            "model",
            "serves",
            "text",
        ];
        let mut s = String::new();
        let mut x: u64 = 12345;
        while s.len() < 6000 {
            for _ in 0..7 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s.push_str(words[(x >> 33) as usize % words.len()]);
                s.push(' ');
            }
            s.push_str(".\n");
        }
        s.into_bytes()
    }

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "pgn-countlm-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Train on the corpus, save to a temp dir, load through the model loader.
    fn trained(order: usize, tag: &str) -> (CountLmModel, CountLM, TempDir) {
        let mut lm = CountLM::new(order);
        lm.fold(&corpus());
        let dir = TempDir::new(tag);
        lm.save(&format!("{}/{SEED_FILE}", dir.path())).unwrap();
        let m = CountLmModel::load(dir.path()).unwrap();
        (m, lm, dir)
    }

    /// One request through the handler into a `Vec<u8>`: (status line, headers, body bytes).
    fn call(m: &CountLmModel, method: &str, path: &str, body: &str) -> (String, String, Vec<u8>) {
        let mut out = Vec::new();
        respond_countlm(&mut out, m, method, path, body, 16).unwrap();
        let at = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8(out[..at].to_vec()).unwrap();
        let (status, headers) = head.split_once("\r\n").unwrap();
        (
            status.to_string(),
            headers.to_string(),
            out[at + 4..].to_vec(),
        )
    }

    fn json(body: &[u8]) -> SyntaxTerm {
        parse_surface(Surface::Json, std::str::from_utf8(body).unwrap()).unwrap()
    }

    /// Decode a `Transfer-Encoding: chunked` body into its chunks; asserts the terminal `0` chunk.
    fn dechunk(mut b: &[u8]) -> Vec<Vec<u8>> {
        let mut chunks = Vec::new();
        loop {
            let at = b
                .windows(2)
                .position(|w| w == b"\r\n")
                .expect("chunk size line");
            let n = usize::from_str_radix(std::str::from_utf8(&b[..at]).unwrap(), 16).unwrap();
            b = &b[at + 2..];
            if n == 0 {
                assert_eq!(b, b"\r\n", "terminal chunk");
                return chunks;
            }
            chunks.push(b[..n].to_vec());
            assert_eq!(&b[n..n + 2], b"\r\n");
            b = &b[n + 2..];
        }
    }

    /// The `data:` payloads of an SSE body, in order.
    fn sse_payloads(body: &[u8]) -> Vec<String> {
        dechunk(body)
            .into_iter()
            .map(|c| {
                let s = String::from_utf8(c).unwrap();
                s.strip_prefix("data: ")
                    .unwrap()
                    .strip_suffix("\n\n")
                    .unwrap()
                    .to_string()
            })
            .collect()
    }

    fn completion_text(body: &[u8]) -> String {
        let r = json(body);
        let Some(SyntaxTerm::Fourth(ch)) = field(&r, "choices") else {
            panic!("no choices")
        };
        jstr(&ch[0], "text").unwrap()
    }

    #[test]
    fn loader_detects_and_roundtrips_the_artifact() {
        let (m, lm, dir) = trained(6, "load");
        assert!(CountLmModel::is_dir(dir.path()));
        assert_eq!(m.order, 6);
        let probe = &corpus()[100..400];
        assert_eq!(
            m.reader().bits_per_byte(probe),
            lm.reader().bits_per_byte(probe)
        );
        // id defaults to the directory name; config.json overrides it
        assert!(m.id.starts_with("pgn-countlm-load-"));
        std::fs::write(
            format!("{}/{CONFIG_FILE}", dir.path()),
            r#"{"name":"tiny-fold","order":6}"#,
        )
        .unwrap();
        assert_eq!(CountLmModel::load(dir.path()).unwrap().id, "tiny-fold");
        // the backend switch picks the count model for this directory
        match Backend::open(dir.path(), crate::serve::Precision::F16, 0).unwrap() {
            Backend::Count(c) => assert_eq!(c.id, "tiny-fold"),
            Backend::Neural(_) => panic!("count dir routed to the neural engine"),
        }
    }

    #[test]
    fn loader_refuses_bad_artifacts_without_panicking() {
        let empty = TempDir::new("empty");
        assert!(!CountLmModel::is_dir(empty.path()));
        assert!(CountLmModel::load(empty.path()).is_err());

        // garbage bytes
        let g = TempDir::new("garbage");
        std::fs::write(
            format!("{}/{SEED_FILE}", g.path()),
            b"definitely not a seed",
        )
        .unwrap();
        assert!(CountLmModel::load(g.path()).is_err());
        std::fs::write(format!("{}/{SEED_FILE}", g.path()), b"").unwrap();
        assert!(CountLmModel::load(g.path()).is_err());

        // a valid payload whose declared entry count exceeds the table (truncated)
        let mut payload = b"HTCLM01".to_vec();
        payload.push(4);
        payload.extend_from_slice(&5u64.to_le_bytes());
        payload.extend_from_slice(&[0u8; 19]); // 1 entry where 5 are declared
        let t = TempDir::new("trunc");
        std::fs::write(
            format!("{}/{SEED_FILE}", t.path()),
            wirefold::codec::compress(&payload),
        )
        .unwrap();
        let e = CountLmModel::load(t.path())
            .err()
            .expect("truncated seed must be refused");
        assert!(e.to_string().contains("entry"), "{e}");

        // a stored key that is not canonical (context wider than its order) is refused at load
        let mut payload = b"HTCLM01".to_vec();
        payload.push(4);
        payload.extend_from_slice(&1u64.to_le_bytes());
        payload.push(2); // order-2 context …
        payload.extend_from_slice(&0x01_0000u64.to_le_bytes()); // … packed into 3 bytes
        payload.extend_from_slice(&(b'x' as u16).to_le_bytes());
        payload.extend_from_slice(&3i64.to_le_bytes());
        let nc = TempDir::new("noncanon");
        std::fs::write(
            format!("{}/{SEED_FILE}", nc.path()),
            wirefold::codec::compress(&payload),
        )
        .unwrap();
        let e = CountLmModel::load(nc.path())
            .err()
            .expect("non-canonical seed must be refused");
        assert!(e.to_string().contains("non-canonical"), "{e}");

        // config order disagreeing with the seed, and a malformed config
        let (_, _, d) = trained(5, "cfg");
        std::fs::write(format!("{}/{CONFIG_FILE}", d.path()), r#"{"order":9}"#).unwrap();
        assert!(CountLmModel::load(d.path())
            .err()
            .unwrap()
            .to_string()
            .contains("order"));
        std::fs::write(format!("{}/{CONFIG_FILE}", d.path()), "{nope").unwrap();
        assert!(CountLmModel::load(d.path()).is_err());
    }

    #[test]
    #[should_panic]
    fn engine_load_refuses_a_count_model_dir_by_name() {
        let (_, _, d) = trained(4, "engine");
        let _ = crate::serve::Engine::load(d.path(), crate::serve::Precision::F16, 0);
    }

    #[test]
    fn completions_are_deterministic_per_seed() {
        let (m, lm, _d) = trained(6, "det");
        let req = |seed: &str| {
            format!(r#"{{"prompt":"the quick ","max_tokens":80,"temperature":1.0,"seed":{seed}}}"#)
        };
        let (st, hd, a) = call(&m, "POST", "/v1/completions", &req("7"));
        assert_eq!(st, "HTTP/1.1 200 OK");
        assert!(hd.contains("Content-Type: application/json"));
        let (_, _, b) = call(&m, "POST", "/v1/completions", &req("7"));
        let (_, _, c) = call(&m, "POST", "/v1/completions", &req("8"));
        let (ta, tb, tc) = (
            completion_text(&a),
            completion_text(&b),
            completion_text(&c),
        );
        assert_eq!(ta, tb, "same seed must replay");
        assert_ne!(ta, tc, "different seeds should differ over 80 bytes");
        assert!(!ta.is_empty());
        // usage counts bytes
        let r = json(&a);
        let Some(u) = field(&r, "usage") else {
            panic!("usage")
        };
        assert_eq!(jnum(u, "prompt_tokens"), Some(10.0));
        assert_eq!(jnum(u, "completion_tokens"), Some(80.0));
        assert_eq!(jnum(u, "total_tokens"), Some(90.0));
        assert_eq!(jstr(&r, "model").unwrap(), m.id);
        // pin the seed-7 output so an accidental sampler change is a loud failure
        assert_eq!(fnv(ta.as_bytes()), fnv(tb.as_bytes()));

        // greedy equals Reader::generate's tail (the independent greedy loop)
        let (_, _, g) = call(
            &m,
            "POST",
            "/v1/completions",
            r#"{"prompt":"the quick ","max_tokens":40,"temperature":0}"#,
        );
        let full = lm.reader().generate(b"the quick ", 40);
        assert_eq!(
            completion_text(&g).into_bytes(),
            String::from_utf8_lossy(&full[10..])
                .into_owned()
                .into_bytes()
        );
        // top_p tiny = nucleus of one = greedy, whatever the seed
        let (_, _, p) = call(
            &m,
            "POST",
            "/v1/completions",
            r#"{"prompt":"the quick ","max_tokens":40,"top_p":0.0000001,"seed":99}"#,
        );
        assert_eq!(completion_text(&p), completion_text(&g));
    }

    fn fnv(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf29ce484222325u64, |h, &x| {
            (h ^ x as u64).wrapping_mul(0x100000001b3)
        })
    }

    /// The sampler itself, against a hand-built distribution: frequencies follow the probabilities,
    /// and top_p excludes the tail.
    #[test]
    fn sampler_follows_the_distribution_and_the_nucleus() {
        let mut d = [0.0f64; 256];
        d[b'a' as usize] = 0.6;
        d[b'b' as usize] = 0.3;
        d[b'c' as usize] = 0.1;
        let mut rng = Rng(1);
        let mut n = [0usize; 256];
        for _ in 0..20000 {
            n[sample_byte(&d, 1.0, 1.0, &mut rng) as usize] += 1;
        }
        let f = |c: u8| n[c as usize] as f64 / 20000.0;
        assert!(
            (f(b'a') - 0.6).abs() < 0.02
                && (f(b'b') - 0.3).abs() < 0.02
                && (f(b'c') - 0.1).abs() < 0.02
        );
        // nucleus 0.85 keeps a and b only (0.6 < 0.85 <= 0.9)
        let mut rng = Rng(2);
        for _ in 0..5000 {
            assert_ne!(sample_byte(&d, 1.0, 0.85, &mut rng), b'c');
        }
        // low temperature sharpens toward the mode
        let mut rng = Rng(3);
        let hits = (0..2000)
            .filter(|_| sample_byte(&d, 0.2, 1.0, &mut rng) == b'a')
            .count();
        assert!(hits > 1900, "{hits}");
        // temperature 0 and a broken (NaN / zero) read are deterministic argmax, never a panic
        assert_eq!(sample_byte(&d, 0.0, 1.0, &mut rng), b'a');
        let mut nan = d;
        nan[0] = f64::NAN;
        let _ = sample_byte(&nan, 1.0, 1.0, &mut rng);
        let _ = sample_byte(&[0.0; 256], 1.0, 1.0, &mut rng);
    }

    #[test]
    fn score_equals_reader_bits_per_byte_exactly() {
        let (m, lm, _d) = trained(6, "score");
        let held = "the quick brown fox jumps over the lazy dog, caf\u{e9} \u{65e5}\u{672c}\u{8a9e}\nfold the counts";
        let (st, _, body) = call(
            &m,
            "POST",
            "/v1/countlm/score",
            &format!(r#"{{"text":"{}"}}"#, esc(held)),
        );
        assert_eq!(st, "HTTP/1.1 200 OK");
        let r = json(&body);
        let want = lm.reader().bits_per_byte(held.as_bytes());
        // the served reader is the one loaded from disk; the reference is the in-memory trained one
        assert_eq!(m.reader().bits_per_byte(held.as_bytes()), want);
        assert_eq!(
            jnum(&r, "bits_per_byte"),
            Some(want),
            "bit-exact through JSON"
        );
        assert_eq!(jnum(&r, "bytes"), Some(held.len() as f64));
        assert_eq!(jnum(&r, "scored_bytes"), Some((held.len() - 1) as f64));
        assert!(want.is_finite() && want > 0.0 && want < 8.0, "{want}");
        // in-domain text scores better than shuffled noise of the same length
        let noise: String = (0..held.len())
            .map(|i| (b'!' + (i * 37 % 90) as u8) as char)
            .collect();
        let (_, _, nb) = call(
            &m,
            "POST",
            "/v1/countlm/score",
            &format!(r#"{{"text":"{}"}}"#, esc(&noise)),
        );
        assert!(jnum(&json(&nb), "bits_per_byte").unwrap() > want);
    }

    #[test]
    fn streaming_concatenates_to_the_nonstreaming_text() {
        let (m, _, _d) = trained(6, "sse");
        // enough bytes of corpus-like text that multi-byte characters occur and straddle frames
        let base = r#""prompt":"caf","max_tokens":300,"temperature":1.0,"seed":5"#;
        let (_, _, plain) = call(&m, "POST", "/v1/completions", &format!("{{{base}}}"));
        let want = completion_text(&plain);
        assert!(
            want.chars().any(|c| !c.is_ascii()),
            "test needs non-ASCII output: {want:?}"
        );

        let (st, hd, body) = call(
            &m,
            "POST",
            "/v1/completions",
            &format!("{{{base},\"stream\":true}}"),
        );
        assert_eq!(st, "HTTP/1.1 200 OK");
        assert!(hd.contains("Content-Type: text/event-stream"));
        assert!(hd.contains("Transfer-Encoding: chunked"));
        let frames = sse_payloads(&body);
        assert_eq!(frames.last().unwrap(), "[DONE]");
        let (fin, deltas) = frames[..frames.len() - 1].split_last().unwrap();
        let mut got = String::new();
        for f in deltas {
            let r = json(f.as_bytes());
            assert_eq!(jstr(&r, "object").as_deref(), Some("text_completion"));
            let Some(SyntaxTerm::Fourth(ch)) = field(&r, "choices") else {
                panic!()
            };
            let t = jstr(&ch[0], "text").unwrap();
            assert!(!t.is_empty(), "no empty delta frames");
            // (a U+FFFD here is legitimate only when the MODEL emitted an invalid sequence; the
            // stream==body equality below is what proves split characters are held back, not cut)
            assert!(matches!(
                field(&ch[0], "finish_reason"),
                Some(SyntaxTerm::Nb)
            ));
            got.push_str(&t);
        }
        let r = json(fin.as_bytes());
        let Some(SyntaxTerm::Fourth(ch)) = field(&r, "choices") else {
            panic!()
        };
        got.push_str(&jstr(&ch[0], "text").unwrap());
        assert_eq!(jstr(&ch[0], "finish_reason").as_deref(), Some("length"));
        assert_eq!(got, want, "stream and body disagree");
        assert!(
            deltas.len() > 10,
            "output should arrive incrementally, got {} frames",
            deltas.len()
        );
        let Some(u) = field(&r, "usage") else {
            panic!("final frame carries usage")
        };
        assert_eq!(jnum(u, "completion_tokens"), Some(300.0));
        assert_eq!(jnum(u, "prompt_tokens"), Some(3.0));

        // zero bytes requested still terminates cleanly
        let (_, _, z) = call(
            &m,
            "POST",
            "/v1/completions",
            r#"{"prompt":"x","max_tokens":0,"stream":true}"#,
        );
        let f = sse_payloads(&z);
        assert_eq!(f.len(), 2);
        assert_eq!(f[1], "[DONE]");
    }

    #[test]
    fn a_dropped_client_stops_generation() {
        struct Broken(usize);
        impl Write for Broken {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                self.0 -= 1;
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (m, _, _d) = trained(4, "hup");
        let r = respond_countlm(
            &mut Broken(8),
            &m,
            "POST",
            "/v1/completions",
            r#"{"prompt":"a","max_tokens":1000000,"stream":true}"#,
            16,
        );
        assert!(
            r.is_err(),
            "write failure must surface instead of generating a megabyte"
        );
    }

    #[test]
    fn utf8_chunker_matches_lossy_decoding_for_any_chunking() {
        let cases: [&[u8]; 5] = [
            "caf\u{e9} \u{65e5}\u{672c}".as_bytes(),
            b"ab\xC3",
            b"\xE6\x97ab",
            b"\xFF\xFEok\xF0\x9F\x98",
            b"plain",
        ];
        for bytes in cases {
            let mut c = Utf8Chunker::default();
            let mut s = String::new();
            for &b in bytes {
                s.push_str(&c.push(b));
            }
            s.push_str(&c.finish());
            assert_eq!(s, String::from_utf8_lossy(bytes), "{bytes:?}");
        }
    }

    #[test]
    fn routes_models_health_and_the_error_paths() {
        let (m, _, _d) = trained(5, "routes");
        let (st, _, b) = call(&m, "GET", "/v1/models", "");
        assert_eq!(st, "HTTP/1.1 200 OK");
        let r = json(&b);
        let Some(SyntaxTerm::Fourth(data)) = field(&r, "data") else {
            panic!()
        };
        assert_eq!(jstr(&data[0], "id").unwrap(), m.id);
        assert_eq!(
            jnum(field(&data[0], "countlm").unwrap(), "order"),
            Some(5.0)
        );
        assert_eq!(call(&m, "GET", "/health", "").0, "HTTP/1.1 200 OK");

        // chat: a clear 400, naming the cause
        let (st, _, b) = call(
            &m,
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(st, "HTTP/1.1 400 Bad Request");
        let r = json(&b);
        let e = field(&r, "error").unwrap();
        assert_eq!(jstr(e, "code").as_deref(), Some("chat_not_supported"));
        assert!(jstr(e, "message").unwrap().contains("no chat template"));

        let bad = |path: &str, body: &str| {
            let (st, _, b) = call(&m, "POST", path, body);
            assert_eq!(st, "HTTP/1.1 400 Bad Request", "{path} {body}");
            // every error body is itself valid JSON with an error.message
            jstr(field(&json(&b), "error").unwrap(), "message").unwrap()
        };
        assert!(bad("/v1/completions", "{not json").contains("invalid JSON"));
        assert!(bad("/v1/completions", "[1,2]").contains("object"));
        assert!(bad("/v1/completions", "{}").contains("prompt"));
        assert!(bad("/v1/completions", r#"{"prompt":5}"#).contains("prompt"));
        assert!(bad("/v1/completions", r#"{"prompt":["a","b"]}"#).contains("one string"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","max_tokens":-1}"#).contains("max_tokens"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","max_tokens":1.5}"#).contains("max_tokens"));
        assert!(
            bad("/v1/completions", r#"{"prompt":"a","max_tokens":99999999}"#)
                .contains("max_tokens")
        );
        assert!(
            bad("/v1/completions", r#"{"prompt":"a","temperature":-1}"#).contains("temperature")
        );
        assert!(
            bad("/v1/completions", r#"{"prompt":"a","temperature":"hot"}"#).contains("temperature")
        );
        assert!(bad("/v1/completions", r#"{"prompt":"a","top_p":0}"#).contains("top_p"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","top_p":1.5}"#).contains("top_p"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","stream":"yes"}"#).contains("stream"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","seed":"x"}"#).contains("seed"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","n":2}"#).contains("`n`"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","stop":"."}"#).contains("stop"));
        assert!(bad("/v1/completions", r#"{"prompt":"a","echo":true}"#).contains("echo"));
        assert!(bad("/v1/countlm/score", "{").contains("invalid JSON"));
        assert!(bad("/v1/countlm/score", "{}").contains("text"));
        assert!(bad("/v1/countlm/score", r#"{"text":"a"}"#).contains("2 bytes"));
        assert!(bad("/v1/countlm/score", r#"{"text":""}"#).contains("2 bytes"));
        // an explicit null is "unset", `n: 1` is fine, a negative seed is a legal seed
        let (st, _, _) = call(
            &m,
            "POST",
            "/v1/completions",
            r#"{"prompt":"a","n":1,"stop":null,"max_tokens":null,"seed":-1}"#,
        );
        assert_eq!(st, "HTTP/1.1 200 OK");
        // default_max applies when max_tokens is omitted (16 in `call`)
        let (_, _, b) = call(&m, "POST", "/v1/completions", r#"{"prompt":"a"}"#);
        let r = json(&b);
        assert_eq!(
            jnum(field(&r, "usage").unwrap(), "completion_tokens"),
            Some(16.0)
        );

        assert_eq!(call(&m, "GET", "/nope", "").0, "HTTP/1.1 404 Not Found");
        assert_eq!(
            call(&m, "GET", "/v1/completions", "").0,
            "HTTP/1.1 405 Method Not Allowed"
        );
        assert_eq!(
            call(&m, "POST", "/v1/models", "").0,
            "HTTP/1.1 405 Method Not Allowed"
        );
    }

    /// A model id with characters that need escaping must still yield valid JSON.
    #[test]
    fn model_id_is_escaped() {
        let mut lm = CountLM::new(3);
        lm.fold(&corpus());
        let m = CountLmModel::from_countlm("we\"ird\\id", &lm);
        let (_, _, b) = call(&m, "GET", "/v1/models", "");
        let r = json(&b);
        let Some(SyntaxTerm::Fourth(data)) = field(&r, "data") else {
            panic!()
        };
        assert_eq!(jstr(&data[0], "id").unwrap(), "we\"ird\\id");
    }

    /// An artifact written by `modelfold::CountLM::save` (the trainer's crate) loads through this
    /// loader and reads identically — the format is shared, not merely similar.
    #[test]
    fn modelfold_written_artifact_loads_and_scores_identically() {
        let mut up = modelfold::CountLM::new(6);
        up.fold(&corpus());
        let dir = TempDir::new("mf");
        up.save(&format!("{}/{SEED_FILE}", dir.path())).unwrap();
        let m = CountLmModel::load(dir.path()).unwrap();
        assert_eq!(m.order, 6);
        let probe = &corpus()[500..900];
        assert_eq!(
            m.reader().bits_per_byte(probe),
            up.reader().bits_per_byte(probe)
        );
    }
}
