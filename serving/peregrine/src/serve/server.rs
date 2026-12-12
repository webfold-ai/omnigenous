//! server — a minimal OpenAI-compatible HTTP/1.1 surface over the [`Engine`](crate::serve::Engine).
//! Compute is the bottleneck, not I/O, and `generate` takes `&self` (its own local decode state), so
//! `Engine` and `Tokenizer` are shared read-only across threads — one `Arc`, thread per connection.
//! Requests are LIFTED through hashtrinity's JSON parser; responses are built by hand with proper
//! escaping (so unicode output stays valid regardless of the parser's byte orientation).
//!
//! ⚠ **This doc used to end that sentence with "fully concurrent generation", and on the device path
//! that was false** — see [`DEVICE_TURN`] and `Engine::device_serialized`. CPU sessions are genuinely
//! concurrent; device turns are QUEUED.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`.
//! `"stream": true` is served as SSE on both completion endpoints.

use crate::serve::{Engine, GenParams, Session, TokenLogprob, Tokenizer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use wirefold::codec::syntax::{Atom, SyntaxTerm};
use wirefold::codec::{parse_surface, Surface};

/// What this endpoint can take in and serve.
///
/// The block is DERIVED from what the surfaces below actually accept: the chat surface refuses an
/// image content part by name, so the capability says text only. A gateway reads it from
/// `/v1/models` and routes on it — an endpoint that cannot say what it accepts cannot be routed.
pub const CAPABILITIES: &str =
    r#""capabilities":{"input_modalities":["text"],"max_images":0,"tools":false}"#;

/// The kind of image content part in a chat message, if any.
///
/// OpenAI's shape is `content: [{"type": "text", ...}, {"type": "image_url", "image_url": {...}}]`.
/// This surface reads a message's content as text only, so an image part must be refused BY NAME
/// rather than dropped.
fn image_part_in_messages(req: &SyntaxTerm) -> Option<String> {
    let Some(SyntaxTerm::Fourth(msgs)) = field(req, "messages") else {
        return None;
    };
    for m in msgs {
        let Some(SyntaxTerm::Fourth(parts)) = field(m, "content") else {
            continue;
        };
        for part in parts {
            let kind = jstr(part, "type").unwrap_or_default();
            if kind == "image_url" || kind == "image" || kind == "input_image" {
                return Some(kind);
            }
        }
    }
    None
}

/// Carried sessions the chat endpoint reuses across turns (the multi-turn flat-recall loop as a
/// server): each entry is a decode state whose folded token stream is matched as a PREFIX of the
/// incoming prompt, so turn N+1 prefills only the delta. Capped LRU — a session is O(kv_cap) for
/// the full-KV state and O(index) for the cold state.
type Sessions = Mutex<Vec<(String, Session)>>;
const MAX_SESSIONS: usize = 4;

/// **One device, one turn at a time.** Held across a whole request — the walking prefill AND the
/// decode — whenever `Engine::device_serialized()`, whose doc carries the measurement: four
/// concurrent chat requests on the shared GPU context returned word salad and agreed with the
/// sequential answers `0/4` of the time, because the delta-net carry lives only on the device and
/// two turns overwrite each other's recurrent state.
///
/// A queue, not a corruption. It costs no throughput — batch-1 decode is bandwidth-bound, so
/// interleaving two turns on one device was never faster than running them in order — and it costs
/// the second client its wait, which is the honest price of a single device context. Per-session
/// device KV and a batched decode loop is the thing that would actually make them parallel.
static DEVICE_TURN: Mutex<()> = Mutex::new(());

/// Serve `engine`/`tok` on `addr` (e.g. `"127.0.0.1:8080"`) until the process is killed. Thread per
/// connection; `default_max` caps generation when a request omits `max_tokens`.
pub fn serve(
    engine: Arc<Engine>,
    tok: Arc<Tokenizer>,
    addr: &str,
    default_max: usize,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let model_id = format!("servefold-{:?}", engine.precision).to_lowercase();
    let sessions: Arc<Sessions> = Arc::new(Mutex::new(Vec::new()));
    println!("servefold listening on http://{addr}  (model {model_id})");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        // NODELAY, because of the SSE path: a token is ~40 bytes and arrives every ~30 ms, which is
        // exactly the shape Nagle coalesces. Without this the frames leave in batches and the stream
        // is incremental on the server and bursty on the client — the defect looks like the model
        // stalling. Costs nothing on the single-body path (one write, then close).
        let _ = stream.set_nodelay(true);
        let (e, t, id, dm, ss) = (
            engine.clone(),
            tok.clone(),
            model_id.clone(),
            default_max,
            sessions.clone(),
        );
        std::thread::spawn(move || {
            let _ = handle(stream, &e, &t, &id, dm, &ss);
        });
    }
    Ok(())
}

fn handle(
    mut stream: TcpStream,
    engine: &Engine,
    tok: &Tokenizer,
    model_id: &str,
    default_max: usize,
    sessions: &Sessions,
) -> std::io::Result<()> {
    let Some((method, path, body)) = read_request(&mut stream)? else {
        return Ok(());
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            // the recall router's attribution counters ride along, so a null suite result can be
            // read as "the gate never opened" vs "the substrate had nothing to return".
            let s = crate::serve::recall_stats();
            let v = crate::serve::resonance_stats();
            respond(
                &mut stream,
                "200 OK",
                &format!(
                    r#"{{"status":"ok",{CAPABILITIES},"recall":{{"boundaries":{},"gate_open":{},"votes":{},"applied":{}}},"vote":{{"boundaries":{},"returned":{},"covered":{},"applied":{}}}}}"#,
                    s[0], s[1], s[2], s[3], v[0], v[1], v[2], v[3]
                ),
            )
        }
        ("GET", "/v1/models") => respond(
            &mut stream,
            "200 OK",
            &format!(
                r#"{{"object":"list","data":[{{"id":"{model_id}","object":"model",{CAPABILITIES}}}]}}"#
            ),
        ),
        ("POST", "/v1/completions") => complete(
            &mut stream,
            engine,
            tok,
            model_id,
            &body,
            default_max,
            false,
            sessions,
        ),
        ("POST", "/v1/chat/completions") => complete(
            &mut stream,
            engine,
            tok,
            model_id,
            &body,
            default_max,
            true,
            sessions,
        ),
        _ => respond(
            &mut stream,
            "404 Not Found",
            r#"{"error":{"message":"no such route"}}"#,
        ),
    }
}

/// Both completion endpoints: parse params, build the prompt (chat template if `chat`), generate,
/// return the OpenAI-shaped JSON. Decode-mode params ride the same JSON: `cold` (the cold-store
/// walking decode; `block`, `budget` = keep_blocks), `spinor` (+ `flat_store`) for the sparse/spine
/// reads. Chat requests reuse a carried session whose folded stream prefixes the prompt (delta
/// prefill); `session` pins a named one.
#[allow(clippy::too_many_arguments)]
fn complete(
    stream: &mut TcpStream,
    engine: &Engine,
    tok: &Tokenizer,
    model_id: &str,
    body: &str,
    default_max: usize,
    chat: bool,
    sessions: &Sessions,
) -> std::io::Result<()> {
    let Ok(req) = parse_surface(Surface::Json, body) else {
        return respond(
            stream,
            "400 Bad Request",
            r#"{"error":{"message":"invalid JSON"}}"#,
        );
    };
    let max = jnum(&req, "max_tokens")
        .map(|n| n as usize)
        .unwrap_or(default_max);
    let (temperature, top_p) = served_sampler(&req, envd("SERVEFOLD_TOPP"));
    // An image content part is REFUSED BY NAME, never dropped. This surface reads a message's
    // content as text, so an image part would be answered from the text alone - an answer
    // computed from missing evidence, in the same shape as a decider ignoring an image field.
    if chat {
        if let Some(kind) = image_part_in_messages(&req) {
            return respond(
                stream,
                "400 Bad Request",
                &format!(
                    r#"{{"error":{{"message":"image_input_unsupported: this endpoint serves text only (image part: {kind})","type":"invalid_request_error"}}}}"#
                ),
            );
        }
    }
    // **`"stream": true` was PARSED NOWHERE and honoured nowhere.** The field was accepted, ignored,
    // and answered with a single JSON body — so a client that requires incremental frames saw one
    // long silence and then everything at once, or timed out first. Read here; framed at the
    // generate call below.
    let streaming = jbool(&req, "stream").unwrap_or(false);
    let seed = jnum(&req, "seed")
        .map(|n| n as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let params = GenParams {
        max_tokens: max,
        temperature,
        top_p,
        // served requests get the coherence fix by default; a client can turn it off explicitly.
        rep_pen: jnum(&req, "repetition_penalty")
            .map(|n| n as f32)
            .unwrap_or(1.15),
        rep_window: GenParams::default().rep_window,
        seed,
        eos: tok.eos_id(),
        spinor: jbool(&req, "spinor").unwrap_or(false),
        budget: jnum(&req, "budget")
            .map(|n| n as usize)
            .unwrap_or(GenParams::default().budget),
        flat_store: jbool(&req, "flat_store").unwrap_or(false),
        cold: jbool(&req, "cold").unwrap_or(false),
        block: jnum(&req, "block").map(|n| n as usize).unwrap_or(64),
        // `cold_keep` is the EXPLICIT cold budget. Without it a client asking for `budget: 32` was
        // served `keep = 8`, because 32 is `budget`'s default and the old sentinel read that as
        // "unset" — see `GenParams::keep_blocks`. Absent ⇒ `None` ⇒ the legacy resolution, unchanged.
        cold_keep: jnum(&req, "cold_keep").map(|n| n as usize),
        // the walker's lossless substrate + exact far-recall vote (off-VRAM, decode-agnostic).
        // `SERVEFOLD_RECALL=1` forces it on for EVERY request — the only way to put the tier under a
        // benchmark client (`lm_eval`) that cannot add fields to its payload.
        // **`SERVEFOLD_WALK` IMPLIES THE STORE.** `Engine::new_session` only builds the `ColdStore`
        // when `recall` is set (`lib.rs`, `let sub = if p.recall {…} else { None }`), and
        // `Session::absorb` no-ops without it — so a walker started without `recall` truncated to its
        // window, absorbed into nothing, and reported success. `[SERVE-1]` measured that as
        // `evidence block (0 tok): ""` twice before the cause was found. The walker IS the store's
        // consumer; they are not independent dials and must not be settable into that combination.
        recall: jbool(&req, "recall")
            .unwrap_or(std::env::var_os("SERVEFOLD_RECALL").is_some() || walking()),
        recall_order: jnum(&req, "recall_order")
            .map(|n| n as usize)
            .unwrap_or(GenParams::default().recall_order),
        recall_lambda: jnum(&req, "recall_lambda")
            .map(|n| n as f32)
            .unwrap_or(GenParams::default().recall_lambda),
        recall_gate: jnum(&req, "recall_gate")
            .map(|n| n as f32)
            .unwrap_or(GenParams::default().recall_gate),
        recall_key_order: jnum(&req, "recall_key_order")
            .map(|n| n as usize)
            .unwrap_or_else(|| {
                envn("SERVEFOLD_KEY_ORDER").unwrap_or(GenParams::default().recall_key_order)
            }),
        // the walker's dials — env-settable so a benchmark client that cannot add JSON fields
        // (`lm_eval`) can still select the walking prefill.
        walk_window: envn("SERVEFOLD_WALK").unwrap_or(GenParams::default().walk_window),
        walk_query: envn("SERVEFOLD_WALK_QUERY").unwrap_or(GenParams::default().walk_query),
        walk_back: envn("SERVEFOLD_WALK_BACK").unwrap_or(GenParams::default().walk_back),
        walk_ahead: envn("SERVEFOLD_WALK_AHEAD").unwrap_or(GenParams::default().walk_ahead),
        walk_keys: envn("SERVEFOLD_WALK_KEYS").unwrap_or(GenParams::default().walk_keys),
        // `SERVEFOLD_WALK_PIN=<tok>` — pin the prompt's leading system turn into the active window.
        // Default 0 (off) so the served path reproduces every recorded run; see `GenParams::walk_pin`
        // for why the surface this serves already does this and we do not.
        walk_pin: envn("SERVEFOLD_WALK_PIN").unwrap_or(GenParams::default().walk_pin),
        // **THE KEY IS THE WHITENED SEMANTIC ONE WHENEVER IT EXISTS.** The n-gram fallback
        // (`recall_spans_keyed` → `rarest_keys`) is an EXACT order-k match, so a question phrased
        // "what is my boat **called**" cannot reach a statement phrased "my boat **is** called" —
        // the code says so at `lib.rs`'s `key` construction and `[SERVE-1]` measured it: the gather
        // came back holding the chat template and the repeated filler, never the once-said fact.
        // With the spectral lane on, the SAME session recalls it (`Your boat is called the Ruth
        // Ellen.`), so the lane is the difference between the store working and not. It costs
        // nothing when `SERVEFOLD_SPECTRAL` was never built — `new_session` filters on
        // `self.spectral`, so this defaults to the n-gram path exactly as before.
        walk_lane: jbool(&req, "walk_lane")
            .unwrap_or(std::env::var_os("SERVEFOLD_LANE").is_some() || walking()),
        walk_columns: jbool(&req, "walk_columns")
            .unwrap_or(std::env::var_os("SERVEFOLD_COLUMNS").is_some()),
        // The κ ≠ id VOTE lane. Off unless asked for: like `ttl` it changes the model's output, and
        // unlike `walk_lane` it does so on EVERY token rather than once per turn's prefill.
        vote_lane: jbool(&req, "vote_lane").unwrap_or(std::env::var_os("SERVEFOLD_VOTE").is_some()),
        vote_lambda: jnum(&req, "vote_lambda")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_VOTE_LAMBDA", 3.0)),
        vote_agree: jnum(&req, "vote_agree")
            .map(|n| n as u32)
            .or_else(|| envn("SERVEFOLD_VOTE_AGREE").map(|n| n as u32))
            .unwrap_or(2),
        ttl: jbool(&req, "ttl").unwrap_or(std::env::var_os("SERVEFOLD_TTL").is_some()),
        ttl_lam: jnum(&req, "ttl_lam")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_TTL_LAM", 1.0)),
        ttl_beta: jnum(&req, "ttl_beta")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_TTL_BETA", 1.0)),
        ttl_decay: jnum(&req, "ttl_decay")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_TTL_DECAY", 0.35)),
        ttl_surprise: jnum(&req, "ttl_surprise")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_TTL_SURPRISE", 4.0)),
        ttl_gate: jnum(&req, "ttl_gate")
            .map(|n| n as f32)
            .unwrap_or_else(|| envf("SERVEFOLD_TTL_GATE", 4.0)),
    };

    // The KV slot capacity is a PROCESS-WIDE stride fixed at startup (`servefold <dir> <prec> <addr>
    // <max_tokens> <kv_cap>`), because raising it while other threads hold states sized to the old
    // stride would mis-index every one of them. So a prompt past the cap cannot be served — and it
    // must FAIL LOUDLY: writing at `pos == kv_cap` used to run off the end of the scale arrays and
    // panic the connection thread, and silently truncating instead would hand a benchmark a score
    // for a context the model never saw. Name the cap in the error so the fix is obvious.
    let cap = crate::serve::kv_cap();
    let prompts = if chat {
        Vec::new()
    } else {
        prompt_batch(&req, tok)
    };
    // Build the chat prompt HERE, not after the bounds check: `prompts` is empty for chat, so the cap
    // check below used to skip the chat endpoint entirely and a long conversation could still run off
    // the end of the KV arrays and panic the connection thread — the same bug the check was added to
    // kill, left alive on the one endpoint that serves conversations.
    // TIMED under `WALK_PROFILE=1`: the walking client re-sends the WHOLE history every turn, so this
    // encode is O(transcript) per turn and belongs in the breakdown rather than in its residual.
    // `wp0` is the baseline for this request's DELTAS — the same per-row delta discipline `rp` uses
    // with `GATHER_STATS`, taken here so nothing before the encode is charged to the turn.
    let wp0 = crate::serve::walk_profile();
    let t_turn = Instant::now();
    let t_tok = Instant::now();
    let chat_toks = if chat {
        tok.encode(&chat_prompt(&req, ChatDialect::detect(tok)))
    } else {
        Vec::new()
    };
    if crate::serve::walk_profiling() {
        crate::serve::WALK_PROFILE[5].fetch_add(
            t_tok.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    // Under the WALKER the prompt never reaches the KV — the bulk is absorbed into the substrate and
    // only `walk_window` tokens are prefilled — so the cap applies to the ACTIVE WINDOW, not to the
    // prompt. That is the whole claim: context length stops being a KV-sizing question.
    // The walker applies to CHAT too — that is the whole point of a processive carry. It was gated
    // `&& !chat` when it only had to serve `lm_eval`'s completions endpoint.
    let walking = walking();
    let longest = if chat {
        chat_toks.len()
    } else {
        prompts.iter().map(Vec::len).max().unwrap_or(0)
    };
    let resident = if walking {
        longest.min(params.walk_window)
    } else {
        longest
    };
    if resident + max > cap {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {longest} (resident {resident}) + max_tokens {max} exceeds kv_cap {cap}; restart with `servefold <dir> <prec> <addr> <max_tokens> <kv_cap>`, or set SERVEFOLD_WALK to absorb the prompt instead of prefilling it","type":"context_length_exceeded","param":"prompt","code":null}}}}"#
        );
        return respond(stream, "400 Bad Request", &msg);
    }

    // ── THE DEVICE IS ONE TURN WIDE ─────────────────────────────────────────────────────────────
    // Taken here rather than around the decode alone so it covers the echo path and the walking
    // prefill too — both drive the same shared context. Held until the response is written; the
    // 400s above are answered without ever queueing. Poison is recovered rather than propagated: a
    // panicked turn must not turn every later request into a 500.
    let _device = engine
        .device_serialized()
        .then(|| DEVICE_TURN.lock().unwrap_or_else(|e| e.into_inner()));

    // ── the ECHO / LOGPROBS path: what `lm_eval --model local-completions` actually calls ──
    // It posts `{"prompt": [[id,…],…], "echo": true, "logprobs": 1, "max_tokens": 1}` and reads
    // `choices[].logprobs.{token_logprobs, top_logprobs}`, summing `token_logprobs[ctxlen:-1]` — the
    // continuation's log-probability under teacher forcing. No sampling is involved, so this is a
    // separate path from `generate`: fold the prompt and read each boundary
    // (`Engine::echo_logprobs`). Batched, since lm_eval sends a list of token-id lists.
    if !chat && jbool(&req, "echo").unwrap_or(false) {
        let top_k = jnum(&req, "logprobs").map(|n| n as usize).unwrap_or(0);
        if prompts.iter().all(|p| p.is_empty()) {
            return respond(
                stream,
                "400 Bad Request",
                r#"{"error":{"message":"echo needs a non-empty prompt"}}"#,
            );
        }
        let t0 = Instant::now();
        let mut choices = Vec::with_capacity(prompts.len());
        let (mut ntok, mut ngen) = (0usize, 0usize);
        for (i, p) in prompts.iter().enumerate() {
            let rows = engine.echo_logprobs(p, &params, top_k.max(1), max.min(1));
            ntok += p.len();
            // saturating for the same reason as `reuse_split`: `rows` is the engine's, `p` is the
            // request's, and a short row set must read 0 rather than 1.8e19.
            ngen += rows.len().saturating_sub(p.len());
            choices.push(choice_logprobs(i, p, &rows, tok));
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[serve] echo {} prompt(s), {ntok} prompt tok + {ngen} gen in {dt:.2}s ({:.1} tok/s)",
            prompts.len(),
            (ntok + ngen) as f64 / dt.max(1e-9)
        );
        let body = format!(
            r#"{{"object":"text_completion","model":"{model_id}","choices":[{}],"usage":{{"prompt_tokens":{ntok},"completion_tokens":{ngen},"total_tokens":{}}}}}"#,
            choices.join(","),
            ntok + ngen
        );
        return respond(stream, "200 OK", &body);
    }

    // `prompt` accepts a string OR a token-id array (or a batch of either) — the same lift the echo
    // path uses, so a generation request from an id-sending client works too.
    let prompt = if chat {
        chat_toks
    } else {
        prompts.into_iter().next().unwrap_or_default()
    };

    // ── SESSION PICKUP (before the walk — the walker must be handed the CARRIED state) ──
    // Under the walker the session's KV holds only the last active WINDOW, not the conversation, so
    // longest-common-prefix matching against the full prompt no longer identifies a conversation.
    // The stable identity is the conversation's opening: a NAMED session wins, else the hash of the
    // first 64 prompt tokens. Named heuristic, stated as one — a client that wants determinism
    // should pass `session`. The non-walking path keeps the original LCP behaviour untouched.
    let named = jstr(&req, "session");
    let conv_key = named.clone().or_else(|| {
        (chat && walking).then(|| format!("conv-{:x}", fxhash(&prompt[..prompt.len().min(64)])))
    });
    let mut sess = {
        let mut tbl = sessions.lock().unwrap();
        let hit = if let Some(k) = &conv_key {
            tbl.iter().position(|(n, _)| n == k)
        } else if chat && std::env::var_os("SERVEFOLD_LCP_SESSIONS").is_some() {
            // **OPT-IN, and it was the default until it was served.** Longest common prefix wins —
            // a full-prefix hit reuses everything, a boundary-shifted one rewinds to the LCP
            // (Session::lcp; the engine handles the rewind).
            //
            // As a DEFAULT this is wrong for any stateless OpenAI-style client, and the OpenAI API
            // has no `session` field for one to opt out with. Every chat request shares the chat
            // TEMPLATE PREAMBLE, so `lcp > 0` matches on `<|im_start|>system…` and the second
            // request of a conversation — or a plain retry — reuses a state already past its
            // prompt. MEASURED through the server, 2026-08-17, Qwen3.8-27B: request 1 correct,
            // requests 2 and 3 of the IDENTICAL prompt return `''`, and a three-turn growing
            // conversation returned `''` on every turn. With reuse off, the same four requests
            // answer correctly at 26–35 tok/s.
            //
            // The multi-turn saving is real and is kept — behind this dial, and reachable without
            // it by passing `session`, which is the deterministic path the note below already
            // recommends.
            tbl.iter()
                .enumerate()
                .map(|(i, (_, s))| (i, s.lcp(&prompt)))
                .filter(|&(_, l)| l > 0)
                .max_by_key(|&(_, l)| l)
                .map(|(i, _)| i)
        } else {
            None
        };
        hit.map(|i| tbl.remove(i).1)
    };
    // WAS THIS A CARRY OR A REBUILD? Printed because the namespace split above was invisible: a
    // session missed on every turn still answers, still prints a prompt count, still prints tok/s.
    // `STATE.md`'s first discipline line is that a silent no-op reports a number; a walker that
    // silently re-lays its whole track every turn is that defect wearing the carry's name.
    let carry = if sess.is_some() { "carried" } else { "FRESH" };
    // NO `reused` IS MEASURED HERE. It used to be, against the prompt as received — and then the
    // walker below REBINDS `prompt` to the reassembled active window, so the print subtracted a
    // count taken in one frame from a length taken in another and wrapped. `session_generate_stream`
    // records the split itself (`Session::carried`/`folded`, via `reuse_split`); this reads it.
    let mut s = sess.take().unwrap_or_else(|| engine.new_session(&params));

    // ── the WALKING prefill: extend the track, prefill only what the question needs ──
    // PROCESSIVE (the kinesin step): the carried session is handed in, so the walker EXTENDS its
    // microtubule by the new tokens rather than re-laying it. Detaching per request would be Law 3's
    // `L = 1` lane (`recursion_pins_coherence_retrieval_cannot`), which has no uniform coherence
    let (prompt, walk_note) = if walking && prompt.len() > params.walk_window {
        let t0 = Instant::now();
        // FRAME the yanked evidence instead of splicing it raw. The spans are cut out of the middle
        // of the history, so they carry half-open chat markers and start mid-sentence; concatenating
        // them straight onto the prompt hands an instruct model a corrupted template — an
        // `<|im_start|>user` that never closes, sentences joined into nonsense — and it answers as if
        // the whole context were noise. Measured at 0.5B: base recalled the planted fact, the raw
        // splice did not, with the fact PRESENT in the window both times. Presenting the same tokens
        // as a delimited quoted block is the difference.
        let (open_t, close_t) = (tok.encode(WALK_OPEN), tok.encode(WALK_CLOSE));
        let (evidence, query, nspans, fresh) =
            engine.walk_prefill(&mut s, &prompt, &params, open_t.len() + close_t.len());
        let mut active =
            Vec::with_capacity(open_t.len() + evidence.len() + close_t.len() + query.len());
        if !evidence.is_empty() {
            // SANITIZE BEFORE FRAMING — see `sanitize_evidence`. The prose delimiters below are not
            // sufficient on their own: a raw `<|im_end|>` inside a yanked span ends the live turn at
            // template level and serves the remainder as fresh conversation. `rp` has done this since
            // `[RP-3]` defect 2; the served path did not, and the D0 work grade measured the cost —
            // the rules were retrieved on every task turn and delivered inside a broken frame.
            let mut clean = crate::serve::sanitize_evidence(tok, &evidence, "Assistant");
            // the rewrite is not length-preserving, so re-check the budget the frame was charged for
            // and trim the OLDEST evidence if it grew (spans are in stream order).
            let room = params
                .walk_window
                .saturating_sub(open_t.len() + close_t.len() + query.len());
            if clean.len() > room {
                clean.drain(..clean.len() - room);
            }
            active.extend_from_slice(&open_t);
            active.extend_from_slice(&clean);
            active.extend_from_slice(&close_t);
        }
        active.extend_from_slice(&query);
        if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
            // **PRINT WHAT WAS SERVED, not what was yanked.** This printed the raw `evidence` and I
            // read it as proof the sanitize step had not landed — it had; the print was upstream of
            // it. A diagnostic that shows an earlier value than the one the model saw is worse than
            // no diagnostic, because it is trusted. `active` is what the model actually got.
            eprintln!(
                "  [walk-debug] served window ({} tok): {:?}",
                active.len(),
                tok.decode(&active)
            );
            eprintln!(
                "  [walk-debug] raw yank was ({} tok, pre-sanitize)",
                evidence.len()
            );
        }
        let note = format!(
            " [walk: +{fresh} tok onto a {}-tok track in {:.0} ms, yanked {nspans} span(s), active window {}]",
            s.substrate_len(),
            t0.elapsed().as_secs_f64() * 1e3,
            active.len()
        );
        (active, note)
    } else {
        (prompt, String::new())
    };

    // ── THE EMISSION, framed one of two ways off the SAME call ──────────────────────────────────
    // The token hook has existed since `generate_stream` was written and its doc has said "the SSE
    // hook" the whole time; nothing consumed it. The single-body arm passes `|_| true` and the SSE
    // arm passes a frame writer, so the two arms cannot drift in what they generate — only in how it
    // reaches the socket. Parity is asserted below rather than assumed.
    let t0 = Instant::now();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let rid = format!("chatcmpl-{:016x}", fxhash(&prompt) ^ created);
    let mut sent = 0usize;
    let mut hangup: Option<std::io::Error> = None;
    let gen = if streaming {
        sse_open(stream)?;
        // OpenAI's first chunk carries `delta.role` and no content; clients that assemble the
        // message from deltas alone key off it.
        if chat {
            sse_frame(
                stream,
                &chunk_json(&rid, created, model_id, true, true, "", "null", ""),
            )?;
        }
        let mut acc: Vec<usize> = Vec::new();
        engine.session_generate_stream(&mut s, &prompt, &params, |t| {
            // The stop token is not text. The single-body arm trims it off before decoding; this
            // one must not put it on the wire, or the two arms disagree by `<|im_end|>`.
            if params.eos == Some(t) {
                return true;
            }
            acc.push(t);
            // **DECODE THE PREFIX AND EMIT THE DELTA — not `decode(&[t])`.** A byte-level BPE splits
            // one UTF-8 character across several tokens, and `Tokenizer::decode` ends in
            // `from_utf8_lossy`, so decoding a single token in the middle of such a character yields
            // U+FFFD and the character is LOST — permanently, since the next token decodes to the
            // tail bytes alone and is also lossy. Decoding the whole accumulated prefix and holding
            // back a trailing U+FFFD emits exactly the valid decode so far; the next token completes
            // the character and the held-back bytes go out then. O(n²) in the reply's length, at
            // ~microseconds against a ~30 ms token.
            let full = tok.decode(&acc);
            let Some(new) = stream_delta(&full, sent) else {
                return true;
            };
            let piece = esc(new);
            sent += new.len();
            match sse_frame(
                stream,
                &chunk_json(&rid, created, model_id, chat, false, &piece, "null", ""),
            ) {
                Ok(()) => true,
                // The client hung up mid-reply. `on_token`'s `false` is the early stop, and this is
                // what it is for: a 27B decode nobody is reading still holds the GPU for the full
                // `max_tokens`.
                Err(e) => {
                    hangup = Some(e);
                    false
                }
            }
        })
    } else {
        engine.session_generate_stream(&mut s, &prompt, &params, |_| true)
    };
    let dt = t0.elapsed().as_secs_f64();
    if crate::serve::walk_profiling() {
        crate::serve::WALK_PROFILE[6].fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let stopped = params.eos.is_some() && gen.last().copied() == params.eos;
    let finish = if stopped { "stop" } else { "length" };
    // strip the stop token itself from the rendered text
    let text = tok.decode(if stopped {
        &gen[..gen.len() - 1]
    } else {
        &gen[..]
    });
    eprintln!(
        "[serve] {carry} prompt {} (reused {}, prefilled {}) + gen {} in {:.2}s ({:.1} tok/s){walk_note}",
        prompt.len(),
        s.carried,
        s.folded,
        gen.len(),
        dt,
        (s.folded + gen.len()) as f64 / dt.max(1e-9)
    );
    // ── `WALK_PROFILE=1`: WHERE THIS TURN'S SECONDS WENT ────────────────────────────────────────
    // Printed as DELTAS over the phase counters, plus the RESIDUAL (`turn` minus the phases that were
    // measured), so the breakdown either adds up to the wall clock or says by how much it does not.
    // `track` is the substrate length the absorb was charged against, which is the axis the cost is
    // claimed to grow along.
    if crate::serve::walk_profiling() {
        let w = crate::serve::walk_profile();
        let ms = |i: usize| (w[i].saturating_sub(wp0[i])) as f64 / 1e6;
        let (tok_ms, abs_ms, addr_ms, col_ms, gat_ms, walk_ms, dec_ms) =
            (ms(5), ms(0), ms(1), ms(2), ms(3), ms(4), ms(6));
        let turn_ms = t_turn.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[profile] track {} prompt {} gen {} | tokenize {tok_ms:.0} absorb {abs_ms:.0} ADDRESS {addr_ms:.0} (fwd {:.0} lmgate {:.0}, resid {:.0}) columns {col_ms:.0} gather {gat_ms:.0} (winkey {:.0} rank {:.0}, resid {:.0}) (walk_prefill {walk_ms:.0}, residual {:.0}) | decode {dec_ms:.0} | turn {turn_ms:.0} ms, unaccounted {:.0} ms",
            s.substrate_len(),
            prompt.len(),
            gen.len(),
            ms(10),
            ms(11),
            addr_ms - (ms(10) + ms(11)),
            ms(8),
            ms(9),
            gat_ms - (ms(8) + ms(9)),
            walk_ms - (abs_ms + addr_ms + col_ms + gat_ms),
            turn_ms - (tok_ms + walk_ms + dec_ms),
        );
    }

    // Put the carried state back (chat or named sessions), LRU-capped, UNDER THE KEY THE PICKUP
    // ABOVE WILL LOOK FOR.
    //
    // ⚠ It did not. The pickup resolves a walking chat request to `conv-<hash of the first 64 prompt
    // tokens>` — deliberately stable across turns, because under the walker the session's KV holds
    // only the last active window and LCP can no longer identify a conversation. This line then
    // stored it under `auto-<hash of s.toks>`, i.e. a hash of THAT TURN'S ACTIVE WINDOW, which
    // changes every turn by construction. Two namespaces that never meet ⇒ **every turn missed and
    // built a fresh session**, so `Session::absorbed` was 0 on entry to `walk_prefill` and the whole
    // history was re-absorbed and re-embedded from scratch, every turn:
    //
    //     [address] +126/434 bindings over delta[0..435] … in  8670 ms
    //     [address] +141/470 bindings over delta[0..471] … in  9588 ms
    //     [address] +151/507 bindings over delta[0..508] … in  9718 ms
    //
    // — `base = 0` each time, cost growing linearly in the transcript, i.e. O(n²) over a session.
    // That is the 176-second `walk_prefill` in the record, and it is also the motor detaching: the
    // processive extend that `walk_prefill`'s own comment says must never be re-laid was re-laid on
    // every request, and the walker paid for the carry without ever getting it.
    if chat || named.is_some() {
        let key = conv_key.unwrap_or_else(|| format!("auto-{:x}", fxhash(&s.toks)));
        let mut tbl = sessions.lock().unwrap();
        tbl.retain(|(k, _)| *k != key);
        if tbl.len() >= MAX_SESSIONS {
            tbl.remove(0);
        }
        tbl.push((key, s));
    }

    // ── close the SSE stream: the finish frame, the usage, `[DONE]`, the terminal chunk ─────────
    if streaming {
        if let Some(e) = &hangup {
            // Nothing more can be written; let the socket drop. Reported because a truncated reply
            // and a client that walked away look identical in a transcript.
            eprintln!("[serve] client hung up after {sent} B of stream ({e})");
            return Ok(());
        }
        // **PARITY, CHECKED RATHER THAN CLAIMED.** The frames are built from prefix decodes and the
        // single-body arm decodes once at the end; they are the same string only if the hold-back
        // rule is right. If they ever differ, the number says by how much.
        if sent != text.len() {
            eprintln!(
                "[serve] ⚠ stream/body MISMATCH: streamed {sent} B, body would be {} B",
                text.len()
            );
        }
        let usage = format!(
            r#","usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}"#,
            prompt.len(),
            gen.len(),
            prompt.len() + gen.len()
        );
        let fin = format!("\"{finish}\"");
        let _ = sse_frame(
            stream,
            &chunk_json(&rid, created, model_id, chat, false, "", &fin, &usage),
        );
        let _ = sse_frame(stream, "[DONE]");
        return sse_close(stream);
    }

    let served = served_prompt_field(tok, &prompt);
    let body = if chat {
        format!(
            r#"{{"object":"chat.completion","model":"{model_id}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{finish}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}{served}}}"#,
            esc(&text),
            prompt.len(),
            gen.len(),
            prompt.len() + gen.len()
        )
    } else {
        format!(
            r#"{{"object":"text_completion","model":"{model_id}","choices":[{{"index":0,"text":"{}","finish_reason":"{finish}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}{served}}}"#,
            esc(&text),
            prompt.len(),
            gen.len(),
            prompt.len() + gen.len()
        )
    };
    respond(stream, "200 OK", &body)
}

/// **`SERVEFOLD_ECHO_SERVED=1` — the prompt the model ACTUALLY received, on the HTTP surface.**
///
/// `SERVEFOLD_WALK_DEBUG` already prints the assembled active window, but it prints it to the
/// SERVER's stderr, so an HTTP client cannot attribute a failure: `scripts/d0_work.py` graded rules
/// 4/9 for the walker and could not distinguish *the gather never put the rules in the window* (an
/// ADDRESS failure) from *the rules were in the window and the model ignored them* (a DECODER
/// failure), which have completely different fixes. The two are separated by exactly one datum — was
/// the rule's TEXT in the prompt — and it is only available on this side of the walker's rebinding of
/// `prompt` to `open_t ++ evidence ++ close_t ++ query`.
///
/// Returns `""` unless the env var is set, so the response body is **byte-identical** with the lane
/// off (D3's standing null): nothing is computed, no field is emitted. It is a report of state
/// already decided — the generation is finished by the time this runs — so it cannot move a number.
/// Off by default because the field carries the whole active window, i.e. the conversation, and a
/// serving surface should not echo that to every client that did not ask.
fn served_prompt_field(tok: &Tokenizer, prompt: &[usize]) -> String {
    if std::env::var_os("SERVEFOLD_ECHO_SERVED").is_none() {
        return String::new();
    }
    format!(r#","served_prompt":"{}""#, esc(&tok.decode(prompt)))
}

/// **The served sampler is ONE object, not two dials.** `(temperature, top_p)` resolve together:
/// request field → `SERVEFOLD_TOPP` (the null control) → the served default.
///
/// `temperature` is 1.0, not 0.0 — this endpoint implements the OpenAI surface, whose documented
/// default IS 1.0, and an omitted field must mean what the surface says it means. 0.0 made every
/// client that leaves `temperature` out (OpenCode among them) decode GREEDILY, which is the collapse
/// regime by theorem: `select_is_two_paths_past_the_monad`'s B face is `selectStep v v = v` — on an
/// unmoved field greedy selection is the identity, so the reply is a fixpoint rather than a choice.
/// `GenParams::default()` keeps 0.0 deliberately: it is the library's explicit-control struct and the
/// harnesses' oracle.
///
/// `top_p` is 0.95, not the wire default 1.0, and that is the **other half of the same change**. At
/// `temperature == 0` the draw is argmax and the nucleus is dead code (`sample`'s singleton-nucleus
/// short circuit), so moving temperature off 0.0 is exactly what made `top_p` load-bearing on this
/// path — and `top_p = 1.0` is *no nucleus at all*: untruncated multinomial over 151936 tokens.
/// Measured through this endpoint, one binary, 10 one-line Rust tasks × 3 seeds × {tern3, Q4},
/// graded by `rustc`: **`top_p` 0.95 → 30/120 compile (25.0%); `top_p` 1.0 → 2/120 (1.7%)**, while
/// temperature 0.9 vs 1.0 at 0.95 is 18/60 vs 12/60 (not separated). The nucleus is the whole effect.
/// 0.95 is not a tuned constant: it is what `rp`, this repo's own product gate, already decodes at
/// (`rp.rs`, `RP_TOPP` default). The adjacent `rep_pen` line states the same principle — served
/// requests take the coherence fix by default and a client can turn it off explicitly.
///
/// **Null control (D3):** `SERVEFOLD_TOPP=1.0` reproduces the pre-change served pair exactly.
fn served_sampler(req: &SyntaxTerm, env_top_p: Option<f64>) -> (f64, f64) {
    let temperature = jnum(req, "temperature").unwrap_or(1.0);
    let top_p = jnum(req, "top_p").or(env_top_p).unwrap_or(0.95);
    (temperature, top_p)
}

/// An f64 env override (used for the served sampler's null control).
fn envd(k: &str) -> Option<f64> {
    std::env::var(k).ok().and_then(|s| s.parse().ok())
}

/// Lift the `prompt` field to a BATCH of token-id sequences. OpenAI's `prompt` is a string, an array
/// of strings, an array of token ids, or an array of token-id arrays; `lm_eval` sends the last shape
/// (`tokenized_requests=True` ⇒ `list[list[int]]`) even at batch size 1. Always returns at least one
/// (possibly empty) sequence.
fn prompt_batch(req: &SyntaxTerm, tok: &Tokenizer) -> Vec<Vec<usize>> {
    match field(req, "prompt") {
        Some(SyntaxTerm::B(Atom::Str(s))) => vec![tok.encode(s)],
        Some(SyntaxTerm::Fourth(items)) => {
            let mut ids: Vec<usize> = Vec::new();
            let mut out: Vec<Vec<usize>> = Vec::new();
            for it in items {
                match it {
                    // a nested array → one sequence of the batch
                    SyntaxTerm::Fourth(inner) => out.push(inner.iter().filter_map(as_id).collect()),
                    // a bare string → tokenize it as its own sequence
                    SyntaxTerm::B(Atom::Str(s)) => out.push(tok.encode(s)),
                    // bare numbers → one flat id sequence
                    other => {
                        if let Some(i) = as_id(other) {
                            ids.push(i);
                        }
                    }
                }
            }
            if !ids.is_empty() {
                out.push(ids);
            }
            if out.is_empty() {
                out.push(Vec::new());
            }
            out
        }
        _ => vec![Vec::new()],
    }
}

/// A non-negative integer token id from a JSON scalar (the parser keeps numbers as text).
fn as_id(t: &SyntaxTerm) -> Option<usize> {
    match t {
        SyntaxTerm::B(Atom::Num(s)) => s
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| *v >= 0.0)
            .map(|v| v as usize),
        _ => None,
    }
}

/// Render one `choices[]` entry for the echo path, in OpenAI's `logprobs` shape. `token_logprobs[0]`
/// and `top_logprobs[0]` are `null` (position 0 has no conditioning context) — `lm_eval` slices
/// `[ctxlen:-1]` with `ctxlen > 0` asserted, so it never reads them.
fn choice_logprobs(
    index: usize,
    prompt: &[usize],
    rows: &[TokenLogprob],
    tok: &Tokenizer,
) -> String {
    let piece = |t: usize| {
        let s = tok.decode(&[t]);
        if s.is_empty() {
            format!("<|{t}|>")
        } else {
            s
        }
    };
    let mut tokens = Vec::with_capacity(rows.len());
    let mut lps = Vec::with_capacity(rows.len());
    let mut tops = Vec::with_capacity(rows.len());
    let mut offs = Vec::with_capacity(rows.len());
    let mut off = 0usize;
    for r in rows {
        let s = piece(r.token);
        offs.push(off.to_string());
        off += s.len();
        tokens.push(format!("\"{}\"", esc(&s)));
        lps.push(match r.logprob {
            Some(v) if v.is_finite() => fmt_lp(v),
            _ => "null".into(),
        });
        tops.push(if r.top.is_empty() {
            "null".into()
        } else {
            let body: Vec<String> = r
                .top
                .iter()
                .map(|&(t, v)| format!("\"{}\":{}", esc(&piece(t)), fmt_lp(v)))
                .collect();
            format!("{{{}}}", body.join(","))
        });
    }
    let text: String = rows.iter().map(|r| piece(r.token)).collect();
    let _ = prompt;
    format!(
        r#"{{"index":{index},"text":"{}","finish_reason":"length","logprobs":{{"tokens":[{}],"token_logprobs":[{}],"top_logprobs":[{}],"text_offset":[{}]}}}}"#,
        esc(&text),
        tokens.join(","),
        lps.join(","),
        tops.join(","),
        offs.join(",")
    )
}

/// A log-probability as finite JSON (`-inf` has no JSON literal; clamp to a very negative number so
/// a summed score stays arithmetic rather than becoming `null`/`NaN` downstream).
fn fmt_lp(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.7}")
    } else {
        "-9999.0".into()
    }
}

/// A tiny stable hash for auto session keys (fxhash fold over the token stream).
fn fxhash(toks: &[usize]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in toks {
        h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Render `messages` as a ChatML prompt (`<|im_start|>role\ncontent<|im_end|>`) with an open assistant
/// turn — the template SmolLM/Qwen and most chat checkpoints use.
///
/// **`SERVEFOLD_NOTHINK=1` closes the reasoning block before generation starts.** Plain ChatML with a
/// bare open assistant turn is not a neutral template on a HYBRID-REASONING checkpoint — for Qwen3 it
/// *is* `enable_thinking=True`, and the model opens `<think>` as its first token. Measured on
/// `~/models/qwen3-8b` tern3, `max_tokens 400`, one of `scripts/d0_work.py`'s own tasks: **all 400
/// completion tokens were reasoning prose, zero fenced code, `finish_reason: length`** — so the work
/// grade reads 0/3 compiles for every arm AND for the floor, and the harness's floor guard then
/// refuses to grade. That is an instrument reading its own template, not a rung result.
///
/// The prefix is the model author's own switch, not a prompt trick: Qwen3's `chat_template` emits
/// `<think>\n\n</think>\n\n` immediately after the open assistant turn when `enable_thinking=False`.
/// Appending it here puts the generation on the far side of the closed block, so the sampler's first
/// token is content. It lands on the WALKER too without a second edit, because these are the last
/// tokens of `prompt` and `walk_prefill` carries the prompt's tail through as `query`.
///
/// Default OFF ⇒ the rendered string is byte-identical with the flag unset (D3's standing null), so
/// no recorded number moves. Set it only on checkpoints that HAVE a reasoning block; on one that does
/// not, `<think>` is ordinary text and would be served as such.
/// **Which chat template a checkpoint actually speaks**, DETECTED from the tokenizer's own special
/// tokens rather than assumed.
///
/// ChatML was hardcoded here, and serving anything else produced text that looks fine for a sentence
/// and then falls apart: measured on Llama-3.2-3B through the GPU path, the first two sentences were
/// correct and the tail was `</|im_start|>` and `<|fim_end|` emitted as ORDINARY TEXT — the model has
/// no such tokens, so it echoed the unfamiliar framing instead of closing the turn, and EOS never
/// fired because the turn was never opened in a form it recognised.
///
/// Detected by presence, the same way `MoeNames::detect` and `is_hybrid_checkpoint` work: the token
/// a family uses to open a turn is in its vocabulary and in no other family's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatDialect {
    /// `<|im_start|>role\ncontent<|im_end|>` — Qwen, SmolLM, most chat checkpoints.
    ChatMl,
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>` — Llama 3.x.
    Llama3,
}

impl ChatDialect {
    pub fn detect(tok: &Tokenizer) -> ChatDialect {
        if tok.special_id("<|start_header_id|>").is_some() {
            ChatDialect::Llama3
        } else {
            // ChatML is the fallback rather than a third arm: a checkpoint with neither marker has
            // no turn structure to get wrong, and ChatML is what every previously-served model used.
            ChatDialect::ChatMl
        }
    }
}

fn chat_prompt(req: &SyntaxTerm, dialect: ChatDialect) -> String {
    chat_prompt_with(
        req,
        std::env::var_os("SERVEFOLD_NOTHINK").is_some(),
        dialect,
    )
}

/// Render a chat prompt from plain role/content pairs. The one formatting law for every caller
/// that does not hold a parsed request already (the inference node builds its messages itself).
pub fn render_chat_prompt(
    messages: &[(String, String)],
    nothink: bool,
    dialect: ChatDialect,
) -> String {
    let mut s = String::new();
    if dialect == ChatDialect::Llama3 {
        // Llama 3 expects its BOS exactly once, at the front; the tokenizer does not add it here.
        s.push_str("<|begin_of_text|>");
    }
    for (role, content) in messages {
        match dialect {
            ChatDialect::ChatMl => {
                s.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"))
            }
            ChatDialect::Llama3 => s.push_str(&format!(
                "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
            )),
        }
    }
    match dialect {
        ChatDialect::ChatMl => s.push_str("<|im_start|>assistant\n"),
        ChatDialect::Llama3 => s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n"),
    }
    // The reasoning-block prefix is a Qwen3 switch and has no Llama analogue; applying it there
    // would serve ` thinking` as ordinary text, which is exactly the class of bug this function just
    // stopped having.
    if nothink && dialect == ChatDialect::ChatMl {
        s.push_str(" thinking\n\n</think>\n\n");
    }
    s
}

/// `chat_prompt`'s body with the flag lifted to an argument, so both branches are testable without
/// mutating process env (which no test can do safely under a threaded runner).
fn chat_prompt_with(req: &SyntaxTerm, nothink: bool, dialect: ChatDialect) -> String {
    let messages: Vec<(String, String)> = match field(req, "messages") {
        Some(SyntaxTerm::Fourth(msgs)) => msgs
            .iter()
            .map(|m| {
                (
                    jstr(m, "role").unwrap_or_else(|| "user".into()),
                    jstr(m, "content").unwrap_or_default(),
                )
            })
            .collect(),
        _ => Vec::new(),
    };
    render_chat_prompt(&messages, nothink, dialect)
}

// ── HTTP + JSON plumbing ────────────────────────────────────────────────────────────────────────

/// Read one HTTP/1.1 request: method, path, and body (by `Content-Length`). `None` on empty/closed.
pub(super) fn read_request<R: Read>(
    stream: &mut R,
) -> std::io::Result<Option<(String, String, String)>> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = find_crlf2(&buf) {
            break p;
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 1 << 20 {
            break buf.len(); // oversized header; let parsing fail gracefully
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut req_line = lines.next().unwrap_or("").split(' ');
    let method = req_line.next().unwrap_or("").to_string();
    let path = req_line.next().unwrap_or("").to_string();
    let clen = lines
        .find_map(|l| {
            l.strip_prefix("Content-Length:")
                .or_else(|| l.strip_prefix("content-length:"))
        })
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buf[(head_end + 4).min(buf.len())..].to_vec();
    while body.len() < clen {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(clen);
    Ok(Some((
        method,
        path,
        String::from_utf8_lossy(&body).into_owned(),
    )))
}

fn find_crlf2(b: &[u8]) -> Option<usize> {
    b.windows(4).position(|w| w == b"\r\n\r\n")
}

pub(super) fn respond<W: Write>(stream: &mut W, status: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())
}

/// **The incremental-detokenisation rule, in one place so it can be pinned.** `full` is the decode
/// of the WHOLE emitted prefix and `sent` is how many of its bytes are already on the wire; the
/// return is the new text to frame, or `None` for "nothing safe to send yet".
///
/// Two things it has to get right, both of which a naive `decode(&[tok])` gets wrong:
///
/// * A byte-level BPE splits one character across tokens, and `Tokenizer::decode` finishes in
///   `String::from_utf8_lossy`, so a prefix ending mid-character renders U+FFFD. Emitting that
///   would put a replacement char on the wire AND lose the character, since the next token decodes
///   to the tail bytes alone and is equally lossy. Trailing U+FFFD is therefore HELD BACK — the
///   next token completes the character and the whole thing goes out then.
/// * The decode of a longer prefix is not guaranteed monotone (the `Replace`/`Strip` decoders can
///   in principle rewrite), so a shorter-than-sent or non-boundary result yields `None` rather than
///   a panic on a bad slice index.
fn stream_delta(full: &str, sent: usize) -> Option<&str> {
    let safe = full.trim_end_matches('\u{fffd}');
    (safe.len() > sent && safe.is_char_boundary(sent)).then(|| &safe[sent..])
}

/// The SSE response head. **Chunked, not close-delimited**: with `Connection: close` and no length a
/// body is legal but ends at EOF, so a client cannot tell a completed stream from a dropped socket —
/// and a 27B reply that dies at token 300 would read as a short answer. The terminal `0\r\n\r\n`
/// makes "finished" a fact on the wire. `X-Accel-Buffering` is for the reverse proxy case, which
/// otherwise buffers the whole stream and hands it over as one body.
pub(super) fn sse_open<W: Write>(stream: &mut W) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\n\
          Content-Type: text/event-stream\r\n\
          Cache-Control: no-cache\r\n\
          X-Accel-Buffering: no\r\n\
          Transfer-Encoding: chunked\r\n\
          Connection: close\r\n\r\n",
    )?;
    stream.flush()
}

/// One `data: …` event, as one HTTP chunk, flushed — the token is on the wire before the next
/// forward pass begins rather than at the end of the reply.
pub(super) fn sse_frame<W: Write>(stream: &mut W, payload: &str) -> std::io::Result<()> {
    let ev = format!("data: {payload}\n\n");
    stream.write_all(format!("{:x}\r\n", ev.len()).as_bytes())?;
    stream.write_all(ev.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

pub(super) fn sse_close<W: Write>(stream: &mut W) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

/// One streaming frame body. `chat` selects `chat.completion.chunk`'s `delta` against
/// `text_completion`'s `text`; `role` marks the opening frame; `delta_esc` is ALREADY JSON-escaped
/// (escaping is per character, so escaping each piece and concatenating equals escaping the whole —
/// which is what makes the two arms' text identical); `finish` is the literal `null` or a quoted
/// reason; `tail` appends top-level fields (the usage object on the last frame).
#[allow(clippy::too_many_arguments)]
pub(super) fn chunk_json(
    id: &str,
    created: u64,
    model: &str,
    chat: bool,
    role: bool,
    delta_esc: &str,
    finish: &str,
    tail: &str,
) -> String {
    let (object, choice) = if chat {
        let r = if role { r#""role":"assistant","# } else { "" };
        (
            "chat.completion.chunk",
            format!(
                r#"{{"index":0,"delta":{{{r}"content":"{delta_esc}"}},"finish_reason":{finish}}}"#
            ),
        )
    } else {
        (
            "text_completion",
            format!(r#"{{"index":0,"text":"{delta_esc}","finish_reason":{finish}}}"#),
        )
    };
    format!(
        r#"{{"id":"{id}","object":"{object}","created":{created},"model":"{model}","choices":[{choice}]{tail}}}"#
    )
}

/// JSON-escape a string for a response body (control chars → `\uXXXX`; UTF-8 passes through).
pub(super) fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

pub(super) fn field<'a>(t: &'a SyntaxTerm, k: &str) -> Option<&'a SyntaxTerm> {
    match t {
        SyntaxTerm::Bu(v) => v.iter().find(|(kk, _)| kk == k).map(|(_, x)| x),
        _ => None,
    }
}
/// A string field, un-mangled from the parser's byte orientation.
/// Delimiters around the walker's yanked evidence. Plain prose, not template markers: the spans may
/// already contain half-open role markers, so the block must READ as quoted material rather than try
/// to be a well-formed turn of its own.
const WALK_OPEN: &str = "\n[earlier in this conversation]\n";
const WALK_CLOSE: &str = "\n[end of earlier context]\n";

/// A float env override.
/// `SERVEFOLD_WALK` is set — the walking prefill is the serving strategy for this process.
///
/// Read in the request path (not just at `serve`) because two dials have to FOLLOW it: the walker
/// needs the `ColdStore` (`recall`) and needs the semantic key (`walk_lane`). `[SERVE-1]` measured
/// what happens when they can be set independently — a walker with no store, silently answering
/// from a truncated window.
fn walking() -> bool {
    std::env::var_os("SERVEFOLD_WALK").is_some()
}

fn envf(k: &str, d: f32) -> f32 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

/// A numeric env override (the walker's dials are set per-process by benchmark drivers).
fn envn(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|s| s.parse().ok())
}

/// A JSON string field, **verbatim**.
///
/// This used to return `undo_latin1(s)`. That shim is a compensator for a source that carries one
/// Latin-1 char per UTF-8 byte, and `parse_surface` used to be exactly such a source — its JSON
/// string reader widened each byte to a `char`. It no longer is: the reader accumulates bytes and
/// decodes UTF-8 once, so it hands over real scalars and running the shim over them is a SECOND
/// decode. `modelfold::tokenizer` dropped the same 8 calls after measuring the damage on the
/// tokenizer-loading path (6264 of 151643 Qwen2.5 vocab keys silently rewritten into 91 alias
/// groups); these three were the same calls on the SERVING path, left behind.
///
/// The repair is **not idempotent** and it is not a no-op on chat input. Any string whose chars are
/// all `< 256` and whose bytes are valid UTF-8 gets rewritten. MEASURED, since the intuitive guess
/// is the wrong way round: plain accented prose is NOT the corrupting case — `"café"` is `63 61 66
/// E9` and a lone `E9` is not valid UTF-8, so it falls through, as do `"naïve"`, `"résumé"` and
/// `"£"`. The corrupting case is Latin-1-spelled UTF-8, i.e. mojibake — `"cafÃ©"` is `63 61 66 C3
/// A9`, which IS valid, and came back as `"café"`, so a user asking why their file renders as
/// `cafÃ©` had the evidence silently repaired out of the question, and a `session` key spelled that
/// way resolved to a different session than the one the client named. It was mostly benign only
/// because most prose fails the `from_utf8` and falls through, which describes luck, not a guard.
/// `tests::non_ascii_request_strings_survive_parse_surface_unchanged` pins it.
pub(super) fn jstr(t: &SyntaxTerm, k: &str) -> Option<String> {
    match field(t, k) {
        Some(SyntaxTerm::B(Atom::Str(s))) => Some(s.clone()),
        _ => None,
    }
}
pub(super) fn jnum(t: &SyntaxTerm, k: &str) -> Option<f64> {
    match field(t, k) {
        Some(SyntaxTerm::B(Atom::Num(s))) => s.parse().ok(),
        _ => None,
    }
}
pub(super) fn jbool(t: &SyntaxTerm, k: &str) -> Option<bool> {
    match field(t, k) {
        Some(SyntaxTerm::B(Atom::Bool(b))) => Some(*b),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(json: &str) -> SyntaxTerm {
        parse_surface(Surface::Json, json).expect("json")
    }

    /// **The capability block is published, and it matches what the surface accepts.**
    ///
    /// A gateway routes on this: an endpoint that cannot say what it accepts cannot be routed,
    /// and an endpoint that claims more than it accepts gets an image-bearing request answered
    /// from the text alone.
    #[test]
    fn the_capability_block_says_what_this_endpoint_takes_in() {
        let block = CAPABILITIES;
        assert!(block.contains("\"input_modalities\":[\"text\"]"), "{block}");
        assert!(block.contains("\"max_images\":0"), "{block}");
        assert!(block.contains("\"tools\":false"), "{block}");
    }

    /// **An image content part is refused by name, never dropped.**
    ///
    /// OpenAI's chat shape puts the image in `content` as an array part. This surface reads
    /// `content` as text, so an image part would be answered from the text alone — the same
    /// defect as a decider ignoring an image field, one layer up.
    #[test]
    fn an_image_content_part_is_refused_by_name() {
        let with_image = req(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}"#,
        );
        assert_eq!(
            image_part_in_messages(&with_image).as_deref(),
            Some("image_url")
        );
        // a plain text message is not an image part
        let text_only = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(image_part_in_messages(&text_only).is_none());
        // a content ARRAY of text parts only is not an image part either
        let text_parts =
            req(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#);
        assert!(image_part_in_messages(&text_parts).is_none());
    }

    /// The served sampler pair is PINNED. A client that omits both fields — OpenCode does — must get
    /// a nucleus, because `top_p = 1.0` is no nucleus at all and measures 1.7% compiling one-line
    /// Rust against 25.0% at 0.95 on this endpoint. Explicit request fields still win, and
    /// `SERVEFOLD_TOPP` is the null control that restores the pre-change pair exactly.
    #[test]
    fn served_sampler_defaults_are_pinned() {
        // omitted ⇒ the OpenAI temperature default, and a real nucleus
        assert_eq!(served_sampler(&req("{}"), None), (1.0, 0.95));
        // the null control reproduces the pre-change served pair, bit-for-bit
        assert_eq!(served_sampler(&req("{}"), Some(1.0)), (1.0, 1.0));
        // an explicit request field always wins over both the env and the default
        assert_eq!(
            served_sampler(&req(r#"{"top_p":0.5}"#), Some(1.0)),
            (1.0, 0.5)
        );
        assert_eq!(
            served_sampler(&req(r#"{"temperature":0.0,"top_p":1.0}"#), None),
            (0.0, 1.0)
        );
        // temperature is untouched by the nucleus lane
        assert_eq!(served_sampler(&req(r#"{"temperature":0.9}"#), None).0, 0.9);
    }

    /// **A Llama-3 checkpoint gets Llama-3 framing, and the two dialects are not interchangeable.**
    ///
    /// The failure this pins is not a crash — it is fluent text that decays. Served through the GPU
    /// path with ChatML hardcoded, Llama-3.2-3B produced two correct sentences and then emitted
    /// `</|im_start|>` and `<|fim_end|` AS ORDINARY TEXT: the model has no such tokens, so it echoed
    /// the unfamiliar framing instead of closing the turn, and EOS never fired because the turn was
    /// never opened in a form it recognised. Nothing asserts on prose, so only a template test
    /// catches it.
    ///
    /// The `<think>` prefix is checked to STAY OUT of the Llama arm for the same reason: it is a
    /// Qwen3 switch, and on a checkpoint without a reasoning block it is served as literal text.
    #[test]
    fn llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other() {
        let r = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        let cml = chat_prompt_with(&r, false, ChatDialect::ChatMl);
        let l3 = chat_prompt_with(&r, false, ChatDialect::Llama3);
        assert_eq!(
            cml,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            l3,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>\
<|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        // neither dialect's markers may appear in the other's render
        assert!(!l3.contains("<|im_start|>") && !l3.contains("<|im_end|>"));
        assert!(!cml.contains("<|start_header_id|>") && !cml.contains("<|begin_of_text|>"));
        // the Qwen3 reasoning switch is ChatML-only — on Llama it would be literal text
        assert!(!chat_prompt_with(&r, true, ChatDialect::Llama3).contains("<think>"));
        assert!(chat_prompt_with(&r, true, ChatDialect::ChatMl).contains("<think>"));
    }

    /// **The no-think prefix is EXACTLY Qwen3's `enable_thinking=False` suffix, and OFF is a byte
    /// identity.** The null half is the load-bearing one: `SERVEFOLD_NOTHINK` unset must leave the
    /// rendered prompt character-for-character what it was before the flag existed, or every recorded
    /// `rp`/`session`/D0 number taken through this endpoint is off its own baseline. The ON half pins
    /// the string against the model author's template rather than against an invented delimiter — a
    /// stray space or a single `\n` instead of `\n\n` is a different token sequence and the model
    /// re-opens the block.
    #[test]
    fn nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity() {
        let r = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        let off = chat_prompt_with(&r, false, ChatDialect::ChatMl);
        assert_eq!(
            off,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        let on = chat_prompt_with(&r, true, ChatDialect::ChatMl);
        assert_eq!(on, format!("{off}<think>\n\n</think>\n\n"));
        // the prefix is a SUFFIX of the render — the block closes on the far side of the open
        // assistant turn, so generation starts at content and the walker's `query` tail carries it.
        assert!(on.starts_with(&off) && on.ends_with("</think>\n\n"));
    }

    /// **A request string reaches the tokenizer exactly as the client sent it.** Three call sites
    /// here ran `undo_latin1` over `parse_surface` output — a compensator for a JSON reader that
    /// widened each byte to a `char`, applied to a reader that has not done that for some time. The
    /// same 8 calls were removed from `modelfold::tokenizer` after measuring that the second decode
    /// rewrote 6264 of 151643 Qwen2.5 vocab keys into 91 alias groups; these three were the copies
    /// left behind on the SERVING path, where the input is chat prose rather than a vocab key.
    ///
    /// **Which strings it actually rewrites — measured, because the intuitive answer is wrong.**
    /// The repair fires only when EVERY char is `< 256` AND those chars, taken as bytes, are valid
    /// UTF-8. A plain accented word does not qualify: `"café"` is `63 61 66 E9`, and a lone `E9` is
    /// not valid UTF-8, so it falls through — and `"naïve"`, `"résumé"`, `"10Â km"` and `"£"` all
    /// fall through for the same reason. What DOES qualify is Latin-1-spelled UTF-8, i.e. mojibake:
    /// `"cafÃ©"` is `63 61 66 C3 A9`, which is valid, and comes back as `"café"` — a user asking
    /// why their file renders as `cafÃ©` had the evidence silently repaired out of their question.
    /// An emoji short-circuits the whole thing at the first test (`U+1F389 ≥ 256`), so a test using
    /// only an emoji would have passed against the bug. Both shapes are checked below.
    #[test]
    fn non_ascii_request_strings_survive_parse_surface_unchanged() {
        let prose = "café 🎉 naïve";
        let mojibake = "cafÃ©"; // the shape the repair actually rewrites
        let r = req(
            r#"{"messages":[{"role":"user","content":"café 🎉 naïve"},{"role":"user","content":"cafÃ©"}],"session":"cafÃ©"}"#,
        );

        // the parser already yields real scalars — there is nothing for a repair to do
        let Some(SyntaxTerm::Fourth(msgs)) = field(&r, "messages") else {
            panic!("messages")
        };
        let Some(SyntaxTerm::B(Atom::Str(raw))) = field(&msgs[0], "content") else {
            panic!("content")
        };
        assert_eq!(
            raw, prose,
            "parse_surface hands over the accented + emoji string unchanged"
        );
        let Some(SyntaxTerm::B(Atom::Str(raw2))) = field(&msgs[1], "content") else {
            panic!("content")
        };
        assert_eq!(
            raw2, mojibake,
            "and the mojibake string too — bytes are not re-interpreted"
        );

        // …and every accessor on the request path passes both through
        assert_eq!(jstr(&msgs[0], "content").as_deref(), Some(prose));
        assert_eq!(jstr(&msgs[1], "content").as_deref(), Some(mojibake));
        assert_eq!(
            jstr(&r, "session").as_deref(),
            Some(mojibake),
            "the session KEY too — a rewritten key is a different session"
        );
        let p = chat_prompt(&r, ChatDialect::ChatMl);
        assert!(
            p.contains(prose) && p.contains(mojibake),
            "and both reach the ChatML prompt intact: {p:?}"
        );

        // NON-VACUOUS: state what the removed call did to exactly these inputs. If someone puts it
        // back, `jstr` above returns "café" for the session key and the assertions fail — this is why.
        let old = |s: &str| -> String {
            if s.chars().all(|c| (c as u32) < 256) {
                String::from_utf8(s.chars().map(|c| c as u8).collect())
                    .unwrap_or_else(|_| s.to_string())
            } else {
                s.to_string()
            }
        };
        assert_eq!(
            old(mojibake),
            "café",
            "PINNED: the second decode rewrites a Latin-1-spelled UTF-8 string"
        );
        assert_ne!(
            old(mojibake),
            mojibake,
            "PINNED: …into a different string than the client sent"
        );
        assert_eq!(old("rÃ©sumÃ©"), "résumé", "PINNED: and it is not a one-off");
        assert_eq!(
            old("Â£"),
            "£",
            "PINNED: currency mojibake collapses the same way"
        );
        assert_eq!(
            old(prose),
            prose,
            "PINNED: the EMOJI saved this one — a char ≥ 256 skips the repair entirely"
        );
        assert_eq!(old("café"), "café", "PINNED: and a lone accent survives only because E9 is invalid UTF-8 — luck, not a guard");
        assert_eq!(
            old("hello"),
            "hello",
            "PINNED: pure ASCII is a fixed point, which is why it looked harmless"
        );
        // not idempotent: the repair is not a projection, so re-applying keeps moving
        assert_ne!(
            old(&old("Ã\u{83}Â©")),
            old("Ã\u{83}Â©"),
            "PINNED: applying it twice is not the same as once"
        );
    }

    /// **The stream/body parity rule, at the one place it can break.** A byte-level BPE splits
    /// `é` (2 bytes) and `🎉` (4) across tokens; the decode of a prefix that ends inside one of
    /// them is lossy. Pinned because the failure is invisible in a transcript — the character is
    /// simply gone, and the reply still reads as fluent.
    #[test]
    fn a_character_split_across_tokens_is_held_back_not_mangled() {
        // the shape `Tokenizer::decode` produces at each step of `caf` + `é` split in half
        assert_eq!(stream_delta("caf", 0), Some("caf"));
        // prefix ends mid-character: from_utf8_lossy renders the lone lead byte as U+FFFD
        assert_eq!(
            stream_delta("caf\u{fffd}", 3),
            None,
            "an incomplete character must not go out as a replacement char"
        );
        // the next token completes it, and the WHOLE character is emitted then
        assert_eq!(stream_delta("café", 3), Some("é"));
        // and the concatenation of the pieces is exactly the final decode — which is the
        // property the served parity check compares against the single-body arm
        assert_eq!(String::from("caf") + "é", "café");
    }

    /// Nothing new, and a decode that went BACKWARDS, both yield `None` rather than a panicking
    /// slice — the emitter must never be the thing that kills a connection thread.
    #[test]
    fn stream_delta_never_slices_out_of_range() {
        assert_eq!(stream_delta("abc", 3), None);
        assert_eq!(stream_delta("ab", 5), None);
        assert_eq!(stream_delta("é", 1), None, "1 is inside the two-byte é");
    }

    /// The two wire shapes, since a client validates them: chat frames are
    /// `chat.completion.chunk` with a `delta`, completions frames carry `text`, and the finish
    /// frame is the only one with a non-null `finish_reason`.
    #[test]
    fn chunk_json_is_the_openai_shape() {
        let c = chunk_json("id1", 7, "m", true, true, "", "null", "");
        assert!(c.contains(r#""object":"chat.completion.chunk""#), "{c}");
        assert!(
            c.contains(r#""delta":{"role":"assistant","content":""}"#),
            "{c}"
        );
        assert!(c.contains(r#""finish_reason":null"#), "{c}");
        let t = chunk_json(
            "id1",
            7,
            "m",
            false,
            false,
            "hi",
            "\"stop\"",
            ",\"usage\":{}",
        );
        assert!(t.contains(r#""object":"text_completion""#), "{t}");
        assert!(t.contains(r#""text":"hi""#), "{t}");
        assert!(t.ends_with(r#","usage":{}}"#), "{t}");
    }
}
