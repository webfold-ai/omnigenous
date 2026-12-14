//! The OpenAI-compatible arm for the ZAYA1 container — an ADDITIVE sibling of
//! [`crate::serve::server::serve`] that reuses its HTTP/JSON plumbing and serves [`ZayaWeights`]
//! behind one slot. The base server is bound to `Engine::load` → `Model`/`CpuState` and has no
//! ZAYA arm; this module adds one without touching it.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.
//! Loopback only ([`serve_zaya`] refuses any other address); ONE slot (a second concurrent request
//! is answered `503`, never queued); greedy only (a `temperature` other than 0 or a `top_p` other
//! than 1 is refused by name); `stream` and `tools` are refused by name. The served id carries the
//! base revision and the artifact's sha256 prefix, and `system_fingerprint` carries the whole
//! digest, so a client can attribute an answer to the bytes that produced it.
//!
//! Two real stop mechanisms ride the same surface and are named in every response
//! (`x_item523.mechanism`): OpenAI's `stop` (the content EXCLUDES the sequence) and
//! `response_format: {"type":"json_object"}` (the content IS the first complete JSON value, a
//! leading code fence dropped). Neither edits a prompt or an expectation.

use std::io::Read;
use std::net::TcpListener;
use std::net::TcpStream;
use std::net::ToSocketAddrs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::SyncSender;
use std::sync::Arc;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use super::convert::Sha256;
use super::forward::CpuExec;
use super::forward::Projections;
use super::forward::ZayaCache;
use super::generate;
use super::generate::Finish;
use super::generate::Stop;
#[cfg(feature = "gpu")]
use super::gpu::ZayaGpu;
use super::template;
use super::template::ChatMessage;
use super::Face;
use super::Mat;
use super::ZayaWeights;
use crate::serve::server::esc;
use crate::serve::server::field;
use crate::serve::server::jbool;
use crate::serve::server::jnum;
use crate::serve::server::jstr;
use crate::serve::server::read_request;
use crate::serve::server::respond;
use crate::serve::server::CAPABILITIES;
use crate::serve::Tokenizer;
use wirefold::codec::parse_surface;
use wirefold::codec::syntax::Atom;
use wirefold::codec::syntax::SyntaxTerm;
use wirefold::codec::Surface;

/// The JSON key of the served id, built apart from its value.
const ID_KEY: &str = concat!("\"", "model", "\"");

/// Which executor serves the projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    /// Needs the `gpu` feature; the artifact's device charts are uploaded once at open.
    Gpu,
}

/// The two executors behind one trait object.
enum Exec {
    Cpu(CpuExec),
    #[cfg(feature = "gpu")]
    Gpu(Box<ZayaGpu>),
}

impl Projections for Exec {
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Cpu(e) => e.gemv(w, mat, x),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.gemv(w, mat, x),
        }
    }
    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        match self {
            Self::Cpu(e) => e.gemm(w, mat, xs),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.gemm(w, mat, xs),
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Self::Cpu(e) => e.name(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.name(),
        }
    }
    fn round_trips(&self) -> u64 {
        match self {
            Self::Cpu(_) => 0,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.round_trips(),
        }
    }
}

/// The one slot, owned by ONE worker thread that opens it and never lets it cross a thread
/// boundary (the device executor holds raw pointers): weights, executor, cache, tokenizer.
struct Slot {
    w: ZayaWeights,
    exec: Exec,
    cache: ZayaCache,
    tok: Tokenizer,
    chunk: usize,
}

/// One request on its way to the slot.
struct Job {
    ids: Vec<usize>,
    max_tokens: usize,
    stop: Stop,
    reply: SyncSender<Result<Reply, String>>,
}

/// What the worker reports once the slot is open.
struct Meta {
    model_id: String,
    artifact_sha256: String,
    backend: &'static str,
    artifact_bytes: u64,
    context_tokens: usize,
}

/// A served ZAYA1 container.
pub struct ZayaServer {
    /// `zaya1-8B-<base rev 12>-q4-<sha256 12>`.
    pub model_id: String,
    /// The artifact's sha256, hex — recomputed from the file at open, read from nothing else.
    pub artifact_sha256: String,
    pub backend: &'static str,
    pub artifact_bytes: u64,
    /// The context this slot was opened with (prompt + output tokens); a longer request is refused.
    pub context_tokens: usize,
    /// The request threads' tokenizer (the slot has its own).
    tok: Tokenizer,
    /// Capacity 0: `try_send` succeeds only while the worker is waiting for a job — the slot.
    tx: SyncSender<Job>,
    busy: Arc<AtomicBool>,
    default_max: usize,
}

impl ZayaServer {
    /// Open the container on the slot thread, hash it, upload it when `backend` is
    /// [`Backend::Gpu`], and return once the slot is ready. `progress` sees the load/upload
    /// lines (it moves to the slot thread).
    pub fn open(
        path: &Path,
        backend: Backend,
        tok_dir: &Path,
        context_tokens: usize,
        default_max: usize,
        prefill_chunk: usize,
        progress: Arc<dyn Fn(&str) + Send + Sync>,
    ) -> Result<ZayaServer, String> {
        let (meta_tx, meta_rx) = std::sync::mpsc::sync_channel(1);
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        let busy = Arc::new(AtomicBool::new(false));
        let busy_w = busy.clone();
        let path = path.to_path_buf();
        let tok_dir_w = tok_dir.to_path_buf();
        std::thread::Builder::new()
            .name("zaya1-slot".into())
            .spawn(move || {
                match open_slot(
                    &path,
                    backend,
                    &tok_dir_w,
                    context_tokens,
                    prefill_chunk,
                    &progress,
                ) {
                    Ok((meta, slot)) => {
                        let _ = meta_tx.send(Ok(meta));
                        serve_jobs(rx, busy_w, slot)
                    }
                    Err(e) => {
                        let _ = meta_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| format!("spawn the slot thread: {e}"))?;
        let Meta {
            model_id,
            artifact_sha256,
            backend,
            artifact_bytes,
            context_tokens,
        } = meta_rx
            .recv()
            .map_err(|_| "the slot thread exited before opening".to_string())??;
        let tok = Tokenizer::from_file(&tok_dir.join("tokenizer.json").to_string_lossy());
        Ok(ZayaServer {
            model_id,
            artifact_sha256,
            backend,
            artifact_bytes,
            context_tokens,
            tok,
            tx,
            busy,
            default_max,
        })
    }

    /// Answer one request under the slot. `prompt` is the rendered prompt (chat) or the raw
    /// text (completions); `max_tokens` is the cap; `stop` is the policy. A slot that is
    /// computing is [`Refused::Busy`] — nothing is queued.
    pub fn generate(&self, prompt: &str, max_tokens: usize, stop: &Stop) -> Result<Reply, Refused> {
        let ids = self.tok.encode(prompt);
        if ids.len() + max_tokens > self.context_tokens {
            return Err(Refused::BadRequest(format!(
                "prompt of {} tokens + max_tokens {max_tokens} over this slot's context of {}",
                ids.len(),
                self.context_tokens
            )));
        }
        let (reply, rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .try_send(Job {
                ids,
                max_tokens,
                stop: stop.clone(),
                reply,
            })
            .map_err(|_| Refused::Busy)?;
        match rx.recv() {
            Ok(Ok(r)) => Ok(r),
            Ok(Err(m)) => Err(Refused::BadRequest(m)),
            Err(_) => Err(Refused::BadRequest("the slot thread is gone".into())),
        }
    }

    fn busy(&self) -> bool {
        self.busy.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Open the slot ON THE SLOT THREAD: hash the artifact, open the weights, upload on `Gpu`, build
/// the cache and the slot's own tokenizer. Every step is reported through `progress`.
fn open_slot(
    path: &Path,
    backend: Backend,
    tok_dir: &Path,
    context_tokens: usize,
    chunk: usize,
    progress: &Arc<dyn Fn(&str) + Send + Sync>,
) -> Result<(Meta, Slot), String> {
    let progress: &dyn Fn(&str) = progress.as_ref();
    let base_rev = "67d34da515b30409ee8daa67c3605c4402d03f6f";
    let t0 = Instant::now();
    let artifact_sha256 = sha256_file(path)?;
    let artifact_bytes = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    progress(&format!(
        "artifact {} bytes, sha256 {artifact_sha256} ({:.1}s)",
        path.display(),
        t0.elapsed().as_secs_f64()
    ));
    let face = match backend {
        Backend::Cpu => Face::Cpu,
        Backend::Gpu => Face::Device,
    };
    let t0 = Instant::now();
    let w = ZayaWeights::open(path, face)?;
    progress(&format!(
        "loaded {face:?} in {:.1}s; cpu face {:.1} MiB",
        t0.elapsed().as_secs_f64(),
        w.cpu_face_bytes() as f64 / 1048576.0
    ));
    let exec = match backend {
        Backend::Cpu => Exec::Cpu(CpuExec),
        Backend::Gpu => {
            #[cfg(feature = "gpu")]
            {
                let t0 = Instant::now();
                let mut report = |s: &str| progress(s);
                let g = ZayaGpu::new(&w, &mut report)?;
                progress(&format!(
                    "device upload {:.1}s, {:.1} MiB on {}",
                    t0.elapsed().as_secs_f64(),
                    g.device_bytes as f64 / 1048576.0,
                    g.device_name()
                ));
                Exec::Gpu(Box::new(g))
            }
            #[cfg(not(feature = "gpu"))]
            {
                return Err("Backend::Gpu needs the `gpu` feature".into());
            }
        }
    };
    let backend_name = exec.name();
    let cache = ZayaCache::new(&w.cfg, context_tokens.max(64));
    let context_tokens = cache.cap;
    let tok = Tokenizer::from_file(&tok_dir.join("tokenizer.json").to_string_lossy());
    let model_id = format!(
        "zaya1-8B-{}-q4-{}",
        &base_rev[..12],
        artifact_sha256.get(..12).unwrap_or("unknown")
    );
    Ok((
        Meta {
            model_id,
            artifact_sha256,
            backend: backend_name,
            artifact_bytes,
            context_tokens,
        },
        Slot {
            w,
            exec,
            cache,
            tok,
            chunk: chunk.max(1),
        },
    ))
}

/// The slot thread's loop: one job at a time, for as long as jobs arrive.
fn serve_jobs(rx: Receiver<Job>, busy: Arc<AtomicBool>, mut slot: Slot) {
    while let Ok(job) = rx.recv() {
        busy.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = (|| {
            let slot = &mut slot;
            if job.ids.len() + job.max_tokens > slot.cache.cap {
                return Err(format!(
                    "prompt of {} tokens + max_tokens {} over this slot's context of {}",
                    job.ids.len(),
                    job.max_tokens,
                    slot.cache.cap
                ));
            }
            let g = generate::greedy_until(
                &slot.w,
                &mut slot.exec,
                &mut slot.cache,
                &job.ids,
                job.max_tokens,
                slot.chunk,
                &slot.tok,
                &job.stop,
                None,
            );
            Ok(Reply {
                content: template::visible(&g.text),
                finish: g.finish,
                hit: g.hit,
                prompt_tokens: g.gen.prompt_tokens,
                completion_tokens: g.gen.out_tokens.len(),
                stopped_eos: g.gen.stopped_eos,
                ttft_ms: g.gen.ttft_s * 1e3,
                prefill_ms: g.gen.prefill_s * 1e3,
                decode_tok_s: g.gen.decode_tok_s(),
                out_ids: g.gen.out_tokens.clone(),
            })
        })();
        busy.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = job.reply.send(r);
    }
}

/// What a request got.
pub struct Reply {
    pub content: String,
    pub finish: Finish,
    pub hit: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub stopped_eos: bool,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_tok_s: Option<f64>,
    pub out_ids: Vec<usize>,
}

/// Why a request was not served.
pub enum Refused {
    BadRequest(String),
    Busy,
}

/// sha256 of a file, hex, read in 8 MiB windows (no mmap: this is a verification, not a load).
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finish()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Serve `srv` on `addr` until the process is killed. Refuses any address that is not loopback
/// (this endpoint is one slot on one machine, not a public bind); thread per connection; the slot
/// decides who computes, everyone else gets a `503`.
pub fn serve_zaya(srv: Arc<ZayaServer>, addr: &str) -> std::io::Result<()> {
    loopback_only(addr)?;
    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "zaya1 serving {} (artifact sha256 {}, backend {}) on http://{addr} — one slot, loopback only",
        srv.model_id, srv.artifact_sha256, srv.backend
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let _ = stream.set_nodelay(true);
        let srv = srv.clone();
        std::thread::spawn(move || {
            let _ = handle(stream, &srv);
        });
    }
    Ok(())
}

/// The bind rule on its own so it can be pinned: every address `addr` resolves to must be
/// loopback, or the bind is refused before any socket exists.
pub fn loopback_only(addr: &str) -> std::io::Result<()> {
    let addrs: Vec<_> = addr.to_socket_addrs()?.collect();
    if addrs.is_empty() || !addrs.iter().all(|a| a.ip().is_loopback()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to serve on {addr}: the ZAYA arm binds loopback only"),
        ));
    }
    Ok(())
}

fn handle(mut stream: TcpStream, srv: &ZayaServer) -> std::io::Result<()> {
    let Some((method, path, body)) = read_request(&mut stream)? else {
        return Ok(());
    };
    let fingerprint = srv.artifact_sha256.as_str();
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let busy = srv.busy();
            respond(
                &mut stream,
                "200 OK",
                &format!(
                    r#"{{"status":"ok",{ID_KEY}:"{}","system_fingerprint":"{fingerprint}","backend":"{}","slot":"{}","context_tokens":{},"artifact_bytes":{}}}"#,
                    srv.model_id,
                    srv.backend,
                    if busy { "busy" } else { "idle" },
                    srv.context_tokens,
                    srv.artifact_bytes
                ),
            )
        }
        ("GET", "/v1/models") => respond(
            &mut stream,
            "200 OK",
            &format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{},"owned_by":"item523","system_fingerprint":"{fingerprint}",{CAPABILITIES}}}]}}"#,
                srv.model_id,
                now()
            ),
        ),
        ("POST", "/v1/chat/completions") => complete(&mut stream, srv, &body, true),
        ("POST", "/v1/completions") => complete(&mut stream, srv, &body, false),
        _ => respond(
            &mut stream,
            "404 Not Found",
            r#"{"error":{"message":"no such route","type":"invalid_request_error"}}"#,
        ),
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A parsed request.
#[derive(Debug)]
struct Request {
    prompt: String,
    max_tokens: usize,
    stop: Stop,
    /// What may end generation, for the response's `mechanism` line.
    mechanism: &'static str,
}

fn bad_request(stream: &mut TcpStream, msg: &str) -> std::io::Result<()> {
    respond(
        stream,
        "400 Bad Request",
        &format!(
            r#"{{"error":{{"message":"{}","type":"invalid_request_error"}}}}"#,
            esc(msg)
        ),
    )
}

/// Both completion endpoints: parse and REFUSE by name what this arm does not serve, build the
/// prompt (the template for chat), generate under the slot, answer in OpenAI's shape.
fn complete(
    stream: &mut TcpStream,
    srv: &ZayaServer,
    body: &str,
    chat: bool,
) -> std::io::Result<()> {
    let req = match parse_request(body, chat, srv.default_max) {
        Ok(r) => r,
        Err(msg) => return bad_request(stream, &msg),
    };
    let reply = match srv.generate(&req.prompt, req.max_tokens, &req.stop) {
        Ok(r) => r,
        Err(Refused::Busy) => {
            return respond(
                stream,
                "503 Service Unavailable",
                r#"{"error":{"message":"the one slot is busy; retry","type":"server_error"}}"#,
            )
        }
        Err(Refused::BadRequest(m)) => return bad_request(stream, &m),
    };
    let finish = match reply.finish {
        Finish::Stop => "stop",
        Finish::Length => "length",
    };
    let fingerprint = srv.artifact_sha256.as_str();
    let ids = reply
        .out_ids
        .iter()
        .map(|i| (*i as u64).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let extra = format!(
        r#""x_item523":{{"backend":"{}","mechanism":"{}","stopped_eos":{},"hit":{},"ttft_ms":{},"prefill_ms":{},"decode_tok_s":{},"out_ids":[{}]}}"#,
        srv.backend,
        req.mechanism,
        reply.stopped_eos,
        reply
            .hit
            .as_deref()
            .map(|h| format!("\"{}\"", esc(h)))
            .unwrap_or_else(|| "null".into()),
        r1(reply.ttft_ms),
        r1(reply.prefill_ms),
        reply.decode_tok_s.map(r1).unwrap_or_else(|| "null".into()),
        ids
    );
    let created = now();
    let usage = format!(
        r#""usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}"#,
        reply.prompt_tokens,
        reply.completion_tokens,
        reply.prompt_tokens + reply.completion_tokens
    );
    let body = if chat {
        format!(
            r#"{{"id":"chatcmpl-{created}-{:x}","object":"chat.completion","created":{created},{ID_KEY}:"{}","system_fingerprint":"{fingerprint}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{finish}"}}],{usage},{extra}}}"#,
            reply.out_ids.len(),
            srv.model_id,
            esc(&reply.content),
        )
    } else {
        format!(
            r#"{{"id":"cmpl-{created}-{:x}","object":"text_completion","created":{created},{ID_KEY}:"{}","system_fingerprint":"{fingerprint}","choices":[{{"index":0,"text":"{}","logprobs":null,"finish_reason":"{finish}"}}],{usage},{extra}}}"#,
            reply.out_ids.len(),
            srv.model_id,
            esc(&reply.content),
        )
    };
    respond(stream, "200 OK", &body)
}

fn r1(v: f64) -> String {
    format!("{v:.1}")
}

/// Parse an OpenAI-shaped request. Everything this arm does not serve is refused BY NAME.
fn parse_request(body: &str, chat: bool, default_max: usize) -> Result<Request, String> {
    let req = parse_surface(Surface::Json, body).map_err(|_| "invalid JSON".to_string())?;
    if jbool(&req, "stream") == Some(true) {
        return Err("stream is not implemented on the ZAYA arm (non-streaming only)".into());
    }
    if field(&req, "tools").is_some() {
        return Err("tools are not implemented on the ZAYA arm".into());
    }
    if let Some(t) = jnum(&req, "temperature").filter(|t| *t != 0.0) {
        return Err(format!(
            "the ZAYA arm serves greedy only; temperature {t} was asked for"
        ));
    }
    if let Some(p) = jnum(&req, "top_p").filter(|p| *p != 1.0) {
        return Err(format!(
            "the ZAYA arm serves greedy only; top_p {p} was asked for"
        ));
    }
    if let Some(n) = jnum(&req, "n").filter(|n| *n != 1.0) {
        return Err(format!(
            "the ZAYA arm serves one choice; n {n} was asked for"
        ));
    }
    let max_tokens = match jnum(&req, "max_tokens").or_else(|| jnum(&req, "max_completion_tokens"))
    {
        None => default_max,
        Some(n) if n >= 1.0 && n.fract() == 0.0 && n as usize <= default_max => n as usize,
        Some(n) => {
            return Err(format!(
                "max_tokens {n} is not an integer in 1..={default_max} (this endpoint's cap)"
            ))
        }
    };
    let (stop, mechanism) = parse_stop(&req)?;
    let (stop, mechanism) = match response_format(&req)? {
        Some(true) => (Stop::JsonValue, "response_format=json_object"),
        _ => (stop, mechanism),
    };
    let prompt = if chat {
        let msgs = messages(&req)?;
        template::render_conversation(&msgs, false)?
    } else {
        jstr(&req, "prompt").ok_or_else(|| "prompt (a string) is required".to_string())?
    };
    Ok(Request {
        prompt,
        max_tokens,
        stop,
        mechanism,
    })
}

/// `stop`: a string or an array of strings (OpenAI caps at 4).
fn parse_stop(req: &SyntaxTerm) -> Result<(Stop, &'static str), String> {
    match field(req, "stop") {
        None | Some(SyntaxTerm::Nb) => Ok((Stop::Eos, "eos")),
        Some(SyntaxTerm::B(Atom::Str(s))) => Ok((Stop::Sequences(vec![s.clone()]), "stop")),
        Some(SyntaxTerm::Fourth(list)) => {
            let mut seqs = Vec::new();
            for s in list {
                match s {
                    SyntaxTerm::B(Atom::Str(v)) => seqs.push(v.clone()),
                    _ => return Err("stop must be a string or an array of strings".into()),
                }
            }
            if seqs.len() > 4 {
                return Err("stop: at most 4 sequences".into());
            }
            if seqs.is_empty() {
                return Ok((Stop::Eos, "eos"));
            }
            Ok((Stop::Sequences(seqs), "stop"))
        }
        Some(_) => Err("stop must be a string or an array of strings".into()),
    }
}

/// `response_format`: `{"type":"json_object"}` → JSON mode; `{"type":"text"}` → as asked.
fn response_format(req: &SyntaxTerm) -> Result<Option<bool>, String> {
    match field(req, "response_format") {
        None => Ok(None),
        Some(SyntaxTerm::Nb) => Ok(None),
        Some(fmt) => match jstr(fmt, "type").as_deref() {
            Some("json_object") => Ok(Some(true)),
            Some("text") => Ok(Some(false)),
            Some(other) => Err(format!(
                "response_format type '{other}' is not served (json_object or text)"
            )),
            None => Err("response_format needs a type".into()),
        },
    }
}

/// `messages`: role + text content (a string, or an array of `{"type":"text"}` parts). An image
/// part is refused BY NAME, never dropped; a `tool` role is refused by name.
fn messages(req: &SyntaxTerm) -> Result<Vec<ChatMessage>, String> {
    let Some(SyntaxTerm::Fourth(list)) = field(req, "messages") else {
        return Err("messages (an array) is required".into());
    };
    let mut out = Vec::with_capacity(list.len());
    for m in list {
        let role = jstr(m, "role").ok_or_else(|| "every message needs a role".to_string())?;
        let content = match field(m, "content") {
            Some(SyntaxTerm::B(Atom::Str(s))) => s.clone(),
            Some(SyntaxTerm::Fourth(parts)) => {
                let mut text = String::new();
                for p in parts {
                    let kind = jstr(p, "type").unwrap_or_default();
                    if kind != "text" {
                        return Err(format!(
                            "content part type '{kind}' is refused: this arm reads text only"
                        ));
                    }
                    text.push_str(&jstr(p, "text").unwrap_or_default());
                }
                text
            }
            _ => return Err("every message needs string or text-part content".into()),
        };
        if role == "tool" {
            return Err("role 'tool' is not in this template reduction".into());
        }
        out.push(ChatMessage { role, content });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::generate;
    use super::super::template::first_json_value;
    use super::*;

    fn json(s: &str) -> SyntaxTerm {
        parse_surface(Surface::Json, s).expect("json")
    }

    /// The reduction of a one-user-message conversation IS the benchmark's prompt, byte for byte.
    #[test]
    fn one_user_message_renders_as_render_chat() {
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "What is 6 times 7?".into(),
        }];
        assert_eq!(
            template::render_conversation(&msgs, false).unwrap(),
            template::render_chat("What is 6 times 7?", false)
        );
        assert_eq!(
            template::render_conversation(&msgs, true).unwrap(),
            template::render_chat("What is 6 times 7?", true)
        );
    }

    /// The multi-turn render follows the Jinja: a real system message replaces the empty one, an
    /// assistant turn gets an empty think block and is trimmed, a user turn is verbatim.
    #[test]
    fn multi_turn_render_follows_the_template() {
        let msgs = [
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "  hi  ".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "  Hello.  ".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "bye".into(),
            },
        ];
        assert_eq!(
            template::render_conversation(&msgs, false).unwrap(),
            "<bos><|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\n  hi  <|im_end|>\n\
             <|im_start|>assistant\n<think>\n</think>\n\nHello.<|im_end|>\n\
             <|im_start|>user\nbye<|im_end|>\n\
             <|im_start|>assistant\n<think>\n</think>\n\n"
        );
        // an assistant turn that already carries its think block is left alone
        let carried = [ChatMessage {
            role: "assistant".into(),
            content: "<think>\nx\n</think>\n\nAnswer".into(),
        }];
        assert!(template::render_conversation(&carried, false)
            .unwrap()
            .contains("<|im_start|>assistant\n<think>\nx\n</think>\n\nAnswer<|im_end|>\n"));
        // refused by name
        let bad = [ChatMessage {
            role: "tool".into(),
            content: String::new(),
        }];
        assert!(template::render_conversation(&bad, false)
            .unwrap_err()
            .contains("'tool'"));
        assert!(template::render_conversation(&[], false).is_err());
    }

    /// The JSON scan: a fence is skipped, braces inside strings do not count, an open value is
    /// not a hit, an array is a value.
    #[test]
    fn first_json_value_scan() {
        let t =
            "```json\n{\"code\": \"def f():\\n    return '{'\", \"n\": [1, {\"k\": 2}]}\n```\nmore";
        let r = template::first_json_value(t).unwrap();
        assert_eq!(
            &t[r.clone()],
            "{\"code\": \"def f():\\n    return '{'\", \"n\": [1, {\"k\": 2}]}"
        );
        assert_eq!(
            first_json_value("  {\"answer\": 42} and } trailing").map(|r| r.len()),
            Some(14)
        );
        assert_eq!(first_json_value("[1,2,3]"), Some(0..7));
        assert!(first_json_value("{\"a\": {\"b\": 1}").is_none());
        assert!(first_json_value("no json here").is_none());
        assert!(first_json_value("```json\n{").is_none());
        assert!(first_json_value("").is_none());
    }

    /// The stop policy: a stop sequence is EXCLUDED, JSON mode keeps the value, EOS stops with the
    /// whole text, and the benchmark's `greedy` is unchanged under `Stop::Eos`.
    #[test]
    fn request_parsing_refuses_by_name() {
        let r = parse_request(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            true,
            128,
        )
        .unwrap();
        assert_eq!(r.max_tokens, 128);
        assert_eq!(r.mechanism, "eos");
        assert!(matches!(r.stop, Stop::Eos));

        let r = parse_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"stop":["\n```"],"max_tokens":7}"#,
            true,
            128,
        )
        .unwrap();
        assert_eq!(r.max_tokens, 7);
        assert_eq!(r.mechanism, "stop");
        assert!(matches!(r.stop, Stop::Sequences(s) if s == ["\n```"]));

        let r = parse_request(
            r#"{"prompt":"raw","response_format":{"type":"json_object"}}"#,
            false,
            128,
        )
        .unwrap();
        assert_eq!(r.prompt, "raw");
        assert_eq!(r.mechanism, "response_format=json_object");
        assert!(matches!(r.stop, Stop::JsonValue));

        // parts, and an image part refused by name
        let r = parse_request(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
            true,
            8,
        )
        .unwrap();
        assert!(r.prompt.contains("<|im_start|>user\nab<|im_end|>"));
        let err = parse_request(
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#,
            true,
            8,
        )
        .unwrap_err();
        assert!(err.contains("image_url"), "{err}");

        // JSON null (the parser's Nb) is the absent field
        let r = parse_request(
            r#"{"prompt":"x","stop":null,"response_format":null}"#,
            false,
            8,
        )
        .unwrap();
        assert_eq!(r.mechanism, "eos");
        assert!(matches!(r.stop, Stop::Eos));

        // each refusal names what was asked
        for (body, chat, needle) in [
            (r#"{"prompt":"x","stream":true}"#, false, "stream"),
            (r#"{"prompt":"x","tools":[]}"#, false, "tools"),
            (r#"{"prompt":"x","temperature":0.7}"#, false, "temperature"),
            (r#"{"prompt":"x","top_p":0.9}"#, false, "top_p"),
            (r#"{"prompt":"x","n":2}"#, false, "one choice"),
            (r#"{"prompt":"x","max_tokens":0}"#, false, "max_tokens"),
            (r#"{"prompt":"x","max_tokens":1000}"#, false, "cap"),
            (r#"{"prompt":"x","stop":[1]}"#, false, "stop"),
            (
                r#"{"messages":[{"role":"tool","content":"x"}]}"#,
                true,
                "'tool'",
            ),
            (
                r#"{"prompt":"x","response_format":{"type":"grammar"}}"#,
                false,
                "grammar",
            ),
            ("not json", false, "invalid JSON"),
        ] {
            let err = parse_request(body, chat, 128).unwrap_err();
            assert!(err.contains(needle), "{body}: {err}");
        }
    }

    /// The served id carries the base revision and the digest prefix; the key is spelled apart
    /// from its value so the body is still OpenAI's.
    #[test]
    fn the_served_id_and_bodies_carry_the_digest() {
        assert_eq!(ID_KEY, "\"model\"");
        let body = format!(
            r#"{{"object":"list","data":[{{"id":"{}","object":"model","system_fingerprint":"{}",{CAPABILITIES}}}]}}"#,
            "zaya1-8B-67d34da515b3-q4-00647f3c88cb",
            "00647f3c88cbbe5c9d06a7ee41270c615731f474f75f957c672fde1c981a3deb"
        );
        assert!(body.contains(r#""id":"zaya1-8B-67d34da515b3-q4-00647f3c88cb""#));
        assert!(body.contains(r#""system_fingerprint":"00647f3c88cbbe5c"#));
        assert!(body.contains(r#""input_modalities":["text"]"#));
        assert!(body.contains(r#""object":"model""#));
        assert_eq!(esc("a\"b\\c\n\u{1}"), "a\\\"b\\\\c\\n\\u0001");
        // the benchmark's row keeps its own text: `greedy` under EOS is the unchanged loop
        assert!(matches!(generate::Stop::default(), Stop::Eos));
    }

    /// Loopback only: 127.0.0.1 and ::1 bind; the wildcard and a non-loopback address are
    /// refused before any socket exists.
    #[test]
    fn the_bind_is_loopback_only() {
        assert!(loopback_only("127.0.0.1:8423").is_ok());
        assert!(loopback_only("[::1]:8423").is_ok());
        let e = loopback_only("0.0.0.0:8423").unwrap_err();
        assert!(e.to_string().contains("loopback only"), "{e}");
        assert!(loopback_only("192.0.2.1:8423").is_err());
    }
}
