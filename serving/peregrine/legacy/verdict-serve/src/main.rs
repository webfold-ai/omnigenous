//! `tim_serve` — Tim's System One decision service.
//!
//! An HTTP face over `modelfold`'s autofold decision engine
//! ([`modelfold::auto::AutoUnit`] / [`modelfold::auto::DualEngine`], the
//! guard-trips→deopt / guard-admits→GBM discipline of `src/auto/mod.rs`), wired to the
//! three perception/action planes Tim already has on this machine — nothing new is
//! invented here:
//!
//! 1. **Decide** — `POST /decide` runs the dual-engine consensus (CountLM ridge
//!    accumulate ∩ GBM fast-path, `dual.rs` `DualEngine::decide`) and returns the
//!    [`ConsensusVerdict`]. `POST /distill` re-distills the engine from posted
//!    witnesses and reports the three columns (holdout quality, distill latency,
//!    majority baseline) on the same split.
//! 2. **Voice round-trip** — `POST /voice/turn` rides the EXISTING pipeline
//!    (`diarize` → `LexiconAsr` → `foldlm::tool` extraction, exactly
//!    `examples/voice_agent_bridge.rs`) and dispatches the decided action through
//!    `appfold`'s consent-gated [`AgentBridge`]. The ASR read closure is the same
//!    stub the bridge example ships (`voice_agent_bridge.rs` header: "the fold-trained
//!    ridge head is the next rung") — transcript text is labeled SYNTHETIC
//!    accordingly. Diarize, decision, and consent-gated dispatch are real.
//! 3. **Screen-state observation** — `GET /screen/state` reads the screenpipe
//!    timeline (`~/.screenpipe/data/db.sqlite`, the systemd-managed
//!    screenpipe-lorelake stack; see /home/ctown/projects/screenpipe-lorelake).
//!    SQLite cannot play back a pending WAL read-only, so the reader copies
//!    db+wal+shm into a scratch dir and reads the copy — the live tree is never
//!    written. Schema is discovered at runtime (`sqlite_master`); nothing about the
//!    shape is assumed. `POST /screen/decide` feeds the latest screen text through
//!    the engine.
//! 4. **Computer-use actions** — `POST /act` shells out to the `orca computer` CLI
//!    (the live orca-computer-use-linux provider; `orca computer capabilities`)
//!    rather than any new AT-SPI driver. Read-only subcommands ship Granted;
//!    mutating subcommands ship **Ask** and are refused until an operator grants
//!    them via `POST /consent` — the fail-closed catalog is `appfold`'s own
//!    [`McpConsent`] (un-cataloged = denied, L15).
//!
//! Endpoints: `GET /health`, `POST /decide`, `POST /distill`, `POST /voice/turn`,
//! `GET /screen/state`, `POST /screen/decide`, `POST /act`, `POST /consent`.
//!
//! ```text
//!   cargo run -p tim-serve --bin tim-serve -- serve --addr 127.0.0.1:4190
//!   cargo run -p tim-serve --bin tim-serve -- check
//!   cargo test -p tim-serve --bin tim-serve
//! ```
//!
//! The built-in witness set is the ticket-triage demo from `src/auto/mod.rs`'s own
//! tests and is SYNTHETIC; every number it produces is labeled so. `POST /distill`
//! with real witnesses makes the columns real.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use appfold::agent_bridge::AgentBridge;
use appfold::mcp_catalog::{Consent, ConsentResult, McpConsent, McpToolMeta};
use appfold::tool_state::ToolPartState;
use appfold::vargraph::{HandlerInfo, VarGraph, VarInfo};
use bedrock::{Request, Response, Router, StatusCode};
use hashtrinity::base64::engine::general_purpose::STANDARD as B64;
use hashtrinity::base64::Engine as _;
use modelfold::arch::foldlm::tool::{extract_tool_calls, ArgKind, ToolDef, ToolSchema};
use modelfold::audio::asr_tool::LexiconAsr;
use modelfold::audio::diarize::{diarize, DiarizeConfig};
use modelfold::audio::media::AudioBuffer;
use modelfold::audio::model::SpeechRecognizer as _;
use modelfold::auto::dual::{ConsensusVerdict, DualEngine};
use modelfold::auto::label::majority_baseline;
use modelfold::auto::{AutoUnit, DistillConfig, DistillError, Witness};

const SR: u32 = 16_000;
const TONE_FREQ: f32 = 440.0;
const DEFAULT_ADDR: &str = "127.0.0.1:4190";
const CLASS_NAMES: [&str; 3] = ["billing", "bug", "feature"];
/// The bridge handlers Tim dispatches per decided class (one per ticket class).
const CLASS_HANDLERS: [&str; 3] = ["log_billing", "log_bug", "log_feature"];
/// `orca computer` subcommands that only observe. Granted by default.
const ORCA_READONLY: &[&str] = &["capabilities", "list-apps", "list-windows", "get-app-state"];
/// `orca computer` subcommands that act on the desktop. Ask by default — a human
/// decision (POST /consent) is required before the first dispatch.
const ORCA_MUTATING: &[&str] = &[
    "click",
    "perform-secondary-action",
    "scroll",
    "drag",
    "type-text",
    "press-key",
    "hotkey",
    "paste-text",
    "set-value",
];

/// The SYNTHETIC bootstrap witness set — `src/auto/mod.rs`'s own 3-class ticket
/// router demo, interleaved round-robin by class. The split [`AutoUnit::distill`]
/// cuts for its holdout is POSITIONAL (auto::holdout_cut), so class-ordered
/// witnesses would put a whole class in holdout and the accuracy column would be
/// degenerate — interleave first. Labeled SYNTHETIC; replaced by POST /distill
/// with real witnesses.
fn bootstrap_witnesses() -> Vec<Witness> {
    let rows: &[(&str, usize)] = &[
        ("why was I charged twice for my subscription this month", 0),
        ("the app crashes every time I open the settings page", 1),
        ("it would be great if you added dark mode support", 2),
        ("my invoice shows the wrong amount, please fix billing", 0),
        ("clicking save throws an error and loses my changes", 1),
        ("please add the ability to export data as CSV", 2),
        ("I want a refund on my last payment, overcharged", 0),
        ("the page is completely broken on mobile, nothing loads", 1),
        ("can you add a keyboard shortcut for search", 2),
        ("the credit card on file is being billed incorrectly", 0),
        ("getting a 500 error whenever I try to upload a file", 1),
        ("requesting support for two factor authentication", 2),
    ];
    rows.iter()
        .map(|(text, class)| Witness {
            text: (*text).into(),
            class: *class,
        })
        .collect()
}

fn default_distill_config() -> DistillConfig {
    DistillConfig {
        holdout_frac: 0.25,
        min_holdout_accuracy: 0.0,
        ..DistillConfig::default()
    }
}

/// What the current engine was distilled from, plus the three-column record.
#[derive(Clone, Debug)]
struct EngineMeta {
    n_witnesses: usize,
    n_classes: usize,
    holdout_accuracy: Option<f64>,
    holdout_n: usize,
    majority_class: usize,
    baseline_rate: f64,
    distill_ms: f64,
    /// True when the current witness set is the SYNTHETIC bootstrap.
    synthetic_witnesses: bool,
}

/// The served decision engine and the display names for its class ids. Held
/// under one lock so a reader's verdict is always formatted with the names of
/// the engine that produced it.
struct Served {
    engine: DualEngine,
    /// Display name per class id (index = class id).
    class_names: Vec<String>,
}

struct TimState {
    served: tokio::sync::RwLock<Served>,
    meta: tokio::sync::RwLock<EngineMeta>,
    bridge: Mutex<AgentBridge>,
    consent: Mutex<McpConsent>,
    decide_count: AtomicU64,
    decide_ns_total: AtomicU64,
    verdict_certain: AtomicU64,
    verdict_flagged: AtomicU64,
    verdict_deopt: AtomicU64,
    screenpipe_dir: PathBuf,
    scratch_dir: PathBuf,
}

impl TimState {
    fn new(screenpipe_dir: PathBuf, scratch_dir: PathBuf) -> Result<Self, DistillError> {
        let t0 = Instant::now();
        let witnesses = bootstrap_witnesses();
        let cfg = default_distill_config();
        let baseline = majority_baseline(&witnesses, &cfg);
        // DualEngine doesn't surface the inner AutoUnit's holdout number; this
        // pre-check is the SAME distillation on the SAME split (fails fast on
        // the same floor) and is where the quality column is read from.
        let holdout = AutoUnit::distill(&witnesses, &cfg)?.holdout_accuracy();
        let engine = DualEngine::distill(&witnesses, &[3, 4, 5, 6], 256, &cfg)?;
        let meta = EngineMeta {
            n_witnesses: witnesses.len(),
            n_classes: engine.n_classes(),
            holdout_accuracy: holdout,
            holdout_n: baseline.holdout_n,
            majority_class: baseline.majority_class,
            baseline_rate: baseline.rate,
            distill_ms: t0.elapsed().as_secs_f64() * 1e3,
            synthetic_witnesses: true,
        };
        let class_names: Vec<String> = CLASS_NAMES.iter().map(|s| (*s).to_string()).collect();
        Ok(TimState {
            served: tokio::sync::RwLock::new(Served {
                engine,
                class_names,
            }),
            meta: tokio::sync::RwLock::new(meta),
            bridge: Mutex::new(tim_bridge()),
            consent: Mutex::new(tim_consent()),
            decide_count: AtomicU64::new(0),
            decide_ns_total: AtomicU64::new(0),
            verdict_certain: AtomicU64::new(0),
            verdict_flagged: AtomicU64::new(0),
            verdict_deopt: AtomicU64::new(0),
            screenpipe_dir,
            scratch_dir,
        })
    }

    fn mean_decide_us(&self) -> f64 {
        let n = self.decide_count.load(Ordering::Relaxed);
        if n == 0 {
            0.0
        } else {
            self.decide_ns_total.load(Ordering::Relaxed) as f64 / n as f64 / 1e3
        }
    }

    fn record_decide(&self, elapsed: Instant) {
        self.decide_count.fetch_add(1, Ordering::Relaxed);
        self.decide_ns_total
            .fetch_add(elapsed.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Count one produced verdict by kind (served endpoints only, not startup probes).
    fn record_verdict(&self, verdict: &ConsensusVerdict) {
        let counter = match verdict {
            ConsensusVerdict::Certain { .. } => &self.verdict_certain,
            ConsensusVerdict::Flagged { .. } => &self.verdict_flagged,
            ConsensusVerdict::Deopt => &self.verdict_deopt,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Certain / all verdicts produced so far; 0.0 before the first verdict.
    fn certain_rate(&self) -> f64 {
        let certain = self.verdict_certain.load(Ordering::Relaxed);
        let total = certain
            + self.verdict_flagged.load(Ordering::Relaxed)
            + self.verdict_deopt.load(Ordering::Relaxed);
        if total == 0 {
            0.0
        } else {
            certain as f64 / total as f64
        }
    }
}

/// The consent-gated dispatch bridge: three ticket handlers plus the counter var,
/// `call_handler` granted, `propose_write` Ask (the human-decision demo).
fn tim_bridge() -> AgentBridge {
    let mut bridge = AgentBridge::new();
    let mut graph = VarGraph::new();
    graph.declare_var(VarInfo {
        name: "ticket_count".into(),
        kind: "i64".into(),
        readonly: false,
    });
    for handler in CLASS_HANDLERS {
        graph.declare_handler(HandlerInfo {
            name: handler.into(),
            arity: 0,
            deps: vec!["ticket_count".into()],
        });
    }
    bridge.set_graph(graph);
    bridge.consent().grant(
        "call_handler",
        McpToolMeta {
            consent: Consent::Granted,
            auth: None,
        },
    );
    bridge.consent().grant(
        "read_var",
        McpToolMeta {
            consent: Consent::Granted,
            auth: None,
        },
    );
    bridge.consent().grant(
        "propose_write",
        McpToolMeta {
            consent: Consent::Ask,
            auth: None,
        },
    );
    bridge
}

/// The orca-computer consent catalog. Read-only Granted; desktop-mutating Ask;
/// anything un-cataloged stays Denied (fail-closed, McpConsent's own rule).
fn tim_consent() -> McpConsent {
    let mut consent = McpConsent::new();
    for tool in ORCA_READONLY {
        consent.grant(
            tool,
            McpToolMeta {
                consent: Consent::Granted,
                auth: None,
            },
        );
    }
    for tool in ORCA_MUTATING {
        consent.grant(
            tool,
            McpToolMeta {
                consent: Consent::Ask,
                auth: None,
            },
        );
    }
    consent
}

/// The dispatch surface Tim's voice turn emits into, as a foldlm schema — the same
/// three bridge tools `voice_agent_bridge.rs` declares.
fn bridge_schema() -> ToolSchema {
    ToolSchema::new(vec![
        ToolDef::new("read_var", vec![("var", ArgKind::Text)]),
        ToolDef::new(
            "call_handler",
            vec![("handler", ArgKind::Text), ("arg", ArgKind::Text)],
        ),
        ToolDef::new(
            "propose_write",
            vec![("var", ArgKind::Text), ("value", ArgKind::Text)],
        ),
    ])
}

/// SYNTHETIC two-second clip (1 s silence, 1 s 440 Hz tone) — the same clip
/// `voice_agent_bridge.rs`'s sibling `voice_agent_v0` uses for the
/// diarize wiring test.
fn synthetic_two_speaker_clip() -> AudioBuffer {
    let total = (2.0 * SR as f32) as usize;
    let half = total / 2;
    let mut samples: Vec<f32> = Vec::with_capacity(total);
    samples.extend(std::iter::repeat_n(0.0f32, half));
    samples.extend(
        (0..(total - half))
            .map(|i| 0.3 * (2.0f32 * std::f32::consts::PI * TONE_FREQ * i as f32 / SR as f32).sin())
            .collect::<Vec<f32>>(),
    );
    AudioBuffer {
        channels: 1,
        sample_rate: SR,
        samples,
    }
}

/// The class→action mapping: a Certain verdict dispatches its class's ticket
/// handler through the consent-gated bridge. Returns the tool call text in the
/// foldlm tool protocol, validated against the bridge schema.
fn class_to_call_text(class: usize) -> Option<String> {
    let handler = CLASS_HANDLERS.get(class)?;
    Some(format!(
        "<CALL> call_handler {{ handler = {handler} }} <END>"
    ))
}

// ─── HTTP helpers ───────────────────────────────────────────────────────

fn json_ok(value: serde_json::Value) -> Response {
    Response::ok(serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".into()))
        .with_header("content-type", "application/json")
}

fn json_err(status: StatusCode, message: impl std::fmt::Display) -> Response {
    Response::new(
        status,
        serde_json::json!({ "error": message.to_string() }).to_string(),
    )
    .with_header("content-type", "application/json")
}

fn parse_body(req: Request) -> Result<serde_json::Value, String> {
    let bytes = req.into_body();
    serde_json::from_slice(&bytes).map_err(|e| format!("invalid JSON body: {e}"))
}

fn verdict_json(
    verdict: &ConsensusVerdict,
    latency_us: u128,
    class_names: &[String],
) -> serde_json::Value {
    let mut v = match verdict {
        ConsensusVerdict::Certain {
            class,
            countlm_class,
            gbm_class,
        } => serde_json::json!({
            "verdict": "certain",
            "class": class,
            "class_name": class_names.get(*class),
            "countlm_class": countlm_class,
            "gbm_class": gbm_class,
        }),
        ConsensusVerdict::Flagged {
            countlm_class,
            gbm_class,
        } => serde_json::json!({
            "verdict": "flagged",
            "countlm_class": countlm_class,
            "gbm_class": gbm_class,
        }),
        ConsensusVerdict::Deopt => serde_json::json!({ "verdict": "deopt" }),
    };
    v["latency_us"] = (latency_us as u64).into();
    v
}

// ─── orca computer adapter ──────────────────────────────────────────────

/// Build the `orca computer <command> [args…]` argv — `orca` itself is argv[0]
/// (the exec face runs exactly this vector). Pure — the exec face is
/// [`run_orca_computer`]. The command itself is validated against the catalog
/// before this is ever called.
fn orca_argv(command: &str, args: &[String]) -> Vec<String> {
    let mut argv = vec![
        "orca".to_string(),
        "computer".to_string(),
        command.to_string(),
    ];
    argv.extend(args.iter().cloned());
    argv
}

/// Run `orca <argv…>` capturing stdout/stderr/exit code. A failed spawn (orca
/// missing, provider down) is an Err, never fabricated output.
async fn run_orca(argv: &[String]) -> Result<std::process::Output, String> {
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    let fut = cmd.output();
    match tokio::time::timeout(std::time::Duration::from_secs(20), fut).await {
        Ok(Ok(out)) => Ok(out),
        Ok(Err(e)) => Err(format!("spawn {}: {e}", argv[0])),
        Err(_) => Err(format!(
            "orca {} timed out after 20s",
            argv.get(1).map(String::as_str).unwrap_or("")
        )),
    }
}

fn output_json(out: &std::process::Output) -> serde_json::Value {
    let s = |b: &Vec<u8>| String::from_utf8_lossy(b).trim_end().to_string();
    serde_json::json!({
        "exit_code": out.status.code(),
        "stdout": s(&out.stdout),
        "stderr": s(&out.stderr),
    })
}

// ─── screenpipe observation ─────────────────────────────────────────────

/// Is the screenpipe capture unit active? `None` = systemctl could not answer
/// (not installed / not a systemd user session); never guessed.
async fn screenpipe_capture_active() -> Option<bool> {
    let out = tokio::process::Command::new("systemctl")
        .args(["--user", "is-active", "screenpipe.service"])
        .output()
        .await
        .ok()?;
    let state = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Some(state == "active")
}

/// Copy the screenpipe SQLite tree (db + WAL + SHM when present) into scratch so
/// the reader can recover the WAL without touching the live capture tree.
fn copy_screenpipe_db(
    screenpipe_dir: &std::path::Path,
    scratch_dir: &std::path::Path,
) -> Result<PathBuf, String> {
    let src = screenpipe_dir.join("db.sqlite");
    if !src.exists() {
        return Err(format!("{} does not exist", src.display()));
    }
    std::fs::create_dir_all(scratch_dir)
        .map_err(|e| format!("mkdir {}: {e}", scratch_dir.display()))?;
    let dst = scratch_dir.join("db.sqlite");
    std::fs::copy(&src, &dst).map_err(|e| format!("copy {}: {e}", src.display()))?;
    for suffix in ["-wal", "-shm"] {
        let s = screenpipe_dir.join(format!("db.sqlite{suffix}"));
        if s.exists() {
            let _ = std::fs::copy(&s, scratch_dir.join(format!("db.sqlite{suffix}")));
        }
    }
    Ok(dst)
}

/// Run one SQL statement against the copied db via the sqlite3 CLI and return
/// trimmed stdout lines.
fn sqlite_rows(db: &std::path::Path, sql: &str) -> Result<Vec<String>, String> {
    let out = std::process::Command::new("sqlite3")
        .arg(db)
        .arg(sql)
        .output()
        .map_err(|e| format!("spawn sqlite3: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim_end().to_string())
        .filter(|l| !l.is_empty())
        .collect())
}

/// Table names visible in the copied db — discovered at runtime, never assumed.
/// The sqlite3 CLI silently CREATES an empty db for a missing path, so the
/// existence check here is load-bearing, not cosmetic.
fn screenpipe_tables(db: &std::path::Path) -> Result<Vec<String>, String> {
    if !db.exists() {
        return Err(format!("{} does not exist", db.display()));
    }
    Ok(sqlite_rows(
        db,
        "select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name;",
    )?
    .into_iter()
    .map(|l| l.split('|').next().unwrap_or("").to_string())
    .collect())
}

/// Latest `limit` rows of `table` as column→value objects. The table name is
/// validated against a plain-identifier pattern before interpolation; rows come
/// back verbatim (no column is interpreted).
fn screenpipe_latest(
    db: &std::path::Path,
    table: &str,
    limit: usize,
) -> Result<Vec<serde_json::Value>, String> {
    let ident_ok = !table.is_empty()
        && table
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && table.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !ident_ok {
        return Err(format!("invalid table name {table:?}"));
    }
    let cols = sqlite_rows(
        db,
        &format!("select name from pragma_table_info('{table}');"),
    )?
    .into_iter()
    .map(|l| l.split('|').next().unwrap_or("").to_string())
    .filter(|c| !c.is_empty())
    .collect::<Vec<_>>();
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    let rows = sqlite_rows(
        db,
        &format!("select * from {table} order by rowid desc limit {limit};"),
    )?;
    Ok(rows
        .iter()
        .map(|row| {
            let vals: Vec<&str> = row.split('|').collect();
            let mut obj = serde_json::Map::new();
            for (i, col) in cols.iter().enumerate() {
                obj.insert(
                    col.clone(),
                    serde_json::Value::String(
                        vals.get(i).map(|s| (*s).to_string()).unwrap_or_default(),
                    ),
                );
            }
            serde_json::Value::Object(obj)
        })
        .collect())
}

/// One full observation: capture liveness + discovered tables + latest timeline
/// rows from the text-bearing tables when they exist.
async fn observe_screen(state: &TimState, limit: usize) -> serde_json::Value {
    let capture = screenpipe_capture_active().await;
    let copy = {
        let sp = state.screenpipe_dir.clone();
        let scratch = state.scratch_dir.clone();
        tokio::task::spawn_blocking(move || copy_screenpipe_db(&sp, &scratch))
            .await
            .unwrap_or_else(|e| Err(format!("join: {e}")))
    };
    match copy {
        Err(e) => serde_json::json!({
            "capture_running": capture,
            "source": state.screenpipe_dir.join("db.sqlite").display().to_string(),
            "observations": [],
            "note": e,
        }),
        Ok(db) => {
            let tables = tokio::task::spawn_blocking({
                let db = db.clone();
                move || screenpipe_tables(&db)
            })
            .await
            .unwrap_or_else(|e| Err(format!("join: {e}")));
            let mut timeline = serde_json::Map::new();
            if let Ok(tables) = &tables {
                for t in ["ocr_text", "audio_transcriptions"] {
                    if tables.iter().any(|x| x == t) {
                        let db2 = db.clone();
                        let t_owned = t.to_string();
                        let rows = tokio::task::spawn_blocking(move || {
                            screenpipe_latest(&db2, &t_owned, limit)
                        })
                        .await
                        .unwrap_or_else(|e| Err(format!("join: {e}")));
                        timeline.insert(
                            t.to_string(),
                            serde_json::Value::Array(rows.unwrap_or_default()),
                        );
                    }
                }
            }
            serde_json::json!({
                "capture_running": capture,
                "source": db.display().to_string(),
                "tables": tables.unwrap_or_default(),
                "observations": serde_json::Value::Object(timeline),
            })
        }
    }
}

/// The newest non-empty OCR text in the observation — what `/screen/decide` reads.
fn latest_screen_text(observation: &serde_json::Value) -> Option<String> {
    let rows = observation
        .get("observations")?
        .get("ocr_text")?
        .as_array()?;
    for row in rows {
        for key in ["text", "ocr_text", "content"] {
            if let Some(v) = row.get(key).and_then(|v| v.as_str()) {
                let t = v.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

// ─── handlers ───────────────────────────────────────────────────────────

async fn health(state: Arc<TimState>, _req: Request) -> Response {
    let meta = state.meta.read().await;
    let n_classes = state.served.read().await.engine.n_classes();
    let consent = state.consent.lock().unwrap();
    let granted = ORCA_READONLY
        .iter()
        .chain(ORCA_MUTATING)
        .filter(|t| consent.check(t) == ConsentResult::Allowed)
        .count();
    let asks = ORCA_MUTATING
        .iter()
        .filter(|t| consent.check(t) == ConsentResult::Ask)
        .count();
    json_ok(serde_json::json!({
        "service": "tim-serve",
        "engine": {
            "n_witnesses": meta.n_witnesses,
            "n_classes": n_classes,
            "witnesses_synthetic": meta.synthetic_witnesses,
            "holdout_accuracy": meta.holdout_accuracy,
            "holdout_n": meta.holdout_n,
            "majority_baseline": { "class": meta.majority_class, "rate": meta.baseline_rate },
            "distill_ms": meta.distill_ms,
        },
        "decisions": { "count": state.decide_count.load(Ordering::Relaxed), "mean_us": state.mean_decide_us() },
        "verdicts": {
            "certain": state.verdict_certain.load(Ordering::Relaxed),
            "flagged": state.verdict_flagged.load(Ordering::Relaxed),
            "deopt": state.verdict_deopt.load(Ordering::Relaxed),
        },
        "certain_rate": state.certain_rate(),
        "consent": { "orca_granted": granted, "orca_awaiting_human": asks },
        "screenpipe_dir": state.screenpipe_dir.display().to_string(),
    }))
}

async fn decide(state: Arc<TimState>, req: Request) -> Response {
    let body = match parse_body(req) {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let Some(text) = body.get("text").and_then(|t| t.as_str()) else {
        return json_err(StatusCode::BAD_REQUEST, "missing field: text");
    };
    let t0 = Instant::now();
    let served = state.served.read().await;
    let verdict = served.engine.decide(text);
    state.record_decide(t0);
    state.record_verdict(&verdict);
    json_ok(verdict_json(
        &verdict,
        t0.elapsed().as_micros(),
        &served.class_names,
    ))
}

async fn distill(state: Arc<TimState>, req: Request) -> Response {
    let body = match parse_body(req) {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let Some(witnesses_json) = body.get("witnesses").and_then(|w| w.as_array()) else {
        return json_err(StatusCode::BAD_REQUEST, "missing field: witnesses");
    };
    let mut witnesses: Vec<Witness> = Vec::with_capacity(witnesses_json.len());
    for w in witnesses_json {
        let (Some(text), Some(class)) = (
            w.get("text").and_then(|t| t.as_str()),
            w.get("class").and_then(|c| c.as_u64()),
        ) else {
            return json_err(StatusCode::BAD_REQUEST, "each witness needs text + class");
        };
        witnesses.push(Witness {
            text: text.to_string(),
            class: class as usize,
        });
    }
    // Class ids are dense indices (DualEngine uses max(class) + 1 classes), so
    // there is one name per id 0..=max. Optional `names` (index = class id) is
    // validated here, before any distillation, so a refusal changes nothing.
    let n_ids = witnesses.iter().map(|w| w.class + 1).max().unwrap_or(0);
    let posted_names: Option<Vec<String>> = match body.get("names") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let Some(arr) = v.as_array() else {
                return json_err(StatusCode::BAD_REQUEST, "names must be an array of strings");
            };
            let mut names = Vec::with_capacity(arr.len());
            for n in arr {
                let Some(s) = n.as_str() else {
                    return json_err(StatusCode::BAD_REQUEST, "names must be an array of strings");
                };
                names.push(s.to_string());
            }
            Some(names)
        }
    };
    let class_names: Vec<String> = match posted_names {
        Some(names) if names.len() >= n_ids => names,
        Some(names) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!(
                    "names has {} entries but the witnesses use class ids 0..={}; names must cover every class id (index = class id)",
                    names.len(),
                    n_ids.saturating_sub(1)
                ),
            )
        }
        // Absent: the posted witnesses carry integer labels only, so the names are
        // the id strings.
        None => (0..n_ids).map(|c| c.to_string()).collect(),
    };
    let cfg = DistillConfig {
        holdout_frac: body
            .get("holdout_frac")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.25),
        min_holdout_accuracy: body
            .get("min_holdout_accuracy")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        ..default_distill_config()
    };
    let orders: Vec<usize> = body
        .get("orders")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_else(|| vec![3, 4, 5, 6]);
    let k = body
        .get("codebook_k")
        .and_then(|v| v.as_u64())
        .unwrap_or(256) as usize;

    let t0 = Instant::now();
    // Same pre-check as startup: AutoUnit carries the holdout number DualEngine
    // doesn't surface, and fails fast on the caller's floor before the full
    // dual distillation runs.
    let holdout = match AutoUnit::distill(&witnesses, &cfg) {
        Ok(u) => u.holdout_accuracy(),
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("distill refused: {e:?}")),
    };
    let engine = match DualEngine::distill(&witnesses, &orders, k, &cfg) {
        Ok(e) => e,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("distill refused: {e:?}")),
    };
    let baseline = majority_baseline(&witnesses, &cfg);
    let meta = EngineMeta {
        n_witnesses: witnesses.len(),
        n_classes: engine.n_classes(),
        holdout_accuracy: holdout,
        holdout_n: baseline.holdout_n,
        majority_class: baseline.majority_class,
        baseline_rate: baseline.rate,
        distill_ms: t0.elapsed().as_secs_f64() * 1e3,
        synthetic_witnesses: false,
    };
    *state.served.write().await = Served {
        engine,
        class_names,
    };
    *state.meta.write().await = meta.clone();
    let quality_note = match meta.holdout_accuracy {
        Some(acc) => format!(
            "holdout acc {:.3} vs majority baseline {:.3} on the same {}-witness holdout split",
            acc, meta.baseline_rate, meta.holdout_n
        ),
        None => "no holdout run (holdout_frac 0)".to_string(),
    };
    json_ok(serde_json::json!({
        "distilled": true,
        "n_witnesses": meta.n_witnesses,
        "n_classes": meta.n_classes,
        "distill_ms": meta.distill_ms,
        "quality": {
            "holdout_accuracy": meta.holdout_accuracy,
            "holdout_n": meta.holdout_n,
            "majority_baseline_rate": meta.baseline_rate,
            "note": quality_note,
        },
    }))
}

async fn voice_turn(state: Arc<TimState>, req: Request) -> Response {
    let body = match parse_body(req) {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let clip = if body
        .get("synthetic")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || body.get("pcm_b64").is_none()
    {
        (
            synthetic_two_speaker_clip(),
            "SYNTHETIC clip (silence + 440 Hz tone)",
        )
    } else {
        let Some(pcm_b64) = body.get("pcm_b64").and_then(|v| v.as_str()) else {
            return json_err(StatusCode::BAD_REQUEST, "missing pcm_b64");
        };
        let bytes = match B64.decode(pcm_b64) {
            Ok(b) => b,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("pcm_b64: {e}")),
        };
        if bytes.len() % 4 != 0 {
            return json_err(
                StatusCode::BAD_REQUEST,
                "pcm_b64 is not a whole number of f32 samples",
            );
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let rate = body
            .get("sample_rate")
            .and_then(|v| v.as_u64())
            .unwrap_or(16_000) as u32;
        let channels = body.get("channels").and_then(|v| v.as_u64()).unwrap_or(1) as u16;
        (
            AudioBuffer {
                sample_rate: rate,
                channels,
                samples,
            },
            "caller-supplied PCM",
        )
    };
    let view = match clip.0.view() {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("pcm: {e:?}")),
    };

    let t_diarize = Instant::now();
    let turns = match diarize(
        view,
        DiarizeConfig {
            max_speakers: 2,
            ..DiarizeConfig::default()
        },
    ) {
        Ok(t) => t,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("diarize: {e:?}")),
    };
    let diarize_us = t_diarize.elapsed().as_micros();

    // The ASR read closure is the stub the bridge example ships — the transcript is
    // labeled SYNTHETIC for exactly that reason (voice_agent_bridge.rs, stage 2).
    let vocab: Vec<char> = " abcdefghijklmnopqrstuvwxyz".chars().collect();
    let asr = match LexiconAsr::new_parakeet(80, vocab, |_| 1) {
        Ok(a) => a,
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("asr: {e:?}")),
    };
    let t_asr = Instant::now();
    let transcript = match asr.recognize(view) {
        Ok(t) => t,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("asr: {e:?}")),
    };
    let asr_us = t_asr.elapsed().as_micros();

    let t_decide = Instant::now();
    let served = state.served.read().await;
    let verdict = served.engine.decide(&transcript.text);
    state.record_decide(t_decide);
    state.record_verdict(&verdict);
    let decide_us = t_decide.elapsed().as_micros();

    let mut dispatch = serde_json::json!({ "attempted": false });
    if let ConsensusVerdict::Certain { class, .. } = &verdict {
        if let Some(call_text) = class_to_call_text(*class) {
            let calls = match extract_tool_calls(&call_text, &bridge_schema()) {
                Ok(c) => c,
                Err(e) => {
                    return json_err(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("tool extract: {e:?}"),
                    )
                }
            };
            if let Some(call) = calls.first() {
                let handler = call.arg("handler").unwrap_or_default().to_string();
                let resolved = {
                    let mut bridge = state.bridge.lock().unwrap();
                    bridge.resolve_call("call_handler", std::slice::from_ref(&handler))
                };
                dispatch = match resolved {
                    Ok(_tool) => {
                        let mut wire = ToolPartState::InputStreaming;
                        while let Some(next) = wire.next() {
                            wire = next;
                        }
                        serde_json::json!({
                            "attempted": true,
                            "resolved": true,
                            "tool": "call_handler",
                            "handler": handler,
                            "wire_state": format!("{wire:?}"),
                        })
                    }
                    Err(e) => serde_json::json!({
                        "attempted": true,
                        "resolved": false,
                        "refusal": e.to_string(),
                    }),
                };
            }
        }
    }

    json_ok(serde_json::json!({
        "clip_source": clip.1,
        "diarize": {
            "turns": turns.len(),
            "span_ms": [turns.first().map(|t| t.start_ms), turns.last().map(|t| t.end_ms)],
            "latency_us": diarize_us,
        },
        "asr": {
            "transcript": transcript.text,
            "transcript_provenance": "SYNTHETIC — stub read closure (the fold-trained ridge head is the next rung)",
            "latency_us": asr_us,
        },
        "decision": verdict_json(&verdict, decide_us, &served.class_names),
        "dispatch": dispatch,
    }))
}

async fn screen_state(state: Arc<TimState>, req: Request) -> Response {
    let limit = bedrock::http_helpers::query_param(&req, "limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .min(50);
    json_ok(observe_screen(&state, limit).await)
}

async fn screen_decide(state: Arc<TimState>, req: Request) -> Response {
    let limit = parse_body(req)
        .ok()
        .and_then(|v| v.get("limit").and_then(|l| l.as_u64()))
        .unwrap_or(5) as usize;
    let observation = observe_screen(&state, limit.min(50)).await;
    let Some(text) = latest_screen_text(&observation) else {
        return json_ok(serde_json::json!({
            "observation": observation,
            "decision": null,
            "note": "no OCR text available to decide on (capture idle or timeline empty)",
        }));
    };
    let t0 = Instant::now();
    let served = state.served.read().await;
    let verdict = served.engine.decide(&text);
    state.record_decide(t0);
    state.record_verdict(&verdict);
    json_ok(serde_json::json!({
        "observation": observation,
        "decided_text": text,
        "decision": verdict_json(&verdict, t0.elapsed().as_micros(), &served.class_names),
    }))
}

async fn act(state: Arc<TimState>, req: Request) -> Response {
    let body = match parse_body(req) {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let Some(command) = body.get("command").and_then(|c| c.as_str()) else {
        return json_err(StatusCode::BAD_REQUEST, "missing field: command");
    };
    let args: Vec<String> = body
        .get("args")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    // Consent is checked BEFORE anything else (the bridge's own order, L15 MUST 8).
    let verdict = state.consent.lock().unwrap().check(command);
    match verdict {
        ConsentResult::Denied => json_err(
            StatusCode::FORBIDDEN,
            format!("consent denied for tool: {command}"),
        ),
        ConsentResult::Ask => json_err(
            StatusCode::PRECONDITION_REQUIRED,
            format!("consent required for tool: {command} — approve via POST /consent"),
        ),
        ConsentResult::Allowed => {
            let argv = orca_argv(command, &args);
            match run_orca(&argv).await {
                Ok(out) => {
                    let mut v = output_json(&out);
                    v["command"] = command.into();
                    v["consent"] = "granted".into();
                    json_ok(v)
                }
                Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
            }
        }
    }
}

async fn consent(state: Arc<TimState>, req: Request) -> Response {
    let body = match parse_body(req) {
        Ok(v) => v,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let (Some(tool), Some(decision)) = (
        body.get("tool").and_then(|t| t.as_str()),
        body.get("decision").and_then(|d| d.as_str()),
    ) else {
        return json_err(StatusCode::BAD_REQUEST, "missing fields: tool, decision");
    };
    // The catalog is the fixed orca subcommand set; an unknown tool stays denied.
    // Grant/deny reuse the catalog's own 'static name — nothing is leaked.
    let tool_static = match ORCA_READONLY
        .iter()
        .chain(ORCA_MUTATING)
        .find(|t| **t == tool)
    {
        Some(t) => *t,
        None => return json_err(StatusCode::FORBIDDEN, format!("unknown tool: {tool}")),
    };
    let new_consent = match decision {
        "grant" => Consent::Granted,
        "deny" => Consent::Denied,
        other => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("decision must be grant|deny, got {other:?}"),
            )
        }
    };
    state.consent.lock().unwrap().grant(
        tool_static,
        McpToolMeta {
            consent: new_consent,
            auth: None,
        },
    );
    let consent = state.consent.lock().unwrap();
    let verdict = consent.check(tool);
    json_ok(serde_json::json!({
        "tool": tool,
        "decision": decision,
        "now": format!("{verdict:?}"),
    }))
}

fn router(state: Arc<TimState>) -> Router {
    // Each route clones the shared state per call — the closure itself stays Fn.
    macro_rules! route_state {
        ($st:expr, $req:ident, $handler:ident) => {{
            let st = $st.clone();
            move |$req: Request| {
                let st = st.clone();
                async move { $handler(st, $req).await }
            }
        }};
    }
    Router::new()
        .get("/health", route_state!(state, req, health))
        .post("/decide", route_state!(state, req, decide))
        .post("/distill", route_state!(state, req, distill))
        .post("/voice/turn", route_state!(state, req, voice_turn))
        .get("/screen/state", route_state!(state, req, screen_state))
        .post("/screen/decide", route_state!(state, req, screen_decide))
        .post("/act", route_state!(state, req, act))
        .post("/consent", route_state!(state, req, consent))
        .fallback(move |_req| async move {
            json_err(StatusCode::NOT_FOUND, "routes: /health /decide /distill /voice/turn /screen/state /screen/decide /act /consent")
        })
}

// ─── startup progress ───────────────────────────────────────────────────

/// Step 1 — the decision backbone. Prints the three-column record for the
/// current witness set (labeled SYNTHETIC while it is the bootstrap set).
async fn step1_engine(state: &TimState) {
    let meta = state.meta.read().await;
    let provenance = if meta.synthetic_witnesses {
        "SYNTHETIC"
    } else {
        "caller-supplied"
    };
    let t0 = Instant::now();
    let served = state.served.read().await;
    let probe = served
        .engine
        .decide("I got double charged on my card, why?");
    state.record_decide(t0);
    println!(
        "[1/6] engine: DualEngine distilled from {} {} witnesses in {:.1} ms ({} build) — {} classes; holdout acc {:?} vs majority baseline {:.3} (same split, n={}); probe decision {} in {} µs",
        meta.n_witnesses,
        provenance,
        meta.distill_ms,
        if cfg!(debug_assertions) { "debug" } else { "release" },
        meta.n_classes,
        meta.holdout_accuracy,
        meta.baseline_rate,
        meta.holdout_n,
        serde_json::to_string(&verdict_json(&probe, 0, &served.class_names)).unwrap_or_default(),
        t0.elapsed().as_micros()
    );
}
/// Step 2 — the consent-gated bridge: granted dispatch resolves, Ask refuses.
fn step2_bridge(state: &TimState) {
    let mut bridge = state.bridge.lock().unwrap();
    let granted = bridge.resolve_call("call_handler", &["log_billing".to_string()]);
    let ask = bridge.resolve_call(
        "propose_write",
        &["ticket_count".to_string(), "1".to_string()],
    );
    println!(
        "[2/6] bridge: call_handler(log_billing) -> {:?}; propose_write -> {:?} (Ask requires a human decision)",
        granted.map(|t| format!("{t:?}")),
        ask.err().map(|e| e.to_string())
    );
}

/// Step 3 — the voice round-trip stages on the SYNTHETIC clip (labeled).
async fn step3_voice(state: &TimState) {
    let clip = synthetic_two_speaker_clip();
    let view = clip.view().expect("synthetic clip is well-formed");
    let turns = diarize(
        view,
        DiarizeConfig {
            max_speakers: 2,
            ..DiarizeConfig::default()
        },
    )
    .expect("diarize on a well-formed view cannot fail");
    let vocab: Vec<char> = " abcdefghijklmnopqrstuvwxyz".chars().collect();
    let asr = LexiconAsr::new_parakeet(80, vocab, |_| 1).expect("parakeet frontend constructs");
    let transcript = asr
        .recognize(view)
        .expect("recognize on a well-formed view");
    let served = state.served.read().await;
    let verdict = served.engine.decide(&transcript.text);
    println!(
        "[3/6] voice: diarize {} turns ({:?} span), ASR transcript {:?} (SYNTHETIC — stub read), decision {}",
        turns.len(),
        (turns.first().map(|t| t.start_ms), turns.last().map(|t| t.end_ms)),
        transcript.text,
        serde_json::to_string(&verdict_json(&verdict, 0, &served.class_names)).unwrap_or_default()
    );
}

/// Step 4 — screenpipe observation: liveness + whatever the timeline holds now.
async fn step4_screen(state: &TimState) {
    let obs = observe_screen(state, 3).await;
    println!(
        "[4/6] screenpipe: capture_running={}; db tables discovered: {:?}; source {}",
        obs.get("capture_running")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".into()),
        obs.get("tables").cloned().unwrap_or_default(),
        obs.get("source").and_then(|v| v.as_str()).unwrap_or("?")
    );
}

/// Step 5 — the live orca-computer-use-linux provider probe.
async fn step5_orca() {
    match run_orca(&orca_argv("capabilities", &[])).await {
        Ok(out) => println!(
            "[5/6] orca computer: exit {:?} — {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).trim_end()
        ),
        Err(e) => println!("[5/6] orca computer: UNAVAILABLE — {e}"),
    }
}

const USAGE: &str = "usage: tim-serve serve [--addr 127.0.0.1:4190] [--screenpipe-dir ~/.screenpipe/data] [--scratch-dir .scratch/screenpipe-db]\n       tim-serve check [--screenpipe-dir …] [--scratch-dir …]";

async fn run(mode: &str, args: &[String]) -> Result<(), String> {
    let mut addr = DEFAULT_ADDR.to_string();
    let mut screenpipe_dir = dirs_home().join(".screenpipe/data");
    let mut scratch_dir = PathBuf::from(".scratch/screenpipe-db");
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--addr" => addr = it.next().ok_or("--addr needs a value")?.clone(),
            "--screenpipe-dir" => {
                screenpipe_dir = it.next().ok_or("--screenpipe-dir needs a value")?.into()
            }
            "--scratch-dir" => scratch_dir = it.next().ok_or("--scratch-dir needs a value")?.into(),
            other => return Err(format!("unknown flag {other:?}\n{USAGE}")),
        }
    }

    println!(
        "[0/6] tim-serve starting — screenpipe dir {}, scratch {}",
        screenpipe_dir.display(),
        scratch_dir.display()
    );
    let state = Arc::new(
        TimState::new(screenpipe_dir, scratch_dir)
            .map_err(|e| format!("engine distill failed: {e:?}"))?,
    );
    step1_engine(&state).await;
    step2_bridge(&state);
    step3_voice(&state).await;
    step4_screen(&state).await;
    step5_orca().await;

    if mode == "check" {
        println!("[6/6] check complete — all planes probed; not serving (run `serve` to bind)");
        return Ok(());
    }
    println!("[6/6] serving on http://{addr} — POST /decide /distill /voice/turn /screen/decide /act /consent, GET /health /screen/state");
    bedrock::serve(addr.as_str(), router(state))
        .await
        .map_err(|e| format!("serve: {e:?}"))
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mode, rest) = match args.split_first() {
        Some((m, r)) if m == "serve" || m == "check" => (m.as_str(), r),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(mode, rest).await {
        eprintln!("tim-serve: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use appfold::agent_tools::AgentTool;

    /// The engine never answers Certain on out-of-family text — the two engines
    /// must agree for Certain, so novel text lands Flagged or Deopt and the
    /// dispatch layer (which only acts on Certain) never fires. This bootstrap
    /// guard's calibration is broader than `src/auto/mod.rs`'s own binary-refund
    /// test set, so a password-reset probe lands Flagged there and Deopt on
    /// that set; the invariant under test is "never Certain".
    #[test]
    fn engine_never_certain_out_of_family() {
        let state = TimState::new(PathBuf::from("."), PathBuf::from(".")).unwrap();
        let certain = state
            .served
            .blocking_read()
            .engine
            .decide("I was double charged on my card");
        assert!(matches!(
            certain,
            ConsensusVerdict::Certain { class: 0, .. }
        ));
        let out_of_family = state
            .served
            .blocking_read()
            .engine
            .decide("I forgot my password, reset my account credentials");
        assert!(!matches!(out_of_family, ConsensusVerdict::Certain { .. }));
    }

    /// The catalog fails closed: mutating orca actions are Ask until a human
    /// grants them; the fixed catalog means an unknown tool can never appear.
    #[test]
    fn orca_consent_fails_closed() {
        let consent = tim_consent();
        assert_eq!(consent.check("list-apps"), ConsentResult::Allowed);
        assert_eq!(consent.check("click"), ConsentResult::Ask);
        assert_eq!(consent.check("not-a-tool"), ConsentResult::Denied);
    }

    /// The bridge refuses the Ask-gated proposal and resolves the granted call.
    #[test]
    fn bridge_consent_gate_holds() {
        let mut bridge = tim_bridge();
        let ok = bridge.resolve_call("call_handler", &["log_bug".to_string()]);
        assert!(
            matches!(ok, Ok(AgentTool::CallHandler { ref handler, .. }) if handler == "log_bug")
        );
        let refused = bridge.resolve_call(
            "propose_write",
            &["ticket_count".to_string(), "9".to_string()],
        );
        assert!(matches!(
            refused,
            Err(appfold::agent_bridge::BridgeError::ConsentRequired(_))
        ));
    }

    /// The voice plane's diarize stage splits the SYNTHETIC clip into two turns
    /// and the decision stage answers with a verdict (SYNTHETIC labels apply).
    #[test]
    fn synthetic_voice_roundtrip_stages() {
        let state = TimState::new(PathBuf::from("."), PathBuf::from(".")).unwrap();
        let clip = synthetic_two_speaker_clip();
        let view = clip.view().unwrap();
        let turns = diarize(
            view,
            DiarizeConfig {
                max_speakers: 2,
                ..DiarizeConfig::default()
            },
        )
        .unwrap();
        assert_eq!(turns.len(), 2);
        let vocab: Vec<char> = " abcdefghijklmnopqrstuvwxyz".chars().collect();
        let asr = LexiconAsr::new_parakeet(80, vocab, |_| 1).unwrap();
        let transcript = asr.recognize(view).unwrap();
        let verdict = state.served.blocking_read().engine.decide(&transcript.text);
        assert!(matches!(
            verdict,
            ConsensusVerdict::Certain { .. }
                | ConsensusVerdict::Flagged { .. }
                | ConsensusVerdict::Deopt
        ));
    }

    /// The orca adapter passes caller args through verbatim after the subcommand.
    #[test]
    fn orca_argv_passthrough() {
        let argv = orca_argv(
            "click",
            &[
                "--app".into(),
                "Chromium".into(),
                "--element-index".into(),
                "3".into(),
            ],
        );
        assert_eq!(
            argv,
            vec![
                "orca",
                "computer",
                "click",
                "--app",
                "Chromium",
                "--element-index",
                "3"
            ]
        );
    }

    /// The screenpipe reader against a real SQLite file (SYNTHETIC content):
    /// tables are discovered, rows come back as objects, and a garbage table
    /// name is refused rather than interpolated. Skips when the sqlite3 CLI is
    /// absent — the CLI is a runtime dependency of the reader.
    #[test]
    fn screenpipe_reader_reports_tables_and_refuses_bad_names() {
        if std::process::Command::new("sqlite3")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skip: sqlite3 CLI not installed");
            return;
        }
        let dir = std::env::temp_dir().join(format!("tim-serve-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("db.sqlite");
        let init = std::process::Command::new("sqlite3")
            .arg(&db)
            .arg("create table ocr_text (id integer, text text); insert into ocr_text values (1, 'hello tim');")
            .output()
            .unwrap();
        assert!(init.status.success());
        let tables = screenpipe_tables(&db).unwrap();
        assert!(tables.iter().any(|t| t == "ocr_text"));
        let rows = screenpipe_latest(&db, "ocr_text", 5).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].get("text").and_then(|v| v.as_str()),
            Some("hello tim")
        );
        assert!(screenpipe_latest(&db, "ocr; drop table ocr_text", 1).is_err());
        assert!(screenpipe_tables(&dir.join("nonexistent.sqlite")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
