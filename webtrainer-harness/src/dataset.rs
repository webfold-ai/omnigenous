//! Dataset provenance: the `dataset:` block of a job, the pinned record corpusforge resolved for it (`sources.json`), the checks
//! between the two, and the summary a run record carries. Docs: `docs/DATASETS.md`.
//!
//! The harness does not depend on corpusforge and never touches the network for a dataset. It reads the JSON that
//! `corpusforge resolve ID --revision SHA --out sources.json` wrote (the dataset record, schema 1) and compares it with what the job
//! declares. A pin that cannot be reproduced is refused at `run` and only warned about at `plan`: planning a price is allowed on a
//! draft job, spending money is not. Three levels of finding follow from that: [`Level::Refuse`] (the declaration contradicts the
//! resolved record: refused by both), [`Level::Run`] (not yet reproducible: a warning in `plan`, a refusal in `run`) and
//! [`Level::Warn`] (said, never refused).
//!
//! An environment variable is only ever tested for being set; its value is not read into a record, a message or a log.

use crate::hash::{hex, sha256, sha256_file};
use crate::monitor::epoch_nanos;
use crate::spec::Job;
use crate::term::{obj, only, opt_s, parse_json, s, TermExt, T};
use crate::Res;
use std::path::{Component, Path};
use std::time::{SystemTime, UNIX_EPOCH};

/// How old a record's `retrieved_at` may be before `plan` and `run` say so, when the block gives no `max_age_days`.
pub const DEFAULT_MAX_AGE_DAYS: u32 = 30;

/// The only dataset-record schema this build reads (corpusforge's shared record, schema 1).
pub const SOURCES_SCHEMA: i64 = 1;

fn is_hex(x: &str, len: usize) -> bool {
    x.len() == len && x.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn short(x: &str) -> &str {
    &x[..x.len().min(12)]
}

// ---- the block in the job file --------------------------------------------------------------------------

/// One entry of the block's `files:`: a path, and optionally the sha256 and size the job expects of it.
#[derive(Clone, Debug, PartialEq)]
pub struct FileSpec {
    pub path: String,
    pub sha256: Option<String>,
    pub size: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Origin {
    /// A dataset on a hub: the record id (`hf:owner/name`), the commit that pins it, the files the job reads (all when empty),
    /// where corpusforge's `sources.json` is, and the NAME of the environment variable that holds an access token.
    Hub { id: String, revision: Option<String>, files: Vec<FileSpec>, sources: Option<String>, token_env: Option<String> },
    /// A file with no hub id (enwik8): its path and the sha256 of the whole file.
    Local { file: String, sha256: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    pub origin: Origin,
    pub max_age_days: u32,
}

impl Dataset {
    /// `hf:owner/name`, or `local:PATH`.
    pub fn id(&self) -> String {
        match &self.origin {
            Origin::Hub { id, .. } => id.clone(),
            Origin::Local { file, .. } => format!("local:{file}"),
        }
    }

    /// The pin: the commit of a hub dataset (`None` when the job did not give one), the file's sha256 for a local one.
    pub fn revision(&self) -> Option<&str> {
        match &self.origin {
            Origin::Hub { revision, .. } => revision.as_deref(),
            Origin::Local { sha256, .. } => Some(sha256),
        }
    }
}

fn opt_text(t: &T, k: &str, w: &str) -> Res<Option<String>> {
    match t.get(k) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => match v.as_str() {
            Some(x) if !x.is_empty() => Ok(Some(x.to_string())),
            _ => Err(format!("{w}.{k}: expected a non-empty string")),
        },
    }
}

/// A hash written bare in YAML may read as a number (all digits, or `1e5...`); its source text is the hash, as `heldout.sha256` does it.
fn opt_hash(t: &T, k: &str, w: &str) -> Res<Option<String>> {
    match t.get(k) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => match v.as_str().or_else(|| v.as_num_text()) {
            Some(x) if !x.is_empty() => Ok(Some(x.to_ascii_lowercase())),
            _ => Err(format!("{w}.{k}: expected a non-empty string")),
        },
    }
}

fn file_spec(t: &T, w: &str) -> Res<FileSpec> {
    if let Some(p) = t.as_str() {
        return if p.is_empty() {
            Err(format!("{w}: must not be empty"))
        } else {
            Ok(FileSpec { path: p.to_string(), sha256: None, size: None })
        };
    }
    only(t, &["path", "sha256", "size"], w)?;
    let sha256 = opt_hash(t, "sha256", w)?;
    if sha256.as_deref().is_some_and(|x| !is_hex(x, 64)) {
        return Err(format!("{w}.sha256: expected 64 hex digits"));
    }
    let size = match t.get("size") {
        None | Some(T::Nb) => None,
        Some(v) => Some(v.as_num_text().and_then(|x| x.parse::<u64>().ok()).ok_or(format!("{w}.size: expected a whole number of bytes"))?),
    };
    Ok(FileSpec { path: opt_text(t, "path", w)?.ok_or(format!("{w}: missing required key 'path'"))?, sha256, size })
}

/// Parses a `dataset:` block (job level or arm level). Strict: an unknown key is an error, and so is a `revision` that is not a
/// 40-hex commit sha (a branch or a tag is not a pin). A missing `revision` is accepted here and judged by [`verify`].
pub fn parse_block(t: &T, w: &str) -> Res<Dataset> {
    only(t, &["ref", "revision", "files", "sources", "token_env", "max_age_days", "local"], w)?;
    let max_age_days = match t.get("max_age_days") {
        None => DEFAULT_MAX_AGE_DAYS,
        Some(v) => {
            v.as_num_text().and_then(|x| x.parse::<u32>().ok()).ok_or(format!("{w}.max_age_days: expected a whole number of days"))?
        }
    };
    if let Some(l) = t.get("local") {
        if let Some(k) = ["ref", "revision", "files", "sources", "token_env"].into_iter().find(|k| t.get(k).is_some()) {
            return Err(format!("{w}: 'local' (a file with no hub id) contradicts '{k}'"));
        }
        let lw = format!("{w}.local");
        only(l, &["file", "sha256"], &lw)?;
        let file = opt_text(l, "file", &lw)?.ok_or(format!("{lw}: missing required key 'file'"))?;
        let sha = opt_hash(l, "sha256", &lw)?.unwrap_or_default();
        if !is_hex(&sha, 64) {
            return Err(format!("{lw}.sha256: expected 64 hex digits (the sha256 of the whole file)"));
        }
        return Ok(Dataset { origin: Origin::Local { file, sha256: sha }, max_age_days });
    }
    let id = opt_text(t, "ref", w)?.ok_or(format!("{w}: missing required key 'ref' (or 'local')"))?;
    match id.split_once(':') {
        Some((p, r)) if !p.is_empty() && !r.is_empty() && !id.chars().any(|c| c.is_whitespace() || c.is_control()) => {}
        _ => return Err(format!("{w}.ref: '{id}' is not a record id such as hf:owner/name")),
    }
    let revision = opt_text(t, "revision", w)?.map(|r| r.to_ascii_lowercase());
    if let Some(r) = revision.as_deref().filter(|r| !is_hex(r, 40)) {
        return Err(format!("{w}.revision: '{r}' is not a 40-hex commit sha (a branch or tag is not a pin)"));
    }
    let mut files: Vec<FileSpec> = vec![];
    if let Some(l) = t.get("files") {
        for (n, e) in l.as_arr().filter(|a| !a.is_empty()).ok_or(format!("{w}.files: expected a non-empty list"))?.iter().enumerate() {
            let f = file_spec(e, &format!("{w}.files[{n}]"))?;
            if files.iter().any(|p| p.path == f.path) {
                return Err(format!("{w}.files: '{}' is listed twice", f.path));
            }
            files.push(f);
        }
    }
    let token_env = opt_text(t, "token_env", w)?;
    if token_env.as_deref().is_some_and(|n| !n.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')) {
        return Err(format!("{w}.token_env: expected the NAME of an environment variable, not its value"));
    }
    Ok(Dataset { origin: Origin::Hub { id, revision, files, sources: opt_text(t, "sources", w)?, token_env }, max_age_days })
}

// ---- the resolved record (corpusforge's sources.json) ---------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct SourceFile {
    pub path: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
}

/// `access.gated` of the record: `false`, `true`, `"auto"`, `"manual"` or `null` (unknown).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gated {
    Open,
    Yes,
    Auto,
    Manual,
    Unknown,
}

impl Gated {
    pub fn label(self) -> &'static str {
        match self {
            Gated::Open => "false",
            Gated::Yes => "true",
            Gated::Auto => "auto",
            Gated::Manual => "manual",
            Gated::Unknown => "unknown",
        }
    }
}

/// The fields of a schema-1 record this crate reads. The record has more (title, description, tags, downloads, provenance ...);
/// they are not needed here and are left alone, so a newer corpusforge adding a key does not break the harness.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub id: String,
    pub kind: String,
    pub source: String,
    pub title: String,
    pub url: String,
    pub licence_raw: String,
    pub licence_spdx: Option<String>,
    pub licence_class: String,
    pub gated: Gated,
    pub auth_required: Option<bool>,
    pub terms_acceptance: bool,
    pub revision: Option<String>,
    pub size_bytes: Option<u64>,
    pub files: Vec<SourceFile>,
    pub retrieved_at: Option<String>,
}

fn present<'a>(t: &'a T, k: &str) -> Option<&'a T> {
    t.get(k).filter(|v| **v != T::Nb)
}

fn whole(t: &T, k: &str, w: &str) -> Res<Option<u64>> {
    match present(t, k) {
        None => Ok(None),
        Some(v) => {
            v.as_num_text().and_then(|x| x.parse::<u64>().ok()).map(Some).ok_or(format!("{w}: '{k}' must be a whole number or null"))
        }
    }
}

fn record(t: &T, w: &str) -> Res<Resolved> {
    if t.get("schema").and_then(|v| v.as_i64()) != Some(SOURCES_SCHEMA) {
        return Err(format!("{w}: 'schema' must be {SOURCES_SCHEMA} (the dataset record this build reads)"));
    }
    let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("{w}: missing string '{k}'"));
    let lic = t.get("licence").ok_or(format!("{w}: missing 'licence'"))?;
    let acc = t.get("access").ok_or(format!("{w}: missing 'access'"))?;
    let gated = match acc.get("gated") {
        None | Some(T::Nb) => Gated::Unknown,
        Some(v) => match (v.as_bool(), v.as_str()) {
            (Some(false), _) => Gated::Open,
            (Some(true), _) => Gated::Yes,
            (_, Some("auto")) => Gated::Auto,
            (_, Some("manual")) => Gated::Manual,
            _ => return Err(format!("{w}: access.gated must be true, false, \"auto\", \"manual\" or null")),
        },
    };
    let mut files = vec![];
    if let Some(l) = present(t, "files") {
        for (n, f) in l.as_arr().ok_or(format!("{w}: 'files' must be a list"))?.iter().enumerate() {
            let fw = format!("{w}.files[{n}]");
            let sha256 = match present(f, "sha256") {
                None => None,
                Some(v) => Some(
                    v.as_str()
                        .filter(|x| is_hex(x, 64))
                        .ok_or(format!("{fw}: sha256 must be 64 lowercase hex digits or null"))?
                        .to_string(),
                ),
            };
            files.push(SourceFile {
                path: f.get("path").and_then(|v| v.as_str()).ok_or(format!("{fw}: missing string 'path'"))?.to_string(),
                size: whole(f, "size", &fw)?,
                sha256,
            });
        }
    }
    Ok(Resolved {
        id: st("id")?,
        kind: st("kind")?,
        source: st("source")?,
        title: t.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        url: t.get("url").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        licence_raw: lic.get("raw").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        licence_spdx: lic.get("spdx").and_then(|v| v.as_str()).map(str::to_string),
        licence_class: lic.get("class").and_then(|v| v.as_str()).ok_or(format!("{w}: missing string licence.class"))?.to_string(),
        gated,
        auth_required: acc.get("auth_required").and_then(|v| v.as_bool()),
        terms_acceptance: acc
            .get("terms_acceptance")
            .is_some_and(|v| v.as_bool() == Some(true) || v.as_str().is_some_and(|x| !x.is_empty())),
        revision: present(t, "revision")
            .map(|v| v.as_str().map(str::to_string).ok_or(format!("{w}: 'revision' must be a string or null")))
            .transpose()?,
        size_bytes: whole(t, "size_bytes", w)?,
        files,
        retrieved_at: t.get("retrieved_at").and_then(|v| v.as_str()).map(str::to_string),
    })
}

/// The records of a `sources.json`: one record object, `{"records": [...]}` (as `resolve` may write several), or a bare list.
pub fn parse_sources(text: &str) -> Res<Vec<Resolved>> {
    let t = parse_json(text).map_err(|e| format!("sources: {e}"))?;
    let items: Vec<&T> = match (t.as_arr(), t.get("records")) {
        (Some(a), _) => a.iter().collect(),
        (None, Some(r)) => r.as_arr().ok_or("sources: 'records' must be a list")?.iter().collect(),
        (None, None) => vec![&t],
    };
    if items.is_empty() {
        return Err("sources: no records".into());
    }
    items.iter().enumerate().map(|(n, r)| record(r, &format!("sources record {n}"))).collect()
}

/// The sha256 over the files' `path TAB size TAB sha256` lines in path order (`-` for an unknown size or hash): one digest that
/// names which bytes the run was entitled to read.
pub fn files_digest(files: &[SourceFile]) -> String {
    let mut v: Vec<&SourceFile> = files.iter().collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    let mut text = String::from("webtrain-dataset-files:v1\n");
    for f in v {
        text.push_str(&format!(
            "{}\t{}\t{}\n",
            f.path,
            f.size.map_or("-".to_string(), |n| n.to_string()),
            f.sha256.as_deref().unwrap_or("-")
        ));
    }
    hex(&sha256(text.as_bytes()))
}

// ---- what a run record carries --------------------------------------------------------------------------

/// The dataset a run was entitled to read, as it is sealed into the run record. Only built for a pinned dataset: a run on an
/// unpinned ref is refused before any record exists.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetProv {
    pub id: String,
    pub revision: String,
    pub source: Option<String>,
    /// `(raw, class)` of the record's licence.
    pub licence: Option<(String, String)>,
    /// `gated=false auth_required=false`, from the record.
    pub access: Option<String>,
    pub files_sha256: Option<String>,
    pub sources_sha256: Option<String>,
    pub retrieved_at: Option<String>,
}

const PROV_KEYS: [&str; 8] = ["ref", "revision", "source", "licence", "access", "files_sha256", "sources_sha256", "retrieved_at"];

impl DatasetProv {
    pub fn to_term(&self) -> T {
        let licence = self.licence.as_ref().map_or(T::Nb, |(raw, class)| obj().with("raw", s(raw)).with("class", s(class)));
        obj()
            .with("ref", s(&self.id))
            .with("revision", s(&self.revision))
            .with("source", opt_s(self.source.as_deref()))
            .with("licence", licence)
            .with("access", opt_s(self.access.as_deref()))
            .with("files_sha256", opt_s(self.files_sha256.as_deref()))
            .with("sources_sha256", opt_s(self.sources_sha256.as_deref()))
            .with("retrieved_at", opt_s(self.retrieved_at.as_deref()))
    }

    pub fn from_term(t: &T) -> Res<DatasetProv> {
        only(t, &PROV_KEYS, "record dataset")?;
        let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let need = |k: &str| st(k).ok_or(format!("record dataset: missing string '{k}'"));
        let licence = match present(t, "licence") {
            None => None,
            Some(l) => Some((
                l.get("raw").and_then(|v| v.as_str()).ok_or("record dataset: licence.raw missing")?.to_string(),
                l.get("class").and_then(|v| v.as_str()).ok_or("record dataset: licence.class missing")?.to_string(),
            )),
        };
        Ok(DatasetProv {
            id: need("ref")?,
            revision: need("revision")?,
            source: st("source"),
            licence,
            access: st("access"),
            files_sha256: st("files_sha256"),
            sources_sha256: st("sources_sha256"),
            retrieved_at: st("retrieved_at"),
        })
    }

    /// `ref@revision`, the key two records are compared on.
    pub fn key(&self) -> String {
        format!("{}@{}", self.id, self.revision)
    }
}

// ---- checking the block against the record --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// The declaration contradicts the resolved record. Refused by `plan` and `run`.
    Refuse,
    /// Not yet reproducible (no pin, a gated dataset whose token is not set here). A warning in `plan`, a refusal in `run`.
    Run,
    /// Said and never refused (a stale record, a non-open licence, an unhashed file).
    Warn,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub level: Level,
    pub msg: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub findings: Vec<Finding>,
    pub prov: Option<DatasetProv>,
}

impl Check {
    fn add(&mut self, level: Level, msg: impl Into<String>) {
        self.findings.push(Finding { level, msg: msg.into() });
    }

    /// What stops the job: `Refuse` findings, plus `Run` findings when it is being run.
    pub fn refusals(&self, running: bool) -> Vec<&str> {
        self.findings.iter().filter(|f| f.level == Level::Refuse || (running && f.level == Level::Run)).map(|f| f.msg.as_str()).collect()
    }

    pub fn warnings(&self, running: bool) -> Vec<&str> {
        self.findings.iter().filter(|f| f.level == Level::Warn || (!running && f.level == Level::Run)).map(|f| f.msg.as_str()).collect()
    }
}

/// Checks a block against the text of its `sources.json` (when it has one). Pure: `token_set` answers whether a variable of that
/// name is set, `now_s` is Unix seconds, so every rule is testable without the machine.
pub fn verify(ds: &Dataset, sources: Option<&str>, token_set: &dyn Fn(&str) -> bool, now_s: i64) -> Check {
    let mut c = Check { findings: vec![], prov: None };
    let (id, revision, files, token_env) = match &ds.origin {
        Origin::Local { file, sha256 } => {
            c.prov = Some(DatasetProv {
                id: format!("local:{file}"),
                revision: sha256.clone(),
                source: Some("local".into()),
                licence: None,
                access: None,
                files_sha256: None,
                sources_sha256: None,
                retrieved_at: None,
            });
            return c;
        }
        Origin::Hub { id, revision, files, token_env, .. } => (id, revision, files, token_env),
    };
    if revision.is_none() {
        c.add(
            Level::Run,
            format!("{id}: no 'revision' pin; a run must be reproducible, so `run` refuses it (corpusforge resolve {id} --revision SHA --out sources.json, then pin the sha)"),
        );
    }
    let pinned_files: Vec<SourceFile> = files
        .iter()
        .filter(|f| f.sha256.is_some() || f.size.is_some())
        .map(|f| SourceFile { path: f.path.clone(), size: f.size, sha256: f.sha256.clone() })
        .collect();
    let mut prov = revision.as_ref().map(|r| DatasetProv {
        id: id.clone(),
        revision: r.clone(),
        source: None,
        licence: None,
        access: None,
        files_sha256: (!pinned_files.is_empty()).then(|| files_digest(&pinned_files)),
        sources_sha256: None,
        retrieved_at: None,
    });
    if let Some(text) = sources {
        let sha = hex(&sha256(text.as_bytes()));
        match parse_sources(text) {
            Err(e) => c.add(Level::Refuse, e),
            Ok(records) => match records.iter().find(|r| r.id == *id) {
                None => {
                    let have: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
                    c.add(Level::Refuse, format!("sources.json holds no record for {id} (it has: {})", have.join(", ")));
                }
                Some(r) => {
                    check_record(&mut c, ds, r, token_env.as_deref(), token_set, now_s);
                    if let Some(p) = prov.as_mut() {
                        let chosen: Vec<SourceFile> = if files.is_empty() {
                            r.files.clone()
                        } else {
                            r.files.iter().filter(|f| files.iter().any(|w| w.path == f.path)).cloned().collect()
                        };
                        p.source = Some(r.source.clone());
                        p.licence = Some((r.licence_raw.clone(), r.licence_class.clone()));
                        p.access = Some(format!(
                            "gated={}{}",
                            r.gated.label(),
                            r.auth_required.map_or(String::new(), |a| format!(" auth_required={a}"))
                        ));
                        p.files_sha256 = (!chosen.is_empty()).then(|| files_digest(&chosen));
                        p.sources_sha256 = Some(sha);
                        p.retrieved_at = r.retrieved_at.clone();
                    }
                }
            },
        }
    }
    c.prov = prov;
    c
}

fn check_record(c: &mut Check, ds: &Dataset, r: &Resolved, token_env: Option<&str>, token_set: &dyn Fn(&str) -> bool, now_s: i64) {
    let Origin::Hub { id, revision, files, .. } = &ds.origin else { return };
    if r.kind != "dataset" {
        c.add(Level::Refuse, format!("{id}: the resolved record is a {}, not a dataset", r.kind));
    }
    match (revision, &r.revision) {
        (_, None) => {
            c.add(Level::Refuse, format!("{id}: the resolved record carries no revision (it was resolved unpinned), so it proves no pin"))
        }
        (Some(want), Some(got)) if want != got => {
            c.add(Level::Refuse, format!("{id}: revision mismatch: the job pins {want}, sources.json resolved {got}"))
        }
        (None, Some(got)) => c.add(Level::Warn, format!("{id}: sources.json resolved {got}; put it in the block's 'revision' to pin it")),
        _ => {}
    }
    for f in files {
        let Some(have) = r.files.iter().find(|x| x.path == f.path) else {
            c.add(Level::Refuse, format!("{id}: listed file '{}' is not in the resolved record", f.path));
            continue;
        };
        if let Some(want) = &f.sha256 {
            match &have.sha256 {
                None => c.add(
                    Level::Refuse,
                    format!("{id}: '{}' has a sha256 in the job but none in the record, so the pin cannot be verified", f.path),
                ),
                Some(got) if got != want => {
                    c.add(Level::Refuse, format!("{id}: sha256 mismatch for '{}': the job says {want}, the record says {got}", f.path))
                }
                _ => {}
            }
        }
        if let (Some(want), Some(got)) = (f.size, have.size) {
            if want != got {
                c.add(Level::Refuse, format!("{id}: size mismatch for '{}': the job says {want} bytes, the record says {got}", f.path));
            }
        }
        if have.sha256.is_none() {
            c.add(Level::Warn, format!("{id}: the record has no sha256 for '{}'; `datasets verify` cannot check it locally", f.path));
        }
    }
    if files.is_empty() {
        let unhashed = r.files.iter().filter(|f| f.sha256.is_none()).count();
        if unhashed > 0 {
            c.add(Level::Warn, format!("{id}: {unhashed} of {} recorded files carry no sha256", r.files.len()));
        }
    }
    if r.gated != Gated::Open || r.auth_required == Some(true) {
        match token_env {
            _ if r.gated == Gated::Unknown && r.auth_required != Some(true) => {
                c.add(Level::Warn, format!("{id}: the record does not say whether the dataset is gated"))
            }
            None => c.add(
                Level::Refuse,
                format!("{id}: access is gated={} auth_required={} but the block declares no 'token_env' (the NAME of the variable that holds a token)", r.gated.label(), r.auth_required.map_or("unknown".into(), |a| a.to_string())),
            ),
            Some(n) if !token_set(n) => c.add(Level::Run, format!("{id}: access is gated={} and the variable {n} is not set here", r.gated.label())),
            Some(_) => {}
        }
    }
    if r.terms_acceptance {
        c.add(Level::Warn, format!("{id}: the hub asks for terms acceptance before download"));
    }
    if r.licence_class != "open" {
        c.add(
            Level::Warn,
            format!(
                "{id}: licence class is {} ({})",
                r.licence_class,
                if r.licence_raw.is_empty() { "no licence text" } else { &r.licence_raw }
            ),
        );
    }
    match r.retrieved_at.as_deref().map(|t| (t, epoch_nanos(t))) {
        None => c.add(Level::Warn, format!("{id}: the record has no retrieved_at; its age is unknown")),
        Some((t, None)) => c.add(Level::Warn, format!("{id}: retrieved_at '{t}' is not RFC 3339 UTC; its age is not checked")),
        Some((t, Some(ns))) => {
            let days = (i128::from(now_s) - ns / 1_000_000_000).div_euclid(86_400);
            if days > i128::from(ds.max_age_days) {
                c.add(
                    Level::Warn,
                    format!(
                        "{id}: the record was retrieved {t}, {days} days ago (limit {} days); re-run corpusforge resolve",
                        ds.max_age_days
                    ),
                );
            }
        }
    }
}

pub fn now_s() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

/// A variable counts as a declared token when it is set and not empty. Only that is learned; the value is dropped at once.
pub fn env_token_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

/// [`verify`] against the real machine: reads the `sources` file named by the block (an unreadable one is a refusal), the clock and
/// the environment, and, when `hash_local`, the local file of a `local:` block (a file that is not here is only noted, as the
/// held-out contract does: an arm on a remote host reads it there).
pub fn prepare(ds: &Dataset, hash_local: bool) -> Check {
    let text = match &ds.origin {
        Origin::Hub { sources: Some(p), .. } => match std::fs::read_to_string(p) {
            Ok(t) => Some(t),
            Err(e) => {
                let mut c = verify(ds, None, &env_token_set, now_s());
                c.add(Level::Refuse, format!("{}: sources file {p} is unreadable: {e}", ds.id()));
                return c;
            }
        },
        _ => None,
    };
    let mut c = verify(ds, text.as_deref(), &env_token_set, now_s());
    if let (Origin::Local { file, sha256 }, true) = (&ds.origin, hash_local) {
        match sha256_file(Path::new(file)) {
            Ok((got, _)) if got != *sha256 => c.add(Level::Refuse, format!("local:{file}: sha256 is {got}, the job says {sha256}")),
            Ok(_) => {}
            Err(_) => {
                c.add(Level::Warn, format!("local:{file} is not readable here; its sha256 is recorded but not checked on this machine"))
            }
        }
    }
    c
}

/// The result of checking every dataset a job declares.
pub struct JobCheck {
    /// Printable lines, empty when the job declares no dataset.
    pub lines: Vec<String>,
    pub refused: bool,
    /// `(arm, provenance)` for the arms whose dataset is pinned; the run record of that arm carries it.
    pub provs: Vec<(String, DatasetProv)>,
}

/// Checks the dataset of each arm (its own block, else the job's). Arms that share a block share one check.
pub fn check_job(job: &Job, running: bool) -> JobCheck {
    let mut seen: Vec<(Dataset, Check, Vec<String>)> = vec![];
    for a in &job.arms {
        let Some(ds) = job.dataset_for(a) else { continue };
        match seen.iter_mut().find(|(d, _, _)| d == ds) {
            Some((_, _, arms)) => arms.push(a.name.clone()),
            None => seen.push((ds.clone(), prepare(ds, running), vec![a.name.clone()])),
        }
    }
    let (mut lines, mut refused, mut provs) = (vec![], false, vec![]);
    for (ds, c, arms) in &seen {
        let pin = ds.revision().map_or("UNPINNED".to_string(), |r| short(r).to_string());
        lines.push(format!("dataset {}@{pin} for arm(s) {}", ds.id(), arms.join(", ")));
        for m in c.refusals(running) {
            refused = true;
            lines.push(format!("  REFUSED: {m}"));
        }
        for m in c.warnings(running) {
            lines.push(format!("  WARNING: {m}"));
        }
        if let (Origin::Hub { sources: None, .. }, Some(_)) = (&ds.origin, ds.revision()) {
            lines.push("  note: no sources file; the pin is declared, not checked against a resolved record".to_string());
        }
        if let Some(p) = &c.prov {
            provs.extend(arms.iter().map(|a| (a.clone(), p.clone())));
        }
    }
    JobCheck { lines, refused, provs }
}

// ---- datasets show | verify -----------------------------------------------------------------------------

fn read(path: &str) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn age_text(r: &Resolved, now: i64) -> String {
    match r.retrieved_at.as_deref().map(|t| (t, epoch_nanos(t))) {
        Some((t, Some(ns))) => format!("{t} ({} days ago)", (i128::from(now) - ns / 1_000_000_000).div_euclid(86_400)),
        Some((t, None)) => format!("{t} (not RFC 3339 UTC)"),
        None => "unknown".to_string(),
    }
}

/// The human summary of a `sources.json`.
pub fn render_show(path: &str, text: &str, records: &[Resolved], now: i64) -> String {
    let mut out = format!("sources: {path}   sha256 {}\n", hex(&sha256(text.as_bytes())));
    for r in records {
        let hashed = r.files.iter().filter(|f| f.sha256.is_some()).count();
        out.push_str(&format!("{}   [{} on {}]   {}\n", r.id, r.kind, r.source, r.title));
        out.push_str(&format!("  revision   {}\n", r.revision.as_deref().unwrap_or("none (unpinned)")));
        out.push_str(&format!(
            "  licence    {} -> {} ({})\n",
            if r.licence_raw.is_empty() { "-" } else { &r.licence_raw },
            r.licence_spdx.as_deref().unwrap_or("no spdx id"),
            r.licence_class
        ));
        out.push_str(&format!(
            "  access     gated={} auth_required={} terms_acceptance={}\n",
            r.gated.label(),
            r.auth_required.map_or("unknown".to_string(), |a| a.to_string()),
            r.terms_acceptance
        ));
        out.push_str(&format!(
            "  size       {} bytes in {} files ({hashed} with a sha256)\n",
            r.size_bytes.map_or("unknown".to_string(), |n| n.to_string()),
            r.files.len()
        ));
        out.push_str(&format!("  retrieved  {}\n", age_text(r, now)));
        if !r.url.is_empty() {
            out.push_str(&format!("  url        {}\n", r.url));
        }
        if let Some(rev) = r.revision.as_deref() {
            out.push_str(&format!(
                "  candidate lineage.dataset: {{\"ref\":\"{}\",\"revision\":\"{rev}\",\"sources_sha256\":\"{}\"}}\n",
                r.id,
                hex(&sha256(text.as_bytes()))
            ));
        }
    }
    out
}

/// A recorded path is joined under the data directory only when it is relative and has no `..`: a record never reaches outside it.
fn inside(p: &str) -> bool {
    Path::new(p).components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) && !p.is_empty()
}

/// Re-hashes the files of every record under `dir`. `(report, ok)`: ok is false when any file is missing, mismatched or has an
/// unsafe path; a file with no recorded sha256 is reported as unverifiable and does not fail the run.
pub fn verify_dir(records: &[Resolved], dir: &Path) -> (String, bool) {
    let (mut out, mut ok) = (String::new(), true);
    for r in records {
        out.push_str(&format!("{}@{}\n", r.id, r.revision.as_deref().unwrap_or("unpinned")));
        let (mut good, mut bad, mut unverifiable) = (0, 0, 0);
        for f in &r.files {
            if !inside(&f.path) {
                out.push_str(&format!("  REFUSED     {}: not a relative path inside the data directory\n", f.path));
                bad += 1;
                continue;
            }
            let Some(want) = &f.sha256 else {
                out.push_str(&format!("  unverifiable {}: the record has no sha256\n", f.path));
                unverifiable += 1;
                continue;
            };
            match sha256_file(&dir.join(&f.path)) {
                Err(_) => {
                    out.push_str(&format!("  MISSING     {}\n", f.path));
                    bad += 1;
                }
                Ok((got, _)) if got != *want => {
                    out.push_str(&format!("  MISMATCH    {}: sha256 is {got}, the record says {want}\n", f.path));
                    bad += 1;
                }
                Ok((_, n)) if f.size.is_some_and(|w| w != n) => {
                    out.push_str(&format!("  MISMATCH    {}: {n} bytes, the record says {}\n", f.path, f.size.unwrap_or(0)));
                    bad += 1;
                }
                Ok(_) => {
                    out.push_str(&format!("  ok          {}\n", f.path));
                    good += 1;
                }
            }
        }
        out.push_str(&format!("  {good} ok, {bad} wrong or missing, {unverifiable} unverifiable of {} files\n", r.files.len()));
        ok &= bad == 0;
    }
    (out, ok)
}

/// `datasets show SOURCES` and `datasets verify SOURCES --data-dir DIR`. Exit 0 ok, 2 a file is missing or wrong, 1 refused input.
pub fn run(sub: &str, pos: &[String], flag: &dyn Fn(&str) -> Option<String>) -> Res<i32> {
    let path = pos.first().ok_or("datasets: a sources.json path is required")?;
    let text = read(path)?;
    let records = parse_sources(&text).map_err(|e| format!("{path}: {e}"))?;
    match sub {
        "show" => {
            print!("{}", render_show(path, &text, &records, now_s()));
            Ok(0)
        }
        "verify" => {
            let dir = flag("data-dir").ok_or("datasets verify: --data-dir is required")?;
            let (report, ok) = verify_dir(&records, Path::new(&dir));
            print!("{report}");
            Ok(if ok { 0 } else { 2 })
        }
        other => Err(format!("datasets: unknown subcommand '{other}' (show, verify)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::parse_yaml_text;

    pub const CLIMBMIX: &str = include_str!("../tests/fixtures/sources-climbmix.json");
    const REV: &str = "15905979e830dc1a9dc91ce2587a9c2b8fa62424";
    /// 2026-10-29T12:00:00Z, one day after the fixture was written.
    const NOW: i64 = 1_793_275_200;

    fn block(src: &str) -> Dataset {
        parse_block(&parse_yaml_text(src).unwrap(), "dataset").unwrap()
    }

    fn block_err(src: &str) -> String {
        parse_block(&parse_yaml_text(src).unwrap(), "dataset").unwrap_err()
    }

    fn pinned() -> Dataset {
        block(&format!("ref: hf:gvlassis/ClimbMix\nrevision: {REV}\nsources: s.json\n"))
    }

    fn no_token(_: &str) -> bool {
        false
    }

    fn msgs(c: &Check, l: Level) -> Vec<&str> {
        c.findings.iter().filter(|f| f.level == l).map(|f| f.msg.as_str()).collect()
    }

    #[test]
    fn the_block_is_strict() {
        let d = pinned();
        assert_eq!((d.id().as_str(), d.revision(), d.max_age_days), ("hf:gvlassis/ClimbMix", Some(REV), 30));
        assert!(block_err("ref: hf:a/b\nbogus: 1\n").contains("unknown key 'bogus'"));
        assert!(block_err("revision: abc\n").contains("missing required key 'ref'"));
        assert!(block_err("ref: ClimbMix\n").contains("not a record id"));
        assert!(block_err("ref: hf:a/b\nrevision: main\n").contains("not a 40-hex commit sha"));
        assert!(block_err(&format!("ref: hf:a/b\nrevision: {}\n", &REV[..39])).contains("40-hex"));
        assert!(block_err("ref: hf:a/b\ntoken_env: $HF_TOKEN\n").contains("NAME of an environment variable"));
        assert!(block_err("ref: hf:a/b\nfiles: []\n").contains("non-empty list"));
        assert!(block_err("ref: hf:a/b\nfiles: [x, x]\n").contains("listed twice"));
        assert!(block_err("ref: hf:a/b\nfiles: [{path: x, sha: 1}]\n").contains("unknown key 'sha'"));
        assert!(block_err("ref: hf:a/b\nfiles: [{path: x, sha256: nothex}]\n").contains("64 hex digits"));
        assert!(block_err("ref: hf:a/b\nmax_age_days: soon\n").contains("whole number of days"));
        // Without a revision the block still parses: plan warns, run refuses (see verify).
        assert_eq!(block("ref: hf:a/b\n").revision(), None);
        let two = block(&format!(
            "ref: hf:a/b\nrevision: {}\nfiles: [a.parquet, {{path: b.parquet, sha256: {}, size: 5}}]\nmax_age_days: 7\n",
            REV.to_ascii_uppercase(),
            "ab".repeat(32)
        ));
        assert_eq!((two.revision(), two.max_age_days), (Some(REV), 7), "a pin is lowercased");
    }

    #[test]
    fn a_local_block_carries_the_file_hash_and_excludes_hub_keys() {
        let sha = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8";
        let d = block(&format!("local: {{file: data/enwik8, sha256: \"{sha}\"}}\n"));
        assert_eq!((d.id().as_str(), d.revision()), ("local:data/enwik8", Some(sha)));
        assert!(block_err(&format!("local: {{file: f, sha256: \"{sha}\"}}\nref: hf:a/b\n")).contains("contradicts 'ref'"));
        assert!(block_err("local: {file: f, sha256: abc}\n").contains("64 hex digits"));
        assert!(block_err(&format!("local: {{file: f, sha256: \"{sha}\", x: 1}}\n")).contains("unknown key 'x'"));
        let c = verify(&d, None, &no_token, NOW);
        assert!(c.findings.is_empty());
        assert_eq!(c.prov.unwrap().key(), format!("local:data/enwik8@{sha}"));
    }

    #[test]
    fn the_fixture_is_a_schema_1_record_and_parses() {
        let r = &parse_sources(CLIMBMIX).unwrap()[0];
        assert_eq!((r.id.as_str(), r.kind.as_str(), r.source.as_str()), ("hf:gvlassis/ClimbMix", "dataset", "huggingface"));
        assert_eq!((r.revision.as_deref(), r.gated, r.licence_class.as_str()), (Some(REV), Gated::Open, "open"));
        assert_eq!(r.files.len(), 3);
        assert!(r.files.iter().any(|f| f.sha256.is_none()), "an unhashed file is part of the fixture");
        assert!(parse_sources(&CLIMBMIX.replace("\"schema\": 1", "\"schema\": 2")).unwrap_err().contains("'schema' must be 1"));
        assert!(parse_sources("[]").unwrap_err().contains("no records"));
        assert!(parse_sources("{}").is_err());
        let wrapped = format!("{{\"records\": [{CLIMBMIX}]}}");
        assert_eq!(parse_sources(&wrapped).unwrap().len(), 1);
        assert_eq!(parse_sources(&format!("[{CLIMBMIX}]")).unwrap().len(), 1);
    }

    #[test]
    fn a_matching_pin_verifies_and_builds_the_provenance() {
        let c = verify(&pinned(), Some(CLIMBMIX), &no_token, NOW);
        assert!(c.refusals(true).is_empty(), "{:?}", c.findings);
        let p = c.prov.unwrap();
        assert_eq!((p.id.as_str(), p.revision.as_str(), p.source.as_deref()), ("hf:gvlassis/ClimbMix", REV, Some("huggingface")));
        assert_eq!(p.licence, Some(("odc-by".to_string(), "open".to_string())));
        assert_eq!(p.access.as_deref(), Some("gated=false auth_required=false"));
        assert_eq!(p.sources_sha256, Some(hex(&sha256(CLIMBMIX.as_bytes()))));
        assert_eq!(p.retrieved_at.as_deref(), Some("2026-10-28T12:00:00.000000Z"));
        let r = &parse_sources(CLIMBMIX).unwrap()[0];
        assert_eq!(p.files_sha256, Some(files_digest(&r.files)));
        // The digest depends on every path, size and hash, and not on their order.
        let mut shuffled = r.files.clone();
        shuffled.reverse();
        assert_eq!(files_digest(&shuffled), files_digest(&r.files));
        shuffled[0].size = Some(1);
        assert_ne!(files_digest(&shuffled), files_digest(&r.files));
        assert_eq!(DatasetProv::from_term(&p.to_term()).unwrap(), p);
    }

    #[test]
    fn an_unpinned_ref_is_a_warning_in_plan_and_a_refusal_in_run() {
        let c = verify(&block("ref: hf:gvlassis/ClimbMix\n"), None, &no_token, NOW);
        assert!(c.prov.is_none(), "no pin, no provenance");
        assert!(c.refusals(false).is_empty() && c.warnings(false)[0].contains("no 'revision' pin"));
        assert!(c.refusals(true)[0].contains("`run` refuses it") && c.warnings(true).is_empty());
        // A sources.json does not pin by itself; it suggests the sha.
        let c = verify(&block("ref: hf:gvlassis/ClimbMix\nsources: s.json\n"), Some(CLIMBMIX), &no_token, NOW);
        assert!(c.refusals(true).len() == 1 && msgs(&c, Level::Warn).iter().any(|m| m.contains(REV)), "{:?}", c.findings);
    }

    #[test]
    fn a_revision_that_differs_from_the_resolved_record_is_refused_by_plan_too() {
        let other = format!("ref: hf:gvlassis/ClimbMix\nrevision: {}\n", "c".repeat(40));
        let c = verify(&block(&other), Some(CLIMBMIX), &no_token, NOW);
        let r = c.refusals(false);
        assert!(r.len() == 1 && r[0].contains("revision mismatch") && r[0].contains(&"c".repeat(40)) && r[0].contains(REV), "{r:?}");
        let unpinned_record = CLIMBMIX.replace(&format!("\"revision\": \"{REV}\""), "\"revision\": null");
        assert!(verify(&pinned(), Some(&unpinned_record), &no_token, NOW).refusals(false)[0].contains("carries no revision"));
        let wrong_id = CLIMBMIX.replace("\"id\": \"hf:gvlassis/ClimbMix\"", "\"id\": \"hf:gvlassis/Other\"");
        assert!(verify(&pinned(), Some(&wrong_id), &no_token, NOW).refusals(false)[0]
            .contains("holds no record for hf:gvlassis/ClimbMix (it has: hf:gvlassis/Other)"));
        let model = CLIMBMIX.replace("\"kind\": \"dataset\"", "\"kind\": \"model\"");
        assert!(verify(&pinned(), Some(&model), &no_token, NOW).refusals(false)[0].contains("not a dataset"));
        assert!(verify(&pinned(), Some("{not json"), &no_token, NOW).refusals(false)[0].starts_with("sources:"));
    }

    #[test]
    fn listed_files_must_match_the_record_on_sha256_and_size() {
        let r = &parse_sources(CLIMBMIX).unwrap()[0];
        let f = &r.files[0];
        let with = |files: &str| block(&format!("ref: hf:gvlassis/ClimbMix\nrevision: {REV}\nfiles: {files}\n"));
        let good = format!("[{{path: {}, sha256: {}, size: {}}}]", f.path, f.sha256.as_ref().unwrap(), f.size.unwrap());
        assert!(verify(&with(&good), Some(CLIMBMIX), &no_token, NOW).refusals(true).is_empty());
        let bad_sha = format!("[{{path: {}, sha256: {}}}]", f.path, "0".repeat(64));
        let m = verify(&with(&bad_sha), Some(CLIMBMIX), &no_token, NOW).refusals(false).join("|");
        assert!(m.contains("sha256 mismatch") && m.contains(&"0".repeat(64)), "{m}");
        let bad_size = format!("[{{path: {}, size: 7}}]", f.path);
        assert!(verify(&with(&bad_size), Some(CLIMBMIX), &no_token, NOW).refusals(false)[0].contains("size mismatch"));
        assert!(
            verify(&with("[nowhere.parquet]"), Some(CLIMBMIX), &no_token, NOW).refusals(false)[0].contains("not in the resolved record")
        );
        let unhashed = r.files.iter().find(|f| f.sha256.is_none()).unwrap();
        let c = verify(&with(&format!("[{{path: {}, sha256: {}}}]", unhashed.path, "1".repeat(64))), Some(CLIMBMIX), &no_token, NOW);
        assert!(c.refusals(false)[0].contains("cannot be verified"));
        // A path-only entry the record cannot hash is a warning, and the digest covers only the listed files.
        let c = verify(&with(&format!("[{}]", unhashed.path)), Some(CLIMBMIX), &no_token, NOW);
        assert!(c.refusals(true).is_empty() && c.warnings(true).iter().any(|m| m.contains("cannot check it locally")));
        assert_eq!(c.prov.unwrap().files_sha256, Some(files_digest(std::slice::from_ref(unhashed))));
    }

    #[test]
    fn a_gated_dataset_needs_a_declared_token_that_is_set_and_never_reads_its_value() {
        let gated = CLIMBMIX.replace("\"gated\": false", "\"gated\": \"manual\"");
        let named = block(&format!("ref: hf:gvlassis/ClimbMix\nrevision: {REV}\ntoken_env: HF_TOKEN\n"));
        // No token_env in the block: refused by plan and run.
        assert!(verify(&pinned(), Some(&gated), &no_token, NOW).refusals(false)[0].contains("no 'token_env'"));
        // Declared, not set here: a warning in plan, a refusal in run.
        let c = verify(&named, Some(&gated), &no_token, NOW);
        assert!(c.refusals(false).is_empty() && c.warnings(false).iter().any(|m| m.contains("HF_TOKEN is not set")));
        assert!(c.refusals(true)[0].contains("HF_TOKEN is not set"));
        // Declared and set: clean. The check is handed only the name and answers with a bool.
        let asked = std::cell::RefCell::new(vec![]);
        let set = |n: &str| {
            asked.borrow_mut().push(n.to_string());
            true
        };
        assert!(verify(&named, Some(&gated), &set, NOW).refusals(true).is_empty());
        assert_eq!(*asked.borrow(), ["HF_TOKEN"]);
        // gated: true and auth_required: true are the same demand.
        assert!(
            verify(&pinned(), Some(&CLIMBMIX.replace("\"gated\": false", "\"gated\": true")), &no_token, NOW).refusals(false).len() == 1
        );
        assert!(
            verify(&pinned(), Some(&CLIMBMIX.replace("\"auth_required\": false", "\"auth_required\": true")), &no_token, NOW)
                .refusals(false)
                .len()
                == 1
        );
        // Unknown access is said, not refused.
        let unknown =
            CLIMBMIX.replace("\"gated\": false", "\"gated\": null").replace("\"auth_required\": false", "\"auth_required\": null");
        let c = verify(&pinned(), Some(&unknown), &no_token, NOW);
        assert!(c.refusals(true).is_empty() && c.warnings(true).iter().any(|m| m.contains("does not say whether")));
        assert!(!env_token_set("WEBTRAIN_TEST_SURELY_UNSET_TOKEN_NAME"));
    }

    #[test]
    fn a_stale_record_only_warns_and_the_limit_comes_from_the_block() {
        let later = NOW + 40 * 86_400;
        let c = verify(&pinned(), Some(CLIMBMIX), &no_token, later);
        assert!(c.refusals(true).is_empty());
        assert!(c.warnings(true).iter().any(|m| m.contains("41 days ago") && m.contains("limit 30 days")), "{:?}", c.findings);
        let lax = block(&format!("ref: hf:gvlassis/ClimbMix\nrevision: {REV}\nmax_age_days: 90\n"));
        assert!(!verify(&lax, Some(CLIMBMIX), &no_token, later).findings.iter().any(|f| f.msg.contains("days ago")));
        let none = CLIMBMIX.replace("\"retrieved_at\": \"2026-10-28T12:00:00.000000Z\"", "\"retrieved_at\": null");
        assert!(verify(&pinned(), Some(&none), &no_token, NOW).warnings(true).iter().any(|m| m.contains("no retrieved_at")));
        let odd = CLIMBMIX.replace("2026-10-28T12:00:00.000000Z", "2026-10-28 12:00");
        assert!(verify(&pinned(), Some(&odd), &no_token, NOW).warnings(true).iter().any(|m| m.contains("not RFC 3339 UTC")));
        // A non-open licence is said once and never refused.
        let nc = CLIMBMIX.replace("\"class\": \"open\"", "\"class\": \"noncommercial\"");
        let c = verify(&pinned(), Some(&nc), &no_token, NOW);
        assert!(c.refusals(true).is_empty() && c.warnings(true).iter().any(|m| m.contains("noncommercial")));
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("webtrain-dataset-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn verify_dir_rehashes_local_files_and_reports_missing_mismatched_and_unverifiable() {
        let d = scratch("verify");
        let records = parse_sources(CLIMBMIX).unwrap();
        for f in &records[0].files {
            match f.path.as_str() {
                "README.md" => std::fs::write(d.join(&f.path), "# ClimbMix fixture\n").unwrap(),
                "data/shard_00.txt" => {
                    std::fs::create_dir_all(d.join("data")).unwrap();
                    std::fs::write(d.join(&f.path), "alpha shard\n").unwrap()
                }
                _ => {}
            }
        }
        let (report, ok) = verify_dir(&records, &d);
        assert!(ok, "{report}");
        assert!(
            report.contains("ok          README.md")
                && report.contains("unverifiable data/shard_01.txt")
                && report.contains("2 ok, 0 wrong or missing, 1 unverifiable of 3"),
            "{report}"
        );
        std::fs::write(d.join("README.md"), "edited\n").unwrap();
        std::fs::remove_file(d.join("data/shard_00.txt")).unwrap();
        let (report, ok) = verify_dir(&records, &d);
        assert!(
            !ok && report.contains("MISMATCH    README.md")
                && report.contains("MISSING     data/shard_00.txt")
                && report.contains("0 ok, 2 wrong"),
            "{report}"
        );
        let mut evil = records.clone();
        evil[0].files[0].path = "../outside".into();
        let (report, ok) = verify_dir(&evil, &d);
        assert!(!ok && report.contains("REFUSED     ../outside"), "{report}");
        evil[0].files[0].path = "/etc/hostname".into();
        assert!(!verify_dir(&evil, &d).1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn show_renders_the_record_and_the_lineage_snippet() {
        let records = parse_sources(CLIMBMIX).unwrap();
        let text = render_show("sources.json", CLIMBMIX, &records, NOW);
        for want in [
            "hf:gvlassis/ClimbMix   [dataset on huggingface]",
            &format!("revision   {REV}"),
            "licence    odc-by -> ODC-By-1.0 (open)",
            "gated=false auth_required=false",
            "(2 with a sha256)",
            "(1 days ago)",
            &format!("\"revision\":\"{REV}\",\"sources_sha256\":\"{}\"", hex(&sha256(CLIMBMIX.as_bytes()))),
        ] {
            assert!(text.contains(want), "missing {want}\n{text}");
        }
    }

    #[test]
    fn check_job_shares_one_check_between_arms_and_reports_per_dataset() {
        use crate::spec::parse_job;
        let job = parse_job(&format!(
            "name: t\nbudget_usd: 1\nquality: {{metric: m, direction: lower}}\ndataset: {{ref: hf:a/b, revision: {REV}}}\narms:\n  - name: x\n    kind: fold\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [a]\n  - name: y\n    kind: gradient\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [a]\n  - name: z\n    kind: gradient\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [a]\n    dataset: {{ref: hf:c/d}}\n"
        ))
        .unwrap();
        let plan = check_job(&job, false);
        assert!(!plan.refused && plan.lines[0].starts_with("dataset hf:a/b@15905979e830 for arm(s) x, y"));
        assert!(plan.lines.iter().any(|l| l.contains("WARNING") && l.contains("no 'revision' pin")));
        assert_eq!(plan.provs.iter().map(|(a, _)| a.as_str()).collect::<Vec<_>>(), ["x", "y"], "only pinned arms get provenance");
        let run = check_job(&job, true);
        assert!(run.refused && run.lines.iter().any(|l| l.starts_with("  REFUSED") && l.contains("hf:c/d")));
        assert!(check_job(&parse_job(&format!("name: t\nbudget_usd: 1\nquality: {{metric: m, direction: lower}}\narms:\n  - name: x\n    kind: fold\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [a]\n")).unwrap(), true).lines.is_empty());
    }
}
