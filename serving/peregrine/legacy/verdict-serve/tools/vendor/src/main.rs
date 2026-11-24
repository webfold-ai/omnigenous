//! Recursively vendors every local path-dependency (including `workspace = true` inherited
//! ones, resolved against each root's own [workspace] table) reachable from jev-serve's direct
//! deps, from wherever on disk they actually live -- the fold monorepo, pii-svc, tregex,
//! whatever the graph touches. Patches each vendored crate's Cargo.toml so its `workspace =
//! true` fields resolve to concrete values/paths inside vendor/, since none of them have their
//! original workspace root above them anymore.
//!
//! Port of scripts/vendor.py (retired) -- same behavior, this workspace's own language.

use regex::Regex;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn dest() -> PathBuf {
    // tools/vendor/Cargo.toml's dir -> up two -> repo root -> /vendor
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("vendor")
}

// fold/ is gone -- archived and dismantled into standalone repos (see ai-gateway's own commit
// 829d73d, "Repoint from fold monorepo paths to standalone git repos"). modelfold/bedrock now
// live at top level; appfold has no canonical top-level home yet (explicitly NOT ai-gateway --
// possibly redundant with biota, unresolved) so this points at one of two identical orphaned
// copies left inside stale fold-worktrees checkouts, just to keep this buildable meanwhile.
fn roots() -> Vec<(&'static str, &'static str)> {
    vec![
        ("modelfold", "/home/ctown/projects/modelfold"),
        ("appfold", "/home/ctown/projects/fold-memory/appfold"),
        ("bedrock", "/home/ctown/projects/bedrock"),
    ]
}

#[derive(Clone)]
struct GitSource {
    git: &'static str,
    branch: &'static str,
}

// hashtrinity: do NOT vendor this from a local path. Every local copy on this machine is either
// mid-refactor (fold/hashtrinity is on an uncommitted branch, chore/remove-opsfold-and-bedrock-
// twin, behind origin/main -- not a stable source) or a symlink chasing that same moving target
// (~/projects/hashtrinity/hashtrinity). Local-path vendoring of a crate that isn't stable is how
// the original apeiron/git-auth Docker failure happened. Use the real published source instead:
// a normal Cargo git dependency. `branch`, not `rev` -- cargo's bundled libgit2 tries a direct
// "fetch this exact SHA" want against GitHub for a bare `rev`, which GitHub's smart-HTTP server
// rejects (exit 128) unless that SHA happens to be independently advertised; a normal
// ref/branch fetch always works. Cargo.lock still pins the exact resolved commit, same as any
// crates.io semver range does -- reproducible, no local disk ambiguity, no symlink to go stale.
//
// github.com/Ptyktos/hashtrinity's main (b6aa208, 2026-09-12 as last checked) predates the
// local repo's "Coord/CoordInv delegate to apeiron" refactor (399783a, 2026-09-19) -- confirmed
// apeiron-free (`grep -rl apeiron src Cargo.toml` -> empty), which is also the exact dependency
// surface that already built and ran successfully here. If a future bump of this pin needs
// apeiron, apeiron has its own GitHub mirror (github.com/Ptyktos/apeiron) -- prefer that over
// the private GitLab remote for the same reason: no auth required in a fresh Docker build
// context.
fn git_sources() -> HashMap<&'static str, GitSource> {
    let mut m = HashMap::new();
    m.insert(
        "hashtrinity",
        GitSource {
            git: "https://github.com/Ptyktos/hashtrinity",
            branch: "main",
        },
    );
    m
}

enum Source {
    Local(PathBuf),
    Git(GitSource),
}

struct Vendor {
    dest: PathBuf,
    git_sources: HashMap<&'static str, GitSource>,
    visited: HashMap<String, Source>,
    workspace_cache: HashMap<PathBuf, toml::Value>,
}

impl Vendor {
    fn find_workspace_root(&mut self, start_dir: &Path) -> Option<(PathBuf, toml::Value)> {
        let mut d = start_dir.to_path_buf();
        for _ in 0..6 {
            let ct = d.join("Cargo.toml");
            if ct.is_file() {
                if let Ok(text) = fs::read_to_string(&ct) {
                    if let Ok(data) = text.parse::<toml::Value>() {
                        if let Some(ws) = data.get("workspace") {
                            return Some((d.clone(), ws.clone()));
                        }
                    }
                }
            }
            match d.parent() {
                Some(p) if p != d => d = p.to_path_buf(),
                _ => break,
            }
        }
        None
    }

    fn workspace_table(&mut self, root_dir: &Path) -> toml::Value {
        if let Some(v) = self.workspace_cache.get(root_dir) {
            return v.clone();
        }
        let ct = root_dir.join("Cargo.toml");
        let text = fs::read_to_string(&ct).unwrap_or_default();
        let data: toml::Value = text.parse().unwrap_or(toml::Value::Table(Default::default()));
        let ws = data
            .get("workspace")
            .cloned()
            .unwrap_or(toml::Value::Table(Default::default()));
        self.workspace_cache.insert(root_dir.to_path_buf(), ws.clone());
        ws
    }

    fn resolve_workspace_dep(&mut self, root_dir: &Path, dep_name: &str) -> Option<PathBuf> {
        let ws = self.workspace_table(root_dir);
        let dep = ws.get("dependencies")?.get(dep_name)?;
        let path = dep.get("path")?.as_str()?;
        Some(normalize(&root_dir.join(path)))
    }

    /// (dep_name, absolute_source_path) for every local path this crate needs, including
    /// `workspace = true` ones resolved via that crate's own workspace root.
    fn path_deps_of(&mut self, crate_dir: &Path) -> Vec<(String, PathBuf)> {
        let ct = crate_dir.join("Cargo.toml");
        let text = fs::read_to_string(&ct).unwrap_or_default();
        let mut out = Vec::new();

        let re_path = Regex::new(r#"(?m)^([a-zA-Z0-9_-]+)\s*=\s*\{[^}]*\bpath\s*=\s*"([^"]+)""#).unwrap();
        for cap in re_path.captures_iter(&text) {
            let name = &cap[1];
            let rel = &cap[2];
            out.push((name.to_string(), normalize(&crate_dir.join(rel))));
        }

        if let Some((ws_root, _)) = self.find_workspace_root(crate_dir) {
            let re_ws_braced = Regex::new(r"(?m)^([a-zA-Z0-9_-]+)\s*=\s*\{[^}]*\bworkspace\s*=\s*true").unwrap();
            for cap in re_ws_braced.captures_iter(&text) {
                let name = cap[1].to_string();
                if let Some(p) = self.resolve_workspace_dep(&ws_root, &name) {
                    out.push((name, p));
                }
            }
            let re_ws_bare = Regex::new(r"(?m)^([a-zA-Z0-9_-]+)\.workspace\s*=\s*true\s*$").unwrap();
            for cap in re_ws_bare.captures_iter(&text) {
                let name = cap[1].to_string();
                if let Some(p) = self.resolve_workspace_dep(&ws_root, &name) {
                    out.push((name, p));
                }
            }
        }
        out
    }

    /// Copy `src` into `vendor/<name>` and mark it visited, or (for a `git_sources()` name)
    /// register the git pin instead of copying anything. Does NOT walk `src`'s own deps --
    /// callers that need the transitive walk too should follow up with `vendor_deps_of`.
    /// Split out from the old single recursive `vendor()` so `run()` can register every
    /// explicit `roots()` entry before ANY transitive discovery starts: a name is vendored from
    /// wherever it's FIRST seen, and an orphaned worktree copy discovered while walking another
    /// crate's deps must never win that race against an explicit, deliberately-chosen root.
    fn vendor_copy(&mut self, name: &str, src: &Path) {
        if self.visited.contains_key(name) {
            return;
        }
        if let Some(spec) = self.git_sources.get(name).cloned() {
            // Not vendored locally at all -- left as a real `git`+`rev` Cargo dependency (see
            // git_sources()'s comment). Cargo clones and resolves its own internal workspace
            // itself; nothing here needs walking its transitive path deps.
            println!("pinning {name} <- git {}@{}", spec.git, spec.branch);
            self.visited.insert(name.to_string(), Source::Git(spec));
            return;
        }
        let dst = self.dest.join(name);
        println!("vendoring {name} <- {}", src.display());
        self.visited.insert(name.to_string(), Source::Local(src.to_path_buf()));
        if dst.exists() {
            fs::remove_dir_all(&dst).unwrap();
        }
        copy_dir_filtered(src, &dst);
    }

    /// `vendor_copy`, then recursively `vendor_copy` (and walk) everything `src` needs.
    fn vendor(&mut self, name: &str, src: &Path) {
        let already_visited = self.visited.contains_key(name);
        self.vendor_copy(name, src);
        if already_visited || self.git_sources.contains_key(name) {
            return;
        }
        for (dep_name, dep_path) in self.path_deps_of(src) {
            if dep_path.is_dir() && dep_path.join("Cargo.toml").is_file() {
                self.vendor(&dep_name, &dep_path);
            }
        }
    }

    fn package_meta(&mut self, root_dir: &Path) -> toml::Value {
        self.workspace_table(root_dir)
            .get("package")
            .cloned()
            .unwrap_or(toml::Value::Table(Default::default()))
    }

    fn patch(&mut self, name: &str) {
        let dst_ct = self.dest.join(name).join("Cargo.toml");
        let mut text = fs::read_to_string(&dst_ct).unwrap();
        let src = match self.visited.get(name).unwrap() {
            Source::Local(p) => p.clone(),
            Source::Git(_) => return, // never called for git-sourced names, see main()
        };
        let ws_root = self.find_workspace_root(&src).map(|(r, _)| r);
        let meta = ws_root
            .as_ref()
            .map(|r| self.package_meta(r))
            .unwrap_or(toml::Value::Table(Default::default()));

        for field in ["version", "edition", "rust-version", "authors", "repository", "homepage"] {
            if let Some(v) = meta.get(field) {
                let re = Regex::new(&format!(r"(?m)^{field}\.workspace\s*=\s*true\s*$")).unwrap();
                text = re.replace_all(&text, format!("{field} = {}", inline_toml(v)).replace('$', "$$")).into_owned();
            }
        }
        text = Regex::new(r"(?m)^license\.workspace = true\s*$")
            .unwrap()
            .replace_all(&text, "")
            .into_owned();
        text = Regex::new(r"(?m)^\s*\[lints\]\s*\n\s*workspace = true\s*$")
            .unwrap()
            .replace_all(&text, "")
            .into_owned();

        // Every dep this crate reaches that we vendored gets pointed at its sibling in
        // vendor/, both the `{ workspace = true, ... }` and bare `.workspace = true` forms,
        // AND any already-concrete `path = "<...>/<name>"` (e.g. modelfold's
        // `../benchmarks/tooling/cast-cli-macro`) -- vendor/ is flat, so any original nested
        // path collapses to `../<name>`.
        let dep_names: Vec<String> = self.visited.keys().cloned().collect();
        for dep_name in dep_names {
            let esc = regex::escape(&dep_name);
            if let Some(spec) = self.git_sources.get(dep_name.as_str()).cloned() {
                let git_kv = format!(r#"git = "{}", branch = "{}""#, spec.git, spec.branch);
                let re1 = Regex::new(&format!(r"(?m)^{esc}\s*=\s*\{{\s*workspace\s*=\s*true")).unwrap();
                text = re1
                    .replace_all(&text, format!("{dep_name} = {{ {git_kv}").replace('$', "$$"))
                    .into_owned();
                let re2 = Regex::new(&format!(r"(?m)^{esc}\.workspace\s*=\s*true\s*$")).unwrap();
                text = re2
                    .replace_all(&text, format!("{dep_name} = {{ {git_kv} }}").replace('$', "$$"))
                    .into_owned();
                // Already-concrete `path = ".../hashtrinity"` (e.g. transcode/bedrock/sangsec,
                // which never used workspace=true for this dep) -- swap just the path key for
                // git+rev, preserving any trailing `features = [...]`/etc. on the same line.
                let re3 = Regex::new(&format!(r#"path\s*=\s*"[^"]*/{esc}""#)).unwrap();
                text = re3.replace_all(&text, git_kv.replace('$', "$$")).into_owned();
                continue;
            }
            let re1 = Regex::new(&format!(r"(?m)^{esc}\s*=\s*\{{\s*workspace\s*=\s*true")).unwrap();
            text = re1
                .replace_all(&text, format!("{dep_name} = {{ path = \"../{dep_name}\"").replace('$', "$$"))
                .into_owned();
            let re2 = Regex::new(&format!(r"(?m)^{esc}\.workspace\s*=\s*true\s*$")).unwrap();
            text = re2
                .replace_all(&text, format!("{dep_name} = {{ path = \"../{dep_name}\" }}").replace('$', "$$"))
                .into_owned();
            let re3 = Regex::new(&format!(r#"path\s*=\s*"[^"]*/{esc}""#)).unwrap();
            text = re3
                .replace_all(&text, format!("path = \"../{dep_name}\"").replace('$', "$$"))
                .into_owned();
        }

        // Catch-all: any REMAINING `X = { workspace = true, ... }` / `X.workspace = true` is a
        // plain crates.io dep whose VERSION (not path) is inherited -- inline the concrete
        // version from this crate's own workspace root's [workspace.dependencies], since that
        // root no longer exists above the vendored copy.
        let ws_deps = ws_root
            .as_ref()
            .and_then(|r| self.workspace_table(r).get("dependencies").cloned())
            .unwrap_or(toml::Value::Table(Default::default()));

        let re_braced = Regex::new(r"(?m)^([a-zA-Z0-9_-]+)\s*=\s*\{\s*workspace\s*=\s*true,?\s*").unwrap();
        text = replace_with(&re_braced, &text, |caps| {
            let name = &caps[1];
            let ver = ws_deps.get(name).and_then(dep_version);
            let ver_kv = ver.map(|v| format!("version = \"{v}\", ")).unwrap_or_default();
            format!("{name} = {{ {ver_kv}")
        });

        let re_bare = Regex::new(r"(?m)^([a-zA-Z0-9_-]+)\.workspace\s*=\s*true\s*$").unwrap();
        text = replace_with(&re_bare, &text, |caps| {
            let name = &caps[1];
            let ver = ws_deps.get(name).and_then(dep_version).unwrap_or_else(|| "*".to_string());
            format!("{name} = \"{ver}\"")
        });

        // TOML forbids a trailing comma before `}` in inline tables -- the substitutions above
        // always append `, `, which is fine when more fields follow but invalid when they don't.
        text = Regex::new(r",\s*\}").unwrap().replace_all(&text, " }").into_owned();

        fs::write(&dst_ct, text).unwrap();
    }

    fn run(&mut self) {
        fs::create_dir_all(&self.dest).unwrap();
        // Stale local copies from before a crate moved into git_sources() -- remove so a
        // leftover on-disk dir can't silently mix with the git-pinned version in the
        // dependency graph.
        let git_names: Vec<&str> = self.git_sources.keys().copied().collect();
        for name in git_names {
            let stale = self.dest.join(name);
            if stale.is_dir() {
                fs::remove_dir_all(&stale).unwrap();
                println!("removed stale local vendor/{name} (now git-pinned)");
            }
        }
        // Phase 1: register every explicit root FIRST, before any transitive walk starts, so
        // one root's own deps can never pre-empt another root's explicit path with an orphaned
        // discovery of the same crate name (see `vendor_copy`'s doc).
        for (name, src) in roots() {
            self.vendor_copy(name, Path::new(src));
        }
        // Phase 2: now walk each root's transitive deps.
        for (_, src) in roots() {
            for (dep_name, dep_path) in self.path_deps_of(Path::new(src)) {
                if dep_path.is_dir() && dep_path.join("Cargo.toml").is_file() {
                    self.vendor(&dep_name, &dep_path);
                }
            }
        }
        let names: Vec<String> = self.visited.keys().cloned().collect();
        for name in &names {
            if self.git_sources.contains_key(name.as_str()) {
                continue;
            }
            self.patch(name);
        }
        let mut sorted = names;
        sorted.sort();
        println!("\nvendored {} crates: {:?}", sorted.len(), sorted);
    }
}

fn dep_version(dep: &toml::Value) -> Option<String> {
    match dep {
        toml::Value::String(s) => Some(s.clone()),
        toml::Value::Table(_) => dep.get("version").and_then(|v| v.as_str()).map(String::from),
        _ => None,
    }
}

fn inline_toml(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
        toml::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(inline_toml).collect();
            format!("[{}]", parts.join(", "))
        }
        toml::Value::Integer(i) => i.to_string(),
        toml::Value::Boolean(b) => b.to_string(),
        other => format!("\"{other}\""),
    }
}

fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            c => out.push(c.as_os_str()),
        }
    }
    out
}

fn copy_dir_filtered(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ty = entry.file_type().unwrap();
        if ty.is_dir() {
            copy_dir_filtered(&src_path, &dst_path);
        } else if ty.is_file() {
            fs::copy(&src_path, &dst_path).unwrap();
        }
        // symlinks skipped, matching the python vendor's symlinks=False
    }
}

/// regex::Captures-taking replace helper (the crate's `replace_all` only accepts a fixed
/// string/Replacer for closures over &Captures via the `Replacer` trait blanket impl on
/// `FnMut(&Captures) -> String`, which this uses directly).
fn replace_with(re: &Regex, text: &str, f: impl FnMut(&regex::Captures) -> String) -> String {
    re.replace_all(text, f).into_owned()
}

fn main() {
    let mut v = Vendor {
        dest: dest(),
        git_sources: git_sources(),
        visited: HashMap::new(),
        workspace_cache: HashMap::new(),
    };
    v.run();
}
