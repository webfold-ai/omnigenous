//! `webtrain-cli` — the workspace's own command-line argument parser.
//!
//! One home for the flag grammar, **path-internal to this repository**, so the workspace has no
//! external dependency for its own CLI.
//!
//! This is bedrock's `cli` module, **recovered verbatim** from bedrock's own git history
//! (`src/platform.rs` at `8af3c62`, the `pub mod cli` block, lines 9–148) and moved here, because
//! the crate it was named from no longer has it: `Ptyktos/bedrock` has no `cli` module on any
//! branch, and `Ptyktos/tokenizer` — the other repo bedrock's `model/` was extracted to — does not
//! exist. Keeping the parser **byte-for-byte** rather than rewriting it is deliberate: the
//! behaviour (in particular which `--flag` consumes the next token) is load-bearing for every
//! binary in this workspace, and it was already specified and tested at the source.
//!
//! Zero dependencies, no derive macro, no unsafe.
//!
//! ```
//! use webtrain_cli::Args;
//!
//! let args = Args::parse(["serve", "--port", "8080"]);
//! assert_eq!(args.subcommand(), Some("serve"));
//! assert_eq!(args.value("port"), Some("8080"));
//! ```

//! A zero-dependency CLI arg parser — the `cli`/`clap`-analog piece of the bedrock bundle
//! (cloudflare/foundations' `foundations::cli`). Flags (`--verbose`, `-v`), valued options
//! (`--port 8080`, `--port=8080`), and positional args — no derive macro, no external crate,
//! matching the zero-dep default every other primitive in this ecosystem holds to.

use std::collections::HashMap;

/// Parsed command-line arguments: boolean flags, valued options, and positionals, in the order
/// they were encountered (`--` ends option parsing; everything after it is positional).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Args {
flags: HashMap<String, bool>,
values: HashMap<String, String>,
positionals: Vec<String>,
}

fn strip_dashes(s: &str) -> Option<&str> {
s.strip_prefix("--").or_else(|| s.strip_prefix('-'))
}

impl Args {
/// Parse an argument list (pass `std::env::args().skip(1)` for the real process args — the
/// binary name at index 0 is the caller's concern, not this parser's).
pub fn parse(argv: impl IntoIterator<Item = impl Into<String>>) -> Self {
    let mut args = Args::default();
    let mut positional_only = false;
    let mut iter = argv.into_iter().map(Into::into).peekable();

    while let Some(tok) = iter.next() {
        if positional_only {
            args.positionals.push(tok);
            continue;
        }
        if tok == "--" {
            positional_only = true;
            continue;
        }
        let Some(rest) = strip_dashes(&tok) else {
            args.positionals.push(tok);
            continue;
        };
        if let Some((key, val)) = rest.split_once('=') {
            args.values.insert(key.to_string(), val.to_string());
            continue;
        }
        // `--port 8080`: consume the next token as this flag's value ONLY if it doesn't
        // itself look like another flag — otherwise this is a bare boolean flag.
        match iter.peek() {
            Some(next) if strip_dashes(next).is_none() && next != "--" => {
                args.values.insert(rest.to_string(), iter.next().unwrap());
            }
            _ => {
                args.flags.insert(rest.to_string(), true);
            }
        }
    }
    args
}

/// Was `--name`/`-name` present (as a bare flag, with no value consumed after it)?
pub fn flag(&self, name: &str) -> bool {
    self.flags.get(name).copied().unwrap_or(false)
}

/// The value of `--name value` or `--name=value`, if present.
pub fn value(&self, name: &str) -> Option<&str> {
    self.values.get(name).map(String::as_str)
}

/// The value of `--name`, or `default` if it wasn't passed.
pub fn value_or<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
    self.value(name).unwrap_or(default)
}

/// Positional (non-flag) arguments, in order.
pub fn positionals(&self) -> &[String] {
    &self.positionals
}

/// The first positional argument — the common "subcommand name" shape (`myapp serve --port 8080`).
pub fn subcommand(&self) -> Option<&str> {
    self.positionals.first().map(String::as_str)
}
}

#[cfg(test)]
mod tests {
use super::*;

fn parse(s: &[&str]) -> Args {
    Args::parse(s.iter().map(|s| s.to_string()))
}

#[test]
fn bare_boolean_flags() {
    let a = parse(&["--verbose", "-v"]);
    assert!(a.flag("verbose"));
    assert!(a.flag("v"));
    assert!(!a.flag("quiet"));
}

#[test]
fn valued_options_both_forms() {
    let a = parse(&["--port", "8080", "--host=example.com"]);
    assert_eq!(a.value("port"), Some("8080"));
    assert_eq!(a.value("host"), Some("example.com"));
}

#[test]
fn value_or_falls_back_to_default() {
    let a = parse(&["--port", "8080"]);
    assert_eq!(a.value_or("port", "3000"), "8080");
    assert_eq!(a.value_or("timeout", "30"), "30");
}

#[test]
fn positionals_and_subcommand() {
    let a = parse(&["serve", "--port", "8080", "extra"]);
    assert_eq!(a.subcommand(), Some("serve"));
    assert_eq!(a.positionals(), &["serve".to_string(), "extra".to_string()]);
}

#[test]
fn a_flag_immediately_followed_by_another_flag_is_boolean_not_valued() {
    let a = parse(&["--verbose", "--quiet"]);
    assert!(a.flag("verbose"));
    assert!(a.flag("quiet"));
    assert_eq!(a.value("verbose"), None);
}

#[test]
fn double_dash_ends_option_parsing() {
    let a = parse(&["--verbose", "--", "--not-a-flag", "-x"]);
    assert!(a.flag("verbose"));
    assert_eq!(a.positionals(), &["--not-a-flag".to_string(), "-x".to_string()]);
}
}
