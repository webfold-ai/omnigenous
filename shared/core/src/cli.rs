//! Command-line arguments: a zero-dependency flag parser.
//!
//! This replaces `bedrock::cli::Args`. `bedrock` is dead and deprecated, and the standalone
//! repository never even carried that module — every consumer that still imported
//! `peregrine_core::cli::Args` was importing a path that does not exist there, which is one reason the
//! workspace could not resolve or compile. The shape is kept identical so the migration is a
//! rename, not a rewrite:
//!
//! ```ignore
//! let args = Args::parse(std::env::args().skip(1));
//! if let Some(command) = args.subcommand() { /* ... */ }
//! let port: u16 = args.value_or("server-port", "20000").parse()?;
//! let verbose = args.flag("verbose");
//! let inputs = args.positionals();
//! ```
//!
//! Accepted forms: `--name value`, `--name=value`, `-n value`, `-n=value`, bare `--flag`/`-f`.
//! A value that begins with `-` is still taken as the value (`--seed -1`), because a negative
//! number is a value and guessing otherwise silently reinterprets a caller's input.
//! The first non-flag token is the subcommand; every later non-flag token is a positional.
//! A repeated `--name` keeps the LAST value (the same rule a shell assignment has), and every
//! value is readable with [`Args::values`].

use std::collections::HashMap;

/// Parsed arguments: flags, named values, an optional subcommand, and positionals.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Args {
    flags: HashMap<String, bool>,
    values: HashMap<String, Vec<String>>,
    subcommand: Option<String>,
    positionals: Vec<String>,
}

impl Args {
    /// Parse the arguments after the program name.
    #[must_use]
    pub fn parse<I, S>(raw: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let raw: Vec<String> = raw.into_iter().map(Into::into).collect();
        let mut args = Args::default();
        let mut index = 0;

        while index < raw.len() {
            let token = raw[index].clone();
            index += 1;

            let Some(stripped) = token.strip_prefix('-') else {
                // A bare token: the first one names the subcommand, the rest are positionals.
                if args.subcommand.is_none() {
                    args.subcommand = Some(token);
                } else {
                    args.positionals.push(token);
                }
                continue;
            };
            if stripped.is_empty() {
                // A lone `-` is a conventional positional (stdin).
                args.positionals.push(token);
                continue;
            }

            let trimmed = stripped.trim_start_matches('-');
            let (name, inline) = match trimmed.split_once('=') {
                Some((name, value)) => (name.to_string(), Some(value.to_string())),
                None => (trimmed.to_string(), None),
            };
            if name.is_empty() {
                continue;
            }

            match inline {
                Some(value) => {
                    args.flags.insert(name.clone(), true);
                    args.values.entry(name).or_default().push(value);
                }
                None => {
                    // A following token is this flag's value unless it is itself a flag. A
                    // negative number is a value (`--seed -1`), not a flag.
                    let next_is_value = raw.get(index).is_some_and(|next| {
                        !next.starts_with('-')
                            || next
                                .strip_prefix('-')
                                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
                    });
                    if next_is_value {
                        let value = raw[index].clone();
                        index += 1;
                        args.values.entry(name).or_default().push(value);
                    } else {
                        args.flags.insert(name, true);
                    }
                }
            }
        }

        args
    }

    /// The last value given for `name`.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&str> {
        self.values
            .get(name)
            .and_then(|values| values.last())
            .map(String::as_str)
    }

    /// Every value given for `name`, in order.
    #[must_use]
    pub fn values(&self, name: &str) -> Vec<&str> {
        self.values
            .get(name)
            .map(|values| values.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }

    /// The last value for `name`, or `default`.
    #[must_use]
    pub fn value_or(&self, name: &str, default: &str) -> String {
        self.value(name).unwrap_or(default).to_string()
    }

    /// Whether the bare flag `name` was given (a flag that also carried a value counts as given).
    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        self.flags.get(name).copied().unwrap_or(false)
    }

    /// The first non-flag token.
    #[must_use]
    pub fn subcommand(&self) -> Option<&str> {
        self.subcommand.as_deref()
    }

    /// Every non-flag token after the subcommand.
    #[must_use]
    pub fn positionals(&self) -> &[String] {
        &self.positionals
    }

    /// Whether nothing at all was given.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.flags.is_empty()
            && self.values.is_empty()
            && self.subcommand.is_none()
            && self.positionals.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &[&str]) -> Args {
        Args::parse(raw.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn named_values_in_both_forms() {
        let args = parse(&["--server-port", "20000", "--state=/tmp/s", "-s", "7"]);
        assert_eq!(args.value("server-port"), Some("20000"));
        assert_eq!(args.value("state"), Some("/tmp/s"));
        assert_eq!(args.value("s"), Some("7"));
    }

    #[test]
    fn subcommand_then_positionals() {
        let args = parse(&["run", "a.txt", "b.txt", "--dry-run"]);
        assert_eq!(args.subcommand(), Some("run"));
        assert_eq!(
            args.positionals(),
            ["a.txt".to_string(), "b.txt".to_string()]
        );
        assert!(args.flag("dry-run"));
        // Mutation that turns this red: treat every non-flag token as a positional, which makes
        // `run` an argument to nothing and silently loses the subcommand.
        assert_eq!(args.positionals().len(), 2);
    }

    #[test]
    fn a_negative_number_is_a_value_not_a_flag() {
        let args = parse(&["--seed", "-1"]);
        assert_eq!(args.value("seed"), Some("-1"));
        assert!(!args.flag("-1"));
    }

    #[test]
    fn repeated_values_keep_every_one_and_read_the_last() {
        let args = parse(&["--tag", "a", "--tag", "b"]);
        assert_eq!(args.values("tag"), ["a", "b"]);
        assert_eq!(args.value("tag"), Some("b"));
    }

    #[test]
    fn defaults_and_absence() {
        let args = parse(&["--port=1"]);
        assert_eq!(args.value_or("port", "9"), "1");
        assert_eq!(args.value_or("missing", "9"), "9");
        assert_eq!(args.value("missing"), None);
        assert!(!args.flag("missing"));
        assert!(Args::default().is_empty());
    }
}
