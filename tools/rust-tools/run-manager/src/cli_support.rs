//! Shared helpers for converting `peregrine_core::cli::Args`-parsed flags into the typed command param
//! structs `clap`'s `#[derive(Args)]`+`env` used to build automatically. `env` fallback (a flag's
//! value, or an environment variable of the same name in SCREAMING_SNAKE_CASE, matching clap's
//! own derive convention) is the one piece `peregrine_core::cli::Args` doesn't do for you, since it's a
//! caller policy (which env var name, if any) rather than something the parser can infer.

use peregrine_core::cli::Args;

/// `--flag value` (or `--flag=value`), falling back to the `env_var` environment variable if the
/// flag wasn't passed. Matches `#[clap(long, env)]`'s exact resolution order.
pub fn value_or_env(args: &Args, flag: &str, env_var: &str) -> Option<String> {
    args.value(flag)
        .map(String::from)
        .or_else(|| std::env::var(env_var).ok())
}

/// [`value_or_env`] then `FromStr`, erroring with a clear message naming both the flag and the
/// env var if neither was set.
pub fn parse_required<T: std::str::FromStr>(
    args: &Args,
    flag: &str,
    env_var: &str,
) -> anyhow::Result<T>
where
    T::Err: std::fmt::Display,
{
    let raw = value_or_env(args, flag, env_var)
        .ok_or_else(|| anyhow::anyhow!("missing required --{flag} (or ${env_var})"))?;
    raw.parse::<T>()
        .map_err(|e| anyhow::anyhow!("--{flag}: {e}"))
}

/// [`value_or_env`] then `FromStr`, `None` if neither the flag nor the env var was set.
pub fn parse_optional<T: std::str::FromStr>(
    args: &Args,
    flag: &str,
    env_var: &str,
) -> anyhow::Result<Option<T>>
where
    T::Err: std::fmt::Display,
{
    match value_or_env(args, flag, env_var) {
        Some(raw) => raw
            .parse::<T>()
            .map(Some)
            .map_err(|e| anyhow::anyhow!("--{flag}: {e}")),
        None => Ok(None),
    }
}

/// [`value_or_env`] with a plain string default (no `FromStr` involved) -- `ClusterArgs`'s
/// `rpc`/`ws-rpc` shape (`#[clap(long, env, default_value_t = ...)]`).
pub fn value_or_env_or(
    args: &Args,
    flag: &str,
    env_var: &str,
    default: impl Into<String>,
) -> String {
    value_or_env(args, flag, env_var).unwrap_or_else(|| default.into())
}

/// Build a command's params struct from the parsed CLI args -- the `#[derive(Args)]` replacement.
pub trait FromArgs: Sized {
    fn from_args(args: &Args) -> anyhow::Result<Self>;
}
