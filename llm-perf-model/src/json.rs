//! Small readers over `cost_estimate::wire` (hashtrinity's JSON surface), so the spec files are read as upstream wrote
//! them. Numbers keep their source text, so `1e12`, `0.95` and `80000000000` read exactly as Python's `json` would.

use cost_estimate::wire::{parse_json, TermExt, T};

pub type Res<T> = Result<T, String>;

pub fn parse(text: &str, what: &str) -> Res<T> {
    parse_json(text).map_err(|e| format!("{what}: {e}"))
}

pub fn field<'a>(t: &'a T, key: &str, what: &str) -> Res<&'a T> {
    t.get(key).ok_or_else(|| format!("{what}: missing key '{key}'"))
}

pub fn num(t: &T, key: &str, what: &str) -> Res<f64> {
    let v = field(t, key, what)?.as_f64().ok_or_else(|| format!("{what}: '{key}' is not a number"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{what}: '{key}' is not finite"))
    }
}

/// A non-negative whole number, read from the source text of a JSON number.
pub fn uint(t: &T, key: &str, what: &str) -> Res<u64> {
    let v = num(t, key, what)?;
    if v < 0.0 || v.fract() != 0.0 || v > 9.0e15 {
        return Err(format!("{what}: '{key}' = {v} is not a whole number in range"));
    }
    Ok(v as u64)
}

pub fn text<'a>(t: &'a T, key: &str, what: &str) -> Res<&'a str> {
    field(t, key, what)?.as_str().ok_or_else(|| format!("{what}: '{key}' is not a string"))
}

pub fn boolean(t: &T, key: &str, what: &str) -> Res<bool> {
    field(t, key, what)?.as_bool().ok_or_else(|| format!("{what}: '{key}' is not a boolean"))
}

pub fn list<'a>(t: &'a T, key: &str, what: &str) -> Res<&'a [T]> {
    field(t, key, what)?.as_arr().ok_or_else(|| format!("{what}: '{key}' is not a list"))
}

/// Exactly these keys, no more, no fewer (upstream asserts `set(cfg.keys()) == fields`).
pub fn exact_keys(t: &T, keys: &[&str], what: &str) -> Res<()> {
    let fields = t.as_fields().ok_or_else(|| format!("{what}: expected an object"))?;
    for (k, _) in fields {
        if !keys.contains(&k.as_str()) {
            return Err(format!("{what}: unknown key '{k}'"));
        }
    }
    for k in keys {
        if !fields.iter().any(|(f, _)| f == k) {
            return Err(format!("{what}: missing key '{k}'"));
        }
    }
    Ok(())
}

/// Fixed-width pair `[a, b]` where `b` may be `null`.
pub fn pair(t: &T, what: &str) -> Res<(f64, Option<f64>)> {
    let a = t.as_arr().ok_or_else(|| format!("{what}: expected a two-element list"))?;
    if a.len() != 2 {
        return Err(format!("{what}: expected two elements, got {}", a.len()));
    }
    let x = a[0].as_f64().ok_or_else(|| format!("{what}: first element is not a number"))?;
    let y = match &a[1] {
        T::Nb => None,
        v => Some(v.as_f64().ok_or_else(|| format!("{what}: second element is not a number or null"))?),
    };
    Ok((x, y))
}
