//! Helpers over hashtrinity's one term (`SyntaxTerm`): builders, readers, and the canonical JSON form.
//!
//! YAML in (the job spec, the price file), JSON out (records, estimates, the saga envelope). Both surfaces are
//! hashtrinity's, over the same term, so nothing here parses or prints text itself. Numbers are kept as
//! their source text by the term, which is what makes the canonical form exact.

use crate::Res;
use hashtrinity::codec::syntax::{parse_surface, parse_yaml, Atom, Surface, SyntaxTerm};

pub type T = SyntaxTerm;

pub fn obj() -> T {
    T::Bu(Vec::new())
}
pub fn s(x: impl Into<String>) -> T {
    T::B(Atom::Str(x.into()))
}
pub fn i(n: i64) -> T {
    T::B(Atom::Num(n.to_string()))
}
pub fn b(v: bool) -> T {
    T::B(Atom::Bool(v))
}
/// Non-finite floats become null: JSON has no spelling for them.
pub fn f(x: f64) -> T {
    if x.is_finite() {
        T::B(Atom::Num(format!("{x}")))
    } else {
        T::Nb
    }
}
pub fn opt_f(x: Option<f64>) -> T {
    x.map_or(T::Nb, f)
}
pub fn opt_s(x: Option<&str>) -> T {
    x.map_or(T::Nb, s)
}
pub fn arr(v: Vec<T>) -> T {
    T::Fourth(v)
}

pub trait TermExt {
    fn get(&self, key: &str) -> Option<&T>;
    fn as_str(&self) -> Option<&str>;
    fn as_f64(&self) -> Option<f64>;
    fn as_i64(&self) -> Option<i64>;
    fn as_u64(&self) -> Option<u64>;
    /// The source text of a number, untouched: how money is read without passing through a float.
    fn as_num_text(&self) -> Option<&str>;
    fn as_bool(&self) -> Option<bool>;
    fn as_arr(&self) -> Option<&[T]>;
    fn as_fields(&self) -> Option<&[(String, T)]>;
    fn with(self, key: &str, v: T) -> T;
}

impl TermExt for T {
    fn get(&self, key: &str) -> Option<&T> {
        self.as_fields()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            T::B(Atom::Str(x)) => Some(x),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            T::B(Atom::Num(x)) => x.parse().ok(),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            T::B(Atom::Num(x)) => x.parse().ok(),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            T::B(Atom::Num(x)) => x.parse().ok(),
            _ => None,
        }
    }
    fn as_num_text(&self) -> Option<&str> {
        match self {
            T::B(Atom::Num(x)) => Some(x),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            T::B(Atom::Bool(x)) => Some(*x),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[T]> {
        match self {
            T::Fourth(x) => Some(x),
            _ => None,
        }
    }
    fn as_fields(&self) -> Option<&[(String, T)]> {
        match self {
            T::Bu(x) => Some(x),
            _ => None,
        }
    }
    fn with(mut self, key: &str, v: T) -> T {
        if let T::Bu(fields) = &mut self {
            match fields.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = v,
                None => fields.push((key.to_string(), v)),
            }
        }
        self
    }
}

fn sorted(t: &T) -> T {
    match t {
        T::Bu(fields) => {
            let mut v: Vec<(String, T)> = fields.iter().map(|(k, x)| (k.clone(), sorted(x))).collect();
            v.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            T::Bu(v)
        }
        T::Fourth(items) => T::Fourth(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// JSON string escaping as serde_json writes it, which is what the saga contract's canonical form uses:
/// the five short escapes, `\u00xx` for every other control character, everything else raw. hashtrinity's
/// own JSON surface leaves those other control characters raw (invalid JSON), so the signed form is
/// written here instead of through `render_surface`.
fn escape(x: &str, out: &mut String) {
    out.push('"');
    for c in x.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write(t: &T, out: &mut String) {
    match t {
        T::Nb | T::Unknown => out.push_str("null"),
        T::B(Atom::Bool(v)) => out.push_str(if *v { "true" } else { "false" }),
        T::B(Atom::Num(v)) => out.push_str(v),
        T::B(Atom::Str(v)) => escape(v, out),
        T::Bu(fields) => {
            out.push('{');
            for (n, (k, v)) in fields.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                escape(k, out);
                out.push(':');
                write(v, out);
            }
            out.push('}');
        }
        T::Fourth(items) => {
            out.push('[');
            for (n, v) in items.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                write(v, out);
            }
            out.push(']');
        }
    }
}

/// Keys sorted by byte order, no whitespace. This is the form the saga envelope signs and the form a
/// record id is computed over.
pub fn canonical(t: &T) -> String {
    let mut out = String::new();
    write(&sorted(t), &mut out);
    out
}

pub fn parse_json(text: &str) -> Res<T> {
    parse_surface(Surface::Json, text).map_err(|e| format!("json: {}", e.msg))
}

pub fn parse_yaml_text(text: &str) -> Res<T> {
    parse_yaml(text).map_err(|e| format!("yaml: {}", e.msg))
}

/// Rejects keys outside `allowed` and duplicate keys, naming `where_` in the message.
pub fn only(t: &T, allowed: &[&str], where_: &str) -> Res<()> {
    let fields = t.as_fields().ok_or_else(|| format!("{where_}: expected a mapping"))?;
    for (n, (k, _)) in fields.iter().enumerate() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{where_}: unknown key '{k}'; allowed: {allowed:?}"));
        }
        if fields[..n].iter().any(|(p, _)| p == k) {
            return Err(format!("{where_}: duplicate key '{k}'"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_sorts_keys_recursively_and_drops_whitespace() {
        let t = parse_json(r#"{ "outer": {"z": 1, "a": [3, 1, 2]}, "earlier": null }"#).unwrap();
        assert_eq!(canonical(&t), r#"{"earlier":null,"outer":{"a":[3,1,2],"z":1}}"#);
    }

    #[test]
    fn numbers_keep_their_source_text() {
        let t = parse_json(r#"{"a": 1.50, "b": 1e3}"#).unwrap();
        assert_eq!(canonical(&t), r#"{"a":1.50,"b":1e3}"#);
    }

    #[test]
    fn strings_escape_the_way_the_saga_contract_expects() {
        let t = obj().with("k", s("line\nbreak \"q\" é \u{1}"));
        assert_eq!(canonical(&t), "{\"k\":\"line\\nbreak \\\"q\\\" é \\u0001\"}");
    }

    #[test]
    fn with_replaces_an_existing_key() {
        let t = obj().with("a", i(1)).with("a", i(2));
        assert_eq!(t.get("a").and_then(|v| v.as_i64()), Some(2));
        assert_eq!(t.as_fields().unwrap().len(), 1);
    }

    #[test]
    fn only_rejects_unknown_and_duplicate_keys() {
        let ok = parse_yaml_text("a: 1\nb: 2\n").unwrap();
        assert!(only(&ok, &["a", "b"], "t").is_ok());
        assert!(only(&ok, &["a"], "t").unwrap_err().contains("unknown key 'b'"));
        let dup = T::Bu(vec![("a".into(), i(1)), ("a".into(), i(2))]);
        assert!(only(&dup, &["a"], "t").unwrap_err().contains("duplicate"));
    }

    #[test]
    fn yaml_reads_block_mappings_lists_and_scalars() {
        let t = parse_yaml_text("name: x\nbudget: 15\nflag: true\nitems:\n  - a\n  - b\n").unwrap();
        assert_eq!(t.get("name").and_then(|v| v.as_str()), Some("x"));
        assert_eq!(t.get("budget").and_then(|v| v.as_f64()), Some(15.0));
        assert_eq!(t.get("flag").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(t.get("items").and_then(|v| v.as_arr()).map(|a| a.len()), Some(2));
    }
}
