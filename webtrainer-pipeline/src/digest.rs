//! Content addressing: one digest law for every manifest face this crate writes.
//!
//! A digest is `sha256:<lowercase hex>` over a **domain-separated, length-prefixed** field stream.
//! Length prefixes are what make the encoding unambiguous: `("ab", "c")` and `("a", "bc")` must not
//! collide, and a field that itself contains the separator must not forge a different tuple.

use sha2::{Digest, Sha256};

/// The bare lowercase hex sha256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// A domain-separated, length-prefixed digest stream.
#[derive(Clone)]
pub struct Hasher {
    inner: Sha256,
}

impl Hasher {
    /// Start a stream. The domain is folded in first, so two documents that happen to share fields
    /// under different meanings still get different digests.
    #[must_use]
    pub fn new(domain: &str) -> Self {
        let mut inner = Sha256::new();
        inner.update((domain.len() as u64).to_le_bytes());
        inner.update(domain.as_bytes());
        Hasher { inner }
    }

    /// Fold one string field: its length, then its bytes.
    pub fn str(&mut self, value: &str) -> &mut Self {
        self.inner.update((value.len() as u64).to_le_bytes());
        self.inner.update(value.as_bytes());
        self
    }

    /// Fold one byte field: its length, then its bytes.
    pub fn bytes(&mut self, value: &[u8]) -> &mut Self {
        self.inner.update((value.len() as u64).to_le_bytes());
        self.inner.update(value);
        self
    }

    /// Fold a field that is present or absent, distinguishing the two from an empty string.
    pub fn opt_str(&mut self, value: Option<&str>) -> &mut Self {
        match value {
            Some(v) => {
                self.str("some");
                self.str(v)
            }
            None => self.str("none"),
        }
    }

    /// The digest: `sha256:<hex>`.
    #[must_use]
    pub fn finish(self) -> String {
        format!("sha256:{:x}", self.inner.finalize())
    }
}

/// One-shot: a digest over `fields` in order, in `domain`.
#[must_use]
pub fn digest_fields(domain: &str, fields: &[&str]) -> String {
    let mut h = Hasher::new(domain);
    for f in fields {
        h.str(f);
    }
    h.finish()
}

/// The short form used in ids: the hex after the prefix, first `n` characters (12 by default).
#[must_use]
pub fn short(digest: &str) -> &str {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    &hex[..hex.len().min(12)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_field_stream_is_unambiguous() {
        assert_ne!(digest_fields("d", &["ab", "c"]), digest_fields("d", &["a", "bc"]));
        assert_ne!(digest_fields("d", &["a"]), digest_fields("e", &["a"]));
        assert_eq!(digest_fields("d", &["a", "b"]), digest_fields("d", &["a", "b"]));
    }

    #[test]
    fn an_absent_field_is_not_an_empty_one() {
        let mut a = Hasher::new("d");
        a.opt_str(None);
        let mut b = Hasher::new("d");
        b.opt_str(Some(""));
        assert_ne!(a.finish(), b.finish());
    }

    #[test]
    fn the_digest_carries_its_prefix_and_shortens() {
        let d = digest_fields("d", &["a"]);
        assert!(d.starts_with("sha256:"));
        assert_eq!(short(&d).len(), 12);
    }
}
