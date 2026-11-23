// SHA-256 for psyche-core — the non-solana path is served by apeiron's in-tree crypto (the sovereign,
// zero-dep fold: `md` over the FIPS 180-4 compression, byte-identical to sha2). merkle_tree.rs and
// coordinator::committee_selection route through these, so this one swap covers all three.
#[cfg(target_os = "solana")]
use anchor_lang::solana_program::hash::{hash, hashv};

pub fn sha256(data: &[u8]) -> [u8; 32] {
    #[cfg(not(target_os = "solana"))]
    {
        apeiron::map::hashtrinity::crypto::sha256(data)
    }

    #[cfg(target_os = "solana")]
    {
        hash(data).to_bytes()
    }
}

pub fn sha256v(data: &[&[u8]]) -> [u8; 32] {
    #[cfg(not(target_os = "solana"))]
    {
        // sha256v(a,b,…) = SHA-256(a ‖ b ‖ …) — identical to the streaming update() form.
        let mut buf = Vec::with_capacity(data.iter().map(|d| d.len()).sum());
        for val in data {
            buf.extend_from_slice(val);
        }
        apeiron::map::hashtrinity::crypto::sha256(&buf)
    }

    #[cfg(target_os = "solana")]
    {
        hashv(data).to_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256() {
        let data = b"Hello, world!";
        let hash = sha256(data);
        assert_eq!(
            hash,
            [
                0x31, 0x5f, 0x5b, 0xdb, 0x76, 0xd0, 0x78, 0xc4, 0x3b, 0x8a, 0xc0, 0x06, 0x4e, 0x4a,
                0x01, 0x64, 0x61, 0x2b, 0x1f, 0xce, 0x77, 0xc8, 0x69, 0x34, 0x5b, 0xfc, 0x94, 0xc7,
                0x58, 0x94, 0xed, 0xd3
            ]
        );
    }

    #[test]
    fn test_sha256v_equals_concat() {
        // the multi-slice form must equal hashing the concatenation (merkle_tree relies on this)
        assert_eq!(sha256v(&[b"Hello, ", b"world!"]), sha256(b"Hello, world!"));
    }
}
