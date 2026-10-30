//! sha256 and hmac come from hashtrinity's crypto fold. The tests pin them to the published vectors, so a
//! change in that module that broke them would fail here, in the place that depends on them.

pub use hashtrinity::crypto::{hmac_sha256, sha256};

pub fn hex(bytes: &[u8]) -> String {
    hashtrinity::hex::encode(bytes)
}

/// The sha256 of a file as lowercase hex, and its length in bytes, read in 1 MiB blocks so a dataset shard is never held in memory.
pub fn sha256_file(path: &std::path::Path) -> std::io::Result<(String, u64)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = hashtrinity::crypto::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = 0u64;
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            return Ok((hex(&h.finalize()), n));
        }
        h.update(&buf[..k]);
        n += k as u64;
    }
}

/// Equality that does not stop at the first differing byte; false when the lengths differ.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn a_streamed_file_digest_equals_the_one_shot_digest_across_block_boundaries() {
        let path = std::env::temp_dir().join(format!("webtrain-hash-file-{}", std::process::id()));
        let body: Vec<u8> = (0..(3 << 20) + 17).map(|n| (n % 251) as u8).collect();
        std::fs::write(&path, &body).unwrap();
        assert_eq!(sha256_file(&path).unwrap(), (hex(&sha256(&body)), body.len() as u64));
        let _ = std::fs::remove_file(&path);
        assert!(sha256_file(&path).is_err());
    }

    #[test]
    fn hmac_rfc4231_cases_2_and_6() {
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        let key = [0xaau8; 131];
        assert_eq!(
            hex(&hmac_sha256(&key, b"Test Using Larger Than Block-Size Key - Hash Key First")),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn ct_eq_rejects_unequal_length_and_content() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
    }
}
