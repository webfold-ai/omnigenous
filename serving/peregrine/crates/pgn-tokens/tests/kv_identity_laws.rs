//! Differential tests for proof/KvIdentity.lean: the laws proved about the abstract chain, checked against the
//! real xxh3 chain in `hash_complete_blocks`. The proofs hold for any collision-free step; these tests check
//! the Rust code is that chain, on many generated sequences. They do not prove anything about collisions: a
//! failure of `overlap_matches_true_prefix` on random data would mean the code differs from the model or that a
//! collision was hit, and both deserve a look.

use pgn_tokens::{BlockLineage, SaltHash, Token, hash_complete_blocks};

const BS: u32 = 4;
const SALT: SaltHash = 0x5eed;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn tokens(rng: &mut Rng, n_blocks: usize, vocab: u64) -> Vec<Token> {
    (0..n_blocks * BS as usize)
        .map(|_| rng.below(vocab) as Token)
        .collect()
}

fn seq(t: &[Token]) -> Vec<u64> {
    hash_complete_blocks(t, &[], BS, SALT)
        .iter()
        .map(|b: &BlockLineage| b.sequence_hash)
        .collect()
}

fn lcp<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Lean: `seqHashes_prefix`. Extending a sequence never changes the hashes already computed.
#[test]
fn streaming_prefix_is_stable() {
    let mut rng = Rng(1);
    for _ in 0..500 {
        let n = 1 + rng.below(12) as usize;
        let t = tokens(&mut rng, n, 1000);
        let full = seq(&t);
        for k in 0..=n {
            assert_eq!(
                seq(&t[..k * BS as usize]),
                full[..k],
                "prefix of {k} blocks changed when extended to {n}"
            );
        }
    }
}

/// Lean: `overlap_sound`. Overlap over sequence hashes equals the true shared-prefix length in blocks.
/// A tiny vocabulary makes shared and near-shared prefixes common, so both outcomes are exercised.
#[test]
fn overlap_matches_true_prefix() {
    let mut rng = Rng(2);
    let mut nonzero = 0;
    let mut partial = 0;
    for _ in 0..5000 {
        let (na, nb) = (1 + rng.below(10) as usize, 1 + rng.below(10) as usize);
        let a = tokens(&mut rng, na, 2);
        let mut b = tokens(&mut rng, nb, 2);
        // Force a shared prefix of random block length, so partial overlaps are common.
        let share = rng.below(na.min(nb) as u64 + 1) as usize * BS as usize;
        b[..share].copy_from_slice(&a[..share]);
        let blocks = |t: &[Token]| -> Vec<Vec<Token>> {
            t.chunks(BS as usize).map(<[Token]>::to_vec).collect()
        };
        let truth = lcp(&blocks(&a), &blocks(&b));
        let got = lcp(&seq(&a), &seq(&b));
        assert_eq!(
            got, truth,
            "overlap over hashes differs from the true prefix: a={a:?} b={b:?}"
        );
        nonzero += usize::from(truth > 0);
        partial += usize::from(truth > 0 && truth < na.min(nb));
    }
    assert!(
        nonzero > 500 && partial > 200,
        "generator too weak: {nonzero} nonzero, {partial} partial overlaps"
    );
}

/// Lean: `lcp_comm`, `lcp_self`, `lcp_append_self`.
#[test]
fn overlap_laws() {
    let mut rng = Rng(3);
    for _ in 0..500 {
        let (na, nb) = (1 + rng.below(8) as usize, 1 + rng.below(8) as usize);
        let a = seq(&tokens(&mut rng, na, 3));
        let b = seq(&tokens(&mut rng, nb, 3));
        assert_eq!(lcp(&a, &b), lcp(&b, &a));
        assert_eq!(lcp(&a, &a), a.len());
        let mut ext = a.clone();
        ext.extend_from_slice(&b);
        assert_eq!(lcp(&a, &ext), a.len());
    }
}

/// The same blocks in a different position, or after a different parent, get different sequence hashes. This is
/// the property that makes the chain a prefix identity and not a content hash: `overlap_sound` relies on it.
#[test]
fn same_block_after_different_parent_hashes_differently() {
    let block = [7u32, 8, 9, 10];
    let mk = |parent: [u32; 4]| {
        let mut t = parent.to_vec();
        t.extend_from_slice(&block);
        seq(&t)
    };
    let (a, b) = (mk([1, 2, 3, 4]), mk([1, 2, 3, 5]));
    assert_ne!(a[1], b[1]);
    assert_ne!(a[0], a[1]);
}
