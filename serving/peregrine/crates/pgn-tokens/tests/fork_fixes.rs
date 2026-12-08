//! Regression tests for the changes this fork makes to the upstream token-block code (see crates/UPSTREAM.md).

use pgn_tokens::{
    PositionalLineageHash, Token, TokenBlockMmInfo, TokenBlockSequence, Tokens,
    hash_complete_blocks,
};

#[test]
fn plh_deserialize_rejects_mode_3() {
    let bad = "[192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]";
    assert!(serde_json::from_str::<PositionalLineageHash>(bad).is_err());
    // A valid hash still round-trips.
    let ok = PositionalLineageHash::new(7, Some(3), 300);
    let json = serde_json::to_string(&ok).unwrap();
    let back: PositionalLineageHash = serde_json::from_str(&json).unwrap();
    assert_eq!(back, ok);
    assert_eq!(back.position(), 300);
}

#[test]
fn extend_with_mm_keeps_supplied_placeholder_tokens() {
    let tokens: Vec<Token> = (1..=11).collect();
    let runs = [TokenBlockMmInfo {
        mm_hash: 99,
        offset: 2,
        length: 5,
    }];
    let batch =
        TokenBlockSequence::new_with_mm(Tokens::from(&tokens[..]), &runs, 4, Some(1)).unwrap();
    let mut grown = TokenBlockSequence::new(Tokens::default(), 4, Some(1));
    grown.extend_with_mm(&tokens, &runs).unwrap();
    assert_eq!(grown.tokens_at(0..11), batch.tokens_at(0..11));
    assert_eq!(grown.tokens_at(0..11).as_ref(), &tokens[..]);
    let hashes = |s: &TokenBlockSequence| {
        s.blocks()
            .iter()
            .map(|b| b.sequence_hash())
            .collect::<Vec<_>>()
    };
    assert_eq!(hashes(&grown), hashes(&batch));
}

#[test]
fn large_extend_matches_from_slice_and_is_linear() {
    let tokens: Vec<Token> = (0..131_072u32).collect();
    let started = std::time::Instant::now();
    let mut s = TokenBlockSequence::new(Tokens::default(), 16, Some(5));
    s.extend(Tokens::from(&tokens[..])).unwrap();
    let elapsed = started.elapsed();
    let direct = TokenBlockSequence::new(Tokens::from(&tokens[..]), 16, Some(5));
    assert_eq!(s.blocks().len(), direct.blocks().len());
    assert_eq!(
        s.blocks().last().unwrap().sequence_hash(),
        direct.blocks().last().unwrap().sequence_hash()
    );
    assert!(elapsed.as_secs() < 5, "extend took {elapsed:?}");
}

/// Known limitation, documented in UPSTREAM.md: neither the salt nor the PLH carries the block size, so a
/// 13-token text block and a 4-slot multimodal block can share block bytes. Callers that mix block sizes in one
/// index must put the block size in the salt.
#[test]
fn text_and_mm_blocks_collide_across_block_sizes_unless_salted() {
    let mut text = vec![0u32; 13];
    text[0] = 1;
    let t = hash_complete_blocks(&text, &[], 13, 7);
    let mm = [TokenBlockMmInfo {
        mm_hash: 0,
        offset: 0,
        length: 1,
    }];
    let m = hash_complete_blocks(&[0, 0, 0, 0], &mm, 4, 7);
    assert_eq!(
        t[0].block_hash, m[0].block_hash,
        "documents the shared-bytes case"
    );
    let m_salted = hash_complete_blocks(&[0, 0, 0, 0], &mm, 4, 7 ^ (4u64 << 32));
    assert_ne!(t[0].block_hash, m_salted[0].block_hash);
}
