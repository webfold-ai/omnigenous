//! peregrine-ng — the AI inference/serving engine extracted out of bedrock (2026-09-21).
//! `serve` (generation as the B/U streaming fold, over hashtrinity + modelfold) and `countlm`
//! (the byte-level fold-model, ported from modelfold::countlm) move together since serve's own
//! doc comment already frames them as the same substrate-application pair.

#![allow(unsafe_code)]

pub mod countlm;
pub mod serve;
