//! psyche-network — P2P transport layer.
//!
//! Default (no features): re-exports `the ops stack::transport` types — the native TCP+TLS transport
//! with Ed25519 identity, gossip, and bastion. Zero iroh, zero tch.
//!
//! `legacy-iroh` feature: the full iroh-based implementation (backwards compatible). This is
//! the original Psyche network stack built on iroh QUIC + iroh-gossip + iroh-blobs.

#![cfg_attr(not(feature = "legacy-iroh"), allow(unused_imports))]

// ── Native mode (default): re-export the ops stack::transport ──────────────────────────
#[cfg(not(feature = "legacy-iroh"))]
pub use the ops stack::transport::{
    PeerId, PeerAddr, BiStream, Connection, Transport, BoxFuture,
};
#[cfg(not(feature = "legacy-iroh"))]
pub use the ops stack::transport::native::NativeEndpoint;
#[cfg(not(feature = "legacy-iroh"))]
pub use the ops stack::transport::gossip::{
    GossipBus, GossipTopic, GossipMessage, GossipError, TopicId,
    topic_id_for, encode_message, decode_message,
    bind_with_bootstrap,
};
#[cfg(not(feature = "legacy-iroh"))]
pub use the ops stack::transport::bastion::{
    BastionAccess, SessionRecorder, NullRecorder, Direction, GrantInfo,
};
#[cfg(not(feature = "legacy-iroh"))]
pub use bytes::Bytes;

// ── Legacy iroh mode ─────────────────────────────────────────────────────────────
#[cfg(feature = "legacy-iroh")]
mod legacy;
#[cfg(feature = "legacy-iroh")]
pub use legacy::*;
