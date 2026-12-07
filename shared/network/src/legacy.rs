//! peregrine-network — P2P transport layer.
//!
//! Default (no features): re-exports `transport` types — the native TCP+TLS transport
//! with Ed25519 identity, gossip, and bastion. Zero iroh, zero tch.
//!
//! `legacy-iroh` feature: the full iroh-based implementation (backwards compatible). This is
//! the original Peregrine network stack built on iroh QUIC + iroh-gossip + iroh-blobs.

#![cfg_attr(not(feature = "legacy-iroh"), allow(unused_imports))]

// ── Native mode (default): re-export transport ──────────────────────────
#[cfg(not(feature = "legacy-iroh"))]
pub use bytes::Bytes;
#[cfg(not(feature = "legacy-iroh"))]
pub use transport::bastion::{BastionAccess, Direction, GrantInfo, NullRecorder, SessionRecorder};
#[cfg(not(feature = "legacy-iroh"))]
pub use transport::gossip::{
    bind_with_bootstrap, decode_message, encode_message, topic_id_for, GossipBus, GossipError,
    GossipMessage, GossipTopic, TopicId,
};
#[cfg(not(feature = "legacy-iroh"))]
pub use transport::native::NativeEndpoint;
#[cfg(not(feature = "legacy-iroh"))]
pub use transport::{BiStream, BoxFuture, Connection, PeerAddr, PeerId, Transport};

// ── Legacy iroh mode ─────────────────────────────────────────────────────────────
#[cfg(feature = "legacy-iroh")]
mod legacy;
#[cfg(feature = "legacy-iroh")]
pub use legacy::*;
