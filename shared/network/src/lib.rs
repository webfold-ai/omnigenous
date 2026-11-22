//! psyche-network — P2P transport layer.
//!
//! Default (no features): re-exports `the ops stack::transport` types — the native TCP+TLS transport
//! with Ed25519 identity, gossip, and bastion. Zero iroh, zero tch.
//!
//! `legacy-iroh` feature: the full iroh-based implementation (backwards compatible).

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

#[cfg(feature = "legacy-iroh")]
mod legacy;
#[cfg(feature = "legacy-iroh")]
pub use legacy::*;
