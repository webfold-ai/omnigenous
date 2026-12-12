//! peregrine-network — P2P transport layer.
//!
//! Re-exports `transport` types: the native TCP+TLS transport with Ed25519 identity,
//! gossip, and bastion. Zero iroh, zero tch. The legacy iroh/tch network path was part
//! of the legacy client path and is deleted.

pub use bytes::Bytes;
pub use transport::bastion::{BastionAccess, Direction, GrantInfo, NullRecorder, SessionRecorder};
pub use transport::gossip::{
    bind_with_bootstrap, decode_message, encode_message, topic_id_for, GossipBus, GossipError,
    GossipMessage, GossipTopic, TopicId,
};
pub use transport::native::NativeEndpoint;
pub use transport::{BiStream, BoxFuture, Connection, PeerAddr, PeerId, Transport};
