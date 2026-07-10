//! webtrainer-net — the generic iroh transport every gossip-backed consumer in this ecosystem was
//! independently reimplementing: `fold/sangdb`'s `gossip.rs`, bedrock's
//! `bindings::mesh_policy::gossip::GossipAclStore`, bedrock's `OverlayEndpoint`/`bind-overlay`,
//! and `syndesi`'s `collab.rs` each had their own endpoint-bind + `MemoryLookup` address-book +
//! gossip-subscribe boilerplate. One shared dependency instead of five copies of the same setup.
//!
//! Deliberately NOT `shared/network` (`psyche-network`, this repo's OTHER network crate): that
//! crate hard-depends on `psyche-modeling`/`tch` (libtorch) in its own `Cargo.toml`, even for the
//! generic transport pieces — an inappropriate dependency for anything that isn't training a
//! tensor model (confirmed the hard way: depending on it from `syndesi` pulled in `torch-sys`'s
//! native build script, which fails without a system libtorch install).
//!
//! Storage (content-addressed chunking — `lorelake`) and proof-grounded log semantics
//! (`StreamGroups.lean`'s proven isolation/poison-containment — `sangdb`'s `Log`/`ConsumerGroup`)
//! stay in their own crates, now built ON this shared transport instead of each bootstrapping
//! their own endpoint. This crate is transport only — one responsibility, nothing about what the
//! bytes on the wire mean.
//!
//! The `MemoryLookup`-seeded-from-full-`EndpointAddr` pattern (not a network discovery protocol)
//! is the real fix bedrock's `mesh_policy` module doc found for iroh 1.0's `Minimal` preset having
//! no `address_lookup` by default: `iroh_gossip::Gossip::subscribe`'s bootstrap list only takes
//! bare `EndpointId`s, which under `Minimal` have nothing to resolve to a reachable address —
//! dialing hangs forever without this.

use bytes::Bytes;
use iroh::address_lookup::memory::MemoryLookup;
use iroh::endpoint::presets;
use iroh::{Endpoint, EndpointAddr, EndpointId, RelayMode, SecretKey};
use iroh_gossip::net::Gossip;
use iroh_gossip::proto::TopicId;
use tokio_stream::StreamExt;

#[derive(Debug)]
pub enum Error {
    Bind(String),
    Subscribe(String),
    Broadcast(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Bind(e) => write!(f, "webtrainer-net endpoint bind: {e}"),
            Error::Subscribe(e) => write!(f, "webtrainer-net gossip subscribe: {e}"),
            Error::Broadcast(e) => write!(f, "webtrainer-net gossip broadcast: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// Bind a fresh, dedicated-to-gossip local endpoint (the `Minimal` preset — start with nothing,
/// add exactly what's needed, matching bedrock's own `OverlayEndpoint` convention) with an
/// application-populated address book seeded from `bootstrap` (empty for the first node in a
/// fresh mesh — it then waits to be discovered rather than dialing out). Relay disabled:
/// direct/LAN P2P: a production tas-overlay deployment layers relay/NAT-traversal separately, on
/// TOP of this same primitive, not inside it.
pub async fn bind_with_bootstrap(bootstrap: &[EndpointAddr]) -> Result<Endpoint, Error> {
    let discovery = MemoryLookup::new();
    let endpoint = Endpoint::builder(presets::Minimal)
        .secret_key(SecretKey::generate())
        .relay_mode(RelayMode::Disabled)
        .clear_address_lookup()
        .address_lookup(discovery.clone())
        .alpns(vec![iroh_gossip::ALPN.to_vec()])
        .bind()
        .await
        .map_err(|e| Error::Bind(e.to_string()))?;
    discovery.add_endpoint_info(endpoint.addr());
    for addr in bootstrap {
        discovery.add_endpoint_info(addr.clone());
    }
    Ok(endpoint)
}

/// A gossip topic joined on a bound endpoint. Owns a background accept loop (handing every
/// incoming connection on `endpoint` to the gossip actor — safe because [`bind_with_bootstrap`]
/// dedicates the endpoint to gossip's ALPN only) and the topic subscription.
pub struct GossipTopic {
    sender: iroh_gossip::api::GossipSender,
    receiver: tokio::sync::Mutex<iroh_gossip::api::GossipReceiver>,
    _gossip: Gossip,
    _accept_task: tokio::task::JoinHandle<()>,
}

impl GossipTopic {
    /// Join `topic` on `endpoint`, bootstrapping via `bootstrap` (the `EndpointId`s of peers
    /// already resolvable through `endpoint`'s own address book — see [`bind_with_bootstrap`]).
    pub async fn join(endpoint: &Endpoint, topic: TopicId, bootstrap: Vec<EndpointId>) -> Result<Self, Error> {
        let gossip = Gossip::builder().spawn(endpoint.clone());

        let accept_endpoint = endpoint.clone();
        let accept_gossip = gossip.clone();
        let accept_task = tokio::spawn(async move {
            loop {
                let Some(incoming) = accept_endpoint.accept().await else { break };
                let Ok(conn) = incoming.await else { continue };
                let g = accept_gossip.clone();
                tokio::spawn(async move {
                    let _ = g.handle_connection(conn).await;
                });
            }
        });

        let topic_handle = gossip.subscribe(topic, bootstrap).await.map_err(|e| Error::Subscribe(e.to_string()))?;
        let (sender, receiver) = topic_handle.split();
        Ok(GossipTopic { sender, receiver: tokio::sync::Mutex::new(receiver), _gossip: gossip, _accept_task: accept_task })
    }

    /// Broadcast `data` to every peer on this topic.
    pub async fn broadcast(&self, data: Bytes) -> Result<(), Error> {
        self.sender.broadcast(data).await.map_err(|e| Error::Broadcast(e.to_string()))
    }

    /// The next message received on this topic — blocks until one arrives, or returns `None` if
    /// the topic closed. Only surfaces real `Event::Received` payloads; neighbor up/down/lagged
    /// events are consumed internally and not exposed, since every consumer built on this so far
    /// only needed the payload stream. A single isolated peer (no connected neighbors) does NOT
    /// see its own broadcast here — checked directly, not assumed (an earlier version of this doc
    /// claimed otherwise; that claim didn't survive a real test against a one-node topic).
    pub async fn recv(&self) -> Option<Bytes> {
        let mut receiver = self.receiver.lock().await;
        while let Some(event) = receiver.next().await {
            if let Ok(iroh_gossip::api::Event::Received(msg)) = event {
                return Some(msg.content);
            }
        }
        None
    }
}

/// A stable [`TopicId`] derived from any name — every consumer needed this (a "room"/board/rule-
/// namespace string → 32 gossip-topic bytes), so it lives here once rather than each
/// reimplementing its own. Not cryptographic (topic separation needs collision resistance for
/// gossip-swarm isolation, not adversarial hash security) — a real hash function (BLAKE3 via
/// `hashtrinity-crypto`) would pull in a dependency for one call; this keeps the crate's own
/// dependency list exactly the transport it needs, nothing else.
#[must_use]
pub fn topic_id_for(name: &str) -> TopicId {
    let mut state: u64 = 0xcbf29ce484222325; // FNV-1a offset basis
    for &b in name.as_bytes() {
        state ^= b as u64;
        state = state.wrapping_mul(0x100000001b3); // FNV-1a prime
    }
    let mut bytes = [0u8; 32];
    for (i, chunk) in bytes.chunks_mut(8).enumerate() {
        // splitmix64, seeded per-8-byte-lane from the FNV state, to fill all 32 bytes with
        // well-distributed bits rather than repeating the 8-byte FNV state four times over.
        let mut s = state.wrapping_add(i as u64).wrapping_mul(0x9E3779B97F4A7C15);
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D049BB133111EB);
        s ^= s >> 31;
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    TopicId::from_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topic_id_is_deterministic_and_name_specific() {
        assert_eq!(topic_id_for("room-a"), topic_id_for("room-a"));
        assert_ne!(topic_id_for("room-a"), topic_id_for("room-b"));
    }

    /// Real end-to-end proof: two real endpoints, a real gossip topic, a real broadcast — one
    /// peer's message reaches the other's `recv()`. The same shape `sangdb::gossip`'s own test and
    /// bedrock's `GossipAclStore` test each proved independently, now proven ONCE for the shared
    /// primitive they'll both build on.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_broadcast_from_one_peer_arrives_at_the_other() {
        let topic = topic_id_for("webtrainer-net-test-topic");

        let endpoint_a = bind_with_bootstrap(&[]).await.unwrap();
        let addr_a = endpoint_a.addr();
        let topic_a = GossipTopic::join(&endpoint_a, topic, vec![]).await.unwrap();

        let endpoint_b = bind_with_bootstrap(&[addr_a.clone()]).await.unwrap();
        let topic_b = GossipTopic::join(&endpoint_b, topic, vec![addr_a.id]).await.unwrap();

        // give the swarm membership layer time to form the direct neighbor link
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;

        topic_a.broadcast(Bytes::from_static(b"hello from peer A")).await.unwrap();

        let received = tokio::time::timeout(std::time::Duration::from_secs(10), topic_b.recv()).await.expect("no message within 10s").unwrap();
        assert_eq!(received, Bytes::from_static(b"hello from peer A"));
    }

    /// A single isolated peer (no bootstrap, no neighbors) does NOT see its own broadcast — a
    /// real, checked property, not an assumption: an earlier version of `recv`'s doc claimed
    /// gossip always echoes a peer's own broadcasts back to it, based on `sangdb::gossip`'s own
    /// doc comment; this test is what disproved that as a universal claim (the echo `sangdb`
    /// observed was almost certainly through a real, connected 2-node swarm — see the ABOVE test
    /// for that shape — not a property of gossip in isolation).
    #[tokio::test(flavor = "multi_thread")]
    async fn an_isolated_peer_with_no_neighbors_does_not_see_its_own_broadcast() {
        let topic = topic_id_for("webtrainer-net-isolated-test-topic");
        let endpoint = bind_with_bootstrap(&[]).await.unwrap();
        let gossip_topic = GossipTopic::join(&endpoint, topic, vec![]).await.unwrap();

        gossip_topic.broadcast(Bytes::from_static(b"nobody to hear this")).await.unwrap();

        let result = tokio::time::timeout(std::time::Duration::from_secs(2), gossip_topic.recv()).await;
        assert!(result.is_err(), "an isolated peer must not receive its own broadcast back with no neighbors to route it");
    }
}
