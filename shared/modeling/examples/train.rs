//! The distributed-training example that lived here drove the PyTorch trainer that was
//! deleted from `peregrine-modeling` (`docs/OVERLAP-INDEX.md` section 1.1: "the PyTorch path
//! goes; the harness calls the Rust core"). It cannot be repaired against types that no
//! longer exist. Training now runs through the Rust core - `apeiron`'s exact backward pass
//! over the engine's own tape plus `webtrainer-core`'s order-free gradient exchange - which
//! carries its own tests.
//!
//! This tombstone keeps the example target compiling, so the removal stays visible.

fn main() {
    eprintln!(
        "the PyTorch training example was removed with the legacy trainer; \
         see docs/OVERLAP-INDEX.md section 1.1 and the Rust core in apeiron/webtrainer-core"
    );
}
