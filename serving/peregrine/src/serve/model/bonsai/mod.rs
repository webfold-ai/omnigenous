//! The native Bonsai 2.5-27B device path: the weights as stored (PrismML PQ2_0) on the device,
//! in the rotated basis the checkpoint quantized them under — the Hadamard transform applied to
//! ACTIVATIONS around the ternary gemv, nothing de-rotated at load or at runtime. [`chart`] lays a
//! tensor out for the DP4A gemv straight off the file's bytes (a permutation, no arithmetic);
//! [`stored`] reads everything else; [`gpu`] is the chain.

#[cfg(feature = "gpu")]
pub mod chart;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod stored;
