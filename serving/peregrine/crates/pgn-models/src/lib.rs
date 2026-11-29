//! pgn-models — the model architectures, runtime, training and data paths that used to live in
//! `modelfold` (`arch`, `runtime`, `train`, `data`, `pipeline`, `pipeline_numeric`, `causal`,
//! `text_embed`, `plant`). modelfold keeps the raw kernels (simt, quant, spectral, foldtrain,
//! countlm, cast, boost, ...); everything here composes them. The decision engine `auto` lives in
//! `verdict::auto`.
//!
//! Moved verbatim from webfold-ai/modelfold `4643b1d`: only `crate::<kernel>` paths became
//! `modelfold::<kernel>`, `crate::auto` became `verdict::auto`, and `crate::fnv1a32` became
//! `guardfold::guard::fnv1a32`. See `MOVES.md` in modelfold for the file ledger.

pub mod arch;
pub mod causal;
pub mod data;
pub mod pipeline;
pub mod pipeline_numeric;
pub mod plant;
pub mod runtime;
pub mod text_embed;
pub mod train;

/// The spectral lane — a position-aware embedding via `SpectralFold`.
pub use crate::arch::speclane::{agree, band_code, cosine, SpectralEmbed, SpectralLane};
/// Semantic storage — the surface-token position index built over `runtime::finder::ColdStore`.
pub use crate::runtime::finder::{ColdStore, ContinuationFinder};
pub use crate::arch::tokenlm::{TokenLM, TokenReader};
/// The DNA face — a fixed-order 2-bit rolling-register fold.
pub use crate::data::dna::{base_bits, DnaFold, DnaReader};
pub use crate::train::finetune::FoldAdapter;
pub use crate::train::crossmoment::{CrossEncoder, CrossMoment};
pub use crate::train::cca::{Cca, CcaEncoder, LdaEncoder};
pub use crate::train::ridgefold::{RidgeFold, RidgeStream};
pub use crate::runtime::registry::{
    ActionConfig, BoostConfig, FaceConfig, ModelRegistry, ModelSpec, NamedFaceConfig,
    RegistryConfig,
};
pub use crate::arch::foldnet::{FoldNet, RandomLayer};
pub use crate::train::foldjepa::{FoldJepa, FoldJepaReader};
/// The systematic-trading primitives.
pub use crate::runtime::market::{
    Bar, EquityFold, FeatureFold, ForecastHead, Moments, Pipeline, RiskModel, SignalModel,
};
/// The NautilusTrader import.
pub use crate::arch::nautilus::{
    Atr, BarBuilder, BarType, Bollinger, Ema, ReturnsFold, Rsi, Sma, TimeBarAggregator, Wilder,
};
/// The tabular interaction fold.
pub use crate::data::tabular::TabFold;
pub use crate::data::column::{Column, ColumnField};
