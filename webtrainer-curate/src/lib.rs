//! Training-side curation for the Auto engine: pick which recorded witnesses are worth training on,
//! and close the curate -> fold in -> measure loop. The engine itself (`autofold`) does not depend
//! on any of this.

pub mod pretrain_curate;
pub mod recursive_sft;
pub mod sft_curate;
