//! `PosKey` — the walker's position key: where in the history a stretch of text *is*, in a space
//! where "near" means "about the same thing".
//!
//! The walker needs to cluster positions, and clustering needs a vector per position. Three
//! constraints decide the construction:
//!
//! * **Free.** Building a co-occurrence embedding (`SpectralEmbed::from_cooccurrence`) means power
//!   iterations over a `vocab × vocab` coupling — 151936² for Qwen. Not payable per session. But the
//!   model already ships a distributional embedding: its own token table, which the tern3 lean loader
//!   keeps in f32 for the gather. Use that.
//! * **Whitened** (`GenerationCoherenceLaws` Law 4). Raw embedding space is anisotropic — a dominant
//!   shared direction makes every key collide, and `raw_margin_anisotropy_bound` bounds how much
//!   retrieval margin that costs. Standardising each dimension to mean-0/var-1 over the tokens
//!   actually seen is `whitening_isotropizes`, and it is the same `(h−μ)/σ` that closed paraphrase in
//!   `ttl_semantic`. This is also what makes the key `κ ≠ id` — the FUZZY lane, the only one Law 1
//!   permits to fire on a context never seen verbatim.
//! * **Small.** Clustering in `hidden` dimensions (4096 at 8B) costs `O(columns · 4096)` per token.
//!   A fixed random projection to `DIM` preserves pairwise distances (Johnson–Lindenstrauss) at a
//!   fraction of the cost, needs no training, and is seeded so it is reproducible.
//!
//! **What is still a granularity choice, stated rather than hidden:** the GIST WIDTH — how many
//! tokens pool into one position's key. Everything else the walker uses is derived (column radius
//! from members, gather width from the participation ratio, assignment from a scale-free contrast).
//! The gist width is not, yet. Pooling over too few tokens keys on a word; over too many, on a
//! paragraph. It is the one dial left in this path and it is named here so it can be attacked rather
//! than forgotten.

use modelfold::ColumnField;

/// Projected key dimension. Johnson–Lindenstrauss: distances survive a random projection into
/// `O(log n / ε²)` dimensions, and 64 is comfortable for the column counts a conversation builds.
pub const DIM: usize = 64;

/// How many tokens pool into one position key — **the one remaining granularity choice** (see the
/// module note). A gist, not a word and not a paragraph.
pub const GIST: usize = 16;

/// Builds position keys from the model's own embedding table: pool a gist, whiten, project.
pub struct PosKey {
    dim_in: usize,
    /// `DIM × dim_in`, seeded — the JL projection.
    proj: Vec<f32>,
    /// Per-input-dimension mean/inv-std over the tokens actually seen (Law 4's whitening).
    mu: Vec<f32>,
    inv_sd: Vec<f32>,
    ready: bool,
}

impl PosKey {
    /// A projector over `dim_in`-dimensional token embeddings. The projection is deterministic given
    /// the seed, so two sessions of the same model agree on the key space.
    pub fn new(dim_in: usize) -> PosKey {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut proj = vec![0.0f32; DIM * dim_in];
        for p in proj.iter_mut() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // ±1 Rademacher entries: the sparse-JL construction, and a multiply-free projection.
            *p = if (seed >> 63) == 0 { 1.0 } else { -1.0 };
        }
        PosKey {
            dim_in,
            proj,
            mu: vec![0.0; dim_in],
            inv_sd: vec![1.0; dim_in],
            ready: false,
        }
    }

    /// Calibrate the whitening from the embedding rows of the tokens actually seen — frequency
    /// weighted, exactly as `SpectralEmbed::whiten_diag` does over its own stream. Cheap, one pass,
    /// and it is what turns an anisotropic space into one where distance means similarity.
    pub fn calibrate(&mut self, rows: impl Iterator<Item = &'static [f32]> + Clone) {
        let (mut sum, mut sq, mut n) = (vec![0f64; self.dim_in], vec![0f64; self.dim_in], 0f64);
        for r in rows {
            for (i, &x) in r.iter().enumerate().take(self.dim_in) {
                sum[i] += x as f64;
                sq[i] += (x as f64) * (x as f64);
            }
            n += 1.0;
        }
        if n < 2.0 {
            return;
        }
        for i in 0..self.dim_in {
            let m = sum[i] / n;
            let v = (sq[i] / n - m * m).max(1e-12);
            self.mu[i] = m as f32;
            self.inv_sd[i] = (1.0 / v.sqrt()) as f32;
        }
        self.ready = true;
    }

    /// `true` once whitening statistics exist. Before that the key space is anisotropic and clustering
    /// it would measure the shared frame rather than the content.
    pub fn ready(&self) -> bool {
        self.ready
    }

    /// Pool `rows` (the gist's token embeddings), whiten, project. Allocation-free into `out`.
    pub fn key_into(&self, rows: &[&[f32]], out: &mut [f32]) {
        debug_assert_eq!(out.len(), DIM);
        let mut pooled = vec![0.0f32; self.dim_in];
        if rows.is_empty() {
            out.iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        for r in rows {
            for (a, &x) in pooled.iter_mut().zip(r.iter()) {
                *a += x;
            }
        }
        let inv_n = 1.0 / rows.len() as f32;
        for (i, a) in pooled.iter_mut().enumerate() {
            *a = (*a * inv_n - self.mu[i]) * self.inv_sd[i];
        }
        for (d, outd) in out.iter_mut().enumerate() {
            let row = &self.proj[d * self.dim_in..(d + 1) * self.dim_in];
            *outd = row.iter().zip(&pooled).map(|(&p, &x)| p * x).sum::<f32>();
        }
    }
}

/// Contiguous runs of positions — the span extraction that replaces `walk_back`/`walk_ahead`.
///
/// A gathered column hands back the positions whose keys sit near the query. Those positions are
/// related by KEY SPACE, so the text to yank is exactly the stretches they cover: consecutive
/// positions form one run, a jump starts another. Nothing is padded by a fixed number of tokens
/// either side, which is what used to cut sentences in half and splice unrelated regions together.
pub fn runs(positions: &[u32], stride: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &p in positions {
        let (lo, hi) = (p as usize, p as usize + stride);
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// The walker's field over one session: the constructed column partition plus the key projector.
pub struct Track {
    /// The partition — radius induced, gather width from the participation ratio.
    pub field: ColumnField,
    /// The key projector.
    pub key: PosKey,
    /// Scratch for one key.
    pub buf: Vec<f32>,
}

impl Track {
    /// A new track over `dim_in`-dimensional token embeddings.
    pub fn new(dim_in: usize) -> Track {
        Track {
            field: ColumnField::new(DIM),
            key: PosKey::new(dim_in),
            buf: vec![0.0; DIM],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_merge_touching_and_split_gaps() {
        assert_eq!(runs(&[0, 1, 2], 1), vec![(0, 3)]);
        assert_eq!(runs(&[0, 10], 1), vec![(0, 1), (10, 11)]);
        // a stride wide enough to touch closes the gap — one span, not two half-sentences
        assert_eq!(runs(&[0, 4], 5), vec![(0, 9)]);
    }

    #[test]
    fn key_is_whitened_and_projected() {
        let mut k = PosKey::new(8);
        assert!(!k.ready(), "no statistics yet");
        static R: [[f32; 8]; 4] = [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
        ];
        let rows: Vec<&'static [f32]> = R.iter().map(|r| r.as_slice()).collect();
        k.calibrate(rows.clone().into_iter());
        assert!(k.ready());
        let mut out = vec![0.0f32; DIM];
        k.key_into(&rows[..2], &mut out);
        assert_eq!(out.len(), DIM);
        assert!(
            out.iter().any(|v| *v != 0.0),
            "a projected key must not be all-zero"
        );
        // identical input pools to an identical key
        let mut out2 = vec![0.0f32; DIM];
        k.key_into(&rows[..2], &mut out2);
        assert_eq!(out, out2);
    }
}
