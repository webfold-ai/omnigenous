//! A decider: train it by folding, solve it once, ask it a question.
//!
//! The whole model is `(G, B)` - a [`webtrainer_core::GramShard`] - over the features of the labelled
//! examples. Training is the fold. There is no gradient, no epoch, no optimiser, and no second pass:
//! `shard.merge` is the update rule, and the read is one Cholesky.
//!
//! **Stages are shards.** Pre-train, mid-train and finetune are the same fold over different JSONL;
//! merging is componentwise `i64` addition, so the order the shards arrive in does not matter, and a
//! shard can be retracted exactly (`unfold`) when a corpus is revoked.
//!
//! # Why this is cheap
//!
//! The per-example cost is one pass of tokenisation plus `d²` integer multiply-adds, and it is paid
//! **once per example, ever** - the statistic is the state, so a later stage adds rows instead of
//! re-reading the corpus. The solve is one `d × d` Cholesky, independent of corpus size.

use std::collections::BTreeMap;

use webtrainer_core::GramShard;

/// Dimension of the hashed feature space, and the grid the features are quantised onto.
pub const D: usize = 512;
const NMAX: u32 = 127;

/// A trained decider: the folded statistic, the solved read, and the label vocabulary.
pub struct Decider {
    /// The sufficient statistic over the training rows.
    pub shard: GramShard,
    /// The labels, in index order.
    pub labels: Vec<String>,
    /// Solved read, row-major `[D, labels.len()]` in real units. Empty until [`Decider::solve`].
    pub weights: Vec<f64>,
}

/// FNV-1a over a byte window. A fixed function, so the feature space cannot drift with the corpus;
/// a learned codebook would be the `tokenizer` crate's job, and this is deliberately the cheap apex.
#[must_use]
pub fn ctx_hash(window: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in window {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// The features of one text: a bag of hashed byte contexts, quantised to the i8 grid.
#[must_use]
pub fn features(text: &str) -> Vec<i64> {
    let bytes = text.as_bytes();
    let mut counts = vec![0i64; D];
    for window in bytes.windows(3) {
        let h = ctx_hash(window) as usize;
        counts[h % D] += 1;
    }
    counts
        .into_iter()
        .map(|c| (c.min(i64::from(NMAX) / 8)) * 8)
        .collect()
}

impl Decider {
    /// An empty decider over the labels it will learn.
    #[must_use]
    pub fn new(labels: Vec<String>) -> Self {
        Self {
            shard: GramShard::zeros(D, labels.len(), NMAX),
            labels,
            weights: Vec::new(),
        }
    }

    /// Fold one labelled example in. `this` is the answer as-is; `not` is everything else.
    pub fn fold_example(&mut self, text: &str, label: &str) {
        let Some(idx) = self.labels.iter().position(|l| l == label) else {
            return;
        };
        let x = features(text);
        let mut y = vec![0i64; self.labels.len()];
        y[idx] = NMAX as i64;
        let shard = GramShard::from_quantized_codes(&x, &y, 1, D, self.labels.len(), NMAX);
        self.shard.merge(&shard);
    }

    /// Fold a whole OpenAI-format chat JSONL: one object per line, `messages` with the label as the
    /// assistant's content. The label vocabulary is discovered on the way in.
    pub fn train_jsonl(&mut self, jsonl: &str) {
        let mut rows: Vec<(String, String)> = Vec::new();
        let mut labels = self.labels.clone();
        for line in jsonl.lines().filter(|l| !l.trim().is_empty()) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let msgs = v.get("messages").and_then(|m| m.as_array());
            let Some(msgs) = msgs else { continue };
            let mut prompt = String::new();
            let mut answer: Option<String> = None;
            for m in msgs {
                let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                if role == "assistant" {
                    answer = Some(content.to_string());
                } else {
                    prompt.push_str(content);
                    prompt.push('\n');
                }
            }
            if let Some(a) = answer {
                if !labels.iter().any(|l| l == &a) {
                    labels.push(a.clone());
                }
                rows.push((prompt, a));
            }
        }
        if self.labels.is_empty() {
            self.labels = labels.clone();
            self.shard = GramShard::zeros(D, self.labels.len(), NMAX);
        }
        for (prompt, answer) in rows {
            self.fold_example(&prompt, &answer);
        }
    }

    /// Merge another shard in - a stage, a peer, or a corpus. Order-free and exact.
    pub fn merge(&mut self, other: &Self) {
        self.shard.merge(&other.shard);
    }

    /// Solve the read once. `ridge_ratio` is relative to the matrix's own scale.
    pub fn solve(&mut self, ridge_ratio: f64) {
        let d = self.shard.d;
        let k = self.shard.out_dim;
        // the ridge is relative to the matrix's own scale, so the absolute lambda the read takes is
        // `ratio * mean(diag)` - the law `fold_fit` uses, and the one the AlgoPerf arm verified.
        let mut diag = 0.0f64;
        for i in 0..d {
            diag += (self.shard.g[i * d + i] as f64) / (self.shard.rows.max(1) as f64);
        }
        let lam = ridge_ratio * diag / d as f64;
        let w = self.shard.solve_ridge(lam);
        let mut out = vec![0.0f64; d * k];
        for i in 0..d {
            for c in 0..k {
                out[i * k + c] = (w[i * k + c] as f64) / 4_294_967_296.0;
            }
        }
        self.weights = out;
    }

    /// The label this text is read as, with the whole score vector.
    #[must_use]
    pub fn predict(&self, text: &str) -> (String, Vec<f64>) {
        let x = features(text);
        let k = self.labels.len();
        let mut scores = vec![0.0f64; k];
        for c in 0..k {
            let mut acc = 0.0;
            for i in 0..x.len() {
                acc += (x[i] as f64) * self.weights[i * k + c];
            }
            scores[c] = acc;
        }
        let best = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        (self.labels.get(best).cloned().unwrap_or_default(), scores)
    }

    /// How many rows have been folded in.
    #[must_use]
    pub fn rows(&self) -> u64 {
        self.shard.rows
    }
}

/// A tiny corpus in the OpenAI chat shape, for the end-to-end test and the CLI's `--demo`.
#[must_use]
pub fn demo_jsonl() -> String {
    let mut s = String::new();
    let rows = [
        ("refund my invoice please", "billing"),
        ("charge on my card twice", "billing"),
        ("where is my refund", "billing"),
        ("the app crashed again", "bug"),
        ("error when i open the page", "bug"),
        ("it does not load", "bug"),
        ("how do i reset my password", "account"),
        ("cannot log in to my account", "account"),
        ("change my email address", "account"),
    ];
    for (text, label) in rows {
        s.push_str(&format!(
            r#"{{"messages":[{{"role":"user","content":"{text}"}},{{"role":"assistant","content":"{label}"}}]}}"#
        ));
        s.push('\n');
    }
    s
}

/// A stable view of the statistic, for comparisons in tests and receipts.
#[must_use]
pub fn state_digest(d: &Decider) -> (u64, BTreeMap<String, i64>) {
    let mut sums = BTreeMap::new();
    for (i, l) in d.labels.iter().enumerate() {
        let mut acc = 0i64;
        for r in 0..d.shard.d {
            acc = acc.wrapping_add(d.shard.g[r * d.shard.d + r])
                .wrapping_add(d.shard.b[r * d.shard.out_dim + i]);
        }
        sums.insert(l.clone(), acc);
    }
    (d.shard.rows, sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole product in one test: a corpus in the OpenAI chat shape goes in, a label comes out.
    #[test]
    fn trains_from_openai_jsonl_and_reads_a_label() {
        let mut d = Decider::new(Vec::new());
        d.train_jsonl(&demo_jsonl());
        assert_eq!(d.rows(), 9, "nine examples were folded");
        assert_eq!(d.labels.len(), 3, "three labels were discovered");
        d.solve(1e-3);

        let (label, scores) = d.predict("where is my refund");
        assert_eq!(label, "billing", "scores {scores:?}");
        let (label, scores) = d.predict("the app crashed when i open it");
        assert_eq!(label, "bug", "scores {scores:?}");
    }

    /// Stages are shards: folding the corpus in two halves and merging must equal folding it whole.
    #[test]
    fn stages_are_shards() {
        let all = demo_jsonl();
        let mut whole = Decider::new(Vec::new());
        whole.train_jsonl(&all);

        let lines: Vec<&str> = all.lines().collect();
        let (a, b) = lines.split_at(lines.len() / 2);
        let mut first = Decider::new(Vec::new());
        first.train_jsonl(&a.join("\n"));
        let mut second = Decider::new(Vec::new());
        second.train_jsonl(&b.join("\n"));
        first.merge(&second);

        assert_eq!(first.shard.g, whole.shard.g, "the merged G is not the whole G");
        assert_eq!(first.rows(), whole.rows());
    }
}
