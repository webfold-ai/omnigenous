//! The operator contract: `input_key` / `output_key` over **one shared storage**, and the
//! four-verb taxonomy.
//!
//! The shape is DataFlow's (OpenDCAI/DataFlow, Apache-2.0), taken as ideas only: an operator is a
//! named unit that declares the storage key it reads and the storage key it writes, and the
//! pipeline names which of four verbs it performs -- [`Verb::Generate`], [`Verb::Evaluate`],
//! [`Verb::Filter`], [`Verb::Refine`]. DataFlow counts its own operators by domain and verb in its
//! documentation; here the taxonomy is the type, not a runner.
//!
//! The storage rule is the point. An [`Operator`] is handed `&mut SharedStorage` at
//! [`Operator::apply`] and holds no rows of its own: everything it reads comes from the one store
//! the whole [`OperatorPipeline`] shares, and everything it writes stays there for the next
//! operator. [`SharedStorage`] counts reads per key, so a test can prove a stage actually read the
//! shared store rather than a private copy -- and a deliberately copying operator is caught by
//! the same count.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;

/// The four verbs an operator can perform. DataFlow's taxonomy, named as our type: an operator
/// that makes rows, scores them, drops them, or merges them is one of these, not a new kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verb {
    /// Make rows: a source, or a stage that expands one row into several.
    Generate,
    /// Compute a field on rows without adding or dropping any.
    Evaluate,
    /// Drop rows: keep the ones a predicate selects.
    Filter,
    /// Merge rows: several in, fewer out, the same information folded.
    Refine,
}

impl Verb {
    /// Every verb, in taxonomy order. The list is the closed set: a new verb is a change to the
    /// type, not a string.
    pub const ALL: [Verb; 4] = [Verb::Generate, Verb::Evaluate, Verb::Filter, Verb::Refine];

    /// The stable lowercase name used on the wire (a pipeline document's `verb:`) and in logs.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Verb::Generate => "generate",
            Verb::Evaluate => "evaluate",
            Verb::Filter => "filter",
            Verb::Refine => "refine",
        }
    }
}

impl fmt::Display for Verb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Verb {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        Verb::ALL.into_iter().find(|v| v.as_str() == name).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown operator verb {name:?}; the taxonomy is generate, evaluate, filter, refine"))
        })
    }
}

/// One store for a whole pipeline run: storage key -> rows, plus the read/write counters that make
/// "shared, not copied" measurable.
#[derive(Clone, Debug, Default)]
pub struct SharedStorage {
    rows: BTreeMap<String, Vec<String>>,
    reads: BTreeMap<String, usize>,
    writes: BTreeMap<String, usize>,
}

impl SharedStorage {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        SharedStorage::default()
    }

    /// Replace the rows under `key` and count one write. The rows of every other key are
    /// untouched -- this is one store with many keys, not one store per operator.
    pub fn put(&mut self, key: &str, rows: Vec<String>) {
        *self.writes.entry(key.to_string()).or_default() += 1;
        self.rows.insert(key.to_string(), rows);
    }

    /// Append one row under `key`, creating it if needed, and count one write.
    pub fn append(&mut self, key: &str, row: String) {
        *self.writes.entry(key.to_string()).or_default() += 1;
        self.rows.entry(key.to_string()).or_default().push(row);
    }

    /// Read the rows under `key`, counting the read. An absent key reads as empty and is still
    /// counted: an operator that names a key it never seeded is visible in the counter.
    pub fn read(&mut self, key: &str) -> Vec<String> {
        *self.reads.entry(key.to_string()).or_default() += 1;
        self.rows.get(key).cloned().unwrap_or_default()
    }

    /// The rows under `key` without counting a read -- for assertions and reporting.
    #[must_use]
    pub fn peek(&self, key: &str) -> &[String] {
        self.rows.get(key).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Whether anything has ever been written under `key`.
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        self.rows.contains_key(key)
    }

    /// Every key in the store, in order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.rows.keys().map(String::as_str)
    }

    /// How many times `key` was read through [`SharedStorage::read`].
    #[must_use]
    pub fn reads(&self, key: &str) -> usize {
        self.reads.get(key).copied().unwrap_or(0)
    }

    /// How many times `key` was written.
    #[must_use]
    pub fn writes(&self, key: &str) -> usize {
        self.writes.get(key).copied().unwrap_or(0)
    }
}

/// Why an operator or a pipeline refused to run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperatorError {
    /// The operator's input key was never written by an earlier stage.
    MissingInput {
        /// The operator's own name.
        operator: String,
        /// The key it asked for.
        key: String,
    },
    /// Two operators in one pipeline write the same key.
    DuplicateOutput {
        /// The operator whose output collides.
        operator: String,
        /// The shared key.
        key: String,
        /// The earlier operator that already writes it.
        first: String,
    },
}

impl fmt::Display for OperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OperatorError::MissingInput { operator, key } => {
                write!(f, "operator '{operator}': input key '{key}' was never written")
            }
            OperatorError::DuplicateOutput { operator, key, first } => {
                write!(f, "operator '{operator}': output key '{key}' is already written by '{first}'")
            }
        }
    }
}

impl std::error::Error for OperatorError {}

/// One unit of work over the shared storage.
///
/// An implementation names one input key and one output key and does its work in
/// [`Operator::apply`] against the storage it is handed. It owns no rows: a field holding a copy
/// of another stage's data is a bug the read counter exposes (the copy is written without a read
/// of the shared key).
pub trait Operator {
    /// The verb this operator performs: the marker the pipeline reads, and one of the four
    /// names the taxonomy defines.
    fn verb(&self) -> Verb;

    /// The operator's name, unique in a pipeline.
    fn name(&self) -> &str;

    /// The shared-storage key this operator reads.
    fn input_key(&self) -> &str;

    /// The shared-storage key this operator writes.
    fn output_key(&self) -> &str;

    /// Do the work. The only data available is `storage`.
    ///
    /// # Errors
    /// [`OperatorError`] when the input is absent or the output cannot be written.
    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError>;
}

/// An ordered set of operators over one [`SharedStorage`].
#[derive(Default)]
pub struct OperatorPipeline {
    operators: Vec<Box<dyn Operator>>,
    storage: SharedStorage,
}

impl OperatorPipeline {
    /// A pipeline over the given store (empty for a fresh one).
    #[must_use]
    pub fn new(storage: SharedStorage) -> Self {
        OperatorPipeline { operators: Vec::new(), storage }
    }

    /// Add an operator at the end of the order.
    pub fn push<O: Operator + 'static>(&mut self, operator: O) -> &mut Self {
        self.operators.push(Box::new(operator));
        self
    }

    /// The one store every operator reads and writes.
    #[must_use]
    pub fn storage(&self) -> &SharedStorage {
        &self.storage
    }

    /// The one store, mutably -- how a caller seeds the first key or inspects the result.
    pub fn storage_mut(&mut self) -> &mut SharedStorage {
        &mut self.storage
    }

    /// The verbs the pipeline performs, in order.
    #[must_use]
    pub fn verbs(&self) -> Vec<Verb> {
        self.operators.iter().map(|o| o.verb()).collect()
    }

    /// Run every operator in order against the one store.
    ///
    /// # Errors
    /// [`OperatorError`] from the first operator that refuses; the store keeps what ran before it.
    pub fn run(&mut self) -> Result<(), OperatorError> {
        let mut produced: BTreeMap<String, String> = BTreeMap::new();
        for operator in &self.operators {
            if let Some(first) = produced.get(operator.output_key()) {
                return Err(OperatorError::DuplicateOutput {
                    operator: operator.name().to_string(),
                    key: operator.output_key().to_string(),
                    first: first.clone(),
                });
            }
            operator.apply(&mut self.storage)?;
            produced.insert(operator.output_key().to_string(), operator.name().to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Writer {
        input: &'static str,
        output: &'static str,
    }

    impl Operator for Writer {
        fn verb(&self) -> Verb {
            Verb::Generate
        }

        fn name(&self) -> &str {
            "writer"
        }

        fn input_key(&self) -> &str {
            self.input
        }

        fn output_key(&self) -> &str {
            self.output
        }

        fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
            let rows = storage.read(self.input);
            storage.put(self.output, rows);
            Ok(())
        }
    }

    #[test]
    fn the_taxonomy_is_exactly_the_four_verbs() {
        let names: Vec<&str> = Verb::ALL.iter().map(|v| v.as_str()).collect();
        assert_eq!(names, vec!["generate", "evaluate", "filter", "refine"]);
        assert_eq!(Verb::ALL.len(), 4);
    }

    #[test]
    fn a_read_is_counted_and_a_peek_is_not() {
        let mut s = SharedStorage::new();
        s.put("k", vec!["a".into()]);
        assert_eq!(s.reads("k"), 0);
        let _ = s.peek("k");
        assert_eq!(s.reads("k"), 0);
        assert_eq!(s.read("k"), vec!["a".to_string()]);
        assert_eq!(s.reads("k"), 1);
        assert_eq!(s.writes("k"), 1);
    }

    #[test]
    fn an_absent_key_reads_empty_and_is_still_counted() {
        let mut s = SharedStorage::new();
        assert!(s.read("never").is_empty());
        assert_eq!(s.reads("never"), 1);
    }

    #[test]
    fn two_operators_may_not_write_one_key() {
        let mut p = OperatorPipeline::new(SharedStorage::new());
        p.storage_mut().put("seed", vec!["x".into()]);
        p.push(Writer { input: "seed", output: "out" });
        p.push(Writer { input: "seed", output: "out" });
        assert!(matches!(p.run(), Err(OperatorError::DuplicateOutput { .. })));
    }
}
