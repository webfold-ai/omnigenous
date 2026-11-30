//! Inference weights for the ordered exterior-algebra spinor on ARLoop-1.2B.
//! The eight complex exterior states use three learned, row-major FP32 matrices.

use super::{Field, invalid, load_fields, save_fields};
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub const DONOR: &str = "osunlp/ARLoop-1.2B";
pub const REVISION: &str = "a29f310ac46646edf5c462425dc546b2ce7ea985";
const FORMAT: &str = "webtrainer-ordered-exterior-arloop-v1";
const FIELDS: [Field; 3] = [
    ("spinor.writer.weight", &[48, 2048]),
    ("spinor.query.weight", &[112, 2048]),
    ("spinor.out.weight", &[2048, 8]),
];

/// Three learned matrices in row-major order and the step that produced them.
pub struct Checkpoint {
    pub step: u64,
    pub writer: Vec<f32>,
    pub query: Vec<f32>,
    pub out: Vec<f32>,
}

/// Atomically publish the three learned matrices and the completed optimizer step.
pub fn save(path: &Path, step: u64, writer: &[f32], query: &[f32], out: &[f32]) -> io::Result<()> {
    let metadata = HashMap::from([
        ("format".to_owned(), FORMAT.to_owned()),
        ("base_model".to_owned(), DONOR.to_owned()),
        ("base_revision".to_owned(), REVISION.to_owned()),
        ("step".to_owned(), step.to_string()),
    ]);
    save_fields(path, &FIELDS, &[writer, query, out], metadata)
}

/// Restore the matrices by name and require the exact donor and adapter geometry.
pub fn load(path: &Path) -> io::Result<Checkpoint> {
    let (step, params) = load_fields(path, &FIELDS, |metadata| {
        for (key, value) in [
            ("format", FORMAT),
            ("base_model", DONOR),
            ("base_revision", REVISION),
        ] {
            if metadata.get(key).map(String::as_str) != Some(value) {
                return Err(invalid(format!("ARLoop checkpoint mismatch for {key}")));
            }
        }
        metadata
            .get("step")
            .ok_or_else(|| invalid("missing optimizer step"))?
            .parse::<u64>()
            .map_err(invalid)
    })?;
    let [writer, query, out]: [Vec<f32>; 3] = params
        .try_into()
        .map_err(|_| invalid("expected writer, query and output matrices"))?;
    Ok(Checkpoint {
        step,
        writer,
        query,
        out,
    })
}
