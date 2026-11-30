//! Native spinor adapter checkpoints. The [`arloop`] module handles the ordered
//! exterior-algebra adapter for ARLoop-1.2B. The functions here retain the
//! two-visit SmolLM2-135M-Instruct checkpoint format.
//!
//! For SmolLM2, call `verify_base` once when opening the frozen model. At the end of a fit,
//! call `save(path, &mixer::NAMES, mixer.tensors())`. In a fresh process,
//! `load(path, &mixer::NAMES)` returns the parameters for
//! `Mixer::new(576, 32, params, matrix_muon)`. Optimizer state belongs to the
//! training receipt. Generation needs just these tensors and the pinned base.

use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use tempfile::NamedTempFile;

pub mod arloop;

const SPEC: &str = include_str!("spinor_checkpoint/smollm2-instruct.json");
type Field = (&'static str, &'static [usize]);

// Matrices are output-by-input in row-major order. The last value has rank zero.
const FIELDS: [Field; 12] = [
    ("mixer.theta.weight", &[32, 576]),
    ("mixer.gate.weight", &[32, 576]),
    ("mixer.v.weight", &[64, 576]),
    ("mixer.q.weight", &[64, 576]),
    ("mixer.out.weight", &[576, 32]),
    ("mixer.theta.bias", &[32]),
    ("mixer.gate.bias", &[32]),
    ("mixer.v.bias", &[64]),
    ("mixer.q.bias", &[64]),
    ("mixer.norm.weight", &[576]),
    ("mixer.norm.bias", &[576]),
    ("revisit", &[]),
];

fn invalid(message: impl Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

fn spec() -> io::Result<Value> {
    serde_json::from_str(SPEC).map_err(invalid)
}

// Resolve each role by name so two equal-shaped projections cannot be swapped
// by a change to the caller's parameter order.
fn fields_for(names: &[&str]) -> io::Result<Vec<Field>> {
    if names.len() != FIELDS.len() {
        return Err(invalid("expected all twelve spinor parameter names"));
    }
    let mut seen = HashSet::new();
    let mut fields = Vec::with_capacity(names.len());
    for &name in names {
        if !seen.insert(name) {
            return Err(invalid(format!("duplicate spinor parameter {name}")));
        }
        let field = FIELDS
            .iter()
            .copied()
            .find(|(key, _)| key.strip_prefix("mixer.").unwrap_or(key) == name);
        fields.push(field.ok_or_else(|| invalid(format!("unknown spinor parameter {name}")))?);
    }
    Ok(fields)
}

/// Verify the on-disk pretrained weights, configuration and tokenizer files.
/// The model and its tokenizer are streamed without loading either into RAM.
pub fn verify_base(directory: &Path) -> io::Result<()> {
    let expected = spec()?;
    let files = expected["base"]
        .as_object()
        .ok_or_else(|| invalid("missing base hashes"))?;
    for (name, digest) in files {
        let path = directory.join(name);
        let mut file = File::open(&path).map_err(|error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
        let mut sha = Sha256::new();
        io::copy(&mut file, &mut sha)?;
        let actual = format!("{:x}", sha.finalize());
        if Some(actual.as_str()) != digest.as_str() {
            return Err(invalid(format!("SHA-256 mismatch for {}", path.display())));
        }
    }
    Ok(())
}

/// Publish one complete inference checkpoint without overwriting an earlier fit.
pub fn save(path: &Path, names: &[&str], params: &[Vec<f32>]) -> io::Result<()> {
    let fields = fields_for(names)?;
    let slices: Vec<_> = params.iter().map(Vec::as_slice).collect();
    let metadata = HashMap::from([("spec".to_owned(), SPEC.trim().to_owned())]);
    save_fields(path, &fields, &slices, metadata)
}

fn save_fields(
    path: &Path,
    fields: &[Field],
    params: &[&[f32]],
    metadata: HashMap<String, String>,
) -> io::Result<()> {
    if params.len() != fields.len() {
        return Err(invalid("wrong spinor tensor count"));
    }
    let mut buffers = Vec::with_capacity(fields.len());
    for (&(key, shape), &values) in fields.iter().zip(params) {
        if values.len() != shape.iter().product::<usize>() {
            return Err(invalid(format!("wrong size for {key}")));
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid(format!("non-finite value in {key}")));
        }
        buffers.push(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
    }
    let mut views = Vec::with_capacity(fields.len());
    for (&(key, shape), bytes) in fields.iter().zip(&buffers) {
        let view = TensorView::new(Dtype::F32, shape.to_vec(), bytes).map_err(invalid)?;
        views.push((key, view));
    }
    let bytes = serialize(views, &Some(metadata)).map_err(invalid)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = NamedTempFile::new_in(parent)?;
    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(path).map_err(|error| error.error)?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

/// Load finite FP32 parameters in the caller's requested role order.
/// Accepts the metadata and tensor ranks written by the original Python driver.
pub fn load(path: &Path, names: &[&str]) -> io::Result<Vec<Vec<f32>>> {
    let fields = fields_for(names)?;
    let (_, params) = load_fields(path, &fields, |metadata| {
        let stored = metadata
            .get("spec")
            .ok_or_else(|| invalid("spinor checkpoint has no model specification"))?;
        if serde_json::from_str::<Value>(stored).map_err(invalid)? != spec()? {
            return Err(invalid(
                "spinor checkpoint specifies a different base or architecture",
            ));
        }
        Ok(())
    })?;
    Ok(params)
}

fn load_fields<T>(
    path: &Path,
    fields: &[Field],
    parse_metadata: impl FnOnce(&HashMap<String, String>) -> io::Result<T>,
) -> io::Result<(T, Vec<Vec<f32>>)> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut prefix = [0_u8; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    let payload_len: usize = fields
        .iter()
        .map(|(_, dims)| dims.iter().product::<usize>() * 4)
        .sum();
    // The 100 MB limit comes from safetensors. Check the expected payload before
    // reading so selecting a base weight shard never allocates the entire file.
    if header_len > 100_000_000 || header_len.checked_add(8 + payload_len as u64) != Some(file_len)
    {
        return Err(invalid("unexpected spinor header or payload size"));
    }
    let mut bytes = prefix.to_vec();
    file.take(file_len - 8 + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != file_len {
        return Err(invalid("checkpoint size changed during read"));
    }
    let (header_len, header) = SafeTensors::read_metadata(&bytes).map_err(invalid)?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or_else(|| invalid("spinor checkpoint has no metadata"))?;
    let parsed = parse_metadata(metadata)?;
    let tensors = header.tensors();
    if tensors.len() != fields.len() {
        return Err(invalid("wrong number of tensors in spinor checkpoint"));
    }
    let payload = &bytes[8 + header_len..];
    let mut params = Vec::with_capacity(fields.len());
    for &(key, shape) in fields {
        let info = tensors
            .get(key)
            .ok_or_else(|| invalid(format!("missing {key}")))?;
        if info.dtype != Dtype::F32 || info.shape.as_slice() != shape {
            return Err(invalid(format!("wrong dtype or rank/shape for {key}")));
        }
        let (start, end) = info.data_offsets;
        let mut values = Vec::with_capacity((end - start) / 4);
        for word in payload[start..end].chunks_exact(4) {
            let v = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            if !v.is_finite() {
                return Err(invalid(format!("non-finite value in {key}")));
            }
            values.push(v);
        }
        params.push(values);
    }
    Ok((parsed, params))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn names() -> Vec<&'static str> {
        FIELDS
            .iter()
            .map(|(key, _)| key.strip_prefix("mixer.").unwrap_or(key))
            .collect()
    }

    fn parameters() -> Vec<Vec<f32>> {
        FIELDS
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| {
                (0..shape.iter().product::<usize>())
                    .map(|j| (i * 100_000 + j) as f32 + 0.125)
                    .collect()
            })
            .collect()
    }

    fn rewrite_header(path: &Path, change: impl FnOnce(&mut Value)) -> io::Result<()> {
        let old = fs::read(path)?;
        let (old_len, _) = SafeTensors::read_metadata(&old).map_err(invalid)?;
        let mut header: Value = serde_json::from_slice(&old[8..8 + old_len]).map_err(invalid)?;
        change(&mut header);
        let mut text = serde_json::to_vec(&header).map_err(invalid)?;
        text.resize(text.len().div_ceil(8) * 8, b' ');
        let mut file = File::create(path)?;
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(&text)?;
        file.write_all(&old[8 + old_len..])
    }

    #[test]
    fn round_trip_preserves_roles_ranks_and_first_published_file() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("spinor.safetensors");
        let mut roles = names();
        let mut params = parameters();
        save(&path, &roles, &params)?;
        let raw = fs::read(&path)?;
        let archive = SafeTensors::deserialize(&raw).map_err(invalid)?;
        assert_eq!(archive.len(), 12);
        for (key, shape) in FIELDS {
            let tensor = archive.tensor(key).map_err(invalid)?;
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.dtype(), Dtype::F32);
        }
        roles.reverse();
        params.reverse();
        assert_eq!(load(&path, &roles)?, params);
        params[0][0] += 1.0;
        assert_eq!(
            save(&path, &roles, &params).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&path)?, raw);
        Ok(())
    }

    #[test]
    fn rejects_misbound_metadata_and_scalar_with_vector_rank() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("spinor.safetensors");
        let roles = names();
        save(&path, &roles, &parameters())?;
        let original = fs::read(&path)?;
        rewrite_header(&path, |header| {
            let mut wrong = spec().unwrap();
            wrong["base"]["model.safetensors"] = "another model".into();
            header["__metadata__"]["spec"] = wrong.to_string().into();
        })?;
        assert!(
            load(&path, &roles)
                .unwrap_err()
                .to_string()
                .contains("different base")
        );
        fs::write(&path, original)?;
        rewrite_header(&path, |header| {
            header["revisit"]["shape"] = serde_json::json!([1])
        })?;
        assert!(
            load(&path, &roles)
                .unwrap_err()
                .to_string()
                .contains("revisit")
        );
        Ok(())
    }

    #[test]
    fn rejects_duplicate_roles_and_nonfinite_weights_before_publish() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("spinor.safetensors");
        let mut roles = names();
        let mut params = parameters();
        params[11][0] = f32::NAN;
        assert!(save(&path, &roles, &params).is_err());
        params[11][0] = 0.0;
        roles[1] = roles[0];
        assert!(save(&path, &roles, &params).is_err());
        assert!(!path.exists());
        Ok(())
    }
}
