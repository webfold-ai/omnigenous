//! Load native weight batches from a verified Caretaker snapshot. Keep the
//! trusted reader executable in executor configuration, outside job input.
use serde::Serialize;
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    process::{Command, Stdio},
};

/// Independent expected identity from the authorized model manifest.
#[derive(Clone, Debug)]
pub struct WeightSpec {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub sha256: String,
}
/// Data suitable for a dataset run item's modelLoad field in Nexus.
/// This is evidence reported by the executor, never a credential.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadReceipt {
    format: &'static str,
    object_sha256: String,
    index_sha256: String,
    tensor_sha256: String,
    dtype: String,
    bytes: usize,
    name: String,
    shape: Vec<usize>,
}
/// Byte-exact CPU storage in manifest order. No implicit quantization.
pub struct Weights {
    pub bytes: Vec<u8>,
    pub receipts: Vec<LoadReceipt>,
}
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid or unauthenticated weight batch",
    )
}
fn pin(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
impl WeightSpec {
    fn length(&self) -> io::Result<usize> {
        if self.name.is_empty()
            || self.name.len() > 256
            || self.name.chars().any(char::is_control)
            || !pin(&self.sha256)
            || self.shape.len() > 32
        {
            return Err(invalid());
        }
        let width = match self.dtype.as_str() {
            "F32" => 4usize,
            "BF16" | "F16" => 2,
            _ => return Err(invalid()),
        };
        self.shape.iter().try_fold(width, |n, &dim| {
            n.checked_mul(dim).filter(|&x| x > 0).ok_or_else(invalid)
        })
    }
}
/// Read a batch with the native iotaDB reader. The worker supervisor owns
/// the process deadline. The reader must be a trusted absolute path.
/// Do not pass a staged file path or bearer token on the command line.
pub fn restore(
    reader: &Path,
    snapshot: File,
    object: &str,
    index: &str,
    specs: &[WeightSpec],
) -> io::Result<Weights> {
    if !reader.is_absolute()
        || !snapshot.metadata()?.is_file()
        || !pin(object)
        || !pin(index)
        || !(1..=64).contains(&specs.len())
    {
        return Err(invalid());
    }
    let mut cmd = Command::new(reader);
    cmd.env_clear()
        .stdin(snapshot)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .arg(object)
        .arg(index);
    let mut total = 0usize;
    let mut names = std::collections::BTreeSet::new();
    let mut receipts = Vec::new();
    for spec in specs {
        let bytes = spec.length()?;
        if !names.insert(&spec.name) {
            return Err(invalid());
        }
        total = total
            .checked_add(bytes)
            .filter(|&n| n <= 256 * 1024 * 1024)
            .ok_or_else(invalid)?;
        cmd.arg(&spec.name)
            .arg(&spec.dtype)
            .arg(
                spec.shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .arg(&spec.sha256);
        receipts.push(LoadReceipt {
            format: "tensorizer-v1",
            object_sha256: object.into(),
            index_sha256: index.into(),
            tensor_sha256: spec.sha256.clone(),
            dtype: spec.dtype.clone(),
            bytes,
            name: spec.name.clone(),
            shape: spec.shape.clone(),
        });
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(total + 1).map_err(|_| invalid())?;
    let mut child = cmd.spawn()?;
    let read = child
        .stdout
        .take()
        .ok_or_else(invalid)?
        .take(total as u64 + 1)
        .read_to_end(&mut bytes);
    if read.is_err() || bytes.len() != total {
        let _ = child.kill();
        let _ = child.wait();
        return Err(invalid());
    }
    if !child.wait()?.success() {
        return Err(invalid());
    }
    let mut pos = 0;
    for receipt in &receipts {
        let end = pos + receipt.bytes;
        let digest = peregrine_core::sha256(&bytes[pos..end]);
        if digest
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
            != receipt.tensor_sha256
        {
            return Err(invalid());
        }
        pos = end;
    }
    Ok(Weights { bytes, receipts })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_bad_extents() {
        let mut s = WeightSpec {
            name: "w".into(),
            dtype: "BF16".into(),
            shape: vec![4, 8],
            sha256: "ab".repeat(32),
        };
        assert_eq!(s.length().unwrap(), 64);
        for dims in [vec![0], vec![usize::MAX, 2], vec![1; 33]] {
            s.shape = dims;
            assert!(s.length().is_err());
        }
    }
}
