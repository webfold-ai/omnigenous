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
    let (mut cmd, receipts, total) = prepare(reader, snapshot, object, index, specs)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(total).map_err(|_| invalid())?;
    bytes.resize(total, 0);
    run(&mut cmd, |input| {
        let mut rest = bytes.as_mut_slice();
        for receipt in &receipts {
            let (weight, next) = rest.split_at_mut(receipt.bytes);
            read_verified(input, receipt, weight)?;
            rest = next;
        }
        Ok(())
    })?;
    Ok(Weights { bytes, receipts })
}

/// Stage one authenticated CPU weight at a time, reusing the largest weight's
/// storage. One reader process verifies the snapshot for the whole batch.
/// The callback may have run before a later weight or reader exit fails.
/// Publish staged state only after this function returns Ok.
pub fn restore_each(
    reader: &Path,
    snapshot: File,
    object: &str,
    index: &str,
    specs: &[WeightSpec],
    mut stage: impl FnMut(&WeightSpec, &[u8]) -> io::Result<()>,
) -> io::Result<Vec<LoadReceipt>> {
    let (mut cmd, receipts, _) = prepare(reader, snapshot, object, index, specs)?;
    cmd.env("IOTADB_TENSOR_STREAM", "1");
    let mut buf = Vec::new();
    let longest = receipts.iter().map(|r| r.bytes).max().ok_or_else(invalid)?;
    buf.try_reserve_exact(longest).map_err(|_| invalid())?;
    buf.resize(longest, 0);
    run(&mut cmd, |input| {
        for (spec, receipt) in specs.iter().zip(&receipts) {
            let weight = &mut buf[..receipt.bytes];
            read_verified(input, receipt, weight)?;
            stage(spec, weight)?;
        }
        Ok(())
    })?;
    Ok(receipts)
}

/// Read directly into disjoint caller-owned CPU slots, in manifest order.
/// No intermediate batch allocation. Validate all lengths before writing.
/// On any failure, erase every destination, including earlier valid weights.
pub fn restore_into(
    reader: &Path,
    snapshot: File,
    object: &str,
    index: &str,
    specs: &[WeightSpec],
    slots: &mut [&mut [u8]],
) -> io::Result<Vec<LoadReceipt>> {
    let result = (|| {
        let (mut cmd, receipts, _) = prepare(reader, snapshot, object, index, specs)?;
        if slots.len() != receipts.len()
            || slots.iter().zip(&receipts).any(|(s, r)| s.len() != r.bytes)
        {
            return Err(invalid());
        }
        cmd.env("IOTADB_TENSOR_STREAM", "1");
        run(&mut cmd, |input| {
            for (slot, receipt) in slots.iter_mut().zip(&receipts) {
                read_verified(input, receipt, slot)?;
            }
            Ok(())
        })?;
        Ok(receipts)
    })();
    if result.is_err() {
        for slot in slots {
            slot.fill(0);
        }
    }
    result
}

fn prepare(
    reader: &Path,
    snapshot: File,
    object: &str,
    index: &str,
    specs: &[WeightSpec],
) -> io::Result<(Command, Vec<LoadReceipt>, usize)> {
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
    Ok((cmd, receipts, total))
}

fn read_verified(input: &mut dyn Read, receipt: &LoadReceipt, weight: &mut [u8]) -> io::Result<()> {
    input.read_exact(weight)?;
    let digest = peregrine_core::sha256(weight);
    if digest
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>()
        != receipt.tensor_sha256
    {
        return Err(invalid());
    }
    Ok(())
}

fn run(cmd: &mut Command, consume: impl FnOnce(&mut dyn Read) -> io::Result<()>) -> io::Result<()> {
    struct Reader(std::process::Child);
    impl Drop for Reader {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut child = Reader(cmd.spawn()?);
    let mut out = child.0.stdout.take().ok_or_else(invalid)?;
    consume(&mut out)?;
    if out.read(&mut [0])? != 0 || !child.0.wait()?.success() {
        return Err(invalid());
    }
    Ok(())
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

    #[cfg(unix)]
    #[test]
    fn staged_and_contiguous_loads() {
        use std::io::{Seek, Write};
        fn file(data: &[u8]) -> File {
            let mut f = tempfile::tempfile().unwrap();
            f.write_all(data).unwrap();
            f.rewind().unwrap();
            f
        }
        let pin = "aa".repeat(32);
        let specs = ["abcd", "ef"].map(|s| WeightSpec {
            name: s.into(),
            dtype: "F16".into(),
            shape: vec![s.len() / 2],
            sha256: peregrine_core::sha256(s.as_bytes())
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect(),
        });
        // cat ignores manifest arguments only when wrapped, so use a script
        // that reads the supplied snapshot directly from stdin.
        let dir = tempfile::tempdir().unwrap();
        let reader = dir.path().join("reader");
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&reader, "#!/bin/sh\nexec /bin/cat\n").unwrap();
        std::fs::set_permissions(&reader, std::fs::Permissions::from_mode(0o700)).unwrap();
        let data = b"abcdef";
        let full = restore(&reader, file(data), &pin, &pin, &specs).unwrap();
        assert_eq!(full.bytes, data);
        let (mut a, mut b) = ([0; 4], [0; 2]);
        restore_into(
            &reader,
            file(data),
            &pin,
            &pin,
            &specs,
            &mut [&mut a, &mut b],
        )
        .unwrap();
        assert_eq!((&a, &b), (b"abcd", b"ef"));
        for payload in [&b"abcdXX"[..], b"abcdefg", b"abcde"] {
            a.fill(1);
            b.fill(2);
            assert!(restore_into(
                &reader,
                file(payload),
                &pin,
                &pin,
                &specs,
                &mut [&mut a, &mut b]
            )
            .is_err());
            assert_eq!((a, b), ([0; 4], [0; 2]));
        }
        assert!(restore_into(
            &reader,
            file(data),
            &pin,
            &pin,
            &specs,
            &mut [&mut b, &mut a]
        )
        .is_err());
        let mut staged = Vec::new();
        let receipts = restore_each(&reader, file(data), &pin, &pin, &specs, |s, b| {
            assert_eq!(s.name.as_bytes(), b);
            staged.extend_from_slice(b);
            Ok(())
        })
        .unwrap();
        assert_eq!(receipts.len(), 2);
        assert_eq!(staged, full.bytes);
        for (bad, count) in [
            (&b"Xbcdef"[..], 0),
            (b"abcde", 1),
            (b"abcdXX", 1),
            (b"abcdefg", 2),
        ] {
            let mut calls = 0;
            assert!(
                restore_each(&reader, file(bad), &pin, &pin, &specs, |_, _| {
                    calls += 1;
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(calls, count);
        }
        assert!(
            restore_each(&reader, file(data), &pin, &pin, &specs, |_, _| Err(
                io::Error::other("sink")
            ))
            .is_err()
        );
        std::fs::write(&reader, "#!/bin/sh\n/bin/cat\nexit 1\n").unwrap();
        assert!(restore_each(&reader, file(data), &pin, &pin, &specs, |_, _| Ok(())).is_err());
    }
}
