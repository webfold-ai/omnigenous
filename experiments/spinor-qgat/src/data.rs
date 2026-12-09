//! Native ingestion of the pinned PubMed CSR NPZ. No interpreter, pickle, conversion or fit.
//! The input is a stored (uncompressed) ZIP of little-endian numeric NPY v1 arrays.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

pub const PUBMED_URL: &str = "https://raw.githubusercontent.com/abojchevski/graph2gauss/240248289d38c22ba28ea8e56b7d6873e291499b/data/pubmed.npz";
pub const PUBMED_SHA256: &str = "7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f";
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub features: Vec<Vec<(usize, f64)>>,
    pub labels: Vec<usize>,
    /// Destination -> sources. Symmetric, unique, sorted, with exactly one self-loop.
    pub neighbors: Vec<Vec<usize>>,
    pub dims: usize,
    pub classes: usize,
    pub input_sha256: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Split {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
}

pub const PLANETOID_REVISION: &str = "af6abf468a772cc055bec88c52e4d6f51b7c37e3";
pub const PUBLIC_TEST_INDEX_SHA256: &str =
    "b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5";
pub const CANONICAL_RAW_FEATURES: &str =
    "dbdf814a8cb40fae948a664a3181166d76691ecb93c9e1c352f92cee83bb0620";
pub const CANONICAL_NORMALIZED_FEATURES: &str =
    "ca124f6f170c21270ca89069855e87ed72a62a3a8453749d15451b7c90678b71";
pub const CANONICAL_LABELS: &str =
    "f1e3e32b20e5873a8dbc46893fd765f5bcf4dcb8adfdf31b159d83b0b6ef2985";
pub const CANONICAL_EDGES: &str =
    "6e71aabcdf3d4adf3deb6dda0de9c215f4cdb90c69e51a4c7ed2f1e9970bb0dc";
pub const PUBLIC_SPLIT_SHA256: &str =
    "222e42abc3669835d8e1b307d2305e3a214e70ba5324fb67f478a015b9dad7d3";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataCertificate {
    pub schema: String,
    pub archive_sha256: String,
    pub canonical_revision: String,
    pub test_index_sha256: String,
    pub raw_features_sha256: String,
    pub normalized_features_sha256: String,
    pub labels_sha256: String,
    pub prepared_edges_sha256: String,
    pub split_sha256: String,
    pub nodes: usize,
    pub features: usize,
    pub classes: usize,
    pub feature_nonzeros: usize,
    pub attention_edges: usize,
    pub preprocessing: String,
    pub node_mapping: String,
}

/// Canonical ordered CSR signature, independently specified by the Python/PyG data control.
/// Nonzero rows must already be sorted/coalesced; all integer fields are little-endian u64.
pub fn csr_signature(rows: &[Vec<(usize, f64)>], columns: usize) -> String {
    let mut h = Sha256::new();
    h.update(b"item120-csr-u64-f64-v1\0");
    h.update((rows.len() as u64).to_le_bytes());
    h.update((columns as u64).to_le_bytes());
    h.update(((rows.len() + 1) as u64).to_le_bytes());
    h.update(0u64.to_le_bytes());
    let mut nonzeros = 0usize;
    for row in rows {
        nonzeros += row.len();
        h.update((nonzeros as u64).to_le_bytes());
    }
    h.update((nonzeros as u64).to_le_bytes());
    for row in rows {
        for &(column, _) in row {
            h.update((column as u64).to_le_bytes());
        }
    }
    h.update((nonzeros as u64).to_le_bytes());
    for row in rows {
        for &(_, value) in row {
            h.update(value.to_le_bytes());
        }
    }
    format!("{h:x}", h = h.finalize())
}
fn label_signature(labels: &[usize]) -> String {
    let mut h = Sha256::new();
    h.update(b"item120-labels-u64-v1\0");
    h.update((labels.len() as u64).to_le_bytes());
    for &label in labels {
        h.update((label as u64).to_le_bytes());
    }
    format!("{h:x}", h = h.finalize())
}
impl Split {
    pub fn validate(&self, graph: &Graph) -> Result<()> {
        let all = [&self.train, &self.validation, &self.test];
        let length: usize = all.iter().map(|ids| ids.len()).sum();
        let unique: BTreeSet<_> = all.iter().flat_map(|ids| ids.iter().copied()).collect();
        if all.iter().any(|ids| ids.is_empty())
            || unique.len() != length
            || unique.iter().any(|&id| id >= graph.nodes())
        {
            return Err("invalid, overlapping or duplicate split indices".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rng {
    pub state: u64,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            xs.swap(i, j);
        }
    }
}

fn u16at(x: &[u8], k: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(x.get(k..k + 2).ok_or("truncated u16")?.try_into()?) as usize)
}
fn u32at(x: &[u8], k: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(x.get(k..k + 4).ok_or("truncated u32")?.try_into()?) as usize)
}
fn stored_zip(x: &[u8]) -> Result<BTreeMap<String, &[u8]>> {
    let mut entries = BTreeMap::new();
    let mut pos = 0;
    while x.get(pos..pos + 4) == Some(&[0x50, 0x4b, 0x03, 0x04]) {
        if u16at(x, pos + 6)? != 0 || u16at(x, pos + 8)? != 0 {
            return Err("only non-encrypted stored ZIP entries are admitted".into());
        }
        let length = u32at(x, pos + 18)?;
        if length != u32at(x, pos + 22)? {
            return Err("compressed NPZ unsupported".into());
        }
        let names = u16at(x, pos + 26)?;
        let extra = u16at(x, pos + 28)?;
        let name = std::str::from_utf8(
            x.get(pos + 30..pos + 30 + names)
                .ok_or("truncated zip name")?,
        )?;
        let start = pos + 30 + names + extra;
        let data = x.get(start..start + length).ok_or("truncated zip data")?;
        if entries.insert(name.to_owned(), data).is_some() {
            return Err("duplicate NPZ entry".into());
        }
        pos = start + length;
    }
    if x.get(pos..pos + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
        return Err("missing ZIP central directory".into());
    }
    Ok(entries)
}
fn npy<'a>(x: &'a [u8], descriptor: &str, width: usize) -> Result<&'a [u8]> {
    if x.get(..8) != Some(&[0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0]) {
        return Err("only NPY v1 numeric arrays admitted".into());
    }
    let header_len = u16at(x, 8)?;
    let header = std::str::from_utf8(x.get(10..10 + header_len).ok_or("truncated NPY header")?)?;
    if !header.contains(&format!("'descr': '{descriptor}'"))
        || !header.contains("'fortran_order': False")
    {
        return Err(format!("unexpected NPY schema: {header}").into());
    }
    let body = x.get(10 + header_len..).ok_or("truncated NPY body")?;
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or("missing NPY shape")?;
    let mut count = 1usize;
    for dim in shape.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        count = count
            .checked_mul(dim.parse()?)
            .ok_or("NPY shape overflow")?;
    }
    if count.checked_mul(width) != Some(body.len()) {
        return Err("NPY body/shape mismatch".into());
    }
    Ok(body)
}
fn integers(x: &[u8], descriptor: &str, width: usize) -> Result<Vec<usize>> {
    npy(x, descriptor, width)?
        .chunks_exact(width)
        .map(|b| {
            let n = match width {
                4 => i64::from(i32::from_le_bytes(b.try_into()?)),
                8 => i64::from_le_bytes(b.try_into()?),
                _ => return Err("unsupported int width".into()),
            };
            Ok(usize::try_from(n)?)
        })
        .collect()
}
fn floats(x: &[u8]) -> Result<Vec<f64>> {
    npy(x, "<f8", 8)?
        .chunks_exact(8)
        .map(|b| {
            let f = f64::from_le_bytes(b.try_into()?);
            if !f.is_finite() {
                return Err("nonfinite feature".into());
            }
            Ok(f)
        })
        .collect()
}
fn csr(ptr: &[usize], idx: &[usize], data: &[f64], rows: usize, cols: usize) -> Result<()> {
    if ptr.len() != rows + 1
        || ptr.first() != Some(&0)
        || ptr.last() != Some(&idx.len())
        || idx.len() != data.len()
        || ptr.windows(2).any(|w| w[0] > w[1])
        || idx.iter().any(|&i| i >= cols)
    {
        return Err("invalid CSR shape/index/pointer".into());
    }
    Ok(())
}
impl Graph {
    /// Historical unit-L1 preprocessing; kept distinct for pilot/toy regression replay.
    pub fn pubmed(path: &Path) -> Result<Self> {
        Ok(Self::pubmed_prepared(path, false)?.0)
    }
    fn pubmed_prepared(path: &Path, canonical_pyg: bool) -> Result<(Self, String)> {
        let bytes = fs::read(path)?;
        let digest = sha256(&bytes);
        if digest != PUBMED_SHA256 {
            return Err(format!("PubMed SHA256 mismatch: {digest}").into());
        }
        let zip = stored_zip(&bytes)?;
        let get = |name: &str| {
            zip.get(name)
                .copied()
                .ok_or_else(|| format!("missing {name}"))
        };
        let shape = integers(get("attr_shape.npy")?, "<i8", 8)?;
        let ashape = integers(get("adj_shape.npy")?, "<i8", 8)?;
        if shape != [19717, 500] || ashape != [19717, 19717] {
            return Err("unexpected pinned PubMed shape".into());
        }
        let ptr = integers(get("attr_indptr.npy")?, "<i4", 4)?;
        let idx = integers(get("attr_indices.npy")?, "<i4", 4)?;
        let values = floats(get("attr_data.npy")?)?;
        csr(&ptr, &idx, &values, shape[0], shape[1])?;
        let mut raw_features = Vec::new();
        let mut features = Vec::with_capacity(shape[0]);
        for row in 0..shape[0] {
            let mut x: BTreeMap<usize, f64> = BTreeMap::new();
            for k in ptr[row]..ptr[row + 1] {
                *x.entry(idx[k]).or_default() += values[k];
            }
            if x.values().any(|&v| v < 0.0) {
                return Err("negative PubMed feature".into());
            }
            let sum: f64 = x.values().sum();
            if !sum.is_finite() {
                return Err("nonfinite feature row sum".into());
            }
            if canonical_pyg {
                let row: Vec<_> = x.into_iter().filter(|(_, v)| *v != 0.0).collect();
                features.push(row.iter().map(|&(i, v)| (i, v / sum.max(1.0))).collect());
                raw_features.push(row);
            } else {
                features.push(
                    x.into_iter()
                        .map(|(i, v)| (i, if sum == 0.0 { 0.0 } else { v / sum }))
                        .collect(),
                );
            }
        }
        let labels = integers(get("labels.npy")?, "<i8", 8)?;
        if labels.len() != shape[0] || labels.iter().any(|&y| y >= 3) {
            return Err("invalid PubMed labels".into());
        }
        let aptr = integers(get("adj_indptr.npy")?, "<i4", 4)?;
        let aidx = integers(get("adj_indices.npy")?, "<i4", 4)?;
        // This pinned archive stores binary adjacency weights as int64, not float64.
        let av: Vec<f64> = integers(get("adj_data.npy")?, "<i8", 8)?
            .into_iter()
            .map(|x| x as f64)
            .collect();
        csr(&aptr, &aidx, &av, shape[0], shape[0])?;
        let mut neighbors: Vec<BTreeSet<usize>> =
            (0..shape[0]).map(|i| BTreeSet::from([i])).collect();
        for i in 0..shape[0] {
            for k in aptr[i]..aptr[i + 1] {
                if av[k] != 0.0 {
                    let j = aidx[k];
                    neighbors[i].insert(j);
                    neighbors[j].insert(i);
                }
            }
        }
        Ok((
            Self {
                features,
                labels,
                neighbors: neighbors
                    .into_iter()
                    .map(|x| x.into_iter().collect())
                    .collect(),
                dims: shape[1],
                classes: 3,
                input_sha256: digest,
            },
            csr_signature(&raw_features, shape[1]),
        ))
    }
    /// Native ingestion of original numeric NPZ + original plaintext public test indices.
    /// All ordered raw features, labels and prepared edges must match the independently pinned
    /// canonical Planetoid control BEFORE public-mask transfer is accepted. No Python payload.
    pub fn pubmed_corrected(
        path: &Path,
        test_index: &Path,
    ) -> Result<(Self, Split, DataCertificate)> {
        let (graph, raw_features_sha256) = Self::pubmed_prepared(path, true)?;
        let index_bytes = fs::read(test_index)?;
        let test_index_sha256 = sha256(&index_bytes);
        if test_index_sha256 != PUBLIC_TEST_INDEX_SHA256 {
            return Err("public test.index digest mismatch".into());
        }
        let mut test: Vec<usize> = std::str::from_utf8(&index_bytes)?
            .lines()
            .map(|line| line.trim().parse().map_err(Into::into))
            .collect::<Result<_>>()?;
        test.sort_unstable();
        let split = Split {
            train: (0..60).collect(),
            validation: (60..560).collect(),
            test,
        };
        split.validate(&graph)?;
        let edges: Vec<Vec<_>> = graph
            .neighbors
            .iter()
            .map(|row| row.iter().map(|&id| (id, 1.0)).collect())
            .collect();
        let certificate = DataCertificate {
            schema: "item120-native-pubmed-certificate-v1".into(),
            archive_sha256: graph.input_sha256.clone(),
            canonical_revision: PLANETOID_REVISION.into(), test_index_sha256,
            raw_features_sha256,
            normalized_features_sha256: csr_signature(&graph.features, graph.dims),
            labels_sha256: label_signature(&graph.labels),
            prepared_edges_sha256: csr_signature(&edges, graph.nodes()),
            split_sha256: sha256(&serde_json::to_vec(&split)?),
            nodes: graph.nodes(), features: graph.dims, classes: graph.classes,
            feature_nonzeros: graph.features.iter().map(Vec::len).sum(), attention_edges: graph.edges(),
            preprocessing: "canonical PyG: original float32 values exactly promoted to f64, row sum clamped at 1; symmetric unique incoming edges, one self-loop".into(),
            node_mapping: "identity; complete ordered raw features, labels and prepared edges certified, not inferred from dimensions".into(),
        };
        for (actual, expected) in [
            (&certificate.raw_features_sha256, CANONICAL_RAW_FEATURES),
            (
                &certificate.normalized_features_sha256,
                CANONICAL_NORMALIZED_FEATURES,
            ),
            (&certificate.labels_sha256, CANONICAL_LABELS),
            (&certificate.prepared_edges_sha256, CANONICAL_EDGES),
            (&certificate.split_sha256, PUBLIC_SPLIT_SHA256),
        ] {
            if actual != expected {
                return Err(
                    format!("canonical ordered digest mismatch: {actual} != {expected}").into(),
                );
            }
        }
        let mut counts = vec![0usize; graph.classes];
        for &node in &split.train {
            counts[graph.labels[node]] += 1;
        }
        if counts != [20, 20, 20] || split.test.len() != 1000 {
            return Err("canonical public-mask cardinality/class mismatch".into());
        }
        Ok((graph, split, certificate))
    }
    pub fn nodes(&self) -> usize {
        self.features.len()
    }
    pub fn edges(&self) -> usize {
        self.neighbors.iter().map(Vec::len).sum()
    }
    /// Declared experimental split, NOT Planetoid's public split and NOT the paper's split.
    /// 20 training nodes/class; then 500 validation + 1000 test nodes from remaining shuffled IDs.
    pub fn split(&self, seed: u64) -> Result<Split> {
        let mut rng = Rng::new(seed);
        let mut train = Vec::new();
        for class in 0..self.classes {
            let mut ids: Vec<_> = (0..self.labels.len())
                .filter(|&i| self.labels[i] == class)
                .collect();
            rng.shuffle(&mut ids);
            if ids.len() < 20 {
                return Err("class too small".into());
            }
            train.extend_from_slice(&ids[..20]);
        }
        train.sort_unstable();
        let selected: BTreeSet<_> = train.iter().copied().collect();
        let mut rest: Vec<_> = (0..self.labels.len())
            .filter(|i| !selected.contains(i))
            .collect();
        rng.shuffle(&mut rest);
        if rest.len() < 1500 {
            return Err("split too small".into());
        }
        Ok(Split {
            train,
            validation: rest[..500].to_vec(),
            test: rest[500..1500].to_vec(),
        })
    }
    pub fn toy() -> Self {
        // Differing neighborhoods and class-correlated sparse features; not a frozen attention fixture.
        let n = 24;
        let dims = 4;
        let classes = 2;
        let features = (0..n)
            .map(|i| vec![(i % 2, 0.85), (2, 0.1), (3, 0.05 + (i as f64) * 0.002)])
            .collect();
        let labels = (0..n).map(|i| i % 2).collect();
        let neighbors = (0..n)
            .map(|i| {
                let mut ns = vec![i, (i + 2) % n, (i + 4) % n, (i + 1) % n];
                ns.sort_unstable();
                ns
            })
            .collect();
        Self {
            features,
            labels,
            neighbors,
            dims,
            classes,
            input_sha256: "synthetic-v1".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_replay_and_disjointness() {
        let mut g = Graph::toy();
        g.labels = (0..2000).map(|i| i % 2).collect();
        let a = g.split(120).unwrap();
        assert_eq!(a, g.split(120).unwrap());
        let sets = [&a.train, &a.validation, &a.test];
        let all: BTreeSet<_> = sets.iter().flat_map(|v| v.iter().copied()).collect();
        assert_eq!(all.len(), 1540);
        assert_ne!(a, g.split(121).unwrap());
    }
    #[test]
    fn malformed_native_arrays_refuse() {
        assert!(npy(b"pickle is not accepted", "<f8", 8).is_err());
        assert!(stored_zip(b"bad archive").is_err());
        assert!(csr(&[0, 2], &[9], &[1.0], 1, 4).is_err());
    }
}
