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
    pub fn pubmed(path: &Path) -> Result<Self> {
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
            features.push(
                x.into_iter()
                    .filter(|(_, v)| *v != 0.0)
                    .map(|(i, v)| (i, if sum == 0.0 { 0.0 } else { v / sum }))
                    .collect(),
            );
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
        Ok(Self {
            features,
            labels,
            neighbors: neighbors
                .into_iter()
                .map(|x| x.into_iter().collect())
                .collect(),
            dims: shape[1],
            classes: 3,
            input_sha256: digest,
        })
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
