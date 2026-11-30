//! Native Webtrainer container, with an arm-specific, versioned tensor layout.
//! F64 has no SEED v1 dtype. A [parameter, 8] U8 tensor preserves its LE bits.
use super::{Arm, CONTEXT, Model, V};
use seed_format::{DType, Seed, Tensor};
use std::{fs::OpenOptions, io, path::Path};

impl Model {
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut s = Seed::new();
        s.vocab_size = V as u32;
        s.order = CONTEXT as u32;
        s.add_tensor(Tensor {
            name: format!("item80.v1.{}.f64le", self.arm.name()),
            dtype: DType::U8,
            shape: vec![self.weights.len(), 8],
            data: self.weights.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
        let mut bytes = Vec::new();
        s.write(&mut bytes)?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
        use std::io::Write;
        out.write_all(&bytes)?;
        out.sync_all()
    }
    pub fn load(path: &Path, arm: Arm) -> io::Result<Self> {
        let bad = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "item80 checkpoint schema mismatch",
            )
        };
        let mut f = std::fs::File::open(path)?;
        if f.metadata()?.len() > 100_000 {
            return Err(bad());
        }
        let s = Seed::read(&mut f)?;
        let t = s
            .get(&format!("item80.v1.{}.f64le", arm.name()))
            .ok_or_else(bad)?;
        if s.len() != 1
            || s.vocab_size != V as u32
            || s.order != CONTEXT as u32
            || t.dtype != DType::U8
            || t.shape != [arm.parameters(), 8]
            || t.data.len() != arm.parameters() * 8
        {
            return Err(bad());
        }
        let mut m = Self::new(arm, 0);
        for (dst, bytes) in m.weights.iter_mut().zip(t.data.chunks_exact(8)) {
            *dst = f64::from_le_bytes(bytes.try_into().unwrap());
            if !dst.is_finite() {
                return Err(bad());
            }
        }
        Ok(m)
    }
}
