//! Full-graph attention primitives. Quantum edges execute the actual Apeiron joint register.
//! P is row-major over [W*x_dst, W*x_src, x_dst, x_src], with one 32-row chunk per execution.
#![allow(
    clippy::needless_range_loop,
    reason = "Index-addressed head matrices and CSR segments"
)]
use crate::{
    data::{Graph, Result, Rng},
    model::{softmax, Kind},
};
use apeiron_spinor::numeric::register::spinor::{
    amplitude, normalize, normalize_vjp, Circuit, Normalization, State, ANGLES, DIM, WIRES,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Merge {
    Concat,
    Mean,
}

#[derive(Clone, Debug)]
pub enum Features {
    Sparse {
        rows: Vec<Vec<(usize, f64)>>,
        cols: usize,
    },
    Dense {
        data: Vec<f64>,
        rows: usize,
        cols: usize,
    },
}
impl Features {
    pub fn from_graph(g: &Graph) -> Self {
        Self::Sparse {
            rows: g.features.clone(),
            cols: g.dims,
        }
    }
    pub fn rows(&self) -> usize {
        match self {
            Self::Sparse { rows, .. } => rows.len(),
            Self::Dense { rows, .. } => *rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Self::Sparse { cols, .. } | Self::Dense { cols, .. } => *cols,
        }
    }
    pub fn validate(&self) -> Result<()> {
        let cols = self.cols();
        if cols == 0 || self.rows() == 0 {
            return Err("empty feature matrix".into());
        }
        match self {
            Self::Sparse { rows, .. } => {
                if rows
                    .iter()
                    .flatten()
                    .any(|&(f, v)| f >= cols || !v.is_finite())
                {
                    return Err("invalid sparse feature".into());
                }
            }
            Self::Dense { data, rows, .. } => {
                if data.len() != size(*rows, cols)? || data.iter().any(|x| !x.is_finite()) {
                    return Err("invalid dense features".into());
                }
            }
        }
        Ok(())
    }
    // O(nnz(row)) for CSR-like input, O(cols) for dense hidden activations.
    fn dot(&self, node: usize, weights: &[f64]) -> f64 {
        match self {
            Self::Sparse { rows, .. } => rows[node].iter().map(|&(f, v)| weights[f] * v).sum(),
            Self::Dense { data, cols, .. } => data[node * cols..(node + 1) * cols]
                .iter()
                .zip(weights)
                .map(|(x, w)| x * w)
                .sum(),
        }
    }
    fn outer(&self, node: usize, cotangent: f64, gradient: &mut [f64]) {
        if cotangent == 0.0 {
            return;
        }
        match self {
            Self::Sparse { rows, .. } => {
                for &(f, v) in &rows[node] {
                    gradient[f] += cotangent * v;
                }
            }
            Self::Dense { data, cols, .. } => {
                for (g, &x) in gradient
                    .iter_mut()
                    .zip(&data[node * cols..(node + 1) * cols])
                {
                    *g += cotangent * x;
                }
            }
        }
    }
    pub fn masked(&self, mask: &[f64]) -> Result<Self> {
        if mask.is_empty() {
            return Ok(self.clone());
        }
        if mask.len() != size(self.rows(), self.cols())? || mask.iter().any(|v| !v.is_finite()) {
            return Err("feature dropout mask shape/finite violation".into());
        }
        Ok(match self {
            Self::Sparse { rows, cols } => Self::Sparse {
                rows: rows
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .map(|&(f, v)| (f, v * mask[i * cols + f]))
                            .collect()
                    })
                    .collect(),
                cols: *cols,
            },
            Self::Dense { data, rows, cols } => Self::Dense {
                data: data.iter().zip(mask).map(|(x, m)| x * m).collect(),
                rows: *rows,
                cols: *cols,
            },
        })
    }
}
fn size(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| "attention shape overflow".into())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerSpec {
    pub kind: Kind,
    pub input: usize,
    pub channels: usize,
    pub heads: usize,
    pub merge: Merge,
    pub bias: bool,
    pub residual: bool,
}
#[derive(Clone, Debug)]
pub struct Layout {
    pub source: usize,
    pub source_bias: Option<usize>,
    pub target: Option<usize>,
    pub target_bias: Option<usize>,
    pub attention: Option<usize>,
    pub encoder: Option<usize>,
    pub encoder_bias: Option<usize>,
    pub angles: Option<usize>,
    pub output_bias: Option<usize>,
    pub residual: Option<usize>,
    pub hc: usize,
    pub output: usize,
    pub encoded: usize,
    pub encoder_input: usize,
    pub count: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Visits {
    pub projected_nodes: usize,
    pub forward_edges: usize,
    pub backward_edges: usize,
    pub circuit_forward_executions: usize,
    pub circuit_adjoint_executions: usize,
}
#[derive(Debug)]
pub struct LayerCache {
    pub values: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    /// Softmax probabilities BEFORE attention dropout.
    pub alpha: Vec<f64>,
    /// Merged output with affine bias, before the optional output residual.
    pub aggregate: Vec<f64>,
    pub skip: Vec<f64>,
    /// aggregate + skip; activation placement is an explicit network policy.
    pub output: Vec<f64>,
    pub visits: Visits,
}
#[derive(Debug)]
pub struct Backward {
    pub parameters: Vec<f64>,
    pub inputs: Vec<f64>,
    pub visits: Visits,
}

/// Reverses storage bits, not named wires. PennyLane wire 0 is the first/MSB basis digit.
#[must_use]
pub fn logical_to_native(index: usize) -> usize {
    index.reverse_bits() >> (usize::BITS as usize - WIRES)
}

impl LayerSpec {
    pub fn layout(&self) -> Result<Layout> {
        if self.input == 0 || self.channels == 0 || self.heads == 0 {
            return Err("positive layer widths/heads required".into());
        }
        let hc = size(self.heads, self.channels)?;
        let output = if self.merge == Merge::Concat {
            hc
        } else {
            self.channels
        };
        let executions = self.heads.div_ceil(WIRES);
        let encoded = if self.kind == Kind::Qgat {
            size(DIM, executions)?
        } else {
            0
        };
        let encoder_input = size(
            2,
            hc.checked_add(self.input).ok_or("encoder width overflow")?,
        )?;
        let mut end = 0usize;
        let mut take = |n: usize| -> Result<usize> {
            let start = end;
            end = end.checked_add(n).ok_or("parameter count overflow")?;
            Ok(start)
        };
        let source = take(size(hc, self.input)?)?;
        let source_bias = if self.bias { Some(take(hc)?) } else { None };
        let mut target = None;
        let mut target_bias = None;
        let mut attention = None;
        let mut encoder = None;
        let mut encoder_bias = None;
        let mut angles = None;
        match self.kind {
            Kind::Gatv2 => {
                target = Some(take(size(hc, self.input)?)?);
                if self.bias {
                    target_bias = Some(take(hc)?);
                }
                attention = Some(take(hc)?);
            }
            Kind::Qgat => {
                encoder = Some(take(size(encoded, encoder_input)?)?);
                if self.bias {
                    encoder_bias = Some(take(encoded)?);
                }
                angles = Some(take(ANGLES)?);
            }
        }
        let output_bias = if self.bias { Some(take(output)?) } else { None };
        let residual = if self.residual {
            Some(take(size(output, self.input)?)?)
        } else {
            None
        };
        Ok(Layout {
            source,
            source_bias,
            target,
            target_bias,
            attention,
            encoder,
            encoder_bias,
            angles,
            output_bias,
            residual,
            hc,
            output,
            encoded,
            encoder_input,
            count: end,
        })
    }
    /// Independent tensor streams make common value/residual initialization explicit across arms.
    /// O(parameter count) time/space. Biases are zero except Q encoder bias (Linear's uniform default),
    /// which also gives dropped all-zero endpoint features a defined nonzero quantum direction.
    pub fn initialize(&self, seed: u64) -> Result<Vec<f64>> {
        let l = self.layout()?;
        let mut p = vec![0.0; l.count];
        let mut fill = |start: usize, count: usize, fan_in: usize, fan_out: usize, stream: u64| {
            let mut rng = Rng::new(seed ^ stream);
            let scale = (6.0 / (fan_in + fan_out) as f64).sqrt();
            for x in &mut p[start..start + count] {
                *x = (2.0 * rng.uniform() - 1.0) * scale;
            }
        };
        fill(l.source, size(l.hc, self.input)?, self.input, l.hc, 0x9a12);
        if let Some(start) = l.target {
            fill(start, size(l.hc, self.input)?, self.input, l.hc, 0x9a13);
        }
        if let Some(start) = l.attention {
            fill(start, l.hc, self.heads, self.channels, 0x9a14);
        }
        if let Some(start) = l.encoder {
            fill(
                start,
                size(l.encoded, l.encoder_input)?,
                l.encoder_input,
                l.encoded,
                0x9a15,
            );
        }
        if let Some(start) = l.residual {
            fill(
                start,
                size(l.output, self.input)?,
                self.input,
                l.output,
                0x9a16,
            );
        }
        if let Some(start) = l.encoder_bias {
            let mut rng = Rng::new(seed ^ 0x9a17);
            let scale = 1.0 / (l.encoder_input as f64).sqrt();
            for x in &mut p[start..start + l.encoded] {
                *x = (2.0 * rng.uniform() - 1.0) * scale;
            }
        }
        if let Some(start) = l.angles {
            let mut rng = Rng::new(seed ^ 0x9a18);
            for x in &mut p[start..start + ANGLES] {
                *x = (2.0 * rng.uniform() - 1.0) * std::f64::consts::PI;
            }
        }
        Ok(p)
    }
    fn circuit(&self, p: &[f64], l: &Layout) -> Result<Option<Circuit>> {
        l.angles
            .map(|start| Ok(Circuit::new(p[start..start + ANGLES].try_into()?)?))
            .transpose()
    }
    fn joint(
        cache: &LayerCache,
        l: &Layout,
        dst: usize,
        src: usize,
        execution: usize,
    ) -> Result<(State, Normalization)> {
        Ok(normalize(&std::array::from_fn(|native| {
            let k = execution * DIM + logical_to_native(native);
            amplitude(
                cache.left[dst * l.encoded + k] + cache.right[src * l.encoded + k],
                0.0,
            )
        }))?)
    }
    fn check(&self, p: &[f64], x: &Features, g: &Graph, mask: &[f64], l: &Layout) -> Result<usize> {
        x.validate()?;
        let n = x.rows();
        let edges = g.edges();
        if x.cols() != self.input
            || g.neighbors.len() != n
            || p.len() != l.count
            || p.iter().any(|v| !v.is_finite())
            || g.neighbors
                .iter()
                .any(|ns| ns.is_empty() || ns.iter().any(|&s| s >= n))
            || (!mask.is_empty() && mask.len() != size(edges, self.heads)?)
            || mask.iter().any(|v| !v.is_finite())
        {
            return Err("layer graph/parameter/dropout shape or finite violation".into());
        }
        Ok(n)
    }
    /// Full graph, not the loss mask. Time O(nnz*(HC+A)+N*A*HC+E*(HC+ceil(H/5)*B*5*32));
    /// space O(N*(HC+A+output)+E*H), where A=32*ceil(H/5) for QGAT, zero for GATv2.
    /// Each quantum VJP later rematerializes its gate tape: counted separately from graph visits.
    pub fn forward(&self, p: &[f64], x: &Features, g: &Graph, mask: &[f64]) -> Result<LayerCache> {
        let l = self.layout()?;
        let n = self.check(p, x, g, mask, &l)?;
        let width = if self.kind == Kind::Qgat {
            l.encoded
        } else {
            l.hc
        };
        let mut cache = LayerCache {
            values: vec![0.0; size(n, l.hc)?],
            left: vec![0.0; size(n, width)?],
            right: if self.kind == Kind::Qgat {
                vec![0.0; size(n, width)?]
            } else {
                Vec::new()
            },
            alpha: vec![0.0; size(g.edges(), self.heads)?],
            aggregate: Vec::new(),
            skip: vec![0.0; size(n, l.output)?],
            output: vec![0.0; size(n, l.output)?],
            visits: Visits::default(),
        };
        for node in 0..n {
            cache.visits.projected_nodes += 1;
            for k in 0..l.hc {
                cache.values[node * l.hc + k] = x.dot(
                    node,
                    &p[l.source + k * self.input..l.source + (k + 1) * self.input],
                ) + l.source_bias.map_or(0.0, |b| p[b + k]);
            }
            if let Some(start) = l.encoder {
                for k in 0..l.encoded {
                    let row = start + k * l.encoder_input;
                    let values = &cache.values[node * l.hc..(node + 1) * l.hc];
                    cache.left[node * l.encoded + k] = values
                        .iter()
                        .zip(&p[row..row + l.hc])
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                        + x.dot(node, &p[row + 2 * l.hc..row + 2 * l.hc + self.input])
                        + l.encoder_bias.map_or(0.0, |b| p[b + k]);
                    cache.right[node * l.encoded + k] = values
                        .iter()
                        .zip(&p[row + l.hc..row + 2 * l.hc])
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                        + x.dot(node, &p[row + 2 * l.hc + self.input..row + l.encoder_input]);
                }
            } else {
                let start = l.target.unwrap();
                for k in 0..l.hc {
                    cache.left[node * l.hc + k] = x.dot(
                        node,
                        &p[start + k * self.input..start + (k + 1) * self.input],
                    ) + l.target_bias.map_or(0.0, |b| p[b + k]);
                }
            }
        }
        let circuit = self.circuit(p, &l)?;
        let mut edge = 0usize;
        for dst in 0..n {
            let sources = &g.neighbors[dst];
            let mut logits = vec![0.0; size(sources.len(), self.heads)?];
            for (j, &src) in sources.iter().enumerate() {
                cache.visits.forward_edges += 1;
                match &circuit {
                    Some(circuit) => {
                        for execution in 0..self.heads.div_ceil(WIRES) {
                            let (unit, _) = Self::joint(&cache, &l, dst, src, execution)?;
                            let z = Circuit::read_z(&circuit.evolve(&unit));
                            cache.visits.circuit_forward_executions += 1;
                            for (wire, &value) in z.iter().enumerate() {
                                let h = execution * WIRES + wire;
                                if h < self.heads {
                                    logits[j * self.heads + h] = value;
                                }
                            }
                        }
                    }
                    None => {
                        let attention = l.attention.unwrap();
                        for h in 0..self.heads {
                            for c in 0..self.channels {
                                let k = h * self.channels + c;
                                let pre = cache.left[dst * l.hc + k] + cache.values[src * l.hc + k];
                                logits[j * self.heads + h] +=
                                    p[attention + k] * if pre > 0.0 { pre } else { 0.2 * pre };
                            }
                        }
                    }
                }
            }
            for h in 0..self.heads {
                let alpha = softmax(
                    &(0..sources.len())
                        .map(|j| logits[j * self.heads + h])
                        .collect::<Vec<_>>(),
                );
                for (j, a) in alpha.into_iter().enumerate() {
                    cache.alpha[(edge + j) * self.heads + h] = a;
                }
            }
            for k in 0..l.output {
                cache.output[dst * l.output + k] = l.output_bias.map_or(0.0, |b| p[b + k]);
            }
            for (j, &src) in sources.iter().enumerate() {
                for h in 0..self.heads {
                    let a = cache.alpha[(edge + j) * self.heads + h]
                        * mask
                            .get((edge + j) * self.heads + h)
                            .copied()
                            .unwrap_or(1.0);
                    for c in 0..self.channels {
                        let output = if self.merge == Merge::Concat {
                            h * self.channels + c
                        } else {
                            c
                        };
                        let scale = if self.merge == Merge::Mean {
                            1.0 / self.heads as f64
                        } else {
                            1.0
                        };
                        cache.output[dst * l.output + output] +=
                            scale * a * cache.values[src * l.hc + h * self.channels + c];
                    }
                }
            }
            edge += sources.len();
        }
        cache.aggregate = cache.output.clone();
        if let Some(start) = l.residual {
            for node in 0..n {
                for k in 0..l.output {
                    let value = x.dot(
                        node,
                        &p[start + k * self.input..start + (k + 1) * self.input],
                    );
                    cache.skip[node * l.output + k] = value;
                    cache.output[node * l.output + k] += value;
                }
            }
        }
        if cache.output.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite attention forward".into());
        }
        Ok(cache)
    }
    /// Analytic VJP over every graph edge, including zero loss cotangents. Same asymptotic time
    /// as forward plus transpose projections; O(N*(HC+A)+parameters+N*input) scratch if input VJP
    /// is requested. The first raw feature VJP is optional; hidden-layer input VJPs are mandatory.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit immutable tape/mask/cotangent inputs"
    )]
    pub fn backward(
        &self,
        p: &[f64],
        x: &Features,
        g: &Graph,
        mask: &[f64],
        cache: &LayerCache,
        cotangent: &[f64],
        input_gradient: bool,
    ) -> Result<Backward> {
        self.backward_split(p, x, g, mask, cache, cotangent, cotangent, input_gradient)
    }
    /// Separate residual cotangent permits Algorithm 1's post-activation residual without
    /// incorrectly passing the skip derivative through ELU.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit aggregate and residual cotangent paths"
    )]
    pub fn backward_split(
        &self,
        p: &[f64],
        x: &Features,
        g: &Graph,
        mask: &[f64],
        cache: &LayerCache,
        cotangent: &[f64],
        residual_cotangent: &[f64],
        input_gradient: bool,
    ) -> Result<Backward> {
        let l = self.layout()?;
        let n = self.check(p, x, g, mask, &l)?;
        if cotangent.len() != size(n, l.output)?
            || residual_cotangent.len() != cotangent.len()
            || cotangent
                .iter()
                .chain(residual_cotangent)
                .any(|v| !v.is_finite())
        {
            return Err("output cotangent shape/finite violation".into());
        }
        let mut grad = vec![0.0; l.count];
        let mut inputs = if input_gradient {
            vec![0.0; size(n, self.input)?]
        } else {
            Vec::new()
        };
        let mut gv = vec![0.0; cache.values.len()];
        let mut gl = vec![0.0; cache.left.len()];
        let mut gr = vec![0.0; cache.right.len()];
        let circuit = self.circuit(p, &l)?;
        let mut visits = Visits::default();
        let mut edge = 0usize;
        for dst in 0..n {
            let sources = &g.neighbors[dst];
            let dc = |h: usize, c: usize| {
                let k = if self.merge == Merge::Concat {
                    h * self.channels + c
                } else {
                    c
                };
                cotangent[dst * l.output + k]
                    / if self.merge == Merge::Mean {
                        self.heads as f64
                    } else {
                        1.0
                    }
            };
            for k in 0..l.output {
                let d = cotangent[dst * l.output + k];
                if let Some(b) = l.output_bias {
                    grad[b + k] += d;
                }
                if let Some(b) = l.residual {
                    let d = residual_cotangent[dst * l.output + k];
                    x.outer(
                        dst,
                        d,
                        &mut grad[b + k * self.input..b + (k + 1) * self.input],
                    );
                    if input_gradient {
                        for f in 0..self.input {
                            inputs[dst * self.input + f] += d * p[b + k * self.input + f];
                        }
                    }
                }
            }
            let mut da = vec![0.0; size(sources.len(), self.heads)?];
            let mut mean = vec![0.0; self.heads];
            for (j, &src) in sources.iter().enumerate() {
                for h in 0..self.heads {
                    let drop = mask
                        .get((edge + j) * self.heads + h)
                        .copied()
                        .unwrap_or(1.0);
                    for c in 0..self.channels {
                        da[j * self.heads + h] +=
                            dc(h, c) * cache.values[src * l.hc + h * self.channels + c] * drop;
                        gv[src * l.hc + h * self.channels + c] +=
                            dc(h, c) * cache.alpha[(edge + j) * self.heads + h] * drop;
                    }
                    mean[h] += cache.alpha[(edge + j) * self.heads + h] * da[j * self.heads + h];
                }
            }
            for (j, &src) in sources.iter().enumerate() {
                visits.backward_edges += 1;
                let de: Vec<_> = (0..self.heads)
                    .map(|h| {
                        cache.alpha[(edge + j) * self.heads + h]
                            * (da[j * self.heads + h] - mean[h])
                    })
                    .collect();
                if let Some(circuit) = &circuit {
                    let start = l.angles.unwrap();
                    for execution in 0..self.heads.div_ceil(WIRES) {
                        let (unit, norm) = Self::joint(cache, &l, dst, src, execution)?;
                        let cot = std::array::from_fn(|wire| {
                            de.get(execution * WIRES + wire).copied().unwrap_or(0.0)
                        });
                        let (angles, unit_gradient) = circuit.vjp(&unit, &cot);
                        visits.circuit_forward_executions += 1;
                        visits.circuit_adjoint_executions += 1;
                        let raw = normalize_vjp(&unit, norm, &unit_gradient)?;
                        for k in 0..ANGLES {
                            grad[start + k] += angles[k];
                        }
                        for k in 0..DIM {
                            let d = raw[logical_to_native(k)].a.0;
                            let a = execution * DIM + k;
                            gl[dst * l.encoded + a] += d;
                            gr[src * l.encoded + a] += d;
                        }
                    }
                } else {
                    let attention = l.attention.unwrap();
                    for h in 0..self.heads {
                        for c in 0..self.channels {
                            let k = h * self.channels + c;
                            let pre = cache.left[dst * l.hc + k] + cache.values[src * l.hc + k];
                            grad[attention + k] += de[h] * if pre > 0.0 { pre } else { 0.2 * pre };
                            // PyTorch's LeakyReLU chooses the negative slope at exactly zero.
                            let d = de[h] * p[attention + k] * if pre > 0.0 { 1.0 } else { 0.2 };
                            gl[dst * l.hc + k] += d;
                            gv[src * l.hc + k] += d;
                        }
                    }
                }
            }
            edge += sources.len();
        }
        for node in 0..n {
            if let Some(start) = l.encoder {
                for k in 0..l.encoded {
                    let a = gl[node * l.encoded + k];
                    let b = gr[node * l.encoded + k];
                    if a == 0.0 && b == 0.0 {
                        continue;
                    }
                    let row = start + k * l.encoder_input;
                    for j in 0..l.hc {
                        grad[row + j] += a * cache.values[node * l.hc + j];
                        grad[row + l.hc + j] += b * cache.values[node * l.hc + j];
                        gv[node * l.hc + j] += a * p[row + j] + b * p[row + l.hc + j];
                    }
                    x.outer(
                        node,
                        a,
                        &mut grad[row + 2 * l.hc..row + 2 * l.hc + self.input],
                    );
                    x.outer(
                        node,
                        b,
                        &mut grad[row + 2 * l.hc + self.input..row + l.encoder_input],
                    );
                    if let Some(start) = l.encoder_bias {
                        grad[start + k] += a;
                    }
                    if input_gradient {
                        for f in 0..self.input {
                            inputs[node * self.input + f] +=
                                a * p[row + 2 * l.hc + f] + b * p[row + 2 * l.hc + self.input + f];
                        }
                    }
                }
            } else {
                let start = l.target.unwrap();
                for k in 0..l.hc {
                    let d = gl[node * l.hc + k];
                    x.outer(
                        node,
                        d,
                        &mut grad[start + k * self.input..start + (k + 1) * self.input],
                    );
                    if let Some(b) = l.target_bias {
                        grad[b + k] += d;
                    }
                    if input_gradient {
                        for f in 0..self.input {
                            inputs[node * self.input + f] += d * p[start + k * self.input + f];
                        }
                    }
                }
            }
            for k in 0..l.hc {
                let d = gv[node * l.hc + k];
                x.outer(
                    node,
                    d,
                    &mut grad[l.source + k * self.input..l.source + (k + 1) * self.input],
                );
                if let Some(b) = l.source_bias {
                    grad[b + k] += d;
                }
                if input_gradient {
                    for f in 0..self.input {
                        inputs[node * self.input + f] += d * p[l.source + k * self.input + f];
                    }
                }
            }
        }
        if grad.iter().chain(&inputs).any(|v| !v.is_finite()) {
            return Err("nonfinite attention VJP".into());
        }
        Ok(Backward {
            parameters: grad,
            inputs,
            visits,
        })
    }
}
