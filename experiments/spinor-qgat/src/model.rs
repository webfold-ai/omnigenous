//! Native analytic reverse mode for one final attention layer. No ML runtime/autograd dependency.
//! The QGAT edge path is exactly P([W x_dst || W x_src || x_dst || x_src]),
//! factored into per-node linear endpoint caches to avoid redundant sparse projections.
use crate::data::{Graph, Result, Rng};
use apeiron_spinor::numeric::register::spinor::{
    amplitude, normalize, normalize_vjp, Circuit, Normalization, State, ANGLES, DIM, WIRES,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Qgat,
    Gatv2,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub kind: Kind,
    pub features: usize,
    pub classes: usize,
    pub heads: usize,
    /// Row-major flat tensor storage, including all trainable angles.
    pub parameters: Vec<f64>,
}
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub w: usize,
    pub bias: usize,
    pub left: usize,
    pub right: usize,
    pub raw_left: usize,
    pub raw_right: usize,
    pub angles: usize,
    pub attention: usize,
    pub count: usize,
}
pub struct Cache {
    pub values: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}
#[derive(Debug)]
pub struct Output {
    pub loss: f64,
    pub accuracy: f64,
    pub edges: usize,
    pub gradient: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeEvidence {
    pub destination: usize,
    pub sources: Vec<usize>,
    pub logits: Vec<Vec<f64>>,
    pub weights: Vec<Vec<f64>>,
    pub output: Vec<f64>,
}

pub fn softmax(x: &[f64]) -> Vec<f64> {
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<_> = x.iter().map(|&v| (v - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}
impl Model {
    pub fn layout(&self) -> Layout {
        let hc = self.heads * self.classes;
        let bias = hc * self.features;
        let left = bias + self.classes;
        match self.kind {
            Kind::Qgat => {
                let right = left + DIM * hc;
                let raw_left = right + DIM * hc;
                let raw_right = raw_left + DIM * self.features;
                let angles = raw_right + DIM * self.features;
                Layout {
                    w: 0,
                    bias,
                    left,
                    right,
                    raw_left,
                    raw_right,
                    angles,
                    attention: angles + ANGLES,
                    count: angles + ANGLES,
                }
            }
            Kind::Gatv2 => {
                let attention = left + hc * self.features;
                Layout {
                    w: 0,
                    bias,
                    left,
                    right: 0,
                    raw_left: 0,
                    raw_right: 0,
                    angles: 0,
                    attention,
                    count: attention + hc,
                }
            }
        }
    }
    pub fn new(
        kind: Kind,
        features: usize,
        classes: usize,
        heads: usize,
        seed: u64,
    ) -> Result<Self> {
        if features == 0 || classes < 2 || heads == 0 || (kind == Kind::Qgat && heads > WIRES) {
            return Err("require features>0, classes>=2, heads>0; historical QGAT heads<=5".into());
        }
        let mut model = Self {
            kind,
            features,
            classes,
            heads,
            parameters: Vec::new(),
        };
        let l = model.layout();
        let mut rng = Rng::new(seed);
        let scale = (6.0 / (features + heads * classes) as f64).sqrt();
        model.parameters = (0..l.count)
            .map(|_| (2.0 * rng.uniform() - 1.0) * scale)
            .collect();
        model.parameters[l.bias..l.bias + classes].fill(0.0);
        match kind {
            Kind::Qgat => {
                for a in &mut model.parameters[l.angles..l.angles + ANGLES] {
                    *a = (2.0 * rng.uniform() - 1.0) * std::f64::consts::PI;
                }
            }
            Kind::Gatv2 => {
                for a in &mut model.parameters[l.attention..] {
                    *a = (2.0 * rng.uniform() - 1.0) / ((classes as f64).sqrt());
                }
            }
        }
        Ok(model)
    }
    pub fn circuit(&self) -> Result<Circuit> {
        let l = self.layout();
        Ok(Circuit::new(
            self.parameters[l.angles..l.angles + ANGLES].try_into()?,
        )?)
    }
    pub fn prepare(&self, g: &Graph) -> Result<Cache> {
        if g.dims != self.features
            || g.classes != self.classes
            || self.parameters.len() != self.layout().count
            || self.parameters.iter().any(|x| !x.is_finite())
        {
            return Err("model/graph shape or finite-parameter violation".into());
        }
        let l = self.layout();
        let hc = self.heads * self.classes;
        let n = g.labels.len();
        let width = if self.kind == Kind::Qgat { DIM } else { hc };
        let mut cache = Cache {
            values: vec![0.0; n * hc],
            left: vec![0.0; n * width],
            right: vec![0.0; n * width],
        };
        for (node, x) in g.features.iter().enumerate() {
            for k in 0..hc {
                cache.values[node * hc + k] = x
                    .iter()
                    .map(|&(f, v)| self.parameters[k * self.features + f] * v)
                    .sum();
            }
            match self.kind {
                Kind::Qgat => {
                    for k in 0..DIM {
                        let mut a = 0.0;
                        let mut b = 0.0;
                        for j in 0..hc {
                            a += self.parameters[l.left + k * hc + j] * cache.values[node * hc + j];
                            b +=
                                self.parameters[l.right + k * hc + j] * cache.values[node * hc + j];
                        }
                        for &(f, v) in x {
                            a += self.parameters[l.raw_left + k * self.features + f] * v;
                            b += self.parameters[l.raw_right + k * self.features + f] * v;
                        }
                        cache.left[node * DIM + k] = a;
                        cache.right[node * DIM + k] = b;
                    }
                }
                Kind::Gatv2 => {
                    for k in 0..hc {
                        cache.left[node * hc + k] = x
                            .iter()
                            .map(|&(f, v)| self.parameters[l.left + k * self.features + f] * v)
                            .sum();
                    }
                }
            }
        }
        Ok(cache)
    }
    pub fn encoded(cache: &Cache, dst: usize, src: usize) -> Result<(State, Normalization)> {
        Ok(normalize(&std::array::from_fn(|k| {
            amplitude(cache.left[dst * DIM + k] + cache.right[src * DIM + k], 0.0)
        }))?)
    }
    pub fn edge_logits(
        &self,
        cache: &Cache,
        dst: usize,
        src: usize,
        circuit: Option<&Circuit>,
    ) -> Result<Vec<f64>> {
        let hc = self.heads * self.classes;
        let l = self.layout();
        match self.kind {
            Kind::Qgat => {
                let (input, _) = Self::encoded(cache, dst, src)?;
                let z = Circuit::read_z(&circuit.ok_or("circuit missing")?.evolve(&input));
                Ok(z[..self.heads].to_vec())
            }
            Kind::Gatv2 => Ok((0..self.heads)
                .map(|h| {
                    (0..self.classes)
                        .map(|c| {
                            let k = h * self.classes + c;
                            let x = cache.left[dst * hc + k] + cache.values[src * hc + k];
                            self.parameters[l.attention + k] * if x < 0.0 { 0.2 * x } else { x }
                        })
                        .sum()
                })
                .collect()),
        }
    }
    pub fn segment(
        &self,
        g: &Graph,
        cache: &Cache,
        dst: usize,
        circuit: Option<&Circuit>,
    ) -> Result<EdgeEvidence> {
        let sources = &g.neighbors[dst];
        if sources.is_empty() {
            return Err("empty destination segment".into());
        }
        let logits: Vec<_> = sources
            .iter()
            .map(|&src| self.edge_logits(cache, dst, src, circuit))
            .collect::<Result<_>>()?;
        let mut weights = vec![vec![0.0; self.heads]; sources.len()];
        for h in 0..self.heads {
            let alpha = softmax(&logits.iter().map(|x| x[h]).collect::<Vec<_>>());
            for (j, a) in alpha.into_iter().enumerate() {
                weights[j][h] = a;
            }
        }
        let l = self.layout();
        let hc = self.heads * self.classes;
        let mut output = self.parameters[l.bias..l.bias + self.classes].to_vec();
        for (j, &src) in sources.iter().enumerate() {
            for (h, &weight) in weights[j].iter().enumerate() {
                for (c, value) in output.iter_mut().enumerate() {
                    *value +=
                        weight * cache.values[src * hc + h * self.classes + c] / self.heads as f64;
                }
            }
        }
        Ok(EdgeEvidence {
            destination: dst,
            sources: sources.clone(),
            logits,
            weights,
            output,
        })
    }
    /// Evaluate selected destinations with their complete original neighborhoods. Training-only
    /// sparse destinations are NOT an induced graph: source features can come from the full graph.
    pub fn compute(&self, g: &Graph, nodes: &[usize], backward: bool) -> Result<Output> {
        if nodes.is_empty() || nodes.iter().any(|&i| i >= g.labels.len()) {
            return Err("empty or out-of-range node selection".into());
        }
        let cache = self.prepare(g)?;
        let l = self.layout();
        let hc = self.heads * self.classes;
        let width = if self.kind == Kind::Qgat { DIM } else { hc };
        let circuit = if self.kind == Kind::Qgat {
            Some(self.circuit()?)
        } else {
            None
        };
        let mut grad = if backward {
            vec![0.0; l.count]
        } else {
            Vec::new()
        };
        let mut gvalues = if backward {
            vec![0.0; cache.values.len()]
        } else {
            Vec::new()
        };
        let mut gleft = if backward {
            vec![0.0; cache.left.len()]
        } else {
            Vec::new()
        };
        let mut gright = if backward {
            vec![0.0; cache.right.len()]
        } else {
            Vec::new()
        };
        let mut loss = 0.0;
        let mut correct = 0;
        let mut edges = 0;
        for &dst in nodes {
            let segment = self.segment(g, &cache, dst, circuit.as_ref())?;
            edges += segment.sources.len();
            let probabilities = softmax(&segment.output);
            let maximum = segment
                .output
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            loss += maximum
                + (segment
                    .output
                    .iter()
                    .map(|&x| (x - maximum).exp())
                    .sum::<f64>())
                .ln()
                - segment.output[g.labels[dst]];
            let prediction = probabilities
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            correct += usize::from(prediction == g.labels[dst]);
            if !backward {
                continue;
            }
            let dout: Vec<_> = probabilities
                .iter()
                .enumerate()
                .map(|(c, &p)| (p - f64::from(c == g.labels[dst])) / nodes.len() as f64)
                .collect();
            for c in 0..self.classes {
                grad[l.bias + c] += dout[c];
            }
            let mut means = vec![0.0; hc];
            for (j, &src) in segment.sources.iter().enumerate() {
                for h in 0..self.heads {
                    for c in 0..self.classes {
                        means[h * self.classes + c] +=
                            segment.weights[j][h] * cache.values[src * hc + h * self.classes + c];
                    }
                }
            }
            for (j, &src) in segment.sources.iter().enumerate() {
                let mut dlogit = vec![0.0; self.heads.max(WIRES)];
                for (h, dl) in dlogit.iter_mut().take(self.heads).enumerate() {
                    for (c, &dc) in dout.iter().enumerate() {
                        let k = h * self.classes + c;
                        gvalues[src * hc + k] += dc * segment.weights[j][h] / self.heads as f64;
                        *dl += dc * segment.weights[j][h] * (cache.values[src * hc + k] - means[k])
                            / self.heads as f64;
                    }
                }
                match self.kind {
                    Kind::Qgat => {
                        let (unit, norm) = Self::encoded(&cache, dst, src)?;
                        let (ga, gi) = circuit
                            .as_ref()
                            .unwrap()
                            .vjp(&unit, dlogit[..WIRES].try_into()?);
                        let gi = normalize_vjp(&unit, norm, &gi)?;
                        for k in 0..ANGLES {
                            grad[l.angles + k] += ga[k];
                        }
                        for k in 0..DIM {
                            gleft[dst * DIM + k] += gi[k].a.0;
                            gright[src * DIM + k] += gi[k].a.0;
                        }
                    }
                    Kind::Gatv2 => {
                        for (h, &dl) in dlogit.iter().take(self.heads).enumerate() {
                            for c in 0..self.classes {
                                let k = h * self.classes + c;
                                let pre = cache.left[dst * hc + k] + cache.values[src * hc + k];
                                grad[l.attention + k] +=
                                    dl * if pre < 0.0 { 0.2 * pre } else { pre };
                                let gp = dl
                                    * self.parameters[l.attention + k]
                                    * if pre < 0.0 { 0.2 } else { 1.0 };
                                gleft[dst * hc + k] += gp;
                                gvalues[src * hc + k] += gp;
                            }
                        }
                    }
                }
            }
        }
        if backward {
            for (node, x) in g.features.iter().enumerate() {
                if self.kind == Kind::Qgat {
                    for k in 0..DIM {
                        let a = gleft[node * width + k];
                        let b = gright[node * width + k];
                        if a == 0.0 && b == 0.0 {
                            continue;
                        }
                        for j in 0..hc {
                            grad[l.left + k * hc + j] += a * cache.values[node * hc + j];
                            grad[l.right + k * hc + j] += b * cache.values[node * hc + j];
                            gvalues[node * hc + j] += a * self.parameters[l.left + k * hc + j]
                                + b * self.parameters[l.right + k * hc + j];
                        }
                        for &(f, v) in x {
                            grad[l.raw_left + k * self.features + f] += a * v;
                            grad[l.raw_right + k * self.features + f] += b * v;
                        }
                    }
                } else {
                    for k in 0..hc {
                        let a = gleft[node * hc + k];
                        if a != 0.0 {
                            for &(f, v) in x {
                                grad[l.left + k * self.features + f] += a * v;
                            }
                        }
                    }
                }
                for k in 0..hc {
                    let gv = gvalues[node * hc + k];
                    if gv != 0.0 {
                        for &(f, v) in x {
                            grad[k * self.features + f] += gv * v;
                        }
                    }
                }
            }
            if grad.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite native gradient".into());
            }
        }
        Ok(Output {
            loss: loss / nodes.len() as f64,
            accuracy: correct as f64 / nodes.len() as f64,
            edges,
            gradient: grad,
        })
    }
}
