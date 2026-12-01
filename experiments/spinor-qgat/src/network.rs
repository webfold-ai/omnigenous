//! Two message-passing layers with hidden per-head channels and a complete hidden VJP.
use crate::{
    data::{Graph, Result},
    layers::{Features, LayerSpec, Merge, Visits},
    model::{softmax, Kind},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Architecture {
    pub hidden_per_head: usize,
    pub heads: [usize; 2],
    pub merges: [Merge; 2],
    pub bias: bool,
    pub residual: bool,
    /// Algorithm 1 adds the output skip after the activated hidden head merge.
    /// False remains an explicit PyG-style pre-activation control, not an implicit convention.
    #[serde(default)]
    pub residual_after_activation: bool,
}
impl Default for Architecture {
    fn default() -> Self {
        Self {
            hidden_per_head: 16,
            heads: [4, 4],
            merges: [Merge::Concat, Merge::Mean],
            bias: true,
            residual: true,
            residual_after_activation: true,
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DropoutMasks {
    /// Empty vectors mean identity/evaluation. Otherwise row-major, BEFORE each layer.
    pub features: [Vec<f64>; 2],
    /// Destination-major/source-major/head-major; AFTER segment softmax, no renormalization.
    pub attention: [Vec<f64>; 2],
}
impl DropoutMasks {
    /// Counter-based independent site streams, paired across arms. Runtime generation is Rust.
    /// O(N*(input+hidden)+E*(H1+H2)) time/space; zeros draw a coordinate just like dense dropout.
    pub fn for_step(
        g: &Graph,
        architecture: &Architecture,
        feature_p: f64,
        attention_p: f64,
        seed: u64,
        step: usize,
    ) -> Result<Self> {
        if !feature_p.is_finite()
            || !attention_p.is_finite()
            || !(0.0..1.0).contains(&feature_p)
            || !(0.0..1.0).contains(&attention_p)
        {
            return Err("dropout probabilities must be finite in [0,1)".into());
        }
        let hidden = if architecture.merges[0] == Merge::Concat {
            architecture
                .hidden_per_head
                .checked_mul(architecture.heads[0])
                .ok_or("hidden width overflow")?
        } else {
            architecture.hidden_per_head
        };
        let count = |a: usize, b: usize| a.checked_mul(b).ok_or("dropout shape overflow");
        let make = |len: usize, p: f64, site: u64| -> Vec<f64> {
            if p == 0.0 {
                return Vec::new();
            }
            (0..len)
                .map(|index| {
                    let key = seed
                        ^ (step as u64).wrapping_mul(0xd1b5_4a32_d192_ed03)
                        ^ site
                        ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut x = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    x ^= x >> 31;
                    let u = (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
                    if u < p {
                        0.0
                    } else {
                        1.0 / (1.0 - p)
                    }
                })
                .collect()
        };
        Ok(Self {
            features: [
                make(count(g.nodes(), g.dims)?, feature_p, 0xa731),
                make(count(g.nodes(), hidden)?, feature_p, 0xa732),
            ],
            attention: [
                make(
                    count(g.edges(), architecture.heads[0])?,
                    attention_p,
                    0xa733,
                ),
                make(
                    count(g.edges(), architecture.heads[1])?,
                    attention_p,
                    0xa734,
                ),
            ],
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Network {
    pub kind: Kind,
    pub features: usize,
    pub classes: usize,
    pub architecture: Architecture,
    /// Layer 0 then layer 1; each uses LayerSpec::layout's declared tensor order.
    pub parameters: Vec<f64>,
}
#[derive(Debug)]
pub struct Pass {
    pub loss: f64,
    pub accuracy: f64,
    pub correct: usize,
    /// ALL nodes' logits, independent of which nodes define the loss.
    pub logits: Vec<f64>,
    pub gradient: Vec<f64>,
    pub input_gradient: Vec<f64>,
    pub visits: [Visits; 2],
}
impl Network {
    pub fn new(
        kind: Kind,
        features: usize,
        classes: usize,
        architecture: Architecture,
        seed: u64,
    ) -> Result<Self> {
        let mut result = Self {
            kind,
            features,
            classes,
            architecture,
            parameters: Vec::new(),
        };
        let [first, second] = result.layers()?;
        result.parameters = first.initialize(seed ^ 0xc101)?;
        result.parameters.extend(second.initialize(seed ^ 0xc102)?);
        Ok(result)
    }
    pub fn layers(&self) -> Result<[LayerSpec; 2]> {
        if self.classes < 2 {
            return Err("classification requires at least two classes".into());
        }
        let a = &self.architecture;
        if a.merges[0] != Merge::Concat {
            return Err("hidden classifier merge is concat; per-head activated hidden mean is not reconstructed".into());
        }
        let first = LayerSpec {
            kind: self.kind,
            input: self.features,
            channels: a.hidden_per_head,
            heads: a.heads[0],
            merge: a.merges[0],
            bias: a.bias,
            residual: a.residual,
        };
        let hidden = first.layout()?.output;
        let second = LayerSpec {
            kind: self.kind,
            input: hidden,
            channels: self.classes,
            heads: a.heads[1],
            merge: a.merges[1],
            bias: a.bias,
            residual: a.residual,
        };
        if second.layout()?.output != self.classes {
            return Err("final merged width must equal class count".into());
        }
        Ok([first, second])
    }
    /// Two FULL graph forwards and, when requested, two FULL edge backwards.
    /// Masking only the loss cannot remove the hidden neighborhood or second-hop derivatives.
    pub fn compute(
        &self,
        g: &Graph,
        nodes: &[usize],
        masks: &DropoutMasks,
        backward: bool,
        input_gradient: bool,
    ) -> Result<Pass> {
        if g.dims != self.features
            || g.classes != self.classes
            || g.labels.len() != g.nodes()
            || nodes.is_empty()
            || nodes
                .iter()
                .any(|&n| n >= g.nodes() || g.labels[n] >= self.classes)
            || nodes
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != nodes.len()
        {
            return Err("network graph/loss mask mismatch".into());
        }
        let [first, second] = self.layers()?;
        let l1 = first.layout()?;
        let l2 = second.layout()?;
        if self.parameters.len()
            != l1
                .count
                .checked_add(l2.count)
                .ok_or("network parameter overflow")?
        {
            return Err("network parameter shape mismatch".into());
        }
        let (p1, p2) = self.parameters.split_at(l1.count);
        let x0 = Features::from_graph(g).masked(&masks.features[0])?;
        let mut c1 = first.forward(p1, &x0, g, &masks.attention[0])?;
        let activation_input = if self.architecture.residual_after_activation {
            &c1.aggregate
        } else {
            &c1.output
        };
        let hidden: Vec<_> = activation_input
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let activated = if x >= 0.0 { x } else { x.exp_m1() };
                activated
                    + if self.architecture.residual_after_activation {
                        c1.skip[i]
                    } else {
                        0.0
                    }
            })
            .collect();
        let x1 = Features::Dense {
            data: hidden,
            rows: g.nodes(),
            cols: l1.output,
        }
        .masked(&masks.features[1])?;
        let mut c2 = second.forward(p2, &x1, g, &masks.attention[1])?;
        let mut loss = 0.0;
        let mut correct = 0usize;
        let mut cotangent = if backward {
            vec![0.0; c2.output.len()]
        } else {
            Vec::new()
        };
        for &node in nodes {
            let logits = &c2.output[node * self.classes..(node + 1) * self.classes];
            let probabilities = softmax(logits);
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            loss += max + (logits.iter().map(|&v| (v - max).exp()).sum::<f64>()).ln()
                - logits[g.labels[node]];
            // First class wins ties, as torch.argmax does.
            let predicted =
                (1..self.classes)
                    .fold(0, |best, c| if logits[c] > logits[best] { c } else { best });
            correct += usize::from(predicted == g.labels[node]);
            if backward {
                for c in 0..self.classes {
                    cotangent[node * self.classes + c] =
                        (probabilities[c] - f64::from(c == g.labels[node])) / nodes.len() as f64;
                }
            }
        }
        loss /= nodes.len() as f64;
        if !loss.is_finite() {
            return Err("nonfinite cross entropy".into());
        }
        let mut gradient = Vec::new();
        let mut raw_gradient = Vec::new();
        if backward {
            let b2 = second.backward(p2, &x1, g, &masks.attention[1], &c2, &cotangent, true)?;
            c2.visits.backward_edges += b2.visits.backward_edges;
            c2.visits.circuit_forward_executions += b2.visits.circuit_forward_executions;
            c2.visits.circuit_adjoint_executions += b2.visits.circuit_adjoint_executions;
            let d_hidden: Vec<_> = b2
                .inputs
                .iter()
                .enumerate()
                .map(|(i, &v)| v * masks.features[1].get(i).copied().unwrap_or(1.0))
                .collect();
            let dh: Vec<_> = d_hidden
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    v * if activation_input[i] >= 0.0 {
                        1.0
                    } else {
                        activation_input[i].exp()
                    }
                })
                .collect();
            let d_skip = if self.architecture.residual_after_activation {
                &d_hidden
            } else {
                &dh
            };
            let b1 = first.backward_split(
                p1,
                &x0,
                g,
                &masks.attention[0],
                &c1,
                &dh,
                d_skip,
                input_gradient,
            )?;
            c1.visits.backward_edges += b1.visits.backward_edges;
            c1.visits.circuit_forward_executions += b1.visits.circuit_forward_executions;
            c1.visits.circuit_adjoint_executions += b1.visits.circuit_adjoint_executions;
            gradient = b1.parameters;
            gradient.extend(b2.parameters);
            raw_gradient = b1.inputs;
            for (i, v) in raw_gradient.iter_mut().enumerate() {
                *v *= masks.features[0].get(i).copied().unwrap_or(1.0);
            }
        }
        Ok(Pass {
            loss,
            accuracy: correct as f64 / nodes.len() as f64,
            correct,
            logits: c2.output,
            gradient,
            input_gradient: raw_gradient,
            visits: [c1.visits, c2.visits],
        })
    }
}
