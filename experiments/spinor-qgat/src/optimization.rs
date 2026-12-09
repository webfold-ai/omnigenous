//! Common f64 AdamW and cosine clock for BOTH corrected architectures.
use crate::data::Result;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdamW {
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
}
impl Default for AdamW {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdamWState {
    pub count: usize,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
}
impl AdamWState {
    pub fn new(parameters: usize) -> Self {
        Self {
            count: 0,
            first: vec![0.0; parameters],
            second: vec![0.0; parameters],
        }
    }
    /// Decoupled decay, including biases/angles; no gradient clipping or implicit exclusions.
    /// O(parameters) time/space. Validate the complete proposed update before mutating state.
    pub fn update(
        &mut self,
        parameters: &mut [f64],
        gradient: &[f64],
        hyper: &AdamW,
        rate: f64,
    ) -> Result<()> {
        let n = parameters.len();
        if gradient.len() != n
            || self.first.len() != n
            || self.second.len() != n
            || !rate.is_finite()
            || rate < 0.0
            || !hyper.beta1.is_finite()
            || !(0.0..1.0).contains(&hyper.beta1)
            || !hyper.beta2.is_finite()
            || !(0.0..1.0).contains(&hyper.beta2)
            || !hyper.epsilon.is_finite()
            || hyper.epsilon <= 0.0
            || !hyper.weight_decay.is_finite()
            || hyper.weight_decay < 0.0
            || parameters
                .iter()
                .chain(gradient)
                .chain(&self.first)
                .chain(&self.second)
                .any(|v| !v.is_finite())
            || self.second.iter().any(|v| *v < 0.0)
        {
            return Err("invalid AdamW shape/hyperparameter/state/gradient".into());
        }
        let count = self.count.checked_add(1).ok_or("AdamW clock overflow")?;
        let step_size = rate / (1.0 - hyper.beta1.powf(count as f64));
        let correction2 = (1.0 - hyper.beta2.powf(count as f64)).sqrt();
        let decay = 1.0 - rate * hyper.weight_decay;
        let mut proposed = Vec::with_capacity(n);
        let mut first = Vec::with_capacity(n);
        let mut second = Vec::with_capacity(n);
        for (i, &g) in gradient.iter().enumerate() {
            let m = self.first[i] + (g - self.first[i]) * (1.0 - hyper.beta1);
            let v = self.second[i] * hyper.beta2 + g * g * (1.0 - hyper.beta2);
            let p =
                parameters[i] * decay - step_size * m / (v.sqrt() / correction2 + hyper.epsilon);
            if !p.is_finite() || !m.is_finite() || !v.is_finite() {
                return Err("nonfinite proposed AdamW update; state unchanged".into());
            }
            proposed.push(p);
            first.push(m);
            second.push(v);
        }
        parameters.copy_from_slice(&proposed);
        self.first = first;
        self.second = second;
        self.count = count;
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cosine {
    pub base: f64,
    pub minimum: f64,
    pub updates: usize,
}
impl Cosine {
    /// t=0 is the first optimizer update's rate. Step the scheduler AFTER each update.
    pub fn rate(&self, t: usize) -> Result<f64> {
        if self.updates == 0
            || t > self.updates
            || !self.base.is_finite()
            || !self.minimum.is_finite()
            || self.base < self.minimum
            || self.minimum < 0.0
        {
            return Err("invalid cosine schedule/clock".into());
        }
        Ok(self.minimum
            + (self.base - self.minimum)
                * (1.0 + (std::f64::consts::PI * t as f64 / self.updates as f64).cos())
                / 2.0)
    }
}
