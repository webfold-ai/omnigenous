//! Full-batch Adam, deterministic validation selection and authenticated native checkpoints.
use crate::{
    data::{sha256, Graph, Result, Split},
    model::{Kind, Model},
};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, time::Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub seed: u64,
    pub split_seed: u64,
    pub epochs: usize,
    pub learning_rate: f64,
    pub heads: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 120,
            split_seed: 120,
            epochs: 100,
            learning_rate: 0.02,
            heads: 4,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Adam {
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    pub step: usize,
}
impl Adam {
    pub fn new(n: usize) -> Self {
        Self {
            first: vec![0.0; n],
            second: vec![0.0; n],
            step: 0,
        }
    }
    pub fn update(&mut self, p: &mut [f64], g: &[f64], lr: f64) -> Result<()> {
        if p.len() != g.len()
            || p.len() != self.first.len()
            || p.len() != self.second.len()
            || !(lr > 0.0 && lr.is_finite())
            || g.iter().any(|v| !v.is_finite())
        {
            return Err("invalid optimizer state or gradient".into());
        }
        self.step += 1;
        let b1 = 1.0 - 0.9f64.powf(self.step as f64);
        let b2 = 1.0 - 0.999f64.powf(self.step as f64);
        for i in 0..p.len() {
            self.first[i] = 0.9 * self.first[i] + 0.1 * g[i];
            self.second[i] = 0.999 * self.second[i] + 0.001 * g[i] * g[i];
            p[i] -= lr * (self.first[i] / b1) / ((self.second[i] / b2).sqrt() + 1e-8);
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite updated parameter".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Epoch {
    pub epoch: usize,
    pub train_loss_before_update: f64,
    pub validation_loss: f64,
    pub validation_accuracy: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct State {
    pub version: u32,
    pub model: Model,
    pub optimizer: Adam,
    pub config: Config,
    pub split: Split,
    pub data_sha256: String,
    pub epoch: usize,
    pub best_epoch: usize,
    pub best_validation_loss: f64,
    pub best_parameters: Vec<f64>,
    pub initial_parameters: Vec<f64>,
    pub history: Vec<Epoch>,
    pub training_seconds: f64,
    pub selection_seconds: f64,
    pub training_edge_passes: usize,
}
impl State {
    pub fn new(g: &Graph, kind: Kind, config: Config, split: Split) -> Result<Self> {
        validate_split(g, &split)?;
        if config.epochs == 0 || !(config.learning_rate > 0.0 && config.learning_rate.is_finite()) {
            return Err("invalid training budget/rate".into());
        }
        let model = Model::new(kind, g.dims, g.classes, config.heads, config.seed)?;
        let validation = model.compute(g, &split.validation, false)?;
        Ok(Self {
            version: 1,
            optimizer: Adam::new(model.parameters.len()),
            config,
            split,
            data_sha256: g.input_sha256.clone(),
            epoch: 0,
            best_epoch: 0,
            best_validation_loss: validation.loss,
            best_parameters: model.parameters.clone(),
            initial_parameters: model.parameters.clone(),
            model,
            history: Vec::new(),
            training_seconds: 0.0,
            selection_seconds: 0.0,
            training_edge_passes: 0,
        })
    }
    pub fn verify(&self, g: &Graph) -> Result<()> {
        validate_split(g, &self.split)?;
        let n = self.model.layout().count;
        if self.version != 1
            || self.data_sha256 != g.input_sha256
            || self.epoch != self.optimizer.step
            || self.epoch != self.history.len()
            || self.epoch > self.config.epochs
            || self.best_epoch > self.epoch
            || self.config.heads != self.model.heads
            || self.model.features != g.dims
            || self.model.classes != g.classes
            || [
                self.model.parameters.len(),
                self.initial_parameters.len(),
                self.best_parameters.len(),
                self.optimizer.first.len(),
                self.optimizer.second.len(),
            ]
            .iter()
            .any(|&x| x != n)
        {
            return Err("checkpoint identity/shape/epoch violation".into());
        }
        if self
            .model
            .parameters
            .iter()
            .chain(&self.initial_parameters)
            .chain(&self.best_parameters)
            .chain(&self.optimizer.first)
            .chain(&self.optimizer.second)
            .any(|x| !x.is_finite())
        {
            return Err("nonfinite checkpoint".into());
        }
        Ok(())
    }
    pub fn step(&mut self, g: &Graph) -> Result<()> {
        if self.epoch >= self.config.epochs {
            return Err("declared update budget exhausted".into());
        }
        let start = Instant::now();
        let training = self.model.compute(g, &self.split.train, true)?;
        self.optimizer.update(
            &mut self.model.parameters,
            &training.gradient,
            self.config.learning_rate,
        )?;
        self.training_seconds += start.elapsed().as_secs_f64();
        self.training_edge_passes += training.edges;
        let start = Instant::now();
        let validation = self.model.compute(g, &self.split.validation, false)?;
        self.selection_seconds += start.elapsed().as_secs_f64();
        self.epoch += 1;
        if validation.loss < self.best_validation_loss {
            self.best_validation_loss = validation.loss;
            self.best_parameters.clone_from(&self.model.parameters);
            self.best_epoch = self.epoch;
        }
        self.history.push(Epoch {
            epoch: self.epoch,
            train_loss_before_update: training.loss,
            validation_loss: validation.loss,
            validation_accuracy: validation.accuracy,
        });
        Ok(())
    }
    pub fn selected(&self) -> Model {
        let mut m = self.model.clone();
        m.parameters.clone_from(&self.best_parameters);
        m
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let payload = serde_json::to_string(self)?;
        let envelope = serde_json::json!({"sha256":sha256(payload.as_bytes()),"payload":payload});
        let temporary = path.with_extension("json.new");
        fs::write(&temporary, serde_json::to_vec(&envelope)?)?;
        fs::rename(temporary, path)?;
        Ok(())
    }
    pub fn load(path: &Path, g: &Graph) -> Result<Self> {
        let e: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
        let payload = e["payload"].as_str().ok_or("checkpoint payload missing")?;
        if e["sha256"].as_str() != Some(&sha256(payload.as_bytes())) {
            return Err("checkpoint digest mismatch".into());
        }
        let state: Self = serde_json::from_str(payload)?;
        state.verify(g)?;
        Ok(state)
    }
}
fn validate_split(g: &Graph, s: &Split) -> Result<()> {
    let mut ids = std::collections::BTreeSet::new();
    for group in [&s.train, &s.validation, &s.test] {
        if group.is_empty() {
            return Err("empty partition".into());
        }
        for &i in group {
            if i >= g.labels.len() || !ids.insert(i) {
                return Err("overlapping or out-of-range partition".into());
            }
        }
    }
    Ok(())
}
pub fn peak_rss_kib() -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|l| l.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

pub fn report(g: &Graph, s: &State) -> Result<serde_json::Value> {
    let selected = s.selected();
    let train = selected.compute(g, &s.split.train, false)?;
    let validation = selected.compute(g, &s.split.validation, false)?;
    let test = selected.compute(g, &s.split.test, false)?;
    let initial = Model {
        parameters: s.initial_parameters.clone(),
        ..s.model.clone()
    };
    let initial_train = initial.compute(g, &s.split.train, false)?;
    let l = s.model.layout();
    let delta = |range: std::ops::Range<usize>| {
        range
            .map(|i| (s.model.parameters[i] - s.initial_parameters[i]).abs())
            .fold(0.0, f64::max)
    };
    let max_angle_delta = if s.model.kind == Kind::Qgat {
        Some(delta(
            l.angles..l.angles + apeiron_spinor::numeric::register::spinor::ANGLES,
        ))
    } else {
        None
    };
    Ok(serde_json::json!({
        "schema":"native-spinor-qgat-v1","kind":s.model.kind,"config":s.config,"input_sha256":s.data_sha256,
        "split_sha256":sha256(&serde_json::to_vec(&s.split)?),"split_counts":{"train":s.split.train.len(),"validation":s.split.validation.len(),"test":s.split.test.len()},
        "graph":{"nodes":g.labels.len(),"features":g.dims,"classes":g.classes,"directed_edges_with_self_loops":g.edges(),"feature_nonzeros":g.features.iter().map(Vec::len).sum::<usize>()},
        "architecture":{"layers":1,"heads":s.model.heads,"value_width_per_head":s.model.classes,"merge":"mean","output":"class logits","dropout":0.0,"weight_decay":0.0,"dtype":"f64","wires":if s.model.kind==Kind::Qgat{Some(5)}else{None},"blocks":if s.model.kind==Kind::Qgat{Some(2)}else{None},"ranges":if s.model.kind==Kind::Qgat{Some([1,2])}else{None}},
        "parameters":s.model.parameters.len(),"circuit_angles":if s.model.kind==Kind::Qgat{30}else{0},
        "updates_executed":s.epoch,"selection":"minimum validation cross-entropy, including epoch 0; strict improvement; earliest tie","selected_epoch":s.best_epoch,
        "initial_train_loss":initial_train.loss,"selected_train_loss":train.loss,"selected_validation_loss":validation.loss,"selected_validation_accuracy":validation.accuracy,
        "held_out_test_loss":test.loss,"held_out_test_accuracy":test.accuracy,"training_seconds":s.training_seconds,"validation_selection_seconds":s.selection_seconds,
        "training_edge_passes":s.training_edge_passes,"training_edges_per_second":s.training_edge_passes as f64/s.training_seconds,
        "edge_throughput_scope":"logical supervised destination-source edges per update / forward+analytic backward+Adam wall time; includes all-node projection preparation; excludes validation/test/checkpoint IO",
        "peak_process_rss_kib":peak_rss_kib(),"max_angle_update_abs":max_angle_delta,"max_value_projection_update_abs":delta(l.w..l.bias),
        "max_attention_projection_update_abs":delta(l.left..if s.model.kind==Kind::Qgat{l.angles}else{l.attention}),
        "final_parameter_sha256":sha256(&serde_json::to_vec(&s.model.parameters)?),"selected_parameter_sha256":sha256(&serde_json::to_vec(&s.best_parameters)?),
        "limitations":["single seed pilot; experimental stratified split, not paper or public Planetoid split","one final graph-attention layer, not paper's two-layer tuned architecture","no dropout, residual or hyperparameter search in either arm","classical exact state-vector simulation on CPU, not quantum hardware","no claim of quantum advantage or reproduction of published accuracy"]
    }))
}
