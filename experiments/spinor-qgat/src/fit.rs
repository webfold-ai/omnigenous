//! Checkpointed training for callers that explicitly select the two-layer graph experiment.
use crate::{
    data::{sha256, Graph, Result, Split},
    model::Kind,
    network::{Architecture, DropoutMasks, Network},
    optimization::{AdamW, AdamWState, Cosine},
};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    kind: Kind,
    architecture: Architecture,
    seed: u64,
    schedule: Cosine,
    adamw: AdamW,
    feature_dropout: f64,
    attention_dropout: f64,
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    version: u32,
    network: Network,
    optimizer: AdamWState,
    adamw: AdamW,
    schedule: Cosine,
    seed: u64,
    feature_dropout: f64,
    attention_dropout: f64,
    graph_sha256: String,
    split_sha256: String,
}

impl Checkpoint {
    fn new(config: Config, graph: &Graph, split: &Split) -> Result<Self> {
        let network = Network::new(
            config.kind,
            graph.dims,
            graph.classes,
            config.architecture,
            config.seed,
        )?;
        Ok(Self {
            version: 2,
            optimizer: AdamWState::new(network.parameters.len()),
            network,
            adamw: config.adamw,
            schedule: config.schedule,
            seed: config.seed,
            feature_dropout: config.feature_dropout,
            attention_dropout: config.attention_dropout,
            graph_sha256: graph.input_sha256.clone(),
            split_sha256: sha256(&serde_json::to_vec(split)?),
        })
    }

    fn verify(&self, graph: &Graph, split: &Split) -> Result<()> {
        let layers = self.network.layers()?;
        let count = layers[0]
            .layout()?
            .count
            .checked_add(layers[1].layout()?.count)
            .ok_or("parameter count overflow")?;
        if self.version != 2
            || self.graph_sha256 != graph.input_sha256
            || self.split_sha256 != sha256(&serde_json::to_vec(split)?)
            || self.network.features != graph.dims
            || self.network.classes != graph.classes
            || self.network.parameters.len() != count
            || self.optimizer.first.len() != count
            || self.optimizer.second.len() != count
            || self.optimizer.second.iter().any(|v| *v < 0.0)
            || !(0.0..1.0).contains(&self.feature_dropout)
            || !(0.0..1.0).contains(&self.attention_dropout)
            || !(0.0..1.0).contains(&self.adamw.beta1)
            || !(0.0..1.0).contains(&self.adamw.beta2)
            || self.adamw.epsilon <= 0.0
            || self.adamw.weight_decay < 0.0
        {
            return Err("invalid two-layer settings or checkpoint for this graph and split".into());
        }
        self.schedule.rate(self.optimizer.count)?;
        Ok(())
    }

    fn step(&mut self, graph: &Graph, split: &Split) -> Result<()> {
        let step = self.optimizer.count;
        let masks = DropoutMasks::for_step(
            graph,
            &self.network.architecture,
            self.feature_dropout,
            self.attention_dropout,
            self.seed,
            step,
        )?;
        let pass = self
            .network
            .compute(graph, &split.train, &masks, true, false)?;
        self.optimizer.update(
            &mut self.network.parameters,
            &pass.gradient,
            &self.adamw,
            self.schedule.rate(step)?,
        )
    }

    fn save(&self, dir: &Path) -> Result<()> {
        let temp = dir.join(".two-layer.checkpoint.tmp");
        fs::write(&temp, serde_json::to_vec(self)?)?;
        fs::rename(temp, dir.join("last.checkpoint.json"))?;
        Ok(())
    }
}

/// A fresh fit reads its settings from disk. A resume takes all settings and optimizer
/// moments from the checkpoint. Both use the same next-update count for dropout and cosine.
pub fn run(graph: &Graph, split: &Split, dir: &Path, config: Option<&Path>) -> Result<()> {
    if config.is_some() {
        fs::create_dir_all(dir)?;
    }
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".two-layer.lock"))?;
    lock.try_lock()?;
    let path = dir.join("last.checkpoint.json");
    let mut state = if let Some(config) = config {
        if path.try_exists()? {
            return Err(
                "checkpoint already exists; use resume or choose an empty output directory".into(),
            );
        }
        Checkpoint::new(serde_json::from_slice(&fs::read(config)?)?, graph, split)?
    } else {
        serde_json::from_slice::<Checkpoint>(&fs::read(&path)?).map_err(|e| {
            format!("invalid two-layer checkpoint (historical files use pilot-resume): {e}")
        })?
    };
    state.verify(graph, split)?;
    if config.is_some() {
        state.save(dir)?;
    }
    while state.optimizer.count < state.schedule.updates {
        state.step(graph, split)?;
        state.save(dir)?;
    }
    println!(
        "{}",
        serde_json::json!({"kind":state.network.kind, "layers":2, "updates":state.optimizer.count, "checkpoint":path})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_layer_train_and_resume_replay_each_selected_model() -> Result<()> {
        let graph = Graph::toy();
        let split = Split {
            train: vec![0, 1, 2],
            validation: vec![3],
            test: vec![4],
        };
        let root = std::env::temp_dir().join(format!(
            "two-layer-fit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&root)?;
        for kind in [Kind::Qgat, Kind::Gatv2] {
            let config = serde_json::to_vec(&serde_json::json!({
                "kind":kind, "architecture":Architecture { hidden_per_head: 2, heads:[2,2], ..Architecture::default() },
                "seed":43, "schedule":{"base":0.002,"minimum":0.0001,"updates":2},
                "adamw":AdamW::default(), "feature_dropout":0.1, "attention_dropout":0.1
            }))?;
            let dir = root.join(format!("{kind:?}"));
            let config_path = root.join("config.json");
            fs::write(&config_path, &config)?;
            run(&graph, &split, &dir, Some(&config_path))?;
            let path = dir.join("last.checkpoint.json");
            let completed = fs::read(&path)?;
            let state: Checkpoint = serde_json::from_slice(&completed)?;
            assert_eq!(state.network.kind, kind);
            assert_eq!(state.optimizer.count, 2);
            let mut interrupted =
                Checkpoint::new(serde_json::from_slice(&config)?, &graph, &split)?;
            assert_ne!(interrupted.network.parameters, state.network.parameters);
            interrupted.step(&graph, &split)?;
            interrupted.save(&dir)?;
            assert!(run(&graph, &split, &dir, Some(&config_path)).is_err());
            let mut wrong_split = split.clone();
            wrong_split.train.swap(0, 1);
            assert!(run(&graph, &wrong_split, &dir, None).is_err());
            run(&graph, &split, &dir, None)?;
            assert_eq!(fs::read(path)?, completed);
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
