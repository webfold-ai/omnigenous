use crate::traits::{GenerateUntilTask, LogLikelihoodTask};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::fmt::Display;

pub enum TaskType {
    LogLikelihood(Box<dyn LogLikelihoodTask>),
    GenerateUntil(Box<dyn GenerateUntilTask>),
}

pub struct Task {
    pub task_type: TaskType,
    pub num_fewshot: usize,
    rand: ChaCha8Rng,
}

impl Task {
    pub fn new(task_type: TaskType, num_fewshot: usize, random_seed: u64) -> Self {
        let mut seed = [0u8; 32];
        seed[24..32].copy_from_slice(&random_seed.to_be_bytes());
        Task { task_type, num_fewshot, rand: ChaCha8Rng::from_seed(seed) }
    }
}

impl Display for Task {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.task_type {
            TaskType::LogLikelihood(x) => write!(f, "{x}"),
            TaskType::GenerateUntil(x) => write!(f, "{x}"),
        }
    }
}

pub struct PreparedTaskResult {
    pub accuracy: f64,
    pub name: String,
}
