use anyhow::{Result, bail};
use webtrain_data_provider::{Dataset, Split};

#[cfg(feature = "legacy-hf")]
mod harness;
mod task_types;
#[cfg(feature = "legacy-hf")]
mod tasks;
mod traits;

#[cfg(feature = "legacy-hf")]
pub use harness::{
    EvalTaskOptions, PROGRESS_BAR_TEMPLATE, PreparedTask, progress_bar_template_with_task,
};
pub use task_types::{Task, TaskType, PreparedTaskResult};
#[cfg(feature = "legacy-hf")]
pub use tasks::{
    ArcChallenge, ArcEasy, BoolQ, CEval, Hellaswag, MMLU, MMLUCF, MMLUPro, OpenbookQA, PIQA,
};

pub const ASCII_UPPERCASE: [&str; 26] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z",
];

#[cfg(feature = "legacy-hf")]
pub const ALL_TASK_NAMES: [&str; 10] = [
    ArcChallenge::name(),
    ArcEasy::name(),
    BoolQ::name(),
    CEval::name(),
    Hellaswag::name(),
    MMLUPro::name(),
    MMLU::name(),
    MMLUCF::name(),
    OpenbookQA::name(),
    PIQA::name(),
];

#[cfg(feature = "legacy-hf")]
pub fn load_dataset(
    repo_id: &str,
    revision: Option<String>,
    split: Split,
    subset: Option<String>,
) -> Result<Dataset> {
    let repo_files = webtrain_data_provider::download_dataset_repo_sync(
        repo_id,
        Some(revision.unwrap_or("refs/convert/parquet".to_owned())),
        None,
        None,
        true,
    )?;
    Dataset::load_dataset(&repo_files, Some(split), subset)
}

pub fn tasktype_from_name(name: &str) -> Result<TaskType> {
    match name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .as_str()
    {
        #[cfg(feature = "legacy-hf")]
        "arc_challenge" => ArcChallenge::load(),
        #[cfg(feature = "legacy-hf")]
        "arc_easy" => ArcEasy::load(),
        #[cfg(feature = "legacy-hf")]
        "boolq" => BoolQ::load(),
        #[cfg(feature = "legacy-hf")]
        "ceval_valid" => CEval::load(),
        #[cfg(feature = "legacy-hf")]
        "hellaswag" => Hellaswag::load(),
        #[cfg(feature = "legacy-hf")]
        "mmlu_pro" => MMLUPro::load(),
        #[cfg(feature = "legacy-hf")]
        "mmlu" => MMLU::load(),
        #[cfg(feature = "legacy-hf")]
        "mmlu_cf" => MMLUCF::load(),
        #[cfg(feature = "legacy-hf")]
        "openbookqa" => OpenbookQA::load(),
        #[cfg(feature = "legacy-hf")]
        "piqa" => PIQA::load(),
        _ => bail!("Unknown task {name}"),
    }
}
