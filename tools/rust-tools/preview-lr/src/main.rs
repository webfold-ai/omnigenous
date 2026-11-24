use plotters::prelude::*;
use peregrine_coordinator::{CoordinatorConfig, model::Model};
use serde::Deserialize;
use std::path::PathBuf;

struct Args {
    config_path: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Config {
    pub config: CoordinatorConfig,
    pub model: Model,
}
fn main() -> anyhow::Result<()> {
    let raw_args = peregrine_core::cli::Args::parse(std::env::args().skip(1));
    let args = Args {
        config_path: raw_args.positionals().first().map(PathBuf::from),
    };

    let config_path = args.config_path.unwrap();

    let config: Config = toml::from_str(&std::fs::read_to_string(&config_path)?)?;

    let Model::LLM(llm) = config.model;
    let steps = config.config.total_steps;
    let lr = llm.lr_schedule;

    let root = BitMapBackend::new("lr-plot.png", (steps.min(10_000), 1024)).into_drawing_area();
    root.fill(&WHITE)?;

    let all_vals: Vec<_> = (0..steps)
        .map(|step| (step as f64, lr.get_lr(step)))
        .collect();
    let min = all_vals
        .iter()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap()
        .1;
    let max = all_vals
        .iter()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap()
        .1;
    let mut chart = ChartBuilder::on(&root)
        .caption(
            format!("LR of {}", config_path.display()),
            ("sans-serif", 24).into_font(),
        )
        .margin(16)
        .x_label_area_size(100)
        .y_label_area_size(100)
        .build_cartesian_2d(-0f64..(steps as f64), min..max)?;

    chart.configure_mesh().draw()?;

    chart.draw_series(LineSeries::new(all_vals, &RED))?;

    root.present()?;

    Ok(())
}
