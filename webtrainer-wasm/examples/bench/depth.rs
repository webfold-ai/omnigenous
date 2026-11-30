//! Framed byte examples on stdin. A single process owns each model/run.
use std::{
    error::Error,
    io::{self, BufRead},
    path::Path,
    time::Instant,
};
use webtrainer_wasm::depth::{self, Arm, CONTEXT, Model, VisitStats, Work};

fn decode(hex: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if hex.len() % 2 != 0 || hex.len() / 2 > CONTEXT + 1 || !hex.is_ascii() {
        return Err("invalid byte record".into());
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&hex[i..i + 2], 16)?))
        .collect()
}
fn encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn fit(
    arm: Arm,
    seed: u64,
    limit: usize,
    path: &Path,
    cap: u64,
    time_cap: u128,
) -> Result<(), Box<dyn Error>> {
    if !(1..=4096).contains(&limit) {
        return Err("updates outside protocol".into());
    }
    let mut m = Model::new(arm, seed);
    let mut work = Work::default();
    let mut stats: [VisitStats; 2] = Default::default();
    let (mut updates, mut tokens, mut labels) = (0, 0, 0);
    let start = Instant::now();
    for line in io::stdin().lock().lines().take(limit) {
        if work.total() >= cap || start.elapsed().as_nanos() >= time_cap {
            break;
        }
        let line = line?;
        let (mask, hex) = line
            .split_once('\t')
            .ok_or("expected first-target and hex")?;
        let first: usize = mask.parse()?;
        let bytes = decode(hex)?;
        if first == 0 || first >= bytes.len() || bytes.len() > 129 {
            return Err("invalid training window".into());
        }
        let (_, cost) = m.fit(&bytes, first, &mut stats);
        work.accumulate(cost);
        tokens += bytes.len() - 1;
        labels += bytes.len() - first;
        updates += 1;
    }
    let ns = start.elapsed().as_nanos();
    if updates == 0 || (updates < limit && work.total() < cap && ns < time_cap) {
        return Err("incomplete training stream".into());
    }
    m.save(path)?;
    println!(
        "fit\t{updates}\t{tokens}\t{labels}\t{}\t{}\t{}\t{ns}\t{}",
        work.forward,
        work.backward,
        work.optimizer,
        arm.parameters() * 8
    );
    for (i, s) in stats.iter().enumerate() {
        println!(
            "visit\t{i}\t{}\t{}\t{}\t{:?}",
            s.count, s.gate_sum, s.delta_squared, s.gate_bins
        );
    }
    Ok(())
}

fn eval(arm: Arm, path: &Path) -> Result<(), Box<dyn Error>> {
    let m = Model::load(path, arm)?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (op, hex) = line.split_once('\t').ok_or("expected operation and hex")?;
        let bytes = decode(hex)?;
        if op == "nll" {
            if bytes.len() < 2 {
                return Err("empty bpb denominator".into());
            }
            let (mean, w) = m.nats(&bytes);
            println!(
                "nll\t{}\t{:.17}\t{}",
                bytes.len() - 1,
                mean * (bytes.len() - 1) as f64,
                w.forward
            );
        } else {
            let limit: usize = op.parse()?;
            if !(1..=96).contains(&limit) || bytes.is_empty() || bytes.len() + limit - 1 > CONTEXT {
                return Err("prompt outside frozen budget".into());
            }
            let p = m.answer(&bytes, limit);
            let state: Vec<_> = p.readout.iter().flat_map(|x| x.to_le_bytes()).collect();
            println!(
                "answer\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                encode(&p.bytes),
                encode(&state),
                p.prefill_ns,
                p.decode_ns,
                p.prefill_work,
                p.work.forward,
                p.state_bytes,
                p.kv_bytes,
                encode(&p.persistent_hash),
                p.resident_bytes
            );
        }
    }
    Ok(())
}

pub fn run(args: Vec<String>) -> Result<(), Box<dyn Error>> {
    match args.as_slice() {
        [cmd,dir] if cmd == "fixture" => depth::fixture(Path::new(dir)),
        [cmd,arm,seed,steps,path,flops,ns] if cmd == "fit" => {
            fit(Arm::parse(arm)?,seed.parse()?,steps.parse()?,Path::new(path),flops.parse()?,ns.parse()?)
        }
        [cmd,arm,path] if cmd == "eval" => eval(Arm::parse(arm)?,Path::new(path)),
        _ => Err("bench depth {fixture NEW_DIR | fit ARM SEED UPDATES NEW_SEED FLOPS NS | eval ARM SEED}".into()),
    }
}
