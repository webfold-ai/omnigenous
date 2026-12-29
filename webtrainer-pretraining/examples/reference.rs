use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};
use webtrainer_pretraining::{ntxent, ntxent_cached, ntxent_matrix};
fn main() {
    let a = env::args().collect::<Vec<_>>();
    assert!(a.len() == 5 || a.len() == 6);
    let engine = match a.get(5).map(String::as_str) {
        Some("matrix") => ntxent_matrix,
        Some("cached") => ntxent_cached,
        _ => ntxent,
    };
    let b = a[1].parse::<usize>().unwrap();
    let d = a[2].parse::<usize>().unwrap();
    let reps = a[3].parse::<usize>().unwrap();
    assert!(reps > 0);
    let z = (0..2 * b * d)
        .map(|i| {
            (((i as f64 * 0.71).sin() + 0.7 * (i as f64 * 0.127).cos()) * 0.9 * 4294967296.).round()
                as i64
        })
        .collect::<Vec<_>>();
    let (loss, g) = engine(&z, b, d, 0.5).unwrap();
    let mut out = BufWriter::new(File::create(&a[4]).unwrap());
    writeln!(out, "{b}\t{d}\t{loss:.17}").unwrap();
    for (x, y) in z.iter().zip(&g) {
        writeln!(out, "{x}\t{y}").unwrap()
    }
    out.flush().unwrap();
    let mut elapsed = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        std::hint::black_box(engine(&z, b, d, 0.5).unwrap());
        elapsed.push(t.elapsed().as_secs_f64() * 1000.);
    }
    elapsed.sort_by(f64::total_cmp);
    println!(
        "batch={b} dim={d} repetitions={reps} native_median_ms={:.6}",
        elapsed[reps / 2]
    );
}
