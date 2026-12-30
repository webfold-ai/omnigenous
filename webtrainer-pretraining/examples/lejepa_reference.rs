use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};
use webtrainer_pretraining::lejepa::{directions, objective};
fn main() {
    let a = env::args().collect::<Vec<_>>();
    let v = a[1].parse::<usize>().unwrap();
    let b = a[2].parse::<usize>().unwrap();
    let d = a[3].parse::<usize>().unwrap();
    let g = a[4].parse::<usize>().unwrap();
    let s = a[5].parse::<usize>().unwrap();
    let reps = a[6].parse::<usize>().unwrap();
    let mut z = (0..v * b * d)
        .map(|i| {
            (((i as f64 * 0.71).sin() + 0.7 * (i as f64 * 0.127).cos()) * 0.9 * 4294967296.).round()
                as i64
        })
        .collect::<Vec<_>>();
    let mut axis = directions(d, s, 20261229, 3).unwrap();
    if a.get(8).map(String::as_str) == Some("--opposed-views") {
        assert_eq!((v, b, d, g, s), (2, 2, 2, 1, 1));
        z = [-1., 0., -0.5, 0., 0.5, 0., 1., 0.]
            .map(|x| (x * 4294967296.) as i64)
            .to_vec();
        axis = vec![4294967296, 0];
    }
    let (terms, grad) = objective(&z, v, b, d, g, &axis).unwrap();
    let mut out = BufWriter::new(File::create(&a[7]).unwrap());
    writeln!(
        out,
        "{v}\t{b}\t{d}\t{g}\t{s}\t{:.17}\t{:.17}\t{:.17}",
        terms.total, terms.invariance, terms.sigreg
    )
    .unwrap();
    for (&x, &y) in z.iter().zip(&grad) {
        writeln!(out, "{x}\t{y}").unwrap();
    }
    for x in &axis {
        writeln!(out, "{x}").unwrap();
    }
    out.flush().unwrap();
    let mut ms = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        std::hint::black_box(objective(&z, v, b, d, g, &axis).unwrap());
        ms.push(t.elapsed().as_secs_f64() * 1000.)
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "views={v} batch={b} dim={d} global={g} slices={s} reps={reps} native_median_ms={:.6}",
        ms[reps / 2]
    );
}
