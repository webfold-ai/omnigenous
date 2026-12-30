use webtrainer_pretraining::*;
// Independent unblocked f64 reference of the frozen upstream single-rank objective.
// It constructs the complete NxN cosine matrix, masking self only; no Nous kernel.
fn reference(z: &[f64], b: usize, d: usize, t: f64) -> f64 {
    let n = 2 * b;
    let p = z
        .chunks_exact(d)
        .map(|r| {
            let norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            r.iter().map(|v| v / norm).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut total = 0.;
    for i in 0..n {
        let logits = (0..n)
            .map(|j| {
                if j == i {
                    f64::NEG_INFINITY
                } else {
                    p[i].iter().zip(&p[j]).map(|(a, b)| a * b).sum::<f64>() / t
                }
            })
            .collect::<Vec<_>>();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        total +=
            max + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln() - logits[(i + b) % n]
    }
    total / n as f64
}
fn q(x: f64) -> i64 {
    (x * 4294967296.).round() as i64
}
#[test]
fn objective_and_two_sided_gradient() {
    let b = 19;
    let d = 5;
    let z = (0..2 * b * d)
        .map(|i| ((i as f64 * 0.71).sin() + 0.7 * (i as f64 * 0.127).cos()) * 0.9)
        .collect::<Vec<_>>();
    let v = z.iter().map(|&x| q(x)).collect::<Vec<_>>();
    let (loss, g) = ntxent(&v, b, d, 0.5).unwrap();
    assert!((loss - reference(&z, b, d, 0.5)).abs() < 1e-8);
    let mut max: f64 = 0.;
    let h = 1e-5;
    let mut a = z.clone();
    for i in 0..z.len() {
        a[i] = z[i] + h;
        let plus = reference(&a, b, d, 0.5);
        a[i] = z[i] - h;
        let minus = reference(&a, b, d, 0.5);
        a[i] = z[i];
        max = max.max(((plus - minus) / (2. * h) - g[i] as f64 / 4294967296.).abs())
    }
    assert!(max < 1e-7, "gradient max={max}");
}
#[test]
fn checkpoint_resume_and_no_label_training() {
    let data = Data::parse(fixture().as_bytes()).unwrap();
    let cfg = Config::new(16, 8, 16, 20261228, 0.04, 0.5).unwrap();
    let mut a = State::init(&data, cfg).unwrap();
    let mut b = a.clone();
    let mut first = 0.;
    let mut last = 0.;
    for i in 0..40 {
        last = a.train_step(&data).unwrap();
        if i == 0 {
            first = last
        }
    }
    for _ in 0..17 {
        b.train_step(&data).unwrap();
    }
    let bytes = b.bytes();
    b = State::from_bytes(&bytes, &data).unwrap();
    for _ in 17..40 {
        b.train_step(&data).unwrap();
    }
    assert_eq!(a.bytes(), b.bytes());
    assert!(last < first, "{first} {last}");
    let altered_text = fixture()
        .lines()
        .map(|row| {
            let mut f = row.split('\t').map(str::to_owned).collect::<Vec<_>>();
            f[2] = ((f[2].parse::<usize>().unwrap() + 1) % 4).to_string();
            f.join("\t")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let altered = Data::parse(altered_text.as_bytes()).unwrap();
    let mut l = State::init(&data, cfg).unwrap();
    let mut m = State::init(&altered, cfg).unwrap();
    assert_eq!(
        l.train_step(&data).unwrap().to_bits(),
        m.train_step(&altered).unwrap().to_bits()
    );
    assert_eq!(l.w1, m.w1);
    assert_eq!(l.w2, m.w2);
    assert_eq!(l.step, m.step);
    assert_ne!(l.digest, m.digest);
    let (hit, total) = a.probe(&data).unwrap();
    assert_eq!(total, 32);
    assert!(hit >= 8);
    let mut damaged = a.bytes();
    damaged[104] ^= 1;
    assert!(State::from_bytes(&damaged, &data).is_err());
    let other = Data::parse(fixture().replace("sample-0\t", "sample-000\t").as_bytes()).unwrap();
    assert!(State::from_bytes(&a.bytes(), &other).is_err());
}
#[test]
fn bad_inputs_fail_closed() {
    assert!(Data::parse(b"a\ttrain\t0\tNaN\t0\n").is_err());
    assert!(ntxent(&[0; 8], 2, 2, 0.5).is_err());
    assert!(Config::new(1, 2, 2, 0, 0.1, 0.5).is_err());
    assert!(Config::new(2, 2, 2, 0, 0.1, 0.).is_err());
}

#[test]
fn matrix_adjoint_tolerance() {
    for (b, d) in [(7, 3), (17, 9), (35, 13), (67, 33)] {
        let z = (0..2 * b * d)
            .map(|i| q((i as f64 * 0.331).cos() + 0.4 * (i as f64 * 0.043).sin()))
            .collect::<Vec<_>>();
        let a = ntxent(&z, b, d, 0.5).unwrap();
        let m = ntxent_matrix(&z, b, d, 0.5).unwrap();
        assert!((a.0 - m.0).abs() < 1e-12);
        let max =
            a.1.iter()
                .zip(&m.1)
                .map(|(a, b)| ((*a - *b) as f64 / 4294967296.).abs())
                .fold(0., f64::max);
        assert!(max < 1e-7, "max={max}");
    }
}

#[test]
fn lejepa_direction_and_adjoint() {
    let (v, b, d, g, s) = (4, 3, 5, 2, 7);
    let z = (0..v * b * d)
        .map(|i| q((i as f64 * 0.271).sin() + 0.4 * (i as f64 * 0.53).cos()))
        .collect::<Vec<_>>();
    let axes = lejepa::directions(d, s, 201, 7).unwrap();
    assert_eq!(axes, lejepa::directions(d, s, 201, 7).unwrap());
    assert_ne!(axes, lejepa::directions(d, s, 201, 8).unwrap());
    let (terms, grad) = lejepa::objective(&z, v, b, d, g, &axes).unwrap();
    assert!(terms.total.is_finite() && terms.invariance > 0. && terms.sigreg > 0.);
    // Independent central difference over Q32 input, supplied directions fixed.
    let mut p = z.clone();
    let h = q(0.0001);
    for i in 0..z.len() {
        p[i] = z[i] + h;
        let a = lejepa::objective(&p, v, b, d, g, &axes).unwrap().0.total;
        p[i] = z[i] - h;
        let b0 = lejepa::objective(&p, v, b, d, g, &axes).unwrap().0.total;
        p[i] = z[i];
        let approx = (a - b0) / (2. * h as f64 / 4294967296.);
        assert!(
            (approx - grad[i] as f64 / 4294967296.).abs() < 1e-6,
            "coordinate {i}"
        );
    }
    assert!(lejepa::objective(&z, v, b, d, g, &[0; 5]).is_err());
    assert!(lejepa::objective(&z, v, b, d, v, &axes).is_err());
    // Collapsed inputs are valid and penalized; exact zero gradient at symmetric origin
    // is a property of this objective; no fabricated anti-collapse success.
    let (collapsed, cg) = lejepa::objective(&vec![0; z.len()], v, b, d, g, &axes).unwrap();
    assert!(collapsed.sigreg > 0. && cg.iter().all(|&x| x == 0));
}

#[test]
fn lejepa_checkpoint_and_labels() {
    let data = Data::parse(fixture().as_bytes()).unwrap();
    let cfg = Config::new(16, 8, 16, 20261228, 0.04, 0.5).unwrap();
    let mut a = State::init_with_objective(&data, cfg, Objective::LeJepa).unwrap();
    let mut b = a.clone();
    for _ in 0..8 {
        a.train_step(&data).unwrap();
    }
    for _ in 0..3 {
        b.train_step(&data).unwrap();
    }
    assert_eq!(&b.bytes()[..8], b"WFPRE002");
    b = State::from_bytes(&b.bytes(), &data).unwrap();
    assert_eq!(b.objective, Objective::LeJepa);
    for _ in 3..8 {
        b.train_step(&data).unwrap();
    }
    assert_eq!(a.bytes(), b.bytes());
    let legacy = State::init(&data, cfg).unwrap();
    assert_eq!(&legacy.bytes()[..8], b"WFPRE001");
    assert_eq!(
        State::from_bytes(&legacy.bytes(), &data).unwrap().objective,
        Objective::SimClr
    );
    let changed = fixture()
        .lines()
        .map(|row| {
            let mut f = row.split('\t').map(str::to_owned).collect::<Vec<_>>();
            f[2] = ((f[2].parse::<usize>().unwrap() + 1) % 4).to_string();
            f.join("\t")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let changed = Data::parse(changed.as_bytes()).unwrap();
    let mut x = State::init_with_objective(&data, cfg, Objective::LeJepa).unwrap();
    let mut y = State::init_with_objective(&changed, cfg, Objective::LeJepa).unwrap();
    assert_eq!(
        x.train_step(&data).unwrap().to_bits(),
        y.train_step(&changed).unwrap().to_bits()
    );
    assert_eq!(x.w1, y.w1);
    assert_eq!(x.w2, y.w2);
}

#[test]
fn cached_adjoint_exact() {
    for (b, d) in [
        (2, 2),
        (7, 3),
        (16, 8),
        (19, 5),
        (17, 9),
        (35, 13),
        (64, 64),
        (67, 33),
        (128, 128),
        (256, 256),
    ] {
        let z = (0..2 * b * d)
            .map(|i| q((i as f64 * 0.331).cos() + 0.4 * (i as f64 * 0.043).sin()))
            .collect::<Vec<_>>();
        for temp in [0.05, 0.5, 2.0] {
            let a = ntxent(&z, b, d, temp);
            let c = ntxent_cached(&z, b, d, temp);
            if let (Err(a), Err(c)) = (&a, &c) {
                assert_eq!(a, c);
                continue;
            }
            let a = a.unwrap();
            let c = c.unwrap();
            assert_eq!(a.0.to_bits(), c.0.to_bits(), "{b}/{d}/{temp}");
            assert_eq!(a.1, c.1, "{b}/{d}/{temp}");
        }
    }
}

#[test]
fn lejepa_multicrop_projector_and_pooled_semantics() {
    let (v, b, d, g, s) = (8, 3, 512, 2, 33);
    let z = (0..v * b * d)
        .map(|i| q((i as f64 * 0.71).sin()))
        .collect::<Vec<_>>();
    let axes = lejepa::directions(d, s, 201, 7).unwrap();
    let (terms, grad) = lejepa::objective(&z, v, b, d, g, &axes).unwrap();
    assert!(terms.total.is_finite() && grad.len() == z.len());
    let h = q(0.0001);
    let mut perturbed = z.clone();
    for i in [0, 511, 1024, 3072, z.len() - 1] {
        perturbed[i] += h;
        let plus = lejepa::objective(&perturbed, v, b, d, g, &axes)
            .unwrap()
            .0
            .total;
        perturbed[i] -= 2 * h;
        let minus = lejepa::objective(&perturbed, v, b, d, g, &axes)
            .unwrap()
            .0
            .total;
        perturbed[i] += h;
        assert!(
            ((plus - minus) / (2. * h as f64 / 4294967296.) - grad[i] as f64 / 4294967296.).abs()
                < 1e-6
        );
    }
    assert!(lejepa::directions(513, 1, 0, 0).is_err());
    assert!(lejepa::objective(&z, 9, b, d, g, &axes).is_err());
    assert!(lejepa::objective(&z, v, b, d, g, &axes[..axes.len() - 1]).is_err());
    assert!(Config::new(16, 512, 16, 20261228, 0.04, 0.5).is_err());
    let z = [-1., 0., -0.5, 0., 0.5, 0., 1., 0.].map(q);
    let (terms, grad) = lejepa::objective(&z, 2, 2, 2, 1, &[q(1.), 0]).unwrap();
    assert!((terms.invariance - 0.5625).abs() < 1e-12);
    assert!((terms.sigreg - 0.061863100899).abs() < 1e-10);
    assert!((terms.total - 0.563737262018).abs() < 1e-10);
    assert!((grad[4] as f64 / 4294967296. - 0.374836943188).abs() < 1e-9);
    // Paper v3 on the same axes has different per-view SIGReg and weight.
    assert!((terms.total - 0.581561840296).abs() > 0.01);
}
