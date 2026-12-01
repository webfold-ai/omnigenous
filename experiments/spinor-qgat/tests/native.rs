use apeiron_spinor::numeric::register::spinor::{ANGLES, DIM};
use spinor_qgat_experiment::{
    data::{Graph, Split},
    model::{Kind, Model},
    train::{Config, State},
};
#[test]
#[ignore = "Requires the pinned archive; run the native fetch command, then this test with --ignored"]
fn pinned_pubmed_native_ingestion() {
    let path = std::env::var("ITEM120_PUBMED").unwrap_or_else(|_| "pubmed.npz".into());
    let graph = Graph::pubmed(std::path::Path::new(&path)).unwrap();
    assert_eq!(
        (graph.labels.len(), graph.dims, graph.classes),
        (19717, 500, 3)
    );
    assert_eq!(graph.features.iter().map(Vec::len).sum::<usize>(), 988031);
    for (i, neighbors) in graph.neighbors.iter().enumerate() {
        assert_eq!(neighbors.iter().filter(|&&j| j == i).count(), 1);
        assert!(neighbors.windows(2).all(|w| w[0] < w[1]));
        for &j in neighbors {
            assert!(graph.neighbors[j].binary_search(&i).is_ok());
        }
    }
    for row in &graph.features {
        let sum: f64 = row.iter().map(|x| x.1).sum();
        assert!(row.is_empty() || (sum - 1.0).abs() < 1e-12);
    }
    println!(
        "native pinned PubMed: nodes={} edges={} nnz={}",
        graph.labels.len(),
        graph.edges(),
        graph.features.iter().map(Vec::len).sum::<usize>()
    );
}

fn split() -> Split {
    Split {
        train: (0..16).collect(),
        validation: (16..20).collect(),
        test: (20..24).collect(),
    }
}
#[test]
fn all_projection_angle_value_and_gatv2_gradients_central_difference() {
    let g = Graph::toy();
    let nodes = [0, 1, 5];
    let eps = 1e-6;
    for kind in [Kind::Qgat, Kind::Gatv2] {
        let mut m = Model::new(kind, g.dims, g.classes, 2, 120).unwrap();
        let analytic = m.compute(&g, &nodes, true).unwrap();
        let mut max: f64 = 0.0;
        for k in 0..m.parameters.len() {
            let original = m.parameters[k];
            m.parameters[k] = original + eps;
            let p = m.compute(&g, &nodes, false).unwrap().loss;
            m.parameters[k] = original - eps;
            let n = m.compute(&g, &nodes, false).unwrap().loss;
            m.parameters[k] = original;
            let numeric = (p - n) / (2.0 * eps);
            let error = (numeric - analytic.gradient[k]).abs();
            max = max.max(error);
            assert!(
                error < 2e-7,
                "{kind:?} parameter={k} analytic={} finite_difference={numeric} error={error}",
                analytic.gradient[k]
            );
        }
        let l = m.layout();
        assert!(analytic.gradient[..l.bias].iter().any(|g| g.abs() > 1e-4));
        if kind == Kind::Qgat {
            assert!(analytic.gradient[l.raw_left..l.angles]
                .iter()
                .any(|g| g.abs() > 1e-6));
            assert!(analytic.gradient[l.angles..].iter().any(|g| g.abs() > 1e-6));
        }
        println!(
            "{kind:?}: checked {} parameters, max_abs_gradient_error={max:e}",
            m.parameters.len()
        );
    }
}
#[test]
fn logits_segment_softmax_raw_path_and_learned_aggregation() {
    let g = Graph::toy();
    let m = Model::new(Kind::Qgat, g.dims, g.classes, 4, 120).unwrap();
    let cache = m.prepare(&g).unwrap();
    let circuit = m.circuit().unwrap();
    let segment = m.segment(&g, &cache, 0, Some(&circuit)).unwrap();
    let l = m.layout();
    let hc = m.heads * m.classes;
    for h in 0..m.heads {
        assert!((segment.weights.iter().map(|w| w[h]).sum::<f64>() - 1.0).abs() < 1e-14);
        let sum: f64 = segment.logits.iter().map(|e| e[h].exp()).sum();
        for j in 0..segment.sources.len() {
            assert!((segment.weights[j][h] - segment.logits[j][h].exp() / sum).abs() < 1e-14);
            assert!(segment.logits[j][h].abs() <= 1.0 + 1e-13);
        }
    }
    for c in 0..m.classes {
        let mut expected = m.parameters[l.bias + c];
        for (j, &src) in segment.sources.iter().enumerate() {
            for h in 0..m.heads {
                expected += segment.weights[j][h] * cache.values[src * hc + h * m.classes + c]
                    / m.heads as f64;
            }
        }
        assert!((segment.output[c] - expected).abs() < 1e-14);
    }
    // Independently reconstruct the literal concatenated Eq.10 projection, including BOTH raw endpoints.
    let src = segment.sources[0];
    for k in 0..DIM {
        let direct = (0..hc)
            .map(|j| {
                m.parameters[l.left + k * hc + j] * cache.values[j]
                    + m.parameters[l.right + k * hc + j] * cache.values[src * hc + j]
            })
            .sum::<f64>()
            + g.features[0]
                .iter()
                .map(|&(f, v)| m.parameters[l.raw_left + k * g.dims + f] * v)
                .sum::<f64>()
            + g.features[src]
                .iter()
                .map(|&(f, v)| m.parameters[l.raw_right + k * g.dims + f] * v)
                .sum::<f64>();
        assert!((direct - cache.left[k] - cache.right[src * DIM + k]).abs() < 1e-14);
    }
    let mut no_raw = m.clone();
    no_raw.parameters[l.raw_left..l.angles].fill(0.0);
    let nc = no_raw.prepare(&g).unwrap();
    let ns = no_raw
        .segment(&g, &nc, 0, Some(&no_raw.circuit().unwrap()))
        .unwrap();
    assert!(segment
        .logits
        .iter()
        .flatten()
        .zip(ns.logits.iter().flatten())
        .any(|(a, b)| (a - b).abs() > 1e-4));
}
#[test]
fn toy_learning_and_actual_angle_updates_in_both_arms() {
    let g = Graph::toy();
    for kind in [Kind::Qgat, Kind::Gatv2] {
        let mut state = State::new(
            &g,
            kind,
            Config {
                epochs: 100,
                heads: 4,
                ..Config::default()
            },
            split(),
        )
        .unwrap();
        let initial = state
            .model
            .compute(&g, &state.split.train, false)
            .unwrap()
            .loss;
        for _ in 0..100 {
            state.step(&g).unwrap();
        }
        let final_loss = state
            .model
            .compute(&g, &state.split.train, false)
            .unwrap()
            .loss;
        assert!(
            final_loss < initial - 0.1,
            "{kind:?}: {initial} -> {final_loss}"
        );
        let l = state.model.layout();
        assert!(state.model.parameters[..l.bias]
            .iter()
            .zip(&state.initial_parameters)
            .any(|(a, b)| (a - b).abs() > 1e-3));
        if kind == Kind::Qgat {
            assert!(state.model.parameters[l.angles..l.angles + ANGLES]
                .iter()
                .zip(&state.initial_parameters[l.angles..l.angles + ANGLES])
                .any(|(a, b)| (a - b).abs() > 1e-3));
        }
        println!(
            "{kind:?}: native loss {initial:.8} -> {final_loss:.8}; selected_epoch={}",
            state.best_epoch
        );
    }
}
#[test]
fn checkpoint_resume_is_bitwise_replay_and_digest_corruption_refuses() {
    let g = Graph::toy();
    let mut full = State::new(
        &g,
        Kind::Qgat,
        Config {
            epochs: 8,
            heads: 2,
            ..Config::default()
        },
        split(),
    )
    .unwrap();
    let mut partial = full.clone();
    for _ in 0..8 {
        full.step(&g).unwrap();
    }
    for _ in 0..3 {
        partial.step(&g).unwrap();
    }
    let base = std::env::var("BOXRUN_WORK").unwrap_or_else(|_| ".test-artifacts".into());
    let dir = std::path::Path::new(&base).join(format!("replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("state.json");
    partial.save(&file).unwrap();
    let mut resumed = State::load(&file, &g).unwrap();
    for _ in 3..8 {
        resumed.step(&g).unwrap();
    }
    assert_eq!(
        full.model
            .parameters
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        resumed
            .model
            .parameters
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(full.optimizer.first, resumed.optimizer.first);
    assert_eq!(full.optimizer.second, resumed.optimizer.second);
    assert_eq!(full.best_parameters, resumed.best_parameters);
    assert_eq!(full.best_epoch, resumed.best_epoch);
    let mut wrong_graph = g.clone();
    wrong_graph.input_sha256 = "changed-input".into();
    assert!(State::load(&file, &wrong_graph).is_err());
    let mut envelope: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    envelope["sha256"] = serde_json::Value::String("bad".into());
    std::fs::write(&file, serde_json::to_vec(&envelope).unwrap()).unwrap();
    assert!(State::load(&file, &g).is_err());
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
#[test]
fn heads_and_budget_boundaries_are_explicit() {
    assert!(Model::new(Kind::Qgat, 4, 2, 6, 1).is_err());
    assert!(Model::new(Kind::Qgat, 4, 2, 0, 1).is_err());
    let g = Graph::toy();
    let mut s = State::new(
        &g,
        Kind::Qgat,
        Config {
            epochs: 1,
            heads: 2,
            ..Config::default()
        },
        split(),
    )
    .unwrap();
    s.step(&g).unwrap();
    assert!(s.step(&g).is_err());
    let overlap = Split {
        train: vec![0],
        validation: vec![0],
        test: vec![1],
    };
    assert!(State::new(&g, Kind::Qgat, Config::default(), overlap).is_err());
}
