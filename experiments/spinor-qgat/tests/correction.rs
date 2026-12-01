//! Red-before fixtures for the historical implementation; preserved oracle targets are two-layer.
use spinor_qgat_experiment::{
    data::Graph,
    layers::Merge,
    model::{Kind, Model},
    network::{Architecture, DropoutMasks, Network},
};

#[test]
fn gatv2_six_heads_forward_and_backward_are_not_wire_limited() {
    let graph = Graph::toy();
    let model = Model::new(Kind::Gatv2, graph.dims, graph.classes, 6, 120)
        .expect("classical attention has no five-qubit restriction");
    let result = model.compute(&graph, &[0, 1, 5], true).unwrap();
    assert_eq!(result.gradient.len(), model.parameters.len());
    assert!(result.gradient.iter().all(|g| g.is_finite()));
}

fn chain() -> Graph {
    Graph {
        features: vec![
            vec![(0, 1.0), (1, 1.0)],
            vec![(0, 0.0), (1, 1.0)],
            vec![(0, 0.0), (1, 1.0)],
        ],
        labels: vec![0, 0, 0],
        neighbors: vec![vec![0], vec![0, 1], vec![1, 2]],
        dims: 2,
        classes: 2,
        input_sha256: "directed-chain-0-to-1-to-2-self-loops-v1".into(),
    }
}

#[test]
fn two_hop_reference_target() {
    // Uniform attention, first hidden scalar [1, .5, 0], then W2=[1,-1].
    // The target is [.25,-.25]; a one-layer model cannot depend on node 0 here.
    let graph = chain();
    let architecture = Architecture {
        hidden_per_head: 1,
        heads: [1, 1],
        merges: [Merge::Concat, Merge::Mean],
        bias: true,
        residual: false,
        residual_after_activation: true,
    };
    let mut model = Network::new(Kind::Qgat, 2, 2, architecture, 120).unwrap();
    let [first, second] = model.layers().unwrap();
    let a = first.layout().unwrap();
    let b = second.layout().unwrap();
    model.parameters.fill(0.0);
    model.parameters[a.source] = 1.0;
    model.parameters[a.encoder_bias.unwrap()] = 1.0;
    model.parameters[a.count + b.source] = 1.0;
    model.parameters[a.count + b.source + 1] = -1.0;
    model.parameters[a.count + b.encoder_bias.unwrap()] = 1.0;
    let result = model
        .compute(&graph, &[2], &DropoutMasks::default(), true, true)
        .unwrap();
    assert_eq!(result.logits, vec![1.0, -1.0, 0.75, -0.75, 0.25, -0.25]);
    let expected_gradient = -0.5 / (1.0 + 0.5_f64.exp());
    assert!((result.input_gradient[0] - expected_gradient).abs() < 1e-14);
    assert!((result.gradient[a.source] - expected_gradient).abs() < 1e-14);
    assert!((result.loss - (-0.5_f64).exp().ln_1p()).abs() < 1e-14);
    for visits in &result.visits {
        assert_eq!(visits.projected_nodes, 3);
        assert_eq!(visits.forward_edges, 5);
        assert_eq!(visits.backward_edges, 5);
        assert_eq!(visits.circuit_forward_executions, 10);
        assert_eq!(visits.circuit_adjoint_executions, 5);
    }
    let mut changed = graph.clone();
    changed.features[0][0].1 = 2.0;
    let changed = model
        .compute(&changed, &[2], &DropoutMasks::default(), false, false)
        .unwrap();
    assert_eq!(changed.logits[4], 0.5);
}

#[test]
fn historical_one_layer_cannot_satisfy_the_two_hop_reference() {
    let mut graph = chain();
    let mut model = Model::new(Kind::Qgat, 2, 2, 1, 120).unwrap();
    let l = model.layout();
    model.parameters.fill(0.0);
    model.parameters[0] = 1.0;
    model.parameters[2] = -1.0;
    model.parameters[l.raw_left + 1] = 1.0;
    let output = |g: &Graph| {
        model
            .segment(
                g,
                &model.prepare(g).unwrap(),
                2,
                Some(&model.circuit().unwrap()),
            )
            .unwrap()
            .output
    };
    let before = output(&graph);
    graph.features[0][0].1 = 2.0;
    assert_eq!(before, vec![0.0, 0.0]);
    assert_eq!(output(&graph), before);
}
