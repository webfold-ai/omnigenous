//! Independent installed PennyLane/PyG controls; fixture generation is never candidate training.
use apeiron_spinor::numeric::register::spinor::{
    amplitude, normalize, normalize_vjp, Circuit, State, ANGLES, DIM, WIRES,
};
use serde::Deserialize;
use serde_json::json;
use spinor_qgat_experiment::{
    data::Graph,
    layers::{logical_to_native, Features},
    model::Kind,
    network::{Architecture, DropoutMasks, Network},
    optimization::{AdamW, AdamWState, Cosine},
};

fn compare(name: &str, actual: &[f64], expected: &[f64], tolerance: f64) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{name} shape");
    let mut max = 0.0_f64;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{name}[{i}] nonfinite");
        let error = (a - b).abs();
        max = max.max(error);
        assert!(
            error <= tolerance,
            "{name}[{i}]: {a} != {b}, absolute error {error} > {tolerance}"
        );
    }
    max
}
#[derive(Deserialize)]
struct SpinorCase {
    name: String,
    raw: Vec<[f64; 2]>,
    angles: [f64; ANGLES],
    cotangent: [f64; WIRES],
    z: [f64; WIRES],
    state_msb: Vec<[f64; 2]>,
    angle_gradient: [f64; ANGLES],
    raw_gradient_msb: Vec<[f64; 2]>,
}
#[derive(Deserialize)]
struct SpinorFixture {
    schema: String,
    cases: Vec<SpinorCase>,
}
#[test]
fn pennylane_named_wires_joint_state_and_adjoints() {
    let fixture: SpinorFixture =
        serde_json::from_str(include_str!("../controls/fixtures/spinor-reference.json")).unwrap();
    assert_eq!(fixture.schema, "item120-pennylane-spinor-control-v1");
    let (mut state_error, mut z_error, mut angle_error, mut input_error, mut unmapped_error) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for case in &fixture.cases {
        assert_eq!(case.raw.len(), DIM);
        let raw: State = std::array::from_fn(|native| {
            let [re, im] = case.raw[logical_to_native(native)];
            amplitude(re, im)
        });
        let (unit, norm) = normalize(&raw).unwrap();
        let circuit = Circuit::new(case.angles).unwrap();
        let output = circuit.evolve(&unit);
        let logical_state: Vec<_> = (0..DIM)
            .flat_map(|i| {
                let z = output[logical_to_native(i)];
                [z.a.0, z.b.0]
            })
            .collect();
        let expected: Vec<_> = case.state_msb.iter().flatten().copied().collect();
        state_error = state_error.max(compare(&case.name, &logical_state, &expected, 2e-12));
        z_error = z_error.max(compare(
            "named Z readout",
            &Circuit::read_z(&output),
            &case.z,
            2e-12,
        ));
        let (angles, input) = circuit.vjp(&unit, &case.cotangent);
        let input = normalize_vjp(&unit, norm, &input).unwrap();
        angle_error = angle_error.max(compare(
            "PennyLane angle VJP",
            &angles,
            &case.angle_gradient,
            2e-12,
        ));
        let logical_input: Vec<_> = (0..DIM)
            .flat_map(|i| {
                let z = input[logical_to_native(i)];
                [z.a.0, z.b.0]
            })
            .collect();
        let expected: Vec<_> = case.raw_gradient_msb.iter().flatten().copied().collect();
        input_error = input_error.max(compare(
            "PennyLane complex input VJP",
            &logical_input,
            &expected,
            2e-12,
        ));
        if case.name == "asymmetric_complex" {
            let wrong: State = std::array::from_fn(|i| amplitude(case.raw[i][0], case.raw[i][1]));
            let wrong = Circuit::read_z(&circuit.evolve(&normalize(&wrong).unwrap().0));
            unmapped_error = wrong
                .iter()
                .zip(case.z)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
        }
    }
    assert!(
        unmapped_error > 1e-3,
        "control must detect omission of the MSB/LSB mapping"
    );
    println!(
        "{}",
        json!({"independent_spinor":{"cases":fixture.cases.len(),"state_max_abs":state_error,"z_max_abs":z_error,"angles_max_abs":angle_error,"complex_input_max_abs":input_error,"unmapped_z_max_abs":unmapped_error}})
    );
}

#[derive(Clone, Deserialize)]
struct OptimizerFixture {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    weight_decay: f64,
    count_before: usize,
    count_after: usize,
    first_before: Vec<f64>,
    second_before: Vec<f64>,
    parameters_after: Vec<f64>,
    first_after: Vec<f64>,
    second_after: Vec<f64>,
}
#[derive(Clone, Deserialize)]
struct NetworkCase {
    kind: Kind,
    architecture: Architecture,
    features: Vec<Vec<f64>>,
    neighbors: Vec<Vec<usize>>,
    labels: Vec<usize>,
    classes: usize,
    loss_nodes: Vec<usize>,
    parameters: Vec<f64>,
    masks: DropoutMasks,
    first_layer_output: Vec<f64>,
    attention_after_dropout: [Vec<f64>; 2],
    logits: Vec<f64>,
    loss: f64,
    gradient: Vec<f64>,
    input_gradient: Vec<f64>,
    optimizer: OptimizerFixture,
}
impl NetworkCase {
    fn graph(&self) -> Graph {
        Graph {
            features: self
                .features
                .iter()
                .map(|r| r.iter().enumerate().map(|(i, &v)| (i, v)).collect())
                .collect(),
            labels: self.labels.clone(),
            neighbors: self.neighbors.clone(),
            dims: self.features[0].len(),
            classes: self.classes,
            input_sha256: "independent-synthetic-control-v1".into(),
        }
    }
    fn model(&self) -> Network {
        let mut result = Network::new(
            self.kind,
            self.features[0].len(),
            self.classes,
            self.architecture.clone(),
            0,
        )
        .unwrap();
        assert_eq!(result.parameters.len(), self.parameters.len());
        result.parameters.clone_from(&self.parameters);
        result
    }
}
#[derive(Deserialize)]
struct CosineFixture {
    base: f64,
    minimum: f64,
    updates: usize,
    rates: Vec<f64>,
}
#[derive(Deserialize)]
struct NetworkFixture {
    schema: String,
    fixtures: Vec<NetworkCase>,
    cosine: CosineFixture,
    leaky_relu_zero_derivative: f64,
}
fn network_fixture() -> NetworkFixture {
    serde_json::from_str(include_str!("../controls/fixtures/network-reference.json")).unwrap()
}

#[test]
fn pennylane_pyg_two_layer_forward_reverse_and_adamw() {
    let fixture = network_fixture();
    assert_eq!(fixture.schema, "item120-two-layer-independent-control-v1");
    for case in &fixture.fixtures {
        let graph = case.graph();
        let mut model = case.model();
        let result = model
            .compute(&graph, &case.loss_nodes, &case.masks, true, true)
            .unwrap();
        let logits = compare("two-layer logits", &result.logits, &case.logits, 2e-11);
        let loss = compare("two-layer CE", &[result.loss], &[case.loss], 2e-11);
        let gradient = compare(
            "all model parameter VJPs",
            &result.gradient,
            &case.gradient,
            2e-10,
        );
        let input = compare(
            "two-hop input VJPs",
            &result.input_gradient,
            &case.input_gradient,
            2e-10,
        );
        let [s1, s2] = model.layers().unwrap();
        let l1 = s1.layout().unwrap();
        let l2 = s2.layout().unwrap();
        assert_eq!(s1.channels, 3);
        assert_eq!(s1.heads, 6);
        assert_eq!(s2.heads, 4);
        assert_eq!(s2.input, 18);
        let x0 = Features::from_graph(&graph)
            .masked(&case.masks.features[0])
            .unwrap();
        let c1 = s1
            .forward(
                &model.parameters[..l1.count],
                &x0,
                &graph,
                &case.masks.attention[0],
            )
            .unwrap();
        let hidden = compare(
            "first-layer hidden preactivation",
            &c1.output,
            &case.first_layer_output,
            2e-11,
        );
        let base = if case.architecture.residual_after_activation {
            &c1.aggregate
        } else {
            &c1.output
        };
        let data = base
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let elu = if v >= 0.0 { v } else { v.exp_m1() };
                elu + if case.architecture.residual_after_activation {
                    c1.skip[i]
                } else {
                    0.0
                }
            })
            .collect();
        let x1 = Features::Dense {
            data,
            rows: graph.nodes(),
            cols: l1.output,
        }
        .masked(&case.masks.features[1])
        .unwrap();
        let c2 = s2
            .forward(
                &model.parameters[l1.count..],
                &x1,
                &graph,
                &case.masks.attention[1],
            )
            .unwrap();
        for (layer, cache) in [&c1, &c2].into_iter().enumerate() {
            let dropped: Vec<_> = cache
                .alpha
                .iter()
                .zip(&case.masks.attention[layer])
                .map(|(a, m)| a * m)
                .collect();
            compare(
                "after-softmax attention dropout",
                &dropped,
                &case.attention_after_dropout[layer],
                2e-11,
            );
            assert_eq!(result.visits[layer].projected_nodes, graph.nodes());
            assert_eq!(result.visits[layer].forward_edges, graph.edges());
            assert_eq!(result.visits[layer].backward_edges, graph.edges());
            let executions = if case.kind == Kind::Qgat {
                case.architecture.heads[layer].div_ceil(WIRES)
            } else {
                0
            };
            assert_eq!(
                result.visits[layer].circuit_forward_executions,
                2 * executions * graph.edges()
            );
            assert_eq!(
                result.visits[layer].circuit_adjoint_executions,
                executions * graph.edges()
            );
        }
        let angle_error = if case.kind == Kind::Qgat {
            let mut error = 0.0_f64;
            for (offset, l) in [(0, &l1), (l1.count, &l2)] {
                let start = offset + l.angles.unwrap();
                error = error.max(compare(
                    "layer angle VJP",
                    &result.gradient[start..start + ANGLES],
                    &case.gradient[start..start + ANGLES],
                    2e-10,
                ));
            }
            Some(error)
        } else {
            None
        };
        let o = &case.optimizer;
        let mut state = AdamWState {
            count: o.count_before,
            first: o.first_before.clone(),
            second: o.second_before.clone(),
        };
        state
            .update(
                &mut model.parameters,
                &result.gradient,
                &AdamW {
                    beta1: o.beta1,
                    beta2: o.beta2,
                    epsilon: o.epsilon,
                    weight_decay: o.weight_decay,
                },
                o.learning_rate,
            )
            .unwrap();
        assert_eq!(state.count, o.count_after);
        let update = compare(
            "whole-model AdamW update",
            &model.parameters,
            &o.parameters_after,
            2e-11,
        );
        let first = compare("AdamW first moment", &state.first, &o.first_after, 2e-11);
        let second = compare("AdamW second moment", &state.second, &o.second_after, 2e-11);
        println!(
            "{}",
            json!({"independent_two_layer":{"kind":case.kind,"residual_after_activation":case.architecture.residual_after_activation,"parameters":case.parameters.len(),"first_width":l1.output,"heads":case.architecture.heads,"logits_max_abs":logits,"loss_abs":loss,"hidden_max_abs":hidden,"all_parameters_max_abs":gradient,"angles_max_abs":angle_error,"inputs_max_abs":input,"adamw_parameters_max_abs":update,"adamw_first_max_abs":first,"adamw_second_max_abs":second,"visits":result.visits}})
        );
    }
    let schedule = Cosine {
        base: fixture.cosine.base,
        minimum: fixture.cosine.minimum,
        updates: fixture.cosine.updates,
    };
    let rates: Vec<_> = (0..=schedule.updates)
        .map(|t| schedule.rate(t).unwrap())
        .collect();
    compare(
        "PyTorch cosine schedule",
        &rates,
        &fixture.cosine.rates,
        2e-17,
    );
    assert_eq!(fixture.leaky_relu_zero_derivative, 0.2);
}

#[test]
fn fixed_mask_node_and_loss_mask_permutation_is_equivariant() {
    for case in network_fixture()
        .fixtures
        .iter()
        .filter(|c| c.architecture.residual_after_activation)
    {
        let graph = case.graph();
        let model = case.model();
        let reference = model
            .compute(&graph, &case.loss_nodes, &case.masks, true, true)
            .unwrap();
        let permutation = [2usize, 0, 3, 1];
        let mut inverse = [0; 4];
        for (new, &old) in permutation.iter().enumerate() {
            inverse[old] = new;
        }
        let permuted = Graph {
            features: permutation
                .iter()
                .map(|&old| graph.features[old].clone())
                .collect(),
            labels: permutation.iter().map(|&old| graph.labels[old]).collect(),
            neighbors: permutation
                .iter()
                .map(|&old| {
                    let mut ns: Vec<_> = graph.neighbors[old].iter().map(|&s| inverse[s]).collect();
                    ns.sort_unstable();
                    ns
                })
                .collect(),
            dims: graph.dims,
            classes: graph.classes,
            input_sha256: "permuted-independent-control".into(),
        };
        let mut masks = DropoutMasks::default();
        let hidden = model.layers().unwrap()[0].layout().unwrap().output;
        for (layer, cols) in [graph.dims, hidden].into_iter().enumerate() {
            masks.features[layer] = permutation
                .iter()
                .flat_map(|&old| {
                    case.masks.features[layer][old * cols..(old + 1) * cols]
                        .iter()
                        .copied()
                })
                .collect();
            let heads = case.architecture.heads[layer];
            let mut offsets = vec![0usize];
            for ns in &graph.neighbors {
                offsets.push(offsets.last().unwrap() + ns.len());
            }
            for (new_dst, sources) in permuted.neighbors.iter().enumerate() {
                for &new_src in sources {
                    let old_dst = permutation[new_dst];
                    let old_src = permutation[new_src];
                    let edge = offsets[old_dst]
                        + graph.neighbors[old_dst]
                            .iter()
                            .position(|&s| s == old_src)
                            .unwrap();
                    masks.attention[layer].extend_from_slice(
                        &case.masks.attention[layer][edge * heads..(edge + 1) * heads],
                    );
                }
            }
        }
        let nodes: Vec<_> = case.loss_nodes.iter().map(|&old| inverse[old]).collect();
        let result = model
            .compute(&permuted, &nodes, &masks, true, true)
            .unwrap();
        compare("permuted loss", &[result.loss], &[reference.loss], 2e-11);
        compare(
            "permuted parameter VJPs",
            &result.gradient,
            &reference.gradient,
            2e-10,
        );
        for (new, &old) in permutation.iter().enumerate() {
            compare(
                "permuted logits",
                &result.logits[new * graph.classes..(new + 1) * graph.classes],
                &reference.logits[old * graph.classes..(old + 1) * graph.classes],
                2e-11,
            );
            compare(
                "permuted input VJPs",
                &result.input_gradient[new * graph.dims..(new + 1) * graph.dims],
                &reference.input_gradient[old * graph.dims..(old + 1) * graph.dims],
                2e-10,
            );
        }
        let wrong = model
            .compute(&permuted, &case.loss_nodes, &masks, false, false)
            .unwrap();
        assert!(
            (wrong.loss - reference.loss).abs() > 1e-6,
            "an untransferred loss mask must be a detectable counterexample"
        );
    }
}

#[test]
#[ignore = "separate bounded native finite-difference gate; no evaluated fit"]
fn all_two_layer_parameters_and_inputs_finite_differences() {
    let epsilon = 1e-6;
    for case in network_fixture()
        .fixtures
        .iter()
        .filter(|c| c.architecture.residual_after_activation)
    {
        let mut graph = case.graph();
        let mut model = case.model();
        let result = model
            .compute(&graph, &case.loss_nodes, &case.masks, true, true)
            .unwrap();
        let mut max = 0.0_f64;
        for k in 0..model.parameters.len() {
            let value = model.parameters[k];
            model.parameters[k] = value + epsilon;
            let plus = model
                .compute(&graph, &case.loss_nodes, &case.masks, false, false)
                .unwrap()
                .loss;
            model.parameters[k] = value - epsilon;
            let minus = model
                .compute(&graph, &case.loss_nodes, &case.masks, false, false)
                .unwrap()
                .loss;
            model.parameters[k] = value;
            let numerical = (plus - minus) / (2.0 * epsilon);
            max = max.max((numerical - result.gradient[k]).abs());
            compare(
                "whole-model parameter finite difference",
                &[result.gradient[k]],
                &[numerical],
                2e-7,
            );
        }
        let mut input_max = 0.0_f64;
        for node in 0..graph.nodes() {
            for feature in 0..graph.dims {
                let value = graph.features[node][feature].1;
                graph.features[node][feature].1 = value + epsilon;
                let plus = model
                    .compute(&graph, &case.loss_nodes, &case.masks, false, false)
                    .unwrap()
                    .loss;
                graph.features[node][feature].1 = value - epsilon;
                let minus = model
                    .compute(&graph, &case.loss_nodes, &case.masks, false, false)
                    .unwrap()
                    .loss;
                graph.features[node][feature].1 = value;
                let numerical = (plus - minus) / (2.0 * epsilon);
                input_max = input_max
                    .max((numerical - result.input_gradient[node * graph.dims + feature]).abs());
                compare(
                    "two-hop input finite difference",
                    &[result.input_gradient[node * graph.dims + feature]],
                    &[numerical],
                    2e-7,
                );
            }
        }
        println!(
            "{}",
            json!({"two_layer_finite_differences":{"kind":case.kind,"parameters":model.parameters.len(),"inputs":graph.nodes()*graph.dims,"epsilon":epsilon,"parameter_max_abs":max,"input_max_abs":input_max}})
        );
    }
}
