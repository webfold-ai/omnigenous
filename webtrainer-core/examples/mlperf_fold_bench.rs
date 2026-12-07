//! MLPerf v6.1 Workload Benchmark (MoE + Dense) for `webtrainer-core` + `iotadb`:
//! Closed-Form Integer-Grid Gram + Data-Fit Lloyd Codebook vs. Uniform Low-Bit & Iterative Float SGD.
//!
//! Run:
//! ```sh
//! cargo run --release --example mlperf_fold_bench -- [iotadb_addr]
//! ```

use std::time::Instant;
use webtrainer_core::{GH, GramShard, RespLedger, SubmitOutcome, cb_quant, hsum, leaf};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
    }
    /// Realistic asymmetric SwiGLU / SiLU activation draw (`silu(z) = z / (1 + e^-z)` with a heavy
    /// positive tail and bounded negative trough `>= -0.278`), matching Llama 3.1 and GPT-OSS FFN
    /// activations where uniform `[-max, +max]` or `[min, max]` spacing wastes bins in the sparse tail.
    fn next_heavy(&mut self) -> f64 {
        let u = self.next_f64();
        let z = 3.0 * u * u * u + 0.8 * u;
        z / (1.0 + (-z).exp())
    }
}

fn mse(x: &[f64], y: &[f64], w: &[f64], rows: usize, d: usize, out_dim: usize) -> f64 {
    let mut sum_sq = 0.0_f64;
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let yr = &y[r * out_dim..(r + 1) * out_dim];
        for c in 0..out_dim {
            let mut pred = 0.0;
            for j in 0..d {
                pred += xr[j] * w[j * out_dim + c];
            }
            let diff = pred - yr[c];
            sum_sq += diff * diff;
        }
    }
    sum_sq / ((rows * out_dim) as f64)
}

fn run_workload(name: &str, is_moe: bool, seed: u64) {
    let mut rng = Rng(seed);
    let n_shards = 8usize;
    let rows_per_shard = 512usize;
    let n_train = n_shards * rows_per_shard; // 4096 rows across 8 shards
    let n_test = 1024usize;
    let d = 64usize;
    let out_dim = 8usize;
    let nmax = 16384u32;

    // Ground-truth teacher weights (MoE routed sparse experts vs Dense block).
    let mut w_true = vec![0.0_f64; d * out_dim];
    for j in 0..d {
        for c in 0..out_dim {
            if is_moe {
                // MoE: each output channel routes primarily through 2 expert feature bands.
                let band = (j * 4) / d;
                if band == (c % 4) || band == ((c + 1) % 4) {
                    w_true[j * out_dim + c] = rng.next_f64() * 0.6;
                }
            } else {
                w_true[j * out_dim + c] = rng.next_f64() * 0.35;
            }
        }
    }

    let mut gen_split = |rows: usize| -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0_f64; rows * d];
        let mut y = vec![0.0_f64; rows * out_dim];
        for r in 0..rows {
            for j in 0..d {
                x[r * d + j] = rng.next_heavy();
            }
            for c in 0..out_dim {
                let mut s = 0.0;
                for j in 0..d {
                    s += x[r * d + j] * w_true[j * out_dim + c];
                }
                y[r * out_dim + c] = s + rng.next_f64() * 0.03;
            }
        }
        (x, y)
    };

    let (x_train, y_train) = gen_split(n_train);
    let (x_test, y_test) = gen_split(n_test);

    // 0. Arm 0: Closed-form 8-shard Exact-Integer Gram (`apeiron::gram_fold_i8` + Cholesky)
    let t_exact = Instant::now();
    let mut global_exact = GramShard::zeros(d, out_dim, nmax);
    for s in 0..n_shards {
        let xs = &x_train[s * rows_per_shard * d..(s + 1) * rows_per_shard * d];
        let ys = &y_train[s * rows_per_shard * out_dim..(s + 1) * rows_per_shard * out_dim];
        let sh = GramShard::from_direct_int_grid(xs, ys, rows_per_shard, d, out_dim, nmax);
        global_exact.merge(&sh);
    }
    let w_exact = global_exact.solve_ridge(1e-6);
    let ms_exact = t_exact.elapsed().as_secs_f64() * 1000.0;
    let mse_exact = mse(&x_test, &y_test, &w_exact, n_test, d, out_dim);

    // 1. Arm 1: Closed-form 8-shard Lloyd k=15 (4-bit NVFP4-equivalent data-fit codebook) + Cholesky
    let t0 = Instant::now();
    let mut global_lloyd15 = GramShard::zeros(d, out_dim, nmax);
    let mut shards_l15 = Vec::with_capacity(n_shards);
    for s in 0..n_shards {
        let xs = &x_train[s * rows_per_shard * d..(s + 1) * rows_per_shard * d];
        let ys = &y_train[s * rows_per_shard * out_dim..(s + 1) * rows_per_shard * out_dim];
        let sh = GramShard::from_lloyd_quant(xs, ys, rows_per_shard, d, out_dim, 15, nmax);
        global_lloyd15.merge(&sh);
        shards_l15.push(sh);
    }
    let w_lloyd15 = global_lloyd15.solve_ridge(1e-5);
    let ms_lloyd15 = t0.elapsed().as_secs_f64() * 1000.0;
    let mse_lloyd15 = mse(&x_test, &y_test, &w_lloyd15, n_test, d, out_dim);
    let cone_r8 = global_lloyd15.cone_fraction(8);

    // Verify order-free merge + Byzantine shard injection & O(1) unfold on the 8 shards:
    let poison = GramShard::from_quantized_codes(
        &vec![127_i64; rows_per_shard * d],
        &vec![-127_i64; rows_per_shard * out_dim],
        rows_per_shard,
        d,
        out_dim,
        nmax,
    );
    let mut rev_merged = GramShard::zeros(d, out_dim, nmax);
    rev_merged.merge(&poison);
    for sh in shards_l15.iter().rev() {
        rev_merged.merge(sh);
    }
    rev_merged.unfold(&poison);
    let order_free_bit_exact = rev_merged == global_lloyd15;

    // 2. Arm 2: Closed-form 8-shard Lloyd k=5 (2.3-bit data-fit codebook) + Cholesky
    let t1 = Instant::now();
    let mut global_lloyd3 = GramShard::zeros(d, out_dim, nmax);
    for s in 0..n_shards {
        let xs = &x_train[s * rows_per_shard * d..(s + 1) * rows_per_shard * d];
        let ys = &y_train[s * rows_per_shard * out_dim..(s + 1) * rows_per_shard * out_dim];
        let sh = GramShard::from_lloyd_quant(xs, ys, rows_per_shard, d, out_dim, 5, nmax);
        global_lloyd3.merge(&sh);
    }
    let w_lloyd3 = global_lloyd3.solve_ridge(1e-5);
    let ms_lloyd3 = t1.elapsed().as_secs_f64() * 1000.0;
    let mse_lloyd3 = mse(&x_test, &y_test, &w_lloyd3, n_test, d, out_dim);

    // 3. Arm 3: Uniform k=5 baseline (`from_uniform_quant` with 5 evenly-spaced levels)
    let t2 = Instant::now();
    let mut global_unif3 = GramShard::zeros(d, out_dim, nmax);
    for s in 0..n_shards {
        let xs = &x_train[s * rows_per_shard * d..(s + 1) * rows_per_shard * d];
        let ys = &y_train[s * rows_per_shard * out_dim..(s + 1) * rows_per_shard * out_dim];
        let sh = GramShard::from_uniform_quant(xs, ys, rows_per_shard, d, out_dim, 5, nmax);
        global_unif3.merge(&sh);
    }
    let w_unif3 = global_unif3.solve_ridge(1e-5);
    let ms_unif3 = t2.elapsed().as_secs_f64() * 1000.0;
    let mse_unif3 = mse(&x_test, &y_test, &w_unif3, n_test, d, out_dim);

    // 4. Arm 4: REG-4 Reservoir Baseline (Random Fourier Features cos(W_rff x + b) + ridge)
    let t3 = Instant::now();
    let mut rff_rng = Rng(seed ^ 0x5555);
    let mut w_rff = vec![0.0_f64; d * d];
    let mut b_rff = vec![0.0_f64; d];
    for i in 0..d {
        for j in 0..d {
            w_rff[i * d + j] = rff_rng.next_f64() * 0.4;
        }
        b_rff[i] = rff_rng.next_f64() * std::f64::consts::PI;
    }
    let lift_rff = |x: &[f64], rows: usize| -> Vec<f64> {
        let mut z = vec![0.0_f64; rows * d];
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            for k in 0..d {
                let mut dot = b_rff[k];
                for j in 0..d {
                    dot += w_rff[k * d + j] * xr[j];
                }
                z[r * d + k] = dot.cos();
            }
        }
        z
    };
    let z_train = lift_rff(&x_train, n_train);
    let z_test = lift_rff(&x_test, n_test);
    let rff_shard =
        GramShard::from_uniform_quant(&z_train, &y_train, n_train, d, out_dim, 15, nmax);
    let w_rff_out = rff_shard.solve_ridge(1e-3);
    let ms_rff = t3.elapsed().as_secs_f64() * 1000.0;
    let mse_rff = mse(&z_test, &y_test, &w_rff_out, n_test, d, out_dim);

    // 5. Arm 5: Iterative Float SGD + DisTrO/DiLoCo-style shard mean (50 epochs)
    let t4 = Instant::now();
    let mut w_sgd = vec![0.0_f64; d * out_dim];
    let mut w_sgd_partitioned = vec![0.0_f64; d * out_dim];
    let lr = 0.08_f64;
    let epochs = 50usize;
    for _ep in 0..epochs {
        let mut shard_grads = vec![vec![0.0_f64; d * out_dim]; n_shards];
        for s in 0..n_shards {
            let xs = &x_train[s * rows_per_shard * d..(s + 1) * rows_per_shard * d];
            let ys = &y_train[s * rows_per_shard * out_dim..(s + 1) * rows_per_shard * out_dim];
            let g = &mut shard_grads[s];
            for r in 0..rows_per_shard {
                let xr = &xs[r * d..(r + 1) * d];
                let yr = &ys[r * out_dim..(r + 1) * out_dim];
                for c in 0..out_dim {
                    let mut pred = 0.0;
                    for j in 0..d {
                        pred += xr[j] * w_sgd[j * out_dim + c];
                    }
                    let err = pred - yr[c];
                    for j in 0..d {
                        g[j * out_dim + c] += (2.0 / (rows_per_shard as f64)) * err * xr[j];
                    }
                }
            }
        }
        // Synchronous barrier mean(S_0..7) vs partitioned tree-mean((mean(S_0..5) + mean(S_6..7))/2)
        for idx in 0..(d * out_dim) {
            let full_mean: f64 =
                shard_grads.iter().map(|g| g[idx]).sum::<f64>() / (n_shards as f64);
            let group_a: f64 = shard_grads[0..6].iter().map(|g| g[idx]).sum::<f64>() / 6.0;
            let group_b: f64 = shard_grads[6..8].iter().map(|g| g[idx]).sum::<f64>() / 2.0;
            let part_mean = 0.5 * (group_a + group_b);
            w_sgd[idx] -= lr * full_mean;
            w_sgd_partitioned[idx] -= lr * part_mean;
        }
    }
    let ms_sgd = t4.elapsed().as_secs_f64() * 1000.0;
    let mse_sgd = mse(&x_test, &y_test, &w_sgd, n_test, d, out_dim);
    let partition_drift_l2: f64 = w_sgd
        .iter()
        .zip(&w_sgd_partitioned)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();

    println!(
        "=== WORKLOAD: {name} (shards={n_shards}, train={n_train}, test={n_test}, d={d}, out={out_dim}) ==="
    );
    println!(
        "diagnostics: cone_fraction_r8={cone_r8:.4} order_free_and_unfold_bit_exact={order_free_bit_exact} distro_mean_partition_drift_l2={partition_drift_l2:.6}"
    );
    println!("arm\theldout_mse\twall_ms\tspeedup_vs_sgd\tbaseline_sgd_mse");
    println!(
        "ClosedForm_ExactInt_Gram+Cholesky\t{mse_exact:.6}\t{ms_exact:.2}\t{:.2}x\t{mse_sgd:.6}",
        ms_sgd / ms_exact.max(1e-6)
    );
    println!(
        "ClosedForm_Lloyd_k15_IntGrid(4bit)\t{mse_lloyd15:.6}\t{ms_lloyd15:.2}\t{:.2}x\t{mse_sgd:.6}",
        ms_sgd / ms_lloyd15.max(1e-6)
    );
    println!(
        "ClosedForm_Lloyd_k5_IntGrid(2.3bit)\t{mse_lloyd3:.6}\t{ms_lloyd3:.2}\t{:.2}x\t{mse_sgd:.6}",
        ms_sgd / ms_lloyd3.max(1e-6)
    );
    println!(
        "Uniform_k5_Quant_Baseline(2.3bit)\t{mse_unif3:.6}\t{ms_unif3:.2}\t{:.2}x\t{mse_sgd:.6}",
        ms_sgd / ms_unif3.max(1e-6)
    );
    println!(
        "Reservoir_RFF_Baseline(REG-4)\t{mse_rff:.6}\t{ms_rff:.2}\t{:.2}x\t{mse_sgd:.6}",
        ms_sgd / ms_rff.max(1e-6)
    );
    println!("Iterative_SGD_50ep_DisTrO_Mean\t{mse_sgd:.6}\t{ms_sgd:.2}\t1.00x\t{mse_sgd:.6}\n");
}

fn verify_iotadb_ledger(addr: &str) {
    let ledger = RespLedger::new(addr);
    let run_id = format!("bench_{}", std::process::id());
    let g_raw = [-1.0, -0.95, 0.0, 0.02, 0.98, 1.0, -1.0, 1.0];
    let h_raw = [1.0; 8];
    let q_pairs: Vec<GH> = cb_quant(&g_raw, &h_raw, 3, 100);

    // Arrival order: reverse permutation, with duplicate gossip deliveries and 1 poisoned peer.
    let order = [7usize, 2, 5, 0, 3, 6, 1, 4];
    let mut dup_ignored = 0usize;
    for &idx in &order {
        let peer_id = format!("peer_{idx}");
        let res1 = ledger
            .submit_gh(&run_id, &peer_id, 0, q_pairs[idx])
            .expect("iotadb submit_gh");
        assert!(matches!(res1, SubmitOutcome::Applied(_)));
        // Inject duplicate gossip packet for the same peer_id:
        let res_dup = ledger
            .submit_gh(&run_id, &peer_id, 0, q_pairs[idx])
            .expect("iotadb duplicate submit_gh");
        if res_dup == SubmitOutcome::DuplicateIgnored {
            dup_ignored += 1;
        }
    }

    // Inject Byzantine poisoned peer, then revoke via O(1) hist_subtract on iotadb:
    let poison: GH = (999_999, 888_888);
    let _ = ledger
        .submit_gh(&run_id, "peer_byzantine", 0, poison)
        .expect("submit poison");
    let after_revoke = ledger
        .revoke_gh(&run_id, "peer_byzantine", 0, poison)
        .expect("revoke poison")
        .expect("poison was present");

    let expected = hsum(&q_pairs);
    let stored = ledger.read_gh(&run_id, 0).expect("read_gh");
    let ridge_leaf = leaf(stored, 10);
    assert_eq!(after_revoke, expected);
    assert_eq!(stored, expected);
    println!(
        "=== IOTADB LIVE LEDGER VERIFICATION ({addr}, run={run_id}) ===\nhonest_peers=8 duplicates_ignored={dup_ignored}/8 byzantine_revoked=1 stored_gh={stored:?} expected_hsum={expected:?} bit_exact={} leaf_bu={ridge_leaf:?}",
        stored == expected
    );
}

fn main() {
    run_workload(
        "MLPerf_v6.1_MoE_Routed_Expert_Block (GPT-OSS-style)",
        true,
        101,
    );
    run_workload(
        "MLPerf_v6.1_Dense_Transformer_Block (Llama-3.1-style)",
        false,
        202,
    );

    if let Some(addr) = std::env::args().nth(1) {
        verify_iotadb_ledger(&addr);
    }
}
