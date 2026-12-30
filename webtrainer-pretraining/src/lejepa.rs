//! LeJEPA source objective and deterministic independent directions. See PORT.md.
//! The reference pairing is the upstream one global and one local view; the objective
//! itself also supports bounded multi-view input. No pretrained model or image loader.
use super::{MAX_BATCH, Res, derror, err, q, random, unit};
use nous::learn::solve::{gemm::gemm_nt, q32::from_grid};

pub const SLICES: usize = 1024;
// Objective admission is independent of the legacy dense trainer/checkpoint
// dimensions; match the pinned ViT-S multicrop projector without changing them.
pub const MAX_OBJECTIVE_DIM: usize = 512;
pub const MAX_VIEWS: usize = 8;
const TILE: usize = 32;
const POINTS: usize = 17;
pub const LAMBDA: f64 = 0.02;

/// Unit vectors (S × D, one contiguous direction each), deterministic native seed.
/// This is independent SplitMix64 + Box-Muller, not PyTorch's device RNG: upstream
/// parity is conditional on the identical supplied (fixed-grid) directions.
pub fn directions(d: usize, slices: usize, seed: u64, step: u64) -> Res<Vec<i64>> {
    if !(2..=MAX_OBJECTIVE_DIM).contains(&d) || !(1..=SLICES).contains(&slices) {
        return Err(err("invalid direction shape"));
    }
    let mut rng = seed ^ step.wrapping_mul(0x517cc1b727220a95);
    let mut a = Vec::with_capacity(d * slices);
    let mut row = vec![0.; d];
    for _ in 0..slices {
        for chunk in row.chunks_mut(2) {
            // Open unit interval; no ln(0).
            let u = ((random(&mut rng) >> 11) as f64 + 0.5) / 9007199254740992.;
            let r = (-2. * u.ln()).sqrt();
            let theta = std::f64::consts::TAU * unit(&mut rng);
            let (s, c) = theta.sin_cos();
            chunk[0] = r * c;
            if chunk.len() == 2 {
                chunk[1] = r * s;
            }
        }
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm > 0. && norm.is_finite()) {
            return Err(err("degenerate directions"));
        }
        for &v in &row {
            a.push(q(v / norm)?);
        }
    }
    Ok(a)
}

#[derive(Debug, Clone, Copy)]
pub struct Terms {
    pub total: f64,
    pub invariance: f64,
    pub sigreg: f64,
}

/// Exact pinned stable-pretraining library (pooled SIGReg) loss law,
/// not the paper per-view variant; conditional on the supplied normalized directions. Input
/// Q32 rows in view-major order V×B×D, first G views global. Native Q32 GEMM projection,
/// f64 quadrature/adjoint (one final grid rounding). No side effects, no full N×S×T
/// tensor; a tile of S columns at a time. Upstream default t_max=3, T=17, λ=.02.
pub fn objective(
    z: &[i64],
    views: usize,
    batch: usize,
    d: usize,
    global: usize,
    a: &[i64],
) -> Res<(Terms, Vec<i64>)> {
    if !(2..=MAX_VIEWS).contains(&views)
        || !(2..=MAX_BATCH).contains(&batch)
        || !(2..=MAX_OBJECTIVE_DIM).contains(&d)
        || global == 0
        || global >= views
        || z.len() != views * batch * d
        || a.is_empty()
        || a.len() % d != 0
        || a.len() / d > SLICES
        || z.iter().any(|&v| from_grid(v).abs() > 16.)
    {
        return Err(err("invalid LeJEPA shape or grid bounds"));
    }
    let slices = a.len() / d;
    for r in a.chunks_exact(d) {
        let n = r.iter().map(|&v| from_grid(v).powi(2)).sum::<f64>();
        if (n - 1.).abs() > 1e-7 {
            return Err(err("direction not unit length"));
        }
    }
    let n = views * batch;
    let inv_scale = 1. / (n * d) as f64;
    let mut g = vec![0.; z.len()];
    let mut inv = 0.;
    // The center is differentiable, not a detached teacher. Chain rule includes
    // the residual sum of every view into each source global view.
    for j in 0..batch * d {
        let center = (0..global)
            .map(|v| from_grid(z[v * batch * d + j]))
            .sum::<f64>()
            / global as f64;
        let mut residual_sum = 0.;
        for v in 0..views {
            let idx = v * batch * d + j;
            let r = from_grid(z[idx]) - center;
            inv += r * r * inv_scale;
            g[idx] = 2. * r * inv_scale;
            residual_sum += r;
        }
        for v in 0..global {
            g[v * batch * d + j] -= 2. * residual_sum * inv_scale / global as f64;
        }
    }
    let dt = 3. / (POINTS - 1) as f64;
    let t = std::array::from_fn::<_, POINTS, _>(|i| i as f64 * dt);
    let phi = t.map(|t| (-0.5 * t * t).exp());
    let w = std::array::from_fn::<_, POINTS, _>(|i| {
        phi[i]
            * if i == 0 || i + 1 == POINTS {
                dt
            } else {
                2. * dt
            }
    });
    let mut sig = 0.;
    let mut projected_grad = vec![0.; n];
    let mut trig = vec![(0., 0.); n];
    let mut direction = vec![0.; d];
    for start in (0..slices).step_by(TILE) {
        let end = (start + TILE).min(slices);
        let m = end - start;
        let p = derror(gemm_nt(z, &a[start * d..end * d], n, d, m))?;
        for j in 0..m {
            projected_grad.fill(0.);
            for k in 1..POINTS {
                // t=0 contributes exactly zero
                let (mut sm, mut cm) = (0., 0.);
                for i in 0..n {
                    let (s, c) = (from_grid(p[i * m + j]) * t[k]).sin_cos();
                    trig[i] = (s, c);
                    sm += s;
                    cm += c;
                }
                sm /= n as f64;
                cm = cm / n as f64 - phi[k];
                sig += w[k] * (sm * sm + cm * cm) * n as f64 / slices as f64;
                let c = 2. * w[k] * t[k] * LAMBDA / slices as f64;
                for i in 0..n {
                    let (s, cos) = trig[i];
                    projected_grad[i] += c * (sm * cos - cm * s);
                }
            }
            // Same direction and accumulation order; convert once, with
            // contiguous independent gradient rows instead of reindexing.
            for (dst, &v) in direction
                .iter_mut()
                .zip(&a[(start + j) * d..(start + j + 1) * d])
            {
                *dst = from_grid(v);
            }
            for (row, &dp) in g.chunks_exact_mut(d).zip(&projected_grad) {
                for (dst, &v) in row.iter_mut().zip(&direction) {
                    *dst += dp * v;
                }
            }
        }
    }
    let total = inv + LAMBDA * sig;
    if !total.is_finite() {
        return Err(err("nonfinite objective"));
    }
    let grad = g.into_iter().map(q).collect::<Res<Vec<_>>>()?;
    Ok((
        Terms {
            total,
            invariance: inv,
            sigreg: sig,
        },
        grad,
    ))
}
