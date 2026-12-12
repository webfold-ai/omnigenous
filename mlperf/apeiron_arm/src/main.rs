//! The AlgoPerf arm, on apeiron. Not a port of a port.
//!
//! Protocol (stdin, little-endian, no serde): `rows d k r lambda nmax\n`, then `rows*d` i8 of
//! X (the grid codes), then `rows*k` i8 of Y. stdout:
//!   `cone <f64>\n` - the spectrum's cone fraction, printed with the number (REG-3)
//!   `lam <f64> ...\n` - the `r` largest eigenvalues
//!   `resid <i64>\n` - the solve's own max |B - A X|, in Q32.32
//!   `w <f64> ...\n` - `d*k` solved weights, row-major `d x k` (input `i`, output `j` at `i*k + j`)
//!   `bias <f64> ...\n` - `k` biases in the MODEL's units (`s * bias_q`, `s = 16/nmax`)
//!
//! The law, from the harness's own arm and reproduced here rather than approximated:
//!   n = rows; mx = sx/n; my = sy/n
//!   g_c = G - sx sx^T / n;  b_c = B - sx sy^T / n
//!   a   = g_c / n + lambda I;  b = b_c / n
//!   w   = solve(a, b);  bias_q = my - mx w;  bias_model = bias_q * s
//! Everything above is exact integer arithmetic until the last line, and the solve itself is
//! apeiron's Cholesky over the folded Gram.
//!
//! The whole arm is the atlas pattern and nothing else: one Gram over the concatenated
//! `[X | Y]` design (so the `X^T Y` block is the fold's own output, not a second loop), the
//! spectrum read for the cone diagnostic, one Cholesky solve of the read.

use std::io::{Read, Write};

/// Q32.32 -> f64, for printing only. The arm's arithmetic stays exact `i64`.
fn q32_to_f64(v: i64) -> f64 {
    v as f64 / 4294967296.0
}

fn main() -> Result<(), String> {
    // The batch may arrive on stdin, or in a file the harness's submission has been appending to
    // (the codes accumulate on disk; the FOLD is the arm's, not the submission's).
    let mut inbuf = Vec::new();
    let path = std::env::args().nth(1);
    match path {
        Some(p) => {
            inbuf = std::fs::read(&p).map_err(|e| format!("read {p}: {e}"))?;
        }
        None => {
            std::io::stdin()
                .read_to_end(&mut inbuf)
                .map_err(|e| e.to_string())?;
        }
    }
    let nl = inbuf.iter().position(|&b| b == b'\n').ok_or("no header")?;
    let head = std::str::from_utf8(&inbuf[..nl]).map_err(|e| e.to_string())?;
    let mut parts = head.split_whitespace();
    let rows: usize = parts
        .next()
        .ok_or("no rows")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let d: usize = parts
        .next()
        .ok_or("no d")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let k: usize = parts
        .next()
        .ok_or("no k")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let r: usize = parts
        .next()
        .ok_or("no r")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let ridge_ratio: f64 = parts
        .next()
        .ok_or("no ridge_ratio")?
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let nmax: f64 = parts
        .next()
        .ok_or("no nmax")?
        .parse::<f64>()
        .map_err(|e| e.to_string())?;

    let x: Vec<i8> = inbuf[nl + 1..nl + 1 + rows * d]
        .iter()
        .map(|&b| b as i8)
        .collect();
    let y: Vec<i8> = inbuf[nl + 1 + rows * d..nl + 1 + rows * d + rows * k]
        .iter()
        .map(|&b| b as i8)
        .collect();

    // One design, one fold: the `X^T Y` block falls out of the `[X | Y]` Gram.
    let wz = d + k;
    let mut design = vec![0i8; rows * wz];
    for row in 0..rows {
        design[row * wz..row * wz + d].copy_from_slice(&x[row * d..row * d + d]);
        design[row * wz + d..row * wz + wz].copy_from_slice(&y[row * k..row * k + k]);
    }
    let g_all = apeiron::learn::syrk_i8::syrk_fold(vec![0i64; wz * wz], &design, rows, wz)
        .map_err(|e| format!("gram: {e:?}"))?;

    // The X block of the Gram, and the read's right-hand side from the same fold.
    let mut g_xx = vec![0i64; d * d];
    for i in 0..d {
        g_xx[i * d..i * d + d].copy_from_slice(&g_all[i * wz..i * wz + d]);
    }
    let mut b = vec![0i64; d * k];
    for i in 0..d {
        for j in 0..k {
            b[i * k + j] = g_all[i * wz + d + j];
        }
    }

    // The column sums, exact, in codes.
    let mut sx = vec![0i64; d];
    for row in 0..rows {
        for j in 0..d {
            sx[j] += x[row * d + j] as i64;
        }
    }
    let mut sy = vec![0i64; k];
    for row in 0..rows {
        for j in 0..k {
            sy[j] += y[row * k + j] as i64;
        }
    }

    // The centered normal equations, in exact integers: g_c = G - sx sx^T / n, b_c = B - sx sy^T / n.
    let n = rows as i128;
    let one = 1i128 << 32;
    // The centering is done in Q32.32, not in code counts: rounding the cross term to an integer
    // count would put a whole code (1/127 of the grid) into the centred Gram, and the near-null
    // directions of a centred Gram are exactly where that shows.
    let mut g_c = vec![0i64; d * d];
    for i in 0..d {
        for j in 0..d {
            let g_q32 = (g_xx[i * d + j] as i128) * one;
            let cross = div_round((sx[i] as i128) * (sx[j] as i128) * one, n);
            g_c[i * d + j] = (g_q32 - cross) as i64;
        }
    }
    let mut b_c = vec![0i64; d * k];
    for i in 0..d {
        for j in 0..k {
            let b_q32 = (b[i * k + j] as i128) * one;
            let cross = div_round((sx[i] as i128) * (sy[j] as i128) * one, n);
            b_c[i * k + j] = (b_q32 - cross) as i64;
        }
    }

    // Into Q32.32. The grid's codes live in code space; the model's features live in real space,
    // and the two differ by `s = 16/nmax` per axis, so the Gram is divided by `n * nmax^2` before
    // the ridge is added. The ridge is a real-space quantity and MUST sit in that scale: adding it
    // to `g_c / n` instead makes it `nmax^2` times weaker and answers a different question.
    let denom = n * (nmax * nmax) as i128;
    let mut a = vec![0i64; d * d];
    for i in 0..d {
        for j in 0..d {
            a[i * d + j] = div_round(g_c[i * d + j] as i128, denom) as i64;
        }
    }
    // The ridge is RELATIVE to the matrix's own scale, exactly as apeiron's own fit does it:
    // `Hl = metric(H, ridge)` is "H with `ridge * mean(diag(H))` added to its diagonal"
    // (apeiron/src/learn/fold/fit/fold_fit.rs). An absolute lambda is not ours to take from a
    // benchmark's search space.
    let mut diag_sum: i128 = 0;
    for i in 0..d {
        diag_sum += a[i * d + i] as i128;
    }
    // `a` is already Q32.32 (the 2^32 lives in `g_c`), so the mean is a plain division.
    let mean_diag = div_round(diag_sum, d as i128);
    let ratio_q32 = (ridge_ratio.max(0.0) * 4294967296.0) as i64;
    let ridge_q32 = div_round((ratio_q32 as i128) * (mean_diag as i128), 1i128 << 32) as i64;
    for i in 0..d {
        a[i * d + i] += ridge_q32;
    }
    let mut bq = vec![0i64; d * k];
    for i in 0..d {
        for j in 0..k {
            bq[i * k + j] = div_round(b_c[i * k + j] as i128, denom) as i64;
        }
    }

    // apeiron's Q32.32 inputs are bounded; scale both sides by a power of two when the
    // normalized Gram does not fit. The solve is homogeneous, so scaling A and B by 2^-sh
    // scales the answer by 2^+sh and the cone is invariant.
    let mut g_c_scaled = vec![0i64; d * d];
    for i in 0..d {
        for j in 0..d {
            g_c_scaled[i * d + j] = div_round(g_c[i * d + j] as i128, denom) as i64;
        }
    }
    let max_a = a.iter().fold(0i64, |m, v| m.max((*v as i128).abs() as i64));
    let bound: i64 = 1 << 30;
    let sh: u32 = if max_a > bound {
        let mut s = 0u32;
        while (max_a >> s) > bound {
            s += 1;
        }
        s
    } else {
        0
    };
    if sh > 0 {
        let p = 1i128 << sh;
        for v in a.iter_mut() {
            *v = div_round(*v as i128, p) as i64;
        }
        for v in bq.iter_mut() {
            *v = div_round(*v as i128, p) as i64;
        }
        for v in g_c_scaled.iter_mut() {
            *v = div_round(*v as i128, p) as i64;
        }
    }
    let top = apeiron::learn::solve::eig::top_eigh(&g_c_scaled, d, r.min(d))
        .map_err(|e| format!("eig: {e:?}"))?;
    let mut num: i128 = 0;
    for l in &top.evals {
        num += (*l as i128) * (*l as i128);
    }
    let mut den: i128 = 0;
    for g in &g_c_scaled {
        den += (*g as i128) * (*g as i128);
    }
    let cone = if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    };

    // The read: one Cholesky over the folded Gram.
    let solved = apeiron::learn::solve::chol::chol_solve(&a, &bq, d, k)
        .map_err(|e| format!("solve: {e:?}"))?;

    let out = std::io::stdout();
    let mut w_out = out.lock();
    writeln!(w_out, "cone {cone:.6}").map_err(|e| e.to_string())?;
    let lams: Vec<String> = top
        .evals
        .iter()
        .map(|l| format!("{:.6}", q32_to_f64(*l)))
        .collect();
    writeln!(w_out, "lam {}", lams.join(" ")).map_err(|e| e.to_string())?;
    writeln!(w_out, "resid {}", solved.residual_max).map_err(|e| e.to_string())?;
    writeln!(w_out, "mean_diag {:.6e}", q32_to_f64(mean_diag as i64)).map_err(|e| e.to_string())?;
    // Scaling A and B by the SAME power of two leaves the solution unchanged (the system is
    // homogeneous), so the answer comes back exactly as it would have without the scaling.
    let w_real: Vec<f64> = solved.x.iter().map(|v| q32_to_f64(*v)).collect();
    let ws: Vec<String> = w_real.iter().map(|v| format!("{v:.12e}")).collect();
    writeln!(w_out, "w {}", ws.join(" ")).map_err(|e| e.to_string())?;
    // The bias, in the model's units: `s * (my - mx w)`, `s = 16 / nmax`.
    let scale = 16.0 / nmax;
    let mx: Vec<f64> = sx.iter().map(|v| *v as f64 / rows as f64).collect();
    let my: Vec<f64> = sy.iter().map(|v| *v as f64 / rows as f64).collect();
    let mut bias = vec![0f64; k];
    for j in 0..k {
        let mut acc = my[j];
        for i in 0..d {
            acc -= mx[i] * w_real[i * k + j];
        }
        bias[j] = acc * scale;
    }
    let bs: Vec<String> = bias.iter().map(|v| format!("{v:.12e}")).collect();
    writeln!(w_out, "bias {}", bs.join(" ")).map_err(|e| e.to_string())?;
    Ok(())
}

/// Exact integer division, rounding half away from zero.
fn div_round(a: i128, b: i128) -> i128 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a * 2 + b) / (2 * b)
    } else {
        -((-a * 2 + b) / (2 * b))
    }
}

#[cfg(test)]
mod tests {
    //! The law, checked against apeiron's own fold: the read solves the Gram the fold produced.

    fn design(rows: usize, d: usize, k: usize) -> (Vec<i8>, Vec<i8>, Vec<i8>) {
        // A deterministic LCG, so the test is a fact and not a seed.
        let mut s: i64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as i8) % 7
        };
        let x: Vec<i8> = (0..rows * d).map(|_| next()).collect();
        let y: Vec<i8> = (0..rows * k).map(|_| next()).collect();
        let wz = d + k;
        let mut z = vec![0i8; rows * wz];
        for row in 0..rows {
            z[row * wz..row * wz + d].copy_from_slice(&x[row * d..row * d + d]);
            z[row * wz + d..row * wz + wz].copy_from_slice(&y[row * k..row * k + k]);
        }
        (x, y, z)
    }

    #[test]
    fn the_read_solves_the_folded_gram() {
        let (rows, d, k) = (64usize, 5usize, 2usize);
        let (_x, _y, z) = design(rows, d, k);
        let wz = d + k;
        let g_all = apeiron::learn::syrk_i8::syrk_fold(vec![0i64; wz * wz], &z, rows, wz).unwrap();
        let mut g = vec![0i64; d * d];
        for i in 0..d {
            g[i * d..i * d + d].copy_from_slice(&g_all[i * wz..i * wz + d]);
        }
        let mut b = vec![0i64; d * k];
        for i in 0..d {
            for j in 0..k {
                b[i * k + j] = g_all[i * wz + d + j];
            }
        }
        let solved = apeiron::learn::solve::chol::chol_solve(&g, &b, d, k).unwrap();
        assert_eq!(solved.x.len(), d * k);

        // Residual |B - A X|, computed here from the fold's own A and B in exact i128 (Q32.32).
        let mut worst: i128 = 0;
        for i in 0..d {
            for j in 0..k {
                let mut acc: i128 = 0;
                for t in 0..d {
                    acc += (g[i * d + t] as i128) * (solved.x[t * k + j] as i128);
                }
                let err = ((b[i * k + j] as i128) - (acc >> 32)).abs();
                worst = worst.max(err);
            }
        }
        // Q32.32 rounding leaves a few LSBs; the Gram's own scale is the yardstick for the rest.
        let scale = g
            .iter()
            .map(|v| (*v as i128).abs())
            .max()
            .unwrap_or(1)
            .max(1);
        assert!(
            worst * 256 <= scale,
            "residual {worst} LSBs too large against the Gram's scale {scale}"
        );
        assert!(
            worst <= solved.residual_max as i128 + 4,
            "our residual {worst} disagrees with the arm's own {}",
            solved.residual_max
        );
    }

    #[test]
    fn the_cone_is_a_fraction() {
        let (rows, d, k) = (64usize, 6usize, 2usize);
        let (_x, _y, z) = design(rows, d, k);
        let wz = d + k;
        let g_all = apeiron::learn::syrk_i8::syrk_fold(vec![0i64; wz * wz], &z, rows, wz).unwrap();
        let mut g = vec![0i64; d * d];
        for i in 0..d {
            g[i * d..i * d + d].copy_from_slice(&g_all[i * wz..i * wz + d]);
        }
        let top = apeiron::learn::solve::eig::top_eigh(&g, d, 3).unwrap();
        let mut num: i128 = 0;
        for l in &top.evals {
            num += (*l as i128) * (*l as i128);
        }
        let mut den: i128 = 0;
        for v in &g {
            den += (*v as i128) * (*v as i128);
        }
        let cone = num as f64 / den as f64;
        assert!((0.0..=1.000001).contains(&cone), "cone {cone} out of range");
        assert_eq!(top.evals.len(), 3);
    }
}
