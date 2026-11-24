//! The AlgoPerf arm, on apeiron. Not a port of a port.
//!
//! Protocol (stdin, little-endian, no serde): `rows d k r\n`, then `rows*d` i8 of X,
//! then `rows*k` i8 of Y. stdout: `cone <f64>\n`, `lam <f64> ...\n`, then `d*k` solved weights
//! in Q32.32, row-major `d x k` (weight of input `i` for output `j` at index `i*k + j`).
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
    let mut inbuf = Vec::new();
    std::io::stdin()
        .read_to_end(&mut inbuf)
        .map_err(|e| e.to_string())?;
    let nl = inbuf.iter().position(|&b| b == b'\n').ok_or("no header")?;
    let head = std::str::from_utf8(&inbuf[..nl]).map_err(|e| e.to_string())?;
    let v: Vec<usize> = head
        .split_whitespace()
        .map(|s| s.parse::<usize>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let (rows, d, k, r) = match v.as_slice() {
        [rows, d, k, r] => (*rows, *d, *k, *r),
        _ => return Err("header must be: rows d k r".into()),
    };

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
    let g_all = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &design, rows, wz)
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

    // The spectrum: the cone is printed with the number (REG-3).
    let top = apeiron::learn::solve::eig::top_eigh(&g_xx, d, r.min(d))
        .map_err(|e| format!("eig: {e:?}"))?;
    let mut num: i128 = 0;
    for l in &top.evals {
        num += (*l as i128) * (*l as i128);
    }
    let mut den: i128 = 0;
    for g in &g_xx {
        den += (*g as i128) * (*g as i128);
    }
    let cone = if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    };

    // The read: one Cholesky over the folded Gram.
    let solved = apeiron::learn::solve::chol::chol_solve(&g_xx, &b, d, k)
        .map_err(|e| format!("solve: {e:?}"))?;

    let out = std::io::stdout();
    let mut w = out.lock();
    writeln!(w, "cone {cone:.6}").map_err(|e| e.to_string())?;
    let lams: Vec<String> = top.evals.iter().map(|l| format!("{:.6}", q32_to_f64(*l))).collect();
    writeln!(w, "lam {}", lams.join(" ")).map_err(|e| e.to_string())?;
    writeln!(w, "resid {}", solved.residual_max).map_err(|e| e.to_string())?;
    for val in &solved.x {
        writeln!(w, "{val}").map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The law, checked against apeiron's own fold: the read solves the Gram the fold produced.

    fn design(rows: usize, d: usize, k: usize) -> (Vec<i8>, Vec<i8>, Vec<i8>) {
        // A deterministic LCG, so the test is a fact and not a seed.
        let mut s: i64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
        let g_all = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &z, rows, wz).unwrap();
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
        let scale = g.iter().map(|v| (*v as i128).abs()).max().unwrap_or(1).max(1);
        assert!(
            worst * 4096 <= scale,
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
        let g_all = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &z, rows, wz).unwrap();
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
