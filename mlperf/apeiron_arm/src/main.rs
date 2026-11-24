//! The AlgoPerf arm, on apeiron. Not a port of a port.
//!
//! Protocol (stdin, little-endian, no serde): `rows d k r\n`, then `rows*d` i8 of X,
//! then `rows*k` i8 of Y. stdout: `cone <f64>\n`, `lam <f64> ...\n`, then `k*d` i64 solved
//! weights as decimal lines.
//!
//! The whole arm is the atlas pattern and nothing else: one Gram over the concatenated
//! `[X | Y]` design (so the `XᵀY` block is the fold's own output, not a second loop), the
//! spectrum read for the cone diagnostic, one Cholesky solve of the read.

use std::io::{Read, Write};

fn main() -> Result<(), String> {
    let mut inbuf = Vec::new();
    std::io::stdin().read_to_end(&mut inbuf).map_err(|e| e.to_string())?;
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

    let xb = &inbuf[nl + 1..nl + 1 + rows * d];
    let yb = &inbuf[nl + 1 + rows * d..nl + 1 + rows * d + rows * k];
    let x: Vec<i8> = xb.iter().map(|&b| b as i8).collect();
    let y: Vec<i8> = yb.iter().map(|&b| b as i8).collect();

    // One design, one fold: the `XᵀY` block falls out of the `[X | Y]` Gram.
    let wz = d + k;
    let mut design = vec![0i8; rows * wz];
    for row in 0..rows {
        design[row * wz..row * wz + d].copy_from_slice(&x[row * d..row * d + d]);
        design[row * wz + d..row * wz + wz].copy_from_slice(&y[row * k..row * k + k]);
    }
    let g_all = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &design, rows, wz)
        .map_err(|e| format!("gram: {e:?}"))?;

    // The cone, printed with the number (REG-3): the spectrum of the X block.
    let mut g_xx = vec![0i64; d * d];
    for i in 0..d {
        g_xx[i * d..i * d + d].copy_from_slice(&g_all[i * wz..i * wz + d]);
    }
    let top = apeiron::learn::solve::eig::top_eigh(&g_xx, d, r.min(d))
        .map_err(|e| format!("eig: {e:?}"))?;

    // The read: b = XᵀY, taken from the same Gram; one Cholesky.
    let mut b = vec![0i64; d * k];
    for i in 0..d {
        for j in 0..k {
            b[i * k + j] = g_all[i * wz + d + j];
        }
    }
    let solved = apeiron::learn::solve::chol::chol_solve(&g_xx, &b, d, k)
        .map_err(|e| format!("solve: {e:?}"))?;

    let out = std::io::stdout();
    let mut w = out.lock();
    writeln!(w, "cone {}", top.cone_fraction()).map_err(|e| e.to_string())?;
    let lams: Vec<String> = top.values.iter().map(|l| l.to_string()).collect();
    writeln!(w, "lam {}", lams.join(" ")).map_err(|e| e.to_string())?;
    for val in solved.into_iter() {
        writeln!(w, "{val}").map_err(|e| e.to_string())?;
    }
    Ok(())
}
