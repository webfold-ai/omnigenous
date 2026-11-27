//! What `wsyrk` actually returns, on an entry computable by hand.
//!
//! One row, two columns, codes `3` and `5`. The Gram is `[[9, 15], [15, 25]]` in raw counts, so the
//! returned word divided by that value IS the constant, with no rounding in the way.
fn main() {
    for f_shift in [0u32, 4, 8, 16, 24] {
        let f = 1i64 << f_shift;
        let x: Vec<i64> = vec![3 * f, 5 * f];
        match apeiron::learn::solve::syrk::wsyrk(&x, None, 1, 2) {
            Ok(g) => println!(
                "x = [3*2^{f_shift}, 5*2^{f_shift}]  ->  g = {:?}   g[0][0]/9 = {:.6}  = 2^{:.3}",
                g,
                g[0] as f64 / 9.0,
                (g[0] as f64 / 9.0).log2()
            ),
            Err(e) => println!("x = [3*2^{f_shift}, ...]  ->  refused: {e:?}"),
        }
    }
}
