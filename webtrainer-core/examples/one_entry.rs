fn main() {
    let rows = 1024usize;
    let wz = 8usize;
    let mut s: i64 = 0x2545F4914F6CDD1D;
    let codes: Vec<i64> = (0..rows * wz)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 255) - 127
        })
        .collect();
    let design: Vec<i8> = codes.iter().map(|&v| v as i8).collect();
    let g_i8 = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &design, rows, wz).unwrap();
    const F: i64 = 1 << 24;
    let d32: Vec<i64> = codes.iter().map(|&v| v * F).collect();
    let g_s = apeiron::learn::solve::syrk::wsyrk(&d32, None, rows, wz).unwrap();
    println!("raw gram_fold_i8[0] = {}", g_i8[0]);
    println!("wsyrk[0]            = {}", g_s[0]);
    println!(
        "ratio               = {:.4}",
        g_s[0] as f64 / g_i8[0] as f64
    );
    println!(
        "log2(ratio)         = {:.4}",
        (g_s[0] as f64 / g_i8[0] as f64).log2()
    );
}
