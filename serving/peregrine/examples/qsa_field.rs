//! Run the QSA summary-field harness (a measuring instrument, not the serving path).
//!
//! ```sh
//! cargo run --release -p peregrine --example qsa_field -- <manifest.json> <out-dir>
//! ```

use peregrine::serve::qsa_field;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: qsa_field <manifest.json> <out-dir>");
        std::process::exit(2);
    }
    match qsa_field::run(&args[0], &args[1]) {
        Ok(r) => println!(
            "[qsa-field] {} rows, {} QSA layers, peak RSS {} kB, wall {:.1} s",
            r.rows.len(),
            r.qsa_layers.len(),
            r.peak_rss_kb,
            r.wall_s
        ),
        Err(e) => {
            eprintln!("[qsa-field] {e}");
            std::process::exit(1);
        }
    }
}
