//! Train and serve a fold-trained byte count model.
//!
//! ```text
//! cargo run --release --example countlm_serve -- train corpus.txt model_dir [order]
//! cargo run --release --example countlm_serve -- serve model_dir 127.0.0.1:8080
//! ```
use peregrine_ng::countlm::CountLM;
use peregrine_ng::serve::{serve_countlm, CountLmModel};
use std::sync::Arc;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("train") if a.len() >= 4 => {
            let order: usize = a.get(4).map_or(8, |s| s.parse().expect("order"));
            let mut lm = CountLM::new(order);
            lm.fold(&std::fs::read(&a[2])?);
            std::fs::create_dir_all(&a[3])?;
            lm.save(&format!("{}/countlm.seed", a[3]))?;
            println!("wrote {}/countlm.seed (order {order})", a[3]);
            Ok(())
        }
        Some("serve") if a.len() >= 3 => {
            let m = CountLmModel::load(&a[2])?;
            serve_countlm(Arc::new(m), a.get(3).map_or("127.0.0.1:8080", |s| s), 128)
        }
        _ => {
            eprintln!("usage: countlm_serve train <corpus> <dir> [order] | serve <dir> [addr]");
            std::process::exit(2);
        }
    }
}
