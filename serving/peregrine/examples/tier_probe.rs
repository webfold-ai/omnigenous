//! Probe: fetch per-expert slabs from the real Qwen4-35B split GGUF through
//! `GgufTierSource::slab` — the served tier path's own fetch — and print the slab lengths.
//! Any zero-length slab is the empty-slice panic the serving tier hits at matvec.rs:906.

use peregrine::serve::gguf::Gguf;
use peregrine::serve::model::tiers_gguf::GgufTierSource;

fn main() {
    let path = std::env::args().nth(1).expect("usage: tier_probe <model.gguf> <layer>");
    let layer: u32 = std::env::args().nth(2).expect("layer").parse().expect("layer u32");
    let g = Gguf::open(&path).expect("gguf open");
    let names = [
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    ];
    for name in &names {
        let t = g.tensor(name).unwrap_or_else(|| panic!("no tensor {name}"));
        let owner = g.owner(name).unwrap_or_else(|| panic!("no owner for {name}"));
        println!(
            "{name}: type {} elems {} owner {} at {}",
            t.ggml_type,
            t.n_elements(),
            owner.path.rsplit('/').next().unwrap_or("?"),
            owner.data0
        );
    }
    let mut src = GgufTierSource::open(&g, [&names[0], &names[1], &names[2]]);
    // The slab geometry the served tier computes per expert: n_elem/3 per projection.
    let per_proj = g
        .tensor(&names[0])
        .expect("gate")
        .n_elements()
        / u64::from(GEOM_EXPERTS);
    for expert in [0_u32, 1, 7, 127, 254, 255] {
        let off = u64::from(expert) * per_proj;
        let lens = [
            src.slab(&names[0], off, per_proj).len(),
            src.slab(&names[1], off, per_proj).len(),
            src.slab(&names[2], off, per_proj).len(),
        ];
        println!("expert {expert}: slab lens {} / {} / {}", lens[0], lens[1], lens[2]);
    }
}
const GEOM_EXPERTS: u32 = 256;
