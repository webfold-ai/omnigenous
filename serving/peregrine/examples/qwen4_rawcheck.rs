//! Raw dequant cross-check: prints dequanted values of a few real tensors through the crate's own
//! GGUF reader, so an independent dequantisation (the Python reference) can be checked against it.
//!
//! ```sh
//! cargo run --release -p peregrine --example qwen4_rawcheck -- <file1.gguf>
//! ```

use peregrine::serve::gguf::Gguf;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: qwen4_rawcheck <file1.gguf>");
    let g = Gguf::open(&dir).expect("gguf open");
    // (tensor, element offset, count) — all offsets and counts whole 256-blocks unless the
    // tensor is tiny, where the whole f32 vector is read
    let probes: &[(&str, u64, u64)] = &[
        ("token_embd.weight", 760 * 2048, 2048),
        ("token_embd.weight", 6511 * 2048, 2048),
        ("token_embd.weight", 369 * 2048, 2048),
        ("output.weight", 11751 * 2048, 2048),
        ("output.weight", 198 * 2048, 2048),
        ("blk.0.hc_attn_norm.weight", 0, 256),
        ("blk.0.hc_attn_down_inject.weight", 0, 256),
        ("blk.0.hc_attn_up.weight", 0, 256),
        ("blk.0.ssm_a", 0, 32),
        ("blk.0.ssm_dt.bias", 0, 32),
        ("blk.0.ssm_conv1d.weight", 0, 256),
        ("blk.0.attn_qkv_gate.weight", 0, 256),
        ("blk.0.ssm_beta_alpha.weight", 0, 256),
        ("blk.0.ssm_norm.weight", 0, 128),
        ("blk.0.ssm_out.weight", 0, 256),
        ("blk.0.ffn_gate_inp.weight", 0, 256),
        ("blk.0.ffn_gate_exps.weight", 0, 256),
        ("blk.0.ffn_up_exps.weight", 0, 256),
        ("blk.0.ffn_down_exps.weight", 0, 256),
        ("blk.0.ffn_gate_inp_shexp.weight", 0, 256),
        ("blk.0.ffn_gate_shexp.weight", 0, 256),
        ("blk.0.ffn_down_shexp.weight", 0, 256),
        ("blk.1.ple_key.weight", 0, 256),
        ("blk.1.ple_value.weight", 0, 256),
        ("blk.1.ple_norm_key.weight", 0, 256),
        ("blk.1.ple_conv1d.weight", 0, 256),
        ("blk.3.attn_q.weight", 0, 256),
        ("blk.3.attn_k.weight", 0, 256),
        ("blk.3.attn_v.weight", 0, 256),
        ("blk.3.attn_q_norm.weight", 0, 256),
        ("blk.3.attn_output.weight", 0, 256),
        ("blk.3.indexer.k_proj.weight", 0, 256),
        ("blk.3.indexer.q_proj.weight", 0, 256),
        ("blk.3.indexer.k_norm.weight", 0, 128),
        ("output_hc_norm.weight", 0, 256),
        ("output_hc_down.weight", 0, 256),
        ("output_hc_up.weight", 0, 256),
        ("per_layer_token_embd.weight", 0, 256),
    ];
    for (name, off, cnt) in probes {
        let res = if *cnt < 256 {
            g.dequant_prefix(name, *cnt as usize)
        } else {
            g.dequant_range(name, *off, *cnt)
        };
        match res {
            Ok(v) => {
                let n = v.len();
                let show: Vec<usize> = if n > 2048 {
                    vec![n - 2048, n - 2040]
                } else {
                    vec![0, 8.min(n / 2)]
                };
                for &r in &show {
                    if r < n {
                        let end = (r + 8).min(n);
                        println!("{name} @{off} [{r}..{end}] = {:?}", &v[r..end]);
                    }
                }
                if n == 0 {
                    println!("{name} @{off}: EMPTY");
                }
            }
            Err(e) => println!("{name} @{off}: ERR {e}"),
        }
    }
}
