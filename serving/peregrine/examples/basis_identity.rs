//! `basis_identity` — Orca item 578: is the basis's kernel surface byte-for-byte the one the
//! qwen4exp device chain builds from the vendored modelfold fork? One row per builder at the
//! chain's own argument shapes: `same` or `DIFF`, with both byte lengths. The basis is `nous`'s GPU
//! stack after the crate split (was `apeiron::gpu`; `src/gpu` moved to `nous/src/gpu`). The chain
//! moves onto the basis through this gate: every `DIFF` is a kernel the basis PR must carry (ported
//! under an additive name, its bytes then compared through `APEIRON_FORK_FORMS=1`), every `same`
//! is a clean swap.
//!
//! ```sh
//! cargo run --release -p peregrine --example basis_identity            # the shared names
//! APEIRON_FORK_FORMS=1 cargo run --release -p peregrine --example basis_identity  # + the fork forms (after the apeiron PR)
//! ```
//! Builders are always-on in both crates (no `gpu` feature needed); nothing here touches Vulkan.

use modelfold::simt as mf_simt;
use nous::gpu::simt as ap_simt;

fn main() {
    // the chain's shapes (the item-578 checkpoint's family): hidden 2048, 16 q heads / 2 kv heads
    // at hd 256; dn: 32 v heads / 16 k heads at 128; vocab 248320
    let (hidden, vocab) = (2048u32, 248_320u32);
    let (nh, nkv, hd) = (16u32, 2u32, 256u32);
    let (qn, kn) = (nh * hd, nkv * hd);
    let qkv_m = qn + 2 * kn;
    let (hv, hk, hdv) = (32u32, 16u32, 128u32);
    let (kd, _vd, cd) = (hk * hdv, hv * hdv, (hk * 2 + hv) * hdv);
    let (dff, sdff, d_conv, eps, theta, tmax) =
        (1024u32, 512u32, 4u32, 1e-6f32, 1_000_000f32, 4096u32);
    let lw = 128u32;
    let mut ok = 0usize;
    let mut all = 0usize;
    macro_rules! row {
        ($name:expr, $fork:expr, $ape:expr) => {{
            let f: Vec<u8> = $fork;
            let a: Vec<u8> = $ape;
            let same = f == a;
            println!(
                "{:4} {} fork={} nous={}",
                if same { "same" } else { "DIFF" },
                $name,
                f.len(),
                a.len()
            );
            all += 1;
            ok += same as usize;
        }};
    }
    // ── simt: the builders the chain's gemvs reduce with ──
    row!(
        "gemv_bytes(F32)",
        mf_simt::gemv_bytes(hidden, 4, lw, 1, mf_simt::Carrier::F32),
        ap_simt::gemv_bytes(hidden, 4, lw, 1, ap_simt::Carrier::F32)
    );
    row!(
        "gemv_bytes(F16)",
        mf_simt::gemv_bytes(64, hidden, lw, 8, mf_simt::Carrier::F16),
        ap_simt::gemv_bytes(64, hidden, lw, 8, ap_simt::Carrier::F16)
    );
    row!(
        "gemv_dp4a_bytes(Q8)",
        mf_simt::gemv_dp4a_bytes(qkv_m, hidden, lw, 4, mf_simt::Carrier::Q8),
        ap_simt::gemv_dp4a_bytes(qkv_m, hidden, lw, 4, ap_simt::Carrier::Q8)
    );
    row!(
        "gemv_dp4a_dyn_bytes_sc(Q4)",
        mf_simt::gemv_dp4a_dyn_bytes_sc(qkv_m, hidden, lw, 4, mf_simt::Carrier::Q4, false),
        ap_simt::gemv_dp4a_dyn_bytes_sc(qkv_m, hidden, lw, 4, ap_simt::Carrier::Q4, false)
    );
    row!(
        "gemv_dp4a_batch_bytes(Q8,bt8)",
        mf_simt::gemv_dp4a_batch_bytes(cd, hidden, lw, mf_simt::Carrier::Q8, 8),
        ap_simt::gemv_dp4a_batch_bytes(cd, hidden, lw, ap_simt::Carrier::Q8, 8)
    );
    row!(
        "rmsnorm_bytes",
        mf_simt::rmsnorm_bytes(hidden, eps),
        ap_simt::rmsnorm_bytes(hidden, eps)
    );
    // ── simt_nn: the shared names the chain builds ──
    use modelfold::simt_nn as mnn;
    use nous::gpu::nn as ann;
    let pairs: Vec<(&str, Vec<u8>, Vec<u8>)> = vec![
        (
            "add_inplace_bytes",
            mnn::add_inplace_bytes(qkv_m, lw),
            ann::add_inplace_bytes(qkv_m, lw),
        ),
        (
            "argmax_partial_bytes",
            mnn::argmax_partial_bytes(vocab, 256, 256),
            ann::argmax_partial_bytes(vocab, 256, 256),
        ),
        (
            "argmax_finish_bytes",
            mnn::argmax_finish_bytes(256),
            ann::argmax_finish_bytes(256),
        ),
        (
            "copy_vec_bytes",
            mnn::copy_vec_bytes(hidden, 0),
            ann::copy_vec_bytes(hidden, 0),
        ),
        (
            "quantize_vec_bytes",
            mnn::quantize_vec_bytes(qn, 1),
            ann::quantize_vec_bytes(qn, 1),
        ),
        (
            "qk_norm_bytes",
            mnn::qk_norm_bytes(nh, hd, eps, 0),
            ann::qk_norm_bytes(nh, hd, eps, 0),
        ),
        (
            "fused_rope_kv_bytes",
            mnn::fused_rope_kv_bytes(nh, nkv, hd, tmax, theta, 0, hd, false),
            ann::fused_rope_kv_bytes(nh, nkv, hd, tmax, theta, 0, hd, false),
        ),
        (
            "attn_gate_apply_bytes",
            mnn::attn_gate_apply_bytes(qn),
            ann::attn_gate_apply_bytes(qn),
        ),
        (
            "deltanet_l2_heads_bytes",
            mnn::deltanet_l2_heads_bytes(hk, hdv, eps, 0),
            ann::deltanet_l2_heads_bytes(hk, hdv, eps, 0),
        ),
        // flash_partial is RETIRED from this table (Orca item 703): the serving chain builds it
        // from the basis only (`gpu.rs`'s `use nous::gpu::nn::*`), and the vendored fork's copy
        // was the pre-PR-89 form (4 wg_barriers, 12,528 B against v0.4.2's 5, 12,544 B). A fork
        // row here is how the stale form stayed visible as "just another DIFF"; the retirement is
        // pinned by `tests/flash_partial_retired.rs`, not by a row that invites re-vendoring.
        (
            "flash_combine_bytes",
            mnn::flash_combine_bytes(nh, hd, 4),
            ann::flash_combine_bytes(nh, hd, 4),
        ),
        (
            "pool_fill_bytes",
            mnn::pool_fill_bytes(nkv, hd, tmax, 64, 16, 4),
            ann::pool_fill_bytes(nkv, hd, tmax, 64, 16, 4),
        ),
        (
            "pool_alloc_bytes",
            mnn::pool_alloc_bytes(nh, nkv, 64, 64, 16, 4, 64),
            ann::pool_alloc_bytes(nh, nkv, 64, 64, 16, 4, 64),
        ),
    ];
    for (name, f, a) in pairs {
        let same = f == a;
        println!(
            "{:4} {name} fork={} nous={}",
            if same { "same" } else { "DIFF" },
            f.len(),
            a.len()
        );
        all += 1;
        ok += same as usize;
    }
    // ── the fork-only forms, now ported into the basis (PR 81) under additive names ──
    if std::env::var_os("APEIRON_FORK_FORMS").is_some() {
        for segs in [1u32, 4u32] {
            let rows: Vec<(String, Vec<u8>, Vec<u8>)> = vec![
                (
                    format!("deltanet_conv_silu(+segs={segs})"),
                    mnn::deltanet_conv_silu_bytes(cd, d_conv, segs),
                    ann::deltanet_conv_silu_fold_bytes(cd, d_conv, segs),
                ),
                (
                    format!("deltanet_gk(+segs={segs})"),
                    mnn::deltanet_gk_bytes(hv, segs),
                    ann::deltanet_gk_fold_bytes(hv, segs),
                ),
                (
                    format!("attn_qgate_split(+segs={segs})"),
                    mnn::attn_qgate_split_bytes(nh, nkv, hd, segs),
                    ann::attn_qgate_split_fold_bytes(nh, nkv, hd, segs),
                ),
                (
                    format!("silu_mul_q(+segs={segs})"),
                    mnn::silu_mul_q_bytes(dff, dff, 1, segs),
                    ann::silu_mul_q_fold_bytes(dff, dff, 1, segs),
                ),
                (
                    format!("silu_mul_q_slot(+segs={segs})"),
                    mnn::silu_mul_q_slot_bytes(sdff, 1, segs),
                    ann::silu_mul_q_slot_fold_bytes(sdff, 1, segs),
                ),
            ];
            for (name, f, a) in rows {
                let same = f == a;
                println!(
                    "{:4} {name} fork={} nous={}",
                    if same { "same" } else { "DIFF" },
                    f.len(),
                    a.len()
                );
                all += 1;
                ok += same as usize;
            }
        }
        for gs in [false, true] {
            let f = mnn::deltanet_gate_norm_bytes(hdv, hv, eps, gs, 2);
            let a = ann::deltanet_gate_norm_fold_bytes(hdv, hv, eps, gs, 2);
            let same = f == a;
            println!(
                "{:4} deltanet_gate_norm(+gate_sigmoid={gs},+segs=2) fork={} nous={}",
                if same { "same" } else { "DIFF" },
                f.len(),
                a.len()
            );
            all += 1;
            ok += same as usize;
        }
        let (idxd, kpool, nb, top_pools, nqh, rope_dims) =
            (128u32, 4u32, 64u32, 32u32, 16u32, 128u32);
        let rows: Vec<(&str, Vec<u8>, Vec<u8>)> = vec![
            (
                "deltanet_rule (row-block body)",
                mnn::deltanet_rule_bytes(hdv, hv, hk, (0, kd, 2 * kd)),
                ann::deltanet_rule_rb_bytes(hdv, hv, hk, (0, kd, 2 * kd)),
            ),
            (
                "idx_key_append",
                mnn::idx_key_append_bytes(idxd),
                ann::idx_key_append_bytes(idxd),
            ),
            (
                "idx_pool_build",
                mnn::idx_pool_build_bytes(idxd, kpool, eps, rope_dims, theta),
                ann::idx_pool_build_bytes(idxd, kpool, eps, rope_dims, theta),
            ),
            (
                "idx_q_prepare",
                mnn::idx_q_prepare_bytes(nqh, idxd, eps, rope_dims, theta),
                ann::idx_q_prepare_bytes(nqh, idxd, eps, rope_dims, theta),
            ),
            (
                "idx_score",
                mnn::idx_score_bytes(nqh, idxd, kpool),
                ann::idx_score_bytes(nqh, idxd, kpool),
            ),
            (
                "idx_topk_serial",
                mnn::idx_topk_serial_bytes(nh, nb, top_pools, kpool),
                ann::idx_topk_serial_bytes(nh, nb, top_pools, kpool),
            ),
            (
                "idx_pair_scan",
                mnn::idx_pair_scan_bytes(nh, nb, top_pools, kpool),
                ann::idx_pair_scan_bytes(nh, nb, top_pools, kpool),
            ),
            (
                "idx_pair_fold",
                mnn::idx_pair_fold_bytes(nh, nb, top_pools, kpool),
                ann::idx_pair_fold_bytes(nh, nb, top_pools, kpool),
            ),
            (
                "idx_pair_sentinel",
                mnn::idx_pair_sentinel_bytes(64),
                ann::idx_pair_sentinel_bytes(64),
            ),
        ];
        for (name, f, a) in rows {
            let same = f == a;
            println!(
                "{:4} {name} fork={} nous={}",
                if same { "same" } else { "DIFF" },
                f.len(),
                a.len()
            );
            all += 1;
            ok += same as usize;
        }
        for (name, same) in [
            (
                "idx_score_groups",
                mnn::idx_score_groups(nb) == ann::idx_score_groups(nb),
            ),
            (
                "IDX_SPLIT_MIN_POOLS",
                mnn::IDX_SPLIT_MIN_POOLS == ann::IDX_SPLIT_MIN_POOLS,
            ),
            (
                "deltanet_rule_row_blocks",
                mnn::deltanet_rule_row_blocks(hdv) == ann::deltanet_rule_row_blocks(hdv),
            ),
            (
                "deltanet_rule_lpr",
                mnn::deltanet_rule_lpr(hdv) == ann::deltanet_rule_lpr(hdv),
            ),
        ] {
            println!("{:4} {name}", if same { "same" } else { "DIFF" });
            all += 1;
            ok += same as usize;
        }
    } else {
        println!("(set APEIRON_FORK_FORMS=1 for the ported-form rows)");
    }
    println!("== {ok} of {all} builders byte-identical (fork vs nous)");
}
