//! The chunk step's tests (Orca item 578; feature `gpu`, a Vulkan device, and the fixture directory
//! in `PEREGRINE_GGUF_FIXTURES` — the same variable the chain's other device tests read).

use super::*;
use sm::load_model_qwen4exp_gguf;

fn fixture() -> Option<String> {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES").ok()?;
    Some(
        std::path::PathBuf::from(dir)
            .join("tiny-qwen4-00001-of-00002.gguf")
            .to_string_lossy()
            .into_owned(),
    )
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// One fresh chain: the prompt prefilled (`chunk == 0`: the per-token step; else chunks of that
/// width through `step_qwen4_chunk`), then 16 greedy decode steps. Returns the prompt's boundary
/// logits and the 16 ids.
fn run(g: &mut GpuDecode, m: &Model, prompt: &[usize], chunk: usize) -> (Vec<f32>, Vec<usize>) {
    // one device per TEST: the carry cleared the way a new session clears it (too many Vulkan
    // devices in one process and the driver refuses the next `vkCreateDevice` with -3)
    g.reset_recurrent();
    let mut host = Qwen4Host::new(&m.cfg);
    let boundary: Vec<f32> = if chunk == 0 {
        let mut l = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            l = g
                .step_qwen4(m, &mut host, t, i + 1 == prompt.len())
                .to_vec();
        }
        l
    } else {
        let n = prompt.len().div_ceil(chunk);
        let mut l = Vec::new();
        for (i, sub) in prompt.chunks(chunk).enumerate() {
            l = g.step_qwen4_chunk(m, &mut host, sub, i + 1 == n).to_vec();
        }
        l
    };
    let mut out = vec![argmax(&boundary)];
    while out.len() < 16 {
        let l = g.step_qwen4(m, &mut host, *out.last().expect("one"), true);
        out.push(argmax(l));
    }
    (boundary, out)
}

/// **THE EQUALITY PIN** (Orca item 578, pre-registered): 16 greedy tokens after a chunked device
/// prefill equal those after the sequential device prefill, on every chunk width `1..=CHUNK_MAX`
/// tried; the boundary logits agree within the chain's own device-test bound (5 % of the row
/// scale — the batched GEMM's int32 accumulation against the split-K fold's f32 one is the whole
/// distance). Skips without a Vulkan device or the fixture directory.
#[test]
fn chunked_device_prefill_pins_the_sequential_greedy_tokens() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..96).map(|i| (i * 11 + 5) % vocab).collect();
    let (seq_logits, seq) = run(&mut g, &m, &prompt, 0);
    // the CPU reference's boundary logits over the same prompt (teacher-forced): the yardstick
    // both device forms are graded against (the chain's own 5 %-of-scale bound)
    let mut reft = sm::Qwen4State::new(&m.cfg);
    let mut cpu_logits = Vec::new();
    for &t in &prompt {
        cpu_logits = sm::cpu_step_qwen4exp(&m, &mut reft, t);
    }
    let scale = cpu_logits.iter().fold(0f64, |a, &v| a.max(v.abs()));
    eprintln!("[chunk-pin] fixture: vocab {} (scale {scale:.3e}); sequential device vs CPU: max |dev-cpu| {:.3e}", m.cfg.vocab, seq_logits.iter().zip(&cpu_logits).map(|(&d, &c)| (f64::from(d) - c).abs()).fold(0f64, f64::max));
    let mut checked = 0usize;
    for chunk in [1usize, 7, 16, 33, 64] {
        let (l, out) = run(&mut g, &m, &prompt, chunk);
        let worst = l
            .iter()
            .zip(&seq_logits)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0f64, f64::max);
        let worst_cpu = l
            .iter()
            .zip(&cpu_logits)
            .map(|(&a, &c)| (f64::from(a) - c).abs())
            .fold(0f64, f64::max);
        let first_div = out.iter().zip(&seq).position(|(a, b)| a != b);
        eprintln!(
            "[chunk-pin] C={chunk}: ids {} (first divergence at {:?}); boundary logits max |chunked-sequential| {worst:.3e}, |chunked-cpu| {worst_cpu:.3e} of scale {scale:.3e}",
            if first_div.is_none() { "equal" } else { "DIFFER" },
            first_div
        );
        assert!(
            worst_cpu <= 0.05 * scale,
            "chunk {chunk}: boundary logits {worst_cpu:.3e} exceed 5 % of the CPU row scale {scale:.3e}"
        );
        assert_eq!(
            first_div, None,
            "chunk {chunk}: the 16 greedy ids after a chunked device prefill differ from the sequential ones at {:?}: {out:?} vs {seq:?}",
            first_div
        );
        checked += 1;
    }
    eprintln!("[chunk-pin] {checked} widths pinned against the sequential prefill");
}

/// The dial answers `auto` for the DEVICE chain by itself (the PR 92 review's finding): the rule
/// runs over the device chain's resident row and working set, and the resolved width is what
/// `Engine::prefill`'s chunked block uses. Skips without a Vulkan device or the fixture directory.
#[test]
fn the_dial_sizes_auto_for_the_device_chain() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let _g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    sm::chunk_auto::set_chunked_prefill_auto(true);
    let c = sm::chunk_auto::resolve_chunked_prefill_device(&m);
    assert!(
        (1..=sm::CHUNK_MAX).contains(&c),
        "auto resolved to {c} outside 1..=CHUNK_MAX"
    );
    let a = sm::chunk_auto::auto_chunk_now_device(&m);
    eprintln!("[auto-chunk] (device chain, test) {a}");
    assert_eq!(c, a.chunk, "the dial's width is the rule's width");
    // a number is a number
    sm::set_chunked_prefill(8);
    assert_eq!(sm::chunk_auto::resolve_chunked_prefill_device(&m), 8);
    sm::set_chunked_prefill(0);
    assert_eq!(sm::chunk_auto::resolve_chunked_prefill_device(&m), 0);
}

/// One token through both paths with the per-stage debug lines on: the per-token step's
/// `[gpudbg]` and the chunk's `[chunkdbg]` are diffed by eye in the log (the first layer whose
/// lines disagree names the segment). Skips without a Vulkan device or the fixture directory.
#[test]
fn one_token_chunk_vs_sequential_per_layer() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    std::env::set_var("SERVEFOLD_GPU_DEBUG", "1");
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..3).map(|i| (i * 11 + 5) % vocab).collect();
    eprintln!("== sequential (per-token) ==");
    let (_, a) = run(&mut g, &m, &prompt, 0);
    eprintln!("== chunked (C = 1) ==");
    let (_, b) = run(&mut g, &m, &prompt, 1);
    std::env::remove_var("SERVEFOLD_GPU_DEBUG");
    eprintln!("[chunk-dbg] sequential ids {a:?}; chunked ids {b:?}");
}

/// PARTIAL chunks: a prompt whose last chunk is narrower than every tile (78 = 64 + 14; 142 =
/// 128 + 14) pins too. The first real-checkpoint pass died at exactly such a chunk: the buffers
/// were padded to the delta-net tile (14 rows) and the gate/up GEMM wrote its own 16-row padding
/// two rows past them. Skips without a Vulkan device or the fixture directory.
#[test]
fn partial_chunks_pin_the_sequential_greedy_tokens() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    for n in [78usize, 142] {
        let prompt: Vec<usize> = (0..n).map(|i| (i * 11 + 5) % vocab).collect();
        let (_, seq) = run(&mut g, &m, &prompt, 0);
        for chunk in [64usize, 32, 16] {
            let (_, out) = run(&mut g, &m, &prompt, chunk);
            assert_eq!(
                out, seq,
                "n {n}, chunk {chunk}: the 16 greedy ids after a chunked device prefill with a partial last chunk differ"
            );
        }
        eprintln!("[chunk-pin] partial chunks: n {n} pinned at 64, 32 and 16");
    }
}

/// EVERY width `2..=40` on one 40-token prompt, each printed before it runs: the width that
/// crashes is the last line printed. Skips without a Vulkan device or the fixture directory.
#[test]
fn every_width_pins_the_sequential_greedy_tokens() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..40).map(|i| (i * 11 + 5) % vocab).collect();
    let (_, seq) = run(&mut g, &m, &prompt, 0);
    for chunk in 2..=40usize {
        eprintln!("[chunk-pin] width {chunk}: running");
        let (_, out) = run(&mut g, &m, &prompt, chunk);
        assert_eq!(out, seq, "width {chunk}: the 16 greedy ids differ");
    }
    eprintln!("[chunk-pin] every width 2..=40 pinned");
}

/// A SECOND graph width in one context (10 tokens at width 6: a 6-row chunk then a 4-row one):
/// the case the width walk died on. Skips without a Vulkan device or the fixture directory.
#[test]
fn a_second_width_in_one_context() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..10).map(|i| (i * 11 + 5) % vocab).collect();
    let (_, seq) = run(&mut g, &m, &prompt, 0);
    let (_, out) = run(&mut g, &m, &prompt, 6);
    eprintln!("[chunk-pin] 6 then 4: sequential {seq:?}; chunked {out:?}");
}

/// The crash localiser: 40 tokens at width 6 (six 6-row chunks, then a 4-row chunk — a second
/// graph width in one context after a history), no assertion on the ids. Skips without a Vulkan
/// device or the fixture directory.
#[test]
fn forty_tokens_at_six() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..40).map(|i| (i * 11 + 5) % vocab).collect();
    let (l, out) = run(&mut g, &m, &prompt, 6);
    eprintln!(
        "[chunk-pin] 40 at 6: chunked {out:?}; boundary scale {:.3e}",
        l.iter().fold(0f32, |a, &x| a.max(x.abs()))
    );
}
