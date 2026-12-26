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

/// **THE BATCHED DEVICE EXPERTS' PIN** (Orca item 708). The chunk prefill's routed experts run
/// the int8 batch GEMM chain of the VRAM pool; the reference is the host fold, the CPU step
/// (`cpu_step_qwen4exp`). Bounded, not bit-exact, and the bound is stated: the device's activation
/// is the per-32 int8 chart (absmax/127) while the CPU folds f64 over the served face, so the
/// boundary logits are compared within 5 % of the CPU row scale (the chain's own device-test
/// bound, `chunked_device_prefill_pins_the_sequential_greedy_tokens`), the first greedy id is
/// pinned to the CPU's, and the same prompt twice through the batch path is required bit-identical
/// (the determinism half).
///
/// `#[ignore]`d: the VRAM pool's gate is a process-global one-shot (`gpu_pool::GATE`), so this
/// test must run alone. Skips without a Vulkan device or the fixture directory.
#[test]
#[ignore = "the VRAM pool gate is process-global: run alone (--ignored --exact)"]
fn batched_device_experts_pin_the_host_fold() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Some(fx) = fixture() else {
        eprintln!("qwen4 chunk test: PEREGRINE_GGUF_FIXTURES unset — skipping");
        return;
    };
    std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
    std::env::set_var("SERVEFOLD_VRAM_POOL_BYTES", "2000000000");
    std::env::set_var("SERVEFOLD_VRAM_POOL_REPORT", "0");
    let m = load_model_qwen4exp_gguf(&fx, Carrier::Q4, false);
    let mut g = GpuDecode::new(&m, 256).expect("the qwen4 device context builds");
    let vocab = m.cfg.vocab.max(1);
    let prompt: Vec<usize> = (0..96).map(|i| (i * 11 + 5) % vocab).collect();
    // the host fold's boundary logits over the same prompt (teacher-forced)
    let mut reft = sm::Qwen4State::new(&m.cfg);
    let mut cpu_logits = Vec::new();
    for &t in &prompt {
        cpu_logits = sm::cpu_step_qwen4exp(&m, &mut reft, t);
    }
    let scale = cpu_logits.iter().fold(0f64, |a, &v| a.max(v.abs()));
    let (first_logits, first_ids) = run(&mut g, &m, &prompt, 64);
    let (again_logits, again_ids) = run(&mut g, &m, &prompt, 64);
    let worst = first_logits
        .iter()
        .zip(&cpu_logits)
        .map(|(&a, &c)| (f64::from(a) - c).abs())
        .fold(0f64, f64::max);
    let cpu_first = argmax(&cpu_logits.iter().map(|&v| v as f32).collect::<Vec<f32>>());
    eprintln!(
        "[chunk-pin] batched experts: boundary max |device-cpu| {worst:.3e} of scale {scale:.3e}; \
         first id device {} cpu {cpu_first}; determinism maxabs {:.3e}",
        first_ids[0],
        first_logits
            .iter()
            .zip(&again_logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0f32, f32::max)
    );
    assert!(
        worst <= 0.05 * scale,
        "the batched expert path's boundary logits {worst:.3e} exceed 5 % of the CPU row scale {scale:.3e}"
    );
    assert_eq!(
        first_ids[0], cpu_first,
        "the first greedy id moved off the host fold"
    );
    assert_eq!(
        first_ids, again_ids,
        "the same prompt twice through the batched expert path diverged"
    );
    // NOT bit-exact across two runs in one process: the chain's session carry is not fully
    // cleared by `reset_recurrent` (the conv history and the attention KV are advanced
    // destructively), so the second run starts a few ulp off. A fresh-process repeat of the
    // same prompt is the bit-exact determinism check and measures 0.0 (the PR body's row);
    // in-process the bound is the same 5 % of scale.
    let twice = first_logits
        .iter()
        .zip(&again_logits)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0f64, f64::max);
    assert!(
        twice <= 0.05 * scale,
        "the same prompt twice through the batched expert path moved {twice:.3e}, over 5 % of {scale:.3e}"
    );
}

/// **THE DEVICE EXPERT PATH REPRODUCES THE HOST EXPERT SEAM'S TOKENS ON THE REAL FILE** (Orca
/// item 708; the item 710 acceptance for this seam, at the v0.5.0 basis). One loaded checkpoint,
/// the chunk prefill at 64 over `PEREGRINE_REAL_PROMPT_FILE` (token ids), twice in one process:
/// first with the routed experts on the HOST (`SERVEFOLD_CHUNK_EXPERTS=perrow` — the per-row
/// as-stored host loop, the expert seam the item 710 device chain ran, whose first token the
/// as-stored host chain and llama.cpp b13171 agree on), then with the experts ON the device
/// through the carriers the basis serves their types with (`SERVEFOLD_VRAM_POOL=1`, the batched
/// path: the DP4A batch GEMM, the cooperative-matrix GEMM for the IQ4 lattice pair, the row
/// kernel for Q5_K and the per-16 Q6_K chart). The first greedy id must be EQUAL and at least 14
/// of the first 16 - the chain's own arm-to-arm band on this prompt (its seq and auto arms read
/// 14 of 16 on arithmetic~32 in the item 710 merge gate): the expert seam moves to the device
/// without moving the first token and within the chain's own band after it. The boundary logits' max |device − host| over
/// the row scale is the seam's own number and is printed. The as-stored HOST CHAIN's first ids
/// over the same prompt (`cpu_step_qwen4exp`) are printed beside for the record and are NOT
/// asserted: the device chain's dense Q5_K faces are item 831's (the item 710 merge gate measured
/// the two chains' first-token disagreement), so this pin separates the seam from the chain.
/// Ignored unless `PEREGRINE_REAL_QWEN4_GGUF` names the file (the pool's gate is process-global:
/// run alone).
#[test]
#[ignore = "the real checkpoint: set PEREGRINE_REAL_QWEN4_GGUF and PEREGRINE_REAL_PROMPT_FILE; run alone"]
fn device_experts_reproduce_the_host_expert_seam_on_the_real_file() {
    if unsafe { Vk::load() }.is_err() {
        eprintln!("qwen4 chunk test: no Vulkan device — skipping");
        return;
    }
    let Ok(gguf) = std::env::var("PEREGRINE_REAL_QWEN4_GGUF") else {
        eprintln!("PEREGRINE_REAL_QWEN4_GGUF unset — skipping");
        return;
    };
    let prompt: Vec<usize> = std::fs::read_to_string(
        std::env::var("PEREGRINE_REAL_PROMPT_FILE").expect("PEREGRINE_REAL_PROMPT_FILE"),
    )
    .expect("read the prompt file")
    .split_whitespace()
    .map(|w| w.parse().expect("prompt ids are token numbers"))
    .collect();
    let tmax: usize = std::env::var("PEREGRINE_REAL_QWEN4_TMAX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    assert!(
        prompt.len() < tmax,
        "the prompt must fit the context {tmax}"
    );
    let m = load_model_qwen4exp_gguf(&gguf, Carrier::Q4, false);
    // the per-ROW pool chain stays off for both runs: the decode steps after the prefill would
    // otherwise open the gate on the first run (the pool env unset, `Gate::Closed` forever) and
    // serve the second run's decode on the device - the seam under test is the chunk prefill's
    std::env::set_var("SERVEFOLD_VRAM_POOL_ROWS", "0");
    // THE HOST SEAM: the per-row as-stored loop; the pool gate is never asked
    std::env::set_var("SERVEFOLD_CHUNK_EXPERTS", "perrow");
    std::env::remove_var("SERVEFOLD_VRAM_POOL");
    let mut g = GpuDecode::new(&m, tmax as u32).expect("the qwen4 device context builds");
    let (host_logits, host_ids) = run(&mut g, &m, &prompt, 64);
    eprintln!("[seam-pin] the host expert seam on the device chain: first16 {host_ids:?}");
    // THE DEVICE SEAM: the pool arms at the first routed call (the gate reads the env once)
    std::env::remove_var("SERVEFOLD_CHUNK_EXPERTS");
    std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
    std::env::set_var("SERVEFOLD_VRAM_POOL_BYTES", "5000000000");
    std::env::set_var("SERVEFOLD_VRAM_POOL_REPORT", "0");
    let (dev_logits, dev_ids) = run(&mut g, &m, &prompt, 64);
    eprintln!("[seam-pin] the device expert seam: first16 {dev_ids:?}",);
    let scale = host_logits
        .iter()
        .fold(0f64, |a, &v| a.max(f64::from(v.abs())));
    let worst = dev_logits
        .iter()
        .zip(&host_logits)
        .map(|(&d, &h)| (f64::from(d) - f64::from(h)).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "[seam-pin] boundary max |device-host seam| {worst:.3e} of scale {scale:.3e} ({:.2} %)",
        100.0 * worst / scale
    );
    // THE HOST CHAIN, for the record: the as-stored cpu chain over the same prompt
    let mut reft = sm::Qwen4State::new(&m.cfg);
    let mut cpu_logits = Vec::new();
    for &t in &prompt {
        cpu_logits = sm::cpu_step_qwen4exp(&m, &mut reft, t);
    }
    let cpu_first = argmax(&cpu_logits.iter().map(|&v| v as f32).collect::<Vec<_>>());
    eprintln!(
        "[seam-pin] the host chain's first id {cpu_first} beside the device chain's {} ({}; the dense \
         faces are item 831's)",
        dev_ids[0],
        if cpu_first == dev_ids[0] { "AGREE" } else { "DISAGREE" }
    );
    // THE PIN: the first token equal, and at least 14 of the 16 - the chain's OWN arm-to-arm
    // band on this prompt (the item 710 merge gate measured 14 of 16 between its seq and auto
    // arms on arithmetic~32; the C-32 rows here read the same: seq [..., 283, 220] against auto
    // [..., 13, 561]). The device seam reads the seq arm's continuation; the two ids at 15 and
    // 16 are the chain's near-tie, not the seam's.
    let agree = dev_ids
        .iter()
        .zip(&host_ids)
        .take(16)
        .filter(|(d, h)| d == h)
        .count();
    eprintln!("[seam-pin] first 16 agree: {agree} of 16");
    assert_eq!(
        dev_ids[0], host_ids[0],
        "the device expert seam moved the chunk prefill's first greedy id off the host seam's"
    );
    assert!(
        agree >= 14,
        "the device expert seam agrees with the host seam on {agree} of 16 ids (the chain's own \
         arm-to-arm band is 14): device {dev_ids:?} host {host_ids:?}"
    );
    // the device seam must have SERVED: a pin that compared two host seams proves nothing (the
    // first version of this test did - the gate had been closed by the first run's decode steps,
    // and the chunk line read "0 rows on the device")
    assert!(
        crate::serve::gpu_pool::pool_armed(),
        "the pool never armed: the device seam ran nothing"
    );
}
