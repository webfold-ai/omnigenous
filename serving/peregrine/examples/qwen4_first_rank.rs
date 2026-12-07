//! First-token rank check for the real Qwen4 pair: load through the engine, prefill the prompt,
//! read the boundary logits, and report where ` Paris` (or any probe piece) ranks against what
//! the model actually scored — the one-level dig the generation brief asks for when the sampled
//! text is not readable English. Greedy argmax over this slice IS the run's first token.
//!
//! ```sh
//! cargo run --release -p peregrine --example qwen4_first_rank -- <file1.gguf> [prompt] [probe-piece]
//! ```

use peregrine::serve::{gguf::tokenizer_for, Engine, GenParams, Precision};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .cloned()
        .expect("usage: qwen4_first_rank <file1.gguf> [prompt] [probe] [precision]");
    let prompt_text = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "The capital of France is".into());
    let probe = args.get(2).cloned().unwrap_or_else(|| " Paris".into());
    let prec = args
        .get(3)
        .and_then(|s| Precision::parse(s))
        .unwrap_or(Precision::Q4);

    let t0 = std::time::Instant::now();
    let engine = Engine::load(&dir, prec, 0);
    eprintln!("[load] {} in {:.1} s", dir, t0.elapsed().as_secs_f64());
    let tk = tokenizer_for(&dir);
    let prompt = tk.encode(&prompt_text);
    eprintln!(
        "[prompt] {prompt:?} pieces {:?}",
        prompt.iter().map(|&i| tk.decode(&[i])).collect::<Vec<_>>()
    );

    // prefill only: max_tokens 0 folds the prompt and stops at the boundary read
    let p = GenParams {
        max_tokens: 0,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    let mut sess = engine.new_session(&p);
    engine.session_generate_stream(&mut sess, &prompt, &p, |_| true);
    let logits = sess.last_logits().to_vec();
    assert_eq!(
        logits.len(),
        engine.config().vocab,
        "boundary logits cover the vocab"
    );

    let (best, bi) = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, &l)| (l, i))
        .unwrap();
    let probe_ids = tk.encode(&probe);
    let pid = probe_ids[0];
    let rank = 1 + logits.iter().filter(|&&l| l > logits[pid]).count();
    println!(
        "[rank] argmax: id {bi} logit {best:.4} piece {:?}",
        tk.decode(&[bi])
    );
    println!(
        "[rank] probe {probe:?}: id {pid} logit {:.4} RANK {rank} of {} (greedy rank 1 == the run's first token)",
        logits[pid],
        logits.len()
    );
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    println!("[rank] top 10:");
    for &i in idx.iter().take(10) {
        println!(
            "  {:>4} {:>8} {:>9.4} {:?}",
            i,
            "",
            logits[i],
            tk.decode(&[i])
        );
    }

    // the greedy continuation off the SAME boundary — splits a session-decode fault from a
    // sampler/params fault in examples/generate
    let cont: Vec<String> = {
        let p2 = GenParams {
            max_tokens: 24,
            ..p
        };
        let out = engine.session_generate_stream(&mut sess, &prompt, &p2, |_| true);
        out.iter().map(|&i| tk.decode(&[i])).collect::<Vec<_>>()
    };
    println!("[gen] {}", cont.join(""));
    let mut sorted = logits.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    println!(
        "[rank] spread: min {:.4} p25 {:.4} p50 {:.4} p75 {:.4} max {:.4}",
        sorted[0],
        sorted[n / 4],
        sorted[n / 2],
        sorted[3 * n / 4],
        sorted[n - 1]
    );

    // THE CLEAN SHUTDOWN (examples/generate.rs has the full note): the Vulkan contexts live
    // to process end (the never-freed convention; the pinned modelfold has no Drop), and
    // the loader's atexit cleanup has been observed to segfault after a completed run when
    // two or more contexts are live. Everything above is printed; flush and skip the
    // cleanup rather than crash through it.
    {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    // libc's exit_group: no atexit, no loader teardown (std has no `_exit`; see
    // examples/generate.rs).
    unsafe { libc::_exit(0) };
}
