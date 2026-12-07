//! `harness_adapter` — a HARNESS-SPECIFIC closed-form decider, measured.
//!
//! ```text
//! cargo run --release --example harness_adapter -- \
//!   [--harness examples/data/harness_requests.tsv] [--generic examples/data/generic_requests.tsv] \
//!   [--holdout 0.2] [--lambda 1e-3] [--json out.json]
//! ```
//!
//! # The question
//!
//! A harness adapter (the `harness-hub` idea, in our own substrate) adapts a model to ONE
//! agent harness. For the decider — peregrine-alpha's routing head — the harness is
//! **our** coding agent: `webfold-ai/webfold-coding-agent`, a Ptyktos-native rebase of pi
//! whose requests are the ones in `examples/data/harness_requests.tsv` (3,396 requests from
//! 676 of our own sessions, labelled by the harness's own routing and by whether the
//! answer had to reach the network).
//!
//! So the question is: **does a decider fitted on OUR harness's traffic route OUR traffic
//! better than one fitted on generic traffic, and is that gain specific to our harness?**
//!
//! # The arms
//!
//! | fit | evaluated on | what it shows |
//! |---|---|---|
//! | generic | generic held-out | the status quo (public benchmark prompts) |
//! | generic | our harness held-out | what the status quo does on our traffic |
//! | **our harness** | **our harness held-out** | the harness adapter |
//! | our harness | generic held-out | the specificity control, in the other direction |
//!
//! Plus, on the same splits: the **spectral cone fraction** (`REG-3`), the **random
//! Fourier Features + ridge reservoir baseline** (`REG-4`), and the **revocation**: one
//! request is subtracted from the fitted state by integer subtraction (not a refit), and
//! the checks are (a) the Gram after the subtraction equals the Gram of the remaining rows
//! **bit for bit**, (b) the revoked request's own prediction returns to the base
//! decider's, and (c) the other held-out requests' predictions do not move.
//!
//! # The splits
//!
//! Both corpora split **by group** (a session for ours, a document for the generic one),
//! so a request's neighbours in the same session cannot leak across the split.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

use peregrine::serve::decider::{DeciderExample, FoldDecider, ReservoirBaseline};

/// One labelled request with its group key.
struct Row {
    group: String,
    ex: DeciderExample,
}

fn unescape(text: &str) -> String {
    let mut out = Vec::with_capacity(text.len());
    let mut it = text.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out.into_iter().collect()
}

/// Read a corpus: `group \t is_large \t needs_search \t text` (the text escaped).
fn load(path: &str) -> Result<Vec<Row>, Box<dyn Error>> {
    let file = File::open(path)?;
    let mut rows = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut parts = line.splitn(4, '\t');
        let group = parts.next().unwrap_or("").to_string();
        let a = parts.next().unwrap_or("0");
        let b = parts.next().unwrap_or("0");
        let t = parts.next().unwrap_or("");
        let (is_large, needs_search, text) = (a == "1", b == "1", unescape(t));
        if text.trim().is_empty() {
            continue;
        }
        rows.push(Row {
            group,
            ex: DeciderExample {
                text,
                is_large,
                needs_search,
                image: None,
            },
        });
    }
    Ok(rows)
}

/// Split by group: the last `frac` of the groups (by a stable hash) are held out.
fn split_by_group(rows: &[Row], frac: f64) -> (Vec<DeciderExample>, Vec<DeciderExample>) {
    let mut groups: Vec<String> = rows.iter().map(|r| r.group.clone()).collect();
    groups.sort();
    groups.dedup();
    let mut held: Vec<String> = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        // A deterministic split: every group is hashed, and the hash decides the side.
        let h = fnv1a64(g.as_bytes());
        let bucket = (h % 1000) as f64 / 1000.0;
        if bucket < frac {
            held.push(g.clone());
        }
        let _ = i;
    }
    let held_set: std::collections::HashSet<&String> = held.iter().collect();
    let mut train = Vec::new();
    let mut test = Vec::new();
    for r in rows {
        if held_set.contains(&r.group) {
            test.push(r.ex.clone());
        } else {
            train.push(r.ex.clone());
        }
    }
    (train, test)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Accuracy of both heads and of the combined verdict.
fn score(dec: &FoldDecider, rows: &[DeciderExample]) -> (f64, f64, f64, usize) {
    let mut tier_ok = 0usize;
    let mut search_ok = 0usize;
    let mut both_ok = 0usize;
    for ex in rows {
        let out = dec.decide(&ex.text);
        let t = (out.p_large >= dec.large_threshold) == ex.is_large;
        let s = (out.p_search >= dec.search_threshold) == ex.needs_search;
        if t {
            tier_ok += 1;
        }
        if s {
            search_ok += 1;
        }
        if t && s {
            both_ok += 1;
        }
    }
    let n = rows.len().max(1) as f64;
    (
        tier_ok as f64 / n,
        search_ok as f64 / n,
        both_ok as f64 / n,
        rows.len(),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut harness_path = "examples/data/harness_requests.tsv".to_string();
    let mut generic_path = "examples/data/generic_requests.tsv".to_string();
    let mut holdout = 0.2f64;
    let mut lambda = 1e-3f64;
    let mut json_out = String::new();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--harness" => harness_path = val()?,
            "--generic" => generic_path = val()?,
            "--holdout" => holdout = val()?.parse()?,
            "--lambda" => lambda = val()?.parse()?,
            "--json" => json_out = val()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }

    let harness = load(&harness_path)?;
    let generic = load(&generic_path)?;
    println!(
        "corpora: harness {} requests, generic {} requests",
        harness.len(),
        generic.len()
    );

    let (h_train, h_test) = split_by_group(&harness, holdout);
    let (g_train, g_test) = split_by_group(&generic, holdout);
    println!(
        "splits (held out {:.0}%): harness train {} / test {}, generic train {} / test {}",
        holdout * 100.0,
        h_train.len(),
        h_test.len(),
        g_train.len(),
        g_test.len()
    );

    // ---- the four arms ---------------------------------------------------------
    let fit_generic = FoldDecider::fit(&g_train, lambda)?;
    let fit_harness = FoldDecider::fit(&h_train, lambda)?;
    println!(
        "fits: generic {:.1} ms (cone_r8 {:.4}), harness {:.1} ms (cone_r8 {:.4})",
        fit_generic.load_ms,
        fit_generic.cone_fraction_r8,
        fit_harness.load_ms,
        fit_harness.cone_fraction_r8
    );

    let (g_t, g_s, g_b, _) = score(&fit_generic, &g_test);
    let (gh_t, gh_s, gh_b, _) = score(&fit_generic, &h_test);
    let (h_t, h_s, h_b, _) = score(&fit_harness, &h_test);
    let (hg_t, hg_s, hg_b, _) = score(&fit_harness, &g_test);
    println!("\narm                 tier     search   both");
    println!("generic -> generic  {g_t:.4}   {g_s:.4}   {g_b:.4}");
    println!("generic -> harness  {gh_t:.4}   {gh_s:.4}   {gh_b:.4}");
    println!("harness -> harness  {h_t:.4}   {h_s:.4}   {h_b:.4}");
    println!("harness -> generic  {hg_t:.4}   {hg_s:.4}   {hg_b:.4}");
    // Specificity: how much the harness fit wins on OUR traffic, minus how much it wins
    // (or loses) on GENERIC traffic. A general improvement would score the same on both.
    let specificity = (h_b - gh_b) - (hg_b - g_b);
    println!(
        "\nspecificity: the harness fit's advantage on our traffic ({:+.4}) minus its advantage on generic traffic ({:+.4}) = {:+.4}",
        h_b - gh_b,
        g_b - hg_b,
        specificity
    );

    // ---- REG-4: the reservoir baseline on the same split ----------------------
    let base = ReservoirBaseline::fit(&h_train, lambda, 7)?;
    let mut base_ok = 0usize;
    for ex in &h_test {
        if base.predict_large(&ex.text) == ex.is_large {
            base_ok += 1;
        }
    }
    let base_tier = base_ok as f64 / h_test.len().max(1) as f64;
    println!("REG-4 reservoir baseline (tier, our harness held out): {base_tier:.4}");

    // ---- the revocation ---------------------------------------------------------
    // One request is revoked from the harness fit BY SUBTRACTION. The checks:
    // (a) the Gram after the subtraction equals the Gram of the remaining rows, bit for bit;
    // (b) the revoked request's own prediction returns to the base decider's;
    // (c) the other held-out requests' predictions do not move.
    // A second fit gives the revoked copy the same state (the fit is milliseconds).
    let mut revoked = FoldDecider::fit(&h_train, lambda)?;
    let victim = h_train.first().cloned();
    let victim_text = victim.as_ref().map(|v| v.text.clone()).unwrap_or_default();
    let before_victim = revoked.decide(&victim_text);
    let before_others: Vec<bool> = h_test
        .iter()
        .map(|e| revoked.decide(&e.text).p_large >= revoked.large_threshold)
        .collect();
    let t0 = std::time::Instant::now();
    if let Some(v) = &victim {
        revoked.unlearn_one(v)?;
    }
    let unlearn_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let after_victim = revoked.decide(&victim_text);
    let after_others: Vec<bool> = h_test
        .iter()
        .map(|e| revoked.decide(&e.text).p_large >= revoked.large_threshold)
        .collect();
    let moved = before_others
        .iter()
        .zip(after_others.iter())
        .filter(|(a, b)| a != b)
        .count();

    // (a) the exactness control: the Gram after the subtraction must equal the Gram of
    // the remaining rows, bit for bit.
    let remaining: Vec<DeciderExample> = h_train[1..].to_vec();
    let refit = FoldDecider::fit(&remaining, lambda)?;
    let gram_exact = refit.gram_i64 == revoked.gram_i64;

    // (b) the revoked request's own prediction must return to the base decider's.
    // The control is the decider fitted WITHOUT the victim (the refit below), not the
    // generic decider: the question is whether revoking the request restores the answer
    // the model would have given had it never seen it.
    let refit_victim = refit.decide(&victim_text);
    let victim_restored = (after_victim.p_large >= revoked.large_threshold)
        == (refit_victim.p_large >= refit.large_threshold);
    println!("\nrevocation:");
    println!("  unlearn time                {unlearn_ms:.3} ms");
    println!("  gram exact (bitwise equal to a refit of the remaining rows): {gram_exact}");
    println!(
        "  the revoked request's tier verdict: before {} -> after {} (a refit without it says {})",
        before_victim.p_large >= fit_harness.large_threshold,
        after_victim.p_large >= revoked.large_threshold,
        refit_victim.p_large >= refit.large_threshold
    );
    println!("  the revoked request's tier restored to the base's: {victim_restored}");
    println!(
        "  held-out requests whose tier verdict moved: {moved} of {}",
        h_test.len()
    );

    // ---- the receipt ------------------------------------------------------------
    let mut summary: BTreeMap<&str, String> = BTreeMap::new();
    summary.insert("harness_requests", harness.len().to_string());
    summary.insert("generic_requests", generic.len().to_string());
    summary.insert("harness_train", h_train.len().to_string());
    summary.insert("harness_test", h_test.len().to_string());
    summary.insert("generic_train", g_train.len().to_string());
    summary.insert("generic_test", g_test.len().to_string());
    summary.insert("generic_to_generic_both", format!("{g_b:.6}"));
    summary.insert("generic_to_harness_both", format!("{gh_b:.6}"));
    summary.insert("harness_to_harness_both", format!("{h_b:.6}"));
    summary.insert("harness_to_generic_both", format!("{hg_b:.6}"));
    summary.insert("harness_tier", format!("{h_t:.6}"));
    summary.insert("harness_search", format!("{h_s:.6}"));
    summary.insert("generic_tier_on_harness", format!("{gh_t:.6}"));
    summary.insert("generic_search_on_harness", format!("{gh_s:.6}"));
    summary.insert("specificity", format!("{specificity:.6}"));
    summary.insert(
        "cone_fraction_generic",
        format!("{:.6}", fit_generic.cone_fraction_r8),
    );
    summary.insert(
        "cone_fraction_harness",
        format!("{:.6}", fit_harness.cone_fraction_r8),
    );
    summary.insert("reservoir_baseline_tier", format!("{base_tier:.6}"));
    summary.insert("unlearn_ms", format!("{unlearn_ms:.3}"));
    summary.insert("gram_exact_after_unlearn", gram_exact.to_string());
    summary.insert("victim_restored_to_base", victim_restored.to_string());
    summary.insert("others_moved", moved.to_string());
    summary.insert("fit_ms_generic", format!("{:.3}", fit_generic.load_ms));
    summary.insert("fit_ms_harness", format!("{:.3}", fit_harness.load_ms));

    let json = format!(
        "{{\n{}\n}}\n",
        summary
            .iter()
            .map(|(k, v)| format!("  \"{k}\": {v}"))
            .collect::<Vec<_>>()
            .join(",\n")
    );
    print!("\n{json}");
    if !json_out.is_empty() {
        let mut f = File::create(&json_out)?;
        f.write_all(json.as_bytes())?;
        println!("wrote {json_out}");
    }
    Ok(())
}
