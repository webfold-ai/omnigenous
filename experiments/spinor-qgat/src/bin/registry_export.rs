//! Retrospective export of ALREADY-COMPLETED native receipts to iotaDB's existing stdout adapter.
//! This does not fit/evaluate a model, write a registry, or manufacture original run timestamps.
use serde_json::{json, Number, Value};
use spinor_qgat_experiment::data::{sha256, Result, PUBMED_SHA256};
use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

const SUITE: &str = "native-graph-attention-item120";
const TARGET: &str = "pubmed";
const ADAPTER_REV: &str = "e43484fc8d61b5b208fc1081e2b70c3e4d39ab57";

// The pinned adapter's leading_number does NOT parse scientific notation. Expand the JSON
// number's exact shortest-roundtrip lexeme, without rounding a small metric to zero.
fn decimal(n: &Number) -> String {
    let s = n.to_string();
    let Some((mantissa, exponent)) = s.split_once(['e', 'E']) else {
        return s;
    };
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches('-');
    let digits = mantissa.replace('.', "");
    let point = mantissa.find('.').unwrap_or(mantissa.len()) as i32
        + exponent
            .parse::<i32>()
            .expect("finite serde_json number exponent");
    let magnitude = if point <= 0 {
        format!("0.{}{}", "0".repeat((-point) as usize), digits)
    } else if point as usize >= digits.len() {
        format!("{}{}", digits, "0".repeat(point as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..point as usize],
            &digits[point as usize..]
        )
    };
    format!("{}{magnitude}", if negative { "-" } else { "" })
}

fn numeric_lines(v: &Value, prefix: &str, text: &mut String) {
    match v {
        Value::Number(n) => text.push_str(&format!("{prefix}: {}\n", decimal(n))),
        Value::Object(map) => {
            for (key, value) in map {
                numeric_lines(
                    value,
                    &if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}_{key}")
                    },
                    text,
                );
            }
        }
        _ => {} // Strings/hashes/timestamps are provenance, NEVER numbers inferred from a prefix.
    }
}

fn original_argv(time_v: &str) -> Result<String> {
    let line = time_v
        .lines()
        .find_map(|s| s.trim_start().strip_prefix("Command being timed: \""))
        .ok_or("missing original time-v command")?;
    Ok(line
        .strip_suffix('"')
        .ok_or("unterminated time-v command")?
        .to_string())
}

fn process_metrics(time_v: &str) -> Result<(f64, u64)> {
    let value = |label: &str| {
        time_v
            .lines()
            .find_map(|line| line.trim_start().strip_prefix(label))
    };
    if value("Exit status: ") != Some("0") {
        return Err("original fit did not exit 0".into());
    }
    let elapsed = time_v
        .lines()
        .find(|s| s.contains("Elapsed (wall clock) time"))
        .and_then(|s| s.rsplit_once(": "))
        .map(|(_, v)| v)
        .ok_or("missing process wall time")?;
    let mut seconds = 0.0;
    for component in elapsed.split(':') {
        seconds = seconds * 60.0 + component.parse::<f64>()?;
    }
    let peak = value("Maximum resident set size (kbytes): ")
        .ok_or("missing time-v RSS")?
        .parse::<u64>()?;
    Ok((seconds, peak))
}

fn fingerprint(fields: [&str; 5]) -> String {
    let mut bytes = Vec::new();
    for field in fields {
        bytes.extend_from_slice(field.as_bytes());
        bytes.push(0);
    }
    sha256(&bytes)
}

fn export(receipts: &Path, dataset: &Path, output: &Path) -> Result<()> {
    let dataset = dataset.canonicalize()?;
    let dataset_digest = sha256(&fs::read(&dataset)?);
    if dataset_digest != PUBMED_SHA256 {
        return Err("writer-readable dataset is not the pinned archive".into());
    }
    let timestamps: Value =
        serde_json::from_slice(&fs::read(receipts.join("timestamp-provenance.json"))?)?;
    fs::create_dir_all(output)?;
    let mut planned = Vec::new();
    for trial in 1..=3 {
        let base = receipts.join(format!("trial-{trial}"));
        let source_manifest = fs::read(base.join("source.sha256"))?;
        let source_sha256 = sha256(&source_manifest);
        let hashes = fs::read_to_string(base.join("input-binary.sha256"))?;
        let binary_sha256 = hashes
            .lines()
            .next()
            .and_then(|s| s.split_whitespace().next())
            .ok_or("missing native binary hash")?;
        if binary_sha256.len() != 64 || !binary_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid binary sha256".into());
        }
        for arm in ["qgat", "gatv2"] {
            let dir = base.join(arm);
            let receipt_bytes = fs::read(dir.join("receipt.json"))?;
            let stdout_bytes = fs::read(dir.join("stdout.json"))?;
            let receipt: Value = serde_json::from_slice(&receipt_bytes)?;
            let captured: Value = serde_json::from_slice(&stdout_bytes)?;
            if receipt != captured
                || receipt["kind"] != arm
                || receipt["input_sha256"] != PUBMED_SHA256
                || receipt["updates_executed"] != 100
                || receipt["config"]["seed"] != 120
                || receipt["config"]["split_seed"] != 120
            {
                return Err(
                    format!("receipt/capture/identity mismatch: trial {trial} {arm}").into(),
                );
            }
            let timestamp_key = format!("trial-{trial}/{arm}");
            let mtime = timestamps["receipt_mtime_utc"][&timestamp_key]
                .as_str()
                .ok_or("missing original timestamp provenance")?;
            let time_v = fs::read_to_string(dir.join("process-time.txt"))?;
            let argv = original_argv(&time_v)?;
            let (process_wall, time_peak) = process_metrics(&time_v)?;
            if receipt["peak_process_rss_kib"].as_u64() != Some(time_peak) {
                return Err("native and independent process peak RSS differ".into());
            }
            let config_digest =
                sha256(format!("{binary_sha256}\0{source_sha256}\0{argv}").as_bytes());
            let model = if arm == "qgat" {
                "native-qgat-5wire-2block"
            } else {
                "native-gatv2-1layer"
            };
            let stem = format!("{arm}-trial-{trial}");
            let mut report = format!(
                "family: {SUITE}\nbenchmark: {TARGET}\nrecording_mode: retrospective derived report, NOT original stdout or a new fit\n\
                 original_run_start: unknown, not instrumented\noriginal_run_finish: unknown, not instrumented\n\
                 original_receipt_mtime_utc: UTC {mtime}\ntimestamp_provenance: rsync-preserved receipt file mtime, not process start/finish\n\
                 webtrainer_revision: git:bb64620c35b6bc6724eda38d1ac601ba8cbc860d\n\
                 apeiron_runtime_revision: git:51ea4af041a5d3e4f7485219df3dd1bcc828bcc8\n\
                 source_manifest_sha256: sha256:{source_sha256}\nbinary_sha256: sha256:{binary_sha256}\n\
                 dataset_sha256: sha256:{dataset_digest}\nconfig_digest: sha256:{config_digest}\n\
                 original_receipt_sha256: sha256:{}\noriginal_stdout_sha256: sha256:{}\n\
                 split_sha256: sha256:{}\nselected_parameter_sha256: sha256:{}\nfinal_parameter_sha256: sha256:{}\n\
                 original_process_time_sha256: sha256:{}\nargv: {argv}\n\
                 candidate_framework: Rust training/evaluation; QGAT has a checked Lean real-complex law map; no Python\n\
                 qgat_recipe: joint32 complex five-wire; ZYZ/CNOT blocks ranges1,2 chronological controls0..4, mu3 first\n\
                 proof_scope: QGAT exact real-complex cell/SU2 signs/order/norm, joint Z and CNOT laws; NOT f64 extraction, native indexing, normalization/AD/optimizer/compiler/GPU correctness\n\
                 proof_source_sha256: sha256:d4b8f4f34da61d05c2d8b1c9f73db1eeaf419d2aa5fe82fe915cdd2c6e75d036\n\
                 comparison_limits: single seed, one layer, declared split; no quantum advantage or tuned-paper accuracy reproduction\n\
                 evidence: https://github.com/webfold-ai/webtrainer/pull/27 ; https://github.com/webfold-ai/apeiron/pull/43\n\
                 cpu_host: ctown-admin@10.0.63.10, AMD Ryzen7 5700X, affinity CPU0\n\
                 measurement_scope: f64 one-layer pilot, single unique seed; trial is timing repetition only\n\
                 training_timing_scope: forward+backward+Adam including full-graph projections, excluding validation/test/checkpoint IO\n\
                 memory_scope: process VmHWM including ingestion/evaluation; independently confirmed by time-v\n\
                 selection: validation cross-entropy minimum only, epoch0 included, strict improvement/earliest tie\n\
                 timing_trial: {trial}\n",
                sha256(&receipt_bytes),
                sha256(&stdout_bytes),
                receipt["split_sha256"]
                    .as_str()
                    .ok_or("missing split digest")?,
                receipt["selected_parameter_sha256"]
                    .as_str()
                    .ok_or("missing selected parameter digest")?,
                receipt["final_parameter_sha256"]
                    .as_str()
                    .ok_or("missing final parameter digest")?,
                sha256(time_v.as_bytes())
            );
            numeric_lines(&receipt, "", &mut report);
            report.push_str(&format!(
                "full_process_wall_seconds: {}\ntime_v_peak_rss_kib: {time_peak}\n",
                decimal(&Number::from_f64(process_wall).ok_or("nonfinite process wall")?)
            ));
            let report_sha = sha256(report.as_bytes());
            fs::write(output.join(format!("{stem}.txt")), report)?;
            let meta = json!({
                "bin": "spinor-qgat-experiment", "model": model,
                "binary_sha256": binary_sha256, "source_sha256": source_sha256,
                "argv": argv, "dataset": dataset,
                "retrospective": true, "original_started_at": null, "original_finished_at": null,
                "receipt_artifact_mtime_utc": mtime,
                "timestamp_provenance": timestamps["provenance"],
                "raw_receipt_sha256": sha256(&receipt_bytes), "raw_stdout_sha256": sha256(&stdout_bytes),
                "source_digest_scope": "sha256 of the retained native source.sha256 manifest bytes",
                "config_digest_scope": "pinned adapter: sha256(binary + NUL + source + NUL + original argv)",
                "native_training_config": receipt["config"], "split_sha256": receipt["split_sha256"]
            });
            fs::write(
                output.join(format!("{stem}.meta.json")),
                serde_json::to_vec_pretty(&meta)?,
            )?;
            planned.push(json!({
                "report": format!("{stem}.txt"), "sidecar": format!("{stem}.meta.json"),
                "report_sha256": report_sha,
                "original_receipt": format!("trial-{trial}/{arm}/receipt.json"),
                "original_stdout": format!("trial-{trial}/{arm}/stdout.json"),
                "suite": SUITE, "target": TARGET, "model": model,
                "config_digest": config_digest, "dataset_digest": dataset_digest,
                "expected_fingerprint_if_ingested": fingerprint([SUITE, TARGET, model, &config_digest, &dataset_digest]),
                "expected_run_id_if_ingested": format!("ptyktos-experiments:spinor-qgat-experiment:{}", &report_sha[..12]),
                "actual_registry_run_id": null, "registration_state": "prepared-not-ingested"
            }));
        }
    }
    let manifest = json!({
        "package_schema": "item120.retrospective-export/1", "retrospective": true,
        "adapter": "ptyktos-experiments", "adapter_revision": ADAPTER_REV,
        "exporter_source": "experiments/spinor-qgat/src/bin/registry_export.rs",
        "exporter_source_sha256": sha256(include_bytes!("registry_export.rs")),
        "export_created_at_unix_seconds": SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "original_started_at": null, "original_finished_at": null,
        "shared_registry_destination": null, "registry_write_attempted": false,
        "runs": planned
    });
    fs::write(
        output.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("prepared 6 retrospective reports and sidecars; NO registry write, no assigned IDs");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: registry_export RECEIPTS_ROOT DATASET_FILE OUTPUT_DIR".into());
    }
    export(
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adapter_numbers_have_no_exponent_and_keep_roundtrip_bits() {
        for token in [
            "1.4378e-10",
            "-2.525446518575336e-11",
            "1e30",
            "1.2e3",
            "-0.0",
            "0.704",
            "24500",
        ] {
            let n: Number = serde_json::from_str(token).unwrap();
            let expanded = decimal(&n);
            assert!(!expanded.contains(['e', 'E']));
            assert_eq!(
                expanded.parse::<f64>().unwrap().to_bits(),
                n.as_f64().unwrap().to_bits()
            );
        }
    }
    #[test]
    fn independent_process_metrics_reject_nonzero_exits() {
        let text = "Elapsed (wall clock) time (h:mm:ss or m:ss): 0:11.01\nMaximum resident set size (kbytes): 59136\nExit status: 0\n";
        assert_eq!(process_metrics(text).unwrap(), (11.01, 59136));
        assert!(process_metrics(&text.replace("status: 0", "status: 1")).is_err());
    }
    #[test]
    fn metric_export_never_guesses_numbers_from_hashes_or_dates() {
        let mut text = String::new();
        numeric_lines(
            &json!({"data_hash":"7e6714", "mtime":"2026-12-01", "loss":0.8, "nested":{"seed":120}}),
            "",
            &mut text,
        );
        assert_eq!(text, "loss: 0.8\nnested_seed: 120\n");
        assert_eq!(
            original_argv("\tCommand being timed: \"BIN train pubmed.npz qgat OUT 100 120\"\n")
                .unwrap(),
            "BIN train pubmed.npz qgat OUT 100 120"
        );
    }
}
