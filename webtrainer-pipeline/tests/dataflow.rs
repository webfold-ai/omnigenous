//! The operator contract in use: one operator per verb over one shared storage, and the same
//! pipeline's output read by `corpusforge`'s adapt stage.
//!
//! The first pipeline is the contract's own proof: four trivial operators, one per verb, chained
//! through a single [`SharedStorage`]. The assertions are about the store, not the operators --
//! every stage's output is still there afterwards, every stage's input was read from the store
//! (the read counter), and a deliberately copying operator is caught by the same counter.
//!
//! The second pipeline is the wiring proof: the four operators turn a seed into Auto trace JSONL,
//! and the final storage key is exactly what `corpusforge adapt` consumes. When `CORPUSFORGE_BIN`
//! names a corpusforge binary the test runs it for real; without one it still asserts the
//! interchange shape (the fields the adapter reads), so the test is meaningful in either place.

use serde_json::{json, Value};
use std::process::Command;
use webtrainer_pipeline::digest::sha256_hex;
use webtrainer_pipeline::operator::{Operator, OperatorError, OperatorPipeline, SharedStorage, Verb};

/// The four trivial test operators, one per verb. Each reads its input key from the one shared
/// store and writes its output key there; none holds rows of its own.
macro_rules! stage {
    ($ty:ident, $verb:ident, $name:literal, $input:literal, $output:literal) => {
        struct $ty;

        impl Operator for $ty {
            fn verb(&self) -> Verb {
                Verb::$verb
            }

            fn name(&self) -> &str {
                $name
            }

            fn input_key(&self) -> &str {
                $input
            }

            fn output_key(&self) -> &str {
                $output
            }

            fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
                let rows = storage.read($input);
                storage.put($output, rows);
                Ok(())
            }
        }
    };
}

stage!(GenerateRows, Generate, "generate", "seed", "generated");
stage!(EvaluateRows, Evaluate, "evaluate", "generated", "evaluated");
stage!(FilterRows, Filter, "filter", "evaluated", "filtered");
stage!(RefineRows, Refine, "refine", "filtered", "refined");

/// The negative control: it copies its input at construction and never reads the shared store.
/// If the read-counter proof is sound, this operator's input key reads zero.
struct PrivateCopy {
    input: &'static str,
    output: &'static str,
    copied: Vec<String>,
}

impl Operator for PrivateCopy {
    fn verb(&self) -> Verb {
        Verb::Refine
    }

    fn name(&self) -> &str {
        "private-copy"
    }

    fn input_key(&self) -> &str {
        self.input
    }

    fn output_key(&self) -> &str {
        self.output
    }

    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
        storage.put(self.output, self.copied.clone());
        Ok(())
    }
}

#[test]
fn one_operator_per_verb_reads_one_shared_storage() {
    let mut p = OperatorPipeline::new(SharedStorage::new());
    p.storage_mut().put("seed", vec!["alpha".into(), "beta".into()]);
    p.push(GenerateRows).push(EvaluateRows).push(FilterRows).push(RefineRows);

    assert_eq!(p.verbs(), Verb::ALL.to_vec(), "the pipeline names the four verbs in order");
    p.run().unwrap();

    // One store, every stage's rows still in it: a per-operator copy would leave only the last.
    let keys: Vec<&str> = p.storage().keys().collect();
    assert_eq!(keys, vec!["evaluated", "filtered", "generated", "refined", "seed"]);

    // Every stage read its input from that store, once. A private copy reads zero.
    for (input, output) in [("seed", "generated"), ("generated", "evaluated"), ("evaluated", "filtered"), ("filtered", "refined")] {
        assert_eq!(p.storage().reads(input), 1, "{input} was not read from the shared store");
        assert_eq!(p.storage().writes(output), 1, "{output} was not written once");
        assert_eq!(p.storage().peek(output), p.storage().peek(input), "the rows moved, they were not transformed");
    }
}

#[test]
fn the_read_counter_catches_an_operator_that_works_from_a_copy() {
    let mut p = OperatorPipeline::new(SharedStorage::new());
    p.storage_mut().put("seed", vec!["alpha".into()]);
    p.push(PrivateCopy { input: "seed", output: "out", copied: vec!["alpha".into()] });
    p.run().unwrap();
    assert_eq!(p.storage().peek("out"), ["alpha".to_string()], "the copy did write its output");
    assert_eq!(p.storage().reads("seed"), 0, "the copy never touched the shared store, and the counter says so");
}

// ---- the pipeline corpusforge adapts --------------------------------------------------------

fn span(trace_id: &str, seq: u64, kind: &str, name: &str, prompt: &str, output: &str, duration_ms: u64) -> String {
    json!({
        "t": "span",
        "trace_id": trace_id,
        "span_id": seq,
        "seq": seq,
        "kind": kind,
        "name": name,
        "input": { "prompt": prompt },
        "output": output,
        "error": null,
        "started_at_ms": seq * 100,
        "duration_ms": duration_ms,
    })
    .to_string()
}

/// Generate: two prompts become one trace of two route spans each, plus one span of another kind.
struct GenerateTrace;

impl Operator for GenerateTrace {
    fn verb(&self) -> Verb {
        Verb::Generate
    }

    fn name(&self) -> &str {
        "generate-trace"
    }

    fn input_key(&self) -> &str {
        "prompts"
    }

    fn output_key(&self) -> &str {
        "trace"
    }

    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
        let prompts = storage.read("prompts");
        let trace_id = "00000000000000000000000000000001".to_string();
        let mut rows = vec![json!({
            "t": "trace", "trace_id": trace_id, "task": "route", "started_at_ms": 0, "sdk": "webtrainer-pipeline"
        })
        .to_string()];
        for (i, prompt) in prompts.iter().enumerate() {
            let label = if prompt.contains("refund") { "billing" } else { "bug" };
            rows.push(span(&trace_id, i as u64 * 3 + 1, "tool_call", "route", prompt, label, 10));
            rows.push(span(&trace_id, i as u64 * 3 + 2, "tool_call", "route", prompt, label, 5));
            rows.push(span(&trace_id, i as u64 * 3 + 3, "model_call", "embed", prompt, "vec", 7));
        }
        storage.put("trace", rows);
        Ok(())
    }
}

/// Evaluate: compute `duration_ms` from the prompt's length and mark the span scored.
struct EvaluateDuration;

impl Operator for EvaluateDuration {
    fn verb(&self) -> Verb {
        Verb::Evaluate
    }

    fn name(&self) -> &str {
        "evaluate-duration"
    }

    fn input_key(&self) -> &str {
        "trace"
    }

    fn output_key(&self) -> &str {
        "scored"
    }

    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
        let rows = storage.read("trace");
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let mut v: Value = serde_json::from_str(&row)
                .map_err(|e| OperatorError::MissingInput { operator: self.name().into(), key: format!("trace (not JSON: {e})") })?;
            if v["t"] == "span" {
                let prompt = v["input"]["prompt"].as_str().unwrap_or("").to_string();
                let base = v["duration_ms"].as_u64().unwrap_or(0);
                v["duration_ms"] = json!(base + prompt.len() as u64 * 10);
                v["scored"] = json!(true);
            }
            out.push(v.to_string());
        }
        storage.put("scored", out);
        Ok(())
    }
}

/// Filter: keep the trace lines and the route spans, drop everything else.
struct FilterRoute;

impl Operator for FilterRoute {
    fn verb(&self) -> Verb {
        Verb::Filter
    }

    fn name(&self) -> &str {
        "filter-route"
    }

    fn input_key(&self) -> &str {
        "scored"
    }

    fn output_key(&self) -> &str {
        "selected"
    }

    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
        let rows = storage.read("scored");
        let kept: Vec<String> = rows
            .into_iter()
            .filter(|row| {
                let v: Value = serde_json::from_str(row).unwrap_or(Value::Null);
                v["t"] == "trace" || (v["kind"] == "tool_call" && v["name"] == "route" && v["output"].is_string())
            })
            .collect();
        storage.put("selected", kept);
        Ok(())
    }
}

/// Refine: merge the spans that share a trace and a prompt into one, summing what they measured.
struct RefineDuplicates;

impl Operator for RefineDuplicates {
    fn verb(&self) -> Verb {
        Verb::Refine
    }

    fn name(&self) -> &str {
        "refine-duplicates"
    }

    fn input_key(&self) -> &str {
        "selected"
    }

    fn output_key(&self) -> &str {
        "refined"
    }

    fn apply(&self, storage: &mut SharedStorage) -> Result<(), OperatorError> {
        let rows = storage.read("selected");
        let mut out: Vec<String> = Vec::new();
        let mut merged: Vec<(String, String, Value)> = Vec::new();
        for row in rows {
            let v: Value = serde_json::from_str(&row)
                .map_err(|e| OperatorError::MissingInput { operator: self.name().into(), key: format!("selected (not JSON: {e})") })?;
            if v["t"] != "span" {
                out.push(row);
                continue;
            }
            let trace = v["trace_id"].as_str().unwrap_or("").to_string();
            let prompt = v["input"]["prompt"].as_str().unwrap_or("").to_string();
            if let Some(slot) = merged.iter_mut().find(|(t, p, _)| *t == trace && *p == prompt) {
                let sum = slot.2["duration_ms"].as_u64().unwrap_or(0) + v["duration_ms"].as_u64().unwrap_or(0);
                slot.2["duration_ms"] = json!(sum);
            } else {
                merged.push((trace, prompt, v));
            }
        }
        out.extend(merged.into_iter().map(|(_, _, v)| v.to_string()));
        storage.put("refined", out);
        Ok(())
    }
}

fn adapt_pipeline() -> OperatorPipeline {
    let mut p = OperatorPipeline::new(SharedStorage::new());
    p.storage_mut().put("prompts", vec!["refund my invoice".into(), "save crashes".into()]);
    p.push(GenerateTrace).push(EvaluateDuration).push(FilterRoute).push(RefineDuplicates);
    p
}

#[test]
fn corpusforge_adapt_consumes_the_pipelines_output() {
    let mut p = adapt_pipeline();
    assert_eq!(p.verbs(), Verb::ALL.to_vec());
    p.run().unwrap();

    // The refined key is the interchange: Auto trace JSONL, one object per line, the trace before
    // its spans, each span carrying what the adapter reads (t, trace_id, kind, name, input, output).
    let trace = p.storage().peek("refined").join("\n") + "\n";
    // The interchange is frozen by this test: the digest pins the bytes the adapt stage consumes,
    // so a change here is a change to the consumer's input, never a silent one. corpusforge pins
    // the same digest from its own side when the adapt exec lands (item 348 unblocks the run).
    assert_eq!(sha256_hex(trace.as_bytes()), "5f9c066c27738985237a74e5c0bbe47cd09cffae3cf12c65925e0d0118b4b794");
    let lines: Vec<Value> = trace.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.iter().filter(|v| v["t"] == "trace").count(), 1);
    let spans: Vec<&Value> = lines.iter().filter(|v| v["t"] == "span").collect();
    assert_eq!(spans.len(), 2, "the duplicate span was merged, the model_call span was filtered");
    assert!(spans.iter().all(|v| v["kind"] == "tool_call" && v["name"] == "route"));
    assert!(spans.iter().all(|v| v["input"]["prompt"].is_string() && v["output"].is_string()));

    // The adapt stage itself: corpusforge's binary when it is named, its contract otherwise.
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dataflow");
    std::fs::create_dir_all(&tmp).unwrap();
    let trace_path = tmp.join("trace.jsonl");
    let rows_path = tmp.join("rows.jsonl");
    std::fs::write(&trace_path, &trace).unwrap();
    match std::env::var("CORPUSFORGE_BIN") {
        Ok(bin) => {
            let status = Command::new(&bin)
                .args([
                    "adapt",
                    trace_path.to_str().unwrap(),
                    rows_path.to_str().unwrap(),
                    "--kind",
                    "tool_call",
                    "--name",
                    "route",
                    "--input-field",
                    "prompt",
                ])
                .status()
                .expect("run corpusforge");
            assert!(status.success(), "corpusforge adapt exited {status}");
            let rows = std::fs::read_to_string(&rows_path).unwrap();
            let rows: Vec<Value> = rows.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0]["text"], "refund my invoice");
            assert_eq!(rows[0]["label"], "billing");
            assert_eq!(rows[1]["text"], "save crashes");
            assert_eq!(rows[1]["label"], "bug");
        }
        Err(_) => {
            // No binary here: the produced trace is still the adapter's documented input, so the
            // wiring is asserted at the contract and the exec is reported as not run.
            eprintln!("CORPUSFORGE_BIN not set: adapt not executed; trace written to {}", trace_path.display());
            assert!(trace.contains("\"kind\":\"tool_call\"") && trace.contains("\"input\":{\"prompt\":"));
        }
    }
}
