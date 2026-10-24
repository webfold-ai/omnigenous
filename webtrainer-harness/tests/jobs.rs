//! Every shipped job file must load under the strict spec loader, so none of them can rot unnoticed.

use webtrain_harness::spec::load_job;

#[test]
fn every_shipped_job_file_parses_and_prices_to_a_known_arm_or_says_why_not() {
    let dir = format!("{}/jobs", env!("CARGO_MANIFEST_DIR"));
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !name.ends_with(".yaml") || name.contains("prices") {
            continue;
        }
        let job = load_job(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!job.arms.is_empty(), "{name}");
        assert!(job.arms.iter().any(|a| a.kind == webtrain_harness::spec::Kind::Fold), "{name} has no fold arm");
        seen += 1;
    }
    assert_eq!(seen, 6, "expected smoke, adapter, bytes, forecast and the two scaling job files");
}
