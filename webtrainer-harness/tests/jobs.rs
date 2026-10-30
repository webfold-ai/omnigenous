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
    assert_eq!(
        seen, 13,
        "expected smoke, adapter, bytes, forecast, the two scaling job files, the substrates demo and the six ladder slices"
    );
}

#[test]
fn every_shipped_price_file_loads_and_the_fetched_one_is_dated_sourced_and_never_unverified() {
    use webtrain_harness::pricing::PriceBook;
    let root = env!("CARGO_MANIFEST_DIR");
    let example = PriceBook::from_file(Some(&format!("{root}/jobs/prices.example.yaml"))).unwrap();
    let fetched = PriceBook::from_file(Some(&format!("{root}/prices/fetched-2026-10-24.yaml"))).unwrap();
    let builtin = PriceBook::default();
    assert!(example.catalog().len() > builtin.catalog().len() && fetched.catalog().len() > builtin.catalog().len() + 50);
    for r in fetched
        .catalog()
        .rows()
        .iter()
        .filter(|r| r.rate.as_of == "2026-10-24" && r.provider != "local" && !r.rate.rate_id.starts_with("price-file/"))
    {
        assert!(r.rate.source.starts_with("https://"), "{}: a fetched row names its URL", r.label());
        assert!(r.rate.rate_id.contains("2026-10-24"), "{}", r.label());
        assert!(r.rate.confidence.may_price(), "{}: fetched rows are high or medium", r.label());
    }
    // The example rows are placeholders and must stay refused by the guard.
    for r in example.catalog().rows().iter().filter(|r| r.rate.rate_id.starts_with("example/")) {
        assert_eq!(r.rate.confidence, cost_estimate::RateConfidence::Unverified, "{}", r.label());
    }
}

#[test]
fn the_fetched_prices_replace_the_stale_builtin_verda_rows() {
    use compute_catalog::Substrate;
    use webtrain_harness::pricing::PriceBook;
    let root = env!("CARGO_MANIFEST_DIR");
    let old = PriceBook::default();
    let new = PriceBook::from_file(Some(&format!("{root}/prices/fetched-2026-10-24.yaml"))).unwrap();
    let rate = |p: &PriceBook| p.gpu_rate("verda", "H100", 1, false, None).usd_per_s.unwrap() * 3600.0;
    assert!((rate(&old) - 3.93).abs() < 1e-9 && (rate(&new) - 4.515).abs() < 1e-9);
    assert_eq!(new.catalog().get(Substrate::Serverless, "modal", "H100").unwrap().rate.confidence, cost_estimate::RateConfidence::High);
    // Modal's per-second figure is unchanged between the two readings.
    assert_eq!(old.gpu_rate("modal", "H100", 1, false, None).usd_per_s, new.gpu_rate("modal", "H100", 1, false, None).usd_per_s);
    // DigitalOcean's minimum charge and egress overage are carried.
    let do_row = new.catalog().get(Substrate::Vm, "digitalocean", "gpu-h100x1").unwrap();
    assert!(
        matches!(&do_row.terms, compute_catalog::Terms::Vm(t) if t.min_charge == Some(cost_estimate::Minor::new(10_000)) && t.egress_per_gib == Some(cost_estimate::Minor::new(10_000)) && t.min_billed_s == 60.0)
    );
}

#[test]
fn the_hub_and_enwik8_jobs_carry_their_dataset_pins() {
    let dir = format!("{}/jobs", env!("CARGO_MANIFEST_DIR"));
    let pin = |name: &str| {
        let job = load_job(&format!("{dir}/{name}.yaml")).unwrap_or_else(|e| panic!("{name}: {e}"));
        let d = job.dataset.unwrap_or_else(|| panic!("{name} has no dataset block"));
        (d.id(), d.revision().map(str::to_string))
    };
    let climbmix = ("hf:gvlassis/ClimbMix".to_string(), Some("15905979e830dc1a9dc91ce2587a9c2b8fa62424".to_string()));
    for name in ["ladder_climbmix_c3", "ladder_climbmix_c11", "ladder_climbmix_pooled"] {
        assert_eq!(pin(name), climbmix, "{name}");
    }
    assert_eq!(
        pin("ladder_rust_ghcode"),
        ("hf:codeparrot/github-code-clean".to_string(), Some("c48d40f9e70f0196f8236901ee35807f7d6c44c0".to_string()))
    );
    let enwik8 = Some("2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8".to_string());
    for (name, file) in [
        ("ladder_enwik8", "data/ladder/enwik8/combined.bin"),
        ("adapter_vs_gradient", "data/enwik8"),
        ("bytes_vs_gradient", "data/enwik8"),
        ("scaling_100m", "data/enwik8"),
    ] {
        assert_eq!(pin(name), (format!("local:{file}"), enwik8.clone()), "{name}");
    }
}
