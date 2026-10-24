//! Price book. Every row carries a versioned `rate_id`, its source, a read date and a confidence, so a number in a report
//! traces back to a page. Prices move: re-read the source before spending. An unknown rate is `None`, never a guess,
//! and the budget guard refuses to start an arm whose rate is unknown, weak or stale.
//!
//! Rows are keyed `(substrate, provider, sku)` and live in a [`compute_catalog::Catalog`]. Money is integer minor units.
//! Three ways in, all strict:
//!
//! * the built-in seed (`compute_catalog::seed`): Modal and Verda from the repo's own cost notes, and the owned-hardware
//!   row imported from cost-esg;
//! * a price file's `providers:` list (any provider, any of the five cost models, with confidence and a date);
//! * the older price-file sections `local_usd_per_hour`, `cpu_usd_per_vcpu_hour` and `gpu_usd_per_hour` (`cloud/gpu`,
//!   `cloud/gpu:spot`), kept working. They carry no date, so they are stamped with the day the file is read and treated
//!   as `medium`: the person supplying a rate vouches for it. Use `providers:` to say otherwise.

use crate::spec::{Arm, Profile};
use crate::term::{only, parse_yaml_text, TermExt, T};
use crate::Res;
use compute_catalog::seed::{self, SRC_MODAL};
use compute_catalog::{
    Catalog, CpuTerms, OwnedBasis, OwnedTerms, PriceRow, Provider, RentalTerms, ServerlessTerms, Substrate, Terms, Unit,
};
use cost_estimate::{parse_decimal_minor, Asset, Minor, RateConfidence, RateRef};
use std::time::SystemTime;

pub use compute_catalog::seed::{MODAL_IDLE_S, MODAL_STARTUP_S_DEFAULT};

const SRC_LOCAL: &str = "marginal cost of owned hardware; set local_usd_per_hour to amortize";

/// A flat view of a row's running rate, for the older code paths and the record's `rate_source`.
#[derive(Clone, Debug, PartialEq)]
pub struct Rate {
    pub usd_per_s: Option<f64>,
    pub source: String,
    pub startup_s: f64,
    pub idle_s: f64,
}

impl Rate {
    fn unknown(why: String) -> Rate {
        Rate { usd_per_s: None, source: why, startup_s: 0.0, idle_s: 0.0 }
    }
}

pub struct PriceBook {
    local_per_h: Minor,
    catalog: Catalog,
}

/// Today's date, `YYYY-MM-DD`, UTC, from the system clock.
pub fn today_utc() -> String {
    crate::record::rfc3339_micros(SystemTime::now())[..10].to_string()
}

fn usd_per_s(per_h: Minor) -> f64 {
    per_h.to_f64_lossy() / 3600.0 / Asset::usd_micro().unit_f64()
}

fn file_rate(as_of: &str, what: &str) -> RateRef {
    RateRef {
        rate_id: format!("price-file/{as_of}/{what}"),
        source: format!("price file ({what})"),
        as_of: as_of.to_string(),
        confidence: RateConfidence::Medium,
    }
}

fn local_cpu_row(per_h: Minor, as_of: &str) -> PriceRow {
    PriceRow {
        provider: "local".into(),
        sku: "cpu".into(),
        gpu: None,
        gpus: 0,
        vcpus: None,
        unit: Unit::Instance,
        asset: Asset::usd_micro(),
        terms: Terms::Cpu(CpuTerms { per_h: Some(per_h), node: None }),
        rate: RateRef {
            rate_id: format!("local/{as_of}/flat-hourly"),
            source: SRC_LOCAL.into(),
            as_of: as_of.into(),
            confidence: RateConfidence::Medium,
        },
        notes: vec![],
        region: None,
        subprocessor: Provider::Local.default_subprocessor(),
    }
}

fn local_gpu_row(gpu: &str, per_h: Minor, as_of: &str) -> PriceRow {
    PriceRow {
        provider: "local".into(),
        sku: gpu.into(),
        gpu: Some(gpu.into()),
        gpus: 1,
        vcpus: None,
        unit: Unit::Gpu,
        asset: Asset::usd_micro(),
        terms: Terms::Owned(OwnedTerms { basis: Some(OwnedBasis::Flat { per_h }) }),
        rate: RateRef {
            rate_id: format!("local/{as_of}/flat-hourly"),
            source: SRC_LOCAL.into(),
            as_of: as_of.into(),
            confidence: RateConfidence::Medium,
        },
        notes: vec!["owned hardware at the flat hourly figure the operator stated; electricity is not added".into()],
        region: None,
        subprocessor: Provider::Local.default_subprocessor(),
    }
}

/// A Prime Intellect pod billed per minute, from the `priceHr` the API returned for it (`price_text` is the API's decimal text, read
/// exactly). One row per GPU model, per pod (so `gpus` is the pod's count and the rate is for the whole pod, which is how the API
/// prices it). `increment_s: 60` is the per-minute billing: the rental model rounds the billed time up to whole minutes. The 60 s increment
/// is the brief's statement, not something read from Prime Intellect's docs (docs/PROVIDERS.md); `source` says where the price came from.
pub fn primeintellect_row(gpu: &str, gpus: u32, price_text: &str, as_of: &str, source: &str) -> Res<PriceRow> {
    let per_h =
        parse_decimal_minor(price_text, Asset::usd_micro().scale()).map_err(|e| format!("primeintellect price '{price_text}': {e}"))?;
    Ok(PriceRow {
        provider: "primeintellect".into(),
        sku: gpu.into(),
        gpu: Some(gpu.into()),
        gpus,
        vcpus: None,
        unit: Unit::Instance,
        asset: Asset::usd_micro(),
        terms: Terms::Rental(RentalTerms {
            on_demand_per_h: Some(per_h),
            spot_per_h: None,
            startup_s: None,
            idle_s: 0.0,
            increment_s: Some(60.0),
            min_billed_s: 60.0,
        }),
        rate: RateRef {
            rate_id: format!("primeintellect/{as_of}/{gpu}x{gpus}"),
            source: source.into(),
            as_of: as_of.into(),
            confidence: RateConfidence::Medium,
        },
        notes: vec!["per-minute billing assumed from the task statement; the pod price is the API's priceHr for the whole pod".into()],
        region: None,
        subprocessor: Provider::from_name("primeintellect").default_subprocessor(),
    })
}

impl Default for PriceBook {
    fn default() -> Self {
        PriceBook::with_catalog(seed::builtin(), Minor::ZERO, &today_utc())
    }
}

impl PriceBook {
    fn with_catalog(mut catalog: Catalog, local_per_h: Minor, as_of: &str) -> PriceBook {
        catalog.insert(local_cpu_row(local_per_h, as_of));
        PriceBook { local_per_h, catalog }
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    pub fn insert_rows(&mut self, rows: impl IntoIterator<Item = PriceRow>) {
        self.catalog.extend(rows);
    }

    /// The amortised hourly cost of the local machine, for display.
    pub fn local_usd_per_hour(&self) -> f64 {
        self.local_per_h.to_f64_lossy() / Asset::usd_micro().unit_f64()
    }

    /// Overrides from a YAML price file. Keys: `providers` (a list of entries, see `compute_catalog::load`),
    /// `local_usd_per_hour`, `cpu_usd_per_vcpu_hour` (a map by cloud) and `gpu_usd_per_hour` (a map keyed `cloud/gpu`,
    /// e.g. `runpod/MI300X: 2.39`, or `cloud/gpu:spot`). Everything else is rejected. Amounts are read as exact decimals.
    pub fn from_yaml(src: &str) -> Res<PriceBook> {
        PriceBook::from_yaml_as_of(src, &today_utc())
    }

    pub fn from_yaml_as_of(src: &str, as_of: &str) -> Res<PriceBook> {
        let mut book = PriceBook::with_catalog(seed::builtin(), Minor::ZERO, as_of);
        book.apply_yaml(src, as_of)?;
        Ok(book)
    }

    /// Applies one price file on top of what the book already holds; a row with the same key replaces the earlier one.
    pub fn apply_yaml(&mut self, src: &str, as_of: &str) -> Res<()> {
        let t = parse_yaml_text(src)?;
        only(&t, &["local_usd_per_hour", "cpu_usd_per_vcpu_hour", "gpu_usd_per_hour", "providers"], "price file")?;
        let usd = |v: &T, what: &str| -> Res<Minor> {
            let txt = v.as_num_text().ok_or(format!("{what}: expected a number >= 0"))?;
            parse_decimal_minor(txt, Asset::usd_micro().scale()).map_err(|e| format!("{what}: {e}"))
        };
        if let Some(v) = t.get("local_usd_per_hour") {
            self.local_per_h = usd(v, "local_usd_per_hour")?;
            self.catalog.insert(local_cpu_row(self.local_per_h, as_of));
        }
        if let Some(m) = t.get("cpu_usd_per_vcpu_hour").and_then(|m| m.as_fields()) {
            for (cloud, v) in m {
                let per_h = usd(v, &format!("cpu_usd_per_vcpu_hour.{cloud}"))?;
                let terms = if cloud == "modal" {
                    Terms::Serverless(ServerlessTerms {
                        per_h: Some(per_h),
                        cold_start_s: Some(MODAL_STARTUP_S_DEFAULT),
                        idle_tail_s: MODAL_IDLE_S,
                        increment_s: 1.0,
                        min_billed_s: 0.0,
                    })
                } else {
                    Terms::Cpu(CpuTerms { per_h: Some(per_h), node: None })
                };
                self.catalog.insert(PriceRow {
                    provider: cloud.clone(),
                    sku: "cpu".into(),
                    gpu: None,
                    gpus: 0,
                    vcpus: None,
                    unit: Unit::Vcpu,
                    asset: Asset::usd_micro(),
                    terms,
                    rate: file_rate(as_of, &format!("cpu {cloud}")),
                    notes: vec![],
                    region: None,
                    subprocessor: Provider::from_name(cloud).default_subprocessor(),
                });
            }
        }
        if let Some(m) = t.get("gpu_usd_per_hour").and_then(|m| m.as_fields()) {
            for (key, v) in m {
                let per_h = usd(v, &format!("gpu_usd_per_hour.{key}"))?;
                self.set_gpu_rate(key, per_h, as_of)?;
            }
        }
        if let Some(p) = t.get("providers") {
            let rows = compute_catalog::load::parse_providers(p, "providers")?;
            self.catalog.extend(rows);
        }
        Ok(())
    }

    fn set_gpu_rate(&mut self, key: &str, per_h: Minor, as_of: &str) -> Res<()> {
        let (base, spot) = key.strip_suffix(":spot").map_or((key, false), |b| (b, true));
        let (cloud, gpu) = base.split_once('/').ok_or(format!("gpu_usd_per_hour.{key}: expected cloud/gpu"))?;
        let rate = file_rate(as_of, base);
        let existing = self.catalog.by_provider_sku(cloud, gpu).next().cloned();
        let row = match existing {
            Some(mut r) => {
                match &mut r.terms {
                    Terms::Serverless(t) if !spot => t.per_h = Some(per_h),
                    Terms::Rental(t) => {
                        if spot {
                            t.spot_per_h = Some(per_h)
                        } else {
                            t.on_demand_per_h = Some(per_h)
                        }
                    }
                    _ => return self.new_rental(cloud, gpu, spot, per_h, rate),
                }
                r.rate = rate;
                r
            }
            None => return self.new_rental(cloud, gpu, spot, per_h, rate),
        };
        self.catalog.insert(row);
        Ok(())
    }

    fn new_rental(&mut self, cloud: &str, gpu: &str, spot: bool, per_h: Minor, rate: RateRef) -> Res<()> {
        self.catalog.insert(PriceRow {
            provider: cloud.into(),
            sku: gpu.into(),
            gpu: Some(gpu.into()),
            gpus: 1,
            vcpus: None,
            unit: Unit::Gpu,
            asset: Asset::usd_micro(),
            terms: Terms::Rental(RentalTerms {
                on_demand_per_h: (!spot).then_some(per_h),
                spot_per_h: spot.then_some(per_h),
                startup_s: None,
                idle_s: 0.0,
                increment_s: None,
                min_billed_s: 0.0,
            }),
            rate,
            notes: vec![],
            region: None,
            subprocessor: Provider::from_name(cloud).default_subprocessor(),
        });
        Ok(())
    }

    pub fn from_file(path: Option<&str>) -> Res<PriceBook> {
        match path {
            None => Ok(PriceBook::default()),
            Some(p) => PriceBook::from_files(&[p]),
        }
    }

    /// Several files in order; a later file replaces rows with the same key.
    pub fn from_files(paths: &[&str]) -> Res<PriceBook> {
        let mut book = PriceBook::default();
        let day = today_utc();
        for p in paths {
            let src = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            book.apply_yaml(&src, &day).map_err(|e| format!("{p}: {e}"))?;
        }
        Ok(book)
    }

    /// The substrate an arm is priced on: its own `substrate:`, else whatever the price book holds for its
    /// (cloud, hardware), else the usual one for that kind of arm.
    pub fn substrate_for(&self, arm: &Arm) -> Substrate {
        if let Some(s) = arm.substrate {
            return s;
        }
        let hw = &arm.hardware;
        let sku = hw.gpu.as_deref().unwrap_or("cpu");
        if arm.cloud == "local" {
            return if hw.profile == Profile::Cpu { Substrate::Cpu } else { Substrate::Owned };
        }
        Substrate::ALL.into_iter().find(|s| self.catalog.get(*s, &arm.cloud, sku).is_some()).unwrap_or(if hw.profile == Profile::Cpu {
            Substrate::Cpu
        } else {
            Substrate::Rental
        })
    }

    /// The row that prices an arm, or the reason there is none.
    pub fn row_for(&self, arm: &Arm) -> Result<PriceRow, String> {
        self.row_for_parts(&arm.cloud, arm.hardware.gpu.as_deref(), self.substrate_for(arm))
    }

    pub fn row_for_parts(&self, cloud: &str, gpu: Option<&str>, sub: Substrate) -> Result<PriceRow, String> {
        let sku = gpu.unwrap_or("cpu");
        if let Some(r) = self.catalog.get(sub, cloud, sku) {
            return Ok(r.clone());
        }
        if cloud == "local" {
            let d = today_utc();
            return match (sub, gpu) {
                (Substrate::Cpu, None) => Ok(local_cpu_row(self.local_per_h, &d)),
                (Substrate::Owned, Some(g)) => Ok(local_gpu_row(g, self.local_per_h, &d)),
                _ => Err(format!("no local rate for substrate {} with {sku}", sub.name())),
            };
        }
        Err(format!(
            "no rate for {cloud}/{sku} on substrate {}: add gpu_usd_per_hour: {{{cloud}/{sku}: <usd per hour>}} or a providers: entry to a price file (--prices)",
            sub.name()
        ))
    }

    // ---- the flat view -------------------------------------------------------------------------------

    pub fn gpu_rate(&self, cloud: &str, gpu: &str, count: u32, spot: bool, startup_s: Option<f64>) -> Rate {
        if cloud == "local" {
            return Rate {
                usd_per_s: Some(usd_per_s(self.local_per_h) * f64::from(count)),
                source: SRC_LOCAL.to_string(),
                startup_s: 0.0,
                idle_s: 0.0,
            };
        }
        let Some(row) = self.catalog.by_provider_sku(cloud, gpu).next() else {
            return Rate::unknown(format!(
                "no rate for {cloud}/{gpu}: add gpu_usd_per_hour: {{{cloud}/{gpu}: <usd per hour>}} to a price file"
            ));
        };
        self.flat(row, f64::from(count), spot, startup_s)
    }

    pub fn cpu_rate(&self, cloud: &str, vcpus: Option<u32>, startup_s: Option<f64>) -> Rate {
        if cloud == "local" {
            return Rate { usd_per_s: Some(usd_per_s(self.local_per_h)), source: SRC_LOCAL.to_string(), startup_s: 0.0, idle_s: 0.0 };
        }
        match (self.catalog.by_provider_sku(cloud, "cpu").next(), vcpus) {
            (Some(row), Some(v)) => self.flat(row, f64::from(v), false, startup_s),
            _ => Rate::unknown(format!("no cpu rate for {cloud}: set cpu_usd_per_vcpu_hour.{cloud} and hardware.vcpus")),
        }
    }

    fn flat(&self, row: &PriceRow, qty: f64, spot: bool, startup_s: Option<f64>) -> Rate {
        let (per_h, startup, idle) = match &row.terms {
            Terms::Serverless(t) if !spot => (t.per_h, startup_s.or(t.cold_start_s).unwrap_or(0.0), t.idle_tail_s),
            Terms::Rental(t) => (if spot { t.spot_per_h } else { t.on_demand_per_h }, startup_s.or(t.startup_s).unwrap_or(0.0), t.idle_s),
            Terms::Vm(t) if !spot => (t.per_h, startup_s.or(t.provision_s).unwrap_or(0.0), 0.0),
            Terms::Cpu(t) if !spot => (t.per_h, startup_s.unwrap_or(0.0), 0.0),
            _ => (None, 0.0, 0.0),
        };
        match per_h {
            Some(p) => Rate { usd_per_s: Some(usd_per_s(p) * qty), source: row.rate.source.clone(), startup_s: startup, idle_s: idle },
            None => Rate::unknown(format!("no {}rate for {}", if spot { "spot " } else { "" }, row.label())),
        }
    }
}

/// Where the built-in Modal figures came from, for the report.
pub fn modal_source() -> &'static str {
    SRC_MODAL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::parse_job;

    #[test]
    fn builtin_modal_and_verda_rates_match_the_sourced_table() {
        let p = PriceBook::default();
        let h100 = p.gpu_rate("modal", "H100", 1, false, None);
        assert_eq!(h100.usd_per_s, Some(0.001097));
        assert_eq!(h100.startup_s, MODAL_STARTUP_S_DEFAULT);
        assert!((p.gpu_rate("modal", "B200", 1, false, None).usd_per_s.unwrap() * 3600.0 - 6.2496).abs() < 1e-9);
        let spot = p.gpu_rate("verda", "H100", 1, true, None).usd_per_s.unwrap() * 3600.0;
        assert!((spot - 1.96).abs() < 1e-9);
        assert!((p.gpu_rate("verda", "H100", 4, false, None).usd_per_s.unwrap() * 3600.0 - 4.0 * 3.93).abs() < 1e-9);
    }

    #[test]
    fn unknown_rates_stay_unknown() {
        let p = PriceBook::default();
        assert_eq!(p.gpu_rate("runpod", "MI300X", 1, false, None).usd_per_s, None);
        assert_eq!(p.gpu_rate("modal", "B200", 1, true, None).usd_per_s.map(|_| ()), None, "modal has no spot key");
        assert_eq!(p.cpu_rate("modal", Some(8), None).usd_per_s, None);
    }

    #[test]
    fn price_file_overrides_and_adds() {
        let p = PriceBook::from_yaml(
            "local_usd_per_hour: 0.05\ncpu_usd_per_vcpu_hour:\n  modal: 0.1\ngpu_usd_per_hour:\n  runpod/MI300X: 2.39\n  modal/H100: 4.0\n",
        )
        .unwrap();
        assert!((p.gpu_rate("runpod", "MI300X", 1, false, None).usd_per_s.unwrap() * 3600.0 - 2.39).abs() < 1e-9);
        assert!((p.gpu_rate("modal", "H100", 1, false, None).usd_per_s.unwrap() * 3600.0 - 4.0).abs() < 1e-9);
        assert!((p.cpu_rate("local", None, None).usd_per_s.unwrap() * 3600.0 - 0.05).abs() < 1e-12);
        assert!((p.cpu_rate("modal", Some(10), None).usd_per_s.unwrap() * 3600.0 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn price_file_rejects_unknown_keys_and_negative_rates() {
        assert!(PriceBook::from_yaml("surprise: 1\n").is_err());
        assert!(PriceBook::from_yaml("local_usd_per_hour: -1\n").is_err());
        assert!(PriceBook::from_yaml("gpu_usd_per_hour:\n  runpod/H100: 1e2\n").is_err(), "no exponents in money");
        assert!(PriceBook::from_yaml("gpu_usd_per_hour:\n  runpod/H100: 1.0000001\n").is_err(), "no silent rounding of a price");
    }

    #[test]
    fn spot_keys_extend_or_create_rental_rows() {
        let p = PriceBook::from_yaml("gpu_usd_per_hour:\n  verda/H100:spot: 1.5\n  newco/L4:spot: 0.3\n").unwrap();
        assert!((p.gpu_rate("verda", "H100", 1, true, None).usd_per_s.unwrap() * 3600.0 - 1.5).abs() < 1e-9);
        assert!((p.gpu_rate("verda", "H100", 1, false, None).usd_per_s.unwrap() * 3600.0 - 3.93).abs() < 1e-9, "on-demand untouched");
        assert!(p.gpu_rate("newco", "L4", 1, false, None).usd_per_s.is_none(), "a spot-only row has no on-demand price");
        assert!(p.gpu_rate("newco", "L4", 1, true, None).usd_per_s.is_some());
    }

    #[test]
    fn a_primeintellect_pod_row_bills_whole_minutes_for_the_whole_pod() {
        let row = primeintellect_row("H100_80GB", 2, "4.8", "2026-10-24", "primeintellect API priceHr for pod x").unwrap();
        match &row.terms {
            Terms::Rental(t) => {
                assert_eq!((t.increment_s, t.min_billed_s, t.on_demand_per_h), (Some(60.0), 60.0, Some(Minor::new(4_800_000))))
            }
            other => panic!("{other:?}"),
        }
        assert!(primeintellect_row("H100", 1, "2.4000001", "2026-10-24", "s").is_err(), "no silent rounding of a price");
        let mut book = PriceBook::default();
        book.insert_rows([row]);
        let found = book.catalog().get(Substrate::Rental, "primeintellect", "H100_80GB").unwrap();
        assert_eq!((found.unit, found.gpus), (Unit::Instance, 2));
        assert!(found.rate.source.contains("priceHr"));
    }

    #[test]
    fn rows_are_keyed_by_substrate_provider_sku_and_carry_provenance() {
        let p = PriceBook::default();
        let m = p.catalog().get(Substrate::Serverless, "modal", "H100").unwrap();
        assert_eq!(
            (m.rate.rate_id.as_str(), m.rate.as_of.as_str(), m.rate.confidence),
            ("modal/2026-10-10/H100", "2026-10-10", RateConfidence::Medium)
        );
        assert!(m.rate.source.contains("modal.com/pricing"));
        assert!(p.catalog().get(Substrate::Rental, "modal", "H100").is_none(), "the key includes the substrate");
        let legacy = PriceBook::from_yaml("gpu_usd_per_hour:\n  runpod/MI300X: 2.39\n").unwrap();
        let r = legacy.catalog().get(Substrate::Rental, "runpod", "MI300X").unwrap();
        assert_eq!(r.rate.confidence, RateConfidence::Medium);
        assert!(r.rate.rate_id.starts_with("price-file/"));
    }

    const PROVIDERS: &str = "\
providers:
  - name: matildha
    substrate: rental
    sku: H100
    gpu: H100
    rate_id: matildha/2026-10-24/H100
    source: https://example.test/pricing
    as_of: 2026-10-24
    confidence: unverified
    per_hour: 2.50
";

    const ARM: &str = "\
name: j
budget_usd: 10
quality: {metric: m, direction: lower}
arms:
  - name: a
    kind: gradient
    provider: ssh
    host: h
    cloud: matildha
    hardware: {profile: cuda, gpu: H100}
    est_seconds: 3600
    command: [x]
";

    #[test]
    fn an_arbitrary_provider_is_a_price_entry_and_the_arm_finds_its_row() {
        let p = PriceBook::from_yaml(PROVIDERS).unwrap();
        let job = parse_job(ARM).unwrap();
        let row = p.row_for(&job.arms[0]).unwrap();
        assert_eq!((row.provider.as_str(), row.substrate()), ("matildha", Substrate::Rental));
        assert_eq!(row.rate.confidence, RateConfidence::Unverified);
        assert!(PriceBook::default().row_for(&job.arms[0]).unwrap_err().contains("no rate for matildha/H100"));
    }

    #[test]
    fn local_rows_follow_local_usd_per_hour() {
        let p = PriceBook::from_yaml("local_usd_per_hour: 0.25\n").unwrap();
        assert!((p.local_usd_per_hour() - 0.25).abs() < 1e-12);
        let job = parse_job(
            &ARM.replace("provider: ssh\n    host: h\n    cloud: matildha", "provider: local")
                .replace("cuda, gpu: H100", "cuda, gpu: A100-80GB"),
        )
        .unwrap();
        let row = p.row_for(&job.arms[0]).unwrap();
        assert_eq!(row.substrate(), Substrate::Owned);
        let cpu = parse_job(
            &ARM.replace("provider: ssh\n    host: h\n    cloud: matildha", "provider: local")
                .replace("{profile: cuda, gpu: H100}", "{profile: cpu}"),
        )
        .unwrap();
        assert_eq!(p.row_for(&cpu.arms[0]).unwrap().substrate(), Substrate::Cpu);
    }

    #[test]
    fn the_shipped_example_and_fetched_price_files_load() {
        let dir = format!("{}/jobs", env!("CARGO_MANIFEST_DIR"));
        let p = PriceBook::from_file(Some(&format!("{dir}/prices.example.yaml"))).unwrap();
        assert!(p.catalog().len() > PriceBook::default().catalog().len());
    }
}
