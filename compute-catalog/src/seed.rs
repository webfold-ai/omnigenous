//! Seed rows: only figures already in this repo's history or in the owner's other workspaces, each with its source and
//! read date. Anything fetched from a provider page lives in `webtrainer-harness/prices/` with the URL and the date it
//! was fetched. Nothing here is invented, and a figure that was not confirmed is not `High`.

use crate::catalog::Catalog;
use crate::provider::Provider;
use crate::row::*;
use cost_estimate::{Asset, Minor, RateConfidence, RateRef};

/// Modal, micro-USD per GPU-second. SOURCED from modal.com/pricing, read 2026-10-10 (ptyktos-gpumode docs/COSTS.md,
/// section 2). Re-read on 2026-10-24: every figure below is unchanged (see `prices/fetched-2026-10-24.yaml`).
const MODAL_PER_S: [(&str, i128); 8] =
    [("T4", 164), ("L4", 222), ("A10", 306), ("L40S", 542), ("A100-40GB", 583), ("A100-80GB", 694), ("H100", 1097), ("B200", 1736)];

/// Verda, micro-USD per GPU-hour as (on-demand, spot). SOURCED from verda.com/pricing, read 2026-10-10. STALE: the page
/// read on 2026-10-24 lists H100 SXM5 at 4.515 / 2.258 and A100 80GB at 2.128 / 1.064, so these are kept only for
/// reproducibility of old plans; use `prices/fetched-2026-10-24.yaml` for current figures.
const VERDA_PER_H: [(&str, i128, i128); 5] = [
    ("B200", 7_420_000, 3_710_000),
    ("H100", 3_930_000, 1_960_000),
    ("A100-80GB", 1_890_000, 944_500),
    ("A100-40GB", 1_370_000, 686_500),
    ("L40S", 1_620_000, 811_000),
];

pub const SRC_MODAL: &str = "modal.com/pricing, read 2026-10-10 via ptyktos-gpumode docs/COSTS.md";
pub const SRC_VERDA: &str = "verda.com/pricing, read 2026-10-10 via ptyktos-gpumode docs/COSTS.md";
pub const SEED_AS_OF: &str = "2026-10-10";

/// Modal bills application load time, and 60 s of idle after the last input unless the container is told otherwise.
/// These two figures are ESTIMATES until the first metered run replaces them.
pub const MODAL_STARTUP_S_DEFAULT: f64 = 30.0;
pub const MODAL_IDLE_S: f64 = 2.0;

pub fn modal_row(gpu: &str, per_s: i128) -> PriceRow {
    PriceRow {
        provider: "modal".into(),
        sku: gpu.into(),
        gpu: Some(gpu.into()),
        gpus: 1,
        vcpus: None,
        unit: Unit::Gpu,
        asset: Asset::usd_micro(),
        terms: Terms::Serverless(ServerlessTerms {
            per_h: Some(Minor::new(per_s * 3600)),
            cold_start_s: Some(MODAL_STARTUP_S_DEFAULT),
            idle_tail_s: MODAL_IDLE_S,
            increment_s: 1.0,
            min_billed_s: 0.0,
        }),
        rate: RateRef {
            rate_id: format!("modal/{SEED_AS_OF}/{gpu}"),
            source: SRC_MODAL.into(),
            as_of: SEED_AS_OF.into(),
            confidence: RateConfidence::Medium,
        },
        region: None,
        subprocessor: Provider::Modal.default_subprocessor(),
        notes: vec![
            format!("SYNTHETIC: cold start {MODAL_STARTUP_S_DEFAULT} s and idle tail {MODAL_IDLE_S} s are ESTIMATES until the first metered run"),
            "Modal's default is preemptible; non-preemptible is 3x and region pinning 1.15x to 1.75x (not modelled)".into(),
        ],
    }
}

pub fn verda_row(gpu: &str, on_demand: i128, spot: i128) -> PriceRow {
    PriceRow {
        provider: "verda".into(),
        sku: gpu.into(),
        gpu: Some(gpu.into()),
        gpus: 1,
        vcpus: None,
        unit: Unit::Gpu,
        asset: Asset::usd_micro(),
        terms: Terms::Rental(RentalTerms {
            on_demand_per_h: Some(Minor::new(on_demand)),
            spot_per_h: Some(Minor::new(spot)),
            startup_s: Some(0.0),
            idle_s: 0.0,
            increment_s: None,
            min_billed_s: 0.0,
        }),
        rate: RateRef {
            rate_id: format!("verda/{SEED_AS_OF}/{gpu}"),
            source: SRC_VERDA.into(),
            as_of: SEED_AS_OF.into(),
            confidence: RateConfidence::Medium,
        },
        region: None,
        subprocessor: Provider::Verda.default_subprocessor(),
        notes: vec!["SYNTHETIC: startup 0 s is an assumption, not a measurement".into()],
    }
}

/// The owned-hardware row imported from cost-esg and the unit-economics fixtures. The authoritative owned-hardware
/// rates are cost-esg's (hosting-runtime/crates/cost-esg, `regions/launceston_tas.rs::launceston_aurora`); this is a
/// copy of its numbers as data, not a second model. Confidence is `Low` because the fixture marks
/// `proxmox_primary_vcpu` and `proxmox_primary_gib_ram` low ("Assumption A4-A6"): the guard refuses to spend on it
/// unless told to.
pub fn proxmox_cost_esg_row() -> PriceRow {
    PriceRow {
        provider: "proxmox-tas".into(),
        sku: "cpu".into(),
        gpu: None,
        gpus: 0,
        vcpus: None,
        unit: Unit::Instance,
        asset: Asset::new("AUD", 6).unwrap_or_else(|_| Asset::usd_micro()),
        terms: Terms::Owned(OwnedTerms { basis: Some(OwnedBasis::Chargeback { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) }) }),
        rate: RateRef {
            rate_id: "ue-2026-05-06/proxmox_primary_vcpu+proxmox_primary_gib_ram".into(),
            source: "cost-esg regions/launceston_tas.rs (launceston_aurora) from unit-economics-cli costs.csv @05acde8; electricity from an Aurora Energy bill, Jan to Apr 2026; PegaProx power profile defaults".into(),
            as_of: "2026-10-04".into(),
            confidence: RateConfidence::Low,
        },
        region: None,
        subprocessor: Provider::Proxmox.default_subprocessor(),
        notes: vec![
            "AUD, not USD: a USD job cannot use this row (no FX conversion here)".into(),
            "the authoritative owned-hardware rates are cost-esg's; this row only carries them as data".into(),
            "no accelerator terms: a GPU job on this row has an unknown cost until a price file adds a tcofold node or a flat rate".into(),
            "electricity is not added: the chargeback rates already include power (fixture note: amortised capex + power)".into(),
            "kWh and CO2e of a VM are cost-esg's to compute (launceston_aurora: 0.2389 AUD/kWh, 0.10 kg CO2e/kWh); this row carries only the cost rates".into(),
        ],
    }
}

pub fn builtin() -> Catalog {
    let mut c = Catalog::new();
    for (g, p) in MODAL_PER_S {
        c.insert(modal_row(g, p));
    }
    for (g, od, spot) in VERDA_PER_H {
        c.insert(verda_row(g, od, spot));
    }
    c.insert(proxmox_cost_esg_row());
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_rows_are_unique_sourced_and_never_high() {
        let c = builtin();
        assert_eq!(c.len(), 8 + 5 + 1);
        for r in c.rows() {
            assert!(!r.rate.source.is_empty() && !r.rate.rate_id.is_empty());
            assert_ne!(r.rate.confidence, RateConfidence::High, "{}: the seed was not re-fetched by this crate", r.label());
        }
        assert_eq!(c.get(Substrate::Serverless, "modal", "H100").unwrap().rate.rate_id, "modal/2026-10-10/H100");
    }

    #[test]
    fn the_cost_esg_row_is_low_confidence_and_aud() {
        let r = proxmox_cost_esg_row();
        assert_eq!(r.rate.confidence, RateConfidence::Low);
        assert_eq!(r.asset.label(), "AUD/6");
        assert!(!r.rate.confidence.may_price());
    }
}
