//! The usage-event shape of a finished run: what OpenMeter would ingest, and the worst-case figure a funding check
//! would be handed. This module only BUILDS the value (the types are `cost_estimate::usage`). It posts nothing, writes no
//! balance and sends no event: the metering path and the ledger are the platform's (`docs/substrates.md`, "Money stack
//! integration").
//!
//! Meters are physical units (RFC 0012: no currency amount is ever a meter): GPU-seconds or vCPU-seconds, milli-kWh, grams
//! CO2e, bytes. A reading that is not known produces no event, never a zero. The billable key comes from the record's
//! operation id (job, arm, seed, harness commit), so a retried run keeps its keys. Money appears only as
//! `worst_case_cost`, on the cost side, in minor units with its asset.

use crate::costmodel::{safety_milli, SAFETY_FACTOR};
use crate::record::RunRecord;
use crate::Res;
use compute_catalog::worst_case_bound;
use cost_estimate::{Meter, Money, UsageRecord};

/// `tenant` is the payer. `vcpus` and `egress_bytes` are what the spec says about the arm (a record does not repeat them);
/// `kg_co2e_per_kwh` is the grid factor of the place that ran it, if known.
pub fn usage_for(
    r: &RunRecord,
    tenant: &str,
    vcpus: Option<u32>,
    egress_bytes: Option<u64>,
    kg_co2e_per_kwh: Option<f64>,
) -> Res<UsageRecord> {
    let op = r.operation_id.as_deref().ok_or("usage: the record has no operation id (a schema-1 record cannot be keyed)")?;
    let worst = r.prediction.as_ref().and_then(|p| {
        let bound = worst_case_bound(&p.estimate, safety_milli(SAFETY_FACTOR))?;
        Some(Money { asset: p.estimate.cost.as_ref()?.asset.clone(), amount: bound })
    });
    let mut u = UsageRecord::new(tenant, op, &r.arm, worst);
    if r.gpu.is_some() {
        u.push(Meter::GpuSeconds, Some(r.in_container_s * r.gpu_count as f64))?;
    } else {
        u.push(Meter::CpuSeconds, vcpus.map(|v| f64::from(v) * r.in_container_s))?;
    }
    let kwh = r.energy.as_ref().filter(|e| e.is_measured()).map(|e| e.kwh());
    u.push(Meter::EnergyKwhMilli, kwh.map(|k| k * 1000.0))?;
    u.push(Meter::CarbonGCo2e, kwh.zip(kg_co2e_per_kwh).map(|(k, g)| k * g * 1000.0))?;
    u.push(Meter::NetworkEgressBytes, egress_bytes.map(|b| b as f64))?;
    Ok(u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{operation_id, Prediction};
    use cost_estimate::{Asset, EnergyRecord, Minor};

    fn run(seed: i64, secs: f64) -> RunRecord {
        let mut r = RunRecord::v2("j", "grad", "gradient", seed);
        r.gpu = Some("H100".into());
        r.gpu_count = 2;
        r.started_at = format!("2026-10-24T00:00:0{seed}.000000Z");
        r.in_container_s = secs;
        r.operation_id = Some(operation_id("j", "grad", 1, Some("abc")));
        r.set_metered(Some(Money { asset: Asset::usd_micro(), amount: Minor::new(1_234_567) }));
        r.seal("log")
    }

    #[test]
    fn gpu_runs_emit_gpu_seconds_as_an_integer_and_unknowns_emit_nothing() {
        let u = usage_for(&run(1, 100.4), "tenant-1", None, None, None).unwrap();
        assert_eq!(u.events.len(), 1);
        assert_eq!((u.events[0].meter, u.events[0].quantity), (Meter::GpuSeconds, 201), "2 GPUs x 100.4 s = 200.8 -> 201");
        assert_eq!(u.subject, "tenant-1");
        assert!(u.worst_case_cost.is_none(), "no prediction, so no worst case: unknown, not zero");
    }

    #[test]
    fn billable_keys_survive_a_retry_with_different_timings_and_record_ids() {
        let (a, b) = (run(1, 100.0), run(2, 250.0));
        assert_ne!(a.id, b.id, "the retry is a different record");
        let (ua, ub) = (usage_for(&a, "t", None, None, None).unwrap(), usage_for(&b, "t", None, None, None).unwrap());
        assert_eq!(ua.events[0].billable_key, ub.events[0].billable_key, "same operation, same key: the retry bills once");
        let other_seed = {
            let mut r = run(1, 100.0);
            r.operation_id = Some(operation_id("j", "grad", 2, Some("abc")));
            usage_for(&r.seal("log"), "t", None, None, None).unwrap()
        };
        assert_ne!(ua.events[0].billable_key, other_seed.events[0].billable_key);
    }

    #[test]
    fn energy_carbon_and_egress_appear_only_when_known_and_every_meter_is_a_physical_unit() {
        let mut r = run(1, 3600.0);
        r.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 3600.0, 1.5 * 3.6e6).unwrap());
        let r = r.seal("log");
        let u = usage_for(&r, "t", None, Some(2_000_000_000), Some(0.1)).unwrap();
        let q = |m: Meter| u.events.iter().find(|e| e.meter == m).map(|e| e.quantity);
        assert_eq!(
            (q(Meter::EnergyKwhMilli), q(Meter::CarbonGCo2e), q(Meter::NetworkEgressBytes)),
            (Some(1500), Some(150), Some(2_000_000_000))
        );
        let no_grid = usage_for(&r, "t", None, None, None).unwrap();
        assert!(no_grid.events.iter().all(|e| e.meter != Meter::CarbonGCo2e && e.meter != Meter::NetworkEgressBytes));
        for e in &u.events {
            assert!(["compute.gpu_seconds", "compute.cpu_seconds", "energy.kwh_milli", "carbon.g_co2e", "network.egress_bytes"]
                .contains(&e.meter.name()));
            assert!(!e.meter.name().contains("usd") && !e.meter.name().contains("cost"), "a currency amount is never a meter");
        }
    }

    #[test]
    fn cpu_runs_need_vcpus_and_the_worst_case_comes_from_the_frozen_prediction() {
        let mut r = RunRecord::v2("j", "fold", "fold", 0);
        r.operation_id = Some("op".into());
        r.in_container_s = 10.0;
        let est = crate::costmodel::declared_time(
            Some(10.0),
            None,
            cost_estimate::Subject { substrate: None, provider: "l".into(), sku: "cpu".into(), hardware: "cpu".into(), count: 1 },
        );
        let mut est = est;
        est.cost = Some(cost_estimate::CostBand::new(Asset::usd_micro(), Minor::new(1000), Minor::new(2000), Minor::new(3000)).unwrap());
        r.prediction = Some(Prediction { estimate: est, frozen_at: "2026-10-24T00:00:00.000000Z".into() });
        let r = r.seal("log");
        assert!(usage_for(&r, "t", None, None, None).unwrap().events.is_empty(), "no vcpus, no cpu_seconds");
        let u = usage_for(&r, "t", Some(4), None, None).unwrap();
        assert_eq!((u.events[0].meter, u.events[0].quantity), (Meter::CpuSeconds, 40));
        // Uncalibrated: max(hi, p50 x 1.5) = max(3000, 3000) = 3000.
        let w = u.worst_case_cost.unwrap();
        assert_eq!((w.amount.minor(), w.asset.label()), (3000, "USD/6".to_string()));
    }

    #[test]
    fn a_schema_1_record_cannot_be_keyed() {
        let mut r = run(1, 1.0);
        r.operation_id = None;
        assert!(usage_for(&r.seal("log"), "t", None, None, None).unwrap_err().contains("operation id"));
    }
}
