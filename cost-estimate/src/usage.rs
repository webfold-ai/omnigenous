//! The output shape that usage metering and the funding check would consume. This crate only DEFINES it:
//! there is no OpenMeter client, no ledger posting, no balance read and no emission here (see
//! `docs/substrates.md`, "Money stack integration", for the mapping).
//!
//! * [`UsageEvent`]: one meter reading for one run of one arm, an integer quantity, a billable key.
//! * [`UsageRecord`]: the run's events plus `worst_case_cost`, the upper bound in minor units that a caller can hand
//!   to the payer's spend check (payments-governance, ADR-0008) before the run is allowed to start.
//!
//! Billable key (ADR-0004): derived from the operation identity, stable across retries, no timestamp. It is the
//! sha256 of `domain 0x00 operation_id 0x00 arm 0x00 meter`. A meter whose value is unknown has no event; it is never
//! emitted as zero.

use crate::money::{Asset, Minor, Money};
use crate::wire::{arr, i, obj, s, TermExt, T};
use crate::{sha256_hex, Res};

pub const KEY_DOMAIN: &str = "ptyk-webtrain-usage:v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Meter {
    /// GPU count times seconds.
    GpuSeconds,
    /// vCPU count times seconds.
    CpuSeconds,
    /// Thousandths of a kWh (watt-hours).
    EnergyKwhMilli,
    /// Grams of CO2-equivalent.
    CarbonGCo2e,
    /// Bytes leaving the provider.
    NetworkEgressBytes,
}

impl Meter {
    pub fn name(self) -> &'static str {
        match self {
            Meter::GpuSeconds => "compute.gpu_seconds",
            Meter::CpuSeconds => "compute.cpu_seconds",
            Meter::EnergyKwhMilli => "energy.kwh_milli",
            Meter::CarbonGCo2e => "carbon.g_co2e",
            Meter::NetworkEgressBytes => "network.egress_bytes",
        }
    }
}

/// Stable across retries of one operation: the same `(operation_id, arm, meter)` always gives the same key.
pub fn billable_key(operation_id: &str, arm: &str, meter: Meter) -> String {
    sha256_hex(format!("{KEY_DOMAIN}\0{operation_id}\0{arm}\0{}", meter.name()).as_bytes())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageEvent {
    /// The payer: a tenant or agent-payer id. Never derived from a path or a hostname.
    pub subject: String,
    pub meter: Meter,
    /// Integer quantity in the meter's unit. Non-negative.
    pub quantity: i64,
    pub billable_key: String,
}

impl UsageEvent {
    pub fn new(subject: &str, operation_id: &str, arm: &str, meter: Meter, quantity: i64) -> Res<UsageEvent> {
        if subject.is_empty() || operation_id.is_empty() {
            return Err("usage event: subject and operation id are required".into());
        }
        if quantity < 0 {
            return Err("usage event: quantity must be >= 0".into());
        }
        Ok(UsageEvent { subject: subject.to_string(), meter, quantity, billable_key: billable_key(operation_id, arm, meter) })
    }

    pub fn to_term(&self) -> T {
        obj()
            .with("subject", s(&self.subject))
            .with("meter", s(self.meter.name()))
            .with("quantity", i(self.quantity))
            .with("billable_key", s(&self.billable_key))
    }
}

/// One run's usage plus the money a funding check needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageRecord {
    pub subject: String,
    pub operation_id: String,
    pub arm: String,
    pub events: Vec<UsageEvent>,
    /// Upper bound of the run's cost in minor units (the guard's bound), or `None` when the cost is unknown.
    /// `None` means "do not fund": an unknown cost is never offered to a spend check as zero.
    pub worst_case_cost: Option<Money>,
}

impl UsageRecord {
    pub fn new(subject: &str, operation_id: &str, arm: &str, worst_case_cost: Option<Money>) -> UsageRecord {
        UsageRecord {
            subject: subject.to_string(),
            operation_id: operation_id.to_string(),
            arm: arm.to_string(),
            events: vec![],
            worst_case_cost,
        }
    }

    /// Adds a reading when it is known; an unknown reading adds nothing. Fractions round half to even.
    pub fn push(&mut self, meter: Meter, quantity: Option<f64>) -> Res<()> {
        let Some(q) = quantity else { return Ok(()) };
        let q = Minor::from_f64_half_even(q)?.minor();
        let q = i64::try_from(q).map_err(|_| format!("{}: quantity out of range", meter.name()))?;
        self.events.push(UsageEvent::new(&self.subject, &self.operation_id, &self.arm, meter, q)?);
        Ok(())
    }

    pub fn to_term(&self) -> T {
        let cost = match &self.worst_case_cost {
            None => T::Nb,
            Some(m) => obj().with("asset", s(m.asset.label())).with("minor", s(m.amount.minor().to_string())),
        };
        obj()
            .with("subject", s(&self.subject))
            .with("operation_id", s(&self.operation_id))
            .with("arm", s(&self.arm))
            .with("events", arr(self.events.iter().map(UsageEvent::to_term).collect()))
            .with("worst_case_cost", cost)
    }
}

/// Convenience for tests and callers: money in an asset.
pub fn money(asset: &Asset, minor: i128) -> Money {
    Money { asset: asset.clone(), amount: Minor::new(minor) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::canonical;

    #[test]
    fn key_is_stable_and_distinguishes_every_input() {
        let k = billable_key("op-1", "fold", Meter::GpuSeconds);
        assert_eq!(k, billable_key("op-1", "fold", Meter::GpuSeconds), "a retry gets the same key");
        assert_eq!(k.len(), 64);
        assert_ne!(k, billable_key("op-2", "fold", Meter::GpuSeconds));
        assert_ne!(k, billable_key("op-1", "grad", Meter::GpuSeconds));
        assert_ne!(k, billable_key("op-1", "fold", Meter::CpuSeconds));
        // The separator stops ("ab","c") colliding with ("a","bc").
        assert_ne!(billable_key("ab", "c", Meter::GpuSeconds), billable_key("a", "bc", Meter::GpuSeconds));
    }

    #[test]
    fn key_has_no_timestamp_and_is_pinned() {
        let want = sha256_hex(b"ptyk-webtrain-usage:v1\0op\0arm\0energy.kwh_milli");
        assert_eq!(billable_key("op", "arm", Meter::EnergyKwhMilli), want);
    }

    #[test]
    fn unknown_readings_emit_nothing_and_known_ones_are_integers() {
        let mut u = UsageRecord::new("tenant-1", "op", "arm", Some(money(&Asset::usd_micro(), 1_500_000)));
        u.push(Meter::GpuSeconds, Some(1000.4)).unwrap();
        u.push(Meter::EnergyKwhMilli, None).unwrap();
        u.push(Meter::CarbonGCo2e, Some(2.5)).unwrap();
        assert_eq!(u.events.len(), 2);
        assert_eq!((u.events[0].quantity, u.events[1].quantity), (1000, 2), "half to even: 2.5 -> 2");
        assert!(u.push(Meter::NetworkEgressBytes, Some(-1.0)).is_err());
        assert!(u.push(Meter::NetworkEgressBytes, Some(f64::NAN)).is_err());
        let json = canonical(&u.to_term());
        assert!(json.contains("\"worst_case_cost\":{\"asset\":\"USD/6\",\"minor\":\"1500000\"}"), "{json}");
        assert!(json.contains("\"meter\":\"compute.gpu_seconds\"") && json.contains("\"quantity\":1000"));
    }

    #[test]
    fn unknown_worst_case_is_null_not_zero() {
        let u = UsageRecord::new("t", "op", "a", None);
        assert!(canonical(&u.to_term()).contains("\"worst_case_cost\":null"));
        assert!(UsageEvent::new("", "op", "a", Meter::GpuSeconds, 1).is_err());
    }
}
