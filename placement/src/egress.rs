//! Egress cost and time between the clouds two tasks run on.
//!
//! Adapted from SkyPilot (Apache-2.0), commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23):
//! `sky/optimizer.py` (`_egress_cost`, `_egress_time`, `_egress_cost_or_time`, `_get_egress_info`),
//! `sky/clouds/aws.py` `get_egress_cost` (line 702) and `sky/clouds/gcp.py` `get_egress_cost` (line 409). Rust port,
//! modified: money is integer micro-USD (rounded half to even once, at the end); a cloud with no schedule is UNKNOWN
//! rather than free; the clouds are provider names from the catalog.
//!
//! The two numeric schedules are SkyPilot's own constants, labelled by upstream as US-East-only and blind to
//! cumulative monthly usage (docs/research/skypilot.md risk 5). They are kept for faithfulness and as a sanity check,
//! not as truth: re-verify against the provider pages before relying on them. [`EgressSchedule::AwsUsEast2`] also keeps
//! an upstream quirk on purpose: after the 50 TiB band is subtracted, the remainder is run through the 10 TiB band, so
//! between 50 and 60 TiB the first 50 TiB are not charged.

use compute_catalog::{Catalog, Terms};
use cost_estimate::{Asset, Minor};

/// `_egress_time`: "10Gbps is close to the average of observed b/w from S3 (us-west,east-2) to GCS us-central1".
pub const DEFAULT_BANDWIDTH_GBPS: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EgressSchedule {
    /// Moving data out costs nothing (an owned machine, or a provider that says so).
    Free,
    /// A flat rate per GB (GiB for catalog-derived rates), micro-USD.
    FlatPerGb(Minor),
    /// SkyPilot's AWS schedule: "egress from US East (Ohio)", USD per GB.
    AwsUsEast2,
    /// SkyPilot's GCP schedule: "egress to worldwide (excl. China, Australia)", rate chosen by total volume.
    GcpWorldwide,
}

fn usd_micro(usd: f64) -> Minor {
    Minor::from_f64_half_even(usd * 1e6).unwrap_or(Minor::ZERO)
}

impl EgressSchedule {
    /// Cost of moving `gb` gigabytes out, micro-USD.
    pub fn cost(&self, gb: f64) -> Minor {
        match *self {
            EgressSchedule::Free => Minor::ZERO,
            EgressSchedule::FlatPerGb(rate) => Minor::from_f64_half_even(rate.to_f64_lossy() * gb).unwrap_or(Minor::ZERO),
            EgressSchedule::AwsUsEast2 => {
                let mut g = gb;
                if g > 150.0 * 1024.0 {
                    return usd_micro(0.05 * g);
                }
                let mut cost = 0.0;
                if g >= 50.0 * 1024.0 {
                    cost += (g - 50.0 * 1024.0) * 0.07;
                    g -= 50.0 * 1024.0;
                }
                if g >= 10.0 * 1024.0 {
                    cost += (g - 10.0 * 1024.0) * 0.085;
                    g -= 10.0 * 1024.0;
                }
                if g > 1.0 {
                    cost += (g - 1.0) * 0.09;
                }
                usd_micro(cost)
            }
            EgressSchedule::GcpWorldwide => usd_micro(if gb <= 1024.0 {
                0.12 * gb
            } else if gb <= 1024.0 * 10.0 {
                0.11 * gb
            } else {
                0.08 * gb
            }),
        }
    }
}

/// Egress schedules by provider, and the bandwidth between clouds.
#[derive(Clone, Debug)]
pub struct EgressTable {
    schedules: Vec<(String, EgressSchedule)>,
    pub bandwidth_gbps: f64,
}

impl Default for EgressTable {
    /// SkyPilot's two schedules for `aws` and `gcp`, and `local`/`proxmox`-style owned machines are not listed (so they
    /// are unknown, not free, unless the caller adds them).
    fn default() -> Self {
        EgressTable {
            schedules: vec![("aws".into(), EgressSchedule::AwsUsEast2), ("gcp".into(), EgressSchedule::GcpWorldwide)],
            bandwidth_gbps: DEFAULT_BANDWIDTH_GBPS,
        }
    }
}

impl EgressTable {
    pub fn empty() -> EgressTable {
        EgressTable { schedules: vec![], bandwidth_gbps: DEFAULT_BANDWIDTH_GBPS }
    }

    /// Adds or replaces a provider's schedule.
    pub fn set(&mut self, provider: &str, s: EgressSchedule) {
        match self.schedules.iter_mut().find(|(p, _)| p == provider) {
            Some(slot) => slot.1 = s,
            None => self.schedules.push((provider.to_string(), s)),
        }
    }

    pub fn get(&self, provider: &str) -> Option<EgressSchedule> {
        self.schedules.iter().find(|(p, _)| p == provider).map(|(_, s)| *s)
    }

    /// Adds a flat per-GiB schedule for every provider whose VM rows state `egress_per_gib` in USD micro (the first row
    /// wins, so the result does not depend on later rows). Rows in another asset are skipped: no FX here.
    pub fn with_catalog(mut self, catalog: &Catalog) -> EgressTable {
        let usd = Asset::usd_micro();
        for row in catalog.rows() {
            if let Terms::Vm(v) = &row.terms {
                if let (Some(rate), true) = (v.egress_per_gib, row.asset == usd) {
                    if self.get(&row.provider).is_none() {
                        self.set(&row.provider, EgressSchedule::FlatPerGb(rate));
                    }
                }
            }
        }
        self
    }

    /// Cost of moving `gb` from `src` to `dst`. Same cloud is free; a different cloud costs the SOURCE's egress; a
    /// source with no schedule is `None` (unknown). Zero bytes cost nothing even from an unknown source.
    pub fn cost(&self, src: &str, dst: &str, gb: f64) -> Option<Minor> {
        if src == dst || gb <= 0.0 {
            return Some(Minor::ZERO);
        }
        self.get(src).map(|s| s.cost(gb))
    }

    /// `_egress_time`: `gb * 8 / bandwidth` seconds between different clouds, 0 within one.
    pub fn time_s(&self, src: &str, dst: &str, gb: f64) -> f64 {
        if src == dst || gb <= 0.0 {
            0.0
        } else {
            gb * 8.0 / self.bandwidth_gbps
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compute_catalog::{PriceRow, Provider, Subprocessor, VmTerms};
    use cost_estimate::{RateConfidence, RateRef};

    // Golden vectors: the formulas in sky/clouds/aws.py:702 and sky/clouds/gcp.py:409, evaluated by hand on the inputs
    // below (USD x 1e6, half to even). They are SkyPilot's arithmetic, not provider prices.
    #[test]
    fn aws_schedule_matches_the_upstream_function() {
        let aws = EgressSchedule::AwsUsEast2;
        assert_eq!(aws.cost(0.5), Minor::ZERO, "<= 1 GB is free");
        assert_eq!(aws.cost(1.0), Minor::ZERO);
        assert_eq!(aws.cost(100.0), Minor::new(8_910_000), "(100 - 1) x 0.09 = 8.91");
        // 20 TiB: 10 TiB band: (20480 - 10240) x 0.085 = 870.4; then g = 10240: (10240 - 1) x 0.09 = 921.51.
        assert_eq!(aws.cost(20.0 * 1024.0), Minor::new(1_791_910_000));
        // Above 150 TiB the whole volume is one flat 0.05.
        assert_eq!(aws.cost(200.0 * 1024.0), Minor::new(10_240_000_000));
        // The upstream quirk, pinned: 60 TiB charges only the 10 TiB left after the 50 TiB band, at 0.07 (716.8) plus
        // the 0.085 band on what remains (0 GB) -- the first 50 TiB are never charged.
        assert_eq!(aws.cost(60.0 * 1024.0), Minor::new(716_800_000));
    }

    #[test]
    fn gcp_schedule_matches_the_upstream_function() {
        let gcp = EgressSchedule::GcpWorldwide;
        assert_eq!(gcp.cost(100.0), Minor::new(12_000_000));
        assert_eq!(gcp.cost(1024.0), Minor::new(122_880_000), "<= 1024 GB: 0.12 / GB");
        assert_eq!(gcp.cost(2048.0), Minor::new(225_280_000), "<= 10240 GB: 0.11 / GB on the whole volume");
        assert_eq!(gcp.cost(20_480.0), Minor::new(1_638_400_000), "above: 0.08 / GB");
        assert_eq!(EgressSchedule::Free.cost(1e9), Minor::ZERO);
        assert_eq!(EgressSchedule::FlatPerGb(Minor::new(10_000)).cost(250.0), Minor::new(2_500_000));
    }

    #[test]
    fn same_cloud_is_free_and_an_unlisted_source_is_unknown_not_free() {
        let t = EgressTable::default();
        assert_eq!(t.cost("aws", "aws", 500.0), Some(Minor::ZERO));
        assert_eq!(t.cost("aws", "gcp", 100.0), Some(Minor::new(8_910_000)), "the source cloud's schedule applies");
        assert_eq!(t.cost("gcp", "aws", 100.0), Some(Minor::new(12_000_000)));
        assert_eq!(t.cost("verda", "aws", 100.0), None);
        assert_eq!(t.cost("verda", "aws", 0.0), Some(Minor::ZERO));
        assert_eq!(t.time_s("aws", "aws", 100.0), 0.0);
        assert_eq!(t.time_s("aws", "gcp", 100.0), 80.0, "100 GB x 8 / 10 Gbps");
        assert_eq!(t.time_s("verda", "aws", 0.0), 0.0);
    }

    #[test]
    fn catalog_vm_rows_contribute_flat_schedules_once() {
        let mut c = Catalog::new();
        let mk = |sku: &str, per_gib: i128| PriceRow {
            provider: "do".into(),
            sku: sku.into(),
            gpu: None,
            gpus: 0,
            vcpus: Some(2),
            unit: compute_catalog::Unit::Instance,
            asset: Asset::usd_micro(),
            terms: Terms::Vm(VmTerms {
                per_h: Some(Minor::new(1)),
                provision_s: None,
                increment_s: 1.0,
                min_billed_s: 0.0,
                min_charge: None,
                egress_per_gib: Some(Minor::new(per_gib)),
                free_egress_gib: 0.0,
            }),
            rate: RateRef {
                rate_id: format!("do/{sku}"),
                source: "t".into(),
                as_of: "2026-10-24".into(),
                confidence: RateConfidence::High,
            },
            notes: vec![],
            region: None,
            subprocessor: Provider::from_name("do").default_subprocessor(),
        };
        c.insert(mk("a", 10_000));
        c.insert(mk("b", 99_000));
        let t = EgressTable::default().with_catalog(&c);
        assert_eq!(t.get("do"), Some(EgressSchedule::FlatPerGb(Minor::new(10_000))), "the first row wins");
        assert_eq!(t.cost("do", "aws", 10.0), Some(Minor::new(100_000)));
        assert_eq!(Subprocessor::Unknown.label(), "unknown");
    }
}
