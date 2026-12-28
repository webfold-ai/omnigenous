//! Supplemental energy evidence columns for a future FOCUS 1.5 read-side join.
//!
//! FOCUS Cost and Usage concerns provider-charged SKU consumption. Physical
//! energy is not assumed to be that SKU's ConsumedQuantity. The custom-column
//! naming convention is documented at
//! https://focus.finops.org/docs/specification/v1-5/attributes/custom-column-handling/
//! and the usage feature at
//! https://focus.finops.org/docs/specification/v1-5/features/resource-usage/.
//! This output is only an extension object; it is NOT a conforming standalone
//! Cost and Usage row. It never constructs charge periods, price, currency,
//! costs, carbon, rated usage, invoices, or billing events.

use crate::aggregation::{identity, AggregateQuality, AggregationFailure, EnergySource, QualifiedEnergyTotal, ReviewedEnergyRoster};
use crate::device::Sharing;
use crate::record::{esc, num, EnergyReport};

/// Metadata of immutable source bytes independently verified by the caller.
///
/// The digest is lowercase SHA-256. These fields must bind the same source,
/// scope, inventory and exact collection interval as the qualified report.
/// This module checks equality; it does not fetch, hash, authenticate or
/// authorize the external evidence represented by these references.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyEvidenceRef<'a> {
    pub source: EnergySource<'a>,
    pub inventory_ref: &'a str,
    pub start_unix_ns: u64,
    pub end_unix_ns: u64,
    pub wall_s: f64,
    pub content_sha256: &'a str,
}

/// Independently reviewed full-scope attribution bound to this exact evidence.
/// It is never inferred from a hostname, sensor name, billing account, or lease.
/// It cannot allocate energy among tenants, services or regions. The caller
/// must verify the mapping's authority before constructing this input.
#[derive(Clone, Copy, Debug)]
pub struct ReviewedUsageAttribution<'a> {
    pub evidence: EnergyEvidenceRef<'a>,
    pub review_ref: &'a str,
    pub tenant_id: Option<&'a str>,
    pub service_id: Option<&'a str>,
    pub region_id: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageExportError {
    Aggregation(AggregationFailure),
    InvalidEvidenceDigest,
    EvidenceMismatch,
    AttributionMismatch,
    UnqualifiedTenantAttribution,
    UnrepresentableEnergyConversion,
}

/// An extension-only snapshot borrowing the qualified report and roster.
/// The downstream read-side join must retain and independently verify evidence;
/// this object is not a grant, an allocation, or a transaction identifier.
#[derive(Debug)]
pub struct EnergyUsageExtension<'a> {
    qualified: QualifiedEnergyTotal<'a>,
    evidence: EnergyEvidenceRef<'a>,
    attribution: Option<ReviewedUsageAttribution<'a>>,
    kilowatt_hours: f64,
}

fn sha256_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl EnergyReport {
    /// Project only a qualified complete report. No numeric extension exists
    /// for incomplete/overlapping/unknown source coverage.
    pub fn focus_usage_extension<'a>(
        &'a self,
        observed_source: EnergySource<'_>,
        roster: &'a ReviewedEnergyRoster<'a>,
        evidence: EnergyEvidenceRef<'a>,
        attribution: Option<ReviewedUsageAttribution<'a>>,
    ) -> Result<EnergyUsageExtension<'a>, UsageExportError> {
        let qualified = self.qualify_total(observed_source, roster).map_err(UsageExportError::Aggregation)?;
        EnergyUsageExtension::from_qualified(qualified, evidence, attribution)
    }
}

impl<'a> EnergyUsageExtension<'a> {
    fn from_qualified(
        qualified: QualifiedEnergyTotal<'a>,
        evidence: EnergyEvidenceRef<'a>,
        attribution: Option<ReviewedUsageAttribution<'a>>,
    ) -> Result<Self, UsageExportError> {
        use UsageExportError::*;
        if !sha256_digest(evidence.content_sha256) {
            return Err(InvalidEvidenceDigest);
        }
        let roster = qualified.roster();
        if evidence.source != roster.source
            || evidence.inventory_ref != roster.inventory_ref
            || evidence.start_unix_ns != roster.start_unix_ns
            || evidence.end_unix_ns != roster.end_unix_ns
            || evidence.wall_s != roster.wall_s
        {
            return Err(EvidenceMismatch);
        }
        if let Some(a) = attribution {
            let ids = [a.tenant_id, a.service_id, a.region_id];
            if a.evidence != evidence
                || !identity(a.review_ref)
                || ids.iter().all(Option::is_none)
                || ids.into_iter().flatten().any(|id| !identity(id))
            {
                return Err(AttributionMismatch);
            }
            if a.tenant_id.is_some() && qualified.measurement().devices.iter().any(|d| d.sharing != Sharing::Exclusive) {
                // Physical device attribution cannot establish tenant energy
                // from shared sensors. No inferred allocation.
                return Err(UnqualifiedTenantAttribution);
            }
        }
        let kilowatt_hours = qualified.joules() / cost_estimate::energy::JOULES_PER_KWH;
        if !kilowatt_hours.is_finite() || (qualified.joules() > 0.0 && kilowatt_hours == 0.0) {
            return Err(UnrepresentableEnergyConversion);
        }
        Ok(Self { qualified, evidence, attribution, kilowatt_hours })
    }

    /// Energy in canonical SI Joules; see quality for sampled estimates.
    pub fn joules(&self) -> f64 {
        self.qualified.joules()
    }
    /// Same quantity in kWh, not a pricing unit or charge quantity.
    pub fn kilowatt_hours(&self) -> f64 {
        self.kilowatt_hours
    }
    pub fn quality(&self) -> AggregateQuality {
        self.qualified.quality()
    }

    /// Fixed custom-column JSON object, not a FOCUS billing record.
    ///
    /// UTC bounds are exact Unix-epoch nanoseconds in decimal STRINGS so no
    /// JavaScript/float client rounds them. These are explicit source-coordinate
    /// strings, not FOCUS DateTime columns or ChargePeriodStart/End. Any future
    /// DateTime mapping must retain original nanoseconds and independently
    /// reconcile the financial row's charge period.
    pub fn to_json(&self) -> String {
        let a = self.attribution;
        let optional = |v: Option<&str>| v.map_or_else(|| "null".into(), esc);
        let quality = match self.quality() {
            AggregateQuality::CounterDelta => "counter_delta",
            AggregateQuality::SampledEstimate => "sampled_estimate",
        };
        let columns = [
            ("x_EnergyJoules", num(self.joules())),
            ("x_EnergyKilowattHours", num(self.kilowatt_hours())),
            ("x_EnergyQuality", esc(quality)),
            ("x_EnergyStartUnixNanoseconds", esc(&self.evidence.start_unix_ns.to_string())),
            ("x_EnergyEndUnixNanoseconds", esc(&self.evidence.end_unix_ns.to_string())),
            ("x_EnergyElapsedSeconds", num(self.evidence.wall_s)),
            ("x_EnergyScopeId", esc(self.evidence.source.scope_id)),
            ("x_EnergySourceId", esc(self.evidence.source.source_id)),
            ("x_EnergySourceRevision", esc(self.evidence.source.source_revision)),
            ("x_EnergyInventoryReference", esc(self.evidence.inventory_ref)),
            ("x_EnergyEvidenceDigest", esc(self.evidence.content_sha256)),
            ("x_EnergyEvidenceDigestAlgorithm", esc("SHA-256")),
            ("x_EnergyTenantId", optional(a.and_then(|v| v.tenant_id))),
            ("x_EnergyServiceId", optional(a.and_then(|v| v.service_id))),
            ("x_EnergyRegionId", optional(a.and_then(|v| v.region_id))),
            ("x_EnergyAttributionReviewReference", optional(a.map(|v| v.review_ref))),
        ];
        format!("{{{}}}", columns.into_iter().map(|(name, value)| format!("{}:{value}", esc(name))).collect::<Vec<_>>().join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregation::ExpectedEnergyDevice;
    use crate::device::{DeviceKind, Method, Scope};
    use crate::window::{DeviceEnergy, Measurement};

    const SOURCE: EnergySource<'static> = EnergySource { scope_id: "scope-fixture", source_id: "meter-fixture", source_revision: "r1" };
    const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const START: u64 = 1_800_000_000_000_000_001;
    const END: u64 = START + 4_000_000_000;
    fn expected(sharing: Sharing) -> ExpectedEnergyDevice<'static> {
        ExpectedEnergyDevice {
            id: "fixture-device",
            kind: DeviceKind::Gpu,
            scope: Scope::Gpu,
            sharing,
            physical_domains: &["fixture-leaf"],
        }
    }
    fn roster<'a>(devices: &'a [ExpectedEnergyDevice<'a>]) -> ReviewedEnergyRoster<'a> {
        ReviewedEnergyRoster {
            source: SOURCE,
            inventory_ref: "inventory-fixture",
            start_unix_ns: START,
            end_unix_ns: END,
            wall_s: 4.0,
            devices,
        }
    }
    fn evidence() -> EnergyEvidenceRef<'static> {
        EnergyEvidenceRef {
            source: SOURCE,
            inventory_ref: "inventory-fixture",
            start_unix_ns: START,
            end_unix_ns: END,
            wall_s: 4.0,
            content_sha256: DIGEST,
        }
    }
    fn report(sharing: Sharing) -> EnergyReport {
        let device = DeviceEnergy {
            id: "fixture-device".into(),
            name: "fixture-device".into(),
            kind: DeviceKind::Gpu,
            scope: Scope::Gpu,
            sharing,
            method: Some(Method::NvmlTotalEnergy),
            joules: Some(3_600.0),
            raw_start: Some(0),
            raw_end: Some(1),
            wraps: 0,
            counter_reset: false,
            counter_trusted: true,
            update_period_ms: None,
            power_coverage: None,
            flags: vec![],
        };
        EnergyReport::new(Measurement { start_unix_ns: START, end_unix_ns: END, wall_s: 4.0, devices: vec![device] })
    }
    #[test]
    fn extension_uses_exact_coordinates_and_only_custom_columns() {
        let expected = [expected(Sharing::Exclusive)];
        let r = roster(&expected);
        let report = report(Sharing::Exclusive);
        let ext = report.focus_usage_extension(SOURCE, &r, evidence(), None).unwrap();
        assert_eq!((ext.joules(), ext.kilowatt_hours(), ext.quality()), (3_600.0, 0.001, AggregateQuality::CounterDelta));
        let json = ext.to_json();
        assert!(json.contains("\"x_EnergyStartUnixNanoseconds\":\"1800000000000000001\""));
        assert!(json.contains("\"x_EnergyEndUnixNanoseconds\":\"1800000004000000001\""));
        assert!(json.contains("\"x_EnergyQuality\":\"counter_delta\""));
        for field in ["TenantId", "ServiceId", "RegionId", "AttributionReviewReference"] {
            assert!(json.contains(&format!("\"x_Energy{field}\":null")));
        }
        for forbidden in ["ConsumedQuantity", "ConsumedUnit", "ChargePeriod", "BilledCost", "Carbon", "PricingQuantity"] {
            assert!(!json.contains(forbidden));
        }
    }

    #[test]
    fn source_digest_and_optional_attribution_bind_exact_evidence() {
        let expected = [expected(Sharing::Exclusive)];
        let r = roster(&expected);
        let report = report(Sharing::Exclusive);
        let e = evidence();
        let a = ReviewedUsageAttribution {
            evidence: e,
            review_ref: "review-fixture",
            tenant_id: Some("tenant-fixture"),
            service_id: Some("service-fixture"),
            region_id: Some("region-fixture"),
        };
        let json = report.focus_usage_extension(SOURCE, &r, e, Some(a)).unwrap().to_json();
        assert!(json.contains("\"x_EnergyTenantId\":\"tenant-fixture\""));
        assert!(json.contains("\"x_EnergyRegionId\":\"region-fixture\""));
        assert_eq!(
            report.focus_usage_extension(SOURCE, &r, EnergyEvidenceRef { content_sha256: "invalid", ..e }, None).unwrap_err(),
            UsageExportError::InvalidEvidenceDigest
        );
        assert_eq!(
            report.focus_usage_extension(SOURCE, &r, EnergyEvidenceRef { start_unix_ns: START + 1, ..e }, None).unwrap_err(),
            UsageExportError::EvidenceMismatch
        );
        assert_eq!(
            report
                .focus_usage_extension(
                    SOURCE,
                    &r,
                    e,
                    Some(ReviewedUsageAttribution {
                        evidence: EnergyEvidenceRef {
                            content_sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                            ..e
                        },
                        ..a
                    })
                )
                .unwrap_err(),
            UsageExportError::AttributionMismatch
        );
    }

    #[test]
    fn shared_or_incomplete_sources_do_not_create_tenant_usage() {
        let expected = [expected(Sharing::TimeSliced)];
        let r = roster(&expected);
        let mut report = report(Sharing::TimeSliced);
        let e = evidence();
        let a = ReviewedUsageAttribution {
            evidence: e,
            review_ref: "review-fixture",
            tenant_id: Some("tenant-fixture"),
            service_id: None,
            region_id: None,
        };
        assert_eq!(report.focus_usage_extension(SOURCE, &r, e, Some(a)).unwrap_err(), UsageExportError::UnqualifiedTenantAttribution);
        assert!(report.focus_usage_extension(SOURCE, &r, e, None).is_ok());
        report.notes.push("fixture missing device".into());
        assert_eq!(
            report.focus_usage_extension(SOURCE, &r, e, None).unwrap_err(),
            UsageExportError::Aggregation(AggregationFailure::IncompleteReport)
        );
    }
    #[test]
    fn sampled_power_remains_estimated_and_partial_coverage_refuses() {
        let expected = [expected(Sharing::Exclusive)];
        let r = roster(&expected);
        let mut report = report(Sharing::Exclusive);
        report.measurement.devices[0].method = Some(Method::NvmlPowerIntegral);
        report.measurement.devices[0].power_coverage = Some(1.0);
        assert!(report
            .focus_usage_extension(SOURCE, &r, evidence(), None)
            .unwrap()
            .to_json()
            .contains("\"x_EnergyQuality\":\"sampled_estimate\""));
        report.measurement.devices[0].power_coverage = Some(0.5);
        assert_eq!(
            report.focus_usage_extension(SOURCE, &r, evidence(), None).unwrap_err(),
            UsageExportError::Aggregation(AggregationFailure::UnqualifiedObservation)
        );
    }
}
