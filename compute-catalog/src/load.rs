//! The strict YAML form of a price entry, so another provider is a price-book entry, not code.
//!
//! ```yaml
//! providers:
//!   - name: matildha            # the provider; any name
//!     substrate: rental         # serverless | rental | vm | owned | cpu: which cost model prices it
//!     sku: H100
//!     gpu: H100                 # the accelerator class served (omit for CPU-only)
//!     asset: USD/6              # default USD/6
//!     rate_id: matildha/2026-10-24/H100
//!     source: https://example.test/pricing
//!     as_of: 2026-10-24
//!     confidence: high          # high | medium | low | unverified. Required: there is no default.
//!     per_hour: 2.50            # whole units of the asset, read exactly as decimal text, never through a float
//!     spot_per_hour: 1.20
//!     startup_s: 90
//! ```
//!
//! Keys are checked per substrate; an unknown key, a duplicate key, a key from another substrate or a price with more
//! fractional digits than the asset has is an error. A rate left out is unknown (`None`), and stays unknown.

use crate::provider::{Provider, Subprocessor};
use crate::row::*;
use cost_estimate::wire::TermExt;
use cost_estimate::wire::{only, T};
use cost_estimate::{parse_decimal_minor, Asset, Minor, RateConfidence, RateRef, Res};

const COMMON: [&str; 15] = [
    "name",
    "substrate",
    "sku",
    "gpu",
    "gpus",
    "vcpus",
    "unit",
    "asset",
    "rate_id",
    "source",
    "as_of",
    "confidence",
    "notes",
    "region",
    "subprocessor",
];

fn allowed(sub: Substrate) -> Vec<&'static str> {
    let extra: &[&str] = match sub {
        Substrate::Serverless => &["per_second", "cold_start_s", "idle_tail_s", "increment_s", "min_billed_s"],
        Substrate::Rental => &["per_hour", "spot_per_hour", "startup_s", "idle_s", "increment_s", "min_billed_s"],
        Substrate::Vm => &["per_hour", "provision_s", "increment_s", "min_billed_s", "min_charge", "egress_per_gib", "free_egress_gib"],
        Substrate::Owned => &["flat_per_hour", "tco", "chargeback"],
        Substrate::Cpu => &["per_hour", "tco"],
    };
    COMMON.iter().chain(extra.iter()).copied().collect()
}

fn text(t: &T, key: &str, w: &str) -> Res<Option<String>> {
    match t.get(key) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|x| Some(x.to_string()))
            .or_else(|| v.as_num_text().map(|x| Some(x.to_string())))
            .ok_or(format!("{w}.{key}: expected text")),
    }
}

fn need_text(t: &T, key: &str, w: &str) -> Res<String> {
    text(t, key, w)?.ok_or_else(|| format!("{w}: missing required key '{key}'"))
}

fn nonneg(t: &T, key: &str, w: &str) -> Res<Option<f64>> {
    match t.get(key) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x >= 0.0 => Ok(Some(x)),
            _ => Err(format!("{w}.{key}: expected a number >= 0")),
        },
    }
}

fn money(t: &T, key: &str, asset: &Asset, w: &str) -> Res<Option<Minor>> {
    match t.get(key) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => {
            let txt = v.as_num_text().ok_or(format!("{w}.{key}: expected a plain decimal number"))?;
            parse_decimal_minor(txt, asset.scale()).map(Some).map_err(|e| format!("{w}.{key}: {e}"))
        }
    }
}

/// tcofold's node terms. Every parameter is named and required except the tariff and the carbon factor, which may be
/// left out (and then the cost, or the CO2e, is unknown). Put `SYNTHETIC:` notes on the entry for any placeholder.
fn node_tco(t: &T, asset: &Asset, w: &str) -> Res<NodeTco> {
    only(
        t,
        &[
            "purchase",
            "salvage_floor",
            "maintenance_per_year",
            "elec_per_kwh",
            "kg_co2_per_kwh",
            "horizon_years",
            "depreciation_rate",
            "busy_fraction",
            "idle_w",
            "load_w",
            "pue",
        ],
        w,
    )?;
    let req_money = |k: &str| money(t, k, asset, w)?.ok_or(format!("{w}.{k}: required"));
    let req_num = |k: &str| nonneg(t, k, w)?.ok_or(format!("{w}.{k}: required"));
    let n = NodeTco {
        purchase: req_money("purchase")?,
        salvage_floor: req_money("salvage_floor")?,
        maintenance_per_year: req_money("maintenance_per_year")?,
        elec_per_kwh: money(t, "elec_per_kwh", asset, w)?,
        kg_co2_per_kwh: nonneg(t, "kg_co2_per_kwh", w)?,
        horizon_years: req_num("horizon_years")?,
        depreciation_rate: req_num("depreciation_rate")?,
        busy_fraction: req_num("busy_fraction")?,
        idle_w: req_num("idle_w")?,
        load_w: req_num("load_w")?,
        pue: req_num("pue")?,
    };
    if !(n.horizon_years > 0.0
        && n.depreciation_rate < 1.0
        && n.busy_fraction > 0.0
        && n.busy_fraction <= 1.0
        && n.pue >= 1.0
        && n.load_w >= n.idle_w)
    {
        return Err(format!("{w}: need horizon_years > 0, depreciation_rate < 1, 0 < busy_fraction <= 1, pue >= 1 and idle_w <= load_w"));
    }
    Ok(n)
}

pub fn parse_row(t: &T, where_: &str) -> Res<PriceRow> {
    let sub = Substrate::parse(&need_text(t, "substrate", where_)?)?;
    only(t, &allowed(sub), where_)?;
    let provider = need_text(t, "name", where_)?;
    let sku = need_text(t, "sku", where_)?;
    let asset = match text(t, "asset", where_)? {
        Some(a) => Asset::parse(&a)?,
        None => Asset::usd_micro(),
    };
    let gpu = text(t, "gpu", where_)?;
    let unit = match text(t, "unit", where_)? {
        Some(u) => Unit::parse(&u)?,
        None => match (sub, &gpu) {
            (Substrate::Serverless | Substrate::Rental, Some(_)) => Unit::Gpu,
            (Substrate::Cpu, None) => Unit::Vcpu,
            _ => Unit::Instance,
        },
    };
    let gpus = match nonneg(t, "gpus", where_)? {
        Some(g) if g.fract() == 0.0 => g as u32,
        Some(_) => return Err(format!("{where_}.gpus: expected a whole number")),
        None => u32::from(gpu.is_some()),
    };
    let vcpus = nonneg(t, "vcpus", where_)?.map(|v| v as u32);
    let confidence = RateConfidence::parse(&need_text(t, "confidence", where_)?)?;
    let as_of = need_text(t, "as_of", where_)?;
    crate::gate::days_between(&as_of, "2000-01-01").map_err(|e| format!("{where_}.as_of: {e}"))?;
    let rate = RateRef { rate_id: need_text(t, "rate_id", where_)?, source: need_text(t, "source", where_)?, as_of, confidence };
    let notes = match t.get("notes") {
        None => vec![],
        Some(n) => {
            n.as_arr().ok_or(format!("{where_}.notes: expected a list"))?.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()
        }
    };
    let m = |k: &str| money(t, k, &asset, where_);
    let f = |k: &str| nonneg(t, k, where_);
    let terms = match sub {
        Substrate::Serverless => Terms::Serverless(ServerlessTerms {
            per_h: m("per_second")?.map(|p| Minor::new(p.minor() * 3600)),
            cold_start_s: f("cold_start_s")?,
            idle_tail_s: f("idle_tail_s")?.unwrap_or(0.0),
            increment_s: f("increment_s")?.unwrap_or(0.0),
            min_billed_s: f("min_billed_s")?.unwrap_or(0.0),
        }),
        Substrate::Rental => Terms::Rental(RentalTerms {
            on_demand_per_h: m("per_hour")?,
            spot_per_h: m("spot_per_hour")?,
            startup_s: f("startup_s")?,
            idle_s: f("idle_s")?.unwrap_or(0.0),
            increment_s: f("increment_s")?,
            min_billed_s: f("min_billed_s")?.unwrap_or(0.0),
        }),
        Substrate::Vm => Terms::Vm(VmTerms {
            per_h: m("per_hour")?,
            provision_s: f("provision_s")?,
            increment_s: f("increment_s")?.unwrap_or(0.0),
            min_billed_s: f("min_billed_s")?.unwrap_or(0.0),
            min_charge: m("min_charge")?,
            egress_per_gib: m("egress_per_gib")?,
            free_egress_gib: f("free_egress_gib")?.unwrap_or(0.0),
        }),
        Substrate::Cpu => Terms::Cpu(CpuTerms {
            per_h: m("per_hour")?,
            node: match t.get("tco") {
                None | Some(T::Nb) => None,
                Some(n) => Some(node_tco(n, &asset, &format!("{where_}.tco"))?),
            },
        }),
        Substrate::Owned => {
            let given = ["flat_per_hour", "tco", "chargeback"].iter().filter(|k| t.get(k).is_some_and(|v| *v != T::Nb)).count();
            if given > 1 {
                return Err(format!("{where_}: give one of flat_per_hour, tco, chargeback"));
            }
            Terms::Owned(OwnedTerms {
                basis: if let Some(per_h) = m("flat_per_hour")? {
                    Some(OwnedBasis::Flat { per_h })
                } else if let Some(n) = t.get("tco").filter(|v| **v != T::Nb) {
                    Some(OwnedBasis::Tco(node_tco(n, &asset, &format!("{where_}.tco"))?))
                } else if let Some(c) = t.get("chargeback").filter(|v| **v != T::Nb) {
                    let w = format!("{where_}.chargeback");
                    only(c, &["cpu_per_core_hour", "mem_per_gb_hour"], &w)?;
                    Some(OwnedBasis::Chargeback {
                        cpu_per_core_h: money(c, "cpu_per_core_hour", &asset, &w)?.ok_or(format!("{w}: cpu_per_core_hour is required"))?,
                        mem_per_gb_h: money(c, "mem_per_gb_hour", &asset, &w)?.ok_or(format!("{w}: mem_per_gb_hour is required"))?,
                    })
                } else {
                    None
                },
            })
        }
    };
    let subprocessor = match text(t, "subprocessor", where_)? {
        Some(x) => Subprocessor::parse(&x)?,
        None => Provider::from_name(&provider).default_subprocessor(),
    };
    let region = text(t, "region", where_)?;
    Ok(PriceRow { provider, sku, gpu, gpus, vcpus, unit, asset, terms, rate, notes, region, subprocessor })
}

/// Every entry of a `providers:` list, in order.
pub fn parse_providers(list: &T, where_: &str) -> Res<Vec<PriceRow>> {
    let items = list.as_arr().ok_or(format!("{where_}: expected a list of provider entries"))?;
    items.iter().enumerate().map(|(n, e)| parse_row(e, &format!("{where_}[{n}]"))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_estimate::wire::parse_yaml_text;

    fn row(src: &str) -> Res<PriceRow> {
        parse_row(&parse_yaml_text(src)?, "p")
    }

    const RENTAL: &str = "\
name: matildha
substrate: rental
sku: H100
gpu: H100
rate_id: matildha/2026-10-24/H100
source: https://example.test/pricing
as_of: 2026-10-24
confidence: high
per_hour: 2.50
spot_per_hour: 1.2
startup_s: 90
";

    #[test]
    fn an_unknown_provider_is_a_price_entry_not_code() {
        let r = row(RENTAL).unwrap();
        assert_eq!((r.provider.as_str(), r.sku.as_str(), r.substrate()), ("matildha", "H100", Substrate::Rental));
        assert_eq!(r.unit, Unit::Gpu);
        assert_eq!(r.rate.confidence, RateConfidence::High);
        let Terms::Rental(t) = &r.terms else { panic!() };
        assert_eq!(t.on_demand_per_h, Some(Minor::new(2_500_000)));
        assert_eq!(t.spot_per_h, Some(Minor::new(1_200_000)));
        assert_eq!(t.startup_s, Some(90.0));
        assert_eq!(t.increment_s, None, "unstated stays unstated");
        // And it prices end to end with no provider-specific code.
        let e = crate::substrate::price(&r, &crate::substrate::tests::declared(3600.0), &crate::substrate::Shape::gpus(1));
        assert_eq!(e.cost.unwrap().p50.minor(), (3690.0_f64 * 2_500_000.0 / 3600.0).round() as i128);
    }

    #[test]
    fn strictness() {
        assert!(row(&format!("{RENTAL}typo: 1\n")).unwrap_err().contains("unknown key 'typo'"));
        assert!(row(&format!("{RENTAL}per_hour: 3\n")).unwrap_err().contains("duplicate key"));
        assert!(
            row(&format!("{RENTAL}per_second: 3\n")).unwrap_err().contains("unknown key 'per_second'"),
            "a serverless key on a rental row"
        );
        assert!(row(&RENTAL.replace("confidence: high\n", "")).unwrap_err().contains("missing required key 'confidence'"));
        assert!(row(&RENTAL.replace("confidence: high", "confidence: sure")).is_err());
        assert!(row(&RENTAL.replace("per_hour: 2.50", "per_hour: 2.0000001")).unwrap_err().contains("refusing to round"));
        assert!(row(&RENTAL.replace("per_hour: 2.50", "per_hour: 1e2")).is_err());
        assert!(row(&RENTAL.replace("per_hour: 2.50", "per_hour: -1")).is_err());
        assert!(row(&RENTAL.replace("as_of: 2026-10-24", "as_of: yesterday")).is_err());
        assert!(row(&RENTAL.replace("substrate: rental", "substrate: cloud")).is_err());
        assert!(row(&RENTAL.replace("startup_s: 90", "startup_s: -3")).is_err());
    }

    #[test]
    fn omitted_or_null_rates_are_unknown_never_zero() {
        let r = row(&RENTAL.replace("per_hour: 2.50\n", "per_hour: ~\n").replace("spot_per_hour: 1.2\n", "")).unwrap();
        let Terms::Rental(t) = &r.terms else { panic!() };
        assert_eq!((t.on_demand_per_h, t.spot_per_h), (None, None));
        let zero = row(&RENTAL.replace("per_hour: 2.50", "per_hour: 0")).unwrap();
        let Terms::Rental(t) = &zero.terms else { panic!() };
        assert_eq!(t.on_demand_per_h, Some(Minor::ZERO), "an explicit zero is a stated price, distinct from unknown");
    }

    #[test]
    fn all_five_substrates_parse() {
        let head = "rate_id: r/1\nsource: s\nas_of: 2026-10-24\nconfidence: medium\n";
        let sl = row(&format!("name: a\nsubstrate: serverless\nsku: H100\ngpu: H100\nper_second: 0.001097\ncold_start_s: 30\nincrement_s: 1\nmin_billed_s: 1\n{head}")).unwrap();
        assert!(matches!(sl.terms, Terms::Serverless(_)) && sl.unit == Unit::Gpu);
        let vm = row(&format!("name: b\nsubstrate: vm\nsku: s-2vcpu\nvcpus: 2\nper_hour: 0.09375\nprovision_s: 55\nmin_billed_s: 60\nmin_charge: 0.01\negress_per_gib: 0.01\n{head}")).unwrap();
        let Terms::Vm(t) = &vm.terms else { panic!() };
        assert_eq!(
            (t.per_h, t.min_charge, t.egress_per_gib),
            (Some(Minor::new(93_750)), Some(Minor::new(10_000)), Some(Minor::new(10_000)))
        );
        let cpu = row(&format!("name: c\nsubstrate: cpu\nsku: box\nper_hour: 0\n{head}")).unwrap();
        assert_eq!(cpu.unit, Unit::Vcpu);
        let tco = "tco: {purchase: 12000, salvage_floor: 150, maintenance_per_year: 60, elec_per_kwh: 0.2389, kg_co2_per_kwh: 0.1, horizon_years: 4, depreciation_rate: 0.14, busy_fraction: 0.25, idle_w: 180, load_w: 320, pue: 1.5}";
        let owned = row(&format!(
            "name: proxmox-lab\nsubstrate: owned\nsku: node\ngpu: A100-80GB\ngpus: 4\nasset: AUD/6\nregion: au-tas\n{tco}\n{head}"
        ))
        .unwrap();
        assert_eq!(owned.asset.label(), "AUD/6");
        assert_eq!((owned.region.as_deref(), owned.subprocessor), (Some("au-tas"), Subprocessor::SelfOperated));
        let Terms::Owned(t) = &owned.terms else { panic!() };
        let Some(OwnedBasis::Tco(n)) = &t.basis else { panic!() };
        assert_eq!((n.purchase, n.elec_per_kwh, n.pue, n.horizon_years), (Minor::new(12_000_000_000), Some(Minor::new(238_900)), 1.5, 4.0));
        let cb = row(&format!(
            "name: lab\nsubstrate: owned\nsku: node\nchargeback: {{cpu_per_core_hour: 0.016, mem_per_gb_hour: 0.0044}}\n{head}"
        ))
        .unwrap();
        assert!(
            matches!(&cb.terms, Terms::Owned(o) if o.basis == Some(OwnedBasis::Chargeback { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) }))
        );
        let flat = row(&format!("name: lab\nsubstrate: owned\nsku: node\nflat_per_hour: 1.5\n{head}")).unwrap();
        assert!(matches!(&flat.terms, Terms::Owned(o) if o.basis == Some(OwnedBasis::Flat { per_h: Minor::new(1_500_000) })));
        let unknown = row(&format!("name: lab\nsubstrate: owned\nsku: node\n{head}")).unwrap();
        assert!(matches!(&unknown.terms, Terms::Owned(o) if o.basis.is_none()), "no basis stated is unknown, not free");
        // One basis at a time; node terms are complete and sane.
        assert!(row(&format!("name: lab\nsubstrate: owned\nsku: node\nflat_per_hour: 1\n{tco}\n{head}")).is_err());
        assert!(row(&format!("name: lab\nsubstrate: owned\nsku: node\n{}\n{head}", tco.replace("pue: 1.5", "pue: 0.9"))).is_err());
        assert!(row(&format!("name: lab\nsubstrate: owned\nsku: node\n{}\n{head}", tco.replace(", pue: 1.5", "")))
            .unwrap_err()
            .contains("pue: required"));
        // Residency data defaults from the provider and can be stated.
        let modal = row(&format!("name: modal\nsubstrate: serverless\nsku: H100\ngpu: H100\nper_second: 0.001\n{head}")).unwrap();
        assert_eq!(modal.subprocessor, Subprocessor::NotYetApproved);
        let ok = row(&format!(
            "name: modal\nsubstrate: serverless\nsku: H100\ngpu: H100\nper_second: 0.001\nsubprocessor: approved\nregion: au-syd\n{head}"
        ))
        .unwrap();
        assert_eq!((ok.subprocessor, ok.region.as_deref()), (Subprocessor::Approved, Some("au-syd")));
    }
}
