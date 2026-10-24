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

use crate::row::*;
use cost_estimate::wire::TermExt;
use cost_estimate::wire::{only, T};
use cost_estimate::{parse_decimal_minor, Asset, Minor, RateConfidence, RateRef, Res};

const COMMON: [&str; 13] =
    ["name", "substrate", "sku", "gpu", "gpus", "vcpus", "unit", "asset", "rate_id", "source", "as_of", "confidence", "notes"];

fn allowed(sub: Substrate) -> Vec<&'static str> {
    let extra: &[&str] = match sub {
        Substrate::Serverless => &["per_second", "cold_start_s", "idle_tail_s", "increment_s", "min_billed_s"],
        Substrate::Rental => &["per_hour", "spot_per_hour", "startup_s", "idle_s", "increment_s", "min_billed_s"],
        Substrate::Vm => &["per_hour", "provision_s", "increment_s", "min_billed_s", "min_charge", "egress_per_gib", "free_egress_gib"],
        Substrate::Owned => &["chargeback", "accel", "energy"],
        Substrate::Cpu => &["per_hour", "amort"],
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

fn amort(t: &T, asset: &Asset, w: &str) -> Res<Amort> {
    only(t, &["flat_per_hour", "purchase", "useful_life_h", "utilisation", "units"], w)?;
    if let Some(flat) = money(t, "flat_per_hour", asset, w)? {
        if t.get("purchase").is_some() {
            return Err(format!("{w}: give flat_per_hour or purchase, not both"));
        }
        return Ok(Amort::Flat { per_h: flat });
    }
    let purchase =
        money(t, "purchase", asset, w)?.ok_or(format!("{w}: give flat_per_hour, or purchase with useful_life_h, utilisation and units"))?;
    let life = nonneg(t, "useful_life_h", w)?.filter(|x| *x > 0.0).ok_or(format!("{w}.useful_life_h: required, > 0"))?;
    let util = nonneg(t, "utilisation", w)?.filter(|x| *x > 0.0 && *x <= 1.0).ok_or(format!("{w}.utilisation: required, in (0, 1]"))?;
    let units =
        nonneg(t, "units", w)?.filter(|x| *x >= 1.0 && x.fract() == 0.0).ok_or(format!("{w}.units: required, a whole number >= 1"))? as u32;
    Ok(Amort::Purchase { purchase, useful_life_h: life, utilisation: util, units })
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
            per_s: m("per_second")?,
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
            amort: match t.get("amort") {
                None | Some(T::Nb) => None,
                Some(a) => Some(amort(a, &asset, &format!("{where_}.amort"))?),
            },
        }),
        Substrate::Owned => Terms::Owned(OwnedTerms {
            chargeback: match t.get("chargeback") {
                None | Some(T::Nb) => None,
                Some(c) if c.as_str() == Some("excluded") => Some(Chargeback::Excluded),
                Some(c) => {
                    let w = format!("{where_}.chargeback");
                    only(c, &["cpu_per_core_hour", "mem_per_gb_hour"], &w)?;
                    Some(Chargeback::Rates {
                        cpu_per_core_h: money(c, "cpu_per_core_hour", &asset, &w)?
                            .ok_or(format!("{w}: cpu_per_core_hour is required (or chargeback: excluded)"))?,
                        mem_per_gb_h: money(c, "mem_per_gb_hour", &asset, &w)?
                            .ok_or(format!("{w}: mem_per_gb_hour is required (or chargeback: excluded)"))?,
                    })
                }
            },
            accel: match t.get("accel") {
                None | Some(T::Nb) => None,
                Some(a) => {
                    let w = format!("{where_}.accel");
                    only(
                        a,
                        &["flat_per_hour", "purchase", "useful_life_h", "utilisation", "units", "opportunity_per_hour", "board_w"],
                        &w,
                    )?;
                    let core = a.clone();
                    Some(AccelTerms {
                        amort: amort(&strip(&core, &["opportunity_per_hour", "board_w"]), &asset, &w)?,
                        opportunity_per_h: money(a, "opportunity_per_hour", &asset, &w)?,
                        board_w: nonneg(a, "board_w", &w)?,
                    })
                }
            },
            energy: match t.get("energy") {
                None | Some(T::Nb) => None,
                Some(e) => {
                    let w = format!("{where_}.energy");
                    only(e, &["power", "pue", "kwh_price", "kg_co2_per_kwh", "charge"], &w)?;
                    let pue = nonneg(e, "pue", &w)?.filter(|p| *p >= 1.0).ok_or(format!("{w}.pue: required, >= 1"))?;
                    let power = match e.get("power") {
                        None | Some(T::Nb) => None,
                        Some(p) => {
                            let pw = format!("{w}.power");
                            only(
                                p,
                                &["node_idle_w", "node_max_w", "mem_w_per_gb", "active_share_denominator", "idle_share_denominator"],
                                &pw,
                            )?;
                            let g = |k: &str| nonneg(p, k, &pw)?.ok_or(format!("{pw}.{k}: required"));
                            let prof = PowerProfile {
                                node_idle_w: g("node_idle_w")?,
                                node_max_w: g("node_max_w")?,
                                mem_w_per_gb: g("mem_w_per_gb")?,
                                active_share_denominator: g("active_share_denominator")?,
                                idle_share_denominator: g("idle_share_denominator")?,
                            };
                            if prof.active_share_denominator <= 0.0 || prof.idle_share_denominator <= 0.0 {
                                return Err(format!("{pw}: share denominators must be > 0"));
                            }
                            Some(prof)
                        }
                    };
                    Some(EnergyTerms {
                        power,
                        pue,
                        kwh_price: money(e, "kwh_price", &asset, &w)?,
                        kg_co2_per_kwh: nonneg(e, "kg_co2_per_kwh", &w)?,
                        charge: match e.get("charge") {
                            None => false,
                            Some(c) => c.as_bool().ok_or(format!("{w}.charge: expected true or false"))?,
                        },
                    })
                }
            },
        }),
    };
    Ok(PriceRow { provider, sku, gpu, gpus, vcpus, unit, asset, terms, rate, notes })
}

/// A copy of a mapping without some keys.
fn strip(t: &T, drop: &[&str]) -> T {
    match t {
        T::Bu(fields) => T::Bu(fields.iter().filter(|(k, _)| !drop.contains(&k.as_str())).cloned().collect()),
        other => other.clone(),
    }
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
        let cpu = row(&format!("name: c\nsubstrate: cpu\nsku: box\nper_hour: 0\namort: {{purchase: 800, useful_life_h: 40000, utilisation: 0.5, units: 16}}\n{head}")).unwrap();
        assert_eq!(cpu.unit, Unit::Vcpu);
        let Terms::Cpu(t) = &cpu.terms else { panic!() };
        assert_eq!(
            t.amort,
            Some(Amort::Purchase { purchase: Minor::new(800_000_000), useful_life_h: 40000.0, utilisation: 0.5, units: 16 })
        );
        let owned = row(&format!(
            "name: lab\nsubstrate: owned\nsku: node\ngpu: A100-80GB\nasset: AUD/6\nchargeback: {{cpu_per_core_hour: 0.016, mem_per_gb_hour: 0.0044}}\naccel: {{flat_per_hour: 1.5, board_w: 400}}\nenergy: {{pue: 1.5, kwh_price: 0.2389, kg_co2_per_kwh: 0.1, charge: true, power: {{node_idle_w: 90, node_max_w: 380, mem_w_per_gb: 0.4, active_share_denominator: 8, idle_share_denominator: 32}}}}\n{head}"
        ))
        .unwrap();
        assert_eq!(owned.asset.label(), "AUD/6");
        let Terms::Owned(t) = &owned.terms else { panic!() };
        assert_eq!(t.chargeback, Some(Chargeback::Rates { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) }));
        assert_eq!(t.accel.as_ref().unwrap().board_w, Some(400.0));
        assert_eq!(t.energy.as_ref().unwrap().kwh_price, Some(Minor::new(238_900)));
        let ex = row(&format!("name: lab\nsubstrate: owned\nsku: node\nchargeback: excluded\n{head}")).unwrap();
        assert!(matches!(&ex.terms, Terms::Owned(o) if o.chargeback == Some(Chargeback::Excluded)));
        // Amortisation is all-or-nothing and validated.
        assert!(row(&format!("name: c\nsubstrate: cpu\nsku: box\nper_hour: 0\namort: {{purchase: 800}}\n{head}")).is_err());
        assert!(row(&format!("name: c\nsubstrate: cpu\nsku: box\nper_hour: 0\namort: {{purchase: 800, flat_per_hour: 1, useful_life_h: 1, utilisation: 1, units: 1}}\n{head}")).is_err());
    }
}
