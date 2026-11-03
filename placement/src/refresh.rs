//! Price-catalog refresh records: what a refresh says about where its prices came from and when, how it is applied to a
//! catalog, how stale a catalog is, and how far a refresh moved the prices.
//!
//! Design from docs/research/skypilot.md 4.4 (our own fetchers; each row records `source` and `as_of`; a freshness gate;
//! a drift alert at 15 percent), which in turn adapts the idea of SkyPilot's `sky/catalog/common.py` `read_catalog`
//! (Apache-2.0, commit f73b735cb1c062f2d95531d9327803362a5ca084) of a periodically pulled, never-silently-stale price
//! file. SkyPilot's separate hosted price catalog (`skypilot-catalog`, no licence file) is NOT read, copied or bundled:
//! the seeds come from `compute_catalog::seed`, and any other prices arrive as a record built by our own fetcher. This
//! module never fetches anything; a record is data.
//!
//! ```yaml
//! refresh:
//!   provider: verda
//!   method: api                 # api | pricing-page | manual | price-file
//!   source: https://example.test/instance-types
//!   as_of: 2026-10-24
//! providers:                    # compute-catalog price entries (see compute_catalog::load)
//!   - {name: verda, substrate: rental, sku: H100, gpu: H100, rate_id: ..., source: ..., as_of: 2026-10-24, confidence: high, per_hour: 4.515}
//! ```

use compute_catalog::{days_between, load::parse_providers, Catalog, PriceRow, Terms};
use cost_estimate::wire::{arr, canonical, obj, only, parse_yaml_text, s, TermExt};
use cost_estimate::{sha256_hex, Minor, RateConfidence, Res};

/// How a record's prices were obtained. The method sets how long they stay fresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Api,
    PricingPage,
    Manual,
    PriceFile,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Api => "api",
            Method::PricingPage => "pricing-page",
            Method::Manual => "manual",
            Method::PriceFile => "price-file",
        }
    }

    pub fn parse(x: &str) -> Res<Method> {
        [Method::Api, Method::PricingPage, Method::Manual, Method::PriceFile]
            .into_iter()
            .find(|m| m.name() == x)
            .ok_or_else(|| format!("refresh method '{x}' is not one of api, pricing-page, manual, price-file"))
    }
}

/// Freshness and drift limits. Defaults are the report's: 48 hours (2 days at date granularity) for API rows, 35 days
/// for the rest, a drift alert at 15 percent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub api_days: i64,
    pub manual_days: i64,
    pub drift_alert_pct: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { api_days: 2, manual_days: 35, drift_alert_pct: 15.0 }
    }
}

impl Policy {
    pub fn max_age_days(&self, m: Method) -> i64 {
        if m == Method::Api {
            self.api_days
        } else {
            self.manual_days
        }
    }
}

#[derive(Clone, Debug)]
pub struct RefreshRecord {
    pub provider: String,
    pub method: Method,
    pub source: String,
    /// The date the prices were read (`YYYY-MM-DD`).
    pub as_of: String,
    pub rows: Vec<PriceRow>,
}

impl RefreshRecord {
    pub fn from_yaml(src: &str) -> Res<RefreshRecord> {
        let t = parse_yaml_text(src)?;
        only(&t, &["refresh", "providers"], "refresh document")?;
        let h = t.get("refresh").ok_or("refresh document: missing 'refresh' header")?;
        only(h, &["provider", "method", "source", "as_of"], "refresh")?;
        let need = |k: &str| {
            h.get(k).and_then(|v| v.as_str().or_else(|| v.as_num_text())).map(str::to_string).ok_or(format!("refresh: missing '{k}'"))
        };
        let (provider, source, as_of) = (need("provider")?, need("source")?, need("as_of")?);
        days_between(&as_of, &as_of).map_err(|e| format!("refresh.as_of: {e}"))?;
        if source.trim().is_empty() {
            return Err("refresh.source: a refresh must say where its prices came from".into());
        }
        let method = Method::parse(&need("method")?)?;
        let rows = parse_providers(t.get("providers").ok_or("refresh document: missing 'providers'")?, "providers")?;
        Ok(RefreshRecord { provider, method, source, as_of, rows })
    }

    /// The seed catalog of `compute_catalog`, one record per provider, each stating the source and date its rows already
    /// carry. These are pricing-page reads, so they are `PricingPage` records.
    pub fn from_seed(catalog: &Catalog) -> Vec<RefreshRecord> {
        let mut out: Vec<RefreshRecord> = vec![];
        for r in catalog.rows() {
            match out.iter_mut().find(|x| x.provider == r.provider) {
                Some(x) => x.rows.push(r.clone()),
                None => out.push(RefreshRecord {
                    provider: r.provider.clone(),
                    method: Method::PricingPage,
                    source: r.rate.source.clone(),
                    as_of: r.rate.as_of.clone(),
                    rows: vec![r.clone()],
                }),
            }
        }
        out
    }

    /// sha256 of the canonical record header and the identity of every row (key, rate id, source, date, confidence), so
    /// a plan can say exactly which refresh priced it.
    pub fn digest(&self) -> Res<String> {
        let rows = self
            .rows
            .iter()
            .map(|r| {
                obj()
                    .with("label", s(r.label()))
                    .with("rate_id", s(&r.rate.rate_id))
                    .with("source", s(&r.rate.source))
                    .with("as_of", s(&r.rate.as_of))
                    .with("confidence", s(r.rate.confidence.label()))
                    .with("headline", headline_per_h(r).map_or(cost_estimate::wire::T::Nb, |m| s(m.minor().to_string())))
            })
            .collect();
        let t = obj()
            .with("provider", s(&self.provider))
            .with("method", s(self.method.name()))
            .with("source", s(&self.source))
            .with("as_of", s(&self.as_of))
            .with("rows", arr(rows));
        Ok(sha256_hex(canonical(&t).as_bytes()))
    }
}

/// The one hourly figure that moves with the market, per unit, or `None` when unknown. Used to measure drift.
pub fn headline_per_h(r: &PriceRow) -> Option<Minor> {
    match &r.terms {
        Terms::Serverless(t) => t.per_h,
        Terms::Rental(t) => t.on_demand_per_h,
        Terms::Vm(t) => t.per_h,
        Terms::Owned(t) => match &t.basis {
            Some(compute_catalog::OwnedBasis::Flat { per_h }) => Some(*per_h),
            _ => None,
        },
        Terms::Cpu(t) => t.per_h,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Drift {
    pub label: String,
    pub old: Minor,
    pub new: Minor,
    /// Signed percent change of the headline hourly rate.
    pub pct: f64,
    /// `|pct|` reached the policy's alert level.
    pub alert: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    pub inserted: Vec<String>,
    pub replaced: Vec<String>,
    pub unchanged: Vec<String>,
    pub rejected: Vec<(String, String)>,
    pub drift: Vec<Drift>,
}

/// Applies a record to a catalog. The whole record is refused (an `Err`) if it is dated after `today`, older than its
/// method allows, or names rows of another provider. A single row is rejected (and reported) if it has no source, a
/// bad or future date, or is OLDER than the row it would replace: a refresh never moves a price back in time.
pub fn apply(catalog: &mut Catalog, rec: &RefreshRecord, today: &str, policy: &Policy) -> Res<Applied> {
    let age = days_between(&rec.as_of, today).map_err(|e| format!("refresh {}: {e}", rec.provider))?;
    if age < 0 {
        return Err(format!("refresh {}: as_of {} is after today ({today})", rec.provider, rec.as_of));
    }
    let limit = policy.max_age_days(rec.method);
    if age > limit {
        return Err(format!(
            "refresh {}: {age} days old (as of {}), the {} limit is {limit} days; read the source again",
            rec.provider,
            rec.as_of,
            rec.method.name()
        ));
    }
    if let Some(r) = rec.rows.iter().find(|r| r.provider != rec.provider) {
        return Err(format!("refresh {}: row {} belongs to provider {}", rec.provider, r.label(), r.provider));
    }
    let mut out = Applied::default();
    for row in &rec.rows {
        let label = row.label();
        if row.rate.source.trim().is_empty() {
            out.rejected.push((label, "the row states no source".into()));
            continue;
        }
        match days_between(&row.rate.as_of, today) {
            Err(e) => {
                out.rejected.push((label, e));
                continue;
            }
            Ok(a) if a < 0 => {
                out.rejected.push((label, format!("dated {} which is after today", row.rate.as_of)));
                continue;
            }
            Ok(_) => {}
        }
        match catalog.get(row.substrate(), &row.provider, &row.sku).cloned() {
            None => {
                out.inserted.push(label);
                catalog.insert(row.clone());
            }
            Some(old) => {
                if days_between(&old.rate.as_of, &row.rate.as_of).is_ok_and(|d| d < 0) {
                    out.rejected
                        .push((label, format!("as_of {} is older than the row it would replace ({})", row.rate.as_of, old.rate.as_of)));
                    continue;
                }
                if old == *row {
                    out.unchanged.push(label);
                    continue;
                }
                if let (Some(o), Some(n)) = (headline_per_h(&old), headline_per_h(row)) {
                    if o != n && o.minor() > 0 {
                        let pct = (n.minor() - o.minor()) as f64 / o.minor() as f64 * 100.0;
                        out.drift.push(Drift { label: label.clone(), old: o, new: n, pct, alert: pct.abs() >= policy.drift_alert_pct });
                    }
                }
                out.replaced.push(label);
                catalog.insert(row.clone());
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Need {
    Stale { age_days: i64, limit_days: i64 },
    FutureDated,
    WeakConfidence(RateConfidence),
    Unsourced,
    BadDate(String),
}

impl Need {
    pub fn describe(&self) -> String {
        match self {
            Need::Stale { age_days, limit_days } => format!("{age_days} days old, limit {limit_days}"),
            Need::FutureDated => "dated after today".into(),
            Need::WeakConfidence(c) => format!("confidence {}", c.label()),
            Need::Unsourced => "no source".into(),
            Need::BadDate(e) => e.clone(),
        }
    }
}

/// Which rows need a re-read, most stale first. `max_age_days` applies to every row (rows do not record their method).
pub fn audit(catalog: &Catalog, today: &str, max_age_days: i64) -> Vec<(String, Need)> {
    let mut out: Vec<(i64, String, Need)> = vec![];
    for r in catalog.rows() {
        let l = r.label();
        if r.rate.source.trim().is_empty() {
            out.push((i64::MAX - 1, l.clone(), Need::Unsourced));
        }
        if !r.rate.confidence.may_price() {
            out.push((0, l.clone(), Need::WeakConfidence(r.rate.confidence)));
        }
        match days_between(&r.rate.as_of, today) {
            Err(e) => out.push((i64::MAX, l, Need::BadDate(e))),
            Ok(a) if a < 0 => out.push((i64::MAX - 2, l, Need::FutureDated)),
            Ok(a) if a > max_age_days => out.push((a, l, Need::Stale { age_days: a, limit_days: max_age_days })),
            Ok(_) => {}
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    out.into_iter().map(|(_, l, n)| (l, n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use compute_catalog::seed::builtin;

    const REC: &str = "\
refresh:
  provider: verda
  method: api
  source: https://example.test/instance-types
  as_of: 2026-10-24
providers:
  - name: verda
    substrate: rental
    sku: H100
    gpu: H100
    rate_id: verda/2026-10-24/H100
    source: https://example.test/instance-types
    as_of: 2026-10-24
    confidence: high
    per_hour: 4.515
    spot_per_hour: 2.2575
  - name: verda
    substrate: rental
    sku: H200
    gpu: H200
    rate_id: verda/2026-10-24/H200
    source: https://example.test/instance-types
    as_of: 2026-10-24
    confidence: high
    per_hour: 5.5
";

    #[test]
    fn a_record_reads_and_applies_with_drift_against_the_seed() {
        let rec = RefreshRecord::from_yaml(REC).unwrap();
        assert_eq!((rec.provider.as_str(), rec.method, rec.rows.len()), ("verda", Method::Api, 2));
        let mut cat = builtin();
        let n = cat.len();
        let a = apply(&mut cat, &rec, "2026-10-24", &Policy::default()).unwrap();
        assert_eq!((a.inserted.len(), a.replaced.len(), cat.len()), (1, 1, n + 1));
        assert_eq!(a.inserted, vec!["rental/verda/H200".to_string()]);
        // Seed H100 on demand was 3,930,000; the record says 4,515,000: +14.88 percent, just under the 15 percent alert.
        let d = &a.drift[0];
        assert_eq!((d.old, d.new), (Minor::new(3_930_000), Minor::new(4_515_000)));
        assert!((d.pct - 14.885).abs() < 0.01 && !d.alert);
        let tight = Policy { drift_alert_pct: 10.0, ..Policy::default() };
        let mut cat2 = builtin();
        assert!(apply(&mut cat2, &rec, "2026-10-24", &tight).unwrap().drift[0].alert);
        // The row now in the catalog is the refreshed one.
        assert_eq!(cat.get(compute_catalog::Substrate::Rental, "verda", "H100").unwrap().rate.rate_id, "verda/2026-10-24/H100");
        // Applying the same record again changes nothing.
        let again = apply(&mut cat, &rec, "2026-10-24", &Policy::default()).unwrap();
        assert_eq!((again.unchanged.len(), again.replaced.len(), again.inserted.len()), (2, 0, 0));
    }

    #[test]
    fn a_record_is_refused_when_stale_future_or_foreign() {
        let rec = RefreshRecord::from_yaml(REC).unwrap();
        let mut cat = builtin();
        assert!(apply(&mut cat, &rec, "2026-10-27", &Policy::default()).unwrap_err().contains("3 days old"), "api records last 2 days");
        let manual = RefreshRecord { method: Method::Manual, ..rec.clone() };
        assert!(apply(&mut cat, &manual, "2026-11-27", &Policy::default()).is_ok(), "34 days is inside the 35 day manual limit");
        assert!(apply(&mut cat, &manual, "2026-11-30", &Policy::default()).is_err());
        assert!(apply(&mut cat, &rec, "2026-10-20", &Policy::default()).unwrap_err().contains("after today"));
        let foreign = RefreshRecord { provider: "modal".into(), ..rec };
        assert!(apply(&mut cat, &foreign, "2026-10-24", &Policy::default()).unwrap_err().contains("belongs to provider verda"));
    }

    #[test]
    fn a_refresh_never_moves_a_price_back_in_time_and_rows_need_a_source() {
        let mut rec = RefreshRecord::from_yaml(REC).unwrap();
        let mut cat = builtin();
        apply(&mut cat, &rec, "2026-10-24", &Policy::default()).unwrap();
        // An older read of the same row (2026-10-10, the seed's own date) must not replace the newer one.
        rec.rows[0].rate.as_of = "2026-10-10".into();
        rec.rows[0].rate.rate_id = "verda/2026-10-10/H100-old".into();
        rec.rows[1].rate.source = " ".into();
        let a = apply(&mut cat, &rec, "2026-10-24", &Policy { api_days: 30, ..Policy::default() }).unwrap();
        assert_eq!(a.rejected.len(), 2, "{a:?}");
        assert!(
            a.rejected.iter().any(|(_, w)| w.contains("older than the row")) && a.rejected.iter().any(|(_, w)| w.contains("no source"))
        );
        assert_eq!(cat.get(compute_catalog::Substrate::Rental, "verda", "H100").unwrap().rate.rate_id, "verda/2026-10-24/H100");
    }

    #[test]
    fn audit_lists_the_stalest_first_with_reasons() {
        let cat = builtin();
        // Seeds are dated 2026-10-10 (Modal and Verda) and 2026-10-04 (the cost-esg row, low confidence).
        let needs = audit(&cat, "2026-10-24", 10);
        assert!(needs[0].0.contains("proxmox"), "the 20 day old cost-esg row is the stalest: {needs:?}");
        let proxmox: Vec<_> = needs.iter().filter(|(l, _)| l.contains("proxmox")).collect();
        assert!(proxmox.iter().any(|(_, n)| matches!(n, Need::Stale { age_days: 20, limit_days: 10 })));
        assert!(proxmox.iter().any(|(_, n)| matches!(n, Need::WeakConfidence(RateConfidence::Low))));
        assert!(needs.iter().filter(|(_, n)| matches!(n, Need::Stale { age_days: 14, .. })).count() >= 13);
        assert!(needs.windows(2).all(|w| stale_age(&w[0].1) >= stale_age(&w[1].1) || !matches!(w[1].1, Need::Stale { .. })));
        assert!(audit(&cat, "2026-10-24", 60).iter().all(|(_, n)| !matches!(n, Need::Stale { .. })));
        assert!(audit(&cat, "2026-10-01", 60).iter().any(|(_, n)| *n == Need::FutureDated));
    }

    fn stale_age(n: &Need) -> i64 {
        if let Need::Stale { age_days, .. } = n {
            *age_days
        } else {
            0
        }
    }

    #[test]
    fn seeds_become_records_with_their_own_source_and_date_and_digests_are_stable() {
        let recs = RefreshRecord::from_seed(&builtin());
        assert_eq!(recs.iter().map(|r| r.provider.as_str()).collect::<Vec<_>>(), vec!["modal", "verda", "proxmox-tas"]);
        let modal = &recs[0];
        assert_eq!((modal.method, modal.as_of.as_str(), modal.rows.len()), (Method::PricingPage, "2026-10-10", 8));
        assert!(modal.source.contains("modal.com/pricing"));
        let d = modal.digest().unwrap();
        assert_eq!(d, modal.digest().unwrap());
        assert_eq!(d.len(), 64);
        let mut changed = modal.clone();
        changed.rows.pop();
        assert_ne!(d, changed.digest().unwrap());
        // Applying the seed records to an empty catalog rebuilds the seed catalog exactly.
        let mut empty = Catalog::new();
        for r in &recs {
            apply(&mut empty, r, "2026-10-24", &Policy::default()).unwrap();
        }
        assert_eq!(empty.len(), builtin().len());
    }

    #[test]
    fn the_reader_is_strict() {
        assert!(RefreshRecord::from_yaml(&REC.replace("method: api", "method: scrape")).is_err());
        assert!(RefreshRecord::from_yaml(&REC.replace("as_of: 2026-10-24\nproviders", "as_of: tomorrow\nproviders")).is_err());
        assert!(RefreshRecord::from_yaml(
            &REC.replace("  source: https://example.test/instance-types\n  as_of: 2026-10-24\nproviders", "  as_of: 2026-10-24\nproviders")
        )
        .is_err());
        assert!(RefreshRecord::from_yaml(&format!("extra: 1\n{REC}")).is_err());
        assert!(RefreshRecord::from_yaml("refresh: {provider: a, method: api, source: s, as_of: 2026-10-24}\n")
            .unwrap_err()
            .contains("providers"));
    }
}
