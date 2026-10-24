//! The gate every spend passes: a rate must be trusted enough and fresh enough, or the spend is refused.
//!
//! The clock is the caller's: `today` is a `YYYY-MM-DD` string, so this stays a pure function and a test can pin it.

use cost_estimate::{RateConfidence, RateRef, Res};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gate {
    /// Let `Low` and `Unverified` rates price a spend (`--allow-unverified`).
    pub allow_unverified: bool,
    /// `None` disables the staleness check. The CLI always sets it.
    pub today: Option<String>,
    pub max_age_days: i64,
}

pub const DEFAULT_MAX_AGE_DAYS: i64 = 60;

impl Default for Gate {
    /// Strict on confidence, no clock. The CLI builds its own with the real date.
    fn default() -> Self {
        Gate { allow_unverified: false, today: None, max_age_days: DEFAULT_MAX_AGE_DAYS }
    }
}

/// Days from `a` to `b` (positive when `b` is later), both `YYYY-MM-DD`. Howard Hinnant's days-from-civil.
pub fn days_between(a: &str, b: &str) -> Res<i64> {
    Ok(days_from_civil(b)? - days_from_civil(a)?)
}

fn days_from_civil(d: &str) -> Res<i64> {
    let bad = || format!("date '{d}': expected YYYY-MM-DD");
    let parts: Vec<&str> = d.split('-').collect();
    let [y, m, dd] = parts.as_slice() else { return Err(bad()) };
    if y.len() != 4 || m.len() != 2 || dd.len() != 2 {
        return Err(bad());
    }
    let (y, m, dd): (i64, i64, i64) = (y.parse().map_err(|_| bad())?, m.parse().map_err(|_| bad())?, dd.parse().map_err(|_| bad())?);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let dim = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if !(1..=12).contains(&m) || dd < 1 || dd > dim[(m - 1) as usize] {
        return Err(bad());
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + dd - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Ok(era * 146_097 + doe - 719_468)
}

impl Gate {
    /// `Ok` when the rate may price a spend now; otherwise the reason, in words, naming the rate.
    pub fn check(&self, r: &RateRef) -> Result<(), String> {
        if !r.confidence.may_price() && !self.allow_unverified {
            return Err(format!(
                "rate {} has confidence {} (source: {}); a spend needs high or medium confidence, or --allow-unverified",
                r.rate_id,
                r.confidence.label(),
                r.source
            ));
        }
        if let Some(today) = &self.today {
            let age = days_between(&r.as_of, today).map_err(|e| format!("rate {}: {e}", r.rate_id))?;
            if age > self.max_age_days {
                return Err(format!(
                    "rate {} is {age} days old (as of {}, limit {}); re-read the source and update the price file, or raise --max-price-age-days",
                    r.rate_id, r.as_of, self.max_age_days
                ));
            }
            if age < 0 {
                return Err(format!("rate {} is dated {} which is after today ({today}); fix the as_of", r.rate_id, r.as_of));
            }
        }
        Ok(())
    }

    pub fn check_all<'a>(&self, rates: impl IntoIterator<Item = &'a RateRef>) -> Result<(), String> {
        rates.into_iter().try_for_each(|r| self.check(r))
    }
}

/// Whether a confidence passes with the given flag, for callers that have no `RateRef`.
pub fn passes(c: RateConfidence, allow_unverified: bool) -> bool {
    c.may_price() || allow_unverified
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rr(c: RateConfidence, as_of: &str) -> RateRef {
        RateRef { rate_id: "r/1".into(), source: "src".into(), as_of: as_of.into(), confidence: c }
    }

    #[test]
    fn date_arithmetic_is_exact() {
        assert_eq!(days_between("2026-10-10", "2026-10-24").unwrap(), 14);
        assert_eq!(days_between("2026-10-24", "2026-10-10").unwrap(), -14);
        assert_eq!(days_between("2024-02-28", "2024-03-01").unwrap(), 2, "2024 is a leap year");
        assert_eq!(days_between("2023-02-28", "2023-03-01").unwrap(), 1);
        assert_eq!(days_between("1999-12-31", "2000-01-01").unwrap(), 1);
        assert_eq!(days_between("2026-01-01", "2027-01-01").unwrap(), 365);
        for bad in ["2026-13-01", "2026-02-30", "26-01-01", "2026/01/01", "", "2023-02-29"] {
            assert!(days_between(bad, "2026-01-01").is_err(), "{bad}");
        }
    }

    #[test]
    fn weak_confidence_is_refused_unless_allowed() {
        let g = Gate::default();
        assert!(g.check(&rr(RateConfidence::High, "2026-10-24")).is_ok());
        assert!(g.check(&rr(RateConfidence::Medium, "2026-10-24")).is_ok());
        assert!(g.check(&rr(RateConfidence::Low, "2026-10-24")).unwrap_err().contains("--allow-unverified"));
        assert!(g.check(&rr(RateConfidence::Unverified, "2026-10-24")).is_err());
        let open = Gate { allow_unverified: true, ..Gate::default() };
        assert!(open.check(&rr(RateConfidence::Unverified, "2026-10-24")).is_ok());
    }

    #[test]
    fn stale_and_future_dated_rates_are_refused() {
        let g = Gate { today: Some("2026-10-24".into()), max_age_days: 60, ..Gate::default() };
        assert!(g.check(&rr(RateConfidence::High, "2026-08-25")).is_ok(), "60 days is allowed");
        assert!(g.check(&rr(RateConfidence::High, "2026-08-24")).unwrap_err().contains("61 days old"));
        assert!(g.check(&rr(RateConfidence::High, "2026-11-01")).unwrap_err().contains("after today"));
        // Allowing unverified does not excuse a stale rate.
        let open = Gate { allow_unverified: true, ..g };
        assert!(open.check(&rr(RateConfidence::Low, "2020-01-01")).is_err());
        assert!(passes(RateConfidence::Low, true) && !passes(RateConfidence::Low, false));
    }
}
