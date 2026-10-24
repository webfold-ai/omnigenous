//! Integer money with an explicit asset.
//!
//! [`Minor`] has the semantics of `payments_amount::Cents` (the platform's money type): a signed `i128` count of
//! an asset's minor units, one-to-one with `Cents::new(minor)` / `Cents::minor()`. [`Asset`] is `(code, scale)` as
//! in `payments_amount::Asset::new(code, scale)`, without chains and mints, which a compute price never carries.
//! `USD/2` and `USD/6` are different assets here as there: a price quoted to the micro-dollar is `USD/6`.
//!
//! This crate does not depend on the payments workspace (it stays std + hashtrinity). The mapping is documented in
//! `docs/substrates.md`, "Money stack integration", and is mechanical.
//!
//! There is no conversion from a float except [`Minor::from_f64_half_even`], which is named for what it does and is
//! used once per band endpoint at the end of a pricing computation. Text goes in through [`Minor::parse_minor_units`]
//! (integer text only) and [`parse_decimal_minor`] (a decimal with no more digits than the asset's scale, read
//! digit by digit, never through a float). In JSON an amount is a string of digits, as on the payments wire.

use crate::Res;

/// A unit of account: an upper-case code and the number of minor-unit digits.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Asset {
    code: String,
    scale: u8,
}

pub const MAX_SCALE: u8 = 18;
pub const MAX_CODE_LEN: usize = 17;

impl Asset {
    pub fn new(code: &str, scale: u8) -> Res<Asset> {
        let mut chars = code.chars();
        let ok = code.len() <= MAX_CODE_LEN
            && chars.next().is_some_and(|c| c.is_ascii_uppercase())
            && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        if !ok {
            return Err(format!("asset code '{code}': need [A-Z][A-Z0-9]* of at most {MAX_CODE_LEN} characters"));
        }
        if scale > MAX_SCALE {
            return Err(format!("asset scale {scale}: at most {MAX_SCALE}"));
        }
        Ok(Asset { code: code.to_string(), scale })
    }

    /// US dollars to the micro-dollar, the unit every provider price in this repo is quoted in.
    pub fn usd_micro() -> Asset {
        Asset { code: "USD".to_string(), scale: 6 }
    }

    pub fn code(&self) -> &str {
        &self.code
    }

    pub fn scale(&self) -> u8 {
        self.scale
    }

    /// `CODE/scale`, the ledger's own text form.
    pub fn label(&self) -> String {
        format!("{}/{}", self.code, self.scale)
    }

    pub fn parse(text: &str) -> Res<Asset> {
        let (code, scale) = text.split_once('/').ok_or_else(|| format!("asset '{text}': expected CODE/scale, e.g. USD/6"))?;
        let scale: u8 = scale.parse().map_err(|_| format!("asset '{text}': scale is not a small integer"))?;
        Asset::new(code, scale)
    }

    /// Minor units per whole unit as a float, for display and for deriving per-second rates only.
    pub fn unit_f64(&self) -> f64 {
        10f64.powi(i32::from(self.scale))
    }
}

/// A signed count of minor units. Same semantics as `payments_amount::Cents`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Minor(i128);

impl Minor {
    pub const ZERO: Minor = Minor(0);

    pub const fn new(minor: i128) -> Minor {
        Minor(minor)
    }

    pub const fn minor(self) -> i128 {
        self.0
    }

    pub fn checked_add(self, o: Minor) -> Option<Minor> {
        self.0.checked_add(o.0).map(Minor)
    }

    pub fn saturating_add(self, o: Minor) -> Minor {
        Minor(self.0.saturating_add(o.0))
    }

    pub fn checked_mul_count(self, n: i128) -> Option<Minor> {
        self.0.checked_mul(n).map(Minor)
    }

    /// Divides by `den`, rounding half to even, as `Cents::round_half_even_div`.
    pub fn round_half_even_div(self, den: i128) -> Option<Minor> {
        if den == 0 {
            return None;
        }
        let q = self.0 / den;
        let r = self.0 % den;
        if r == 0 {
            return Some(Minor(q));
        }
        let sign: i128 = if (self.0 < 0) != (den < 0) { -1 } else { 1 };
        let doubled = r.abs().saturating_mul(2);
        let out = match doubled.cmp(&den.abs()) {
            std::cmp::Ordering::Less => q,
            std::cmp::Ordering::Greater => q + sign,
            std::cmp::Ordering::Equal => {
                if q % 2 == 0 {
                    q
                } else {
                    q + sign
                }
            }
        };
        Some(Minor(out))
    }

    /// Integer text only: optional sign, ASCII digits. Refuses a decimal point, an exponent and whitespace.
    pub fn parse_minor_units(input: &str) -> Res<Minor> {
        let digits = input.strip_prefix(['-', '+']).unwrap_or(input);
        if digits.is_empty() {
            return Err("amount is empty".into());
        }
        if digits.contains(['.', ',']) {
            return Err(format!("amount '{input}' has a fractional part; minor units are integers"));
        }
        if digits.contains(['e', 'E']) {
            return Err(format!("amount '{input}' uses an exponent; minor units are integers"));
        }
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("amount '{input}' contains a non-digit character"));
        }
        let mag: i128 = digits.parse().map_err(|_| format!("amount '{input}' does not fit in i128"))?;
        Ok(Minor(if input.starts_with('-') { -mag } else { mag }))
    }

    /// The one float-to-money path: round half to even, refuse non-finite and absurd magnitudes. Used once per band
    /// endpoint at the end of a pricing computation, so a rounding error is at most half a minor unit per endpoint.
    pub fn from_f64_half_even(x: f64) -> Res<Minor> {
        if !x.is_finite() || x.abs() > 1e30 {
            return Err(format!("cannot turn {x} into minor units"));
        }
        Ok(Minor(x.round_ties_even() as i128))
    }

    /// Lossy, for display and for dividing into a per-second figure. Never feed the result back into money.
    pub fn to_f64_lossy(self) -> f64 {
        self.0 as f64
    }
}

/// A decimal number as text, read exactly into minor units of `scale` digits. `"2.39"` at scale 6 is `2390000`.
/// Refuses an exponent, a sign, and more fractional digits than the scale (that would be rounding, which is a decision).
pub fn parse_decimal_minor(text: &str, scale: u8) -> Res<Minor> {
    if text.is_empty() || text.contains(['e', 'E', '-', '+', ' ']) {
        return Err(format!("amount '{text}': plain non-negative decimal expected (no sign, no exponent)"));
    }
    let (whole, frac) = text.split_once('.').unwrap_or((text, ""));
    if whole.is_empty() && frac.is_empty() || !whole.bytes().all(|b| b.is_ascii_digit()) || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("amount '{text}': not a decimal number"));
    }
    if frac.len() > usize::from(scale) {
        return Err(format!("amount '{text}': more than {scale} fractional digits; refusing to round a price"));
    }
    let padded = format!("{whole}{frac}{}", "0".repeat(usize::from(scale) - frac.len()));
    let v: i128 = padded
        .trim_start_matches('0')
        .parse()
        .or_else(|_| if padded.chars().all(|c| c == '0') { Ok(0) } else { Err(()) })
        .map_err(|()| format!("amount '{text}': too large"))?;
    Ok(Minor(v))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Money {
    pub asset: Asset,
    pub amount: Minor,
}

/// A cost with bounds, in one asset. Invariant: `0 <= lo <= p50 <= hi`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostBand {
    pub asset: Asset,
    pub lo: Minor,
    pub p50: Minor,
    pub hi: Minor,
}

impl CostBand {
    pub fn new(asset: Asset, lo: Minor, p50: Minor, hi: Minor) -> Res<CostBand> {
        if lo < Minor::ZERO || !(lo <= p50 && p50 <= hi) {
            return Err(format!("cost band: need 0 <= lo <= p50 <= hi, got {} {} {}", lo.minor(), p50.minor(), hi.minor()));
        }
        Ok(CostBand { asset, lo, p50, hi })
    }

    pub fn check(&self) -> Res<()> {
        CostBand::new(self.asset.clone(), self.lo, self.p50, self.hi).map(|_| ())
    }

    /// Rounds each float endpoint once, half to even. Rounding is monotone, so the order survives.
    pub fn from_f64(asset: &Asset, lo: f64, p50: f64, hi: f64) -> Res<CostBand> {
        CostBand::new(asset.clone(), Minor::from_f64_half_even(lo)?, Minor::from_f64_half_even(p50)?, Minor::from_f64_half_even(hi)?)
    }

    /// `n` identical runs (seeds). Overflow is an error, not a wrap.
    pub fn times(&self, n: u64) -> Res<CostBand> {
        let m = |x: Minor| x.checked_mul_count(i128::from(n)).ok_or_else(|| "cost overflow".to_string());
        CostBand::new(self.asset.clone(), m(self.lo)?, m(self.p50)?, m(self.hi)?)
    }

    pub fn add(&self, o: &CostBand) -> Res<CostBand> {
        if self.asset != o.asset {
            return Err(format!("cannot add {} and {}: no FX in this crate", self.asset.label(), o.asset.label()));
        }
        let a = |x: Minor, y: Minor| x.checked_add(y).ok_or_else(|| "cost overflow".to_string());
        CostBand::new(self.asset.clone(), a(self.lo, o.lo)?, a(self.p50, o.p50)?, a(self.hi, o.hi)?)
    }

    /// Whole units as a float, for display and for comparing with a legacy float. Lossy by design.
    pub fn p50_units(&self) -> f64 {
        self.p50.to_f64_lossy() / self.asset.unit_f64()
    }
}

/// One priced component of an estimate, at the central value, naming the versioned rate that priced it
/// (ADR-0003: the rate version travels with the number). Quantities are integer milli-units of `unit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostLine {
    pub component: String,
    pub rate_id: String,
    pub unit: String,
    pub quantity_milli: i128,
    pub amount: Minor,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minor_text_refuses_what_cents_refuses() {
        assert_eq!(Minor::parse_minor_units("1000").unwrap().minor(), 1000);
        assert_eq!(Minor::parse_minor_units("-5").unwrap().minor(), -5);
        for bad in ["1000.5", "1e3", "1 000", "0x10", "", "-", "1,5"] {
            assert!(Minor::parse_minor_units(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn decimal_text_is_read_exactly() {
        assert_eq!(parse_decimal_minor("2.39", 6).unwrap().minor(), 2_390_000);
        assert_eq!(parse_decimal_minor("0.001097", 6).unwrap().minor(), 1097);
        assert_eq!(parse_decimal_minor("7", 6).unwrap().minor(), 7_000_000);
        assert_eq!(parse_decimal_minor("0", 6).unwrap().minor(), 0);
        assert_eq!(parse_decimal_minor("0.0000", 6).unwrap().minor(), 0);
        assert!(parse_decimal_minor("0.0000001", 6).is_err(), "more digits than the scale is refused, not rounded");
        for bad in ["1e-3", "-1", "+1", "", ".", "1.2.3", "a"] {
            assert!(parse_decimal_minor(bad, 6).is_err(), "{bad}");
        }
    }

    #[test]
    fn rounding_is_half_to_even() {
        let r = |x: f64| Minor::from_f64_half_even(x).unwrap().minor();
        assert_eq!((r(0.5), r(1.5), r(2.5), r(-0.5), r(-1.5)), (0, 2, 2, 0, -2));
        assert_eq!(r(1091666.6667), 1_091_667);
        assert!(Minor::from_f64_half_even(f64::NAN).is_err());
        assert!(Minor::from_f64_half_even(f64::INFINITY).is_err());
        assert_eq!(Minor::new(5).round_half_even_div(2).unwrap().minor(), 2);
        assert_eq!(Minor::new(7).round_half_even_div(2).unwrap().minor(), 4);
        assert_eq!(Minor::new(-5).round_half_even_div(2).unwrap().minor(), -2);
        assert_eq!(Minor::new(-7).round_half_even_div(2).unwrap().minor(), -4);
        assert_eq!(Minor::new(8).round_half_even_div(3).unwrap().minor(), 3);
        assert_eq!(Minor::new(-8).round_half_even_div(3).unwrap().minor(), -3);
        assert_eq!(Minor::new(1).round_half_even_div(0), None);
    }

    #[test]
    fn asset_validation_and_labels() {
        assert_eq!(Asset::usd_micro().label(), "USD/6");
        assert_eq!(Asset::parse("AUD/6").unwrap(), Asset::new("AUD", 6).unwrap());
        assert_ne!(Asset::new("USD", 2).unwrap(), Asset::new("USD", 6).unwrap());
        for bad in ["usd/2", "USD", "USD/99", "1USD/2", "/2"] {
            assert!(Asset::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn cost_bands_keep_order_scale_and_refuse_mixed_assets() {
        let a = Asset::usd_micro();
        let b = CostBand::from_f64(&a, 10.4, 12.5, 20.6).unwrap();
        assert_eq!((b.lo.minor(), b.p50.minor(), b.hi.minor()), (10, 12, 21));
        assert_eq!(b.times(3).unwrap().hi.minor(), 63);
        assert!(CostBand::new(a.clone(), Minor::new(2), Minor::new(1), Minor::new(3)).is_err());
        assert!(CostBand::new(a.clone(), Minor::new(-1), Minor::new(1), Minor::new(3)).is_err());
        let other = CostBand::from_f64(&Asset::new("AUD", 6).unwrap(), 1.0, 1.0, 1.0).unwrap();
        assert!(b.add(&other).unwrap_err().contains("no FX"));
        assert_eq!(b.add(&b).unwrap().p50.minor(), 24);
        let huge = CostBand::new(a, Minor::new(i128::MAX / 2 + 1), Minor::new(i128::MAX / 2 + 1), Minor::new(i128::MAX / 2 + 1)).unwrap();
        assert!(huge.times(2).is_err());
    }
}
