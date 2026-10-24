//! [`Band`]: a quantity with a central value and bounds. Invariants: finite, non-negative, `lo <= p50 <= hi`.
//!
//! A band is not a statistical interval until it is calibrated. Its meaning is stated by the estimate's
//! [`crate::Confidence`]: for `Uncalibrated` it is a stated assumption, nothing more.

use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub p50: f64,
    pub lo: f64,
    pub hi: f64,
}

impl Band {
    /// Validates the invariants. `-0.0` is normalised to `0.0` so the canonical text is stable.
    pub fn new(lo: f64, p50: f64, hi: f64) -> Res<Band> {
        for (n, x) in [("lo", lo), ("p50", p50), ("hi", hi)] {
            if !x.is_finite() || x < 0.0 {
                return Err(format!("band.{n} = {x}: must be finite and >= 0"));
            }
        }
        if !(lo <= p50 && p50 <= hi) {
            return Err(format!("band: need lo <= p50 <= hi, got {lo} <= {p50} <= {hi}"));
        }
        Ok(Band { p50: p50 + 0.0, lo: lo + 0.0, hi: hi + 0.0 })
    }

    /// No spread: a measured value, or a number whose spread is not claimed.
    pub fn point(x: f64) -> Res<Band> {
        Band::new(x, x, x)
    }

    pub fn check(&self) -> Res<()> {
        Band::new(self.lo, self.p50, self.hi).map(|_| ())
    }

    pub fn contains(&self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }

    /// Multiplies every bound by a finite, non-negative factor.
    pub fn scale(&self, k: f64) -> Res<Band> {
        Band::new(self.lo * k, self.p50 * k, self.hi * k)
    }

    /// Adds a constant to every bound.
    pub fn shift(&self, d: f64) -> Res<Band> {
        Band::new(self.lo + d, self.p50 + d, self.hi + d)
    }

    /// Bound-wise sum. Bounds add as if perfectly correlated, which is the conservative reading.
    pub fn add(&self, o: &Band) -> Res<Band> {
        Band::new(self.lo + o.lo, self.p50 + o.p50, self.hi + o.hi)
    }

    /// Applies a monotone non-decreasing function to every bound, so the order is preserved.
    pub fn map_monotone(&self, f: impl Fn(f64) -> f64) -> Res<Band> {
        Band::new(f(self.lo), f(self.p50), f(self.hi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_disorder_negatives_and_non_finite() {
        assert!(Band::new(2.0, 1.0, 3.0).is_err());
        assert!(Band::new(1.0, 2.0, 1.5).is_err());
        assert!(Band::new(-1.0, 0.0, 1.0).is_err());
        assert!(Band::new(0.0, f64::NAN, 1.0).is_err());
        assert!(Band::new(0.0, 1.0, f64::INFINITY).is_err());
        assert!(Band::new(1.0, 2.0, 3.0).is_ok());
    }

    #[test]
    fn negative_zero_is_normalised() {
        let b = Band::new(-0.0, -0.0, 1.0).unwrap();
        assert_eq!(format!("{}", b.lo), "0");
    }

    #[test]
    fn arithmetic_keeps_the_order() {
        let a = Band::new(1.0, 2.0, 4.0).unwrap();
        let b = a.scale(3.0).unwrap().shift(1.0).unwrap();
        assert_eq!((b.lo, b.p50, b.hi), (4.0, 7.0, 13.0));
        assert_eq!(a.add(&a).unwrap(), Band::new(2.0, 4.0, 8.0).unwrap());
        assert!(a.scale(-1.0).is_err());
        assert!(a.contains(2.0) && !a.contains(4.5));
    }
}
