//! A reference to the versioned rate that priced a number, in the spirit of entitlement-derive's `Rate`/`RateId`:
//! the version travels with the figure so a past estimate can be reproduced and a weak source can be refused.

use crate::wire::{obj, s, TermExt, T};
use crate::Res;

/// How far a rate may be trusted. `High`, `Medium` and `Low` are entitlement-derive's labels; `Unverified` is added for
/// a figure with no source at all (an example, a placeholder). `Low` and `Unverified` may not price a spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RateConfidence {
    High,
    Medium,
    Low,
    Unverified,
}

impl RateConfidence {
    pub fn label(self) -> &'static str {
        match self {
            RateConfidence::High => "high",
            RateConfidence::Medium => "medium",
            RateConfidence::Low => "low",
            RateConfidence::Unverified => "unverified",
        }
    }

    pub fn parse(x: &str) -> Res<RateConfidence> {
        match x {
            "high" => Ok(RateConfidence::High),
            "medium" => Ok(RateConfidence::Medium),
            "low" => Ok(RateConfidence::Low),
            "unverified" => Ok(RateConfidence::Unverified),
            other => Err(format!("confidence '{other}' is not one of high, medium, low, unverified")),
        }
    }

    /// True when a figure at this confidence may price a spend. The budget guard refuses the rest unless told otherwise.
    pub fn may_price(self) -> bool {
        matches!(self, RateConfidence::High | RateConfidence::Medium)
    }

    /// The weaker of two: `Unverified` is weakest.
    pub fn weakest(self, o: RateConfidence) -> RateConfidence {
        self.max(o)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateRef {
    pub rate_id: String,
    pub source: String,
    /// `YYYY-MM-DD`, the day the figure was read.
    pub as_of: String,
    pub confidence: RateConfidence,
}

impl RateRef {
    pub fn to_term(&self) -> T {
        obj()
            .with("rate_id", s(&self.rate_id))
            .with("source", s(&self.source))
            .with("as_of", s(&self.as_of))
            .with("confidence", s(self.confidence.label()))
    }

    pub fn from_term(t: &T) -> Res<RateRef> {
        let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("rate ref: missing '{k}'"));
        Ok(RateRef {
            rate_id: st("rate_id")?,
            source: st("source")?,
            as_of: st("as_of")?,
            confidence: RateConfidence::parse(&st("confidence")?)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_high_and_medium_may_price() {
        assert!(RateConfidence::High.may_price() && RateConfidence::Medium.may_price());
        assert!(!RateConfidence::Low.may_price() && !RateConfidence::Unverified.may_price());
        assert_eq!(RateConfidence::High.weakest(RateConfidence::Low), RateConfidence::Low);
        assert_eq!(RateConfidence::Unverified.weakest(RateConfidence::Medium), RateConfidence::Unverified);
        for c in [RateConfidence::High, RateConfidence::Medium, RateConfidence::Low, RateConfidence::Unverified] {
            assert_eq!(RateConfidence::parse(c.label()).unwrap(), c);
        }
        assert!(RateConfidence::parse("certain").is_err());
    }

    #[test]
    fn rate_ref_round_trips() {
        let r =
            RateRef { rate_id: "x/1".into(), source: "https://e.test".into(), as_of: "2026-10-24".into(), confidence: RateConfidence::Low };
        assert_eq!(RateRef::from_term(&r.to_term()).unwrap(), r);
    }
}
