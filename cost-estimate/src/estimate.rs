//! [`Estimate`]: the one result type. Produced by estimators (time, memory, energy) and completed by a pricing stage
//! (cost, rate references). Unknown is `None`, never zero.
//!
//! Canonical encoding: [`Estimate::canonical_json`] is keys sorted, no whitespace, numbers as Rust prints them (the
//! shortest text that reads back to the same `f64`), money and byte counts as digit strings. The same estimate always
//! gives the same bytes, so [`Estimate::digest`] can be frozen into a sealed record before a run. Decoding is strict:
//! unknown keys are rejected, and `decode(encode(e)) == e` for every valid estimate.

use crate::band::Band;
use crate::money::{Asset, CostBand, CostLine, Minor};
use crate::rate::RateRef;
use crate::wire::{arr, canonical, f, obj, only, opt_f, opt_s, parse_json, s, TermExt, T};
use crate::{sha256_hex, Res};

pub const ESTIMATE_SCHEMA: u32 = 1;

/// What the estimate is about: the cell a calibration is keyed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subject {
    /// `serverless`, `rental`, `vm`, `owned`, `cpu`; `None` for a pure time estimate that has not met a price yet.
    pub substrate: Option<String>,
    pub provider: String,
    pub sku: String,
    /// The hardware class: a GPU name or `cpu`.
    pub hardware: String,
    pub count: u32,
}

impl Subject {
    /// `H100x2`, `cpu`: the hardware half of a calibration cell.
    pub fn hardware_label(&self) -> String {
        if self.hardware == "cpu" {
            "cpu".to_string()
        } else {
            format!("{}x{}", self.hardware, self.count)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feasibility {
    Feasible,
    Infeasible(String),
    /// Not established. Never read as feasible.
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    Provision,
    Startup,
    Run,
    Idle,
    Restart,
    Teardown,
    Fw,
    Bw,
    Optim,
    Comm,
    Bubble,
    Other(String),
}

impl Phase {
    pub fn name(&self) -> String {
        match self {
            Phase::Provision => "provision".into(),
            Phase::Startup => "startup".into(),
            Phase::Run => "run".into(),
            Phase::Idle => "idle".into(),
            Phase::Restart => "restart".into(),
            Phase::Teardown => "teardown".into(),
            Phase::Fw => "fw".into(),
            Phase::Bw => "bw".into(),
            Phase::Optim => "optim".into(),
            Phase::Comm => "comm".into(),
            Phase::Bubble => "bubble".into(),
            Phase::Other(x) => format!("other:{x}"),
        }
    }

    pub fn parse(x: &str) -> Phase {
        match x {
            "provision" => Phase::Provision,
            "startup" => Phase::Startup,
            "run" => Phase::Run,
            "idle" => Phase::Idle,
            "restart" => Phase::Restart,
            "teardown" => Phase::Teardown,
            "fw" => Phase::Fw,
            "bw" => Phase::Bw,
            "optim" => Phase::Optim,
            "comm" => Phase::Comm,
            "bubble" => Phase::Bubble,
            other => Phase::Other(other.strip_prefix("other:").unwrap_or(other).to_string()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhaseTime {
    pub phase: Phase,
    pub seconds: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemComponent {
    pub name: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemTier {
    /// `hbm`, `host`, `disk`.
    pub tier: String,
    pub capacity_bytes: Option<u64>,
    pub components: Vec<MemComponent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemEstimate {
    pub tiers: Vec<MemTier>,
}

impl MemEstimate {
    /// `Some(true)` only when every tier's capacity is known and its components fit. Unknown capacity gives `None`.
    pub fn fits(&self) -> Option<bool> {
        let mut all = true;
        for t in &self.tiers {
            let cap = t.capacity_bytes?;
            let used: u128 = t.components.iter().map(|c| u128::from(c.bytes)).sum();
            all &= used <= u128::from(cap);
        }
        Some(all)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyBasis {
    /// Read from a meter (an `EnergyRecord`).
    Measured,
    /// Computed from a nominal power figure and a duration. Labelled as such wherever it is shown.
    Modelled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Energy {
    pub kwh: Band,
    pub kg_co2e: Option<Band>,
    pub basis: EnergyBasis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// A person typed the number (`est_seconds`, `sec_per_step`).
    Declared,
    Analytic,
    Regression,
    Measured,
    Heuristic,
}

impl Method {
    pub fn label(self) -> &'static str {
        match self {
            Method::Declared => "declared",
            Method::Analytic => "analytic",
            Method::Regression => "regression",
            Method::Measured => "measured",
            Method::Heuristic => "heuristic",
        }
    }

    fn parse(x: &str) -> Res<Method> {
        [Method::Declared, Method::Analytic, Method::Regression, Method::Measured, Method::Heuristic]
            .into_iter()
            .find(|m| m.label() == x)
            .ok_or_else(|| format!("method '{x}' is not known"))
    }
}

/// How far to trust the bands. Named `Fidelity` because `confidence` already means high/medium/low on a RATE
/// (payments' entitlement-derive, and [`crate::RateConfidence`]); this is about the estimate, not its inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum Fidelity {
    /// Nobody has compared this estimator with a measurement. The bands are assumptions.
    Uncalibrated,
    /// Compared with `n` measurements: mean absolute percentage error and mean signed relative error (measured over
    /// predicted, minus one; positive means the estimator ran low).
    Calibrated { n: u32, mape: f64, bias: f64 },
    /// The numbers are a measurement.
    Measured,
}

impl Fidelity {
    pub fn label(&self) -> String {
        match self {
            Fidelity::Uncalibrated => "uncalibrated".into(),
            Fidelity::Calibrated { n, mape, bias } => format!("calibrated(n={n}, mape={:.1}%, bias={:+.1}%)", mape * 100.0, bias * 100.0),
            Fidelity::Measured => "measured".into(),
        }
    }

    /// True when the upper bound may be used for a guard without a safety factor on top.
    pub fn bound_is_earned(&self) -> bool {
        !matches!(self, Fidelity::Uncalibrated)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Provenance {
    /// `declared@0.1.0`, `harness-substrate@0.1.0`, a later `llm-perf-model@...`.
    pub estimator: String,
    pub method: Method,
    pub fidelity: Fidelity,
    /// sha256 of whatever inputs the estimator hashed, if it did.
    pub inputs_sha: Option<String>,
    pub calibration_id: Option<String>,
    /// Every versioned rate that priced this estimate.
    pub rates: Vec<RateRef>,
    /// Every assumption, in words. An estimate with an unstated assumption is a bug.
    pub assumptions: Vec<String>,
    /// The inputs that are NAMED PLACEHOLDERS rather than measurements or sourced figures, tcofold's convention
    /// (`tainted`): whatever shows this estimate must label it SYNTHETIC while the list is non-empty.
    pub synthetic: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    pub schema: u32,
    pub subject: Subject,
    pub step_s: Option<Band>,
    /// Wall time for one run, including provisioning, startup, idle billing and expected restarts.
    pub total_s: Option<Band>,
    pub tokens_per_s: Option<Band>,
    /// Model FLOPs utilisation in `[0, 1]`, against the matrix peak, when an estimator knows it.
    pub mfu: Option<f64>,
    pub phases: Vec<PhaseTime>,
    pub mem: Option<MemEstimate>,
    pub feasibility: Feasibility,
    /// Money for one run, in one asset, in minor units. `None` until priced; `None` when any required rate is unknown.
    pub cost: Option<CostBand>,
    /// What `cost.p50` is made of, rate by rate.
    pub lines: Vec<CostLine>,
    pub energy: Option<Energy>,
    pub provenance: Provenance,
}

impl Estimate {
    /// An estimate that knows nothing yet: every optional is `None`, feasibility is `Unknown`.
    pub fn empty(subject: Subject, estimator: &str, method: Method) -> Estimate {
        Estimate {
            schema: ESTIMATE_SCHEMA,
            subject,
            step_s: None,
            total_s: None,
            tokens_per_s: None,
            mfu: None,
            phases: vec![],
            mem: None,
            feasibility: Feasibility::Unknown,
            cost: None,
            lines: vec![],
            energy: None,
            provenance: Provenance {
                estimator: estimator.to_string(),
                method,
                fidelity: Fidelity::Uncalibrated,
                inputs_sha: None,
                calibration_id: None,
                rates: vec![],
                assumptions: vec![],
                synthetic: vec![],
            },
        }
    }

    pub fn validate(&self) -> Res<()> {
        for b in [&self.step_s, &self.total_s, &self.tokens_per_s].into_iter().flatten() {
            b.check()?;
        }
        if let Some(m) = self.mfu {
            if !(m.is_finite() && (0.0..=1.0).contains(&m)) {
                return Err(format!("mfu {m}: must be in [0, 1]"));
            }
        }
        for p in &self.phases {
            if !(p.seconds.is_finite() && p.seconds >= 0.0) {
                return Err(format!("phase {}: seconds must be finite and >= 0", p.phase.name()));
            }
        }
        if let Some(c) = &self.cost {
            c.check()?;
        }
        if let Some(e) = &self.energy {
            e.kwh.check()?;
            if let Some(k) = &e.kg_co2e {
                k.check()?;
            }
        }
        if let Fidelity::Calibrated { mape, bias, .. } = &self.provenance.fidelity {
            if !(mape.is_finite() && *mape >= 0.0 && bias.is_finite()) {
                return Err("calibrated fidelity: mape must be finite and >= 0, bias finite".into());
            }
        }
        Ok(())
    }

    /// True while any input is a named placeholder (tcofold's `tainted`). Display it as SYNTHETIC.
    pub fn tainted(&self) -> bool {
        !self.provenance.synthetic.is_empty()
    }

    /// Cost lines whose rates are not trusted to price a spend. Empty means every rate may price.
    pub fn weak_rates(&self) -> Vec<&RateRef> {
        self.provenance.rates.iter().filter(|r| !r.confidence.may_price()).collect()
    }

    // ---- encoding ----------------------------------------------------------------------------------------

    pub fn to_term(&self) -> Res<T> {
        self.validate()?;
        let band = |b: &Option<Band>| b.map_or(T::Nb, |b| band_term(&b));
        let mem = match &self.mem {
            None => T::Nb,
            Some(m) => obj().with(
                "tiers",
                arr(m
                    .tiers
                    .iter()
                    .map(|t| {
                        obj().with("tier", s(&t.tier)).with("capacity_bytes", t.capacity_bytes.map_or(T::Nb, |c| s(c.to_string()))).with(
                            "components",
                            arr(t
                                .components
                                .iter()
                                .map(|c| obj().with("name", s(&c.name)).with("bytes", s(c.bytes.to_string())))
                                .collect()),
                        )
                    })
                    .collect()),
            ),
        };
        let feas = match &self.feasibility {
            Feasibility::Feasible => obj().with("state", s("feasible")).with("reason", T::Nb),
            Feasibility::Infeasible(r) => obj().with("state", s("infeasible")).with("reason", s(r)),
            Feasibility::Unknown => obj().with("state", s("unknown")).with("reason", T::Nb),
        };
        let cost = match &self.cost {
            None => T::Nb,
            Some(c) => obj()
                .with("asset", s(c.asset.label()))
                .with("lo", s(c.lo.minor().to_string()))
                .with("p50", s(c.p50.minor().to_string()))
                .with("hi", s(c.hi.minor().to_string())),
        };
        let lines = arr(self
            .lines
            .iter()
            .map(|l| {
                obj()
                    .with("component", s(&l.component))
                    .with("rate_id", s(&l.rate_id))
                    .with("unit", s(&l.unit))
                    .with("quantity_milli", s(l.quantity_milli.to_string()))
                    .with("amount", s(l.amount.minor().to_string()))
            })
            .collect());
        let energy = match &self.energy {
            None => T::Nb,
            Some(e) => obj()
                .with("kwh", band_term(&e.kwh))
                .with("kg_co2e", e.kg_co2e.map_or(T::Nb, |b| band_term(&b)))
                .with("basis", s(if e.basis == EnergyBasis::Measured { "measured" } else { "modelled" })),
        };
        let fid = match &self.provenance.fidelity {
            Fidelity::Uncalibrated => obj().with("kind", s("uncalibrated")),
            Fidelity::Calibrated { n, mape, bias } => {
                obj().with("kind", s("calibrated")).with("n", crate::wire::i(i64::from(*n))).with("mape", f(*mape)).with("bias", f(*bias))
            }
            Fidelity::Measured => obj().with("kind", s("measured")),
        };
        let p = &self.provenance;
        Ok(obj()
            .with("schema", crate::wire::i(i64::from(self.schema)))
            .with(
                "subject",
                obj()
                    .with("substrate", opt_s(self.subject.substrate.as_deref()))
                    .with("provider", s(&self.subject.provider))
                    .with("sku", s(&self.subject.sku))
                    .with("hardware", s(&self.subject.hardware))
                    .with("count", crate::wire::i(i64::from(self.subject.count))),
            )
            .with("step_s", band(&self.step_s))
            .with("total_s", band(&self.total_s))
            .with("tokens_per_s", band(&self.tokens_per_s))
            .with("mfu", opt_f(self.mfu))
            .with("phases", arr(self.phases.iter().map(|p| obj().with("phase", s(p.phase.name())).with("seconds", f(p.seconds))).collect()))
            .with("mem", mem)
            .with("feasibility", feas)
            .with("cost", cost)
            .with("lines", lines)
            .with("energy", energy)
            .with(
                "provenance",
                obj()
                    .with("estimator", s(&p.estimator))
                    .with("method", s(p.method.label()))
                    .with("fidelity", fid)
                    .with("inputs_sha", opt_s(p.inputs_sha.as_deref()))
                    .with("calibration_id", opt_s(p.calibration_id.as_deref()))
                    .with("rates", arr(p.rates.iter().map(|r| r.to_term()).collect()))
                    .with("assumptions", arr(p.assumptions.iter().map(s).collect()))
                    .with("synthetic", arr(p.synthetic.iter().map(s).collect())),
            ))
    }

    /// The bytes that are hashed and frozen. Fails on an invalid estimate rather than encoding a lie.
    pub fn canonical_json(&self) -> Res<String> {
        Ok(canonical(&self.to_term()?))
    }

    /// sha256 of the canonical bytes, lowercase hex.
    pub fn digest(&self) -> Res<String> {
        Ok(sha256_hex(self.canonical_json()?.as_bytes()))
    }

    pub fn from_json(text: &str) -> Res<Estimate> {
        Estimate::from_term(&parse_json(text)?)
    }

    pub fn from_term(t: &T) -> Res<Estimate> {
        only(
            t,
            &[
                "schema",
                "subject",
                "step_s",
                "total_s",
                "tokens_per_s",
                "mfu",
                "phases",
                "mem",
                "feasibility",
                "cost",
                "lines",
                "energy",
                "provenance",
            ],
            "estimate",
        )?;
        let schema = t.get("schema").and_then(|v| v.as_u64()).ok_or("estimate: missing schema")?;
        if schema != u64::from(ESTIMATE_SCHEMA) {
            return Err(format!("estimate schema {schema}: this build reads {ESTIMATE_SCHEMA}"));
        }
        let need = |k: &str| t.get(k).ok_or(format!("estimate: missing '{k}'"));
        let st = |o: &T, k: &str| o.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("estimate: missing string '{k}'"));
        let sub = need("subject")?;
        only(sub, &["substrate", "provider", "sku", "hardware", "count"], "subject")?;
        let subject = Subject {
            substrate: sub.get("substrate").and_then(|v| v.as_str()).map(str::to_string),
            provider: st(sub, "provider")?,
            sku: st(sub, "sku")?,
            hardware: st(sub, "hardware")?,
            count: sub.get("count").and_then(|v| v.as_u64()).and_then(|c| u32::try_from(c).ok()).ok_or("subject: bad count")?,
        };
        let band_of = |k: &str| -> Res<Option<Band>> {
            match need(k)? {
                T::Nb => Ok(None),
                b => band_from(b).map(Some),
            }
        };
        let mfu = match need("mfu")? {
            T::Nb => None,
            v => Some(v.as_f64().ok_or("estimate: mfu is not a number")?),
        };
        let phases = need("phases")?
            .as_arr()
            .ok_or("estimate: phases is not a list")?
            .iter()
            .map(|p| {
                only(p, &["phase", "seconds"], "phase")?;
                Ok(PhaseTime {
                    phase: Phase::parse(&st(p, "phase")?),
                    seconds: p.get("seconds").and_then(|v| v.as_f64()).ok_or("phase: missing seconds")?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let mem = match need("mem")? {
            T::Nb => None,
            m => {
                only(m, &["tiers"], "mem")?;
                let tiers = m
                    .get("tiers")
                    .and_then(|v| v.as_arr())
                    .ok_or("mem: missing tiers")?
                    .iter()
                    .map(|tt| {
                        only(tt, &["tier", "capacity_bytes", "components"], "mem tier")?;
                        let cap = match tt.get("capacity_bytes") {
                            None | Some(T::Nb) => None,
                            Some(v) => Some(v.as_str().and_then(|x| x.parse::<u64>().ok()).ok_or("mem: bad capacity_bytes")?),
                        };
                        let components = tt
                            .get("components")
                            .and_then(|v| v.as_arr())
                            .ok_or("mem tier: missing components")?
                            .iter()
                            .map(|c| {
                                only(c, &["name", "bytes"], "mem component")?;
                                Ok(MemComponent {
                                    name: st(c, "name")?,
                                    bytes: c.get("bytes").and_then(|v| v.as_str()).and_then(|x| x.parse().ok()).ok_or("mem: bad bytes")?,
                                })
                            })
                            .collect::<Res<Vec<_>>>()?;
                        Ok(MemTier { tier: st(tt, "tier")?, capacity_bytes: cap, components })
                    })
                    .collect::<Res<Vec<_>>>()?;
                Some(MemEstimate { tiers })
            }
        };
        let fe = need("feasibility")?;
        only(fe, &["state", "reason"], "feasibility")?;
        let feasibility = match st(fe, "state")?.as_str() {
            "feasible" => Feasibility::Feasible,
            "infeasible" => Feasibility::Infeasible(st(fe, "reason")?),
            "unknown" => Feasibility::Unknown,
            other => return Err(format!("feasibility '{other}' is not known")),
        };
        let cost = match need("cost")? {
            T::Nb => None,
            c => {
                only(c, &["asset", "lo", "p50", "hi"], "cost")?;
                let m = |k: &str| Minor::parse_minor_units(&st(c, k)?);
                Some(CostBand::new(Asset::parse(&st(c, "asset")?)?, m("lo")?, m("p50")?, m("hi")?)?)
            }
        };
        let lines = need("lines")?
            .as_arr()
            .ok_or("estimate: lines is not a list")?
            .iter()
            .map(|l| {
                only(l, &["component", "rate_id", "unit", "quantity_milli", "amount"], "cost line")?;
                Ok(CostLine {
                    component: st(l, "component")?,
                    rate_id: st(l, "rate_id")?,
                    unit: st(l, "unit")?,
                    quantity_milli: st(l, "quantity_milli")?.parse().map_err(|_| "cost line: bad quantity_milli".to_string())?,
                    amount: Minor::parse_minor_units(&st(l, "amount")?)?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let energy = match need("energy")? {
            T::Nb => None,
            e => {
                only(e, &["kwh", "kg_co2e", "basis"], "energy")?;
                Some(Energy {
                    kwh: band_from(e.get("kwh").ok_or("energy: missing kwh")?)?,
                    kg_co2e: match e.get("kg_co2e") {
                        None | Some(T::Nb) => None,
                        Some(b) => Some(band_from(b)?),
                    },
                    basis: match st(e, "basis")?.as_str() {
                        "measured" => EnergyBasis::Measured,
                        "modelled" => EnergyBasis::Modelled,
                        other => return Err(format!("energy basis '{other}' is not known")),
                    },
                })
            }
        };
        let pv = need("provenance")?;
        only(pv, &["estimator", "method", "fidelity", "inputs_sha", "calibration_id", "rates", "assumptions", "synthetic"], "provenance")?;
        let cf = pv.get("fidelity").ok_or("provenance: missing fidelity")?;
        let fidelity = match st(cf, "kind")?.as_str() {
            "uncalibrated" => Fidelity::Uncalibrated,
            "measured" => Fidelity::Measured,
            "calibrated" => Fidelity::Calibrated {
                n: cf.get("n").and_then(|v| v.as_u64()).and_then(|x| u32::try_from(x).ok()).ok_or("fidelity: bad n")?,
                mape: cf.get("mape").and_then(|v| v.as_f64()).ok_or("fidelity: bad mape")?,
                bias: cf.get("bias").and_then(|v| v.as_f64()).ok_or("fidelity: bad bias")?,
            },
            other => return Err(format!("fidelity kind '{other}' is not known")),
        };
        let provenance = Provenance {
            estimator: st(pv, "estimator")?,
            method: Method::parse(&st(pv, "method")?)?,
            fidelity,
            inputs_sha: pv.get("inputs_sha").and_then(|v| v.as_str()).map(str::to_string),
            calibration_id: pv.get("calibration_id").and_then(|v| v.as_str()).map(str::to_string),
            rates: pv
                .get("rates")
                .and_then(|v| v.as_arr())
                .ok_or("provenance: missing rates")?
                .iter()
                .map(RateRef::from_term)
                .collect::<Res<Vec<_>>>()?,
            synthetic: pv
                .get("synthetic")
                .and_then(|v| v.as_arr())
                .ok_or("provenance: missing synthetic")?
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect(),
            assumptions: pv
                .get("assumptions")
                .and_then(|v| v.as_arr())
                .ok_or("provenance: missing assumptions")?
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect(),
        };
        let e = Estimate {
            schema: ESTIMATE_SCHEMA,
            subject,
            step_s: band_of("step_s")?,
            total_s: band_of("total_s")?,
            tokens_per_s: band_of("tokens_per_s")?,
            mfu,
            phases,
            mem,
            feasibility,
            cost,
            lines,
            energy,
            provenance,
        };
        e.validate()?;
        Ok(e)
    }
}

fn band_term(b: &Band) -> T {
    obj().with("lo", f(b.lo)).with("p50", f(b.p50)).with("hi", f(b.hi))
}

fn band_from(t: &T) -> Res<Band> {
    only(t, &["lo", "p50", "hi"], "band")?;
    let g = |k: &str| t.get(k).and_then(|v| v.as_f64()).ok_or(format!("band: missing '{k}'"));
    Band::new(g("lo")?, g("p50")?, g("hi")?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn full() -> Estimate {
        let mut e = Estimate::empty(
            Subject { substrate: Some("rental".into()), provider: "verda".into(), sku: "H100".into(), hardware: "H100".into(), count: 2 },
            "test@0.1.0",
            Method::Analytic,
        );
        e.step_s = Some(Band::new(0.4, 0.5, 0.9).unwrap());
        e.total_s = Some(Band::new(1000.0, 1100.5, 1700.25).unwrap());
        e.tokens_per_s = Some(Band::new(1e5, 1.5e5, 2e5).unwrap());
        e.mfu = Some(0.41);
        e.phases = vec![
            PhaseTime { phase: Phase::Startup, seconds: 30.0 },
            PhaseTime { phase: Phase::Run, seconds: 1000.0 },
            PhaseTime { phase: Phase::Other("ckpt".into()), seconds: 1.5 },
        ];
        e.mem = Some(MemEstimate {
            tiers: vec![MemTier {
                tier: "hbm".into(),
                capacity_bytes: Some(80 << 30),
                components: vec![
                    MemComponent { name: "weights".into(), bytes: 40 << 30 },
                    MemComponent { name: "acts".into(), bytes: 20 << 30 },
                ],
            }],
        });
        e.feasibility = Feasibility::Feasible;
        e.cost = Some(CostBand::new(Asset::usd_micro(), Minor::new(1_000_000), Minor::new(1_200_000), Minor::new(1_900_000)).unwrap());
        e.lines = vec![CostLine {
            component: "compute".into(),
            rate_id: "r/1".into(),
            unit: "gpu-second".into(),
            quantity_milli: 2_200_000,
            amount: Minor::new(1_200_000),
        }];
        e.energy = Some(Energy {
            kwh: Band::new(0.5, 0.6, 0.8).unwrap(),
            kg_co2e: Some(Band::new(0.05, 0.06, 0.08).unwrap()),
            basis: EnergyBasis::Modelled,
        });
        e.provenance.fidelity = Fidelity::Calibrated { n: 25, mape: 0.12, bias: -0.03 };
        e.provenance.inputs_sha = Some("ab".repeat(32));
        e.provenance.calibration_id = Some("cal-1".into());
        e.provenance.rates = vec![RateRef {
            rate_id: "r/1".into(),
            source: "https://e.test".into(),
            as_of: "2026-10-24".into(),
            confidence: crate::RateConfidence::High,
        }];
        e.provenance.synthetic = vec!["spot preemption rate".into()];
        e.provenance.assumptions = vec!["a \"quoted\" assumption\nwith a newline".into(), "second".into()];
        e
    }

    #[test]
    fn full_estimate_round_trips_exactly() {
        let e = full();
        let text = e.canonical_json().unwrap();
        let back = Estimate::from_json(&text).unwrap();
        assert_eq!(back, e);
        assert_eq!(back.canonical_json().unwrap(), text, "re-encoding the decoded estimate gives the same bytes");
    }

    #[test]
    fn minimal_estimate_round_trips_and_unknowns_stay_none() {
        let e = Estimate::empty(
            Subject { substrate: None, provider: "p".into(), sku: "s".into(), hardware: "cpu".into(), count: 1 },
            "t",
            Method::Declared,
        );
        let back = Estimate::from_json(&e.canonical_json().unwrap()).unwrap();
        assert_eq!(back, e);
        assert!(back.cost.is_none() && back.total_s.is_none() && back.energy.is_none() && back.mem.is_none());
        assert_eq!(back.feasibility, Feasibility::Unknown);
    }

    #[test]
    fn canonical_bytes_are_stable_and_pinned() {
        // A golden: if this changes, every frozen prediction digest changes. Bump ESTIMATE_SCHEMA deliberately.
        let e = Estimate::empty(
            Subject { substrate: None, provider: "p".into(), sku: "s".into(), hardware: "cpu".into(), count: 1 },
            "t",
            Method::Declared,
        );
        let want = r#"{"cost":null,"energy":null,"feasibility":{"reason":null,"state":"unknown"},"lines":[],"mem":null,"mfu":null,"phases":[],"provenance":{"assumptions":[],"calibration_id":null,"estimator":"t","fidelity":{"kind":"uncalibrated"},"inputs_sha":null,"method":"declared","rates":[],"synthetic":[]},"schema":1,"step_s":null,"subject":{"count":1,"hardware":"cpu","provider":"p","sku":"s","substrate":null},"tokens_per_s":null,"total_s":null}"#;
        assert_eq!(e.canonical_json().unwrap(), want);
        assert_eq!(e.digest().unwrap(), sha256_hex(want.as_bytes()));
        assert_eq!(full().digest().unwrap(), full().digest().unwrap());
    }

    #[test]
    fn any_field_change_changes_the_digest() {
        let base = full();
        let d = base.digest().unwrap();
        let mut a = base.clone();
        a.cost = Some(CostBand::new(Asset::usd_micro(), Minor::new(1_000_000), Minor::new(1_200_001), Minor::new(1_900_000)).unwrap());
        let mut b = base.clone();
        b.provenance.assumptions.push("x".into());
        let mut c = base.clone();
        c.total_s = Some(Band::new(1000.0, 1100.5, 1700.5).unwrap());
        let mut g = base.clone();
        g.feasibility = Feasibility::Unknown;
        for e in [a, b, c, g] {
            assert_ne!(e.digest().unwrap(), d);
        }
    }

    #[test]
    fn invalid_estimates_do_not_encode_and_unknown_keys_do_not_decode() {
        let mut e = full();
        e.mfu = Some(1.5);
        assert!(e.canonical_json().is_err());
        let mut e = full();
        e.total_s = Some(Band { lo: 5.0, p50: 1.0, hi: 2.0 });
        assert!(e.canonical_json().is_err());
        let text = full().canonical_json().unwrap().replacen("{\"cost\"", "{\"surprise\":1,\"cost\"", 1);
        assert!(Estimate::from_json(&text).unwrap_err().contains("unknown key 'surprise'"));
        let text = full().canonical_json().unwrap().replacen("\"schema\":1", "\"schema\":2", 1);
        assert!(Estimate::from_json(&text).unwrap_err().contains("schema 2"));
    }

    #[test]
    fn memory_fits_only_when_every_capacity_is_known() {
        let m = full().mem.unwrap();
        assert_eq!(m.fits(), Some(true));
        let mut over = m.clone();
        over.tiers[0].components.push(MemComponent { name: "x".into(), bytes: 30 << 30 });
        assert_eq!(over.fits(), Some(false));
        let mut unknown = m;
        unknown.tiers[0].capacity_bytes = None;
        assert_eq!(unknown.fits(), None, "unknown capacity is not a fit");
    }

    #[test]
    fn synthetic_inputs_taint_the_estimate() {
        let mut e = full();
        assert!(e.tainted());
        e.provenance.synthetic.clear();
        assert!(!e.tainted());
        assert_ne!(e.digest().unwrap(), full().digest().unwrap(), "the synthetic list is part of the frozen bytes");
    }

    #[test]
    fn weak_rates_are_reported() {
        let mut e = full();
        assert!(e.weak_rates().is_empty());
        e.provenance.rates.push(RateRef {
            rate_id: "w".into(),
            source: "guess".into(),
            as_of: "2026-01-01".into(),
            confidence: crate::RateConfidence::Low,
        });
        assert_eq!(e.weak_rates().len(), 1);
    }

    #[test]
    fn hardware_label_names_the_calibration_cell() {
        assert_eq!(full().subject.hardware_label(), "H100x2");
        let mut s = full().subject;
        s.hardware = "cpu".into();
        assert_eq!(s.hardware_label(), "cpu");
    }
}
