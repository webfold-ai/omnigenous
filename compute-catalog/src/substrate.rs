//! The five substrate cost models. Each is a pure function from (a time estimate, a shape, one price row) to the same
//! estimate with `cost`, `lines`, `energy`, `total_s`, `phases` and provenance filled in.
//!
//! Input convention: `time.total_s` is the PRODUCTIVE run time of one run, as a band (an estimator's output, or a
//! hand-typed `Declared` point). The result's `total_s` is the WALL time of one run including provisioning, startup,
//! idle billing and expected restarts. A time estimate with no duration prices to an unknown cost, never to zero.
//!
//! Every formula is evaluated at the three band endpoints with the same function, so a monotone formula gives an ordered
//! band. Money is rounded once per endpoint at the end, half to even, into the row's asset.
//!
//! Formulas (units in brackets; `r` is productive seconds, `q` the unit quantity):
//!
//! * Serverless: `wall = cold + r + idle_tail`; `billed = max(min, ceil(wall / inc) * inc)`; `cost = billed * per_s * q`.
//! * Rental on-demand: `wall = startup + r + idle`; `billed = bill(wall)`; `cost = billed / 3600 * per_h * q`.
//! * Rental spot: with preemption rate `l` per second and cost per preemption `C = lost_work + restart` seconds, expected
//!   preemptions `K = l*r / (1 - l*C)`, `wall = startup + r + K*C + idle`; band: lo has `K = 0`, hi has `K + 3*sqrt(K) + 1`.
//! * VM: `wall = provision + r`; `compute = max(min_charge, bill(wall) / 3600 * per_h)`; `egress = max(0, gib - free) * per_gib`.
//! * Owned: `chargeback (cost-esg) + accelerator amortisation + facility energy at the tariff (when charged)`.
//! * Cpu: `r / 3600 * q * (per_h + amortisation per unit-hour)`.

use crate::row::{
    AccelTerms, Amort, Chargeback, CpuTerms, EnergyTerms, OwnedTerms, PriceRow, RentalTerms, ServerlessTerms, Terms, Unit, VmTerms,
};
use cost_estimate::{Band, CostBand, CostLine, Energy, EnergyBasis, EnergyRecord, Estimate, Feasibility, Minor, Phase, PhaseTime, Subject};

/// A labelled assumption about spot preemption. Nothing in this repo measures a provider's interruption rate, so these
/// numbers are inputs the operator owns, not data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotAssumption {
    pub preempt_per_h: f64,
    /// Seconds to get running again after a preemption (boot, image pull, reload).
    pub restart_s: f64,
    /// Work redone per preemption: on average half a checkpoint interval.
    pub lost_work_s: f64,
}

impl SpotAssumption {
    /// ASSUMPTION, not sourced: one interruption per ten hours, two minutes to restart, five minutes redone. It exists
    /// so that "spot" can be priced at all; every estimate that uses it says so.
    pub const LABELLED_DEFAULT: SpotAssumption = SpotAssumption { preempt_per_h: 0.1, restart_s: 120.0, lost_work_s: 300.0 };

    pub fn validate(&self) -> Result<(), String> {
        if !(self.preempt_per_h.is_finite()
            && self.preempt_per_h >= 0.0
            && self.restart_s.is_finite()
            && self.restart_s >= 0.0
            && self.lost_work_s.is_finite()
            && self.lost_work_s >= 0.0)
        {
            return Err("spot assumption: preempt_per_h, restart_s and lost_work_s must be finite and >= 0".into());
        }
        Ok(())
    }

    fn cost_per_preemption_s(&self) -> f64 {
        self.restart_s + self.lost_work_s
    }

    /// Expected preemptions over `r` productive seconds, or `None` when the overhead per preemption makes the run
    /// non-terminating in expectation (`l * C >= 1`).
    pub fn expected_preemptions(&self, r: f64) -> Option<f64> {
        let l = self.preempt_per_h / 3600.0;
        let denom = 1.0 - l * self.cost_per_preemption_s();
        (denom > 0.0).then(|| l * r / denom)
    }

    /// The pessimistic count used for the band's upper end: mean plus three standard deviations of a Poisson, plus one.
    pub fn pessimistic_preemptions(k: f64) -> f64 {
        if k > 0.0 {
            k + 3.0 * k.sqrt() + 1.0
        } else {
            0.0
        }
    }
}

/// What the job asks of the hardware, independent of who sells it.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub gpus: u32,
    pub vcpus: Option<u32>,
    pub mem_gb: Option<f64>,
    /// `Some` = a spot instance is requested, with this preemption assumption.
    pub spot: Option<SpotAssumption>,
    pub egress_bytes: Option<u64>,
    /// A meter's reading for this run, when one exists.
    pub energy: Option<EnergyRecord>,
    /// The arm's own startup figure; overrides a row's cold start, startup or provisioning time.
    pub startup_override_s: Option<f64>,
    /// Utilisation assumed for the owned-hardware chargeback, percent. Training pins the machine, so 100.
    pub avg_cpu_pct: f64,
    pub avg_mem_pct: f64,
}

impl Shape {
    pub fn gpus(n: u32) -> Shape {
        Shape {
            gpus: n,
            vcpus: None,
            mem_gb: None,
            spot: None,
            egress_bytes: None,
            energy: None,
            startup_override_s: None,
            avg_cpu_pct: 100.0,
            avg_mem_pct: 100.0,
        }
    }

    pub fn cpu(vcpus: Option<u32>) -> Shape {
        Shape { vcpus, ..Shape::gpus(0) }
    }
}

enum Priced {
    Ok(Box<Outcome>),
    Unknown(String),
    Infeasible(String),
}

struct Outcome {
    wall: [f64; 3],
    cost: [f64; 3],
    lines: Vec<(String, String, f64, f64)>,
    phases: Vec<(Phase, f64)>,
    energy: Option<Energy>,
}

/// `max(min, ceil(wall / inc) * inc)`; `inc == 0` is continuous. The small epsilon stops `1000.0000000001` from
/// billing a whole extra increment because of float noise.
pub fn bill(wall: f64, inc: f64, min: f64) -> f64 {
    let b = if inc > 0.0 { (wall / inc - 1e-9).ceil().max(0.0) * inc } else { wall };
    b.max(min)
}

/// The price of one run, as an estimate. See the module docs for the formulas.
pub fn price(row: &PriceRow, time: &Estimate, shape: &Shape) -> Estimate {
    let mut e = time.clone();
    e.subject = Subject {
        substrate: Some(row.substrate().name().to_string()),
        provider: row.provider.clone(),
        sku: row.sku.clone(),
        hardware: row.gpu.clone().unwrap_or_else(|| "cpu".to_string()),
        count: shape.gpus.max(1),
    };
    e.provenance.estimator = format!("{}+compute-catalog@0.1.0", time.provenance.estimator);
    e.provenance.rates.push(row.rate.clone());
    e.provenance.assumptions.extend(row.notes.iter().cloned());
    e.cost = None;
    e.lines.clear();
    e.energy = None;
    let unknown = |mut e: Estimate, why: String| {
        e.provenance.assumptions.push(format!("COST UNKNOWN: {why}"));
        e
    };
    let Some(run) = time.total_s else {
        return unknown(e, "the time estimate has no duration".into());
    };
    if let Err(why) = shape.spot.map_or(Ok(()), |s| s.validate()) {
        return unknown(e, why);
    }
    let r = [run.lo, run.p50, run.hi];
    let mut notes = Vec::new();
    let priced = match &row.terms {
        Terms::Serverless(t) => serverless(t, row, r, shape, &mut notes),
        Terms::Rental(t) => rental(t, row, r, shape, &mut notes),
        Terms::Vm(t) => vm(t, row, r, shape, &mut notes),
        Terms::Owned(t) => owned(t, row, r, shape, &mut notes),
        Terms::Cpu(t) => cpu(t, row, r, shape, &mut notes),
    };
    e.provenance.assumptions.extend(notes);
    match priced {
        Priced::Unknown(why) => unknown(e, why),
        Priced::Infeasible(why) => {
            e.feasibility = Feasibility::Infeasible(why.clone());
            unknown(e, why)
        }
        Priced::Ok(o) => {
            let band = Band::new(o.wall[0], o.wall[1], o.wall[2]);
            let cost = CostBand::from_f64(&row.asset, o.cost[0], o.cost[1], o.cost[2]);
            match (band, cost) {
                (Ok(b), Ok(c)) => {
                    e.total_s = Some(b);
                    e.cost = Some(c);
                    e.phases = o.phases.into_iter().map(|(phase, seconds)| PhaseTime { phase, seconds }).collect();
                    e.lines = o
                        .lines
                        .into_iter()
                        .filter_map(|(component, unit, qty, amount)| {
                            Some(CostLine {
                                component,
                                rate_id: row.rate.rate_id.clone(),
                                unit,
                                quantity_milli: Minor::from_f64_half_even(qty * 1000.0).ok()?.minor(),
                                amount: Minor::from_f64_half_even(amount).ok()?,
                            })
                        })
                        .collect();
                    e.energy = o.energy;
                    if matches!(e.feasibility, Feasibility::Unknown) {
                        e.feasibility = Feasibility::Feasible;
                    }
                    e
                }
                (Err(x), _) | (_, Err(x)) => unknown(e, format!("arithmetic refused: {x}")),
            }
        }
    }
}

fn quantity(row: &PriceRow, sh: &Shape) -> Result<f64, String> {
    match row.unit {
        Unit::Gpu if sh.gpus == 0 => Err("the row is priced per GPU and the job asks for none".into()),
        Unit::Gpu => Ok(f64::from(sh.gpus)),
        Unit::Instance => Ok(1.0),
        Unit::Vcpu => sh.vcpus.map(f64::from).ok_or_else(|| "the row is priced per vCPU and the job gives no vcpus".to_string()),
    }
}

fn unit_second(row: &PriceRow) -> String {
    format!("{}-second", row.unit.name())
}

fn measured_energy(sh: &Shape) -> Option<Energy> {
    let rec = sh.energy.as_ref().filter(|r| r.is_measured())?;
    Band::point(rec.kwh()).ok().map(|kwh| Energy { kwh, kg_co2e: None, basis: EnergyBasis::Measured })
}

fn per_second(rate: Minor) -> f64 {
    rate.to_f64_lossy() / 3600.0
}

fn serverless(t: &ServerlessTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Vec<String>) -> Priced {
    let Some(per_s) = t.per_s else { return Priced::Unknown("the per-second rate is not known".into()) };
    let q = match quantity(row, sh) {
        Ok(q) => q,
        Err(w) => return Priced::Unknown(w),
    };
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but a serverless row has no spot price".into());
    }
    let cold = match sh.startup_override_s.or(t.cold_start_s) {
        Some(c) => c,
        None => {
            notes.push("cold start is not known for this row: 0 s assumed, so the time and cost are lower bounds on that term".into());
            0.0
        }
    };
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    let mut billed_mid = 0.0;
    for i in 0..3 {
        wall[i] = cold + r[i] + t.idle_tail_s;
        let b = bill(wall[i], t.increment_s, t.min_billed_s);
        if i == 1 {
            billed_mid = b;
        }
        cost[i] = b * per_s.to_f64_lossy() * q;
    }
    if t.min_billed_s > 0.0 {
        notes.push(format!("minimum billed time {} s per container", t.min_billed_s));
    }
    Priced::Ok(Box::new(Outcome {
        wall,
        cost,
        lines: vec![("compute".into(), unit_second(row), billed_mid * q, cost[1])],
        phases: vec![(Phase::Startup, cold), (Phase::Run, r[1]), (Phase::Idle, t.idle_tail_s)],
        energy: measured_energy(sh),
    }))
}

fn rental(t: &RentalTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Vec<String>) -> Priced {
    let (rate, spot) = match sh.spot {
        None => (t.on_demand_per_h, None),
        Some(sa) => (t.spot_per_h, Some(sa)),
    };
    let Some(rate) = rate else {
        return Priced::Unknown(if spot.is_some() {
            "no spot price for this row".into()
        } else {
            "no on-demand price for this row".into()
        });
    };
    let q = match quantity(row, sh) {
        Ok(q) => q,
        Err(w) => return Priced::Unknown(w),
    };
    let startup = match sh.startup_override_s.or(t.startup_s) {
        Some(s) => s,
        None => {
            notes.push("startup time is not known for this row: 0 s assumed".into());
            0.0
        }
    };
    let inc = t.increment_s.unwrap_or_else(|| {
        notes.push(
            "billing increment is not stated by the source: 1 s assumed (optimistic if the provider bills by the minute or hour)".into(),
        );
        1.0
    });
    let per_s = per_second(rate);
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    let mut billed_mid = 0.0;
    let mut k_mid = 0.0;
    for i in 0..3 {
        let k = match spot {
            None => 0.0,
            Some(sa) => {
                let Some(k) = sa.expected_preemptions(r[i]) else {
                    return Priced::Infeasible(format!(
                        "spot: {} preemptions/h at {} s each is >= 100% overhead, so the run does not finish in expectation",
                        sa.preempt_per_h,
                        sa.cost_per_preemption_s()
                    ));
                };
                match i {
                    0 => 0.0,
                    1 => k,
                    _ => SpotAssumption::pessimistic_preemptions(k),
                }
            }
        };
        let c = spot.map_or(0.0, |s| s.cost_per_preemption_s());
        wall[i] = startup + r[i] + k * c + t.idle_s;
        let b = bill(wall[i], inc, t.min_billed_s);
        if i == 1 {
            billed_mid = b;
            k_mid = k;
        }
        cost[i] = b * per_s * q;
    }
    if let Some(sa) = spot {
        notes.push(format!(
            "SPOT ASSUMPTION (not sourced): {} preemptions/h, {} s restart, {} s redone per preemption; expected {:.3} preemptions at the central duration; the band runs from none to mean + 3 sd + 1",
            sa.preempt_per_h, sa.restart_s, sa.lost_work_s, k_mid
        ));
    }
    let mut phases = vec![(Phase::Startup, startup), (Phase::Run, r[1])];
    if let Some(sa) = spot {
        phases.push((Phase::Restart, k_mid * sa.cost_per_preemption_s()));
    }
    phases.push((Phase::Idle, t.idle_s));
    Priced::Ok(Box::new(Outcome {
        wall,
        cost,
        lines: vec![(if spot.is_some() { "compute-spot" } else { "compute" }.into(), unit_second(row), billed_mid * q, cost[1])],
        phases,
        energy: measured_energy(sh),
    }))
}

fn vm(t: &VmTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Vec<String>) -> Priced {
    let Some(per_h) = t.per_h else { return Priced::Unknown("the hourly rate is not known".into()) };
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but a VM row has no spot price".into());
    }
    let q = match quantity(row, sh) {
        Ok(q) => q,
        Err(w) => return Priced::Unknown(w),
    };
    let provision = match sh.startup_override_s.or(t.provision_s) {
        Some(p) => p,
        None => {
            notes.push("provisioning time is not known for this row: 0 s assumed".into());
            0.0
        }
    };
    let egress_cost = match sh.egress_bytes {
        None => {
            notes.push("egress is NOT included: the job does not state egress_gb".into());
            0.0
        }
        Some(bytes) => {
            let gib = bytes as f64 / 1_073_741_824.0;
            let billable = (gib - t.free_egress_gib).max(0.0);
            if billable > 0.0 {
                let Some(rate) = t.egress_per_gib else { return Priced::Unknown("egress is stated but the row has no egress rate".into()) };
                billable * rate.to_f64_lossy()
            } else {
                0.0
            }
        }
    };
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    let mut billed_mid = 0.0;
    for i in 0..3 {
        wall[i] = provision + r[i];
        let b = bill(wall[i], t.increment_s, t.min_billed_s);
        if i == 1 {
            billed_mid = b;
        }
        let mut compute = b * per_second(per_h) * q;
        if let Some(min) = t.min_charge {
            compute = compute.max(min.to_f64_lossy());
        }
        cost[i] = compute + egress_cost;
    }
    let mut lines = vec![("compute".to_string(), unit_second(row), billed_mid * q, cost[1] - egress_cost)];
    if egress_cost > 0.0 {
        lines.push(("egress".into(), "gib".into(), sh.egress_bytes.map_or(0.0, |b| b as f64 / 1_073_741_824.0), egress_cost));
    }
    Priced::Ok(Box::new(Outcome {
        wall,
        cost,
        lines,
        phases: vec![(Phase::Provision, provision), (Phase::Run, r[1])],
        energy: measured_energy(sh),
    }))
}

fn amort_per_unit_h(a: &Amort) -> Result<f64, String> {
    match a {
        Amort::Flat { per_h } => Ok(per_h.to_f64_lossy()),
        Amort::Purchase { purchase, useful_life_h, utilisation, units } => {
            if !(*useful_life_h > 0.0 && *utilisation > 0.0 && *utilisation <= 1.0 && *units > 0) {
                return Err("amortisation needs useful_life_h > 0, 0 < utilisation <= 1 and units > 0".into());
            }
            Ok(purchase.to_f64_lossy() / (useful_life_h * utilisation * f64::from(*units)))
        }
    }
}

/// cost-esg `compute_esg` watts for one VM: active + idle share + memory, before PUE.
fn node_watts(t: &EnergyTerms, sh: &Shape) -> Option<f64> {
    let p = t.power.as_ref()?;
    let cores = f64::from(sh.vcpus?).max(1.0);
    let mem = sh.mem_gb?;
    let active = ((p.node_max_w - p.node_idle_w) * (sh.avg_cpu_pct / 100.0) * (cores / p.active_share_denominator)).max(0.0);
    let idle = p.node_idle_w * (cores / p.idle_share_denominator);
    let memw = (sh.avg_mem_pct / 100.0) * mem * p.mem_w_per_gb;
    Some(active + idle + memw)
}

fn owned(t: &OwnedTerms, _row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Vec<String>) -> Priced {
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but owned hardware has no spot price".into());
    }
    let Some(cb) = &t.chargeback else {
        return Priced::Unknown(
            "the CPU and memory chargeback rates are not known (set chargeback: excluded to state there is none)".into(),
        );
    };
    let startup = sh.startup_override_s.unwrap_or(0.0);
    // Per-hour pieces that do not depend on the duration.
    let chargeback_per_h = match cb {
        Chargeback::Excluded => {
            notes.push("CPU and memory chargeback excluded by the row".into());
            0.0
        }
        Chargeback::Rates { cpu_per_core_h, mem_per_gb_h } => {
            let (Some(v), Some(m)) = (sh.vcpus, sh.mem_gb) else {
                return Priced::Unknown("the CPU/memory chargeback needs hardware.vcpus and hardware.mem_gb".into());
            };
            notes.push(format!(
                "cost-esg chargeback at {}% CPU and {}% memory utilisation (assumed: training pins the machine); disk is not charged",
                sh.avg_cpu_pct, sh.avg_mem_pct
            ));
            (sh.avg_cpu_pct / 100.0) * f64::from(v) * cpu_per_core_h.to_f64_lossy()
                + (sh.avg_mem_pct / 100.0) * m * mem_per_gb_h.to_f64_lossy()
        }
    };
    let accel_per_h = if sh.gpus == 0 {
        0.0
    } else {
        let Some(a) = &t.accel else { return Priced::Unknown("the job asks for GPUs and the row has no accelerator terms".into()) };
        let base = match amort_per_unit_h(&a.amort) {
            Ok(x) => x,
            Err(w) => return Priced::Unknown(w),
        };
        if let Amort::Purchase { utilisation, .. } = &a.amort {
            notes.push(format!(
                "accelerator purchase amortised over useful life at {:.0}% utilisation; only busy hours carry the cost",
                utilisation * 100.0
            ));
        }
        f64::from(sh.gpus) * (base + a.opportunity_per_h.map_or(0.0, Minor::to_f64_lossy))
    };
    // Energy.
    let pue = t.energy.as_ref().map_or(1.0, |e| e.pue);
    let board_w = t.accel.as_ref().and_then(|a: &AccelTerms| a.board_w);
    let modelled_w: Option<f64> = match (&t.energy, sh.gpus) {
        (None, _) => None,
        (Some(en), 0) => node_watts(en, sh),
        (Some(en), g) => board_w.map(|b| b * f64::from(g) + node_watts(en, sh).unwrap_or(0.0)),
    };
    let measured = sh.energy.as_ref().filter(|x| x.is_measured());
    let kwh_at = |wall_s: f64| -> Option<f64> {
        match measured {
            Some(m) => Some(m.kwh() * pue),
            None => modelled_w.map(|w| w * pue * wall_s / 3600.0 / 1000.0),
        }
    };
    let basis = if measured.is_some() { EnergyBasis::Measured } else { EnergyBasis::Modelled };
    if measured.is_none() && modelled_w.is_some() {
        notes.push("energy is MODELLED from nominal power figures (not metered); the true draw varies with load".into());
    }
    if let Some(m) = measured {
        notes.push(format!("energy is MEASURED ({}; covers {:?}), times PUE {pue}", m.method, m.coverage));
    }
    let charged = t.energy.as_ref().filter(|e| e.charge);
    let charge = charged.is_some();
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    let mut kwh = [None; 3];
    for i in 0..3 {
        wall[i] = startup + r[i];
        kwh[i] = kwh_at(wall[i]);
        let hours = wall[i] / 3600.0;
        let mut c = hours * (chargeback_per_h + accel_per_h);
        if let Some(en) = charged {
            let Some(price) = en.kwh_price else { return Priced::Unknown("energy is charged but the row has no kWh price".into()) };
            let Some(k) = kwh[i] else {
                return Priced::Unknown("energy is charged but neither a meter reading nor a power model is available".into());
            };
            c += k * price.to_f64_lossy();
        }
        cost[i] = c;
    }
    if !charge {
        notes.push("electricity is not added to the cost: the chargeback rates already include it, or the row states none applies".into());
    }
    let energy = match (kwh[0], kwh[1], kwh[2]) {
        (Some(a), Some(b), Some(c)) => Band::new(a, b, c).ok().map(|k| Energy {
            kg_co2e: t.energy.as_ref().and_then(|e| e.kg_co2_per_kwh).and_then(|g| k.scale(g).ok()),
            kwh: k,
            basis,
        }),
        _ => None,
    };
    let mut lines = Vec::new();
    let h1 = wall[1] / 3600.0;
    if chargeback_per_h > 0.0 {
        lines.push(("chargeback".to_string(), "vm-hour".to_string(), h1, h1 * chargeback_per_h));
    }
    if accel_per_h > 0.0 {
        lines.push(("accelerator".to_string(), "gpu-hour".to_string(), h1 * f64::from(sh.gpus), h1 * accel_per_h));
    }
    if charge {
        lines.push(("energy".to_string(), "kwh".to_string(), kwh[1].unwrap_or(0.0), cost[1] - h1 * (chargeback_per_h + accel_per_h)));
    }
    Priced::Ok(Box::new(Outcome { wall, cost, lines, phases: vec![(Phase::Startup, startup), (Phase::Run, r[1])], energy }))
}

fn cpu(t: &CpuTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Vec<String>) -> Priced {
    let Some(per_h) = t.per_h else { return Priced::Unknown("the hourly rate is not known".into()) };
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but a CPU row has no spot price".into());
    }
    let q = match quantity(row, sh) {
        Ok(q) => q,
        Err(w) => return Priced::Unknown(w),
    };
    let amort = match &t.amort {
        None => 0.0,
        Some(a) => match amort_per_unit_h(a) {
            Ok(x) => x,
            Err(w) => return Priced::Unknown(w),
        },
    };
    if per_h == Minor::ZERO && t.amort.is_none() {
        notes.push("marginal cost only: no purchase is amortised, so this is a floor, not the cost of owning the machine".into());
    }
    let startup = sh.startup_override_s.unwrap_or(0.0);
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    for i in 0..3 {
        wall[i] = startup + r[i];
        cost[i] = wall[i] / 3600.0 * q * (per_h.to_f64_lossy() + amort);
    }
    let h1 = wall[1] / 3600.0;
    Priced::Ok(Box::new(Outcome {
        wall,
        cost,
        lines: vec![("compute".into(), format!("{}-hour", row.unit.name()), h1 * q, cost[1])],
        phases: vec![(Phase::Startup, startup), (Phase::Run, r[1])],
        energy: measured_energy(sh),
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::row::PriceRow;
    use cost_estimate::{Asset, Declared, Estimator, Query, RateConfidence, RateRef};

    pub fn rate(c: RateConfidence) -> RateRef {
        RateRef { rate_id: "test/1".into(), source: "test".into(), as_of: "2026-10-24".into(), confidence: c }
    }

    pub fn row(provider: &str, gpu: Option<&str>, unit: Unit, terms: Terms) -> PriceRow {
        PriceRow {
            provider: provider.into(),
            sku: gpu.unwrap_or("cpu").into(),
            gpu: gpu.map(str::to_string),
            gpus: u32::from(gpu.is_some()),
            vcpus: None,
            unit,
            asset: Asset::usd_micro(),
            terms,
            rate: rate(RateConfidence::High),
            notes: vec![],
        }
    }

    pub fn declared(secs: f64) -> Estimate {
        Declared.estimate(&Query { est_seconds: Some(secs), ..Query::default() }).unwrap()
    }

    pub fn declared_band(lo: f64, p50: f64, hi: f64) -> Estimate {
        let mut e = declared(p50);
        e.total_s = Some(Band::new(lo, p50, hi).unwrap());
        e
    }

    pub fn rental_terms(on: Option<i128>, spot: Option<i128>) -> RentalTerms {
        RentalTerms {
            on_demand_per_h: on.map(Minor::new),
            spot_per_h: spot.map(Minor::new),
            startup_s: Some(0.0),
            idle_s: 0.0,
            increment_s: Some(1.0),
            min_billed_s: 0.0,
        }
    }

    pub fn serverless_row(per_s: Option<i128>, cold: Option<f64>, inc: f64, min: f64) -> PriceRow {
        row(
            "modal-like",
            Some("H100"),
            Unit::Gpu,
            Terms::Serverless(ServerlessTerms {
                per_s: per_s.map(Minor::new),
                cold_start_s: cold,
                idle_tail_s: 2.0,
                increment_s: inc,
                min_billed_s: min,
            }),
        )
    }

    fn p50(e: &Estimate) -> i128 {
        e.cost.as_ref().unwrap().p50.minor()
    }

    #[test]
    fn serverless_applies_cold_start_idle_increment_and_minimum() {
        let r = serverless_row(Some(1097), Some(30.0), 1.0, 0.0);
        let e = price(&r, &declared(100.0), &Shape::gpus(1));
        assert_eq!(p50(&e), (100 + 30 + 2) * 1097, "no idle machine: only cold start, run and the idle tail are billed");
        assert_eq!(e.total_s.unwrap().p50, 132.0);
        // Increment rounds the wall time up to a whole increment.
        let r = serverless_row(Some(1000), Some(0.0), 60.0, 0.0);
        assert_eq!(p50(&price(&r, &declared(61.0), &Shape::gpus(1))), 120 * 1000, "63 s -> 120 s");
        // Minimum billing applies to a very short run.
        let r = serverless_row(Some(1000), Some(0.0), 1.0, 60.0);
        assert_eq!(p50(&price(&r, &declared(1.0), &Shape::gpus(1))), 60 * 1000, "3 s billed as the 60 s minimum");
        // And does not change a long run.
        assert_eq!(p50(&price(&r, &declared(1000.0), &Shape::gpus(1))), 1002 * 1000);
        // GPU count multiplies the per-GPU rate.
        assert_eq!(p50(&price(&r, &declared(1000.0), &Shape::gpus(4))), 4 * 1002 * 1000);
    }

    #[test]
    fn rental_on_demand_charges_startup_and_idle_and_rounds_to_granularity() {
        let mut t = rental_terms(Some(3_930_000), None);
        t.startup_s = Some(90.0);
        t.idle_s = 10.0;
        let r = row("verda-like", Some("H100"), Unit::Gpu, Terms::Rental(t.clone()));
        let e = price(&r, &declared(1000.0), &Shape::gpus(1));
        let want = (1100.0_f64 * 3_930_000.0 / 3600.0).round() as i128;
        assert_eq!(p50(&e), want);
        // Hourly granularity bills a whole hour.
        t.increment_s = Some(3600.0);
        let r = row("hourly", Some("H100"), Unit::Gpu, Terms::Rental(t));
        assert_eq!(p50(&price(&r, &declared(1000.0), &Shape::gpus(1))), 3_930_000);
    }

    #[test]
    fn spot_prices_expected_preemptions_with_a_labelled_assumption() {
        let r = row("spotty", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(4_000_000), Some(2_000_000))));
        let sa = SpotAssumption { preempt_per_h: 0.5, restart_s: 100.0, lost_work_s: 200.0 };
        let mut sh = Shape::gpus(1);
        sh.spot = Some(sa);
        let e = price(&r, &declared(3600.0), &sh);
        let c = e.cost.clone().unwrap();
        // l = 0.5/3600, C = 300, K = l*3600/(1 - l*300) = 0.5 / (1 - 0.041666..) = 0.521739
        let k: f64 = 0.5 / (1.0 - 0.5 * 300.0 / 3600.0);
        let want_mid = ((3600.0 + k * 300.0).ceil() * 2_000_000.0 / 3600.0).round() as i128;
        assert_eq!(c.p50.minor(), want_mid);
        assert_eq!(c.lo.minor(), 2_000_000, "lo is the no-preemption case at the spot price");
        assert!(c.hi > c.p50);
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("SPOT ASSUMPTION (not sourced)")));
        assert!(e.phases.iter().any(|p| p.phase == Phase::Restart && p.seconds > 0.0));
        // Spot with no spot price is unknown, not the on-demand price.
        let no_spot = row("nospot", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(4_000_000), None)));
        let e = price(&no_spot, &declared(10.0), &sh);
        assert!(e.cost.is_none());
        // A preemption overhead of 100% or more cannot finish.
        let mut hopeless = sh.clone();
        hopeless.spot = Some(SpotAssumption { preempt_per_h: 20.0, restart_s: 100.0, lost_work_s: 100.0 });
        let e = price(&r, &declared(10.0), &hopeless);
        assert!(e.cost.is_none() && matches!(e.feasibility, Feasibility::Infeasible(_)));
    }

    #[test]
    fn spot_with_zero_preemption_equals_the_plain_spot_rate() {
        let r = row("spotty", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(4_000_000), Some(2_000_000))));
        let mut sh = Shape::gpus(1);
        sh.spot = Some(SpotAssumption { preempt_per_h: 0.0, restart_s: 999.0, lost_work_s: 999.0 });
        let e = price(&r, &declared_band(900.0, 1000.0, 1200.0), &sh);
        let c = e.cost.unwrap();
        assert_eq!((c.lo.minor(), c.p50.minor(), c.hi.minor()), (500_000, 555_556, 666_667));
    }

    #[test]
    fn vm_has_provisioning_minimum_charge_and_egress() {
        let t = VmTerms {
            per_h: Some(Minor::new(60_000)),
            provision_s: Some(55.0),
            increment_s: 1.0,
            min_billed_s: 60.0,
            min_charge: Some(Minor::new(10_000)),
            egress_per_gib: Some(Minor::new(10_000)),
            free_egress_gib: 0.0,
        };
        let r = row("droplet-like", None, Unit::Instance, Terms::Vm(t));
        // 5 s of work still bills the 60 s minimum, and the $0.01 floor is above 60 s of a $0.06/h droplet.
        let e = price(&r, &declared(5.0), &Shape::cpu(Some(2)));
        assert_eq!(p50(&e), 10_000, "60 s * 60000/3600 = 1000 < the 10000 floor");
        assert!(
            e.provenance.assumptions.iter().any(|a| a.contains("egress is NOT included")),
            "unstated egress is said, not silently zero"
        );
        // 2 hours of work.
        let e = price(&r, &declared(7200.0), &Shape::cpu(Some(2)));
        assert_eq!(p50(&e), ((7255.0_f64) * 60_000.0 / 3600.0).round() as i128);
        // Egress: 3 GiB at 10000 per GiB.
        let mut sh = Shape::cpu(Some(2));
        sh.egress_bytes = Some(3 * 1_073_741_824);
        let with = price(&r, &declared(7200.0), &sh);
        assert_eq!(p50(&with) - p50(&e), 30_000);
        assert!(with.lines.iter().any(|l| l.component == "egress"));
        // Egress stated, no egress rate: unknown, not free.
        let t2 = VmTerms {
            egress_per_gib: None,
            ..match &r.terms {
                Terms::Vm(t) => t.clone(),
                _ => unreachable!(),
            }
        };
        let r2 = row("noegress", None, Unit::Instance, Terms::Vm(t2));
        assert!(price(&r2, &declared(10.0), &sh).cost.is_none());
    }

    pub fn owned_row(accel: Option<AccelTerms>, cb: Option<Chargeback>, energy: Option<EnergyTerms>) -> PriceRow {
        row("proxmox-lab", Some("A100-80GB"), Unit::Instance, Terms::Owned(OwnedTerms { chargeback: cb, accel, energy }))
    }

    #[test]
    fn owned_amortises_purchase_over_busy_hours() {
        let a = AccelTerms {
            amort: Amort::Purchase { purchase: Minor::new(10_000_000_000), useful_life_h: 20_000.0, utilisation: 0.25, units: 1 },
            opportunity_per_h: None,
            board_w: None,
        };
        let r = owned_row(Some(a), Some(Chargeback::Excluded), None);
        // 10,000 USD / (20000 h * 0.25) = 2 USD per busy hour.
        let e = price(&r, &declared(3600.0), &Shape::gpus(1));
        assert_eq!(p50(&e), 2_000_000);
        // Opportunity cost is optional and additive.
        let a2 =
            AccelTerms { amort: Amort::Flat { per_h: Minor::new(1_000_000) }, opportunity_per_h: Some(Minor::new(500_000)), board_w: None };
        let r2 = owned_row(Some(a2), Some(Chargeback::Excluded), None);
        assert_eq!(p50(&price(&r2, &declared(3600.0), &Shape::gpus(2))), 3_000_000);
        // A bad amortisation is refused, not defaulted.
        let bad = AccelTerms {
            amort: Amort::Purchase { purchase: Minor::new(1), useful_life_h: 0.0, utilisation: 0.5, units: 1 },
            opportunity_per_h: None,
            board_w: None,
        };
        assert!(price(&owned_row(Some(bad), Some(Chargeback::Excluded), None), &declared(1.0), &Shape::gpus(1)).cost.is_none());
    }

    #[test]
    fn owned_energy_is_measured_when_a_record_exists_else_modelled_and_labelled() {
        let a = AccelTerms { amort: Amort::Flat { per_h: Minor::new(1_000_000) }, opportunity_per_h: None, board_w: Some(400.0) };
        let en = EnergyTerms { power: None, pue: 1.5, kwh_price: Some(Minor::new(238_900)), kg_co2_per_kwh: Some(0.1), charge: true };
        let r = owned_row(Some(a), Some(Chargeback::Excluded), Some(en));
        // Modelled: 400 W * 1 h * PUE 1.5 = 0.6 kWh; energy cost 0.6 * 238900; plus 1_000_000 amortisation.
        let e = price(&r, &declared(3600.0), &Shape::gpus(1));
        assert_eq!(p50(&e), 1_000_000 + (0.6_f64 * 238_900.0).round() as i128);
        let en = e.energy.clone().unwrap();
        assert_eq!(en.basis, EnergyBasis::Modelled);
        assert!((en.kwh.p50 - 0.6).abs() < 1e-12 && (en.kg_co2e.unwrap().p50 - 0.06).abs() < 1e-12);
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("MODELLED")));
        // Measured: a 0.3 kWh reading replaces the model.
        let mut sh = Shape::gpus(1);
        sh.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 3600.0, 0.3 * 3.6e6).unwrap());
        let m = price(&r, &declared(3600.0), &sh);
        assert_eq!(m.energy.as_ref().unwrap().basis, EnergyBasis::Measured);
        assert_eq!(p50(&m), 1_000_000 + (0.3_f64 * 1.5 * 238_900.0).round() as i128);
        // No power model and no record, but energy is charged: the cost is unknown, not the amortisation alone.
        let a3 = AccelTerms { amort: Amort::Flat { per_h: Minor::new(1_000_000) }, opportunity_per_h: None, board_w: None };
        let en3 = EnergyTerms { power: None, pue: 1.5, kwh_price: Some(Minor::new(238_900)), kg_co2_per_kwh: None, charge: true };
        let r3 = owned_row(Some(a3), Some(Chargeback::Excluded), Some(en3));
        assert!(price(&r3, &declared(3600.0), &Shape::gpus(1)).cost.is_none());
    }

    #[test]
    fn owned_cost_esg_chargeback_and_energy_match_the_reference_formulas() {
        // cost-esg: cost = cpu% * hours * cores * cpu_rate + mem% * hours * gb * mem_rate.
        let cb = Chargeback::Rates { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) };
        let en = EnergyTerms {
            power: Some(crate::row::PowerProfile {
                node_idle_w: 90.0,
                node_max_w: 380.0,
                mem_w_per_gb: 0.4,
                active_share_denominator: 8.0,
                idle_share_denominator: 32.0,
            }),
            pue: 1.5,
            kwh_price: Some(Minor::new(238_900)),
            kg_co2_per_kwh: Some(0.10),
            charge: false,
        };
        let mut r = owned_row(None, Some(cb), Some(en));
        r.gpu = None;
        let mut sh = Shape::cpu(Some(4));
        sh.mem_gb = Some(8.0);
        sh.avg_cpu_pct = 30.0;
        sh.avg_mem_pct = 60.0;
        let e = price(&r, &declared(720.0 * 3600.0), &sh);
        let cpu: f64 = 0.30 * 720.0 * 4.0 * 16_000.0;
        let mem: f64 = 0.60 * 720.0 * 8.0 * 4_400.0;
        assert_eq!(p50(&e), (cpu + mem).round() as i128);
        // cost-esg compute_esg: (active + idle share + mem) * pue * hours / 1000, with a 4-core, 8 GB VM.
        let active = (380.0 - 90.0) * 0.30 * (4.0 / 8.0);
        let idle = 90.0 * (4.0 / 32.0);
        let memw = 0.60 * 8.0 * 0.4;
        let kwh = (active + idle + memw) * 1.5 * 720.0 / 1000.0;
        let got = e.energy.unwrap();
        assert!((got.kwh.p50 - kwh).abs() < 1e-9, "{} vs {kwh}", got.kwh.p50);
        assert!((got.kg_co2e.unwrap().p50 - kwh * 0.10).abs() < 1e-9);
        // Chargeback needs the VM shape; without it the cost is unknown.
        assert!(price(&r, &declared(100.0), &Shape::cpu(None)).cost.is_none());
        // Unknown chargeback is unknown, not free.
        let unk = owned_row(None, None, None);
        assert!(price(&unk, &declared(100.0), &Shape::cpu(Some(1))).cost.is_none());
    }

    #[test]
    fn owned_gpu_job_without_accelerator_terms_is_unknown() {
        let r = owned_row(None, Some(Chargeback::Excluded), None);
        let e = price(&r, &declared(100.0), &Shape::gpus(1));
        assert!(e.cost.is_none());
        assert!(e.provenance.assumptions.iter().any(|a| a.starts_with("COST UNKNOWN")));
    }

    #[test]
    fn cpu_is_core_hours_with_optional_amortisation_and_marginal_cost_is_labelled() {
        let t = CpuTerms { per_h: Some(Minor::new(10_000)), amort: None };
        let r = row("ssh-box", None, Unit::Vcpu, Terms::Cpu(t));
        assert_eq!(p50(&price(&r, &declared(7200.0), &Shape::cpu(Some(8)))), 8 * 2 * 10_000);
        assert!(price(&r, &declared(7200.0), &Shape::cpu(None)).cost.is_none(), "per-vCPU row without vcpus is unknown");
        let t = CpuTerms {
            per_h: Some(Minor::new(0)),
            amort: Some(Amort::Purchase { purchase: Minor::new(800_000_000), useful_life_h: 40_000.0, utilisation: 0.5, units: 16 }),
        };
        let r = row("ssh-box", None, Unit::Vcpu, Terms::Cpu(t));
        // 800 USD / (40000 * 0.5 * 16 vcpus) = 2500 micro-USD per vcpu-hour.
        assert_eq!(p50(&price(&r, &declared(3600.0), &Shape::cpu(Some(4)))), 4 * 2500);
        let free = row("local", None, Unit::Instance, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(0)), amort: None }));
        let e = price(&free, &declared(100.0), &Shape::cpu(None));
        assert_eq!(p50(&e), 0);
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("marginal cost only")));
    }

    #[test]
    fn unknown_rates_and_missing_durations_never_become_zero() {
        let none_rate = serverless_row(None, Some(1.0), 1.0, 0.0);
        assert!(price(&none_rate, &declared(100.0), &Shape::gpus(1)).cost.is_none());
        let rental = row("x", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(None, None)));
        assert!(price(&rental, &declared(100.0), &Shape::gpus(1)).cost.is_none());
        let known = row("x", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(1_000_000), None)));
        let mut no_time = declared(1.0);
        no_time.total_s = None;
        let e = price(&known, &no_time, &Shape::gpus(1));
        assert!(e.cost.is_none() && e.total_s.is_none());
        // A GPU-priced row asked for zero GPUs is unknown too.
        assert!(price(&known, &declared(1.0), &Shape::cpu(None)).cost.is_none());
    }

    #[test]
    fn every_priced_estimate_names_the_rate_that_priced_it() {
        let r = row("x", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(1_000_000), None)));
        let e = price(&r, &declared(100.0), &Shape::gpus(1));
        assert_eq!(e.provenance.rates, vec![r.rate.clone()]);
        assert_eq!(e.lines[0].rate_id, "test/1");
        assert_eq!(e.subject.substrate.as_deref(), Some("rental"));
        assert!(e.validate().is_ok());
        assert!(e.canonical_json().is_ok());
    }

    // ---- property tests, by hand: a deterministic generator, no proptest ----

    pub struct Lcg(pub u64);
    impl Lcg {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 11
        }
        pub fn unit(&mut self) -> f64 {
            self.next() as f64 / (1u64 << 53) as f64
        }
    }

    fn sample_rows(g: &mut Lcg) -> Vec<(PriceRow, Shape)> {
        let rate = 1 + (g.next() % 9_000_000) as i128;
        let inc = [0.0, 1.0, 60.0, 3600.0][(g.next() % 4) as usize];
        let min = [0.0, 1.0, 60.0][(g.next() % 3) as usize];
        let mut sp = Shape::gpus(1);
        sp.spot = Some(SpotAssumption { preempt_per_h: g.unit() * 0.4, restart_s: g.unit() * 300.0, lost_work_s: g.unit() * 600.0 });
        let mut with_energy = Shape::gpus(1);
        with_energy.vcpus = Some(4);
        with_energy.mem_gb = Some(8.0);
        let owned = owned_row(
            Some(AccelTerms {
                amort: Amort::Purchase { purchase: Minor::new(rate * 1000), useful_life_h: 20_000.0, utilisation: 0.3, units: 1 },
                opportunity_per_h: Some(Minor::new(rate / 10)),
                board_w: Some(300.0),
            }),
            Some(Chargeback::Rates { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) }),
            Some(EnergyTerms { power: None, pue: 1.4, kwh_price: Some(Minor::new(200_000)), kg_co2_per_kwh: Some(0.1), charge: true }),
        );
        vec![
            (serverless_row(Some(rate), Some(g.unit() * 60.0), inc, min), Shape::gpus(1)),
            (
                row(
                    "r",
                    Some("H100"),
                    Unit::Gpu,
                    Terms::Rental(RentalTerms { increment_s: Some(inc.max(1.0)), ..rental_terms(Some(rate * 3600), Some(rate * 1800)) }),
                ),
                Shape::gpus(2),
            ),
            (row("r", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(rate * 3600), Some(rate * 1800)))), sp),
            (
                row(
                    "v",
                    None,
                    Unit::Instance,
                    Terms::Vm(VmTerms {
                        per_h: Some(Minor::new(rate)),
                        provision_s: Some(30.0),
                        increment_s: inc,
                        min_billed_s: min,
                        min_charge: None,
                        egress_per_gib: None,
                        free_egress_gib: 0.0,
                    }),
                ),
                Shape::cpu(Some(2)),
            ),
            (owned, with_energy),
            (row("c", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(rate)), amort: None })), Shape::cpu(Some(3))),
        ]
    }

    #[test]
    fn property_cost_is_monotone_in_duration_and_bands_are_ordered() {
        let mut g = Lcg(7);
        for _ in 0..300 {
            let rows = sample_rows(&mut g);
            let a = 1.0 + g.unit() * 50_000.0;
            let b = a + g.unit() * 50_000.0;
            for (r, sh) in &rows {
                let ea = price(r, &declared(a), sh);
                let eb = price(r, &declared(b), sh);
                let (ca, cb) = (ea.cost.expect("priced"), eb.cost.expect("priced"));
                assert!(ca.p50 <= cb.p50 && ca.lo <= cb.lo && ca.hi <= cb.hi, "{} {a} {b}", r.label());
                assert!(ea.total_s.unwrap().p50 <= eb.total_s.unwrap().p50);
                // A band input keeps lo <= p50 <= hi on the output.
                let wide = price(r, &declared_band(a, b, b * 1.5), sh);
                let c = wide.cost.clone().unwrap();
                assert!(c.lo <= c.p50 && c.p50 <= c.hi, "{}", r.label());
                assert!(wide.validate().is_ok());
            }
        }
    }

    #[test]
    fn property_owned_equals_rental_when_the_rates_are_equal() {
        // With chargeback excluded, no energy charge, no startup or idle, and a flat accelerator rate equal to the
        // rental rate, the two formulas must agree to the minor unit.
        let mut g = Lcg(11);
        for _ in 0..300 {
            let per_h = 1 + (g.next() % 20_000_000) as i128;
            let gpus = 1 + (g.next() % 8) as u32;
            let secs = 1.0 + g.unit() * 200_000.0;
            let rental = row(
                "rent",
                Some("A100-80GB"),
                Unit::Gpu,
                Terms::Rental(RentalTerms { increment_s: Some(0.0), ..rental_terms(Some(per_h), None) }),
            );
            let own = owned_row(
                Some(AccelTerms { amort: Amort::Flat { per_h: Minor::new(per_h) }, opportunity_per_h: None, board_w: None }),
                Some(Chargeback::Excluded),
                None,
            );
            let a = price(&rental, &declared(secs), &Shape::gpus(gpus));
            let b = price(&own, &declared(secs), &Shape::gpus(gpus));
            let (ca, cb) = (a.cost.unwrap(), b.cost.unwrap());
            assert_eq!((ca.lo, ca.p50, ca.hi), (cb.lo, cb.p50, cb.hi), "per_h {per_h} gpus {gpus} secs {secs}");
        }
    }

    #[test]
    fn property_a_purchase_amortisation_equals_the_flat_rate_it_implies() {
        let mut g = Lcg(13);
        for _ in 0..200 {
            let life = 1000.0 + (g.next() % 50_000) as f64;
            let util = [0.25, 0.5, 0.8, 1.0][(g.next() % 4) as usize];
            let units = 1 + (g.next() % 4) as u32;
            let purchase = 1_000_000_000 + (g.next() % 9_000_000_000) as i128;
            let implied = purchase as f64 / (life * util * f64::from(units));
            let a = owned_row(
                Some(AccelTerms {
                    amort: Amort::Purchase { purchase: Minor::new(purchase), useful_life_h: life, utilisation: util, units },
                    opportunity_per_h: None,
                    board_w: None,
                }),
                Some(Chargeback::Excluded),
                None,
            );
            let e = price(&a, &declared(36_000.0), &Shape::gpus(units));
            let want = f64::from(units) * implied * 10.0;
            assert!((p50(&e) as f64 - want).abs() <= 0.5 + 1e-9 * want, "{} vs {want}", p50(&e));
        }
    }

    #[test]
    fn property_spot_band_contains_a_simulated_preemption_expectation() {
        // An independent check of the algebra: simulate the preemption process (exponential gaps on billed time, each
        // preemption adds C seconds of work to redo) and confirm the mean simulated cost sits inside [lo, hi] and near p50.
        let mut g = Lcg(99);
        for case in 0..12 {
            let sa = SpotAssumption {
                preempt_per_h: 0.05 + 0.03 * f64::from(case),
                restart_s: 60.0 + 10.0 * f64::from(case),
                lost_work_s: 120.0 + 20.0 * f64::from(case),
            };
            let work = 3600.0 * (1.0 + f64::from(case % 4));
            let spot_per_h = 1_500_000;
            let r = row("s", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(3_000_000), Some(spot_per_h))));
            let mut sh = Shape::gpus(1);
            sh.spot = Some(sa);
            let c = price(&r, &declared(work), &sh).cost.unwrap();
            let l = sa.preempt_per_h / 3600.0;
            let (runs, mut total) = (4000, 0.0);
            for _ in 0..runs {
                let (mut remaining, mut wall) = (work, 0.0);
                loop {
                    let gap = -(1.0 - g.unit()).ln() / l;
                    if gap >= remaining {
                        wall += remaining;
                        break;
                    }
                    wall += gap;
                    remaining = remaining - gap + sa.restart_s + sa.lost_work_s;
                }
                total += wall * spot_per_h as f64 / 3600.0;
            }
            let mean = total / f64::from(runs);
            assert!(
                c.lo.minor() as f64 <= mean && mean <= c.hi.minor() as f64,
                "case {case}: {mean} not in [{}, {}]",
                c.lo.minor(),
                c.hi.minor()
            );
            assert!((mean - c.p50.minor() as f64).abs() / mean < 0.05, "case {case}: simulated {mean} vs p50 {}", c.p50.minor());
        }
    }

    #[test]
    fn property_unknown_inputs_never_produce_a_cost() {
        // Knock out each required input in turn; the cost must be None every time, never Some(0).
        let secs = declared(100.0);
        let cases: Vec<(PriceRow, Shape)> = vec![
            (serverless_row(None, Some(1.0), 1.0, 0.0), Shape::gpus(1)),
            (row("r", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(None, Some(1)))), Shape::gpus(1)),
            (
                row(
                    "v",
                    None,
                    Unit::Instance,
                    Terms::Vm(VmTerms {
                        per_h: None,
                        provision_s: Some(0.0),
                        increment_s: 1.0,
                        min_billed_s: 0.0,
                        min_charge: None,
                        egress_per_gib: None,
                        free_egress_gib: 0.0,
                    }),
                ),
                Shape::cpu(None),
            ),
            (owned_row(None, None, None), Shape::gpus(1)),
            (row("c", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: None, amort: None })), Shape::cpu(Some(2))),
        ];
        for (r, sh) in cases {
            let e = price(&r, &secs, &sh);
            assert!(e.cost.is_none(), "{}", r.label());
            assert!(e.lines.is_empty() && e.provenance.assumptions.iter().any(|a| a.starts_with("COST UNKNOWN")));
        }
    }

    #[test]
    fn bill_helper_handles_float_noise_and_minimums() {
        assert_eq!(bill(1000.0, 1.0, 0.0), 1000.0);
        assert_eq!(bill(1000.0000000001, 1.0, 0.0), 1000.0, "float noise does not buy another second");
        assert_eq!(bill(1000.4, 1.0, 0.0), 1001.0);
        assert_eq!(bill(5.0, 1.0, 60.0), 60.0);
        assert_eq!(bill(5.0, 0.0, 0.0), 5.0);
        assert_eq!(bill(3601.0, 3600.0, 0.0), 7200.0);
    }
}
