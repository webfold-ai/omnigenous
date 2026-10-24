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
//! * Serverless: `wall = cold + r + idle_tail`; `billed = max(min, ceil(wall / inc) * inc)`; `cost = billed * (per_h / 3600) * q`.
//! * Rental on-demand: `wall = startup + r + idle`; `billed = bill(wall)`; `cost = billed / 3600 * per_h * q`.
//! * Rental spot: with preemption rate `l` per second and cost per preemption `C = lost_work + restart` seconds, expected
//!   preemptions `K = l*r / (1 - l*C)`, `wall = startup + r + K*C + idle`; band: lo has `K = 0`, hi has `K + 3*sqrt(K) + 1`.
//! * VM: `wall = provision + r`; `compute = max(min_charge, bill(wall) / 3600 * per_h)`; `egress = max(0, gib - free) * per_gib`.
//! * Owned: `chargeback (cost-esg) + accelerator amortisation + facility energy at the tariff (when charged)`.
//! * Cpu: `r / 3600 * q * (per_h + amortisation per unit-hour)`.

use crate::row::{CpuTerms, OwnedBasis, OwnedTerms, PriceRow, RentalTerms, ServerlessTerms, Terms, Unit, VmTerms};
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

/// What a model says about itself while pricing. `synthetic` entries are named placeholders: they taint the estimate.
#[derive(Default)]
struct Notes {
    assumptions: Vec<String>,
    synthetic: Vec<String>,
}

impl Notes {
    fn info(&mut self, s: impl Into<String>) {
        self.assumptions.push(s.into());
    }

    fn synthetic(&mut self, s: impl Into<String>) {
        let s = s.into();
        self.synthetic.push(s.clone());
        self.assumptions.push(format!("SYNTHETIC: {s}"));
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
    e.provenance.synthetic.extend(row.notes.iter().filter_map(|n| n.strip_prefix("SYNTHETIC: ").map(str::to_string)));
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
    let mut notes = Notes::default();
    let priced = match &row.terms {
        Terms::Serverless(t) => serverless(t, row, r, shape, &mut notes),
        Terms::Rental(t) => rental(t, row, r, shape, &mut notes),
        Terms::Vm(t) => vm(t, row, r, shape, &mut notes),
        Terms::Owned(t) => owned(t, row, r, shape, &mut notes),
        Terms::Cpu(t) => cpu(t, row, r, shape, &mut notes),
    };
    e.provenance.assumptions.extend(notes.assumptions);
    e.provenance.synthetic.extend(notes.synthetic);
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

fn serverless(t: &ServerlessTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Notes) -> Priced {
    let Some(per_h) = t.per_h else { return Priced::Unknown("the per-second rate is not known".into()) };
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
            notes.synthetic("cold start is not known for this row: 0 s assumed, so the time and cost are lower bounds on that term");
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
        cost[i] = b * per_second(per_h) * q;
    }
    if t.min_billed_s > 0.0 {
        notes.info(format!("minimum billed time {} s per container", t.min_billed_s));
    }
    Priced::Ok(Box::new(Outcome {
        wall,
        cost,
        lines: vec![("compute".into(), unit_second(row), billed_mid * q, cost[1])],
        phases: vec![(Phase::Startup, cold), (Phase::Run, r[1]), (Phase::Idle, t.idle_tail_s)],
        energy: measured_energy(sh),
    }))
}

fn rental(t: &RentalTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Notes) -> Priced {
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
            notes.synthetic("startup time is not known for this row: 0 s assumed");
            0.0
        }
    };
    let inc = t.increment_s.unwrap_or_else(|| {
        notes.synthetic(
            "billing increment is not stated by the source: 1 s assumed (optimistic if the provider bills by the minute or hour)",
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
        notes.synthetic(format!(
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

fn vm(t: &VmTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Notes) -> Priced {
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
            notes.synthetic("provisioning time is not known for this row: 0 s assumed");
            0.0
        }
    };
    let egress_cost = match sh.egress_bytes {
        None => {
            notes.info("egress is NOT included: the job does not state egress_gb");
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

/// What tcofold's closed form says about one node: money per busy hour, in minor units of the row's asset.
struct TcoHour {
    capital_per_busy_h: f64,
    energy_per_busy_h: f64,
    /// Facility power at full load, kW (load watts times PUE).
    load_kw: f64,
    elec_per_kwh: f64,
}

/// The adapter over tcofold. The energy integral is `tcofold::EnergyModel::compute`, called with the node's named
/// parameters in a `tcofold::NodeConfig`; the other terms are the seed document's `C_net = C_ready + C_energy +
/// C_maintenance - R_future` with `R_future = purchase * (1 - d)^H`. That last equation is inline in tcofold
/// (`tco::resale_estimate` and `TcoModel::run`, both tied to a server listing), so it is evaluated here with the same
/// `NodeConfig` fields; exposing it as a public function would remove the duplicate line.
fn tco_hour(n: &crate::row::NodeTco, asset: &cost_estimate::Asset) -> Result<TcoHour, String> {
    if !(n.horizon_years > 0.0
        && (0.0..1.0).contains(&n.depreciation_rate)
        && n.busy_fraction > 0.0
        && n.busy_fraction <= 1.0
        && n.pue >= 1.0)
    {
        return Err("node terms need horizon_years > 0, 0 <= depreciation_rate < 1, 0 < busy_fraction <= 1 and pue >= 1".into());
    }
    if !(n.idle_w >= 0.0 && n.load_w >= n.idle_w) {
        return Err("node terms need 0 <= idle_w <= load_w".into());
    }
    let Some(elec) = n.elec_per_kwh else { return Err("the electricity tariff is not known".into()) };
    let unit = asset.unit_f64();
    let to_units = |m: Minor| m.to_f64_lossy() / unit;
    let cfg = tcofold::NodeConfig {
        elec_aud_per_kwh: to_units(elec),
        co2_kg_per_kwh: n.kg_co2_per_kwh.unwrap_or(0.0),
        idle_w: n.idle_w * n.pue,
        load_w: n.load_w * n.pue,
        load_frac: n.busy_fraction,
        maintenance_aud_yr_hardware: to_units(n.maintenance_per_year),
        horizon_years: n.horizon_years,
        depreciation_rate: n.depreciation_rate,
        salvage_floor_aud: to_units(n.salvage_floor),
        discount_rate: 0.0,
    };
    let en = tcofold::EnergyModel::compute(cfg.idle_w, cfg.load_w, cfg.load_frac, &cfg);
    let purchase = to_units(n.purchase);
    let r_future = (purchase * (1.0 - cfg.depreciation_rate).powf(cfg.horizon_years)).max(cfg.salvage_floor_aud).min(purchase);
    let busy_hours = cfg.horizon_years * 8760.0 * cfg.load_frac;
    let capital = purchase - r_future + cfg.maintenance_aud_yr_hardware * cfg.horizon_years;
    Ok(TcoHour {
        capital_per_busy_h: capital / busy_hours * unit,
        energy_per_busy_h: en.energy_cost_aud / busy_hours * unit,
        load_kw: cfg.load_w / 1000.0,
        elec_per_kwh: cfg.elec_aud_per_kwh * unit,
    })
}

/// The share of a node a job occupies: GPUs over the node's GPUs, else vCPUs over the node's vCPUs, else the whole node.
fn node_share(row: &PriceRow, sh: &Shape, notes: &mut Notes) -> Result<f64, String> {
    if sh.gpus > 0 && row.gpus > 0 {
        if sh.gpus > row.gpus {
            return Err(format!("the job asks for {} GPUs and the node has {}", sh.gpus, row.gpus));
        }
        return Ok(f64::from(sh.gpus) / f64::from(row.gpus));
    }
    if let (Some(want), Some(have)) = (sh.vcpus, row.vcpus) {
        if want > have {
            return Err(format!("the job asks for {want} vCPUs and the node has {have}"));
        }
        return Ok(f64::from(want) / f64::from(have));
    }
    notes.synthetic("node share unknown (no GPU or vCPU counts to divide by): the whole node is charged");
    Ok(1.0)
}

fn owned(t: &OwnedTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Notes) -> Priced {
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but owned hardware has no spot price".into());
    }
    let Some(basis) = &t.basis else {
        return Priced::Unknown(
            "the owned-hardware basis is not known (a flat hourly figure, tcofold node terms, or cost-esg chargeback rates)".into(),
        );
    };
    let startup = sh.startup_override_s.unwrap_or(0.0);
    let mut wall = [0.0; 3];
    for i in 0..3 {
        wall[i] = startup + r[i];
    }
    let hours = [wall[0] / 3600.0, wall[1] / 3600.0, wall[2] / 3600.0];
    match basis {
        OwnedBasis::Flat { per_h } => {
            let q = f64::from(sh.gpus.max(1));
            notes.info("flat hourly figure stated by the operator; electricity is not added");
            let cost = [hours[0] * q * per_h.to_f64_lossy(), hours[1] * q * per_h.to_f64_lossy(), hours[2] * q * per_h.to_f64_lossy()];
            Priced::Ok(Box::new(Outcome {
                wall,
                cost,
                lines: vec![("owned-flat".into(), "gpu-hour".into(), hours[1] * q, cost[1])],
                phases: vec![(Phase::Startup, startup), (Phase::Run, r[1])],
                energy: measured_energy(sh),
            }))
        }
        OwnedBasis::Chargeback { cpu_per_core_h, mem_per_gb_h } => {
            let (Some(v), Some(m)) = (sh.vcpus, sh.mem_gb) else {
                return Priced::Unknown("the cost-esg chargeback needs hardware.vcpus and hardware.mem_gb".into());
            };
            notes.synthetic(format!(
                "cost-esg chargeback applied at {}% CPU and {}% memory utilisation (assumed: training pins the machine); disk is not charged",
                sh.avg_cpu_pct, sh.avg_mem_pct
            ));
            notes.info(
                "rates are cost-esg's amortised capex plus power; the VM's kWh and CO2e are cost-esg's to compute, not modelled here",
            );
            let per_h = (sh.avg_cpu_pct / 100.0) * f64::from(v) * cpu_per_core_h.to_f64_lossy()
                + (sh.avg_mem_pct / 100.0) * m * mem_per_gb_h.to_f64_lossy();
            let cost = [hours[0] * per_h, hours[1] * per_h, hours[2] * per_h];
            Priced::Ok(Box::new(Outcome {
                wall,
                cost,
                lines: vec![("chargeback".into(), "vm-hour".into(), hours[1], cost[1])],
                phases: vec![(Phase::Startup, startup), (Phase::Run, r[1])],
                energy: measured_energy(sh),
            }))
        }
        OwnedBasis::Tco(n) => {
            let h = match tco_hour(n, &row.asset) {
                Ok(h) => h,
                Err(w) => return Priced::Unknown(w),
            };
            let share = match node_share(row, sh, notes) {
                Ok(x) => x,
                Err(w) => return Priced::Unknown(w),
            };
            notes.synthetic(
                "node power draw is nominal (tcofold EnergyModel is tainted): idle and load watts are named parameters, not a meter",
            );
            let measured = sh.energy.as_ref().filter(|x| x.is_measured());
            let mut cost = [0.0; 3];
            let mut kwh = [0.0; 3];
            for i in 0..3 {
                match measured {
                    // A meter reading replaces the modelled energy term, and the idle burn between runs stops being attributed.
                    Some(m) => {
                        kwh[i] = m.kwh() * n.pue;
                        cost[i] = hours[i] * share * h.capital_per_busy_h + kwh[i] * h.elec_per_kwh;
                    }
                    None => {
                        kwh[i] = h.load_kw * hours[i] * share;
                        cost[i] = hours[i] * share * (h.capital_per_busy_h + h.energy_per_busy_h);
                    }
                }
            }
            if let Some(m) = measured {
                notes.info(format!(
                    "energy is MEASURED ({}; covers {:?}) times PUE {}; the modelled energy term (including idle burn) is replaced",
                    m.method, m.coverage, n.pue
                ));
            } else {
                notes.synthetic("energy is MODELLED from nominal watts, not metered");
            }
            let energy = Band::new(kwh[0], kwh[1], kwh[2]).ok().map(|k| Energy {
                kg_co2e: n.kg_co2_per_kwh.and_then(|g| k.scale(g).ok()),
                kwh: k,
                basis: if measured.is_some() { EnergyBasis::Measured } else { EnergyBasis::Modelled },
            });
            let mut lines =
                vec![("capital".to_string(), "busy-hour".to_string(), hours[1] * share, hours[1] * share * h.capital_per_busy_h)];
            lines.push(("energy".into(), "busy-hour".into(), hours[1] * share, cost[1] - hours[1] * share * h.capital_per_busy_h));
            Priced::Ok(Box::new(Outcome { wall, cost, lines, phases: vec![(Phase::Startup, startup), (Phase::Run, r[1])], energy }))
        }
    }
}

fn cpu(t: &CpuTerms, row: &PriceRow, r: [f64; 3], sh: &Shape, notes: &mut Notes) -> Priced {
    let Some(per_h) = t.per_h else { return Priced::Unknown("the hourly rate is not known".into()) };
    if sh.spot.is_some() {
        return Priced::Unknown("spot requested, but a CPU row has no spot price".into());
    }
    let q = match quantity(row, sh) {
        Ok(q) => q,
        Err(w) => return Priced::Unknown(w),
    };
    let node = match &t.node {
        None => None,
        Some(n) => match (tco_hour(n, &row.asset), node_share(row, sh, notes)) {
            (Ok(h), Ok(share)) => Some((h, share)),
            (Err(w), _) | (_, Err(w)) => return Priced::Unknown(w),
        },
    };
    if per_h == Minor::ZERO && node.is_none() {
        notes.info("marginal cost only: no purchase is amortised, so this is a floor, not the cost of owning the machine");
    }
    if node.is_some() {
        notes.synthetic("node power draw is nominal (tcofold EnergyModel is tainted)");
    }
    let startup = sh.startup_override_s.unwrap_or(0.0);
    let mut wall = [0.0; 3];
    let mut cost = [0.0; 3];
    for i in 0..3 {
        wall[i] = startup + r[i];
        let hours = wall[i] / 3600.0;
        cost[i] = hours * q * per_h.to_f64_lossy()
            + node.as_ref().map_or(0.0, |(h, share)| hours * share * (h.capital_per_busy_h + h.energy_per_busy_h));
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
            region: None,
            subprocessor: crate::provider::Subprocessor::Unknown,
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
                per_h: per_s.map(|p| Minor::new(p * 3600)),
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

    pub fn node(purchase: i128) -> crate::row::NodeTco {
        crate::row::NodeTco {
            purchase: Minor::new(purchase),
            salvage_floor: Minor::new(0),
            maintenance_per_year: Minor::new(0),
            elec_per_kwh: Some(Minor::new(300_000)),
            kg_co2_per_kwh: Some(0.5),
            horizon_years: 4.0,
            depreciation_rate: 0.14,
            busy_fraction: 0.25,
            idle_w: 100.0,
            load_w: 400.0,
            pue: 1.0,
        }
    }

    pub fn owned_row(basis: Option<OwnedBasis>) -> PriceRow {
        let mut r = row("proxmox-lab", Some("A100-80GB"), Unit::Instance, Terms::Owned(OwnedTerms { basis }));
        r.gpus = 4;
        r
    }

    #[test]
    fn owned_tco_follows_tcofolds_closed_form() {
        // 10,000 units, d = 0.14, H = 4, busy a quarter of the time, 100 W idle and 400 W load, 0.30 per kWh, no maintenance.
        let n = node(10_000_000_000);
        let r = owned_row(Some(OwnedBasis::Tco(n.clone())));
        let e = price(&r, &declared(3600.0), &Shape::gpus(4));
        // Independent evaluation of C_net / busy hours with tcofold's own energy model.
        let cfg = tcofold::NodeConfig {
            elec_aud_per_kwh: 0.30,
            co2_kg_per_kwh: 0.5,
            idle_w: 100.0,
            load_w: 400.0,
            load_frac: 0.25,
            maintenance_aud_yr_hardware: 0.0,
            horizon_years: 4.0,
            depreciation_rate: 0.14,
            salvage_floor_aud: 0.0,
            discount_rate: 0.0,
        };
        let en = tcofold::EnergyModel::compute(100.0, 400.0, 0.25, &cfg);
        let r_future = 10_000.0 * 0.86_f64.powf(4.0);
        let per_busy_h = (10_000.0 - r_future + en.energy_cost_aud) / (4.0 * 8760.0 * 0.25);
        assert_eq!(p50(&e), (per_busy_h * 1e6).round() as i128, "all 4 of 4 GPUs for one hour is the whole node-hour");
        // Half the GPUs, half the node.
        let half = price(&r, &declared(3600.0), &Shape::gpus(2));
        assert!((p50(&half) as f64 - per_busy_h * 1e6 / 2.0).abs() <= 1.0);
        // Energy and carbon are the modelled load: 400 W for an hour, 0.4 kWh, times 0.5 kg.
        let en = e.energy.clone().unwrap();
        assert_eq!(en.basis, EnergyBasis::Modelled);
        assert!((en.kwh.p50 - 0.4).abs() < 1e-12 && (en.kg_co2e.unwrap().p50 - 0.2).abs() < 1e-12);
        assert!(e.tainted() && e.provenance.synthetic.iter().any(|s| s.contains("tcofold EnergyModel is tainted")));
        // The job cannot ask for more GPUs than the node has.
        assert!(price(&r, &declared(1.0), &Shape::gpus(5)).cost.is_none());
    }

    #[test]
    fn owned_energy_is_measured_when_a_record_exists_else_modelled_and_labelled() {
        let r = owned_row(Some(OwnedBasis::Tco(crate::row::NodeTco { pue: 1.5, ..node(10_000_000_000) })));
        let modelled = price(&r, &declared(3600.0), &Shape::gpus(4));
        assert!((modelled.energy.as_ref().unwrap().kwh.p50 - 0.4 * 1.5).abs() < 1e-12, "PUE multiplies the nominal watts");
        let mut sh = Shape::gpus(4);
        sh.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 3600.0, 0.2 * 3.6e6).unwrap());
        let m = price(&r, &declared(3600.0), &sh);
        let en = m.energy.clone().unwrap();
        assert_eq!(en.basis, EnergyBasis::Measured);
        assert!((en.kwh.p50 - 0.3).abs() < 1e-12, "0.2 kWh measured times PUE 1.5");
        assert!(m.provenance.assumptions.iter().any(|a| a.contains("MEASURED")));
        assert!(!m.provenance.synthetic.iter().any(|s| s.contains("MODELLED")), "a measured run does not claim modelled energy");
        // The measured run replaces the energy term, so its cost differs from the modelled one by exactly the energy swap.
        assert_ne!(p50(&m), p50(&modelled));
        // An unknown tariff makes the cost unknown, not free.
        let mut n = node(10_000_000_000);
        n.elec_per_kwh = None;
        assert!(price(&owned_row(Some(OwnedBasis::Tco(n))), &declared(3600.0), &Shape::gpus(1)).cost.is_none());
    }

    #[test]
    fn owned_flat_and_chargeback_bases() {
        let flat = owned_row(Some(OwnedBasis::Flat { per_h: Minor::new(1_000_000) }));
        assert_eq!(p50(&price(&flat, &declared(3600.0), &Shape::gpus(2))), 2_000_000, "per accelerator");
        // cost-esg: cost = cpu% * hours * cores * cpu_rate + mem% * hours * gb * mem_rate; no kWh is modelled here.
        let cb = owned_row(Some(OwnedBasis::Chargeback { cpu_per_core_h: Minor::new(16_000), mem_per_gb_h: Minor::new(4_400) }));
        let mut sh = Shape::cpu(Some(4));
        sh.mem_gb = Some(8.0);
        sh.avg_cpu_pct = 30.0;
        sh.avg_mem_pct = 60.0;
        let e = price(&cb, &declared(720.0 * 3600.0), &sh);
        let cpu: f64 = 0.30 * 720.0 * 4.0 * 16_000.0;
        let mem: f64 = 0.60 * 720.0 * 8.0 * 4_400.0;
        assert_eq!(p50(&e), (cpu + mem).round() as i128);
        assert!(e.energy.is_none(), "cost-esg is the authority for a VM's kWh; none is invented here");
        assert!(price(&cb, &declared(100.0), &Shape::cpu(None)).cost.is_none(), "needs the VM shape");
        // An unknown basis is unknown, not free.
        assert!(price(&owned_row(None), &declared(100.0), &Shape::gpus(1)).cost.is_none());
    }

    #[test]
    fn cpu_is_core_hours_with_optional_tco_and_marginal_cost_is_labelled() {
        let t = CpuTerms { per_h: Some(Minor::new(10_000)), node: None };
        let r = row("ssh-box", None, Unit::Vcpu, Terms::Cpu(t));
        assert_eq!(p50(&price(&r, &declared(7200.0), &Shape::cpu(Some(8)))), 8 * 2 * 10_000);
        assert!(price(&r, &declared(7200.0), &Shape::cpu(None)).cost.is_none(), "per-vCPU row without vcpus is unknown");
        let free = row("local", None, Unit::Instance, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(0)), node: None }));
        let e = price(&free, &declared(100.0), &Shape::cpu(None));
        assert_eq!(p50(&e), 0);
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("marginal cost only")));
        // With a node's TCO added, a 4-of-16-vCPU job pays a quarter of the node-hour.
        let mut with =
            row("ssh-box", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(0)), node: Some(node(1_000_000_000)) }));
        with.vcpus = Some(16);
        let a = price(&with, &declared(3600.0), &Shape::cpu(Some(4)));
        let b = price(&with, &declared(3600.0), &Shape::cpu(Some(16)));
        assert!((p50(&b) as f64 / 4.0 - p50(&a) as f64).abs() <= 1.0);
        assert!(p50(&a) > 0);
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
        let owned = owned_row(Some(OwnedBasis::Tco(node(rate * 1_000_000))));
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
            (row("c", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(rate)), node: None })), Shape::cpu(Some(3))),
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
        // With a flat accelerator rate equal to the rental rate, and no startup or idle, the two formulas must agree to the
        // minor unit.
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
            let own = owned_row(Some(OwnedBasis::Flat { per_h: Minor::new(per_h) }));
            let a = price(&rental, &declared(secs), &Shape::gpus(gpus));
            let b = price(&own, &declared(secs), &Shape::gpus(gpus));
            let (ca, cb) = (a.cost.unwrap(), b.cost.unwrap());
            assert_eq!((ca.lo, ca.p50, ca.hi), (cb.lo, cb.p50, cb.hi), "per_h {per_h} gpus {gpus} secs {secs}");
        }
    }

    #[test]
    fn property_a_tco_that_recovers_nothing_and_burns_nothing_equals_straight_amortisation() {
        // d -> 1 (nothing recovered), no maintenance, no tariff, full utilisation: C_net / (H * 8760 * u) is purchase / (H * 8760), so a
        // tcofold-basis node must match the flat per-hour figure it implies, scaled by the share of the node used.
        let mut g = Lcg(13);
        for _ in 0..200 {
            let years = 1.0 + (g.next() % 6) as f64;
            let purchase = 1_000_000_000 + (g.next() % 9_000_000_000) as i128;
            let gpus = 1 + (g.next() % 4) as u32;
            let mut n = node(purchase);
            n.depreciation_rate = 0.999_999_999;
            n.elec_per_kwh = Some(Minor::ZERO);
            n.horizon_years = years;
            n.busy_fraction = 1.0;
            let own = owned_row(Some(OwnedBasis::Tco(n)));
            let e = price(&own, &declared(36_000.0), &Shape::gpus(gpus));
            let implied_per_h = purchase as f64 / (years * 8760.0);
            let want = implied_per_h * 10.0 * f64::from(gpus) / 4.0;
            assert!((p50(&e) as f64 - want).abs() <= 0.5 + 1e-6 * want, "{} vs {want}", p50(&e));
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
            (owned_row(None), Shape::gpus(1)),
            (row("c", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: None, node: None })), Shape::cpu(Some(2))),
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
