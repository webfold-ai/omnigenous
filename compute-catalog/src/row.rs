//! Price rows. Money is [`Minor`] in the row's [`Asset`]; every rate that may be unknown is an `Option`.

use cost_estimate::{Asset, Minor, RateRef, Res};

/// The five cost models. A substrate is how the hardware is paid for, not who owns the logo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Substrate {
    /// Per-second serverless containers (Modal-like): cold start, increment and minimum, no idle machine.
    Serverless,
    /// Hourly rental, on-demand or spot (RunPod, Verda, Lambda-like).
    Rental,
    /// A VM or droplet (DigitalOcean, BinaryLane-like): provisioning time, egress, GPU or CPU.
    Vm,
    /// Hardware you own (a Proxmox node): amortisation, power, PUE, optional opportunity cost.
    Owned,
    /// A plain CPU on this machine or over ssh: core-hours and optional amortisation.
    Cpu,
}

impl Substrate {
    pub const ALL: [Substrate; 5] = [Substrate::Serverless, Substrate::Rental, Substrate::Vm, Substrate::Owned, Substrate::Cpu];

    pub fn name(self) -> &'static str {
        match self {
            Substrate::Serverless => "serverless",
            Substrate::Rental => "rental",
            Substrate::Vm => "vm",
            Substrate::Owned => "owned",
            Substrate::Cpu => "cpu",
        }
    }

    pub fn parse(x: &str) -> Res<Substrate> {
        Substrate::ALL
            .into_iter()
            .find(|s| s.name() == x)
            .ok_or_else(|| format!("substrate '{x}' is not one of serverless, rental, vm, owned, cpu"))
    }
}

/// What a unit rate multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Gpu,
    Instance,
    Vcpu,
}

impl Unit {
    pub fn name(self) -> &'static str {
        match self {
            Unit::Gpu => "gpu",
            Unit::Instance => "instance",
            Unit::Vcpu => "vcpu",
        }
    }

    pub fn parse(x: &str) -> Res<Unit> {
        [Unit::Gpu, Unit::Instance, Unit::Vcpu]
            .into_iter()
            .find(|u| u.name() == x)
            .ok_or_else(|| format!("unit '{x}' is not one of gpu, instance, vcpu"))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServerlessTerms {
    /// Minor units per unit-second while a container runs.
    pub per_s: Option<Minor>,
    /// Container start and application load, billed. `None` = not known.
    pub cold_start_s: Option<f64>,
    /// Billed after the last input before the container scales to zero.
    pub idle_tail_s: f64,
    /// Billing increment in seconds; 0 means continuous.
    pub increment_s: f64,
    pub min_billed_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RentalTerms {
    pub on_demand_per_h: Option<Minor>,
    pub spot_per_h: Option<Minor>,
    pub startup_s: Option<f64>,
    pub idle_s: f64,
    /// `None` = the source does not say; the model assumes 1 s and labels it.
    pub increment_s: Option<f64>,
    pub min_billed_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VmTerms {
    pub per_h: Option<Minor>,
    pub provision_s: Option<f64>,
    pub increment_s: f64,
    pub min_billed_s: f64,
    /// A floor on the compute charge for one VM lifetime (DigitalOcean: the larger of 60 s and $0.01).
    pub min_charge: Option<Minor>,
    pub egress_per_gib: Option<Minor>,
    /// Free egress per run. Allowances are usually pooled per team per month, so 0 is the marginal, conservative view.
    pub free_egress_gib: f64,
}

/// Purchase cost spread over useful life and utilisation, or a flat hourly figure the operator states.
#[derive(Clone, Debug, PartialEq)]
pub enum Amort {
    /// Minor units per unit-hour, all-in (the legacy `local_usd_per_hour`).
    Flat { per_h: Minor },
    /// `purchase / (useful_life_h * utilisation * units)` per unit-hour. Only busy hours carry the cost, so a node that
    /// is busy a quarter of the time costs four times as much per busy hour.
    Purchase { purchase: Minor, useful_life_h: f64, utilisation: f64, units: u32 },
}

/// cost-esg `PowerProfile` (hosting-runtime/crates/cost-esg), field for field except `pue`, which is
/// [`EnergyTerms::pue`] here so it exists in one place.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerProfile {
    pub node_idle_w: f64,
    pub node_max_w: f64,
    pub mem_w_per_gb: f64,
    pub active_share_denominator: f64,
    pub idle_share_denominator: f64,
}

/// cost-esg `CostRates`: the chargeback for the CPU and memory a VM holds. cost-esg's rates are amortised capex plus power.
#[derive(Clone, Debug, PartialEq)]
pub enum Chargeback {
    /// The operator states that no CPU or memory charge applies to this row.
    Excluded,
    Rates {
        cpu_per_core_h: Minor,
        mem_per_gb_h: Minor,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AccelTerms {
    pub amort: Amort,
    /// Extra hourly cost of not renting the box out, per accelerator. Optional; `None` is "not claimed".
    pub opportunity_per_h: Option<Minor>,
    /// Board power per accelerator at the load this job produces, watts. `None` = unknown.
    pub board_w: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyTerms {
    /// cost-esg's node power profile. `None` = no model for the node's CPU and memory draw.
    pub power: Option<PowerProfile>,
    /// PUE applied to every IT-energy figure, measured or modelled. Must be >= 1.
    pub pue: f64,
    pub kwh_price: Option<Minor>,
    pub kg_co2_per_kwh: Option<f64>,
    /// True: bill facility energy at `kwh_price` (the other rates do not include power). False: report kWh and CO2e
    /// only, because the chargeback rates already include power (the unit-economics fixtures say so: "amortised capex +
    /// power").
    pub charge: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OwnedTerms {
    /// `None` = unknown, and then the cost is unknown.
    pub chargeback: Option<Chargeback>,
    /// `None` = no accelerator terms; a job that asks for GPUs then has an unknown cost.
    pub accel: Option<AccelTerms>,
    pub energy: Option<EnergyTerms>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuTerms {
    /// Minor units per unit-hour. `Some(0)` is the stated marginal cost of a machine you already own.
    pub per_h: Option<Minor>,
    pub amort: Option<Amort>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Terms {
    Serverless(ServerlessTerms),
    Rental(RentalTerms),
    Vm(VmTerms),
    Owned(OwnedTerms),
    Cpu(CpuTerms),
}

impl Terms {
    pub fn substrate(&self) -> Substrate {
        match self {
            Terms::Serverless(_) => Substrate::Serverless,
            Terms::Rental(_) => Substrate::Rental,
            Terms::Vm(_) => Substrate::Vm,
            Terms::Owned(_) => Substrate::Owned,
            Terms::Cpu(_) => Substrate::Cpu,
        }
    }
}

/// One row of the price book, keyed `(substrate, provider, sku)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PriceRow {
    pub provider: String,
    pub sku: String,
    /// The accelerator class this row serves (`H100`), or `None` for a CPU-only row.
    pub gpu: Option<String>,
    /// Accelerators per instance. For `Unit::Gpu` rows, 1.
    pub gpus: u32,
    pub vcpus: Option<u32>,
    pub unit: Unit,
    pub asset: Asset,
    pub terms: Terms,
    /// rate_id, source, as_of, confidence.
    pub rate: RateRef,
    /// Caveats that must travel with every estimate priced from this row.
    pub notes: Vec<String>,
}

impl PriceRow {
    pub fn substrate(&self) -> Substrate {
        self.terms.substrate()
    }

    pub fn key(&self) -> (Substrate, &str, &str) {
        (self.substrate(), &self.provider, &self.sku)
    }

    /// A short name for tables: `rental/runpod/H100-SXM`.
    pub fn label(&self) -> String {
        format!("{}/{}/{}", self.substrate().name(), self.provider, self.sku)
    }
}
