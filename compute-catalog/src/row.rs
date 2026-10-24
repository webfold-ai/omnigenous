//! Price rows. Money is [`Minor`] in the row's [`Asset`]; every rate that may be unknown is an `Option`.

use crate::provider::Subprocessor;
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
    /// Minor units per unit-HOUR while a container runs. Providers quote this per second and bill per second; the rate
    /// is stored x3600 so it stays an exact integer at any scale (0.001097 USD/s is 3,949,200 micro-USD/h).
    pub per_h: Option<Minor>,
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

/// The inputs of tcofold's closed-form TCO for one node, with money as minor units of the row's asset. Field for field
/// these are `tcofold::NodeConfig` plus the purchase price and a PUE. tcofold's names say AUD; the model passes units
/// of the row's asset through unchanged (there is no FX), so a USD row gives USD.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeTco {
    pub purchase: Minor,
    pub salvage_floor: Minor,
    pub maintenance_per_year: Minor,
    /// Tariff per kWh. `None` = unknown, and then the cost is unknown.
    pub elec_per_kwh: Option<Minor>,
    pub kg_co2_per_kwh: Option<f64>,
    /// H: years over which the purchase is depreciated and the energy is summed.
    pub horizon_years: f64,
    /// d: annual depreciation, `R_future = purchase * (1 - d)^H`, floored at `salvage_floor`.
    pub depreciation_rate: f64,
    /// u: fraction of all hours the node is busy. Idle burn is carried by the busy hours, as in tcofold.
    pub busy_fraction: f64,
    pub idle_w: f64,
    pub load_w: f64,
    /// Applied to both power figures before they reach tcofold, which has no PUE of its own.
    pub pue: f64,
}

/// How an owned node's hour is priced.
#[derive(Clone, Debug, PartialEq)]
pub enum OwnedBasis {
    /// An all-in hourly figure the operator states, per accelerator (or per node for a CPU-only job). Electricity is
    /// not added. This is the older `local_usd_per_hour`.
    Flat { per_h: Minor },
    /// tcofold's closed form: `C_net / (H * 8760 * u)` per busy hour, shared by accelerators or vCPUs.
    Tco(NodeTco),
    /// cost-esg's chargeback rates (the unit-economics fixtures), imported as data: amortised capex plus power per
    /// core-hour and per GiB-hour. No power model rides along: cost-esg is the authority for a VM's kWh.
    Chargeback { cpu_per_core_h: Minor, mem_per_gb_h: Minor },
}

#[derive(Clone, Debug, PartialEq)]
pub struct OwnedTerms {
    /// `None` = unknown, and then the cost is unknown.
    pub basis: Option<OwnedBasis>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuTerms {
    /// Minor units per unit-hour. `Some(0)` is the stated marginal cost of a machine you already own.
    pub per_h: Option<Minor>,
    /// Optional: add the node's tcofold TCO, shared by vCPUs.
    pub node: Option<NodeTco>,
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
    /// Caveats that must travel with every estimate priced from this row. A note that starts with `SYNTHETIC:` names a
    /// placeholder input and taints every estimate priced from the row.
    pub notes: Vec<String>,
    /// Where the hardware is, as a region id (`au-...`). `None` = not stated, which residency treats as denied.
    pub region: Option<String>,
    pub subprocessor: Subprocessor,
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
