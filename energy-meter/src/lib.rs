//! energy-meter: measure the energy a run used, from the device, and say how it was measured.
//!
//! Lifted and recreated from Zeus's `zeusd` device layer (github.com/ml-energy/zeus, Apache-2.0; NSDI'23 "Zeus:
//! Understanding and Optimizing GPU Energy Consumption of DNN Training"). See NOTICE and docs/research/zeus.md section 6.
//!
//! - [`backend`]: NVML and AMD SMI through dlopen, RAPL powercap sysfs, each behind a trait so tests use fakes.
//! - [`counter`]: wrap-safe cumulative energy; resets are detected, not subtracted.
//! - [`integrate`]: trapezoid integration of power samples, with the accuracy caveats written next to the code.
//! - [`window`]: [`Meter`] with named concurrent begin/end windows; counter or power-sampling per device.
//! - [`aggregation`]: qualify one source interval against an independently reviewed disjoint physical roster.
//! - [`record`]: [`EnergyReport`] (schema 1, JSON) and the `cost_estimate::EnergyRecord` bridge.
//! - [`lease`]: lease-scoped, quantised, audited tenant reads (design 6.4).
//!
//! A value is never wall-socket energy. `coverage` says what was read; a device that could not be read is flagged and
//! left out, never counted as zero.

pub mod aggregation;
pub mod backend;
pub mod clock;
pub mod counter;
pub mod device;
pub mod error;
pub mod focus;
pub mod integrate;
pub mod lease;
pub mod record;
pub mod window;

pub use aggregation::{
    AggregateQuality, AggregationFailure, EnergySource, ExpectedEnergyDevice, QualifiedEnergyTotal, ReviewedEnergyRoster,
};
pub use clock::{Clock, FakeClock, SystemClock};
pub use counter::{keepalive_interval_s, wrap_period_s, CounterReading, CounterTracker};
pub use device::{CounterSpec, DeviceInfo, DeviceKind, FakeDevice, Method, PowerDevice, Scope, Sharing};
pub use error::{MResult, MeterError};
pub use focus::{EnergyEvidenceRef, EnergyUsageExtension, ReviewedUsageAttribution, UsageExportError};
pub use integrate::{trapezoid, EdgePolicy, Integral, PowerSample};
pub use record::{Attribution, EnergyReport, ENERGY_LINE_PREFIX};
pub use window::{CumulativeRead, DeviceEnergy, Measurement, Meter, MeterOptions};
