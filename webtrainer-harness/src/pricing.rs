//! Price book. Every rate carries its provenance and read date, so a number in a report traces back to a page.
//! Prices move: re-read the source before spending. An unknown rate is `None`, never a guess, and the budget
//! guard refuses to start an arm whose rate is unknown.
//!
//! Rates live in hashtrinity `Table`s keyed `"cloud/gpu"` (USD per second).

use crate::term::{only, parse_yaml_text, TermExt};
use crate::Res;
use hashtrinity::Table;

/// Modal, USD per second. SOURCED from modal.com/pricing, read 2026-10-10 (ptyktos-gpumode docs/COSTS.md,
/// section 2). Default is preemptible; non-preemptible is 3x, region pinning 1.15x to 1.75x.
const MODAL_PER_S: [(&str, f64); 8] = [
    ("T4", 0.000164),
    ("L4", 0.000222),
    ("A10", 0.000306),
    ("L40S", 0.000542),
    ("A100-40GB", 0.000583),
    ("A100-80GB", 0.000694),
    ("H100", 0.001097),
    ("B200", 0.001736),
];

/// Verda, USD per GPU-hour as (on-demand, spot). SOURCED from verda.com/pricing, read 2026-10-10.
const VERDA_PER_H: [(&str, f64, f64); 5] = [
    ("B200", 7.42, 3.71),
    ("H100", 3.93, 1.96),
    ("A100-80GB", 1.89, 0.9445),
    ("A100-40GB", 1.37, 0.6865),
    ("L40S", 1.62, 0.811),
];

const SRC_MODAL: &str = "modal.com/pricing, read 2026-10-10 via ptyktos-gpumode docs/COSTS.md (SOURCED)";
const SRC_VERDA: &str = "verda.com/pricing, read 2026-10-10 via ptyktos-gpumode docs/COSTS.md (SOURCED)";
const SRC_LOCAL: &str = "marginal cost of owned hardware; set local_usd_per_hour to amortize";

/// Modal bills application load time, and 60 s of idle after the last input unless the container is told
/// otherwise. This is an ESTIMATE until the first metered run replaces it.
pub const MODAL_STARTUP_S_DEFAULT: f64 = 30.0;
pub const MODAL_IDLE_S: f64 = 2.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Rate {
    pub usd_per_s: Option<f64>,
    pub source: String,
    pub startup_s: f64,
    pub idle_s: f64,
}

impl Rate {
    fn unknown(why: String) -> Rate {
        Rate { usd_per_s: None, source: why, startup_s: 0.0, idle_s: 0.0 }
    }
}

pub struct PriceBook {
    pub local_usd_per_hour: f64,
    /// "cloud" -> USD per vCPU-hour. Not verified for any provider: supply it in a price file.
    cpu_per_vcpu_hour: Table<String, f64>,
    /// "cloud/gpu" and "cloud/gpu:spot" -> USD per second.
    gpu_per_s: Table<String, f64>,
    /// "cloud/gpu" -> where the number came from.
    gpu_source: Table<String, String>,
}

/// Last write wins. hashtrinity's `insert_with` calls `f(new, old)`.
fn put<V>(t: &mut Table<String, V>, k: String, v: V) {
    t.insert_with(k, v, |new, _old| new);
}

impl Default for PriceBook {
    fn default() -> Self {
        let mut gpu_per_s = Table::new();
        let mut gpu_source = Table::new();
        for (g, per_s) in MODAL_PER_S {
            put(&mut gpu_per_s, format!("modal/{g}"), per_s);
            put(&mut gpu_source, format!("modal/{g}"), SRC_MODAL.to_string());
        }
        for (g, od, spot) in VERDA_PER_H {
            put(&mut gpu_per_s, format!("verda/{g}"), od / 3600.0);
            put(&mut gpu_per_s, format!("verda/{g}:spot"), spot / 3600.0);
            put(&mut gpu_source, format!("verda/{g}"), SRC_VERDA.to_string());
        }
        PriceBook { local_usd_per_hour: 0.0, cpu_per_vcpu_hour: Table::new(), gpu_per_s, gpu_source }
    }
}

impl PriceBook {
    /// Overrides from a YAML price file. Keys: `local_usd_per_hour`, `cpu_usd_per_vcpu_hour` (a map by cloud),
    /// `gpu_usd_per_hour` (a map keyed `cloud/gpu`, e.g. `runpod/MI300X: 2.39`). Everything else is rejected.
    pub fn from_yaml(src: &str) -> Res<PriceBook> {
        let t = parse_yaml_text(src)?;
        only(&t, &["local_usd_per_hour", "cpu_usd_per_vcpu_hour", "gpu_usd_per_hour"], "price file")?;
        let mut book = PriceBook::default();
        if let Some(v) = t.get("local_usd_per_hour") {
            book.local_usd_per_hour = v.as_f64().filter(|x| *x >= 0.0).ok_or("local_usd_per_hour: expected a number >= 0")?;
        }
        if let Some(m) = t.get("cpu_usd_per_vcpu_hour").and_then(|m| m.as_fields()) {
            for (cloud, v) in m {
                let r = v.as_f64().filter(|x| *x >= 0.0).ok_or(format!("cpu_usd_per_vcpu_hour.{cloud}: expected a number >= 0"))?;
                put(&mut book.cpu_per_vcpu_hour, cloud.clone(), r);
            }
        }
        if let Some(m) = t.get("gpu_usd_per_hour").and_then(|m| m.as_fields()) {
            for (key, v) in m {
                let r = v.as_f64().filter(|x| *x >= 0.0).ok_or(format!("gpu_usd_per_hour.{key}: expected a number >= 0"))?;
                put(&mut book.gpu_per_s, key.clone(), r / 3600.0);
                put(&mut book.gpu_source, key.clone(), format!("price file ({key})"));
            }
        }
        Ok(book)
    }

    pub fn from_file(path: Option<&str>) -> Res<PriceBook> {
        match path {
            None => Ok(PriceBook::default()),
            Some(p) => {
                let src = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
                PriceBook::from_yaml(&src).map_err(|e| format!("{p}: {e}"))
            }
        }
    }

    pub fn gpu_rate(&self, cloud: &str, gpu: &str, count: u32, spot: bool, startup_s: Option<f64>) -> Rate {
        if cloud == "local" {
            return Rate {
                usd_per_s: Some(self.local_usd_per_hour * f64::from(count) / 3600.0),
                source: SRC_LOCAL.to_string(),
                startup_s: 0.0,
                idle_s: 0.0,
            };
        }
        let base = format!("{cloud}/{gpu}");
        let key = if spot { format!("{base}:spot") } else { base.clone() };
        let Some(per_s) = self.gpu_per_s.get(&key).or_else(|| if spot { None } else { self.gpu_per_s.get(&base) }) else {
            return Rate::unknown(format!("no rate for {key}: add gpu_usd_per_hour: {{{base}: <usd per hour>}} to a price file"));
        };
        let source = self.gpu_source.get(&base).cloned().unwrap_or_else(|| format!("price file ({base})"));
        let (startup, idle) = if cloud == "modal" {
            (startup_s.unwrap_or(MODAL_STARTUP_S_DEFAULT), MODAL_IDLE_S)
        } else {
            (startup_s.unwrap_or(0.0), 0.0)
        };
        Rate { usd_per_s: Some(per_s * f64::from(count)), source, startup_s: startup, idle_s: idle }
    }

    pub fn cpu_rate(&self, cloud: &str, vcpus: Option<u32>, startup_s: Option<f64>) -> Rate {
        if cloud == "local" {
            return Rate {
                usd_per_s: Some(self.local_usd_per_hour / 3600.0),
                source: SRC_LOCAL.to_string(),
                startup_s: 0.0,
                idle_s: 0.0,
            };
        }
        match (self.cpu_per_vcpu_hour.get(&cloud.to_string()), vcpus) {
            (Some(per_h), Some(v)) => {
                let (startup, idle) = if cloud == "modal" {
                    (startup_s.unwrap_or(MODAL_STARTUP_S_DEFAULT), MODAL_IDLE_S)
                } else {
                    (startup_s.unwrap_or(0.0), 0.0)
                };
                Rate {
                    usd_per_s: Some(per_h * f64::from(v) / 3600.0),
                    source: format!("price file (cpu {cloud})"),
                    startup_s: startup,
                    idle_s: idle,
                }
            }
            _ => Rate::unknown(format!("no cpu rate for {cloud}: set cpu_usd_per_vcpu_hour.{cloud} and hardware.vcpus")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_modal_and_verda_rates_match_the_sourced_table() {
        let p = PriceBook::default();
        let h100 = p.gpu_rate("modal", "H100", 1, false, None);
        assert_eq!(h100.usd_per_s, Some(0.001097));
        assert_eq!(h100.startup_s, MODAL_STARTUP_S_DEFAULT);
        assert!((p.gpu_rate("modal", "B200", 1, false, None).usd_per_s.unwrap() * 3600.0 - 6.2496).abs() < 1e-9);
        let spot = p.gpu_rate("verda", "H100", 1, true, None).usd_per_s.unwrap() * 3600.0;
        assert!((spot - 1.96).abs() < 1e-9);
        assert!((p.gpu_rate("verda", "H100", 4, false, None).usd_per_s.unwrap() * 3600.0 - 4.0 * 3.93).abs() < 1e-9);
    }

    #[test]
    fn unknown_rates_stay_unknown() {
        let p = PriceBook::default();
        assert_eq!(p.gpu_rate("runpod", "MI300X", 1, false, None).usd_per_s, None);
        assert_eq!(p.gpu_rate("modal", "B200", 1, true, None).usd_per_s.map(|_| ()), None, "modal has no spot key");
        assert_eq!(p.cpu_rate("modal", Some(8), None).usd_per_s, None);
    }

    #[test]
    fn price_file_overrides_and_adds() {
        let p = PriceBook::from_yaml(
            "local_usd_per_hour: 0.05\ncpu_usd_per_vcpu_hour:\n  modal: 0.1\ngpu_usd_per_hour:\n  runpod/MI300X: 2.39\n  modal/H100: 4.0\n",
        )
        .unwrap();
        assert!((p.gpu_rate("runpod", "MI300X", 1, false, None).usd_per_s.unwrap() * 3600.0 - 2.39).abs() < 1e-9);
        assert!((p.gpu_rate("modal", "H100", 1, false, None).usd_per_s.unwrap() * 3600.0 - 4.0).abs() < 1e-9);
        assert!((p.cpu_rate("local", None, None).usd_per_s.unwrap() * 3600.0 - 0.05).abs() < 1e-12);
        assert!((p.cpu_rate("modal", Some(10), None).usd_per_s.unwrap() * 3600.0 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn price_file_rejects_unknown_keys_and_negative_rates() {
        assert!(PriceBook::from_yaml("surprise: 1\n").is_err());
        assert!(PriceBook::from_yaml("local_usd_per_hour: -1\n").is_err());
    }
}
