//! CPU package and DRAM energy from the Linux powercap sysfs tree (RAPL).
//!
//! Rust port, modified, of the read path in zeusd `devices/cpu/rapl.rs` (Apache-2.0, ml-energy/zeus): zone discovery
//! under `/sys/class/powercap/intel-rapl`, the container mount `/zeus_sys/class/powercap/intel-rapl` preferred when it
//! exists (Docker masks the real path; zeus mounts the host directory there), `energy_uj` and `max_energy_range_uj`,
//! the `dram` sub-zone, and wrap compensation (here in [`crate::counter`], with zeusd's wrap tests ported there).
//! Not ported: RAPL power-limit control, MSR and HSMP access.
//!
//! Permissions: the energy files are root-only (mode 0400) since CVE-2020-8694 (PLATYPUS); an unreadable file is
//! reported as [`MeterError::Permission`] with that explanation, never as zero energy.
//!
//! RAPL covers the CPU package (cores, uncore, and with the dram zone the DRAM), not the wall socket. RAPL is a model on
//! some Intel generations [UNVERIFIED general knowledge, not stated in the zeus docs]. Most KVM guests and default
//! Docker containers have no powercap tree at all; discovery then returns nothing, honestly.

use crate::counter::CounterTracker;
use crate::device::{CounterSpec, DeviceInfo, DeviceKind, Method, PowerDevice, Scope, Sharing};
use crate::error::{MResult, MeterError};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub const SYS_RAPL_DIR: &str = "/sys/class/powercap/intel-rapl";
pub const CONTAINER_RAPL_DIR: &str = "/zeus_sys/class/powercap/intel-rapl";

/// The container mount if it exists, else the system path (zeusd `RAPL_DIR`).
pub fn default_root() -> PathBuf {
    if Path::new(CONTAINER_RAPL_DIR).exists() {
        PathBuf::from(CONTAINER_RAPL_DIR)
    } else {
        PathBuf::from(SYS_RAPL_DIR)
    }
}

/// One powercap zone: a package or its `dram` sub-zone.
pub struct RaplZone {
    info: DeviceInfo,
    energy_path: PathBuf,
}

fn read_u64(path: &Path) -> MResult<u64> {
    let s = fs::read_to_string(path).map_err(|e| io_err(path, e))?;
    s.trim().parse().map_err(|_| MeterError::Io(format!("{}: not an integer: {:?}", path.display(), s.trim())))
}

fn io_err(path: &Path, e: std::io::Error) -> MeterError {
    if e.kind() == ErrorKind::PermissionDenied {
        MeterError::Permission(format!(
            "{}: {e}. RAPL energy files are root-only since CVE-2020-8694; run as root, grant CAP_DAC_READ_SEARCH, or read through a privileged daemon",
            path.display()
        ))
    } else {
        MeterError::Io(format!("{}: {e}", path.display()))
    }
}

impl RaplZone {
    /// Open the zone directory `dir` (contains `name`, `energy_uj`, `max_energy_range_uj`). The energy file is read
    /// once so a permission problem surfaces at discovery, not mid-window.
    pub fn open(dir: &Path, id: &str, kind: DeviceKind, scope: Scope) -> MResult<RaplZone> {
        for f in ["name", "energy_uj", "max_energy_range_uj"] {
            if !dir.join(f).exists() {
                return Err(MeterError::Unsupported(format!("{} does not exist", dir.join(f).display())));
            }
        }
        let name = fs::read_to_string(dir.join("name")).map_err(|e| io_err(&dir.join("name"), e))?.trim_end().to_string();
        let max = read_u64(&dir.join("max_energy_range_uj"))?;
        let energy_path = dir.join("energy_uj");
        read_u64(&energy_path)?;
        let mut info = DeviceInfo::simple(id, kind, scope);
        info.name = name;
        info.counter = Some(CounterSpec { unit_uj: 1, max_raw: if max > 0 { Some(max) } else { None } });
        info.counter_method = Method::RaplEnergyUj;
        // A RAPL package is shared by every tenant on its cores; only the lease layer may decide otherwise.
        info.sharing = Sharing::TimeSliced;
        Ok(RaplZone { info, energy_path })
    }

    pub fn max_range_uj(&self) -> Option<u64> {
        self.info.counter.and_then(|c| c.max_raw)
    }
}

impl PowerDevice for RaplZone {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn read_energy_raw(&mut self) -> MResult<u64> {
        read_u64(&self.energy_path)
    }
}

/// A zone with its own wrap tracker: the zeusd `get_cpu_energy` / `get_dram_energy` shape, for callers that do not need
/// a full [`crate::Meter`].
pub struct RaplReader {
    pub zone: RaplZone,
    tracker: CounterTracker,
}

impl RaplReader {
    pub fn new(zone: RaplZone) -> RaplReader {
        let spec = zone.info.counter.expect("a RAPL zone always has a counter spec");
        RaplReader { zone, tracker: CounterTracker::new(spec) }
    }

    /// Wrap-compensated cumulative energy in microjoules. Call at least every `keepalive_interval_s` or a wrap can be
    /// missed (zeusd does this with a 30 s keepalive task).
    pub fn cumulative_uj(&mut self, mono_ns: u64) -> MResult<u128> {
        let raw = self.zone.read_energy_raw()?;
        Ok(self.tracker.observe(raw, mono_ns, self.zone.info.max_power_w).cumulative_uj)
    }
}

/// Packages `intel-rapl:N` under `root`, each with its `dram` sub-zone when present. The second list says what was
/// skipped and why. Only directories named exactly `intel-rapl:<digits>` count (not `intel-rapl-mmio:*`).
pub fn discover_in(root: &Path) -> (Vec<RaplZone>, Vec<String>) {
    let (mut zones, mut skipped) = (Vec::new(), Vec::new());
    let entries = match fs::read_dir(root) {
        Ok(e) => e,
        Err(e) => {
            skipped.push(format!("rapl: cannot read {}: {e}", root.display()));
            return (zones, skipped);
        }
    };
    let mut pkgs: Vec<(u32, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().into_string().ok()?;
            let idx: u32 = n.strip_prefix("intel-rapl:")?.parse().ok()?;
            e.path().is_dir().then(|| (idx, e.path()))
        })
        .collect();
    pkgs.sort();
    for (idx, dir) in pkgs {
        match RaplZone::open(&dir, &format!("rapl:{idx}"), DeviceKind::CpuPackage, Scope::Package) {
            Ok(z) => zones.push(z),
            Err(e) => {
                skipped.push(format!("rapl package {idx}: {e}"));
                continue;
            }
        }
        let subs = fs::read_dir(&dir).map(|d| d.flatten().collect::<Vec<_>>()).unwrap_or_default();
        let mut sub_dirs: Vec<PathBuf> = subs
            .into_iter()
            .filter(|e| e.file_name().to_string_lossy().starts_with(&format!("intel-rapl:{idx}:")) && e.path().is_dir())
            .map(|e| e.path())
            .collect();
        sub_dirs.sort();
        for sd in sub_dirs {
            if fs::read_to_string(sd.join("name")).map(|n| n.trim() == "dram").unwrap_or(false) {
                match RaplZone::open(&sd, &format!("rapl:{idx}:dram"), DeviceKind::Dram, Scope::Dram) {
                    Ok(z) => zones.push(z),
                    Err(e) => skipped.push(format!("rapl dram {idx}: {e}")),
                }
                break;
            }
        }
    }
    (zones, skipped)
}

#[cfg(test)]
pub(crate) mod testutil {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    static N: AtomicU32 = AtomicU32::new(0);

    /// A unique scratch directory under the OS temp dir, removed on drop.
    pub struct Tmp(pub PathBuf);

    impl Tmp {
        pub fn new(tag: &str) -> Tmp {
            let p = std::env::temp_dir().join(format!("energy-meter-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
            std::fs::create_dir_all(&p).unwrap();
            Tmp(p)
        }
        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub fn write_zone(dir: &Path, name: &str, energy: u64, max: u64) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("name"), format!("{name}\n")).unwrap();
        std::fs::write(dir.join("energy_uj"), format!("{energy}\n")).unwrap();
        std::fs::write(dir.join("max_energy_range_uj"), format!("{max}\n")).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn set(dir: &Path, v: u64) {
        fs::write(dir.join("energy_uj"), format!("{v}\n")).unwrap();
    }

    #[test]
    fn discovers_packages_and_dram_and_ignores_mmio_twins() {
        let t = Tmp::new("disc");
        write_zone(&t.path().join("intel-rapl:0"), "package-0", 5, 1000);
        write_zone(&t.path().join("intel-rapl:0/intel-rapl:0:0"), "core", 1, 1000);
        write_zone(&t.path().join("intel-rapl:0/intel-rapl:0:1"), "dram", 2, 500);
        write_zone(&t.path().join("intel-rapl:1"), "package-1", 9, 1000);
        write_zone(&t.path().join("intel-rapl-mmio:0"), "package-0", 9, 1000);
        let (zones, skipped) = discover_in(t.path());
        let ids: Vec<_> = zones.iter().map(|z| z.info().id.as_str()).collect();
        assert_eq!(ids, ["rapl:0", "rapl:0:dram", "rapl:1"]);
        assert!(skipped.is_empty(), "{skipped:?}");
        assert_eq!(zones[1].max_range_uj(), Some(500));
        assert_eq!(zones[0].info().scope, Scope::Package);
        assert_eq!(zones[1].info().kind, DeviceKind::Dram);
    }

    #[test]
    fn missing_tree_is_reported_not_fatal() {
        let t = Tmp::new("none");
        let (zones, skipped) = discover_in(&t.path().join("absent"));
        assert!(zones.is_empty() && skipped.len() == 1);
    }

    #[test]
    fn incomplete_zone_is_skipped_with_a_reason() {
        let t = Tmp::new("incomplete");
        fs::create_dir_all(t.path().join("intel-rapl:0")).unwrap();
        let (zones, skipped) = discover_in(t.path());
        assert!(zones.is_empty() && skipped[0].contains("does not exist"));
    }

    fn reader(t: &Tmp, max: u64) -> (RaplReader, PathBuf) {
        let dir = t.path().join("intel-rapl:0");
        write_zone(&dir, "package-0", 0, max);
        (RaplReader::new(RaplZone::open(&dir, "rapl:0", DeviceKind::CpuPackage, Scope::Package).unwrap()), dir)
    }

    // Ported from zeusd single_wraparound / multiple_wraparounds, through real files.
    #[test]
    fn reader_compensates_wraps_from_files() {
        let t = Tmp::new("wrap");
        let (mut r, dir) = reader(&t, 1_000);
        let mut read = |v: u64| {
            set(&dir, v);
            r.cumulative_uj(0).unwrap()
        };
        assert_eq!(read(800), 800);
        assert_eq!(read(200), 1_200);
        assert_eq!(read(900), 1_900);
        assert_eq!(read(50), 2_050);
        assert_eq!(read(30), 3_030);
    }

    #[test]
    fn dram_and_package_wrap_independently() {
        let t = Tmp::new("dram");
        write_zone(&t.path().join("intel-rapl:0"), "package-0", 800, 1000);
        write_zone(&t.path().join("intel-rapl:0/intel-rapl:0:0"), "dram", 600, 1000);
        let (zones, _) = discover_in(t.path());
        let mut it = zones.into_iter();
        let (mut cpu, mut dram) = (RaplReader::new(it.next().unwrap()), RaplReader::new(it.next().unwrap()));
        assert_eq!((cpu.cumulative_uj(0).unwrap(), dram.cumulative_uj(0).unwrap()), (800, 600));
        set(t.path().join("intel-rapl:0").as_path(), 100);
        set(t.path().join("intel-rapl:0/intel-rapl:0:0").as_path(), 900);
        assert_eq!((cpu.cumulative_uj(1).unwrap(), dram.cumulative_uj(1).unwrap()), (1_100, 900));
    }

    #[test]
    fn garbage_in_the_energy_file_is_an_io_error_not_zero() {
        let t = Tmp::new("garbage");
        let (mut r, dir) = reader(&t, 1000);
        fs::write(dir.join("energy_uj"), "abc\n").unwrap();
        assert!(matches!(r.cumulative_uj(0), Err(MeterError::Io(_))));
    }

    #[test]
    fn unreadable_file_is_a_permission_error_with_the_cve_hint() {
        use std::os::unix::fs::PermissionsExt;
        let t = Tmp::new("perm");
        write_zone(&t.path().join("intel-rapl:0"), "package-0", 5, 1000);
        let f = t.path().join("intel-rapl:0/energy_uj");
        fs::set_permissions(&f, fs::Permissions::from_mode(0o000)).unwrap();
        // Root can read anything; only assert the error shape when the OS actually denies the read.
        if fs::read_to_string(&f).is_err() {
            let (zones, skipped) = discover_in(t.path());
            assert!(zones.is_empty());
            assert!(skipped[0].contains("CVE-2020-8694"), "{skipped:?}");
        }
        fs::set_permissions(&f, fs::Permissions::from_mode(0o644)).unwrap();
    }
}
