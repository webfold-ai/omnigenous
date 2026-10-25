//! Lease-scoped tenant front end (docs/research/zeus.md section 6.4), as types and tests.
//!
//! The problem: zeusd's auth scopes are per API group, not per device or lease, so a token that may read GPU energy may
//! read every GPU's. Tenants must get only the energy of the devices their lease covers. The rules implemented here:
//!
//! 1. The lease table is the only authority. The gateway resolves `lease_id -> devices` and ignores any device list in
//!    the request (the request's list is only noted in the audit entry). Claims that name a device outside the lease
//!    are refused.
//! 2. Claims are `{tenant_id, lease_id, device_ids, nbf, exp, scope}`; tenant must match the lease owner; the clock must
//!    be inside `[nbf, exp)`. Verifying the token signature is out of scope here (no crypto dependency): the gateway
//!    takes claims that a front end already authenticated.
//! 3. Responses are cumulative energy since lease start, quantised (default 1 J, 1 s), for the lease's devices summed:
//!    never instantaneous watts, never per-device values of other devices, never a node total.
//! 4. No tenant read of a RAPL package or DRAM zone unless the operator explicitly says the package is exclusive to the
//!    lease (PLATYPUS-class attacks use RAPL as a side channel; CVE-2020-8694 is why the files are 0400), and no read of
//!    a shared GPU (MIG, MPS, time slicing: NVML cannot attribute those).
//! 5. Reads are rate limited per lease, and every read, allowed or denied, is appended to a hash-chained audit trail.
//!
//! Not implemented: the privileged daemon, its socket, JWT parsing. Those are deployment, not logic.

use crate::clock::Clock;
use crate::device::{DeviceInfo, DeviceKind, Sharing};
use crate::error::{MResult, MeterError};
use crate::window::CumulativeRead;
use cost_estimate::sha256_hex;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimScope {
    /// Read lease-scoped cumulative energy. The only tenant scope.
    EnergyRead,
    /// Anything else a front end might mint; never accepted here.
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    pub tenant_id: String,
    pub lease_id: String,
    pub device_ids: Vec<String>,
    pub nbf_unix_s: u64,
    pub exp_unix_s: u64,
    pub scope: ClaimScope,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseRecord {
    pub lease_id: String,
    pub tenant_id: String,
    pub device_ids: Vec<String>,
}

/// The scheduler's lease table.
pub trait LeaseTable {
    fn resolve(&self, lease_id: &str) -> Option<LeaseRecord>;
}

#[derive(Default)]
pub struct InMemoryLeases(pub BTreeMap<String, LeaseRecord>);

impl LeaseTable for InMemoryLeases {
    fn resolve(&self, lease_id: &str) -> Option<LeaseRecord> {
        self.0.get(lease_id).cloned()
    }
}

/// What the tenant asked for. `requested_device_ids` is ignored on purpose.
#[derive(Clone, Debug, Default)]
pub struct TenantRequest {
    pub requested_device_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenantEnergy {
    pub lease_id: String,
    /// Energy since lease start, floored to a multiple of the joule quantum.
    pub joules: u64,
    /// Floored to a multiple of the time quantum.
    pub as_of_unix_s: u64,
    pub devices_covered: usize,
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub joule_quantum: u64,
    pub time_quantum_s: u64,
    pub min_read_interval_s: f64,
    /// Lease ids whose RAPL package the operator has declared exclusive. Empty = no RAPL for tenants.
    pub exclusive_rapl_leases: BTreeSet<String>,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { joule_quantum: 1, time_quantum_s: 1, min_read_interval_s: 1.0, exclusive_rapl_leases: BTreeSet::new() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditEntry {
    pub unix_s: u64,
    pub tenant_id: String,
    pub lease_id: String,
    pub outcome: String,
    pub prev_hash: String,
    pub hash: String,
}

/// An in-memory hash chain: each entry commits to the one before it.
#[derive(Default)]
pub struct AuditTrail {
    entries: Vec<AuditEntry>,
}

impl AuditTrail {
    fn line(unix_s: u64, tenant: &str, lease: &str, outcome: &str, prev: &str) -> String {
        format!("{prev}|{unix_s}|{tenant}|{lease}|{outcome}")
    }

    pub fn append(&mut self, unix_s: u64, tenant: &str, lease: &str, outcome: &str) {
        let prev = self.entries.last().map(|e| e.hash.clone()).unwrap_or_else(|| "0".repeat(64));
        let hash = sha256_hex(Self::line(unix_s, tenant, lease, outcome, &prev).as_bytes());
        self.entries.push(AuditEntry {
            unix_s,
            tenant_id: tenant.into(),
            lease_id: lease.into(),
            outcome: outcome.into(),
            prev_hash: prev,
            hash,
        });
    }

    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Recompute the chain; false if any entry was altered, reordered or removed from the middle.
    pub fn verify(&self) -> bool {
        let mut prev = "0".repeat(64);
        for e in &self.entries {
            if e.prev_hash != prev || e.hash != sha256_hex(Self::line(e.unix_s, &e.tenant_id, &e.lease_id, &e.outcome, &prev).as_bytes()) {
                return false;
            }
            prev = e.hash.clone();
        }
        true
    }
}

struct Baseline {
    per_device: BTreeMap<String, (u128, u64)>,
    last_read_mono_ns: Option<u64>,
}

pub struct TenantGateway {
    policy: Policy,
    clock: Arc<dyn Clock>,
    baselines: BTreeMap<String, Baseline>,
    pub audit: AuditTrail,
}

fn denied(m: &str) -> MeterError {
    MeterError::Denied(m.to_string())
}

impl TenantGateway {
    pub fn new(policy: Policy, clock: Arc<dyn Clock>) -> TenantGateway {
        TenantGateway { policy, clock, baselines: BTreeMap::new(), audit: AuditTrail::default() }
    }

    fn check_devices(&self, lease: &LeaseRecord, infos: &[DeviceInfo]) -> MResult<()> {
        if lease.device_ids.is_empty() {
            return Err(denied("lease covers no devices"));
        }
        for id in &lease.device_ids {
            let info = infos.iter().find(|i| &i.id == id).ok_or_else(|| denied("a leased device is not metered on this node"))?;
            let rapl = matches!(info.kind, DeviceKind::CpuPackage | DeviceKind::Dram);
            if rapl && !self.policy.exclusive_rapl_leases.contains(&lease.lease_id) {
                return Err(denied("CPU package energy is not available to tenants unless the package is exclusive to the lease"));
            }
            if info.sharing != Sharing::Exclusive && !(rapl && self.policy.exclusive_rapl_leases.contains(&lease.lease_id)) {
                return Err(denied("energy of a shared device cannot be attributed to one tenant"));
            }
        }
        Ok(())
    }

    /// Record the baseline for a lease at its start: cumulative counter values of its devices, taken by the daemon.
    pub fn start_lease(&mut self, lease: &LeaseRecord, infos: &[DeviceInfo], cum: &[CumulativeRead]) -> MResult<()> {
        self.check_devices(lease, infos)?;
        let mut per_device = BTreeMap::new();
        for id in &lease.device_ids {
            let r = cum.iter().find(|c| &c.id == id).and_then(|c| c.cumulative_uj.map(|u| (u, c.generation)));
            per_device.insert(id.clone(), r.ok_or_else(|| MeterError::Insufficient(format!("no counter reading for leased device {id}")))?);
        }
        self.baselines.insert(lease.lease_id.clone(), Baseline { per_device, last_read_mono_ns: None });
        Ok(())
    }

    pub fn end_lease(&mut self, lease_id: &str) {
        self.baselines.remove(lease_id);
    }

    /// Serve one tenant read. Always audited, allowed or not.
    pub fn read(
        &mut self,
        table: &dyn LeaseTable,
        claims: &Claims,
        req: &TenantRequest,
        infos: &[DeviceInfo],
        cum: &[CumulativeRead],
    ) -> MResult<TenantEnergy> {
        let now_s = self.clock.unix_ns() / 1_000_000_000;
        let res = self.serve(table, claims, infos, cum);
        let ignored = if req.requested_device_ids.is_empty() {
            String::new()
        } else {
            format!(" (ignored {} requested device id(s))", req.requested_device_ids.len())
        };
        let outcome = match &res {
            Ok(_) => format!("allowed{ignored}"),
            Err(e) => format!("{e}{ignored}"),
        };
        self.audit.append(now_s, &claims.tenant_id, &claims.lease_id, &outcome);
        res
    }

    fn serve(&mut self, table: &dyn LeaseTable, claims: &Claims, infos: &[DeviceInfo], cum: &[CumulativeRead]) -> MResult<TenantEnergy> {
        let now_s = self.clock.unix_ns() / 1_000_000_000;
        if claims.scope != ClaimScope::EnergyRead {
            return Err(denied("scope does not allow energy reads"));
        }
        if now_s < claims.nbf_unix_s {
            return Err(denied("token not yet valid"));
        }
        if now_s >= claims.exp_unix_s {
            return Err(denied("token expired"));
        }
        // Same message for "no such lease" and "someone else's lease": a tenant learns nothing about other leases.
        let lease = table.resolve(&claims.lease_id).filter(|l| l.tenant_id == claims.tenant_id).ok_or_else(|| denied("unknown lease"))?;
        if claims.device_ids.iter().any(|d| !lease.device_ids.contains(d)) {
            return Err(denied("claims name a device outside the lease"));
        }
        self.check_devices(&lease, infos)?;
        let mono = self.clock.mono_ns();
        let min_ns = (self.policy.min_read_interval_s * 1e9) as u64;
        let base = self.baselines.get_mut(&lease.lease_id).ok_or_else(|| denied("lease has not started"))?;
        if base.last_read_mono_ns.is_some_and(|t| mono.saturating_sub(t) < min_ns) {
            return Err(denied("rate limited"));
        }
        let mut total_uj: u128 = 0;
        for id in &lease.device_ids {
            let (b_uj, b_gen) = base.per_device[id];
            let now = cum
                .iter()
                .find(|c| &c.id == id)
                .and_then(|c| c.cumulative_uj.map(|u| (u, c.generation)))
                .ok_or_else(|| MeterError::Insufficient("a leased device could not be read".into()))?;
            if now.1 != b_gen {
                return Err(MeterError::Insufficient("a counter was reset during the lease; energy since lease start is unknown".into()));
            }
            total_uj += now.0.saturating_sub(b_uj);
        }
        base.last_read_mono_ns = Some(mono);
        let joules = (total_uj / 1_000_000) as u64;
        let q = self.policy.joule_quantum.max(1);
        let tq = self.policy.time_quantum_s.max(1);
        Ok(TenantEnergy {
            lease_id: lease.lease_id,
            joules: joules / q * q,
            as_of_unix_s: now_s / tq * tq,
            devices_covered: lease.device_ids.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::FakeClock;
    use crate::device::Scope;

    fn info(id: &str, kind: DeviceKind, sharing: Sharing) -> DeviceInfo {
        let mut i = DeviceInfo::simple(id, kind, if kind == DeviceKind::Gpu { Scope::Gpu } else { Scope::Package });
        i.sharing = sharing;
        i
    }

    fn cum(id: &str, uj: u128, generation: u64) -> CumulativeRead {
        CumulativeRead { id: id.into(), cumulative_uj: Some(uj), generation, error: None }
    }

    fn claims(tenant: &str, lease: &str) -> Claims {
        Claims {
            tenant_id: tenant.into(),
            lease_id: lease.into(),
            device_ids: vec![],
            nbf_unix_s: 0,
            exp_unix_s: 10_000,
            scope: ClaimScope::EnergyRead,
        }
    }

    struct Rig {
        clock: FakeClock,
        gw: TenantGateway,
        table: InMemoryLeases,
        infos: Vec<DeviceInfo>,
    }

    fn rig() -> Rig {
        let clock = FakeClock::new(1_000 * 1_000_000_000);
        let mut table = InMemoryLeases::default();
        table.0.insert(
            "L1".into(),
            LeaseRecord { lease_id: "L1".into(), tenant_id: "alice".into(), device_ids: vec!["gpu0".into(), "gpu1".into()] },
        );
        table.0.insert("L2".into(), LeaseRecord { lease_id: "L2".into(), tenant_id: "bob".into(), device_ids: vec!["gpu2".into()] });
        let infos = vec![
            info("gpu0", DeviceKind::Gpu, Sharing::Exclusive),
            info("gpu1", DeviceKind::Gpu, Sharing::Exclusive),
            info("gpu2", DeviceKind::Gpu, Sharing::Exclusive),
            info("gpu3", DeviceKind::Gpu, Sharing::Mig),
            info("rapl:0", DeviceKind::CpuPackage, Sharing::TimeSliced),
        ];
        let mut gw = TenantGateway::new(Policy::default(), Arc::new(clock.clone()));
        let base = [cum("gpu0", 5_000_000, 0), cum("gpu1", 7_000_000, 0), cum("gpu2", 1_000_000, 0)];
        gw.start_lease(&table.0["L1"], &infos, &base).unwrap();
        gw.start_lease(&table.0["L2"], &infos, &base).unwrap();
        Rig { clock, gw, table, infos }
    }

    fn read(r: &mut Rig, c: &Claims, now: &[CumulativeRead]) -> MResult<TenantEnergy> {
        r.gw.read(&r.table, c, &TenantRequest::default(), &r.infos, now)
    }

    #[test]
    fn tenant_gets_cumulative_energy_of_its_own_devices_only_quantised() {
        let mut r = rig();
        r.clock.advance_s(5.4);
        // alice: gpu0 +10.9 J, gpu1 +4.2 J = 15.1 J -> floors to 15 J. bob's gpu2 moved a lot; must not show.
        let now = [cum("gpu0", 15_900_000, 0), cum("gpu1", 11_200_000, 0), cum("gpu2", 999_000_000, 0)];
        let e = read(&mut r, &claims("alice", "L1"), &now).unwrap();
        assert_eq!((e.joules, e.devices_covered, e.as_of_unix_s), (15, 2, 1005));
        let e2 = read(&mut r, &claims("bob", "L2"), &now).unwrap();
        assert_eq!(e2.joules, 998);
    }

    #[test]
    fn requested_device_ids_are_ignored_but_audited() {
        let mut r = rig();
        r.clock.advance_s(2.0);
        let now = [cum("gpu0", 6_000_000, 0), cum("gpu1", 8_000_000, 0), cum("gpu2", 50_000_000, 0)];
        let req = TenantRequest { requested_device_ids: vec!["gpu2".into()] };
        let e = r.gw.read(&r.table, &claims("alice", "L1"), &req, &r.infos, &now).unwrap();
        assert_eq!(e.joules, 2);
        assert!(r.gw.audit.entries().last().unwrap().outcome.contains("ignored 1 requested"));
    }

    #[test]
    fn claims_naming_a_device_outside_the_lease_are_refused() {
        let mut r = rig();
        let mut c = claims("alice", "L1");
        c.device_ids = vec!["gpu0".into(), "gpu2".into()];
        r.clock.advance_s(2.0);
        assert!(matches!(read(&mut r, &c, &[]), Err(MeterError::Denied(m)) if m.contains("outside the lease")));
    }

    #[test]
    fn another_tenants_lease_looks_exactly_like_a_missing_one() {
        let mut r = rig();
        r.clock.advance_s(2.0);
        let a = read(&mut r, &claims("alice", "L2"), &[]).unwrap_err();
        let b = read(&mut r, &claims("alice", "nope"), &[]).unwrap_err();
        assert_eq!(a, b);
    }

    #[test]
    fn token_window_and_scope_are_enforced() {
        let mut r = rig();
        r.clock.advance_s(2.0);
        let mut c = claims("alice", "L1");
        c.nbf_unix_s = 2_000;
        assert!(matches!(read(&mut r, &c, &[]), Err(MeterError::Denied(m)) if m.contains("not yet valid")));
        let mut c = claims("alice", "L1");
        c.exp_unix_s = 1_001;
        assert!(matches!(read(&mut r, &c, &[]), Err(MeterError::Denied(m)) if m.contains("expired")));
        let mut c = claims("alice", "L1");
        c.scope = ClaimScope::Other;
        assert!(matches!(read(&mut r, &c, &[]), Err(MeterError::Denied(m)) if m.contains("scope")));
    }

    #[test]
    fn reads_are_rate_limited_per_lease() {
        let mut r = rig();
        let now = [cum("gpu0", 5_000_000, 0), cum("gpu1", 7_000_000, 0), cum("gpu2", 1_000_000, 0)];
        r.clock.advance_s(2.0);
        read(&mut r, &claims("alice", "L1"), &now).unwrap();
        r.clock.advance_s(0.5);
        assert!(matches!(read(&mut r, &claims("alice", "L1"), &now), Err(MeterError::Denied(m)) if m == "rate limited"));
        // bob is unaffected by alice's reads.
        read(&mut r, &claims("bob", "L2"), &now).unwrap();
        r.clock.advance_s(0.6);
        read(&mut r, &claims("alice", "L1"), &now).unwrap();
    }

    #[test]
    fn rapl_and_shared_gpus_are_refused_for_tenants() {
        let mut r = rig();
        let rapl = LeaseRecord { lease_id: "L3".into(), tenant_id: "carol".into(), device_ids: vec!["rapl:0".into()] };
        assert!(matches!(r.gw.start_lease(&rapl, &r.infos, &[cum("rapl:0", 1, 0)]), Err(MeterError::Denied(m)) if m.contains("package")));
        let mig = LeaseRecord { lease_id: "L4".into(), tenant_id: "carol".into(), device_ids: vec!["gpu3".into()] };
        assert!(matches!(r.gw.start_lease(&mig, &r.infos, &[cum("gpu3", 1, 0)]), Err(MeterError::Denied(m)) if m.contains("shared")));
        // The operator can declare a package exclusive to one lease.
        let mut p = Policy::default();
        p.exclusive_rapl_leases.insert("L3".into());
        let mut gw = TenantGateway::new(p, Arc::new(r.clock.clone()));
        gw.start_lease(&rapl, &r.infos, &[cum("rapl:0", 1, 0)]).unwrap();
    }

    #[test]
    fn counter_reset_during_a_lease_is_not_reported_as_energy() {
        let mut r = rig();
        r.clock.advance_s(2.0);
        let now = [cum("gpu0", 100, 1), cum("gpu1", 8_000_000, 0), cum("gpu2", 1, 0)];
        assert!(matches!(read(&mut r, &claims("alice", "L1"), &now), Err(MeterError::Insufficient(_))));
    }

    #[test]
    fn unstarted_lease_and_unreadable_device() {
        let mut r = rig();
        r.table.0.insert("L9".into(), LeaseRecord { lease_id: "L9".into(), tenant_id: "dan".into(), device_ids: vec!["gpu0".into()] });
        r.clock.advance_s(2.0);
        assert!(matches!(read(&mut r, &claims("dan", "L9"), &[]), Err(MeterError::Denied(m)) if m.contains("not started")));
        assert!(matches!(read(&mut r, &claims("alice", "L1"), &[]), Err(MeterError::Insufficient(_))));
    }

    #[test]
    fn every_read_is_audited_in_a_verifiable_chain() {
        let mut r = rig();
        r.clock.advance_s(2.0);
        let now = [cum("gpu0", 5_000_000, 0), cum("gpu1", 7_000_000, 0), cum("gpu2", 1_000_000, 0)];
        read(&mut r, &claims("alice", "L1"), &now).unwrap();
        let _ = read(&mut r, &claims("mallory", "L1"), &now);
        assert_eq!(r.gw.audit.entries().len(), 2);
        assert_eq!(r.gw.audit.entries()[1].outcome, "denied: unknown lease");
        assert!(r.gw.audit.verify());
        // Tamper with the first entry: the chain no longer verifies.
        let mut forged = AuditTrail { entries: r.gw.audit.entries().to_vec() };
        forged.entries[0].outcome = "nothing to see".into();
        assert!(!forged.verify());
        // Drop the first entry: also detected.
        let mut cut = AuditTrail { entries: r.gw.audit.entries().to_vec() };
        cut.entries.remove(0);
        assert!(!cut.verify());
    }

    #[test]
    fn joule_quantum_floors_to_the_quantum() {
        let clock = FakeClock::new(1_000 * 1_000_000_000);
        let mut table = InMemoryLeases::default();
        table.0.insert("L1".into(), LeaseRecord { lease_id: "L1".into(), tenant_id: "a".into(), device_ids: vec!["gpu0".into()] });
        let infos = vec![info("gpu0", DeviceKind::Gpu, Sharing::Exclusive)];
        let mut gw = TenantGateway::new(Policy { joule_quantum: 10, time_quantum_s: 60, ..Policy::default() }, Arc::new(clock.clone()));
        gw.start_lease(&table.0["L1"], &infos, &[cum("gpu0", 0, 0)]).unwrap();
        clock.advance_s(5.0);
        let e = gw.read(&table, &claims("a", "L1"), &TenantRequest::default(), &infos, &[cum("gpu0", 99_999_999, 0)]).unwrap();
        assert_eq!((e.joules, e.as_of_unix_s), (90, 960));
    }
}
