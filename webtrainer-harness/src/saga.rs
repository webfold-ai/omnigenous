//! Saga envelope bridge.
//!
//! A job maps onto the saga wire contract (Tasmanian-Cloud/saga, crates/saga-envelope):
//!
//! * `saga.recipe.rendered_template`: the job as plain data
//! * `saga.destination`: where it runs (a name, an endpoint, a credentials reference)
//! * `saga.phases`: `plan` (estimate and budget guard), `apply` (run the arms), `verify` (compare at matched quality)
//!
//! [`sign_envelope`] reproduces the contract's signature: HMAC-SHA256 over the domain separator followed by the
//! canonical JSON of `{saga, signed_at, version}`. The test below checks it against an envelope produced by an
//! independent (TypeScript) implementation of the same contract, the vector saga keeps as its own regression guard.
//!
//! Limits, stated plainly. The contract's `ProviderKind` has no compute-job variant today, so a worker would
//! reject an envelope built here until one is added in saga: [`PROVIDER_KIND`] is a placeholder. Numbers in the
//! template are written as strings, so the signed form never depends on float formatting.

use crate::hash::{ct_eq, hex, hmac_sha256};
use crate::record::rfc3339_micros;
use crate::spec::Job;
use crate::term::{arr, canonical, i, obj, s, TermExt, T};
use crate::Res;
use std::time::SystemTime;

pub const ENVELOPE_VERSION: &str = "2";
pub const DOMAIN_SEPARATOR: &[u8] = b"tas-cloud:workflow-worker:saga-envelope:v1";
/// Placeholder: not a `ProviderKind` in saga yet.
pub const PROVIDER_KIND: &str = "compute-job";
pub const PHASES: [&str; 3] = ["plan", "apply", "verify"];

pub struct Destination<'a> {
    pub name: &'a str,
    pub endpoint: &'a str,
    pub credentials_ref: &'a str,
}

pub fn job_template(job: &Job) -> T {
    let t = obj()
        .with("name", s(&job.name))
        .with("budget", obj().with("asset", s(job.budget.asset.label())).with("minor", s(job.budget.amount.minor().to_string())))
        .with(
            "quality",
            obj().with("metric", s(&job.quality.metric)).with("tolerance", s(format!("{}", job.quality.tolerance))).with(
                "direction",
                s(match job.quality.direction {
                    crate::spec::Direction::Lower => "lower",
                    crate::spec::Direction::Higher => "higher",
                }),
            ),
        )
        .with(
            "arms",
            arr(job
                .arms
                .iter()
                .map(|a| {
                    obj()
                        .with("name", s(&a.name))
                        .with("kind", s(a.kind.name()))
                        .with("provider", s(a.provider.name()))
                        .with("cloud", s(&a.cloud))
                        .with("command", arr(a.command.iter().map(s).collect()))
                        .with("seeds", arr(a.seeds.iter().map(|x| i(*x)).collect()))
                        .with("profile", s(a.hardware.profile.name()))
                        .with("gpu", a.hardware.gpu.as_deref().map_or(T::Nb, s))
                        .with("gpu_count", i(i64::from(a.hardware.count)))
                        .with("substrate", a.substrate.map_or(T::Nb, |x| s(x.name())))
                })
                .collect()),
        );
    // `budget_usd` stays for a USD budget, as a string with two decimals, so the signed form never depends on float printing.
    if job.budget.asset.code() == "USD" {
        t.with("budget_usd", s(format!("{:.2}", job.budget_units())))
    } else {
        t
    }
}

pub fn to_saga_wire(job: &Job, saga_id: &str, tenant: &str, deployment_ref: &str, dest: &Destination) -> T {
    obj()
        .with("saga_id", s(saga_id))
        .with("tenant", s(tenant))
        .with("deployment_ref", s(deployment_ref))
        .with(
            "recipe",
            obj().with("id", s(format!("ptyk-job/{}", job.name))).with("version", s("1")).with("rendered_template", job_template(job)),
        )
        .with(
            "destination",
            obj().with("name", s(dest.name)).with("endpoint", s(dest.endpoint)).with("credentials_ref", s(dest.credentials_ref)),
        )
        .with("requires", obj())
        .with("provider_kind", s(PROVIDER_KIND))
        .with("intent", s("create"))
        .with("phases", arr(PHASES.iter().map(|p| s(*p)).collect()))
}

fn signing_input(version: &str, saga: &T, signed_at: &str) -> Vec<u8> {
    let body = obj().with("saga", saga.clone()).with("signed_at", s(signed_at)).with("version", s(version));
    let mut v = DOMAIN_SEPARATOR.to_vec();
    v.extend_from_slice(canonical(&body).as_bytes());
    v
}

pub fn sign(key: &[u8], saga: &T, signed_at: &str) -> Res<String> {
    if key.is_empty() {
        return Err("signing key is empty".into());
    }
    Ok(hex(&hmac_sha256(key, &signing_input(ENVELOPE_VERSION, saga, signed_at))))
}

pub fn sign_envelope(key: &[u8], saga: T) -> Res<T> {
    let at = rfc3339_micros(SystemTime::now());
    let sig = sign(key, &saga, &at)?;
    Ok(obj().with("version", s(ENVELOPE_VERSION)).with("saga", saga).with("signed_at", s(at)).with("signature", s(sig)))
}

/// Signature check only: no freshness window, which is the verifier's job in saga. Constant-time compare.
pub fn verify_envelope(key: &[u8], envelope: &T) -> bool {
    let (Some(v), Some(saga), Some(at), Some(sig)) = (
        envelope.get("version").and_then(|x| x.as_str()),
        envelope.get("saga"),
        envelope.get("signed_at").and_then(|x| x.as_str()),
        envelope.get("signature").and_then(|x| x.as_str()),
    ) else {
        return false;
    };
    if key.is_empty() || v != ENVELOPE_VERSION {
        return false;
    }
    ct_eq(hex(&hmac_sha256(key, &signing_input(v, saga, at))).as_bytes(), sig.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::parse_job;
    use crate::term::parse_json;

    /// An envelope produced by a TypeScript implementation of the contract, taken from saga's own test
    /// `typescript_producer_envelope_verifies_against_the_real_rust_verifier`.
    const TS_ENVELOPE: &str = r#"{
      "version": "2",
      "saga": {
        "saga_id": "018f1e2a-0000-7000-8000-000000000001",
        "tenant": "acme-corp",
        "deployment_ref": "deploy-0001",
        "recipe": {
          "id": "postgres",
          "version": "1.4.2",
          "rendered_template": { "image": "postgres:16", "replicas": 1 }
        },
        "destination": {
          "name": "pve1",
          "endpoint": "https://pve1.internal:8006",
          "credentials_ref": "vault://provider/pve1"
        },
        "requires": {},
        "provider_kind": "proxmox-ve",
        "intent": "create",
        "phases": ["plan", "apply", "verify"]
      },
      "signed_at": "2026-05-11T14:23:45.123456Z",
      "signature": "9203e2245f057ef3562ca07c00aa904e3e7bcd18607fa747a3d0d6368fd2597a"
    }"#;
    const KEY: &[u8] = b"test-signing-key0000000000000000";

    #[test]
    fn reproduces_the_signature_from_an_independent_producer() {
        let env = parse_json(TS_ENVELOPE).unwrap();
        assert!(verify_envelope(KEY, &env), "must verify the TypeScript-produced envelope");
        let sig = sign(KEY, env.get("saga").unwrap(), "2026-05-11T14:23:45.123456Z").unwrap();
        assert_eq!(sig, "9203e2245f057ef3562ca07c00aa904e3e7bcd18607fa747a3d0d6368fd2597a");
    }

    #[test]
    fn tampering_and_wrong_keys_fail() {
        let mut env = parse_json(TS_ENVELOPE).unwrap();
        assert!(!verify_envelope(b"another-key", &env));
        assert!(!verify_envelope(b"", &env));
        let mut saga = env.get("saga").unwrap().clone();
        saga = saga.with("tenant", s("evil"));
        env = env.with("saga", saga);
        assert!(!verify_envelope(KEY, &env));
    }

    #[test]
    fn a_job_signs_and_verifies_and_the_template_has_no_floats() {
        let job = parse_job(
            "name: j\nbudget_usd: 15\nquality: {metric: m, direction: lower, tolerance: 0.01}\narms:\n  - name: a\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 1\n    command: [x, --n, 3]\n",
        )
        .unwrap();
        let dest = Destination { name: "d", endpoint: "ssh://h", credentials_ref: "vault://k" };
        let wire = to_saga_wire(&job, "id-1", "tenant", "ref", &dest);
        let json = canonical(&wire);
        assert!(json.contains("\"budget_usd\":\"15.00\""), "{json}");
        assert!(json.contains("\"tolerance\":\"0.01\""), "{json}");
        assert!(json.contains("\"provider_kind\":\"compute-job\""));
        let env = sign_envelope(b"k", wire).unwrap();
        assert!(verify_envelope(b"k", &env));
        // Round trip through text: what is written is what was signed.
        let again = parse_json(&canonical(&env)).unwrap();
        assert!(verify_envelope(b"k", &again));
        assert!(sign(b"", &T::Nb, "x").is_err());
    }
}
