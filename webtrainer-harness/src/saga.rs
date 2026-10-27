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
//! Limits, stated plainly. The contract's `ProviderKind` (hosting-core `provider.rs`) is `#[serde(rename_all = "kebab-case")]`
//! with a final `Other(String)` variant, so a kind that is not one of the seven named ones is the object
//! `{"other":"compute-job"}` on the wire, never the bare string `"compute-job"` (which fails to deserialise: unknown
//! variant). [`provider_kind_wire`] emits that object. It deserialises today, but a worker still rejects it
//! (`UnmappedProviderKind`): `workflow-worker`'s `parse_provider_kind` cannot produce `Other(_)`, so a runner binary cannot be
//! registered for it until saga adds a `ComputeJob` variant (which would be the bare string `"compute-job"`) or the worker maps
//! `Other`. The optional `customer_id`, `service_plan_id`, `provider_account_id` and `authz` fields are carried when the caller
//! has them ([`Identity`]) and omitted otherwise, exactly as the contract does (`skip_serializing_if = "Option::is_none"`); the
//! worker records `Uuid::nil()` for an absent id. They are never invented here: `authz` is the decision deploy-api's gate
//! wrote, and the worker rechecks it before it runs the saga. Numbers in the template are written as strings, so the signed
//! form never depends on float formatting.

use crate::hash::{ct_eq, hex, hmac_sha256};
use crate::record::rfc3339_micros;
use crate::spec::Job;
use crate::term::{arr, canonical, i, obj, s, TermExt, T};
use crate::Res;
use std::time::SystemTime;

pub const ENVELOPE_VERSION: &str = "2";
pub const DOMAIN_SEPARATOR: &[u8] = b"tas-cloud:workflow-worker:saga-envelope:v1";
/// The label of the compute-job kind. Not one of saga's named `ProviderKind` variants, so on the wire it is
/// `{"other":"compute-job"}` (see [`provider_kind_wire`]).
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

/// `ProviderKind::Other("compute-job")` as serde writes it: `{"other":"compute-job"}`.
pub fn provider_kind_wire() -> T {
    obj().with("other", s(PROVIDER_KIND))
}

/// The authorisation decision that admitted the saga (hosting-core `AuthzContext`): copied from deploy-api's gate, not made up.
pub struct Authz {
    pub decision_id: String,
    /// Decision obligations, free-form objects (one of them carries `authz_revision`, which the worker rechecks).
    pub obligations: Vec<T>,
}

/// The optional envelope fields. Every `None` is left out of the wire form, as the contract does.
#[derive(Default)]
pub struct Identity<'a> {
    pub customer_id: Option<&'a str>,
    pub service_plan_id: Option<&'a str>,
    pub provider_account_id: Option<&'a str>,
    pub authz: Option<Authz>,
}

/// A UUID in the one form the contract re-serialises (lowercase, hyphenated). The signature is checked against the
/// worker's re-serialised struct, so an uppercase or braced spelling would sign fine here and fail there.
fn uuid(v: &str, what: &str) -> Res<String> {
    let ok =
        v.len() == 36 && v.bytes().enumerate().all(|(n, c)| if [8, 13, 18, 23].contains(&n) { c == b'-' } else { c.is_ascii_hexdigit() });
    if ok {
        Ok(v.to_ascii_lowercase())
    } else {
        Err(format!("{what}: expected a UUID like 018f1e2a-0000-7000-8000-000000000001, got {v:?}"))
    }
}

/// [`to_saga_wire`] plus the optional identity and authz fields.
pub fn to_saga_wire_with(job: &Job, saga_id: &str, tenant: &str, deployment_ref: &str, dest: &Destination, who: &Identity) -> Res<T> {
    let mut w = to_saga_wire(job, saga_id, tenant, deployment_ref, dest);
    for (key, v) in
        [("customer_id", who.customer_id), ("service_plan_id", who.service_plan_id), ("provider_account_id", who.provider_account_id)]
    {
        if let Some(v) = v {
            w = w.with(key, s(uuid(v, key)?));
        }
    }
    if let Some(a) = &who.authz {
        if a.decision_id.is_empty() {
            return Err("authz.decision_id: must not be empty".into());
        }
        w = w.with("authz", obj().with("decision_id", s(&a.decision_id)).with("obligations", arr(a.obligations.clone())));
    }
    Ok(w)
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
        .with("provider_kind", provider_kind_wire())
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
        assert!(json.contains("\"provider_kind\":{\"other\":\"compute-job\"}"), "{json}");
        // The optional fields are left out, not written as null: the worker re-serialises the struct before it checks the signature.
        assert!(!json.contains("customer_id") && !json.contains("authz"), "{json}");
        let env = sign_envelope(b"k", wire).unwrap();
        assert!(verify_envelope(b"k", &env));
        // Round trip through text: what is written is what was signed.
        let again = parse_json(&canonical(&env)).unwrap();
        assert!(verify_envelope(b"k", &again));
        assert!(sign(b"", &T::Nb, "x").is_err());
    }

    fn tiny_job() -> Job {
        parse_job("name: j\nbudget_usd: 15\nquality: {metric: m, direction: lower, tolerance: 0.01}\narms:\n  - name: a\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 1\n    command: [x]\n").unwrap()
    }

    const DEST: Destination = Destination { name: "d", endpoint: "ssh://h", credentials_ref: "vault://k" };
    const CUSTOMER: &str = "018f1e2a-0000-7000-8000-0000000000c1";

    #[test]
    fn provider_kind_is_the_other_object_serde_writes_for_an_unnamed_kind() {
        let wire = to_saga_wire(&tiny_job(), "i", "t", "r", &DEST);
        let kind = wire.get("provider_kind").unwrap();
        assert_eq!(canonical(kind), r#"{"other":"compute-job"}"#);
        assert!(kind.as_str().is_none(), "a bare string would fail ProviderKind deserialisation (unknown variant)");
    }

    #[test]
    fn identity_and_authz_are_carried_when_given_signed_and_left_out_when_not() {
        let none = to_saga_wire_with(&tiny_job(), "i", "t", "r", &DEST, &Identity::default()).unwrap();
        assert_eq!(canonical(&none), canonical(&to_saga_wire(&tiny_job(), "i", "t", "r", &DEST)));
        let who = Identity {
            customer_id: Some("018F1E2A-0000-7000-8000-0000000000C1"),
            service_plan_id: Some("018f1e2a-0000-7000-8000-0000000000c2"),
            provider_account_id: Some("018f1e2a-0000-7000-8000-0000000000c3"),
            authz: Some(Authz {
                decision_id: "dec-1".into(),
                obligations: vec![obj().with("authz_revision", i(7)).with("actor", s("alice"))],
            }),
        };
        let wire = to_saga_wire_with(&tiny_job(), "i", "t", "r", &DEST, &who).unwrap();
        let json = canonical(&wire);
        assert!(json.contains(&format!("\"customer_id\":\"{CUSTOMER}\"")), "uppercase input is written lowercase: {json}");
        assert!(json.contains("\"service_plan_id\":\"018f1e2a-0000-7000-8000-0000000000c2\""), "{json}");
        assert!(json.contains("\"provider_account_id\":\"018f1e2a-0000-7000-8000-0000000000c3\""), "{json}");
        assert!(json.contains(r#""authz":{"decision_id":"dec-1","obligations":[{"actor":"alice","authz_revision":7}]}"#), "{json}");
        let env = sign_envelope(b"k", wire).unwrap();
        assert!(verify_envelope(b"k", &env));
        let inner = env.get("saga").unwrap().clone();
        let tampered = env.with("saga", inner.with("customer_id", s("018f1e2a-0000-7000-8000-0000000000ff")));
        assert!(!verify_envelope(b"k", &tampered), "the new fields are covered by the signature");
    }

    #[test]
    fn a_malformed_uuid_or_an_empty_decision_id_is_refused_before_signing() {
        for bad in [
            "",
            "not-a-uuid",
            "018f1e2a00007000800000000000c1",
            "{018f1e2a-0000-7000-8000-0000000000c1}",
            "018f1e2a-0000-7000-8000-0000000000cz",
        ] {
            let who = Identity { customer_id: Some(bad), ..Identity::default() };
            let e = to_saga_wire_with(&tiny_job(), "i", "t", "r", &DEST, &who).unwrap_err();
            assert!(e.contains("customer_id") && e.contains("UUID"), "{bad:?}: {e}");
        }
        let who = Identity { authz: Some(Authz { decision_id: String::new(), obligations: vec![] }), ..Identity::default() };
        assert!(to_saga_wire_with(&tiny_job(), "i", "t", "r", &DEST, &who).unwrap_err().contains("decision_id"));
    }
}
