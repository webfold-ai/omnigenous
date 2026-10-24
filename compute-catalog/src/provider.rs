//! A provider set of our own, in the style of tcofold's `rent::Provider` (an enum with a `label()`), because that enum is
//! about renting the platform's own services and is not ours to edit. `Generic` carries any other name, so a new provider
//! is a price-book entry, not a code change.
//!
//! Also the subprocessor status residency needs. The platform's residency rule is deny-by-default with an `au-*` region
//! allow-list and no GPU-cloud entries yet, so Modal, RunPod, Verda and Lambda are `NotYetApproved` here until the
//! platform says otherwise. Nothing in this crate decides residency; the status is data a request can filter on.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provider {
    Modal,
    RunPod,
    Verda,
    Lambda,
    DigitalOcean,
    BinaryLane,
    /// Your own Proxmox hardware, whatever the cluster is called.
    Proxmox,
    Local,
    Generic(String),
}

impl Provider {
    pub fn from_name(name: &str) -> Provider {
        match name {
            "modal" => Provider::Modal,
            "runpod" | "runpod-community" => Provider::RunPod,
            "verda" => Provider::Verda,
            "lambda" => Provider::Lambda,
            "digitalocean" => Provider::DigitalOcean,
            "binarylane" => Provider::BinaryLane,
            "local" => Provider::Local,
            n if n.starts_with("proxmox") => Provider::Proxmox,
            other => Provider::Generic(other.to_string()),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Provider::Modal => "Modal".into(),
            Provider::RunPod => "RunPod".into(),
            Provider::Verda => "Verda".into(),
            Provider::Lambda => "Lambda".into(),
            Provider::DigitalOcean => "DigitalOcean".into(),
            Provider::BinaryLane => "BinaryLane".into(),
            Provider::Proxmox => "Proxmox (owned)".into(),
            Provider::Local => "local".into(),
            Provider::Generic(n) => n.clone(),
        }
    }

    pub fn is_gpu_cloud(&self) -> bool {
        matches!(self, Provider::Modal | Provider::RunPod | Provider::Verda | Provider::Lambda)
    }

    /// The status a row starts with when its entry does not say. Deny by default: a GPU cloud is not yet approved, an
    /// unknown provider is unknown, only your own hardware is self-operated.
    pub fn default_subprocessor(&self) -> Subprocessor {
        match self {
            Provider::Proxmox | Provider::Local => Subprocessor::SelfOperated,
            p if p.is_gpu_cloud() => Subprocessor::NotYetApproved,
            _ => Subprocessor::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subprocessor {
    SelfOperated,
    Approved,
    NotYetApproved,
    Unknown,
}

impl Subprocessor {
    pub fn label(self) -> &'static str {
        match self {
            Subprocessor::SelfOperated => "self-operated",
            Subprocessor::Approved => "approved",
            Subprocessor::NotYetApproved => "not-yet-approved",
            Subprocessor::Unknown => "unknown",
        }
    }

    pub fn parse(x: &str) -> Result<Subprocessor, String> {
        [Subprocessor::SelfOperated, Subprocessor::Approved, Subprocessor::NotYetApproved, Subprocessor::Unknown]
            .into_iter()
            .find(|s| s.label() == x)
            .ok_or_else(|| format!("subprocessor '{x}' is not one of self-operated, approved, not-yet-approved, unknown"))
    }

    /// May data be placed here when residency is required?
    pub fn may_hold_data(self) -> bool {
        matches!(self, Subprocessor::SelfOperated | Subprocessor::Approved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_clouds_are_not_yet_approved_and_unknowns_are_denied() {
        for n in ["modal", "runpod", "verda", "lambda"] {
            assert_eq!(Provider::from_name(n).default_subprocessor(), Subprocessor::NotYetApproved, "{n}");
        }
        assert_eq!(Provider::from_name("proxmox-tas").default_subprocessor(), Subprocessor::SelfOperated);
        assert_eq!(Provider::from_name("matildha"), Provider::Generic("matildha".into()));
        assert_eq!(Provider::from_name("matildha").default_subprocessor(), Subprocessor::Unknown);
        assert!(!Subprocessor::Unknown.may_hold_data() && !Subprocessor::NotYetApproved.may_hold_data());
        assert!(Subprocessor::Approved.may_hold_data() && Subprocessor::SelfOperated.may_hold_data());
        assert_eq!(Provider::from_name("modal").label(), "Modal");
        assert_eq!(Subprocessor::parse("approved").unwrap(), Subprocessor::Approved);
        assert!(Subprocessor::parse("fine").is_err());
    }
}
