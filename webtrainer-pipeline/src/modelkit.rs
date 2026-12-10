//! The ModelKit contract: model + dataset + code + config as one content-addressed OCI artefact.
//!
//! The shape is KitOps' ModelKit taken as a shape, not as code: one artefact whose manifest lists
//! a layer per ingredient, so a registry can store it as ordinary OCI blobs and a pull
//! reproduces exactly what a run used. Here the registry is freighter (it stores the blobs and
//! serves them by digest) and the identity is the experiment [`Fingerprint`] -- a model version is
//! named by the fingerprint of the run that produced it, never by a semver somebody chose.
//!
//! [`OciLayout`] is the OCI image-layout on disk (`oci-layout`, `index.json`,
//! `blobs/sha256/<hex>`): the same bytes a registry pushes and pulls, so the round-trip here is a
//! real proof of the contract without a registry in the test. `index.json` carries the
//! fingerprint as an annotation, and [`OciLayout::pull_by_fingerprint`] finds the kit by it --
//! the pull by Fingerprint, locally.

use crate::digest::{sha256_hex, short};
use iotadb::experiment::Fingerprint;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The artefact type of a ModelKit manifest.
pub const ARTIFACT_TYPE: &str = "application/vnd.webfold.modelkit.v1+json";
/// The manifest media type.
pub const MANIFEST_MEDIA_TYPE: &str = "application/vnd.oci.image.manifest.v1+json";
/// The index media type.
pub const INDEX_MEDIA_TYPE: &str = "application/vnd.oci.image.index.v1+json";
/// The empty config OCI artifacts use.
pub const EMPTY_CONFIG: &str = "application/vnd.oci.empty.v1+json";
/// The annotation that names the experiment fingerprint.
pub const FINGERPRINT_ANNOTATION: &str = "org.webfold.fingerprint";
/// The annotation that names the kit.
pub const NAME_ANNOTATION: &str = "org.webfold.modelkit.name";
/// The annotation that names a layer's role.
pub const ROLE_ANNOTATION: &str = "org.webfold.modelkit.role";

/// The four roles a kit carries, in manifest order.
pub const ROLES: [&str; 4] = ["weights", "dataset", "code", "config"];

/// Media types, parallel to [`ROLES`].
pub const ROLE_MEDIA_TYPES: [&str; 4] = [
    "application/vnd.webfold.modelkit.weights.v1",
    "application/vnd.webfold.modelkit.dataset.v1",
    "application/vnd.webfold.modelkit.code.v1",
    "application/vnd.webfold.modelkit.config.v1",
];

/// One OCI descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Descriptor {
    /// The blob's media type.
    pub media_type: String,
    /// `sha256:<hex>` (the OCI digest).
    pub digest: String,
    /// The blob's size in bytes.
    pub size: u64,
    /// Free-form annotations (sorted).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
}

impl Descriptor {
    /// A descriptor for a blob.
    #[must_use]
    pub fn new(media_type: impl Into<String>, digest: impl Into<String>, size: u64) -> Self {
        Descriptor { media_type: media_type.into(), digest: digest.into(), size, annotations: BTreeMap::new() }
    }

    /// With one annotation.
    #[must_use]
    pub fn annotate(mut self, key: &str, value: impl Into<String>) -> Self {
        self.annotations.insert(key.to_string(), value.into());
        self
    }
}

/// The OCI manifest of one ModelKit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelKitManifest {
    /// Always 2.
    pub schema_version: u32,
    /// [`MANIFEST_MEDIA_TYPE`].
    pub media_type: String,
    /// [`ARTIFACT_TYPE`].
    pub artifact_type: String,
    /// The empty OCI config.
    pub config: Descriptor,
    /// One layer per ingredient, in [`ROLES`] order.
    pub layers: Vec<Descriptor>,
    /// Kit annotations, including the fingerprint.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
}

impl ModelKitManifest {
    /// The fingerprint this kit is named by.
    #[must_use]
    pub fn fingerprint_key(&self) -> Option<&str> {
        self.annotations.get(FINGERPRINT_ANNOTATION).map(String::as_str)
    }

    /// The layer for a role.
    #[must_use]
    pub fn layer(&self, role: &str) -> Option<&Descriptor> {
        self.layers.iter().find(|l| l.annotations.get(ROLE_ANNOTATION).map(String::as_str) == Some(role))
    }

    /// The manifest's own bytes (canonical JSON: struct field order, sorted annotation maps).
    ///
    /// # Errors
    /// A serialization failure.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }

    /// The manifest's digest.
    ///
    /// # Errors
    /// A serialization failure.
    pub fn digest(&self) -> Result<String, String> {
        Ok(format!("sha256:{}", sha256_hex(&self.to_bytes()?)))
    }
}

/// A kit as it is built: the fingerprint plus the four ingredient descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelKit {
    /// The kit's name.
    pub name: String,
    /// The run identity.
    pub fingerprint: Fingerprint,
    /// The four ingredients, in [`ROLES`] order.
    pub ingredients: [Descriptor; 4],
}

impl ModelKit {
    /// A kit from its ingredients.
    #[must_use]
    pub fn new(name: impl Into<String>, fingerprint: Fingerprint, ingredients: [Descriptor; 4]) -> Self {
        ModelKit { name: name.into(), fingerprint, ingredients }
    }

    /// The OCI manifest.
    #[must_use]
    pub fn manifest(&self) -> ModelKitManifest {
        let mut annotations = BTreeMap::new();
        annotations.insert(FINGERPRINT_ANNOTATION.to_string(), self.fingerprint.key());
        annotations.insert(NAME_ANNOTATION.to_string(), self.name.clone());
        let layers = self
            .ingredients
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let mut d = d.clone();
                d.media_type = ROLE_MEDIA_TYPES[i].to_string();
                d.annotations.insert(ROLE_ANNOTATION.to_string(), ROLES[i].to_string());
                d
            })
            .collect();
        ModelKitManifest {
            schema_version: 2,
            media_type: MANIFEST_MEDIA_TYPE.to_string(),
            artifact_type: ARTIFACT_TYPE.to_string(),
            config: Descriptor::new(EMPTY_CONFIG, format!("sha256:{}", sha256_hex(b"{}")), 2),
            layers,
            annotations,
        }
    }
}

/// The OCI image layout on disk.
#[derive(Clone, Debug)]
pub struct OciLayout {
    root: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Index {
    schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    media_type: Option<String>,
    manifests: Vec<Descriptor>,
}

impl OciLayout {
    /// Open (or create) a layout at `root`.
    ///
    /// # Errors
    /// When the directories cannot be created.
    pub fn open(root: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(root.join("blobs").join("sha256"))?;
        let layout = OciLayout { root: root.to_path_buf() };
        if !layout.root.join("oci-layout").exists() {
            std::fs::write(layout.root.join("oci-layout"), br#"{"imageLayoutVersion":"1.0.0"}"#)?;
        }
        Ok(layout)
    }

    /// The root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn blob_path(&self, digest: &str) -> PathBuf {
        let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
        self.root.join("blobs").join("sha256").join(hex)
    }

    /// Put a blob, returning its OCI digest.
    ///
    /// # Errors
    /// When the blob cannot be written.
    pub fn put_blob(&self, bytes: &[u8]) -> std::io::Result<String> {
        let digest = format!("sha256:{}", sha256_hex(bytes));
        std::fs::write(self.blob_path(&digest), bytes)?;
        Ok(digest)
    }

    /// Read a blob.
    ///
    /// # Errors
    /// When the blob is absent or unreadable.
    pub fn get_blob(&self, digest: &str) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.blob_path(digest))
    }

    fn read_index(&self) -> std::io::Result<Index> {
        let path = self.root.join("index.json");
        if !path.exists() {
            return Ok(Index { schema_version: 2, media_type: Some(INDEX_MEDIA_TYPE.to_string()), manifests: Vec::new() });
        }
        let bytes = std::fs::read(path)?;
        serde_json::from_slice(&bytes).map_err(std::io::Error::other)
    }

    fn write_index(&self, index: &Index) -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(index).map_err(std::io::Error::other)?;
        std::fs::write(self.root.join("index.json"), bytes)
    }

    /// Push a kit: write the manifest blob and add it to the index under its fingerprint.
    ///
    /// # Errors
    /// When the manifest cannot be serialized or the layout cannot be written.
    pub fn push(&self, kit: &ModelKit) -> Result<String, String> {
        let manifest = kit.manifest();
        let bytes = manifest.to_bytes()?;
        let digest = self.put_blob(&bytes).map_err(|e| e.to_string())?;
        let mut index = self.read_index().map_err(|e| e.to_string())?;
        index.schema_version = 2;
        index.media_type = Some(INDEX_MEDIA_TYPE.to_string());
        let descriptor = Descriptor::new(ARTIFACT_TYPE, digest.clone(), bytes.len() as u64)
            .annotate(FINGERPRINT_ANNOTATION, kit.fingerprint.key())
            .annotate(NAME_ANNOTATION, kit.name.clone());
        index.manifests.retain(|d| d.annotations.get(FINGERPRINT_ANNOTATION) != descriptor.annotations.get(FINGERPRINT_ANNOTATION));
        index.manifests.push(descriptor);
        self.write_index(&index).map_err(|e| e.to_string())?;
        Ok(digest)
    }

    /// Pull a kit by its fingerprint annotation -- the registry pull, on the layout.
    ///
    /// # Errors
    /// When no manifest carries that fingerprint, or the manifest cannot be read.
    pub fn pull_by_fingerprint(&self, fingerprint_key: &str) -> Result<ModelKitManifest, String> {
        let index = self.read_index().map_err(|e| e.to_string())?;
        let descriptor = index
            .manifests
            .iter()
            .find(|d| d.annotations.get(FINGERPRINT_ANNOTATION).map(String::as_str) == Some(fingerprint_key))
            .ok_or_else(|| format!("modelkit: no artefact for fingerprint {}", short(fingerprint_key)))?;
        let bytes = self.get_blob(&descriptor.digest).map_err(|e| e.to_string())?;
        serde_json::from_slice(&bytes).map_err(|e| format!("modelkit: bad manifest: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit(tag: &str) -> ModelKit {
        let fp = Fingerprint::new("pipeline:sha256:p", "eval", "img", tag, "sha256:d");
        let d =
            |role: &str| Descriptor::new("application/octet-stream", format!("sha256:{}", sha256_hex(role.as_bytes())), role.len() as u64);
        ModelKit::new("serving-qwen4", fp, [d("weights"), d("dataset"), d("code"), d("config")])
    }

    #[test]
    fn the_manifest_has_one_layer_per_ingredient_and_the_fingerprint() {
        let k = kit("c1");
        let m = k.manifest();
        assert_eq!(m.schema_version, 2);
        assert_eq!(m.artifact_type, ARTIFACT_TYPE);
        assert_eq!(m.layers.len(), 4);
        for role in ROLES {
            assert!(m.layer(role).is_some(), "missing {role}");
        }
        assert_eq!(m.fingerprint_key(), Some(k.fingerprint.key().as_str()));
    }

    #[test]
    fn the_digest_is_content_addressed() {
        let a = kit("c1").manifest();
        let b = kit("c1").manifest();
        let c = kit("c2").manifest();
        assert_eq!(a.digest().unwrap(), b.digest().unwrap());
        assert_ne!(a.digest().unwrap(), c.digest().unwrap());
    }

    #[test]
    fn push_then_pull_by_fingerprint_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let layout = OciLayout::open(dir.path()).unwrap();
        let k = kit("c1");
        let pushed = layout.push(&k).unwrap();
        let pulled = layout.pull_by_fingerprint(&k.fingerprint.key()).unwrap();
        assert_eq!(pulled, k.manifest());
        assert_eq!(pushed, k.manifest().digest().unwrap());

        // A second kit is a second index row, and the first is still found.
        let k2 = kit("c2");
        layout.push(&k2).unwrap();
        assert_eq!(layout.pull_by_fingerprint(&k.fingerprint.key()).unwrap(), k.manifest());
        assert_eq!(layout.pull_by_fingerprint(&k2.fingerprint.key()).unwrap(), k2.manifest());
    }

    #[test]
    fn an_unknown_fingerprint_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let layout = OciLayout::open(dir.path()).unwrap();
        assert!(layout.pull_by_fingerprint("nope").unwrap_err().contains("no artefact"));
    }

    #[test]
    fn pushing_the_same_fingerprint_again_updates_one_row() {
        let dir = tempfile::tempdir().unwrap();
        let layout = OciLayout::open(dir.path()).unwrap();
        let k = kit("c1");
        layout.push(&k).unwrap();
        layout.push(&k).unwrap();
        let index = layout.read_index().unwrap();
        assert_eq!(index.manifests.len(), 1);
    }
}
