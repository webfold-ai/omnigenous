# The image-conditioned decision path

**Status:** the first two steps are built and measured (the fold-native image lift, and the
image-conditioned read); the rest is specification. **No image-understanding claim is made here,
and no accuracy figure is published.**

It answers one question: if a request carries a photo, what does each part of the stack already
have, what is missing, and in what order the missing pieces get built — without inventing an
architecture and without claiming a capability that has not been measured.

The reference contract is [`mohit67890/imajev`](https://github.com/mohit67890/imajev) at commit
`318e8dad55c12a1c6faddbec5f30489d2ee529ff` (Apache-2.0). Its value to us is the **contract**:
up to two photos, an application record, typed questions, a probability per allowed option, and
an explicit "cannot tell". Its weights are not our path (see §6).

## 1. The contract, as the reference implements it

| element | the reference | where |
|---|---|---|
| question types | `choice` (2–255 options), `boolean`, `ordinal` (2–10 levels) | `src/vision_decision/contracts.py` |
| the abstain channel | every answer carries an `unknown` option; `status: answered\|abstained`, `reason: insufficient_evidence` | `src/vision_decision/contracts.py` |
| probabilities | one distribution per question, sums to 1, calibrated or explicitly uncalibrated with a `calibration_version` | `src/vision_decision/contracts.py`, `src/vision_decision/calibration.py` |
| request bounds | ≤8 questions, state ≤128 KB, nesting ≤8, ≤4096 tokens (refused, never truncated) | `src/vision_decision/contracts.py`, `docs/technical-specification.md` |
| images | 0–2, ≤400 000 pixels, JPEG/PNG/WebP only, EXIF-transposed to RGB, ≤20 MiB, ≤20 M pixels | `docs/technical-specification.md`, `src/vision_decision/images.py` |
| the read | one forward pass per question over a 255-code readout; option order averaged over 4 rotations | `src/vision_decision/backend.py` |
| what it is not | a *text* model with a vision encoder bolted on: the vision tower is frozen and the adapter is text-side | `docs/technical-specification.md` |

Two properties of that contract are worth copying because they are **interface** properties, not
model properties: every answer carries its own uncertainty, and the answer set is the caller's.

## 2. What this stack has today

Pinned heads: peregrine-ng `f85009aa`, modelfold `6f07ff83`, verdict `f225adae`, guardfold
`463f5912`, autofold `63d8ff0b`, superdocuments `6242dcf2`, apeiron `425fee15`, webtrainer
`868e4ab8`.

| what we need | what exists | where | usable as is? |
|---|---|---|---|
| a validated image | `ImageView` — a borrowed, validated, padded-aware view (width/height/channels/stride) | `modelfold/src/vision/model.rs:9` | yes |
| a typed vision interface | `Detector`, `Embedder`, `PromptedSegmenter`, `DepthEstimator`, `TextDetector`, `TextRecognizer`, `AttributePredictor`, `LivenessPredictor`; `Observation`/`Geometry`/`Provenance` | `modelfold/src/vision/model.rs`, `src/vision/observation.rs` | yes — the interfaces, not the models |
| an image *encoder* | `ClipL14`, a checkpoint-backed CLIP-L/14 forward | `modelfold/src/vision/clip.rs:83` | **behind the `vision-teachers` feature**, and it is the shape the atlas calls the SAM mistake (§6) |
| a fold-native image lift | 8×8 patch codebook (Lloyd, K=64) → `Coupling::top_modes(r=24)` → one ridge solve; denoising bench | `modelfold/src/spectral_image.rs:1` | yes, and this is the lift to use |
| raster → carry | `VisionCarry` folds raster samples into the rotor carry | `modelfold/src/vision/fold.rs:12` | **not exported** by `src/vision/mod.rs` — dead code today |
| the Gram and the solve | `gram_fold_i8`, `chol_solve` (Q32.32), `top_eigh` | `apeiron/src/learn/gram.rs:123`, `solve/chol.rs:839`, `solve/eig.rs:840` | yes |
| a typed decision surface | `/v1/systemone`: `choice` with a probability row, `noul` as the **coverage residual** `1 − cone` of the criteria span | `peregrine-ng/src/serve/decider.rs` | yes for text |
| an abstain channel | `Verdict::Escalate` ("never guess past this point") | `verdict/verdict/src/lib.rs:39` | yes — this is our "cannot tell" for a typed class |
| admission | split-conformal guard over word-unigram Jaccard sketches; `Switchyard` routes by tier, role and stage | `guardfold/src/guard.rs`, `src/switchyard.rs` | text-only: the sketch has no image term |
| distillation | `AutoUnit::distill` — a GBM over hashed trigram features, text witnesses | `autofold/autofold/src/lib.rs` | text-only |
| images out of documents | PDF page raster → OCR → text; `extract_images` | `superdocuments/src/pdf/mod.rs`, `src/pdf/images.rs` | yes — the document path, not a decision path |
| the training primitives | integer-grid gradient exchange, `GramShard` | `webtrainer/webtrainer-core/src/lib.rs` | text/statistics only |

## 3. The gap, named

1. ~~**No image reaches a decision.**~~ **DONE.** The image coordinates are part of the decider's
   own Gram: `/decide`, `/search` and `/v1/systemone` read an image when the decider was fitted
   with one, and refuse it (with a named reason) when it was not. An `images` field used to be
   *silently ignored*: the answer came from the text alone, with no error. That defect is gone.
2. ~~**No image lift is connected to a decision.**~~ **DONE.** `modelfold`'s `SpectralImage` now
   fits on a caller's own images (`fit_from_images`) and reads any image back out
   (`embed_image`); the decider uses both, and the lift's own cone fraction is reported.
3. **No "cannot tell" in the decision surface.** `/v1/systemone`'s `noul` is a *coverage
   measurement* — the share of the question the criteria's span cannot reach — and it is
   labelled as such. It is not the reference's `unknown` probability, and no held-out
   calibration exists for it. (`verdict`'s `Escalate` is our "cannot tell" for a typed class, and
   it is the right home for one: the cut belongs to the policy layer, not to the model.)
4. **Admission is text-shaped.** A `Need` carries text, tokens, tools, role and tier. There is no
   modality field, so an image-bearing request would be admitted or refused on its text sketch
   alone.
5. **No calibration.** The decider's `p_large` is a fixed logistic link over a ridge score. It is
   not a held-out calibrated probability, and the health surface now says so
   (`"calibrated": false`).

## 4. The path, in the order it gets built

Each step names the primitive it reuses. No step introduces an architecture.

**M1 — the lift (FACE-2, the solved choice).** **BUILT.** Lift image patches with the existing
codebook-plus-coupling path (`modelfold/src/spectral_image.rs`): Lloyd codebook over 8×8×3
patches, `Coupling::top_modes`, one ridge solve, `r = 24`. This is a *fixed* lift fitted from the
data's own geometry — not a trained encoder, and not SAM. `SpectralImage::fit_from_images` fits
it on the corpus' own images and `SpectralImage::embed_image` reads any image into the lift's
coordinates. The decider reports the lift's own `cone_fraction` (`REG-3`): a flat spectrum means
the lift has nothing to read, and that is a finding, not a reason to try another encoder.

**M2 — the read (FACE-3).** **BUILT.** The image coordinates join the text coordinates in the
decider's own Gram (`gram_fold_i8`), and one `chol_solve` reads it. A typed question stays a
one-shot anchored shard (`G + φqφqᵀ`), read with the model's own ridge read.

**What M1 and M2 do and do not do, measured.** On a synthetic corpus whose label is decided by
the image and whose text is identical, the image-aware decider separates the held-out images
(4/4) while the same decider fitted without images sits at the majority baseline (2/4) — the
image carries the signal, and the control arm proves it. On a corpus whose *text* correlates with
the image, the image moves the typed read materially (the probability of one option moves by
0.30 on a two-option question). **Which way it moves is not yet meaningful**: on a corpus where
text and image agree everywhere, the anchored read encodes correlation, and a "the photo
contradicts the record" reading needs rows where the two disagree. That is a corpus question,
and it is the next slice — not another encoder.

**M3 — the typed surface.** Extend `/v1/systemone` with the reference's *interface* properties:
an `unknown` option on every question, `status: answered|abstained`,
`reason: insufficient_evidence`, and an `ordinal` question type. The unknown channel is sourced
from the coverage measurement the `noul` already is — and is labelled a coverage measurement
until a held-out calibration exists. Calibrated probabilities are a **later** step, not a
starting assumption: the reference fits one temperature per model on a held-out dev set, and
that is the shape of the work.

**M4 — admission.** Add a modality capability to `guardfold`'s `Endpoint` and `Need`: a request
carrying an image cannot be admitted to a text-only endpoint. This is a fail-closed capability
filter, no model, no learned component — the same shape as the existing tier, role and stage
filters.

**M5 — measurement (REG-1, REG-4).** On one held-out labelled image corpus, with a site/session
split: the reservoir baseline (random Fourier features + ridge) on the same split, the cone
printed with the number, and three columns (quality | speed | named baseline). Negative
controls, each of which must turn the answer: the image removed, the image shuffled between
samples, and the question asked with the image field absent (which must fall back to the text
path).

## 5. What must not be claimed

- **No generic vision semantics from synthetic fixtures.** A contract test proves the wire
  shape; it does not prove the model understands the picture.
- **No accuracy figure before M5.** The reference's own numbers come from a third-party
  benchmark with its own protocol; they are not ours until we measure ours.
- **No private imagery by default.** Image corpora are labelled and held out; customer photos
  are not ingested by a default build.
- **Durable state goes to iotaDB**, and only iotaDB.

## 6. Why the reference's weights are a baseline, not our path

The reference is a LoRA adapter (r = 16) over a frozen vision encoder on a Qwen3.5 base, served
from Python. Adopting it as the product path would break two rules at once: **SERVE-2** (no
Python server) and **FACE-2** (a trained lift is a *named second* lift — the boost face — never
the primary). It is Apache-2.0, so it is a legitimate **external baseline** to measure against,
exactly like the other baselines this portfolio benchmarks against, and its **contract** is worth
mirroring because an interface is not an architecture.

The atlas's three mistakes apply here in their own forms: **OCR** (a discrete codebook over a
continuous field) is what a raw-pixel classifier would be; **SAM** is `modelfold`'s
checkpoint-backed encoder used as the primary lift; and **the decision models** are a read that
lands below the majority-class baseline because the lift's spectrum is flat. M1–M5 exist to make
the first two impossible and the third measurable.

## 7. Where the code is

| concern | file |
|---|---|
| the decision surface, the image lift and the refusal | `peregrine-ng/src/serve/decider.rs` |
| the fold-native image lift (fit on a corpus, read an image) | `modelfold/src/spectral_image.rs` |
| the boundary tests and the reproducible gate | `peregrine-ng/src/serve/decider_image_tests.rs`, `peregrine-ng/scripts/verify_image_boundary.sh` |
| the image interfaces | `modelfold/src/vision/model.rs`, `src/vision/observation.rs` |
| the fold-native image lift | `modelfold/src/spectral_image.rs` |
| the atlas (the normative pattern) | `apeiron/docs/ATLAS-PATTERN.md` |
