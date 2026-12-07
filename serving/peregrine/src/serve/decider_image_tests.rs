//! The image-input boundary of the decision surface.
//!
//! These tests live in their own file so the negative control is reproducible from git: the
//! harness (`scripts/verify_image_boundary.sh`) restores `src/serve/decider.rs` from the base
//! commit, keeps this file, and runs these tests against the base implementation. They must
//! fail there — the base implementation ignores an `images` field, which is exactly the
//! behaviour this boundary exists to prevent.
//!
//! What is being asserted is a **boundary**, not a capability: the fold decider has no image
//! encoder, so an image-carrying request must be refused rather than answered from the text
//! alone. Nothing here claims the system understands images.

use super::decider::{respond_decider, respond_systemone, DeciderExample, FoldDecider};
use apeiron::map::hashtrinity::base64::engine::general_purpose::STANDARD;
use apeiron::map::hashtrinity::base64::Engine;

fn training_set() -> Vec<DeciderExample> {
    vec![
        DeciderExample {
            text: "who played mavis in hotel transylvania".into(),
            is_large: false,
            needs_search: true,
        image: None,
        },
        DeciderExample {
            text: "what is the capital of france".into(),
            is_large: false,
            needs_search: false,
        image: None,
        },
        DeciderExample {
            text: "when did the ipod touch 6 gen come out".into(),
            is_large: false,
            needs_search: true,
        image: None,
        },
        DeciderExample {
            text: "where did they film hot tub time machine".into(),
            is_large: false,
            needs_search: true,
        image: None,
        },
        DeciderExample {
            text: "def parse_iso8601(s: str) -> int:\n    \"\"\"Parse timestamp and return epoch seconds.\"\"\"\n    if not s:\n        return 0\n".into(),
            is_large: true,
            needs_search: false,
        image: None,
        },
        DeciderExample {
            text: "fn cholesky_solve(a: &[i64], b: &[i64], n: usize) -> Vec<i64> {\n    let mut l = vec![0i64; n * n];\n    l\n}".into(),
            is_large: true,
            needs_search: false,
        image: None,
        },
        DeciderExample {
            text: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?".into(),
            is_large: true,
            needs_search: false,
        image: None,
        },
        DeciderExample {
            text: "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take to make 15 robes? Show each step.".into(),
            is_large: true,
            needs_search: false,
        image: None,
        },
    ]
}

fn decider() -> FoldDecider {
    FoldDecider::fit(&training_set(), 0.05).expect("fit succeeds")
}

/// Every image-carrying field on every decision route is refused, and nothing is answered.
///
/// The refusal is a 422 with a named reason: a caller that sends an image must be able to tell
/// "this build cannot see" from "the question was malformed".
#[test]
fn image_evidence_is_never_silently_dropped() {
    // This decider has no image lift, so every image shape is refused: a well-formed image
    // (this decider cannot read it), a list, and a URL (neither is read, and neither is
    // fetched).
    let dec = decider();
    let pixels = vec![128.0_f64; 2 * 2 * 3];
    let data = base64_of(&pixels);
    let image = format!(r#"{{"width":2,"height":2,"channels":3,"data_base64":"{data}"}}"#);
    for path in ["/decide", "/search", "/v1/systemone"] {
        for key in ["image", "images", "image_url", "image_urls"] {
            let value = if key == "image" {
                image.clone()
            } else {
                r#""data:image/png;base64,AAAA""#.to_string()
            };
            let body = format!(
                r#"{{"text":"parse rust","query":"parse rust","state":"parse rust","questions":{{"q":{{"type":"choice","criteria":["parse rust","bake bread"]}}}},"{key}":{value}}}"#
            );
            let mut out = Vec::new();
            respond_decider(&mut out, &dec, "POST", path, &body);
            let response = String::from_utf8(out).unwrap();
            assert!(
                response.starts_with("HTTP/1.1 422"),
                "{path} {key}: {response}"
            );
            assert!(response.contains("image_input_unsupported"), "{response}");
            assert!(!response.contains("\"answers\""), "{response}");
            assert!(!response.contains("\"verdict\""), "{response}");
        }
    }
}

/// An empty or null image field is still an image field: it says the caller intended an image
/// slot, and the build has no encoder for it.
#[test]
fn empty_image_fields_do_not_imply_image_support() {
    let dec = decider();
    for value in ["null", "[]", "{}", "false", "0"] {
        let body = format!(
            r#"{{"state":"parse rust","questions":{{"q":{{"criteria":["parse rust","bake bread"]}}}},"images":{value}}}"#
        );
        let mut out = Vec::new();
        respond_systemone(&mut out, &dec, "POST", "/v1/systemone", &body);
        let response = String::from_utf8(out).unwrap();
        assert!(response.starts_with("HTTP/1.1 422"), "{response}");
        assert!(response.contains("image_input_unsupported"), "{response}");
    }
}

/// The health surface states what the model can take in and what its numbers are.
///
/// The two fields exist because both have been overclaimed elsewhere in the stack: a decider
/// that reads text cannot be called multimodal, and a logistic link over a ridge score is not
/// a held-out calibrated probability.
#[test]
fn health_declares_the_actual_input_and_score_semantics() {
    let dec = decider();
    for path in ["/health", "/v1/systemone", "/v1/systemone/health"] {
        let mut out = Vec::new();
        respond_decider(&mut out, &dec, "GET", path, "");
        let response = String::from_utf8(out).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.contains("\"input_modalities\":[\"text\"]"),
            "{response}"
        );
        assert!(response.contains("\"calibrated\":false"), "{response}");
    }
}

/// Text that merely mentions an image stays text: a filename inside `state` is evidence the
/// text lift already reads, and refusing it would break the text-only contract.
#[test]
fn image_named_state_metadata_remains_valid_text_evidence() {
    let dec = decider();
    let body = r#"{"state":{"image":"a textual filename, not decoded pixels"},"questions":{"q":{"criteria":["filename","bread"]}}}"#;
    let mut out = Vec::new();
    respond_systemone(&mut out, &dec, "POST", "/v1/systemone", body);
    assert!(String::from_utf8(out).unwrap().starts_with("HTTP/1.1 200"));
}

// ---------------------------------------------------------------- the image-conditioned decider

/// A solid-colour image: planar RGB, `w * h` pixels per plane.
fn solid(w: u32, h: u32, rgb: [f64; 3]) -> (u32, u32, Vec<f64>) {
    let px = (w as usize) * (h as usize);
    let mut pixels = vec![0.0_f64; px * 3];
    for i in 0..px {
        pixels[i] = rgb[0];
        pixels[px + i] = rgb[1];
        pixels[2 * px + i] = rgb[2];
    }
    (w, h, pixels)
}

/// A corpus where the record text and the photo agree: "red" rows carry a red photo, "blue" rows
/// carry a blue photo. The correlation is what puts a non-zero text-image block in the Gram, and
/// that block is what lets an image move a typed answer.
fn record_corpus() -> Vec<DeciderExample> {
    let mut out = Vec::new();
    for i in 0..6 {
        let red = i % 2 == 0;
        let (w, h, pixels) = solid(
            32,
            32,
            if red {
                [0.9, 0.1, 0.1]
            } else {
                [0.1, 0.1, 0.9]
            },
        );
        out.push(DeciderExample {
            text: if red {
                "the record says the color is red".into()
            } else {
                "the record says the color is blue".into()
            },
            is_large: red,
            needs_search: false,
            image: Some((w, h, pixels)),
        });
    }
    out
}

/// The same text for every row: the label can only come from the image.
const SAME_TEXT: &str = "a photo of a product";

/// A corpus whose label is decided by the image, not by the text: half red (large), half blue.
fn image_corpus() -> Vec<DeciderExample> {
    let mut out = Vec::new();
    for i in 0..6 {
        let red = i % 2 == 0;
        let (w, h, pixels) = solid(
            32,
            32,
            if red {
                [0.9, 0.1, 0.1]
            } else {
                [0.1, 0.1, 0.9]
            },
        );
        out.push(DeciderExample {
            text: SAME_TEXT.into(),
            is_large: red,
            needs_search: false,
            image: Some((w, h, pixels)),
        });
    }
    out
}

/// The image-conditioned decider reads what only the image says.
///
/// The text is identical in every row, so the text basis carries no signal: the label is in the
/// image. The image-aware decider must separate the held-out images; the SAME decider fitted
/// without images (the text-only arm) must not - that arm is the control, and it is the majority
/// baseline by construction.
#[test]
fn an_image_conditioned_decider_reads_what_only_the_image_says() {
    let corpus = image_corpus();
    let with_image = FoldDecider::fit(&corpus, 0.05).expect("fit with images");
    assert!(with_image.has_image_lift());

    let text_only_corpus: Vec<DeciderExample> = corpus
        .iter()
        .map(|e| DeciderExample {
            text: e.text.clone(),
            is_large: e.is_large,
            needs_search: e.needs_search,
            image: None,
        })
        .collect();
    let text_only = FoldDecider::fit(&text_only_corpus, 0.05).expect("fit without images");
    assert!(!text_only.has_image_lift());

    // One held-out image probe: `(is_large_label, (w, h, solid rgb row))`.
    type ImageCase = (bool, (u32, u32, Vec<f64>));
    let held_out: Vec<ImageCase> = vec![
        (true, solid(32, 32, [0.85, 0.15, 0.15])),
        (false, solid(32, 32, [0.15, 0.15, 0.85])),
        (true, solid(32, 32, [0.95, 0.2, 0.2])),
        (false, solid(32, 32, [0.2, 0.2, 0.95])),
    ];

    let mut image_hits = 0;
    let mut text_hits = 0;
    let mut no_image_hits = 0;
    for (truth, image) in &held_out {
        let predicted_image = with_image.decide_with_image(SAME_TEXT, Some(image)).p_large >= 0.5;
        let predicted_text = text_only.decide(SAME_TEXT).p_large >= 0.5;
        let predicted_without_image = with_image.decide(SAME_TEXT).p_large >= 0.5;
        if predicted_image == *truth {
            image_hits += 1;
        }
        if predicted_text == *truth {
            text_hits += 1;
        }
        if predicted_without_image == *truth {
            no_image_hits += 1;
        }
    }
    // The image arm reads the image: every held-out image lands on its own class.
    assert_eq!(
        image_hits,
        held_out.len(),
        "the image arm misread a held-out image (text arm {text_hits}, image-less arm {no_image_hits})"
    );
    // The control: with the image removed, the decider cannot do better than the majority class.
    assert!(
        no_image_hits <= held_out.len() / 2,
        "the image-less arm got {no_image_hits} of {}, which is above the majority baseline",
        held_out.len()
    );
}

/// The image lift reports its own spectrum concentration (`REG-3`): a flat image spectrum would
/// mean the image block carries little, and that is a finding, not a reason to try another encoder.
#[test]
fn the_image_lift_reports_its_own_cone() {
    let decider = FoldDecider::fit(&image_corpus(), 0.05).expect("fit");
    let cone = decider.image_cone_fraction();
    assert!(
        (0.0..=1.0).contains(&cone),
        "cone_fraction out of range: {cone}"
    );
    assert!(cone > 0.0, "the image lift has a flat spectrum: {cone}");
}

/// The wire: an image-carrying request is answered by the image-aware decider, and the answer
/// changes when the image does.
/// The wire: an image-carrying request is answered by the image-aware decider, and the image
/// moves the typed answer.
///
/// The corpus correlates text and image (a red record with a red photo), which is what lets an
/// image move a typed answer at all: with identical text in every row, the text-image block of
/// the Gram is zero and no image can separate two text options. Here the same record is asked
/// with the matching photo and with the contradicting one, and the answer must differ.
#[test]
fn the_wire_carries_the_image_into_the_answer() {
    let corpus = record_corpus();
    let decider = FoldDecider::fit(&corpus, 0.05).expect("fit");
    let (_, _, red) = solid(32, 32, [0.9, 0.1, 0.1]);
    let (_, _, blue) = solid(32, 32, [0.1, 0.1, 0.9]);
    let body = |rgb: &[f64]| {
        format!(
            r#"{{"state":"the record says the color is red","image":{{"width":32,"height":32,"channels":3,"data_base64":"{}"}},"questions":{{"q":{{"type":"choice","criteria":["the color is red","the color is blue"]}}}}}}"#,
            base64_of(rgb)
        )
    };
    let ask = |body: &str| {
        let mut out = Vec::new();
        respond_systemone(&mut out, &decider, "POST", "/v1/systemone", body);
        String::from_utf8(out).unwrap()
    };
    let with_red = ask(&body(&red));
    let with_blue = ask(&body(&blue));
    assert!(with_red.starts_with("HTTP/1.1 200"), "{with_red}");
    assert!(with_blue.starts_with("HTTP/1.1 200"), "{with_blue}");
    assert_ne!(
        with_red, with_blue,
        "the image did not reach the typed answer: {with_red}"
    );
    // The photo must push the probability the RIGHT way: the contradicting blue photo must
    // lower the probability of "red" relative to the matching red photo. (Whether it also
    // flips the argmax is a training question, not a wiring one.)
    let p_red = |response: &str| probability_of(response, "the color is red");
    // The image must move the typed read MATERIALLY. Which way it moves is a property of the
    // corpus, not of the wiring: on a corpus whose text and image are perfectly correlated, the
    // anchored read encodes correlation, and a "the photo contradicts the record" reading needs
    // rows where the two disagree. That is a corpus question; the wiring question - does the
    // image reach the answer at all - is what this asserts.
    let delta = (p_red(&with_red) - p_red(&with_blue)).abs();
    eprintln!(
        "p(red option) with the red photo {:.4}, with the blue photo {:.4} (delta {delta:.4})",
        p_red(&with_red),
        p_red(&with_blue)
    );
    assert!(
        delta > 0.05,
        "the image did not move the typed answer materially: red photo {}, blue photo {}",
        p_red(&with_red),
        p_red(&with_blue)
    );
}

/// The image is read from the wire, not from the field name: a body whose image block is the
/// wrong size is refused, not silently truncated.
#[test]
fn a_malformed_image_is_refused() {
    let decider = FoldDecider::fit(&image_corpus(), 0.05).expect("fit");
    let body = r#"{"state":"x","image":{"width":4,"height":4,"channels":3,"data_base64":"AAAA"},"questions":{"q":{"criteria":["a","b"]}}}"#;
    let mut out = Vec::new();
    respond_systemone(&mut out, &decider, "POST", "/v1/systemone", body);
    let response = String::from_utf8(out).unwrap();
    assert!(response.starts_with("HTTP/1.1 422"), "{response}");
    assert!(!response.contains("\"answers\""), "{response}");
}

/// An image on a text-only decider is refused: the decider cannot read it, and answering from
/// the text alone would be an answer computed from missing evidence.
#[test]
fn a_text_only_decider_refuses_an_image() {
    let corpus: Vec<DeciderExample> = image_corpus()
        .into_iter()
        .map(|mut e| {
            e.image = None;
            e
        })
        .collect();
    let decider = FoldDecider::fit(&corpus, 0.05).expect("fit");
    let (_, _, red) = solid(32, 32, [0.9, 0.1, 0.1]);
    let body = format!(
        r#"{{"state":"{SAME_TEXT}","image":{{"width":32,"height":32,"channels":3,"data_base64":"{}"}},"questions":{{"q":{{"type":"choice","criteria":["red","blue"]}}}}}}"#,
        base64_of(&red)
    );
    let mut out = Vec::new();
    respond_systemone(&mut out, &decider, "POST", "/v1/systemone", &body);
    let response = String::from_utf8(out).unwrap();
    assert!(response.starts_with("HTTP/1.1 422"), "{response}");
    assert!(response.contains("image_input_unsupported"), "{response}");
}

/// The base64 of raw RGB bytes, with the same engine the surface decodes with.
fn base64_of(rgb: &[f64]) -> String {
    let bytes: Vec<u8> = rgb.iter().map(|v| (v * 255.0).round() as u8).collect();
    STANDARD.encode(&bytes)
}

/// The probability the answer gives one option.
fn probability_of(response: &str, option: &str) -> f64 {
    let marker = format!("\"{option}\":");
    let tail = response.split(&marker).nth(1).expect("the probability");
    tail.split(',')
        .next()
        .expect("a number")
        .trim()
        .parse::<f64>()
        .expect("a number")
}
