//! **WHAT A TOKEN IS, ON ITS DECODED SURFACE** — the three classes the address is defined over,
//! the referent-bearing exclusion, and the structural cut that says where the QUESTION is inside
//! a chat-templated window.

use super::*;

/// The served checkpoint's tokenizer, recorded by [`Engine::load`] from `{dir}/tokenizer.json`.
/// Not an `Engine` field because `Engine` is also built by struct literal outside this file
/// (`examples/cold_live.rs`); one process serves one checkpoint, the same shape as `set_kv_cap`,
/// and a second `Engine::load` leaves the first one's entry in place.
///
/// Every read falls OPEN (`None` ⇒ the token passes), so a fixture directory with no tokenizer
/// keeps working rather than silently binding nothing.
pub(crate) static MODEL_TOKENIZER: std::sync::OnceLock<Option<Tokenizer>> =
    std::sync::OnceLock::new();

fn decode1(t: usize) -> Option<String> {
    MODEL_TOKENIZER.get()?.as_ref().map(|tk| tk.decode(&[t]))
}

/// What a token is, read off its decoded surface form — the only three classes the address is
/// defined over. Split out from the token id so the rules below are testable without a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokClass {
    /// A chat control token, `<|…|>`. The trailing chat template is a SUFFIX of these plus role
    /// words, so "where does the content end" is answered by the last one, never by a token count.
    Control,
    /// Pure whitespace.
    Blank,
    /// Everything else — a token that can carry a referent.
    Referent,
}

/// [`TokClass`] of a decoded token.
pub fn classify(s: &str) -> TokClass {
    if s.starts_with("<|") && s.ends_with("|>") {
        TokClass::Control
    } else if s.trim().is_empty() {
        TokClass::Blank
    } else {
        TokClass::Referent
    }
}

/// Falls OPEN when no tokenizer was recorded — an unclassifiable token is a referent, so a fixture
/// directory without a `tokenizer.json` keeps the pre-lane behaviour instead of binding nothing.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
pub(crate) fn class_of(t: usize) -> TokClass {
    decode1(t).map_or(TokClass::Referent, |s| classify(&s))
}

/// **An address must carry a REFERENT.** A binding whose token is a control token or pure
/// whitespace is an END-OF-TURN state, and those are near-identical across every turn — one hub
/// that answers every query. `ttl_semantic.rs:284` wrote the rule ("a sentence-final key is
/// near-universal across naming sentences and cross-fires"); this is that rule as a structural
/// exclusion, not a threshold.
///
/// Measured on the served encoder, same store, same gate (`examples/address.rs`): with the
/// exclusion **recall@1 4/6 · recall@16 6/6**; without it **recall@1 0/6**, with `<|im_end|>`
/// positions taking top-1 on five probes of six.
pub(crate) fn referent_bearing(t: usize) -> bool {
    class_of(t) == TokClass::Referent
}

/// **The QUESTION inside a chat-templated window** — the last CONTENT RUN: everything between the
/// final chat control token that still has content after it and the trailing template.
/// [`look_loop`]'s `B`. Structural (the chat markers decide it), never a token count. Empty when the
/// window has no content at all.
///
/// The run therefore opens on the role WORD (`user`, then the newline), which is deliberate: that is
/// the prefix the measured arm keyed on, `<|im_start|>user\n{question}` minus the marker itself.
///
/// ⚠ "the last referent-bearing token" is NOT this rule, and the difference is measured:
/// `<|im_start|>assistant\n` tokenises as `<|im_start|>` · `assistant` · `\n`, and `assistant` is an
/// ordinary word, so a bearing-only scan keys the question on the word *assistant* — **recall@1 0/6
/// and recall@16 0/6 on every probe**, against 4/6 · 6/6 for the same store.
pub fn question_span(n: usize, class: impl Fn(usize) -> TokClass) -> std::ops::Range<usize> {
    let tail = (0..n)
        .rev()
        .find(|&i| class(i) == TokClass::Control)
        .unwrap_or(n);
    let Some(ce) = (0..tail)
        .rev()
        .find(|&i| class(i) == TokClass::Referent)
        .map(|i| i + 1)
    else {
        return 0..0;
    };
    let cs = (0..ce)
        .rev()
        .find(|&i| class(i) == TokClass::Control)
        .map_or(0, |i| i + 1);
    cs..ce
}

#[cfg(test)]
mod tests {
    use super::{classify, question_span, TokClass};

    /// **THE QUESTION IS THE LAST CONTENT RUN, NOT THE LAST WORD.** The window ends with
    /// `<|im_end|>` · `\n` · `<|im_start|>` · `assistant` · `\n`, and `assistant` is an ordinary
    /// word — a bearing-only scan keys the question on it, which measured **recall@1 0/6 and
    /// recall@16 0/6 on every probe** against 4/6 · 6/6 for the same store (`examples/address.rs`).
    /// The cut is structural: last control token, then back over the non-content tail.
    #[test]
    fn the_question_is_the_last_content_run_not_the_last_word() {
        use TokClass::{Blank as B, Control as C, Referent as R};
        //             0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
        // <|im_start|> user \n  ok  <|im_end|> \n <|im_start|> user \n what was my father s name <|im_end|> \n <|im_start|> assistant \n
        let cls = [C, R, B, R, C, B, C, R, B, R, R, R, C, B, C, R, B];
        let sp = question_span(cls.len(), |i| cls[i]);
        // 7..12 = `user` `\n` + the three content tokens: the run after the LAST control token that
        // still has content behind it, which is `<|im_start|>user\n{question}` minus the marker.
        assert_eq!(
            sp,
            7..12,
            "the question is the last CONTENT run, got {sp:?}"
        );
        // the bearing-only rule would have run to index 16 — the word `assistant`
        assert_ne!(sp.end, 16);
        // and it stops before the trailing template, never inside it
        assert!(cls[sp.end] == C && cls[sp.start - 1] == C);
    }

    /// A window with no content at all addresses nothing — the loop rests `Silent` rather than
    /// keying on the chat frame.
    #[test]
    fn a_frame_only_window_has_no_question() {
        use TokClass::{Blank as B, Control as C};
        assert_eq!(question_span(4, |i| [C, B, C, B][i]), 0..0);
        assert_eq!(question_span(0, |_| TokClass::Referent), 0..0);
    }

    /// The three classes, on the surface forms the served template actually produces. This is the
    /// exclusion `ttl_semantic.rs:284` recorded, as a decision on the decoded string.
    #[test]
    fn the_address_classes_are_the_decoded_surface_form() {
        assert_eq!(classify("<|im_end|>"), TokClass::Control);
        assert_eq!(classify("<|im_start|>"), TokClass::Control);
        assert_eq!(classify("\n"), TokClass::Blank);
        assert_eq!(classify(" "), TokClass::Blank);
        assert_eq!(classify(" PD"), TokClass::Referent);
        assert_eq!(
            classify("assistant"),
            TokClass::Referent,
            "a role WORD is ordinary text"
        );
    }
}
