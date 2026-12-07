//! Integration test for the P2P node over the SHARED native runtime.
//!
//! These run without weights and without Python: a fold-trained byte count model is written to a
//! temporary directory through the real artifact format, opened by the same `Backend::open` the
//! HTTP server uses, and driven through the same generation kernel. Nothing here is a stub — and
//! each positive case carries the mutation that turns it red.

use peregrine::countlm::CountLM;
use peregrine_inference::node::InferenceNode;
use peregrine_inference::protocol::{ChatMessage, InferenceRequest};

/// Train a small count model over `corpus` and write it as a real `countlm.seed` artifact.
fn count_model_dir(tag: &str, corpus: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-native-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mut lm = CountLM::new(3);
    for _ in 0..64 {
        lm.fold(corpus.as_bytes());
    }
    lm.save(dir.join("countlm.seed").to_str().expect("utf-8 path"))
        .expect("write countlm.seed");
    dir
}

fn request(id: &str, content: &str, stream: bool) -> InferenceRequest {
    InferenceRequest {
        request_id: id.to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: content.to_string(),
        }],
        max_tokens: 24,
        temperature: 0.0, // greedy: the assertion is about the runtime, not the sampler
        top_p: 1.0,
        stream,
    }
}

#[test]
fn native_node_generates_from_a_real_count_artifact() {
    let dir = count_model_dir("gen", "the quick brown fox jumps over the lazy dog. ");
    let mut node = InferenceNode::new(dir.to_str().expect("utf-8").to_string());
    node.initialize().expect("initialize from a real artifact");

    let response = node
        .inference(&request("req-1", "the quick brown ", false))
        .expect("native inference");

    assert_eq!(response.request_id, "req-1");
    // The mutation that turns this red: return `full_text` without appending the generation, or
    // return an empty `generated_text` (the old vLLM bridge did the latter when the node was idle).
    assert!(
        !response.generated_text.is_empty(),
        "generated_text must carry the continuation"
    );
    assert_eq!(
        response.full_text,
        format!("the quick brown {}", response.generated_text),
        "full_text is the prompt followed by the generation"
    );
    assert_eq!(response.finish_reason.as_deref(), Some("length"));

    node.shutdown().expect("shutdown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn greedy_generation_is_deterministic_and_prompt_dependent() {
    let dir = count_model_dir(
        "det",
        "alpha beta gamma delta. alpha beta gamma. one two three four. ",
    );
    let mut node = InferenceNode::new(dir.to_str().expect("utf-8").to_string());
    node.initialize().expect("initialize");

    let first = node
        .inference(&request("a", "alpha ", false))
        .expect("inference");
    let again = node
        .inference(&request("a", "alpha ", false))
        .expect("inference");
    let other = node
        .inference(&request("b", "one ", false))
        .expect("inference");

    // Mutation that turns this red: seed the sampler from the clock, or ignore the prompt and
    // answer from a fixed prefix (the shape a "stub client" regression takes).
    assert_eq!(
        first.generated_text, again.generated_text,
        "same prompt, same greedy answer"
    );
    assert_ne!(
        first.generated_text, other.generated_text,
        "different prompts must not produce the same continuation"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unsupported_shapes_are_refused_by_name_not_answered_wrongly() {
    let dir = count_model_dir("refuse", "the quick brown fox. ");
    let mut node = InferenceNode::new(dir.to_str().expect("utf-8").to_string());
    node.initialize().expect("initialize");

    // A buffered response cannot serve a stream; saying so is the contract.
    let streamed = node
        .inference(&request("s", "the ", true))
        .expect_err("stream=true must be refused on the buffered protocol");
    assert!(
        streamed.to_string().contains("streaming"),
        "got: {streamed}"
    );

    // A count model has no chat template: multi-turn chat is refused, never flattened.
    let mut chat = request("c", "hi", false);
    chat.messages.insert(
        0,
        ChatMessage {
            role: "system".to_string(),
            content: "be brief".to_string(),
        },
    );
    let refused = node
        .inference(&chat)
        .expect_err("chat history must be refused");
    assert!(
        refused.to_string().contains("one user completion prompt"),
        "got: {refused}"
    );

    // Empty input is a refusal, not a crash or an empty success.
    let mut empty = request("e", "", false);
    empty.messages.clear();
    assert!(node.inference(&empty).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_absent_checkpoint_is_a_refusal_not_a_download() {
    let mut node = InferenceNode::new("definitely-not-a-local-checkpoint".to_string());
    // Mutation that turns this red: fall back to a remote model id, or start "successfully" in a
    // degraded mode and answer with empty text.
    let error = node.initialize().expect_err("must refuse");
    assert!(
        error.to_string().contains("local model directory"),
        "got: {error}"
    );
}
