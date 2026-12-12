//! P2P lifecycle adapter over the same native runtime used by Peregrine HTTP.
//!
//! No Python interpreter, HTTP loopback client, model copy, or second sampler lives here.
//! Loading and generation belong to `peregrine::serve`.

use crate::protocol::{InferenceRequest, InferenceResponse};
use anyhow::{bail, Context, Result};
use peregrine::serve::countlm_serve::{generate_bytes, SampleParams, MAX_NEW_BYTES};
use peregrine::serve::server::{render_chat_prompt, ChatDialect};
use peregrine::serve::{Backend, GenParams, Precision, Tokenizer};
use std::path::Path;

pub struct InferenceNode {
    engine_id: String,
    model_name: String,
    backend: Option<Backend>,
    tokenizer: Option<Tokenizer>,
}

impl std::fmt::Debug for InferenceNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InferenceNode")
            .field("engine_id", &self.engine_id)
            .field("model_name", &self.model_name)
            .field("initialized", &self.backend.is_some())
            .finish()
    }
}

impl InferenceNode {
    /// `model_name` is a local checkpoint or count-model directory, not a remote model id.
    pub fn new(model_name: String) -> Self {
        Self {
            engine_id: format!("inference_node_{}", uuid::Uuid::new_v4()),
            model_name,
            backend: None,
            tokenizer: None,
        }
    }

    /// Open the checkpoint once. The default native carrier is F16; callers can choose another.
    pub fn initialize(&mut self) -> Result<()> {
        self.initialize_with(Precision::F16)
    }

    pub fn initialize_with(&mut self, precision: Precision) -> Result<()> {
        if self.backend.is_some() {
            return Ok(());
        }
        let path = Path::new(&self.model_name);
        if !path.is_dir() {
            bail!(
                "native inference requires a local model directory: {}",
                path.display()
            );
        }
        let is_count = peregrine::serve::CountLmModel::is_dir(&self.model_name);
        let tokenizer_path = path.join("tokenizer.json");
        if !is_count && (!tokenizer_path.is_file() || !path.join("config.json").is_file()) {
            bail!(
                "native checkpoint needs config.json and tokenizer.json: {}",
                path.display()
            );
        }
        let backend = Backend::open(&self.model_name, precision, 0)
            .context("loading model through the shared Peregrine runtime")?;
        let tokenizer = if is_count {
            None
        } else {
            Some(Tokenizer::from_file(
                tokenizer_path
                    .to_str()
                    .context("non-UTF-8 tokenizer path")?,
            ))
        };
        self.tokenizer = tokenizer;
        self.backend = Some(backend);
        Ok(())
    }

    /// Execute with the canonical tokenizer, chat template, generation kernel and sampler.
    pub fn inference(&self, request: &InferenceRequest) -> Result<InferenceResponse> {
        let backend = self
            .backend
            .as_ref()
            .context("Engine not initialized. Call initialize() first.")?;
        if request.stream {
            bail!(
                "use the streaming protocol for stream=true; a buffered response cannot serve it"
            );
        }
        if request.messages.is_empty() {
            bail!("messages must not be empty");
        }
        if request.max_tokens > MAX_NEW_BYTES {
            bail!("max_tokens exceeds {MAX_NEW_BYTES}");
        }
        if !request.temperature.is_finite()
            || request.temperature < 0.0
            || !request.top_p.is_finite()
            || request.top_p <= 0.0
            || request.top_p > 1.0
        {
            bail!("temperature must be finite and nonnegative; top_p must be in (0, 1]");
        }
        let seed = 0x9E37_79B9_7F4A_7C15;
        let (prompt, generated_text, stopped) = match backend {
            Backend::Count(model) => {
                // The HTTP count backend has no chat template either. A single user message
                // is a plain completion prompt; never silently flatten a multi-turn conversation.
                if request.messages.len() != 1 || request.messages[0].role != "user" {
                    bail!("a count model accepts one user completion prompt, not chat history");
                }
                let prompt = request.messages[0].content.clone();
                let params = SampleParams {
                    max_tokens: request.max_tokens,
                    temperature: request.temperature,
                    top_p: request.top_p,
                    seed,
                };
                let mut bytes = Vec::new();
                generate_bytes(model, prompt.as_bytes(), &params, |b| {
                    bytes.push(b);
                    true
                });
                (prompt, String::from_utf8_lossy(&bytes).into_owned(), false)
            }
            Backend::Neural(engine) => {
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .context("checkpoint tokenizer missing")?;
                let messages: Vec<(String, String)> = request
                    .messages
                    .iter()
                    .map(|m| (m.role.clone(), m.content.clone()))
                    .collect();
                let prompt = render_chat_prompt(
                    &messages,
                    std::env::var_os("SERVEFOLD_NOTHINK").is_some(),
                    ChatDialect::detect(tokenizer),
                );
                let params = GenParams {
                    max_tokens: request.max_tokens,
                    temperature: request.temperature,
                    top_p: request.top_p,
                    seed,
                    eos: tokenizer.eos_id(),
                    ..GenParams::default()
                };
                let tokens = engine.generate(&tokenizer.encode(&prompt), &params);
                let stopped = params.eos.is_some() && tokens.last().copied() == params.eos;
                let visible = if stopped {
                    &tokens[..tokens.len() - 1]
                } else {
                    &tokens[..]
                };
                (prompt, tokenizer.decode(visible), stopped)
            }
        };
        Ok(InferenceResponse {
            request_id: request.request_id.clone(),
            full_text: format!("{prompt}{generated_text}"),
            generated_text,
            finish_reason: Some(if stopped { "stop" } else { "length" }.into()),
        })
    }

    pub fn shutdown(&mut self) -> Result<()> {
        self.backend = None;
        self.tokenizer = None;
        Ok(())
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }
    pub fn engine_id(&self) -> &str {
        &self.engine_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatMessage;

    #[test]
    fn node_creation_and_uninitialized_refusal() {
        let node = InferenceNode::new("local-checkpoint".into());
        assert_eq!(node.model_name(), "local-checkpoint");
        let request = InferenceRequest {
            request_id: "test".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "Hello".into(),
            }],
            max_tokens: 10,
            temperature: 0.0,
            top_p: 1.0,
            stream: false,
        };
        assert!(node
            .inference(&request)
            .unwrap_err()
            .to_string()
            .contains("not initialized"));
    }

    #[test]
    fn node_ids_are_distinct() {
        assert_ne!(
            InferenceNode::new("x".into()).engine_id(),
            InferenceNode::new("x".into()).engine_id()
        );
    }

    #[test]
    fn model_id_is_not_silently_downloaded_or_substituted() {
        let mut node = InferenceNode::new("no-such-peregrine-checkpoint".into());
        assert!(node
            .initialize()
            .unwrap_err()
            .to_string()
            .contains("local model directory"));
    }
}
