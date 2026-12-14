//! The ZAYA chat template, rendered natively, and the item's scored prompts.
//!
//! The template is the checkpoint's own `chat_template.jinja` reduced to the one shape this
//! benchmark uses — one user message, no system message, no tools, `add_generation_prompt` — and
//! the reduction is asserted against the two token counts the BF16 smoke measured with
//! `apply_chat_template` (38 and 35 prompt tokens). With `enable_thinking = false` the generation
//! prompt ends in an empty `<think>` block; the answer that follows is the whole visible output.

/// The rendered prompt for one user message, exactly as the template renders it.
///
/// With no system message the Jinja still defines `system_message = ""` (Jinja2 `if` blocks
/// do not scope), so it emits an EMPTY system turn — `<|im_start|>system\n<|im_end|>\n` —
/// between `<bos>` and the user turn. Verified id-for-id against the reference tokenizer at
/// 02:33Z: this render is 38 tokens for the arithmetic prompt and the native ids equal HF's.
pub fn render_chat(user: &str, enable_thinking: bool) -> String {
    let mut s = String::with_capacity(user.len() + 128);
    s.push_str("<bos>");
    s.push_str("<|im_start|>system\n<|im_end|>\n");
    s.push_str("<|im_start|>user\n");
    s.push_str(user);
    s.push_str("<|im_end|>\n");
    s.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        s.push_str("<think>\n");
    } else {
        s.push_str("<think>\n</think>\n\n");
    }
    s
}

/// The visible part of a model answer: a leading `<think>…</think>` block is dropped (thinking is
/// off here, so the block would only appear if the model opened one anyway), then whitespace.
pub fn visible(answer: &str) -> String {
    let a = answer.trim_start_matches(['\n', '\r', ' ', '\t']);
    if let Some(rest) = a.strip_prefix("<think>") {
        if let Some(close) = rest.find("</think>") {
            return rest[close + "</think>".len()..].trim().to_string();
        }
        return String::new();
    }
    a.trim().to_string()
}

/// One chat message as the endpoint reads it (role + text; no parts, no tools).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// The rendered prompt for a whole conversation, under the same reduction of the template: an
/// optional leading system message — or, when there is none, the template's EMPTY system turn —
/// then the turns in order (an assistant turn whose content carries no `<think>` markers gets an
/// empty think block, and is trimmed, as the Jinja does; a user turn is verbatim), then the
/// generation prompt. Refused by name: an empty conversation, a `tool` turn, any other role.
/// A single user message renders exactly as [`render_chat`].
pub fn render_conversation(msgs: &[ChatMessage], thinking: bool) -> Result<String, String> {
    let Some((first, rest)) = msgs.split_first() else {
        return Err("the conversation is empty".into());
    };
    let mut s = String::with_capacity(256 + msgs.iter().map(|m| m.content.len()).sum::<usize>());
    s.push_str("<bos>");
    let rest = if first.role == "system" {
        s.push_str("<|im_start|>system\n");
        s.push_str(&first.content);
        s.push_str("<|im_end|>\n");
        rest
    } else {
        s.push_str("<|im_start|>system\n<|im_end|>\n");
        msgs
    };
    for m in rest {
        match m.role.as_str() {
            "user" | "system" => {
                s.push_str("<|im_start|>");
                s.push_str(&m.role);
                s.push('\n');
                s.push_str(&m.content);
                s.push_str("<|im_end|>\n");
            }
            "assistant" => {
                s.push_str("<|im_start|>assistant\n");
                let c = m.content.trim();
                if !c.contains("<think>") && !c.contains("</think>") {
                    s.push_str("<think>\n</think>\n\n");
                }
                s.push_str(c);
                s.push_str("<|im_end|>\n");
            }
            other => return Err(format!("role '{other}' is not in this template reduction")),
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n</think>\n\n"
    });
    Ok(s)
}

/// The byte range of the FIRST complete JSON value in `text`, as the endpoint's JSON mode reads
/// it: leading whitespace and ONE leading code-fence line (```json …) are skipped, then from the
/// first `{` or `[` the brackets are balanced outside string literals (backslash escapes
/// honoured). `None` while no value is complete.
pub fn first_json_value(text: &str) -> Option<std::ops::Range<usize>> {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if text[i..].starts_with("```") {
        let nl = text[i..].find('\n')?;
        i += nl + 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
    }
    let (open, close) = match b.get(i)? {
        b'{' => (b'{', b'}'),
        b'[' => (b'[', b']'),
        _ => return None,
    };
    let start = i;
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    while i < b.len() {
        let c = b[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
        } else {
            match c {
                b'"' => in_str = true,
                o if o == open => depth += 1,
                cl if cl == close => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(start..i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// What a scored prompt expects.
#[derive(Clone, Debug)]
pub enum Expect {
    /// The whole visible answer must parse as exactly this JSON value.
    Json(serde_json::Value),
    /// One JSON object with a `code` string that defines `add(a, b)` returning `a + b`, and
    /// nothing else.
    AddFunction,
}

#[derive(Clone, Debug)]
pub struct Scored {
    pub name: &'static str,
    pub user: String,
    pub expect: Expect,
}

/// The arithmetic prompt of the BF16 smoke, unchanged.
pub const ARITHMETIC_USER: &str =
    "What is 17 plus 25? Return only one JSON object with integer field answer.";
/// The format prompt of the BF16 smoke, unchanged.
pub const FORMAT_USER: &str =
    "Reverse the three letters ABC. Return only one JSON object with one string field answer.";
/// The coding prompt: one strict single-object JSON answer carrying a function.
pub const CODING_USER: &str =
    "Write a Python function `add(a, b)` that returns the sum of `a` and \
`b`. Return only one JSON object with one string field `code` holding the function's source text.";

pub fn scored_prompts() -> Vec<Scored> {
    vec![
        Scored {
            name: "arithmetic",
            user: ARITHMETIC_USER.into(),
            expect: Expect::Json(serde_json::json!({"answer": 42})),
        },
        Scored {
            name: "format",
            user: FORMAT_USER.into(),
            expect: Expect::Json(serde_json::json!({"answer": "CBA"})),
        },
        Scored {
            name: "coding",
            user: CODING_USER.into(),
            expect: Expect::AddFunction,
        },
    ]
}

/// Prompt-token counts the BF16 smoke measured for the first two prompts through
/// `apply_chat_template` — the native template + tokenizer must reproduce them.
pub const KNOWN_PROMPT_TOKENS: [(&str, usize); 2] = [("arithmetic", 38), ("format", 35)];

fn _normalize_code(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Does `code` define (only) `add(a, b)` returning `a + b`? Whitespace-insensitive; refuses
/// anything that is not that one function (imports, lambdas, a second def, any other return).
pub fn is_add_function(code: &str) -> bool {
    let n: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    n.contains("defadd(a,b):")
        && n.contains("returna+b")
        && !n.contains("import")
        && !n.contains("lambda")
        && n.matches("def").count() == 1
        && n.matches("return").count() == 1
}

/// The strict score of one visible answer, with a diagnostic.
pub fn score(answer_visible: &str, expect: &Expect) -> (bool, String) {
    match expect {
        Expect::Json(want) => {
            let v: Result<serde_json::Value, _> = serde_json::from_str(answer_visible);
            match v {
                Ok(got) if &got == want => (true, "exact JSON match".into()),
                Ok(got) => (false, format!("JSON parsed but differs: {got}")),
                Err(e) => (false, format!("not a single JSON value: {e}")),
            }
        }
        Expect::AddFunction => match serde_json::from_str::<serde_json::Value>(answer_visible) {
            Ok(serde_json::Value::Object(m)) if m.len() == 1 && m.contains_key("code") => {
                match m["code"].as_str() {
                    Some(code) if is_add_function(code) => {
                        (true, "one object with a correct add(a, b)".into())
                    }
                    Some(code) => (false, format!("one object, code is not add(a, b): {code}")),
                    None => (false, "one object, `code` is not a string".into()),
                }
            }
            Ok(other) => (false, format!("not one object with `code`: {other}")),
            Err(e) => (false, format!("not a single JSON value: {e}")),
        },
    }
}

/// The lenient read, for the diagnostic only: the first JSON value anywhere in the answer
/// (after a code fence or prose) and whether IT matches. Never counted as the strict score.
pub fn lenient_json(answer_visible: &str) -> Option<serde_json::Value> {
    let starts = answer_visible.match_indices(['{', '[']).map(|(i, _)| i);
    for i in starts {
        let mut dec = serde_json::Deserializer::from_str(&answer_visible[i..])
            .into_iter::<serde_json::Value>();
        if let Some(Ok(v)) = dec.next() {
            return Some(v);
        }
    }
    None
}

/// Public-domain filler for the long prompts: deterministic, no user data, ordinary English
/// prose about computing. Enough sentences to pass 2K tokens when cycled.
pub const FILLER: &str = "The compiler translates the program into instructions the processor can \
execute directly. A cache keeps recently used data close to the core so that repeated reads do not \
travel to main memory. When two processors update the same line at once, a coherence protocol \
decides which write happened first. Virtual memory gives every process its own address space and \
maps pages to physical frames on demand. A page fault occurs when a process touches a page that is \
not resident, and the operating system fetches it before the instruction can continue. Throughput \
measures how much work finishes in a unit of time, while latency measures the delay before a single \
request completes. Pipelining overlaps the stages of successive instructions so that several are in \
flight at once. A branch predictor guesses which way a conditional jump will go, because a wrong \
guess discards the work that followed it. Registers are the fastest storage on the chip and hold the \
values that the current instruction is using. Floating point arithmetic approximates real numbers \
with a sign, an exponent and a mantissa, and rounds every result to that precision. Numerical \
libraries choose the order of their additions carefully, because changing the order changes the \
rounding and sometimes the answer. Sorting can be done in time proportional to n log n by dividing \
the input, sorting each half and merging the results. A hash table finds a record in constant time \
on average by computing an index from its key. Linked lists trade the constant time access of an \
array for cheap insertion at a known position. Recursive solutions express a problem in terms of a \
smaller instance of the same problem and a base case that ends the recursion. Dynamic programming \
stores the answers to subproblems so that each is solved once instead of many times. Graphs model \
networks of relationships, and a breadth first search visits every node at distance k before any at \
distance k plus one. Compression removes repetition from data; a code that is shorter for frequent \
symbols and longer for rare ones approaches the entropy limit. Error correcting codes add enough \
redundancy that a receiver can recover from a bounded number of flipped bits. Cryptographic hashes \
produce a short digest that changes unpredictably when any input bit changes. Public key systems \
let two parties agree on a secret over a channel that anyone can listen to. Machine learning models \
are functions with many adjustable parameters, fitted to examples by following the gradient of a loss. \
Training a large model takes many passes over the data and careful control of the learning rate. \
Inference is the trained model applied to a new input, and its cost is dominated by reading the \
parameters from memory. Quantization stores each parameter in fewer bits so that more of the model \
fits in a given amount of memory. The smallest useful unit of text for a language model is a token, \
and a vocabulary maps each token to an integer identifier. Attention lets a position gather \
information from every other position it is allowed to see. A causal mask prevents a position from \
looking at tokens that come later in the sequence. Decoding one token at a time is bandwidth bound, \
because every parameter is read once per token and little arithmetic is done with each. Prefill \
processes a whole prompt at once and is compute bound, because each parameter is reused across many \
positions.";

/// A user message of roughly `target` prompt tokens (post-template) ending in `question`: the
/// filler is cut at sentence boundaries and then padded one word at a time until the next word
/// would pass the target. Returns the message and its exact prompt-token count.
pub fn long_prompt(
    tok: &crate::serve::Tokenizer,
    target: usize,
    question: &str,
) -> (String, usize) {
    let sentences: Vec<&str> = FILLER
        .split('.')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let count = |user: &str| tok.encode(&render_chat(user, false)).len();
    // Whole sentences until the next one would pass the target.
    let mut used: Vec<&str> = Vec::new();
    loop {
        let cand_len = used.len() + 1;
        let user = sentences
            .iter()
            .cycle()
            .take(cand_len)
            .map(|s| format!("{s}."))
            .collect::<String>()
            + "\n\n"
            + question;
        if count(&user) > target || cand_len > 400 {
            break;
        }
        used.push(sentences[(cand_len - 1) % sentences.len()]);
    }
    let mut user = used.iter().map(|s| format!("{s}.")).collect::<String>();
    user.push_str("\n\n");
    user.push_str(question);
    // Pad one word at a time, from the start of the filler, before the question; stop BEFORE a
    // word would pass the target (a word can be two tokens).
    let words: Vec<&str> = FILLER.split_whitespace().collect();
    let mut wi = 0usize;
    loop {
        let n = count(&user);
        if n >= target || wi >= words.len() {
            return (user, n);
        }
        let cut = user.rfind("\n\n").unwrap_or(user.len());
        let cand = format!("{} {}{}", &user[..cut], words[wi], &user[cut..]);
        if count(&cand) > target {
            return (user, n);
        }
        user = cand;
        wi += 1;
    }
}
