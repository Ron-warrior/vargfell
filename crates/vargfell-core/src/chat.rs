//! Chat types shared by the engine, the CLI and the HTTP server. The Qwen4
//! prompt encoding and output parser live in `qwen4/chat.rs`.

#[derive(Clone, Debug, Default)]
pub struct Message {
    pub role: String, // system | user | assistant | tool
    pub content: String,
    /// an earlier assistant turn's reasoning, if the client sends it back
    pub reasoning: String,
}

pub struct ChatOptions {
    pub reasoning_effort: String, // off | low | high | xhigh (medium maps to high)
    /// false: skip the reasoning block and answer directly ("thinking off")
    pub think: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions { reasoning_effort: "high".into(), think: true }
    }
}

/// Streamed output, split by channel.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// text for a channel: "self" (reasoning) or "user" (the answer)
    Text { channel: String, text: String },
    ChannelStart(String),
    End,
}
