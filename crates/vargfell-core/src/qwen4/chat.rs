//! Qwen4 chat encoding (port of encoding_qwen4.py, text-only) and the output
//! parser that splits `<think>` reasoning from the answer.
//!
//!   <|im_start|>system\nReasoning effort is set to {e}.<|im_end|>\n
//!   <|im_start|>user\n{text}<|im_end|>\n
//!   <|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n
//!   ...
//!   <|im_start|>assistant\n<think>            (+ "</think>" when effort is off)

use super::tokenizer::Qwen4Tokenizer;
use crate::chat::{Event, Message};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

/// Qwen4's reasoning efforts are xhigh / high / low / off.
pub fn normalize_effort(e: &str, think: bool) -> &'static str {
    if !think {
        return "off";
    }
    match e {
        "off" | "none" | "no" => "off",
        "low" | "minimal" => "low",
        "xhigh" | "max" => "xhigh",
        _ => "high", // medium / high / default
    }
}

/// Render and tokenize a conversation. `reuse` may give the exact generated
/// body tokens of the last assistant message (so the prompt keeps the cached prefix).
pub fn encode(tok: &Qwen4Tokenizer, msgs: &[Message], effort: &str, add_generation_prompt: bool, reuse: Option<(usize, &[u32])>) -> Vec<u32> {
    let mut out = Vec::new();
    let sp = |out: &mut Vec<u32>, s: &str| tok.encode_special(s, out);
    let dt = |out: &mut Vec<u32>, s: &str| tok.encode_ordinary(s, out);
    // effort instruction first (its own system turn)
    sp(&mut out, &format!("{IM_START}system\n"));
    dt(&mut out, &format!("Reasoning effort is set to {effort}."));
    sp(&mut out, &format!("{IM_END}\n"));
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" | "developer" => {
                sp(&mut out, &format!("{IM_START}system\n"));
                dt(&mut out, &m.content);
                sp(&mut out, &format!("{IM_END}\n"));
            }
            "user" => {
                sp(&mut out, &format!("{IM_START}user\n"));
                dt(&mut out, &m.content);
                sp(&mut out, &format!("{IM_END}\n"));
            }
            "tool" => {
                sp(&mut out, &format!("{IM_START}tool\n"));
                dt(&mut out, &m.content);
                sp(&mut out, &format!("\n{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut out, &format!("{IM_START}assistant\n"));
                if let Some((ri, toks)) = reuse {
                    if ri == i {
                        out.extend_from_slice(toks);
                        sp(&mut out, &format!("{IM_END}\n"));
                        continue;
                    }
                }
                sp(&mut out, THINK_O);
                dt(&mut out, m.reasoning.trim());
                sp(&mut out, THINK_C);
                dt(&mut out, m.content.trim());
                sp(&mut out, IM_END);
                sp(&mut out, "\n");
            }
            _ => {}
        }
    }
    if add_generation_prompt {
        sp(&mut out, &format!("{IM_START}assistant\n"));
        sp(&mut out, THINK_O);
        if effort == "off" {
            sp(&mut out, THINK_C);
        }
    }
    out
}

/// Splits generated text into reasoning ("self") and answer ("user") channels,
/// emitting the same events as the Glimmer parser so the server/app need no change.
pub struct Q4Parser {
    in_think: bool,
    started: bool,
    end: bool,
}

impl Q4Parser {
    pub fn new(thinking: bool) -> Q4Parser {
        Q4Parser { in_think: thinking, started: false, end: false }
    }
    pub fn feed(&mut self, text: &str, special: bool) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.end {
            return ev;
        }
        if !self.started {
            self.started = true;
            ev.push(Event::ChannelStart(if self.in_think { "self".into() } else { "user".into() }));
        }
        if special {
            match text {
                THINK_C => {
                    if self.in_think {
                        self.in_think = false;
                        ev.push(Event::ChannelStart("user".into()));
                    }
                }
                THINK_O => {}
                IM_END | "<|endoftext|>" => {
                    self.end = true;
                    ev.push(Event::End);
                }
                _ => {}
            }
            return ev;
        }
        if !text.is_empty() {
            ev.push(Event::Text { channel: if self.in_think { "self".into() } else { "user".into() }, text: text.to_string() });
        }
        ev
    }
}
