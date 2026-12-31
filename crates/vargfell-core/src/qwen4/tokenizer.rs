//! Qwen4 tokenizer: tiktoken BPE (tiktoken.model) with Qwen's pre-tokenizer
//! regex, 276 special/reserved ids above the 248044 base tokens, and the
//! segment rule of encoding_qwen4.py: control tokens are recognised only in
//! scaffolding segments, never inside message text.

use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

pub const PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Qwen4Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>, // id -> bytes (specials: their text)
    pub n_base: usize,
    pub specials: HashMap<String, u32>,
    special_list: Vec<(String, u32)>, // longest first
    re: Regex,
}

fn b64(s: &str) -> Vec<u8> {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut val = [255u8; 256];
    for (i, &c) in T.iter().enumerate() {
        val[c as usize] = i as u8;
    }
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for c in s.bytes() {
        if c == b'=' {
            break;
        }
        let v = val[c as usize];
        if v == 255 {
            continue;
        }
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

impl Qwen4Tokenizer {
    /// `dir` holds tiktoken.model and tokenizer_config.json.
    pub fn from_dir(dir: &Path) -> Result<Qwen4Tokenizer, String> {
        let txt = std::fs::read_to_string(dir.join("tiktoken.model")).map_err(|e| format!("tiktoken.model: {e}"))?;
        let mut ranks = HashMap::new();
        let mut bytes: Vec<Vec<u8>> = Vec::new();
        for line in txt.lines() {
            let mut it = line.split_whitespace();
            let (Some(tok), Some(r)) = (it.next(), it.next()) else { continue };
            let r: u32 = r.parse().map_err(|_| "bad rank")?;
            let b = b64(tok);
            if bytes.len() <= r as usize {
                bytes.resize(r as usize + 1, Vec::new());
            }
            bytes[r as usize] = b.clone();
            ranks.insert(b, r);
        }
        let n_base = bytes.len();
        let mut specials = HashMap::new();
        let cfg: serde_json::Value = std::fs::read(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(serde_json::json!({}));
        let known: HashMap<u32, String> = cfg["added_tokens_decoder"]
            .as_object()
            .map(|o| o.iter().filter_map(|(k, v)| Some((k.parse().ok()?, v["content"].as_str()?.to_string()))).collect())
            .unwrap_or_default();
        for id in n_base..n_base + 276 {
            let name = known.get(&(id as u32)).cloned().unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            bytes.push(name.as_bytes().to_vec());
            specials.insert(name, id as u32);
        }
        let mut special_list: Vec<(String, u32)> = specials.iter().map(|(k, v)| (k.clone(), *v)).collect();
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Qwen4Tokenizer { ranks, bytes, n_base, specials, special_list, re: Regex::new(PAT).map_err(|e| e.to_string())? })
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }
    pub fn special(&self, s: &str) -> Option<u32> {
        self.specials.get(s).copied()
    }
    pub fn is_special(&self, id: u32) -> bool {
        id as usize >= self.n_base
    }
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&r) = self.ranks.get(piece) {
            out.push(r);
            return;
        }
        // tiktoken byte_pair_merge: parts are boundaries; merge the lowest-rank pair
        let mut parts: Vec<(usize, u32)> = (0..=piece.len()).map(|i| (i, u32::MAX)).collect();
        let rank_of = |parts: &Vec<(usize, u32)>, i: usize| -> u32 {
            if i + 3 > parts.len() {
                return u32::MAX;
            }
            self.ranks.get(&piece[parts[i].0..parts[i + 2].0]).copied().unwrap_or(u32::MAX)
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = rank_of(&parts, i);
        }
        loop {
            if parts.len() <= 2 {
                break;
            }
            let mut min = (u32::MAX, 0usize);
            for (i, p) in parts[..parts.len() - 1].iter().enumerate() {
                if p.1 < min.0 {
                    min = (p.1, i);
                }
            }
            if min.0 == u32::MAX {
                break;
            }
            let i = min.1;
            parts.remove(i + 1);
            parts[i].1 = rank_of(&parts, i);
            if i > 0 {
                parts[i - 1].1 = rank_of(&parts, i - 1);
            }
        }
        for w in parts.windows(2) {
            let b = &piece[w[0].0..w[1].0];
            out.push(*self.ranks.get(b).expect("byte token missing"));
        }
    }

    /// Ordinary text: control-token strings are just text.
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text) {
            let m = match m {
                Ok(m) => m,
                Err(_) => break,
            };
            self.bpe(m.as_str().as_bytes(), out);
        }
    }

    /// Scaffolding text: control tokens are recognised.
    pub fn encode_special(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // earliest special occurrence (longest at a position)
            let mut best: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.special_list {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.map(|b| p < b.0 || (p == b.0 && s.len() > b.1)).unwrap_or(true) {
                        best = Some((p, s.len(), *id));
                    }
                }
            }
            match best {
                Some((p, l, id)) => {
                    self.encode_ordinary(&rest[..p], out);
                    out.push(id);
                    rest = &rest[p + l..];
                }
                None => {
                    self.encode_ordinary(rest, out);
                    break 'outer;
                }
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut v = Vec::new();
        self.encode_ordinary(text, &mut v);
        v
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend_from_slice(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Incremental UTF-8 assembler for streaming token output.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}
impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let ok = e.valid_up_to();
                let s = String::from_utf8_lossy(&self.pending[..ok]).into_owned();
                if e.error_len().is_some() {
                    // invalid sequence: emit lossy and reset
                    let s2 = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s2;
                }
                self.pending.drain(..ok);
                s
            }
        }
    }
}
