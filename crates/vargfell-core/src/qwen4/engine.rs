//! Qwen4 generation loop with the model's own MTP head as a lossless drafter.
//!
//! Each step the MTP head proposes up to `draft_max` tokens; one target pass
//! scores the sampled token plus the drafts, and a draft is kept only if the
//! target would have produced it (greedy: equal argmax; sampling: rejection
//! sampling against the MTP distribution). The recurrent
//! (DeltaNet) state is snapshotted per verified position so rejected drafts are
//! rolled back exactly.

use super::chat::{self as qchat, Q4Parser};
use super::model::{Model, MtpState, State};
use super::tokenizer::{Qwen4Tokenizer, Utf8Stream};
use crate::chat::{ChatOptions, Event, Message};
use crate::engine::{GenParams, Stats};
use crate::sampler::Sampler;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const PREFILL_CHUNK: usize = 512;

pub struct Q4Engine {
    pub model: Model,
    pub tok: Qwen4Tokenizer,
    pub st: State,
    pub ms: MtpState,
    pub ctx: Vec<u32>,
    /// main-model residual rows whose MTP pair has not been run yet (positions ms.len..)
    pending_h: Vec<f32>,
    pub draft_max: usize,
    pub max_ctx: usize,
    stop_ids: Vec<u32>,
    pub session: String,
    pub session_dir: Option<PathBuf>,
    last_reply: Option<(String, String, Vec<u32>)>,
}

impl Q4Engine {
    pub fn new(model: Model, tok: Qwen4Tokenizer, max_ctx: usize) -> Q4Engine {
        let st = State::new(&model.cfg);
        let stop_ids = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.special(s)).collect();
        Q4Engine {
            model,
            tok,
            st,
            ms: MtpState::default(),
            ctx: Vec::new(),
            pending_h: Vec::new(),
            draft_max: 2,
            max_ctx,
            stop_ids,
            session: String::new(),
            session_dir: None,
            last_reply: None,
        }
    }

    fn reset(&mut self) {
        self.st.clear();
        self.ms = MtpState::default();
        self.ctx.clear();
        self.pending_h.clear();
    }

    pub fn render(&self, msgs: &[Message], opt: &ChatOptions) -> Vec<u32> {
        let effort = qchat::normalize_effort(&opt.reasoning_effort, opt.think);
        // reuse the exact generated tokens of the last reply when the client echoes it back
        let mut reuse = None;
        if let Some((r, c, toks)) = &self.last_reply {
            if let Some(i) = msgs.iter().rposition(|m| m.role == "assistant") {
                if msgs[i].content.trim() == c.trim() && msgs[i].reasoning.trim() == r.trim() && !toks.is_empty() {
                    reuse = Some((i, toks.as_slice()));
                }
            }
        }
        qchat::encode(&self.tok, msgs, effort, true, reuse)
    }

    pub fn switch_session(&mut self, id: &str) {
        if id == self.session {
            return;
        }
        if !self.session.is_empty() && self.ctx.len() > 64 {
            if let Some(p) = self.session_path(&self.session.clone()) {
                let _ = self.save_state(&p);
            }
        }
        self.session = id.to_string();
        if let Some(p) = self.session_path(id) {
            if self.load_state(&p).is_err() {
                // keep whatever is cached: a common prefix may still match
            }
        }
    }
    pub fn forget_session(&mut self, id: &str) {
        if let Some(p) = self.session_path(id) {
            let _ = std::fs::remove_file(p);
        }
    }
    fn session_path(&self, id: &str) -> Option<PathBuf> {
        let id: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(64).collect();
        self.session_dir.as_ref().map(|d| d.join(format!("{id}.q4kv")))
    }
    fn save_state(&self, p: &Path) -> std::io::Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = p.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
        super::persist::save(&mut w, &self.ctx, &self.st, &self.ms, &self.pending_h)?;
        drop(w);
        std::fs::rename(tmp, p)
    }
    fn load_state(&mut self, p: &Path) -> std::io::Result<()> {
        let mut r = std::io::BufReader::with_capacity(8 << 20, std::fs::File::open(p)?);
        let (ctx, st, ms, ph) = super::persist::load(&mut r, &self.model.cfg)?;
        self.ctx = ctx;
        self.st = st;
        self.ms = ms;
        self.pending_h = ph;
        Ok(())
    }

    /// Run MTP pairs for every pending main position except the newest
    /// (whose next token is not known yet).
    fn mtp_catch_up(&mut self, keep_last: bool) {
        if self.model.mtp.is_none() || self.draft_max == 0 {
            self.pending_h.clear();
            return;
        }
        let hd = self.model.cfg.hcd();
        let n = self.pending_h.len() / hd;
        let run = if keep_last { n.saturating_sub(1) } else { n };
        if run == 0 {
            return;
        }
        let p0 = self.ms.base + self.ms.len;
        let toks: Vec<u32> = (0..run).map(|i| self.ctx[p0 + i + 1]).collect();
        let _ = self.model.mtp_forward(&mut self.ms, &self.pending_h[..run * hd], &toks, 0);
        self.pending_h.drain(..run * hd);
    }

    fn prefill(&mut self, prompt: &[u32], stats: &mut Stats, on_progress: &mut dyn FnMut(usize, usize)) -> Vec<f32> {
        let common = self.ctx.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        if common < self.ctx.len() {
            if common > 0 && self.st.can_rewind_to(common) {
                self.st.truncate(common, self.model.cfg.idx_ratio);
                self.ctx.truncate(common);
                // the MTP head restarts its own (short) cache here; drafts stay proposals
                self.ms = MtpState { base: common, ..Default::default() };
                self.pending_h.clear();
            } else {
                self.reset();
            }
        }
        let start = self.ctx.len();
        stats.reused_tokens = start;
        let t0 = Instant::now();
        let hd = self.model.cfg.hcd();
        let mut logits = Vec::new();
        let mut pos = start;
        while pos < prompt.len() {
            let end = (pos + PREFILL_CHUNK).min(prompt.len());
            let last = end == prompt.len();
            let o = self.model.forward(&mut self.st, &prompt[pos..end], if last { 1 } else { 0 }, false);
            self.ctx.extend_from_slice(&prompt[pos..end]);
            if self.model.mtp.is_some() && self.draft_max > 0 && self.ms.base + self.ms.len + self.pending_h.len() / hd == pos {
                self.pending_h.extend_from_slice(&o.hidden);
                self.mtp_catch_up(true);
            }
            pos = end;
            on_progress(pos - start, prompt.len() - start);
            if last {
                logits = o.logits;
            }
        }
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        logits
    }

    pub fn chat(
        &mut self,
        msgs: &[Message],
        opt: &ChatOptions,
        params: &GenParams,
        cancel: &AtomicBool,
        on_prefill: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(&Event, &Stats) -> bool,
    ) -> Stats {
        crate::cpu::pin_current_to_big();
        let effort = qchat::normalize_effort(&opt.reasoning_effort, opt.think);
        let prompt = self.render(msgs, opt);
        let mut stats = Stats { prompt_tokens: prompt.len(), ..Default::default() };
        let vocab = self.model.cfg.vocab;
        let fwd0 = self.model.fwd_ns.load(Ordering::Relaxed);
        let io0 = self.model.store.read_ns.load(Ordering::Relaxed);
        let mut logits = self.prefill(&prompt, &mut stats, on_prefill);
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut parser = Q4Parser::new(effort != "off");
        let mut utf8 = Utf8Stream::default();
        let gen_start = self.ctx.len();
        // the reply as the template renders it: everything after "<|im_start|>assistant\n"
        let prefill_tail: Vec<u32> = {
            let mut v = Vec::new();
            self.tok.encode_special(qchat::THINK_O, &mut v);
            if effort == "off" {
                self.tok.encode_special(qchat::THINK_C, &mut v);
            }
            v
        };
        let t0 = Instant::now();
        let mut said_r = String::new();
        let mut said_c = String::new();
        let mut next = sampler.sample(&logits[..vocab]);
        logits.clear();
        let hd = self.model.cfg.hcd();
        loop {
            if self.emit_token(next, &mut parser, &mut utf8, &mut said_r, &mut said_c, &stats, emit) {
                break;
            }
            stats.gen_tokens += 1;
            stats.gen_secs = t0.elapsed().as_secs_f64();
            if stats.gen_tokens >= params.max_new || cancel.load(Ordering::Relaxed) || self.ctx.len() + 2 + self.draft_max >= self.max_ctx {
                break;
            }
            // ---- draft with the MTP head
            let td = Instant::now();
            let mut drafts: Vec<u32> = Vec::new();
            let mut qd: Vec<Vec<(u32, f32)>> = Vec::new();
            if self.model.mtp.is_some() && self.draft_max > 0 && self.ms.base + self.ms.len + self.pending_h.len() / hd == self.ctx.len() {
                // pairs (h_t, x_{t+1}) for all pending positions; the last uses `next`
                let n = self.pending_h.len() / hd;
                let p0 = self.ms.base + self.ms.len;
                let toks: Vec<u32> = (0..n).map(|i| if p0 + i + 1 < self.ctx.len() { self.ctx[p0 + i + 1] } else { next }).collect();
                let true_len = self.ms.len + n;
                let mut o = self.model.mtp_forward(&mut self.ms, &self.pending_h, &toks, 1);
                self.pending_h.clear();
                for k in 0..self.draft_max {
                    let d = sampler.dist(&o.logits[..vocab]);
                    let tok = sampler.pick(&d);
                    drafts.push(tok);
                    qd.push(d);
                    if k + 1 == self.draft_max {
                        break;
                    }
                    let last = o.hidden[(o.hidden.len() / hd - 1) * hd..].to_vec();
                    o = self.model.mtp_forward(&mut self.ms, &last, &[tok], 1);
                }
                self.model.mtp_truncate(&mut self.ms, true_len);
            }
            stats.draft_secs += td.elapsed().as_secs_f64();
            // ---- verify
            let mut input = vec![next];
            input.extend_from_slice(&drafts);
            let base = self.st.len;
            let f = self.model.forward(&mut self.st, &input, input.len(), drafts.len() > 0);
            stats.passes += 1;
            stats.drafted += drafts.len();
            self.ctx.push(next);
            let mut accepted = 0;
            let mut follow = 0u32;
            let mut stop = false;
            for i in 0..input.len() {
                let row = &f.logits[i * vocab..(i + 1) * vocab];
                let (ok, tok) = if i < drafts.len() {
                    if sampler.greedy() {
                        let s = sampler.sample(row);
                        (s == drafts[i], s)
                    } else {
                        let p = sampler.dist(row);
                        let d = drafts[i];
                        let pd = p.iter().find(|x| x.0 == d).map(|x| x.1).unwrap_or(0.0);
                        let qv = qd[i].iter().find(|x| x.0 == d).map(|x| x.1).unwrap_or(0.0).max(1e-12);
                        if sampler.uniform() * qv < pd {
                            (true, d)
                        } else {
                            let mut resid: Vec<(u32, f32)> = p
                                .iter()
                                .map(|&(t, pt)| (t, (pt - qd[i].iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or(0.0)).max(0.0)))
                                .filter(|x| x.1 > 0.0)
                                .collect();
                            if resid.is_empty() {
                                resid = p;
                            }
                            (false, sampler.pick(&resid))
                        }
                    }
                } else {
                    (false, sampler.sample(row))
                };
                if ok {
                    accepted += 1;
                    self.ctx.push(tok);
                    if self.emit_token(tok, &mut parser, &mut utf8, &mut said_r, &mut said_c, &stats, emit) {
                        stop = true;
                        break;
                    }
                    stats.gen_tokens += 1;
                    if stats.gen_tokens >= params.max_new {
                        stop = true;
                        break;
                    }
                } else {
                    follow = tok;
                    break;
                }
            }
            stats.accepted += accepted;
            let keep = base + 1 + accepted;
            if keep < self.st.len {
                self.st.truncate(keep, self.model.cfg.idx_ratio);
            }
            for l in self.st.lin.iter_mut() {
                l.snaps.clear();
            }
            if self.model.mtp.is_some() && self.draft_max > 0 {
                self.pending_h.extend_from_slice(&f.hidden[..(1 + accepted) * hd]);
            }
            if stop {
                break;
            }
            next = follow;
        }
        stats.gen_secs = t0.elapsed().as_secs_f64();
        let mut body = prefill_tail;
        body.extend_from_slice(self.ctx.get(gen_start..).unwrap_or(&[]));
        while body.last().map(|t| self.stop_ids.contains(t)).unwrap_or(false) {
            body.pop();
        }
        self.last_reply = Some((said_r, said_c, body));
        stats.fwd_secs = (self.model.fwd_ns.load(Ordering::Relaxed) - fwd0) as f64 / 1e9;
        stats.io_wait_secs = (self.model.store.read_ns.load(Ordering::Relaxed) - io0) as f64 / 1e9;
        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_token(&self, id: u32, parser: &mut Q4Parser, utf8: &mut Utf8Stream, said_r: &mut String, said_c: &mut String, stats: &Stats, emit: &mut dyn FnMut(&Event, &Stats) -> bool) -> bool {
        let special = self.tok.is_special(id);
        let text = if special { String::from_utf8_lossy(self.tok.token_bytes(id)).into_owned() } else { utf8.push(self.tok.token_bytes(id)) };
        let mut stop = self.stop_ids.contains(&id);
        for e in parser.feed(&text, special) {
            if let Event::Text { channel, text } = &e {
                if channel == "self" {
                    said_r.push_str(text);
                } else {
                    said_c.push_str(text);
                }
            }
            if e == Event::End {
                stop = true;
            }
            if !emit(&e, stats) {
                stop = true;
            }
        }
        stop
    }
}

impl Q4Engine {
    /// Model id reported by the server (`/v1/models`, chunk `model` fields).
    pub const MODEL_NAME: &'static str = "qwen4_35b_a3b";

    /// What the app's status / Speed panel shows about memory placement.
    pub fn plan_json(&self, threads: usize) -> serde_json::Value {
        let s = &self.model.store;
        let (cb, cn, hits, misses) = s.cache_stats();
        serde_json::json!({
            "family": "qwen4",
            "core_gb": s.core_bytes() as f64 / 1e9,
            "expert_cache_gb": cb as f64 / 1e9, "experts_cached": cn,
            "expert_hit_rate": if hits + misses > 0 { hits as f64 / (hits + misses) as f64 } else { 0.0 },
            "drafter": self.model.mtp.is_some() && self.draft_max > 0, "draft_max": self.draft_max,
            "summary": format!("Qwen4-35B-A3B: {:.2} GB resident + {:.2} GB expert cache", s.core_bytes() as f64 / 1e9, cb as f64 / 1e9),
            "cpu": crate::cpu::describe(), "threads": threads,
        })
    }
}
