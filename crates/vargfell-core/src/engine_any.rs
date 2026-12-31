//! One handle for both model families so the server and the app don't care
//! which `.vgf` is loaded (vgf/1 = Muse Glimmer, vgf/2 = Qwen4).

use crate::chat::{ChatOptions, Event, Message};
use crate::engine::{Engine, GenParams, Stats};
use crate::qwen4::engine::Q4Engine;
use serde_json::{json, Value};
use std::sync::atomic::AtomicBool;

pub enum AnyEngine {
    Glimmer(Engine),
    Qwen4(Box<Q4Engine>),
}

impl AnyEngine {
    pub fn chat(
        &mut self,
        msgs: &[Message],
        opt: &ChatOptions,
        params: &GenParams,
        cancel: &AtomicBool,
        on_prefill: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(&Event, &Stats) -> bool,
    ) -> Stats {
        match self {
            AnyEngine::Glimmer(e) => e.chat(msgs, opt, params, cancel, on_prefill, emit),
            AnyEngine::Qwen4(e) => e.chat(msgs, opt, params, cancel, on_prefill, emit),
        }
    }
    pub fn switch_session(&mut self, id: &str) {
        match self {
            AnyEngine::Glimmer(e) => e.switch_session(id),
            AnyEngine::Qwen4(e) => e.switch_session(id),
        }
    }
    pub fn forget_session(&mut self, id: &str) {
        match self {
            AnyEngine::Glimmer(e) => e.forget_session(id),
            AnyEngine::Qwen4(e) => e.forget_session(id),
        }
    }
    pub fn model_name(&self) -> &'static str {
        match self {
            AnyEngine::Glimmer(_) => "glimmer_1_5",
            AnyEngine::Qwen4(_) => "qwen4_35b_a3b",
        }
    }
    /// What the app's status / Speed panel shows about memory placement.
    pub fn plan_json(&self, threads: usize) -> Value {
        match self {
            AnyEngine::Glimmer(e) => {
                let p = &e.model.store.plan;
                json!({
                    "family": "glimmer",
                    "layers_in_ram": p.pinned_count(), "layers_total": p.pinned.len(),
                    "streamed_gb_per_pass": p.streamed_bytes_per_pass() as f64 / 1e9,
                    "budget_gb": p.budget as f64 / 1e9, "summary": p.describe(),
                    "drafter": e.drafter.is_some(),
                    "drafter_gb": e.drafter.as_ref().map(|d| d.resident_bytes() as f64 / 1e9).unwrap_or(0.0),
                    "cpu": crate::cpu::describe(), "threads": threads,
                })
            }
            AnyEngine::Qwen4(e) => {
                let s = &e.model.store;
                let (cb, cn, hits, misses) = s.cache_stats();
                json!({
                    "family": "qwen4",
                    "core_gb": s.core_bytes() as f64 / 1e9,
                    "expert_cache_gb": cb as f64 / 1e9, "experts_cached": cn,
                    "expert_hit_rate": if hits + misses > 0 { hits as f64 / (hits + misses) as f64 } else { 0.0 },
                    "drafter": e.model.mtp.is_some() && e.draft_max > 0, "draft_max": e.draft_max,
                    "summary": format!("Qwen4-35B-A3B: {:.2} GB resident + {:.2} GB expert cache", s.core_bytes() as f64 / 1e9, cb as f64 / 1e9),
                    "cpu": crate::cpu::describe(), "threads": threads,
                })
            }
        }
    }
}
