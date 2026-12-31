//! Generation parameters and per-reply statistics shared by the Qwen4 engine
//! (`qwen4/engine.rs`), the CLI and the server.

use crate::sampler::SamplerCfg;

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefill_secs: f64,
    pub gen_tokens: usize,
    pub gen_secs: f64,
    pub passes: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// time inside target forward passes / waiting on flash / in the drafter
    pub fwd_secs: f64,
    pub io_wait_secs: f64,
    pub draft_secs: f64,
}
impl Stats {
    pub fn tok_per_sec(&self) -> f64 {
        if self.gen_secs > 0.0 { self.gen_tokens as f64 / self.gen_secs } else { 0.0 }
    }
    /// tokens produced per target weight pass
    pub fn per_pass(&self) -> f64 {
        if self.passes > 0 { (self.accepted + self.passes) as f64 / self.passes as f64 } else { 0.0 }
    }
}

pub struct GenParams {
    pub max_new: usize,
    pub sampler: SamplerCfg,
}
