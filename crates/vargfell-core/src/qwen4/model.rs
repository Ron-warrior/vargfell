//! Qwen4 text model forward pass (follows transformers' modeling_qwen4_moe.py).
//!
//! Hidden state: hc=4 parallel residual streams of 2048 ([T][4*2048]). Every block
//! reads a learned mix of the normalised streams and writes its output back into
//! each stream with a learned injection weight. Activations stay f32; weights are
//! the .vgf formats (q8 / q4a / bf16) and matmuls use int8 block activations.

use super::config::Q4Config;
use super::quant::{matmul, rows_kernel, Act, QMat, QType};
use super::store::{ExpertLayer, Store};
use crate::num::{f16_table, f32_to_f16};
use crate::pool::Pool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

// ------------------------------------------------------------------ small math

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// x * rsqrt(mean(x^2) + eps) * (1 + w), in place, over groups of w.len().
pub fn rms_1p(x: &mut [f32], w: &[f32], eps: f32) {
    rms_1p_g(x, w, w.len(), eps)
}

/// Grouped RMSNorm (HF Qwen4MoeTextRMSNorm with group_size): statistics over
/// groups of `group`, the (1 + w) gain over the whole vector (w.len() == x.len())
/// or repeated per group (w.len() == group).
pub fn rms_1p_g(x: &mut [f32], w: &[f32], group: usize, eps: f32) {
    let wl = w.len();
    for (ci, c) in x.chunks_mut(group).enumerate() {
        let ms = c.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let r = 1.0 / (ms + eps).sqrt();
        let ws = if wl == group { w } else { &w[(ci * group) % wl..(ci * group) % wl + group] };
        for (v, wi) in c.iter_mut().zip(ws) {
            *v = *v * r * (1.0 + wi);
        }
    }
}

fn rms_plain(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for v in x.iter_mut() {
        *v *= r;
    }
}

fn l2norm(x: &mut [f32], eps: f32) {
    let s = x.iter().map(|v| v * v).sum::<f32>();
    let r = 1.0 / (s + eps).sqrt();
    for v in x.iter_mut() {
        *v *= r;
    }
}

/// NeoX-style rotary on the first 2*cs.len() dims (rotate_half within the rotary part).
fn rope(x: &mut [f32], cs: &[(f32, f32)]) {
    let h = cs.len();
    for i in 0..h {
        let (c, s) = cs[i];
        let a = x[i];
        let b = x[i + h];
        x[i] = a * c - b * s;
        x[i + h] = b * c + a * s;
    }
}

#[derive(Clone, Copy)]
struct SP<T>(*mut T);
unsafe impl<T> Send for SP<T> {}
unsafe impl<T> Sync for SP<T> {}
impl<T> SP<T> {
    #[inline(always)]
    unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// One matmul over several resident matrices that share their input; columns
/// land side by side in `out` ([t][sum n]). Adjacent same-type pieces are fused.
pub struct Multi {
    pub parts: Vec<QMat>,
    pub n: usize,
}

impl Multi {
    pub fn new(mats: Vec<QMat>) -> Multi {
        let mut parts: Vec<QMat> = Vec::new();
        for m in mats {
            if let Some(p) = parts.last_mut() {
                let end = unsafe { p.ptr.add(p.bytes()) };
                if p.ty == m.ty && p.k == m.k && end == m.ptr {
                    p.n += m.n;
                    continue;
                }
            }
            parts.push(m);
        }
        let n = parts.iter().map(|p| p.n).sum();
        Multi { parts, n }
    }
    pub fn k(&self) -> usize {
        self.parts[0].k
    }
    pub fn run(&self, pool: &Pool, a: &Act, out: &mut [f32]) {
        assert_eq!(out.len(), a.t * self.n);
        if self.parts.len() == 1 {
            matmul(pool, &self.parts[0], a, out);
            return;
        }
        let rows_per_task = if a.t == 1 { 16 } else { 8 };
        let mut tasks = Vec::new();
        let mut col = 0;
        for (pi, p) in self.parts.iter().enumerate() {
            let mut r = 0;
            while r < p.n {
                tasks.push((pi, r, (r + rows_per_task).min(p.n), col));
                r += rows_per_task;
            }
            col += p.n;
        }
        let o = SP(out.as_mut_ptr());
        let ld = self.n;
        pool.run(tasks.len(), |i| {
            let (pi, r0, r1, c0) = tasks[i];
            let o = o;
            unsafe { rows_kernel(&self.parts[pi], a, r0, r1, o.0.add(c0), ld) };
        });
    }
}

// ------------------------------------------------------------------ weights

struct HcW {
    norm: &'static [f32],
    down: QMat,
    up: QMat,
    inject: Option<QMat>,
}

struct LinW {
    in_qkvz: Multi, // qkv | z
    in_ba: Multi,   // b | a (bf16)
    conv: &'static [f32],
    a_log: &'static [f32],
    dt_bias: &'static [f32],
    norm: &'static [f32],
    out: QMat,
}

struct AttW {
    in_all: Multi, // q(+gate) | k | v | indexer q,k
    q_norm: &'static [f32],
    k_norm: &'static [f32],
    iq_norm: &'static [f32],
    ik_norm: &'static [f32],
    o: QMat,
}

struct MoeW {
    router: Multi, // gate (E) | shared_expert_gate (1)  (bf16)
    shared_gu: Multi,
    shared_down: QMat,
    elayer: usize,
}

struct PleW {
    kv: Multi, // key (hc*H) | value (H)
    norm_key: &'static [f32],
    norm_query: &'static [f32],
    norm_conv: &'static [f32],
    conv: &'static [f32],
}

enum Mixer {
    Lin(LinW),
    Att(AttW),
}

struct LayerW {
    attn_hc: HcW,
    mlp_hc: HcW,
    mix: Mixer,
    moe: MoeW,
    ple: Option<PleW>,
}

pub struct MtpW {
    norm_e: &'static [f32],
    norm_h: &'static [f32],
    fc_e: QMat,
    fc_h: QMat,
    layer: LayerW,
    mixer: HcW,
}

// ------------------------------------------------------------------ state

/// KV + indexer cache of one full-attention layer.
#[derive(Default, Clone)]
pub struct AttCache {
    pub k: Vec<u16>, // [pos][kv_heads*head_dim] f16
    pub v: Vec<u16>,
    pub ik: Vec<f32>, // raw indexer keys [pos][idx_dim]
    pub ck: Vec<f32>, // compressed (pooled, normed, roped) keys [group][idx_dim]
    pub len: usize,
}

/// Recurrent state of one Gated DeltaNet layer.
#[derive(Default, Clone)]
pub struct LinCache {
    pub s: Vec<f32>,         // [v_heads][kd][vd]
    pub conv: Vec<f32>,      // last conv_k-1 pre-conv rows [(k-1)][qkv]
    pub snaps: Vec<(Vec<f32>, Vec<f32>)>, // state after each token of the last multi-token pass
}

#[derive(Default, Clone)]
pub struct PleCache {
    pub hist: Vec<Vec<f32>>, // normalised gated values of the last positions (oldest first)
    pub hist_pos: usize,     // absolute position of hist[0]
}

#[derive(Default, Clone)]
pub struct State {
    pub len: usize,
    pub tokens: Vec<u32>,
    pub att: Vec<AttCache>, // per layer (empty for linear layers)
    pub lin: Vec<LinCache>,
    pub ple: PleCache,
    pub pass_start: usize, // first position of the last forward pass
    pub keep_snaps: bool,
}

impl State {
    pub fn new(cfg: &Q4Config) -> State {
        State { att: vec![AttCache::default(); cfg.layers], lin: vec![LinCache::default(); cfg.layers], ..Default::default() }
    }
    pub fn clear(&mut self) {
        let n = self.att.len();
        *self = State { att: vec![AttCache::default(); n], lin: vec![LinCache::default(); n], ..Default::default() };
    }
    /// Can the state be rolled back to `len` tokens? (Recurrent layers keep
    /// snapshots only for the last pass.)
    pub fn can_rewind_to(&self, len: usize) -> bool {
        len == self.len || len == 0 || (len > self.pass_start && len <= self.len && self.lin.iter().all(|l| l.s.is_empty() || l.snaps.len() >= self.len - self.pass_start))
    }
    pub fn truncate(&mut self, len: usize, ratio: usize) {
        if len >= self.len {
            return;
        }
        if len == 0 {
            self.clear();
            return;
        }
        assert!(self.can_rewind_to(len), "cannot rewind recurrent state to {len} (len {}, pass {})", self.len, self.pass_start);
        let i = len - self.pass_start - 1;
        for l in self.lin.iter_mut() {
            if !l.s.is_empty() {
                let (s, c) = l.snaps[i].clone();
                l.s = s;
                l.conv = c;
                l.snaps.clear();
            }
        }
        for a in self.att.iter_mut() {
            if a.len > len {
                let w = a.k.len() / a.len.max(1);
                a.k.truncate(len * w);
                a.v.truncate(len * w);
                let iw = a.ik.len() / a.len.max(1);
                a.ik.truncate(len * iw);
                let groups = len / ratio;
                a.ck.truncate(groups * iw);
                a.len = len;
            }
        }
        // PLE history: keep rows before `len`
        let keep = len.saturating_sub(self.ple.hist_pos);
        self.ple.hist.truncate(keep);
        self.tokens.truncate(len);
        self.len = len;
    }
    pub fn bytes(&self) -> usize {
        self.att.iter().map(|a| a.k.len() * 2 + a.v.len() * 2 + a.ik.len() * 4 + a.ck.len() * 4).sum::<usize>()
            + self.lin.iter().map(|l| (l.s.len() + l.conv.len()) * 4 + l.snaps.iter().map(|x| (x.0.len() + x.1.len()) * 4).sum::<usize>()).sum::<usize>()
    }
}

/// MTP head state: its own attention cache (positions = main positions).
#[derive(Default, Clone)]
pub struct MtpState {
    pub att: AttCache,
    pub len: usize,
    /// main position of the first pair in this cache
    pub base: usize,
}

pub struct Output {
    pub logits: Vec<f32>, // [n_out][vocab]
    pub n_out: usize,
    pub hidden: Vec<f32>, // [t][hc*H] pre-mixer residual (for MTP), all positions
}

// ------------------------------------------------------------------ model

pub struct Model {
    pub store: Store,
    pub cfg: Q4Config,
    pub pool: Pool,
    layers: Vec<LayerW>,
    final_mix: HcW,
    lm_head: QMat,
    pub mtp: Option<MtpW>,
    inv_freq: Vec<f64>,
    pub fwd_ns: AtomicU64,
    pub expert_ns: AtomicU64,
    /// MTP rotary position = h position + this (0 = vLLM convention)
    pub mtp_pos_offset: usize,
    /// Routing replay (evaluation only): per main layer, the reference's top-k expert ids
    /// for absolute positions 0.. ([pos * topk + j]). Gate weights still come from this
    /// engine's own router softmax over the replayed ids.
    pub route_replay: Option<Vec<Vec<u8>>>,
}

fn hc_w(s: &Store, p: &str, inject: bool) -> HcW {
    HcW {
        norm: s.vec(&format!("{p}.hc_norm.weight")),
        down: s.mat(&format!("{p}.input_mix_weight_down.weight")),
        up: s.mat(&format!("{p}.input_mix_weight_up.weight")),
        inject: if inject { Some(s.mat(&format!("{p}.block_inject_weight.weight"))) } else { None },
    }
}

fn layer_w(s: &Store, p: &str, linear: bool, ple: bool, elayer: usize) -> LayerW {
    let mix = if linear {
        Mixer::Lin(LinW {
            in_qkvz: Multi::new(vec![s.mat(&format!("{p}.linear_attn.in_proj_qkv.weight")), s.mat(&format!("{p}.linear_attn.in_proj_z.weight"))]),
            in_ba: Multi::new(vec![s.mat(&format!("{p}.linear_attn.in_proj_b.weight")), s.mat(&format!("{p}.linear_attn.in_proj_a.weight"))]),
            conv: s.vec(&format!("{p}.linear_attn.conv1d.weight")),
            a_log: s.vec(&format!("{p}.linear_attn.A_log")),
            dt_bias: s.vec(&format!("{p}.linear_attn.dt_bias")),
            norm: s.vec(&format!("{p}.linear_attn.norm.weight")),
            out: s.mat(&format!("{p}.linear_attn.out_proj.weight")),
        })
    } else {
        Mixer::Att(AttW {
            in_all: Multi::new(vec![
                s.mat(&format!("{p}.self_attn.q_proj.weight")),
                s.mat(&format!("{p}.self_attn.k_proj.weight")),
                s.mat(&format!("{p}.self_attn.v_proj.weight")),
                s.mat(&format!("{p}.self_attn.indexer.index_qk_proj.weight")),
            ]),
            q_norm: s.vec(&format!("{p}.self_attn.q_norm.weight")),
            k_norm: s.vec(&format!("{p}.self_attn.k_norm.weight")),
            iq_norm: s.vec(&format!("{p}.self_attn.indexer.q_layernorm.weight")),
            ik_norm: s.vec(&format!("{p}.self_attn.indexer.k_layernorm.weight")),
            o: s.mat(&format!("{p}.self_attn.o_proj.weight")),
        })
    };
    LayerW {
        attn_hc: hc_w(s, &format!("{p}.attn_hyper_connection"), true),
        mlp_hc: hc_w(s, &format!("{p}.mlp_hyper_connection"), true),
        mix,
        moe: MoeW {
            router: Multi::new(vec![s.mat(&format!("{p}.mlp.gate.weight")), s.mat(&format!("{p}.mlp.shared_expert_gate.weight"))]),
            shared_gu: Multi::new(vec![s.mat(&format!("{p}.mlp.shared_expert.gate_proj.weight")), s.mat(&format!("{p}.mlp.shared_expert.up_proj.weight"))]),
            shared_down: s.mat(&format!("{p}.mlp.shared_expert.down_proj.weight")),
            elayer,
        },
        ple: if ple {
            Some(PleW {
                kv: Multi::new(vec![s.mat(&format!("{p}.ple.key_proj.weight")), s.mat(&format!("{p}.ple.value_proj.weight"))]),
                norm_key: s.vec(&format!("{p}.ple.norm_key.weight")),
                norm_query: s.vec(&format!("{p}.ple.norm_query.weight")),
                norm_conv: s.vec(&format!("{p}.ple.norm_conv.weight")),
                conv: s.vec(&format!("{p}.ple.conv1d.weight")),
            })
        } else {
            None
        },
    }
}

impl Model {
    pub fn new(store: Store, threads: usize) -> Model {
        let cfg = store.cfg().clone();
        let layers = (0..cfg.layers).map(|l| layer_w(&store, &format!("L{l}"), cfg.linear[l], cfg.ple_layer == Some(l), l)).collect();
        let mtp = if cfg.mtp_layers > 0 && store.has("MTP.fc_embedding.weight") {
            Some(MtpW {
                norm_e: store.vec("MTP.pre_fc_norm_embedding.weight"),
                norm_h: store.vec("MTP.pre_fc_norm_hidden.weight"),
                fc_e: store.mat("MTP.fc_embedding.weight"),
                fc_h: store.mat("MTP.fc_hidden.weight"),
                layer: layer_w(&store, "MTP", false, false, cfg.layers),
                mixer: hc_w(&store, "MTP.mixer", false),
            })
        } else {
            None
        };
        let rd = cfg.rope_dim;
        let inv_freq = (0..rd / 2).map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f64 / rd as f64)).collect();
        Model {
            final_mix: hc_w(&store, "final", false),
            lm_head: store.mat("lm_head"),
            layers,
            mtp,
            inv_freq,
            pool: Pool::new(threads.max(1)),
            fwd_ns: AtomicU64::new(0),
            expert_ns: AtomicU64::new(0),
            mtp_pos_offset: std::env::var("VARGFELL_MTP_POS").ok().and_then(|x| x.parse().ok()).unwrap_or(0),
            route_replay: None,
            cfg,
            store,
        }
    }

    fn rope_cs(&self, pos: usize) -> Vec<(f32, f32)> {
        self.inv_freq.iter().map(|f| {
            let a = pos as f64 * f;
            (a.cos() as f32, a.sin() as f32)
        }).collect()
    }

    pub fn embed(&self, tok: u32, out: &mut [f32]) {
        self.store.row("embed", tok as usize, out);
    }

    /// Rows of a flash-resident table (embedding / PLE), [ids.len()][k]. Many rows
    /// are read in parallel: each is a separate small flash read.
    pub fn gather(&self, name: &str, ids: &[usize], k: usize) -> Vec<f32> {
        let mut out = vec![0f32; ids.len() * k];
        let ep = SP(out.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let par = if ids.len() > 16 { (self.store.io_par * 4).clamp(4, 64).min(ids.len()) } else { 1 };
        std::thread::scope(|s| {
            for _ in 0..par {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= ids.len() {
                        break;
                    }
                    let o = unsafe { std::slice::from_raw_parts_mut(ep.at(i * k), k) };
                    self.store.row(name, ids[i], o);
                });
            }
        });
        out
    }

    /// Hyper-connection read: returns (mixed [t][H], inject [t][hc] or empty).
    fn hc_mix(&self, w: &HcW, hs: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let (hc, h) = (self.cfg.hc, self.cfg.hidden);
        let hd = hc * h;
        let mut xn = hs.to_vec();
        for r in xn.chunks_mut(hd) {
            rms_1p_g(r, w.norm, h, self.cfg.eps);
        }
        let mut a = Act::new();
        a.quantize(&xn, t, hd);
        let lr = w.down.n;
        let mut d = vec![0f32; t * lr];
        matmul(&self.pool, &w.down, &a, &mut d);
        for v in d.iter_mut() {
            *v = silu(*v / hc as f32);
        }
        let mut a2 = Act::new();
        a2.quantize(&d, t, lr);
        let mut m = vec![0f32; t * hd];
        matmul(&self.pool, &w.up, &a2, &mut m);
        let mut mixed = vec![0f32; t * h];
        for ti in 0..t {
            for s in 0..hc {
                for j in 0..h {
                    let i = ti * hd + s * h + j;
                    mixed[ti * h + j] += sigmoid(m[i]) * xn[i];
                }
            }
            for j in 0..h {
                mixed[ti * h + j] /= hc as f32;
            }
        }
        let mut inj = Vec::new();
        if let Some(iw) = &w.inject {
            inj = vec![0f32; t * hc];
            matmul(&self.pool, iw, &a, &mut inj);
            for v in inj.iter_mut() {
                *v = 2.0 * sigmoid(*v / hc as f32);
            }
        }
        (mixed, inj)
    }

    fn hc_inject(&self, hs: &mut [f32], y: &[f32], inj: &[f32], t: usize) {
        let (hc, h) = (self.cfg.hc, self.cfg.hidden);
        for ti in 0..t {
            for s in 0..hc {
                let g = inj[ti * hc + s];
                let dst = &mut hs[(ti * hc + s) * h..(ti * hc + s + 1) * h];
                for (d, v) in dst.iter_mut().zip(&y[ti * h..(ti + 1) * h]) {
                    *d += g * v;
                }
            }
        }
    }

    // -------------------------------------------------------------- DeltaNet
    fn deltanet(&self, w: &LinW, c: &mut LinCache, x: &[f32], t: usize, keep_snaps: bool) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nk, nv, kd, vd) = (cfg.lin_k_heads, cfg.lin_v_heads, cfg.lin_kd, cfg.lin_vd);
        let qkv_n = cfg.lin_qkv();
        let z_n = nv * vd;
        let ck = cfg.conv_k;
        let mut a = Act::new();
        a.quantize(x, t, cfg.hidden);
        let mut qkvz = vec![0f32; t * (qkv_n + z_n)];
        w.in_qkvz.run(&self.pool, &a, &mut qkvz);
        let mut ba = vec![0f32; t * 2 * nv];
        w.in_ba.run(&self.pool, &a, &mut ba);
        if c.s.is_empty() {
            c.s = vec![0f32; nv * kd * vd];
            c.conv = vec![0f32; (ck - 1) * qkv_n];
        }
        // causal depthwise conv (+silu) over [history | new rows]
        let mut hist = c.conv.clone();
        let mut conv_out = vec![0f32; t * qkv_n];
        let mut tails: Vec<Vec<f32>> = Vec::new();
        for ti in 0..t {
            let row = &qkvz[ti * (qkv_n + z_n)..ti * (qkv_n + z_n) + qkv_n];
            for ch in 0..qkv_n {
                let wv = &w.conv[ch * ck..(ch + 1) * ck];
                let mut acc = wv[ck - 1] * row[ch];
                for j in 0..ck - 1 {
                    acc += wv[j] * hist[j * qkv_n + ch];
                }
                conv_out[ti * qkv_n + ch] = silu(acc);
            }
            // shift history
            hist.copy_within(qkv_n.., 0);
            let l = hist.len();
            hist[l - qkv_n..].copy_from_slice(row);
            if keep_snaps {
                tails.push(hist.clone());
            }
        }
        c.conv = hist;
        // recurrence, one task per value head
        let rep = nv / nk;
        let scale = 1.0 / (kd as f32).sqrt();
        let mut core = vec![0f32; t * nv * vd];
        let snaps: Vec<Mutex<Vec<f32>>> = if keep_snaps { (0..t).map(|_| Mutex::new(vec![0f32; nv * kd * vd])).collect() } else { vec![] };
        {
            let sp = SP(c.s.as_mut_ptr());
            let cp = SP(core.as_mut_ptr());
            let conv_out = &conv_out;
            let ba = &ba;
            let snaps = &snaps;
            self.pool.run(nv, |h| {
                let kh = h / rep;
                let s = unsafe { std::slice::from_raw_parts_mut(sp.at(h * kd * vd), kd * vd) };
                let neg_a = -w.a_log[h].exp();
                let mut q = vec![0f32; kd];
                let mut k = vec![0f32; kd];
                let mut kv = vec![0f32; vd];
                for ti in 0..t {
                    let r = &conv_out[ti * qkv_n..(ti + 1) * qkv_n];
                    q.copy_from_slice(&r[kh * kd..(kh + 1) * kd]);
                    k.copy_from_slice(&r[nk * kd + kh * kd..nk * kd + (kh + 1) * kd]);
                    let v = &r[2 * nk * kd + h * vd..2 * nk * kd + (h + 1) * vd];
                    l2norm(&mut q, 1e-6);
                    l2norm(&mut k, 1e-6);
                    for x in q.iter_mut() {
                        *x *= scale;
                    }
                    let beta = sigmoid(ba[ti * 2 * nv + h]);
                    let g = neg_a * softplus(ba[ti * 2 * nv + nv + h] + w.dt_bias[h]);
                    let decay = g.exp();
                    // S *= decay ; kv_mem = S^T k
                    for x in kv.iter_mut() {
                        *x = 0.0;
                    }
                    for i in 0..kd {
                        let row = &mut s[i * vd..(i + 1) * vd];
                        let ki = k[i];
                        for j in 0..vd {
                            row[j] *= decay;
                            kv[j] += row[j] * ki;
                        }
                    }
                    for j in 0..vd {
                        kv[j] = (v[j] - kv[j]) * beta;
                    }
                    let o = unsafe { std::slice::from_raw_parts_mut(cp.at((ti * nv + h) * vd), vd) };
                    for i in 0..kd {
                        let row = &mut s[i * vd..(i + 1) * vd];
                        let (ki, qi) = (k[i], q[i]);
                        for j in 0..vd {
                            row[j] += ki * kv[j];
                            o[j] += row[j] * qi;
                        }
                    }
                    if !snaps.is_empty() {
                        snaps[ti].lock().unwrap()[h * kd * vd..(h + 1) * kd * vd].copy_from_slice(s);
                    }
                }
            });
        }
        if keep_snaps {
            c.snaps = snaps.into_iter().zip(tails).map(|(s, cv)| (s.into_inner().unwrap(), cv)).collect();
        } else {
            c.snaps.clear();
        }
        // gated RMS norm per head: norm(o) * w * sigmoid(z)
        for ti in 0..t {
            for h in 0..nv {
                let o = &mut core[(ti * nv + h) * vd..(ti * nv + h + 1) * vd];
                rms_plain(o, cfg.eps);
                let z = &qkvz[ti * (qkv_n + z_n) + qkv_n + h * vd..ti * (qkv_n + z_n) + qkv_n + (h + 1) * vd];
                for j in 0..vd {
                    o[j] = o[j] * w.norm[j] * sigmoid(z[j]);
                }
            }
        }
        let mut a2 = Act::new();
        a2.quantize(&core, t, nv * vd);
        let mut out = vec![0f32; t * cfg.hidden];
        matmul(&self.pool, &w.out, &a2, &mut out);
        out
    }

    // -------------------------------------------------------------- attention
    fn attention(&self, w: &AttW, c: &mut AttCache, x: &[f32], t: usize, pos0: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd, rd) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rope_dim);
        let (ih, id, ratio) = (cfg.idx_heads, cfg.idx_dim, cfg.idx_ratio);
        let mut a = Act::new();
        a.quantize(x, t, cfg.hidden);
        let nout = w.in_all.n;
        let mut y = vec![0f32; t * nout];
        w.in_all.run(&self.pool, &a, &mut y);
        let qn = nh * hd * 2;
        let kn = nkv * hd;
        let iqn = ih * id;
        // absolute position of cache row 0 (the MTP cache may start mid-sequence)
        let len0 = c.len;
        let abs0 = pos0 - len0;
        // per token: q (normed+roped), gate, k/v -> cache, indexer q / raw k
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; t * nh * hd];
        let mut iq = vec![0f32; t * iqn];
        let tab = f16_table();
        for ti in 0..t {
            let pos = pos0 + ti;
            let cs = self.rope_cs(pos);
            let r = &y[ti * nout..(ti + 1) * nout];
            for h in 0..nh {
                let qh = &mut q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                qh.copy_from_slice(&r[h * 2 * hd..h * 2 * hd + hd]);
                gate[(ti * nh + h) * hd..(ti * nh + h + 1) * hd].copy_from_slice(&r[h * 2 * hd + hd..(h + 1) * 2 * hd]);
                rms_1p(qh, w.q_norm, cfg.eps);
                rope(&mut qh[..rd], &cs);
            }
            for kh in 0..nkv {
                let mut k = r[qn + kh * hd..qn + (kh + 1) * hd].to_vec();
                rms_1p(&mut k, w.k_norm, cfg.eps);
                rope(&mut k[..rd], &cs);
                c.k.extend(k.iter().map(|v| f32_to_f16(*v)));
                c.v.extend(r[qn + kn + kh * hd..qn + kn + (kh + 1) * hd].iter().map(|v| f32_to_f16(*v)));
            }
            let ir = &r[qn + 2 * kn..qn + 2 * kn + iqn + id];
            for h in 0..ih {
                let qh = &mut iq[(ti * ih + h) * id..(ti * ih + h + 1) * id];
                qh.copy_from_slice(&ir[h * id..(h + 1) * id]);
                rms_1p(qh, w.iq_norm, cfg.eps);
                rope(&mut qh[..rd], &cs);
            }
            c.ik.extend_from_slice(&ir[iqn..iqn + id]);
            c.len += 1;
            // a group of `ratio` raw keys completed: pool -> norm -> rope at the group start
            if c.len % ratio == 0 {
                let g = c.len / ratio - 1;
                let mut m = vec![0f32; id];
                for p in g * ratio..(g + 1) * ratio {
                    for j in 0..id {
                        m[j] += c.ik[p * id + j];
                    }
                }
                for v in m.iter_mut() {
                    *v /= ratio as f32;
                }
                rms_1p(&mut m, w.ik_norm, cfg.eps);
                rope(&mut m[..rd], &self.rope_cs(abs0 + g * ratio));
                c.ck.extend_from_slice(&m);
            }
        }
        // attention per (token, head)
        let budget_groups = cfg.idx_budget / ratio;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; t * nh * hd];
        let op = SP(out.as_mut_ptr());
        let c = &*c;
        let rep = nh / nkv;
        // selected key positions per token (shared by the heads)
        let sel: Vec<Vec<usize>> = (0..t)
            .map(|ti| {
                let p = len0 + ti; // cache-relative
                let count = p + 1;
                let complete = count / ratio;
                if complete <= budget_groups {
                    return (0..count).collect();
                }
                let mut sc: Vec<(f32, usize)> = (0..complete)
                    .map(|g| {
                        let ckg = &c.ck[g * id..(g + 1) * id];
                        let mut s = 0f32;
                        for h in 0..ih {
                            let qh = &iq[(ti * ih + h) * id..(ti * ih + h + 1) * id];
                            let d: f32 = qh.iter().zip(ckg).map(|(a, b)| a * b).sum();
                            s += d.max(0.0);
                        }
                        (s / (id as f32).sqrt(), g)
                    })
                    .collect();
                sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                let mut ps: Vec<usize> = Vec::with_capacity(cfg.idx_budget + ratio);
                for &(_, g) in sc.iter().take(budget_groups) {
                    ps.extend(g * ratio..(g + 1) * ratio);
                }
                ps.extend(complete * ratio..count);
                ps.sort_unstable();
                ps
            })
            .collect();
        self.pool.run(t * nh, |task| {
            let (ti, h) = (task / nh, task % nh);
            let kh = h / rep;
            let qh = &q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
            let ps = &sel[ti];
            let mut sc = vec![0f32; ps.len()];
            let mut mx = f32::MIN;
            for (i, &p) in ps.iter().enumerate() {
                let kr = &c.k[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd];
                let mut d = 0f32;
                for j in 0..hd {
                    d += qh[j] * tab.get(kr[j]);
                }
                sc[i] = d * scale;
                mx = mx.max(sc[i]);
            }
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let o = unsafe { std::slice::from_raw_parts_mut(op.at((ti * nh + h) * hd), hd) };
            for (i, &p) in ps.iter().enumerate() {
                let pw = sc[i] / sum;
                let vr = &c.v[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd];
                for j in 0..hd {
                    o[j] += pw * tab.get(vr[j]);
                }
            }
        });
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        let mut a2 = Act::new();
        a2.quantize(&out, t, nh * hd);
        let mut res = vec![0f32; t * cfg.hidden];
        matmul(&self.pool, &w.o, &a2, &mut res);
        res
    }

    // -------------------------------------------------------------- MoE
    fn moe(&self, w: &MoeW, x: &[f32], t: usize, replay: Option<(usize, usize)>) -> Vec<f32> {
        let cfg = &self.cfg;
        let (h, ne, k, inter) = (cfg.hidden, cfg.experts, cfg.topk, cfg.moe_inter);
        let mut a = Act::new();
        a.quantize(x, t, h);
        let mut rl = vec![0f32; t * (ne + 1)];
        w.router.run(&self.pool, &a, &mut rl);
        // routing: softmax over experts, top-k, renormalise
        let mut route: Vec<Vec<(usize, f32)>> = Vec::with_capacity(t);
        for ti in 0..t {
            let r = &rl[ti * (ne + 1)..ti * (ne + 1) + ne];
            let mx = r.iter().cloned().fold(f32::MIN, f32::max);
            let mut p: Vec<(usize, f32)> = r.iter().enumerate().map(|(i, v)| (i, (v - mx).exp())).collect();
            let s: f32 = p.iter().map(|x| x.1).sum();
            let fixed = match (replay, &self.route_replay) {
                (Some((li, pos0)), Some(rr)) if li < rr.len() && (pos0 + ti + 1) * k <= rr[li].len() => Some(&rr[li][(pos0 + ti) * k..(pos0 + ti + 1) * k]),
                _ => None,
            };
            if let Some(ids) = fixed {
                p = ids.iter().map(|&e| p[e as usize]).collect();
            } else {
                p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                p.truncate(k);
            }
            let mut tot: f32 = p.iter().map(|x| x.1 / s).sum();
            if !cfg.norm_topk {
                tot = 1.0;
            }
            route.push(p.into_iter().map(|(i, v)| (i, v / s / tot)).collect());
        }
        // shared expert
        let mut sgu = vec![0f32; t * 2 * cfg.shared_inter];
        w.shared_gu.run(&self.pool, &a, &mut sgu);
        let si = cfg.shared_inter;
        let mut sh = vec![0f32; t * si];
        for ti in 0..t {
            for j in 0..si {
                sh[ti * si + j] = silu(sgu[ti * 2 * si + j]) * sgu[ti * 2 * si + si + j];
            }
        }
        let mut sa = Act::new();
        sa.quantize(&sh, t, si);
        let mut out = vec![0f32; t * h];
        matmul(&self.pool, &w.shared_down, &sa, &mut out);
        for ti in 0..t {
            let g = sigmoid(rl[ti * (ne + 1) + ne]);
            for v in out[ti * h..(ti + 1) * h].iter_mut() {
                *v *= g;
            }
        }
        // routed experts: group tokens by expert
        let mut by_e: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); ne]; // (token, slot, weight)
        for (ti, r) in route.iter().enumerate() {
            for (si, &(e, wt)) in r.iter().enumerate() {
                by_e[e].push((ti, si, wt));
            }
        }
        let used: Vec<usize> = (0..ne).filter(|&e| !by_e[e].is_empty()).collect();
        let te = std::time::Instant::now();
        let bufs = self.store.experts(w.elayer, &used);
        self.expert_ns.fetch_add(te.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let el: ExpertLayer = self.store.experts[w.elayer];
        // per expert: activations of its tokens
        let acts: Vec<Act> = used
            .iter()
            .map(|&e| {
                let toks = &by_e[e];
                let mut xs = Vec::with_capacity(toks.len() * h);
                for &(ti, _, _) in toks {
                    xs.extend_from_slice(&x[ti * h..(ti + 1) * h]);
                }
                let mut a = Act::new();
                a.quantize(&xs, toks.len(), h);
                a
            })
            .collect();
        // phase 1: gate_up rows in chunks across all used experts
        const R1: usize = 64;
        let i2 = el.inter2;
        let mut gu: Vec<Vec<f32>> = used.iter().map(|&e| vec![0f32; by_e[e].len() * i2]).collect();
        let tasks1: Vec<(usize, usize)> = (0..used.len()).flat_map(|u| (0..i2).step_by(R1).map(move |r| (u, r))).collect();
        {
            let ptrs: Vec<SP<f32>> = gu.iter_mut().map(|v| SP(v.as_mut_ptr())).collect();
            self.pool.run(tasks1.len(), |i| {
                let (u, r0) = tasks1[i];
                let m = bufs[u].gate_up(&el);
                unsafe { rows_kernel(&m, &acts[u], r0, (r0 + R1).min(i2), ptrs[u].0, i2) };
            });
        }
        let hacts: Vec<Act> = used
            .iter()
            .enumerate()
            .map(|(u, &e)| {
                let n = by_e[e].len();
                let mut hv = vec![0f32; n * inter];
                for ti in 0..n {
                    for j in 0..inter {
                        hv[ti * inter + j] = silu(gu[u][ti * i2 + j]) * gu[u][ti * i2 + inter + j];
                    }
                }
                let mut a = Act::new();
                a.quantize(&hv, n, inter);
                a
            })
            .collect();
        // phase 2: down rows
        const R2: usize = 128;
        let mut dn: Vec<Vec<f32>> = used.iter().map(|&e| vec![0f32; by_e[e].len() * h]).collect();
        let tasks2: Vec<(usize, usize)> = (0..used.len()).flat_map(|u| (0..h).step_by(R2).map(move |r| (u, r))).collect();
        {
            let ptrs: Vec<SP<f32>> = dn.iter_mut().map(|v| SP(v.as_mut_ptr())).collect();
            self.pool.run(tasks2.len(), |i| {
                let (u, r0) = tasks2[i];
                let m = bufs[u].down(&el);
                unsafe { rows_kernel(&m, &hacts[u], r0, (r0 + R2).min(h), ptrs[u].0, h) };
            });
        }
        // weighted sum in (token, slot) order for determinism
        let mut slots = vec![0f32; t * k * h];
        for (u, &e) in used.iter().enumerate() {
            for (j, &(ti, si, wt)) in by_e[e].iter().enumerate() {
                let dst = &mut slots[(ti * k + si) * h..(ti * k + si + 1) * h];
                for (d, v) in dst.iter_mut().zip(&dn[u][j * h..(j + 1) * h]) {
                    *d = wt * v;
                }
            }
        }
        for ti in 0..t {
            let mut acc = vec![0f32; h];
            for si in 0..k {
                for (a, v) in acc.iter_mut().zip(&slots[(ti * k + si) * h..(ti * k + si + 1) * h]) {
                    *a += v;
                }
            }
            for (o, a) in out[ti * h..(ti + 1) * h].iter_mut().zip(&acc) {
                *o += a;
            }
        }
        out
    }

    // -------------------------------------------------------------- PLE
    fn ple_ids(&self, toks: &[u32], p: usize) -> Vec<u64> {
        let cfg = &self.cfg;
        let eos = cfg.eos as u64;
        let t0 = toks[p] as u64;
        let t1 = if p >= 1 { toks[p - 1] as u64 } else { eos };
        let t2 = if p >= 2 && toks[p - 1] as u64 != eos { toks[p - 2] as u64 } else { eos };
        let m = &cfg.ple_multipliers;
        let hpn = cfg.heads_per_ngram;
        let mut ids = Vec::with_capacity(cfg.ngram_heads());
        let shifted = [t0, t1, t2];
        for n in 2..=cfg.ngram {
            let mut mixed = shifted[0].wrapping_mul(m[0]);
            for q in 1..n {
                mixed ^= shifted[q].wrapping_mul(m[q]);
            }
            for hh in 0..hpn {
                let head = (n - 2) * hpn + hh;
                ids.push(mixed % cfg.ple_vocab_sizes[head] + cfg.ple_offsets[head]);
            }
        }
        ids
    }

    /// Every PLE table row the given token sequence will read (for preloading).
    pub fn ple_rows_for(&self, toks: &[u32]) -> Vec<usize> {
        if self.cfg.ple_layer.is_none() {
            return Vec::new();
        }
        (0..toks.len()).flat_map(|p| self.ple_ids(toks, p)).map(|x| x as usize).collect()
    }

    fn ple(&self, w: &PleW, st: &mut State, hs: &mut [f32], t: usize, pos0: usize) {
        let cfg = &self.cfg;
        let (hc, h) = (cfg.hc, cfg.hidden);
        let hd = hc * h;
        let rdim = cfg.ple_row_dim;
        let nheads = cfg.ngram_heads();
        // gather the n-gram rows (parallel: flash latency dominates)
        let ids: Vec<usize> = (0..t).flat_map(|ti| self.ple_ids(&st.tokens, pos0 + ti)).map(|x| x as usize).collect();
        let emb = self.gather("ple.table", &ids, rdim);
        let mut a = Act::new();
        a.quantize(&emb, t, nheads * rdim);
        let mut kv = vec![0f32; t * (hd + h)];
        w.kv.run(&self.pool, &a, &mut kv);
        let mut gv = vec![0f32; t * hd];
        for ti in 0..t {
            let key = &mut kv[ti * (hd + h)..ti * (hd + h) + hd];
            rms_1p_g(key, w.norm_key, h, cfg.eps);
            let mut q = hs[ti * hd..(ti + 1) * hd].to_vec();
            rms_1p_g(&mut q, w.norm_query, h, cfg.eps);
            let value = kv[ti * (hd + h) + hd..(ti + 1) * (hd + h)].to_vec();
            for s in 0..hc {
                let mut g: f32 = (0..h).map(|j| kv[ti * (hd + h) + s * h + j] * q[s * h + j]).sum::<f32>() / (h as f32).sqrt();
                g = if g == 0.0 { 0.0 } else { g.abs().max(1e-6).sqrt() * g.signum() };
                let sg = sigmoid(g);
                for j in 0..h {
                    gv[ti * hd + s * h + j] = sg * value[j];
                }
            }
        }
        // dilated causal depthwise conv over the normalised gated values
        let ck = cfg.ple_conv_k;
        let dil = cfg.ngram;
        let span = (ck - 1) * dil;
        for ti in 0..t {
            let mut n = gv[ti * hd..(ti + 1) * hd].to_vec();
            rms_1p_g(&mut n, w.norm_conv, h, cfg.eps);
            let p = pos0 + ti;
            st.ple.hist.push(n);
            // keep span + 64 rows
            if st.ple.hist.len() > span + 64 {
                let drop = st.ple.hist.len() - (span + 64);
                st.ple.hist.drain(..drop);
                st.ple.hist_pos += drop;
            }
            let base = st.ple.hist_pos;
            let out = &mut hs[ti * hd..(ti + 1) * hd];
            for c in 0..hd {
                let mut acc = 0f32;
                for j in 0..ck {
                    let back = (ck - 1 - j) * dil;
                    if p >= back && p - back >= base {
                        acc += w.conv[c * ck + j] * st.ple.hist[p - back - base][c];
                    }
                }
                out[c] += gv[ti * hd + c] + silu(acc);
            }
        }
    }

    // -------------------------------------------------------------- block
    fn layer(&self, lw: &LayerW, li: usize, st: &mut State, hs: &mut [f32], t: usize, pos0: usize, att_override: Option<&mut AttCache>) {
        if let Some(pw) = &lw.ple {
            self.ple(pw, st, hs, t, pos0);
        }
        let replay = if att_override.is_none() && self.route_replay.is_some() { Some((li, pos0)) } else { None };
        let (mixed, inj) = self.hc_mix(&lw.attn_hc, hs, t);
        let y = match &lw.mix {
            Mixer::Lin(w) => {
                let keep = st.keep_snaps;
                self.deltanet(w, &mut st.lin[li], &mixed, t, keep)
            }
            Mixer::Att(w) => match att_override {
                Some(c) => self.attention(w, c, &mixed, t, pos0),
                None => self.attention(w, &mut st.att[li], &mixed, t, pos0),
            },
        };
        self.hc_inject(hs, &y, &inj, t);
        let (mixed, inj) = self.hc_mix(&lw.mlp_hc, hs, t);
        let y = self.moe(&lw.moe, &mixed, t, replay);
        self.hc_inject(hs, &y, &inj, t);
    }

    fn head(&self, mixer: &HcW, hs: &[f32], rows: &[usize]) -> Vec<f32> {
        let hd = self.cfg.hcd();
        let sel: Vec<f32> = rows.iter().flat_map(|&r| hs[r * hd..(r + 1) * hd].iter().cloned()).collect();
        let (x, _) = self.hc_mix(mixer, &sel, rows.len());
        let mut a = Act::new();
        a.quantize(&x, rows.len(), self.cfg.hidden);
        let mut logits = vec![0f32; rows.len() * self.cfg.vocab];
        matmul(&self.pool, &self.lm_head, &a, &mut logits);
        logits
    }

    /// Logits of the main head for the given rows of a pre-mixer residual [t][hc*H].
    pub fn logits(&self, hs: &[f32], rows: &[usize]) -> Vec<f32> {
        self.head(&self.final_mix, hs, rows)
    }
    /// Logits of the MTP head for rows of the MTP block's residual.
    pub fn mtp_logits(&self, hs: &[f32], rows: &[usize]) -> Vec<f32> {
        self.head(&self.mtp.as_ref().unwrap().mixer, hs, rows)
    }

    /// Run `toks` (appended at st.len). `want` = how many trailing positions get logits.
    /// With `keep_snaps`, the recurrent state after every token is kept so the
    /// caller can roll back to any position of this pass (speculative verify).
    pub fn forward(&self, st: &mut State, toks: &[u32], want: usize, keep_snaps: bool) -> Output {
        let t0 = std::time::Instant::now();
        let cfg = &self.cfg;
        let t = toks.len();
        let pos0 = st.len;
        let hd = cfg.hcd();
        st.tokens.extend_from_slice(toks);
        st.pass_start = pos0;
        st.keep_snaps = keep_snaps;
        let mut hs = vec![0f32; t * hd];
        let ids: Vec<usize> = toks.iter().map(|&x| x as usize).collect();
        let e = self.gather("embed", &ids, cfg.hidden);
        for ti in 0..t {
            for s in 0..cfg.hc {
                hs[ti * hd + s * cfg.hidden..ti * hd + (s + 1) * cfg.hidden].copy_from_slice(&e[ti * cfg.hidden..(ti + 1) * cfg.hidden]);
            }
        }
        for (li, lw) in self.layers.iter().enumerate() {
            self.layer(lw, li, st, &mut hs, t, pos0, None);
        }
        st.len += t;
        let want = want.min(t);
        let rows: Vec<usize> = (t - want..t).collect();
        let logits = if want > 0 { self.head(&self.final_mix, &hs, &rows) } else { Vec::new() };
        self.fwd_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Output { logits, n_out: want, hidden: hs }
    }

    /// MTP head over pairs (h_t, token_{t+1}) for t = ms.len .. ms.len+n-1.
    /// Returns logits for the last `want` pairs and the head's own residual (the
    /// `h` of a further chained draft step).
    pub fn mtp_forward(&self, ms: &mut MtpState, hidden: &[f32], next_toks: &[u32], want: usize) -> Output {
        let m = self.mtp.as_ref().expect("no MTP head in this .vgf");
        let cfg = &self.cfg;
        let t = next_toks.len();
        let (hc, h) = (cfg.hc, cfg.hidden);
        let hd = hc * h;
        assert_eq!(hidden.len(), t * hd);
        let ids: Vec<usize> = next_toks.iter().map(|&x| x as usize).collect();
        let mut en = self.gather("embed", &ids, h);
        for ti in 0..t {
            rms_1p(&mut en[ti * h..(ti + 1) * h], m.norm_e, cfg.eps);
        }
        let mut hn = hidden.to_vec();
        for r in hn.chunks_mut(hd) {
            // one RMS over the whole hc*H residual when the gain spans it, else per stream
            let g = if m.norm_h.len() == hd { hd } else { h };
            rms_1p_g(r, m.norm_h, g, cfg.eps);
        }
        let mut ae = Act::new();
        ae.quantize(&en, t, h);
        let mut fe = vec![0f32; t * h];
        matmul(&self.pool, &m.fc_e, &ae, &mut fe);
        let mut ah = Act::new();
        ah.quantize(&hn, t * hc, h);
        let mut hs = vec![0f32; t * hd];
        matmul(&self.pool, &m.fc_h, &ah, &mut hs);
        for ti in 0..t {
            for s in 0..hc {
                for j in 0..h {
                    hs[ti * hd + s * h + j] += fe[ti * h + j];
                }
            }
        }
        let pos0 = ms.base + ms.len + self.mtp_pos_offset;
        let mut dummy = State::default();
        let mut att = std::mem::take(&mut ms.att);
        self.layer(&m.layer, 0, &mut dummy, &mut hs, t, pos0, Some(&mut att));
        ms.att = att;
        ms.len += t;
        let want = want.min(t);
        let rows: Vec<usize> = (t - want..t).collect();
        let logits = if want > 0 { self.head(&m.mixer, &hs, &rows) } else { Vec::new() };
        Output { logits, n_out: want, hidden: hs }
    }

    pub fn mtp_truncate(&self, ms: &mut MtpState, len: usize) {
        if len >= ms.len {
            return;
        }
        let c = &mut ms.att;
        let w = c.k.len() / c.len.max(1);
        c.k.truncate(len * w);
        c.v.truncate(len * w);
        let iw = self.cfg.idx_dim;
        c.ik.truncate(len * iw);
        c.ck.truncate(len / self.cfg.idx_ratio * iw);
        c.len = len;
        ms.len = len;
    }
}

#[allow(dead_code)]
fn _assert_types() {
    let _ = QType::Q8;
}
