//! Weight formats of the Qwen4 `.vgf` (vgf/2) file and their matmul kernels.
//!
//! Every format is row-major with groups of 32 consecutive inputs, the group's
//! scale stored right before its codes, so one row is one contiguous read:
//!
//!   q8  : [f16 d][32 x i8]                    34 B / 32 w   (8.5 bit)   w = d*q
//!   q4a : [f16 d][f16 m][16 B nibbles]       20 B / 32 w   (5.0 bit)   w = d*q + m, q in 0..15
//!   q4s : [f16 d][16 B nibbles]              18 B / 32 w   (4.5 bit)   w = d*(q-8)
//!   q5a : [f16 d][f16 m][16 B nibbles][4 B high bits]   24 B / 32 w (6.0 bit)  w = d*q + m, q in 0..31
//!   q6s : [f16 d][16 B nibbles][8 B high pairs]         26 B / 32 w (6.5 bit)  w = d*(q-32), q in 0..63
//!   bf16, f32 : plain
//!
//! Nibble byte j of a group holds input j (low) and input j+16 (high).
//! q5a high bits: bit j of the little-endian u32 is bit 4 of input j.
//! q6s high pairs: byte j (0..8) holds bits 4-5 of inputs j, j+8, j+16, j+24 at
//! bit positions 0, 2, 4, 6.
//!
//! Activations are quantised per token in blocks of 32 (int8, f32 scale), the
//! scheme llama.cpp uses for its Q8_0 activations; the integer dot products run
//! on SDOT. BF16/F32 matrices (router) use the f32 activations directly.

use crate::num::{bf16_to_f32, f16_table, f32_to_f16, f16_to_f32};
use crate::pool::Pool;

pub const G: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QType {
    Q8,
    Q4A,
    Q4S,
    Q5A,
    Q6S,
    Bf16,
    F32,
}

impl QType {
    pub fn name(self) -> &'static str {
        match self {
            QType::Q8 => "q8",
            QType::Q4A => "q4a",
            QType::Q4S => "q4s",
            QType::Q5A => "q5a",
            QType::Q6S => "q6s",
            QType::Bf16 => "bf16",
            QType::F32 => "f32",
        }
    }
    pub fn parse(s: &str) -> Option<QType> {
        Some(match s {
            "q8" => QType::Q8,
            "q4a" => QType::Q4A,
            "q4s" => QType::Q4S,
            "q5a" => QType::Q5A,
            "q6s" => QType::Q6S,
            "bf16" => QType::Bf16,
            "f32" => QType::F32,
            _ => return None,
        })
    }
    pub fn row_bytes(self, k: usize) -> usize {
        match self {
            QType::Q8 => k / G * 34,
            QType::Q4A => k / G * 20,
            QType::Q4S => k / G * 18,
            QType::Q5A => k / G * 24,
            QType::Q6S => k / G * 26,
            QType::Bf16 => 2 * k,
            QType::F32 => 4 * k,
        }
    }
    pub fn bits(self) -> f64 {
        self.row_bytes(G) as f64 * 8.0 / G as f64
    }
}

/// A borrowed quantised matrix [n, k].
#[derive(Clone, Copy)]
pub struct QMat {
    pub ty: QType,
    pub n: usize,
    pub k: usize,
    pub ptr: *const u8,
}
unsafe impl Send for QMat {}
unsafe impl Sync for QMat {}

impl QMat {
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.k)
    }
    pub fn bytes(&self) -> usize {
        self.n * self.row_bytes()
    }
    pub fn rows(&self, r0: usize, r1: usize) -> QMat {
        assert!(r1 <= self.n && r0 <= r1);
        QMat { ty: self.ty, n: r1 - r0, k: self.k, ptr: unsafe { self.ptr.add(r0 * self.row_bytes()) } }
    }
    pub fn row_ptr(&self, r: usize) -> *const u8 {
        unsafe { self.ptr.add(r * self.row_bytes()) }
    }
    /// Dequantise row `r` into `out` (length k).
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let p = self.row_ptr(r);
        let k = self.k;
        let t = f16_table();
        unsafe {
            match self.ty {
                QType::Q8 => {
                    for g in 0..k / G {
                        let b = p.add(g * 34);
                        let d = t.get(rd16(b));
                        for j in 0..G {
                            out[g * G + j] = d * (*b.add(2 + j) as i8) as f32;
                        }
                    }
                }
                QType::Q4A => {
                    for g in 0..k / G {
                        let b = p.add(g * 20);
                        let d = t.get(rd16(b));
                        let m = t.get(rd16(b.add(2)));
                        for j in 0..16 {
                            let c = *b.add(4 + j);
                            out[g * G + j] = d * (c & 15) as f32 + m;
                            out[g * G + 16 + j] = d * (c >> 4) as f32 + m;
                        }
                    }
                }
                QType::Q4S => {
                    for g in 0..k / G {
                        let b = p.add(g * 18);
                        let d = t.get(rd16(b));
                        for j in 0..16 {
                            let c = *b.add(2 + j);
                            out[g * G + j] = d * ((c & 15) as f32 - 8.0);
                            out[g * G + 16 + j] = d * ((c >> 4) as f32 - 8.0);
                        }
                    }
                }
                QType::Q5A => {
                    for g in 0..k / G {
                        let b = p.add(g * 24);
                        let d = t.get(rd16(b));
                        let m = t.get(rd16(b.add(2)));
                        let qs = q5a_codes(b);
                        for j in 0..G {
                            out[g * G + j] = d * qs[j] as f32 + m;
                        }
                    }
                }
                QType::Q6S => {
                    for g in 0..k / G {
                        let b = p.add(g * 26);
                        let d = t.get(rd16(b));
                        let qs = q6s_codes(b);
                        for j in 0..G {
                            out[g * G + j] = d * (qs[j] as f32 - 32.0);
                        }
                    }
                }
                QType::Bf16 => {
                    for j in 0..k {
                        out[j] = bf16_to_f32(rd16(p.add(2 * j)));
                    }
                }
                QType::F32 => {
                    std::ptr::copy_nonoverlapping(p as *const f32, out.as_mut_ptr(), k);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn rd16(p: *const u8) -> u16 {
    u16::from_le_bytes([*p, *p.add(1)])
}

/// Codes 0..31 of one q5a group (b = group start).
#[inline(always)]
unsafe fn q5a_codes(b: *const u8) -> [u8; G] {
    let hb = u32::from_le_bytes([*b.add(20), *b.add(21), *b.add(22), *b.add(23)]);
    let mut q = [0u8; G];
    for j in 0..16 {
        let c = *b.add(4 + j);
        q[j] = (c & 15) | ((((hb >> j) & 1) as u8) << 4);
        q[j + 16] = (c >> 4) | ((((hb >> (j + 16)) & 1) as u8) << 4);
    }
    q
}

/// Codes 0..63 of one q6s group (b = group start).
#[inline(always)]
unsafe fn q6s_codes(b: *const u8) -> [u8; G] {
    let mut q = [0u8; G];
    for j in 0..16 {
        let c = *b.add(2 + j);
        q[j] = c & 15;
        q[j + 16] = c >> 4;
    }
    for j in 0..8 {
        let h = *b.add(18 + j);
        q[j] |= (h & 3) << 4;
        q[j + 8] |= ((h >> 2) & 3) << 4;
        q[j + 16] |= ((h >> 4) & 3) << 4;
        q[j + 24] |= ((h >> 6) & 3) << 4;
    }
    q
}

// ------------------------------------------------------------------ activations

/// Activations [t, k] quantised per token in blocks of 32.
pub struct Act {
    pub t: usize,
    pub k: usize,
    pub xq: Vec<i8>,
    pub xd: Vec<f32>,   // t * k/32 block scales
    pub xsum: Vec<f32>, // t * k/32 : d * sum(q)  (for the q4a min term)
    pub xf: Vec<f32>,   // the f32 input (for bf16/f32 matrices)
    /// Residual ("x2") activations: x ~= xd*xq + xd2*xq2 with xd2 = xd/254, i.e. a second int8
    /// pass over the rounding error of the first (~15-bit activations). Enabled by act_x2().
    pub x2: bool,
    pub xq2: Vec<i8>,
    pub xd2: Vec<f32>,
    pub xsum2: Vec<f32>,
}

/// Residual int8 ("x2") activations: on by default in Vargfell (they bring the Rust engine to the
/// f32-activation simulation on the quality gate); VARGFELL_ACT_X2=0 turns them off.
pub fn act_x2() -> bool {
    static X2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *X2.get_or_init(|| std::env::var("VARGFELL_ACT_X2").map(|v| v != "0").unwrap_or(true))
}

impl Default for Act {
    fn default() -> Self {
        Act::new()
    }
}

impl Act {
    pub fn new() -> Act {
        Act { t: 0, k: 0, xq: Vec::new(), xd: Vec::new(), xsum: Vec::new(), xf: Vec::new(), x2: act_x2(), xq2: Vec::new(), xd2: Vec::new(), xsum2: Vec::new() }
    }
    pub fn quantize(&mut self, x: &[f32], t: usize, k: usize) {
        assert_eq!(x.len(), t * k);
        assert!(k % G == 0, "k={k} not a multiple of 32");
        self.t = t;
        self.k = k;
        self.xq.resize(t * k, 0);
        self.xd.resize(t * k / G, 0.0);
        self.xsum.resize(t * k / G, 0.0);
        self.xf.clear();
        self.xf.extend_from_slice(x);
        for b in 0..t * k / G {
            let src = &x[b * G..(b + 1) * G];
            let amax = src.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let dst = &mut self.xq[b * G..(b + 1) * G];
            let mut s = 0i32;
            for j in 0..G {
                let q = (src[j] * id).round() as i32;
                let q = q.clamp(-127, 127);
                dst[j] = q as i8;
                s += q;
            }
            self.xd[b] = d;
            self.xsum[b] = d * s as f32;
        }
        if self.x2 {
            self.xq2.resize(t * k, 0);
            self.xd2.resize(t * k / G, 0.0);
            self.xsum2.resize(t * k / G, 0.0);
            for b in 0..t * k / G {
                let d = self.xd[b];
                let d2 = d / 254.0;
                let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
                let mut s = 0i32;
                for j in 0..G {
                    let r = x[b * G + j] - self.xq[b * G + j] as f32 * d;
                    let q = ((r * id2).round() as i32).clamp(-127, 127);
                    self.xq2[b * G + j] = q as i8;
                    s += q;
                }
                self.xd2[b] = d2;
                self.xsum2[b] = d2 * s as f32;
            }
        }
    }
}

// ------------------------------------------------------------------ kernels

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// out[t][n] = W · x[t]  (out overwritten)
pub fn matmul(pool: &Pool, w: &QMat, a: &Act, out: &mut [f32]) {
    assert_eq!(a.k, w.k, "k mismatch");
    assert_eq!(out.len(), a.t * w.n);
    let rows_per_task = if a.t == 1 { 16 } else { 8 };
    let tasks = w.n.div_ceil(rows_per_task);
    let o = SendPtr(out.as_mut_ptr());
    pool.run(tasks, |task| {
        let r0 = task * rows_per_task;
        let r1 = (r0 + rows_per_task).min(w.n);
        let o = o;
        unsafe { rows_kernel(w, a, r0, r1, o.0, w.n) };
    });
}

/// Same as `matmul` but on the calling thread only (used inside parallel expert jobs).
pub fn matmul_st(w: &QMat, a: &Act, out: &mut [f32]) {
    assert_eq!(a.k, w.k);
    assert_eq!(out.len(), a.t * w.n);
    unsafe { rows_kernel(w, a, 0, w.n, out.as_mut_ptr(), w.n) };
}

/// Rows [r0,r1) of W against every token; writes out[t*ld + r].
pub unsafe fn rows_kernel(w: &QMat, a: &Act, r0: usize, r1: usize, out: *mut f32, ld: usize) {
    let t = a.t;
    let k = w.k;
    let ng = k / G;
    // VARGFELL_ACT_F32=1 (diagnostic): quantised weights against the f32 activations instead of
    // the int8 per-32 activation blocks, i.e. isolates the weight error from the activation error.
    static ACT_F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let act_f32 = *ACT_F32.get_or_init(|| std::env::var_os("VARGFELL_ACT_F32").is_some_and(|v| v != "0"));
    match w.ty {
        QType::Q8 | QType::Q4A | QType::Q4S | QType::Q5A | QType::Q6S if act_f32 => {
            let mut buf = vec![0f32; k];
            for r in r0..r1 {
                w.dequant_row(r, &mut buf);
                for ti in 0..t {
                    *out.add(ti * ld + r) = dot_f32(&buf, &a.xf[ti * k..(ti + 1) * k]);
                }
            }
        }
        QType::Q8 | QType::Q4A | QType::Q4S | QType::Q5A | QType::Q6S => {
            for r in r0..r1 {
                let row = w.row_ptr(r);
                for ti in 0..t {
                    let one = |xq: *const i8, xd: *const f32, xs: *const f32| match w.ty {
                        QType::Q8 => dot_q8(row, xq, xd, ng),
                        QType::Q4A => dot_q4a(row, xq, xd, xs, ng),
                        QType::Q5A => dot_q5a(row, xq, xd, xs, ng),
                        QType::Q6S => dot_q6s(row, xq, xd, ng),
                        _ => dot_q4s(row, xq, xd, ng),
                    };
                    #[cfg(target_arch = "aarch64")]
                    if a.x2 && w.ty == QType::Q8 {
                        // fused: one weight load, hi/lo SDOTs combined in int32 (hi*254 + lo)
                        *out.add(ti * ld + r) = dot_q8_x2(row, a.xq.as_ptr().add(ti * k), a.xq2.as_ptr().add(ti * k), a.xd2.as_ptr().add(ti * ng), ng);
                        continue;
                    }
                    let mut v = one(a.xq.as_ptr().add(ti * k), a.xd.as_ptr().add(ti * ng), a.xsum.as_ptr().add(ti * ng));
                    if a.x2 {
                        // second pass over the residual (row is hot in L1); the min term of q4a/q5a
                        // splits exactly: m*sum(x) = m*(xsum + xsum2)
                        v += one(a.xq2.as_ptr().add(ti * k), a.xd2.as_ptr().add(ti * ng), a.xsum2.as_ptr().add(ti * ng));
                    }
                    *out.add(ti * ld + r) = v;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        QType::Bf16 => {
            // NEON: bf16 -> f32 by a 16-bit left shift, 16 weights per step, 4 accumulators
            for r in r0..r1 {
                let row = w.row_ptr(r) as *const u16;
                for ti in 0..t {
                    *out.add(ti * ld + r) = dot_bf16(row, a.xf.as_ptr().add(ti * k), k);
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        QType::Bf16 => {
            let mut buf = vec![0f32; k];
            for r in r0..r1 {
                w.dequant_row(r, &mut buf);
                for ti in 0..t {
                    *out.add(ti * ld + r) = dot_f32(&buf, &a.xf[ti * k..(ti + 1) * k]);
                }
            }
        }
        QType::F32 => {
            for r in r0..r1 {
                let row = std::slice::from_raw_parts(w.row_ptr(r) as *const f32, k);
                for ti in 0..t {
                    *out.add(ti * ld + r) = dot_f32(row, &a.xf[ti * k..(ti + 1) * k]);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_bf16(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= k {
        let v0 = vld1q_u16(w.add(i));
        let v1 = vld1q_u16(w.add(i + 8));
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(v0))), vld1q_f32(x.add(i)));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(v0))), vld1q_f32(x.add(i + 4)));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(v1))), vld1q_f32(x.add(i + 8)));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(v1))), vld1q_f32(x.add(i + 12)));
        i += 16;
    }
    let mut r = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < k {
        r += f32::from_bits((*w.add(i) as u32) << 16) * *x.add(i);
        i += 1;
    }
    r
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s = [0f32; 8];
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            s[j] += a[i + j] * b[i + j];
        }
        i += 8;
    }
    let mut r: f32 = s.iter().sum();
    while i < n {
        r += a[i] * b[i];
        i += 1;
    }
    r
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(mut acc: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    std::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b, options(pure, nomem, nostack));
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q8(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut g = 0;
    while g + 1 < ng {
        let b0 = row.add(g * 34);
        let b1 = row.add(g * 34 + 34);
        let p0 = sdot(sdot(vdupq_n_s32(0), vld1q_s8(b0.add(2) as *const i8), vld1q_s8(xq.add(g * 32))), vld1q_s8(b0.add(18) as *const i8), vld1q_s8(xq.add(g * 32 + 16)));
        let p1 = sdot(sdot(vdupq_n_s32(0), vld1q_s8(b1.add(2) as *const i8), vld1q_s8(xq.add(g * 32 + 32))), vld1q_s8(b1.add(18) as *const i8), vld1q_s8(xq.add(g * 32 + 48)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), tab.get(rd16(b1)) * *xd.add(g + 1));
        g += 2;
    }
    if g < ng {
        let b0 = row.add(g * 34);
        let p0 = sdot(sdot(vdupq_n_s32(0), vld1q_s8(b0.add(2) as *const i8), vld1q_s8(xq.add(g * 32))), vld1q_s8(b0.add(18) as *const i8), vld1q_s8(xq.add(g * 32 + 16)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

/// q8 weights x residual int8 activations: sum_g wd*xd2*(254*<w,q1> + <w,q2>), xd2 = xd/254.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q8_x2(row: *const u8, xq: *const i8, xq2: *const i8, xd2: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut g = 0;
    while g < ng {
        let b0 = row.add(g * 34);
        let w0 = vld1q_s8(b0.add(2) as *const i8);
        let w1 = vld1q_s8(b0.add(18) as *const i8);
        let ph = sdot(sdot(vdupq_n_s32(0), w0, vld1q_s8(xq.add(g * 32))), w1, vld1q_s8(xq.add(g * 32 + 16)));
        let pl = sdot(sdot(vdupq_n_s32(0), w0, vld1q_s8(xq2.add(g * 32))), w1, vld1q_s8(xq2.add(g * 32 + 16)));
        let p = vmlaq_n_s32(pl, ph, 254);
        let sc = tab.get(rd16(b0)) * *xd2.add(g);
        if g & 1 == 0 {
            acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p), sc);
        } else {
            acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p), sc);
        }
        g += 1;
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q4a(row: *const u8, xq: *const i8, xd: *const f32, xs: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mask = vdupq_n_u8(15);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut mins = 0f32;
    let mut g = 0;
    while g + 1 < ng {
        let b0 = row.add(g * 20);
        let b1 = row.add(g * 20 + 20);
        let v0 = vld1q_u8(b0.add(4));
        let v1 = vld1q_u8(b1.add(4));
        let p0 = sdot(sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(v0, mask)), vld1q_s8(xq.add(g * 32))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(v0)), vld1q_s8(xq.add(g * 32 + 16)));
        let p1 = sdot(sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(v1, mask)), vld1q_s8(xq.add(g * 32 + 32))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(v1)), vld1q_s8(xq.add(g * 32 + 48)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), tab.get(rd16(b1)) * *xd.add(g + 1));
        mins += tab.get(rd16(b0.add(2))) * *xs.add(g) + tab.get(rd16(b1.add(2))) * *xs.add(g + 1);
        g += 2;
    }
    if g < ng {
        let b0 = row.add(g * 20);
        let v0 = vld1q_u8(b0.add(4));
        let p0 = sdot(sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(v0, mask)), vld1q_s8(xq.add(g * 32))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(v0)), vld1q_s8(xq.add(g * 32 + 16)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
        mins += tab.get(rd16(b0.add(2))) * *xs.add(g);
    }
    vaddvq_f32(vaddq_f32(acc0, acc1)) + mins
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q4s(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mask = vdupq_n_u8(15);
    let eight = vdupq_n_s8(8);
    let mut acc0 = vdupq_n_f32(0.0);
    for g in 0..ng {
        let b0 = row.add(g * 18);
        let v0 = vld1q_u8(b0.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v0)), eight);
        let p0 = sdot(sdot(vdupq_n_s32(0), lo, vld1q_s8(xq.add(g * 32))), hi, vld1q_s8(xq.add(g * 32 + 16)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
    }
    vaddvq_f32(acc0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q5a(row: *const u8, xq: *const i8, xd: *const f32, xs: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mask = vdupq_n_u8(15);
    let bits = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let idx_lo = vld1q_u8([0u8, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1].as_ptr());
    let idx_hi = vld1q_u8([2u8, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3].as_ptr());
    let sixteen = vdupq_n_u8(16);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut mins = 0f32;
    for g in 0..ng {
        let b0 = row.add(g * 24);
        let v0 = vld1q_u8(b0.add(4));
        let hb = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([*b0.add(20), *b0.add(21), *b0.add(22), *b0.add(23)])));
        let h_lo = vandq_u8(vtstq_u8(vqtbl1q_u8(hb, idx_lo), bits), sixteen);
        let h_hi = vandq_u8(vtstq_u8(vqtbl1q_u8(hb, idx_hi), bits), sixteen);
        let lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v0, mask), h_lo));
        let hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(v0), h_hi));
        let p0 = sdot(sdot(vdupq_n_s32(0), lo, vld1q_s8(xq.add(g * 32))), hi, vld1q_s8(xq.add(g * 32 + 16)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
        mins += tab.get(rd16(b0.add(2))) * *xs.add(g);
    }
    vaddvq_f32(acc0) + mins
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q6s(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    use std::arch::aarch64::*;
    let tab = f16_table();
    let mask = vdupq_n_u8(15);
    let three = vdupq_n_u8(3);
    let off = vdupq_n_s8(32);
    let mut acc0 = vdupq_n_f32(0.0);
    for g in 0..ng {
        let b0 = row.add(g * 26);
        let v0 = vld1q_u8(b0.add(2));
        let h8 = vld1_u8(b0.add(18));
        let h_lo = vandq_u8(vcombine_u8(h8, vshr_n_u8::<2>(h8)), three);
        let h_hi = vandq_u8(vcombine_u8(vshr_n_u8::<4>(h8), vshr_n_u8::<6>(h8)), three);
        let lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v0, mask), vshlq_n_u8::<4>(h_lo))), off);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(v0), vshlq_n_u8::<4>(h_hi))), off);
        let p0 = sdot(sdot(vdupq_n_s32(0), lo, vld1q_s8(xq.add(g * 32))), hi, vld1q_s8(xq.add(g * 32 + 16)));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), tab.get(rd16(b0)) * *xd.add(g));
    }
    vaddvq_f32(acc0)
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn dot_q5a(row: *const u8, xq: *const i8, xd: *const f32, xs: *const f32, ng: usize) -> f32 {
    let tab = f16_table();
    let mut s = 0f32;
    for g in 0..ng {
        let b = row.add(g * 24);
        let qs = q5a_codes(b);
        let mut i = 0i32;
        for j in 0..G {
            i += qs[j] as i32 * *xq.add(g * G + j) as i32;
        }
        s += tab.get(rd16(b)) * *xd.add(g) * i as f32 + tab.get(rd16(b.add(2))) * *xs.add(g);
    }
    s
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn dot_q6s(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    let tab = f16_table();
    let mut s = 0f32;
    for g in 0..ng {
        let b = row.add(g * 26);
        let qs = q6s_codes(b);
        let mut i = 0i32;
        for j in 0..G {
            i += (qs[j] as i32 - 32) * *xq.add(g * G + j) as i32;
        }
        s += tab.get(rd16(b)) * *xd.add(g) * i as f32;
    }
    s
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn dot_q8(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    let tab = f16_table();
    let mut s = 0f32;
    for g in 0..ng {
        let b = row.add(g * 34);
        let mut i = 0i32;
        for j in 0..G {
            i += (*b.add(2 + j) as i8) as i32 * *xq.add(g * G + j) as i32;
        }
        s += tab.get(rd16(b)) * *xd.add(g) * i as f32;
    }
    s
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn dot_q4a(row: *const u8, xq: *const i8, xd: *const f32, xs: *const f32, ng: usize) -> f32 {
    let tab = f16_table();
    let mut s = 0f32;
    for g in 0..ng {
        let b = row.add(g * 20);
        let mut i = 0i32;
        for j in 0..16 {
            let c = *b.add(4 + j);
            i += (c & 15) as i32 * *xq.add(g * G + j) as i32 + (c >> 4) as i32 * *xq.add(g * G + 16 + j) as i32;
        }
        s += tab.get(rd16(b)) * *xd.add(g) * i as f32 + tab.get(rd16(b.add(2))) * *xs.add(g);
    }
    s
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn dot_q4s(row: *const u8, xq: *const i8, xd: *const f32, ng: usize) -> f32 {
    let tab = f16_table();
    let mut s = 0f32;
    for g in 0..ng {
        let b = row.add(g * 18);
        let mut i = 0i32;
        for j in 0..16 {
            let c = *b.add(2 + j);
            i += ((c & 15) as i32 - 8) * *xq.add(g * G + j) as i32 + ((c >> 4) as i32 - 8) * *xq.add(g * G + 16 + j) as i32;
        }
        s += tab.get(rd16(b)) * *xd.add(g) * i as f32;
    }
    s
}

// ------------------------------------------------------------------ quantisers

/// Round-to-nearest symmetric int8 per group of 32 (scale rounded to f16 first).
pub fn quant_q8_row(w: &[f32], out: &mut Vec<u8>) {
    for g in w.chunks(G) {
        let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
        let dh = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(dh);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&dh.to_le_bytes());
        for &v in g {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i32) as i8 as u8);
        }
    }
}

/// Symmetric 4-bit (q-8) with an importance-weighted scale search per group.
pub fn quant_q4s_row(w: &[f32], imp: Option<&[f32]>, out: &mut Vec<u8>) {
    for (gi, g) in w.chunks(G).enumerate() {
        let wt = group_weights(g, imp.map(|i| &i[gi * G..(gi + 1) * G]));
        let d = search_sym(g, &wt, -8.0, 7.0);
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut c = [0u8; 16];
        for j in 0..16 {
            let lo = ((g[j] * id).round().clamp(-8.0, 7.0) + 8.0) as u8;
            let hi = ((g[j + 16] * id).round().clamp(-8.0, 7.0) + 8.0) as u8;
            c[j] = lo | (hi << 4);
        }
        out.extend_from_slice(&c);
    }
}

/// Symmetric 6-bit (q-32) with the same importance-weighted scale search.
pub fn quant_q6s_row(w: &[f32], imp: Option<&[f32]>, out: &mut Vec<u8>) {
    for (gi, g) in w.chunks(G).enumerate() {
        let wt = group_weights(g, imp.map(|i| &i[gi * G..(gi + 1) * G]));
        let d = search_sym(g, &wt, -32.0, 31.0);
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0u8; G];
        for j in 0..G {
            q[j] = ((g[j] * id).round().clamp(-32.0, 31.0) + 32.0) as u8;
        }
        let mut c = [0u8; 24];
        for j in 0..16 {
            c[j] = (q[j] & 15) | ((q[j + 16] & 15) << 4);
        }
        for j in 0..8 {
            c[16 + j] = (q[j] >> 4) | ((q[j + 8] >> 4) << 2) | ((q[j + 16] >> 4) << 4) | ((q[j + 24] >> 4) << 6);
        }
        out.extend_from_slice(&c);
    }
}

/// Importance-weighted symmetric scale search (codes qmin..qmax); returns the f16-rounded scale.
fn search_sym(g: &[f32], wt: &[f32; G], qmin: f32, qmax: f32) -> f32 {
    {
        let amax_i = (0..G).max_by(|&a, &b| g[a].abs().partial_cmp(&g[b].abs()).unwrap()).unwrap();
        let amax = g[amax_i];
        let mut best = (f32::MAX, 0f32);
        if amax != 0.0 {
            for is in -9..=9 {
                // candidate: the extreme value maps to qmin (+ perturbations)
                let base = qmin + 0.1 * is as f32;
                let d0 = amax / base;
                // weighted least-squares refit of d for the rounded codes
                let (mut sxq, mut sqq) = (0f32, 0f32);
                let mut qs = [0f32; G];
                for j in 0..G {
                    let q = (g[j] / d0).round().clamp(qmin, qmax);
                    qs[j] = q;
                    sxq += wt[j] * g[j] * q;
                    sqq += wt[j] * q * q;
                }
                if sqq <= 0.0 {
                    continue;
                }
                for d in [d0, sxq / sqq] {
                    let d = f16_to_f32(f32_to_f16(d));
                    if d == 0.0 || !d.is_finite() {
                        continue;
                    }
                    let mut e = 0f32;
                    for j in 0..G {
                        let q = (g[j] / d).round().clamp(qmin, qmax);
                        let r = d * q - g[j];
                        e += wt[j] * r * r;
                    }
                    if e < best.0 {
                        best = (e, d);
                    }
                }
            }
        }
        best.1
    }
}

/// Per-weight importance inside one group: imatrix value (mean x^2 of that input
/// column on calibration data) times sqrt(sigma^2 + w^2), as llama.cpp's k-quants do.
fn group_weights(g: &[f32], imp: Option<&[f32]>) -> [f32; G] {
    let sigma2 = 2.0 * g.iter().map(|v| v * v).sum::<f32>() / G as f32;
    let mut wt = [0f32; G];
    for j in 0..G {
        let base = (sigma2 + g[j] * g[j]).sqrt();
        wt[j] = match imp {
            Some(i) => i[j].max(1e-12) * base,
            None => base,
        };
    }
    wt
}

/// Asymmetric 4-bit (scale + min, codes 0..15) per group of 32 with an
/// importance-weighted search over the scale (llama.cpp make_qkx2-style: try
/// 21 candidate scales, refit scale and min by weighted least squares for the
/// resulting codes, keep the lowest weighted error; f16 rounding of d and m is
/// part of the evaluated error).
pub fn quant_q4a_row(w: &[f32], imp: Option<&[f32]>, out: &mut Vec<u8>) {
    for (gi, g) in w.chunks(G).enumerate() {
        let wt = group_weights(g, imp.map(|i| &i[gi * G..(gi + 1) * G]));
        let (d, m) = search_qa(g, &wt, 15.0);
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(m).to_le_bytes());
        let (d, m) = (f16_to_f32(f32_to_f16(d)), f16_to_f32(f32_to_f16(m)));
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut c = [0u8; 16];
        for j in 0..16 {
            let lo = ((g[j] - m) * id).round().clamp(0.0, 15.0) as u8;
            let hi = ((g[j + 16] - m) * id).round().clamp(0.0, 15.0) as u8;
            c[j] = lo | (hi << 4);
        }
        out.extend_from_slice(&c);
    }
}

/// Asymmetric 5-bit (scale + min, codes 0..31), same search as q4a.
pub fn quant_q5a_row(w: &[f32], imp: Option<&[f32]>, out: &mut Vec<u8>) {
    for (gi, g) in w.chunks(G).enumerate() {
        let wt = group_weights(g, imp.map(|i| &i[gi * G..(gi + 1) * G]));
        let (d, m) = search_qa(g, &wt, 31.0);
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(m).to_le_bytes());
        let (d, m) = (f16_to_f32(f32_to_f16(d)), f16_to_f32(f32_to_f16(m)));
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0u8; G];
        for j in 0..G {
            q[j] = ((g[j] - m) * id).round().clamp(0.0, 31.0) as u8;
        }
        let mut c = [0u8; 16];
        let mut hb = 0u32;
        for j in 0..16 {
            c[j] = (q[j] & 15) | ((q[j + 16] & 15) << 4);
        }
        for j in 0..G {
            hb |= ((q[j] >> 4) as u32) << j;
        }
        out.extend_from_slice(&c);
        out.extend_from_slice(&hb.to_le_bytes());
    }
}

fn qa_err(g: &[f32], wt: &[f32; G], d: f32, m: f32, nmax: f32) -> f32 {
    let d = f16_to_f32(f32_to_f16(d));
    let m = f16_to_f32(f32_to_f16(m));
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut e = 0f32;
    for j in 0..G {
        let q = ((g[j] - m) * id).round().clamp(0.0, nmax);
        let r = d * q + m - g[j];
        e += wt[j] * r * r;
    }
    e
}

fn search_qa(g: &[f32], wt: &[f32; G], nmax: f32) -> (f32, f32) {
    let mut mn = g.iter().cloned().fold(f32::MAX, f32::min);
    let mx = g.iter().cloned().fold(f32::MIN, f32::max);
    if mn > 0.0 {
        mn = 0.0; // as in llama.cpp: the min never exceeds 0 (keeps zero representable)
    }
    if mx <= mn {
        return (0.0, mn);
    }
    let mut best_d = (mx - mn) / nmax;
    let mut best_m = mn;
    let mut best_e = qa_err(g, wt, best_d, best_m, nmax);
    let sw: f32 = wt.iter().sum();
    let sx: f32 = (0..G).map(|j| wt[j] * g[j]).sum();
    for is in 0..=20 {
        let iscale = (-1.0 + 0.1 * is as f32 + nmax) / (mx - mn);
        let mut sl = 0f32;
        let mut sl2 = 0f32;
        let mut sxl = 0f32;
        for j in 0..G {
            let l = (iscale * (g[j] - mn)).round().clamp(0.0, nmax);
            sl += wt[j] * l;
            sl2 += wt[j] * l * l;
            sxl += wt[j] * l * g[j];
        }
        let det = sw * sl2 - sl * sl;
        if det <= 0.0 {
            continue;
        }
        let mut d = (sw * sxl - sx * sl) / det;
        let mut m = (sl2 * sx - sl * sxl) / det;
        if m > 0.0 {
            m = 0.0;
            d = if sl2 > 0.0 { sxl / sl2 } else { d };
        }
        if !(d > 0.0) || !d.is_finite() {
            continue;
        }
        let e = qa_err(g, wt, d, m, nmax);
        if e < best_e {
            best_e = e;
            best_d = d;
            best_m = m;
        }
    }
    (best_d, best_m)
}

/// Quantise a whole [n, k] f32 matrix (row-major) to `ty`. `imp` (length k) is
/// the per-input-column importance (imatrix) used by the 4-bit formats.
pub fn quantize(ty: QType, w: &[f32], n: usize, k: usize, imp: Option<&[f32]>) -> Vec<u8> {
    assert_eq!(w.len(), n * k);
    let mut out = Vec::with_capacity(n * ty.row_bytes(k));
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        match ty {
            QType::Q8 => quant_q8_row(row, &mut out),
            QType::Q4A => quant_q4a_row(row, imp, &mut out),
            QType::Q4S => quant_q4s_row(row, imp, &mut out),
            QType::Q5A => quant_q5a_row(row, imp, &mut out),
            QType::Q6S => quant_q6s_row(row, imp, &mut out),
            QType::Bf16 => {
                for &v in row {
                    out.extend_from_slice(&crate::num::f32_to_bf16(v).to_le_bytes());
                }
            }
            QType::F32 => {
                for &v in row {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed % 20001) as f32 - 10000.0) / 10000.0
    }

    #[test]
    #[ignore]
    fn bench_x2() {
        // cargo test -p vargfell-core --release bench_x2 -- --ignored --nocapture
        for ty in [QType::Q8, QType::Q6S, QType::Bf16] {
            for &t in &[1usize, 8] {
                let (n, k) = (1024usize, 2048usize); // one expert's gate_up
                let mut s = 5u64;
                let w: Vec<f32> = (0..n * k).map(|_| rnd(&mut s) * 0.05).collect();
                let x: Vec<f32> = (0..t * k).map(|_| rnd(&mut s)).collect();
                let q = quantize(ty, &w, n, k, None);
                let m = QMat { ty, n, k, ptr: q.as_ptr() };
                let mut out = vec![0f32; t * n];
                let mut res = vec![];
                for x2 in [false, true] {
                    let mut a = Act::new();
                    a.x2 = x2;
                    let it = 300;
                    let t0 = std::time::Instant::now();
                    for _ in 0..it {
                        a.quantize(&x, t, k);
                        unsafe { rows_kernel(&m, &a, 0, n, out.as_mut_ptr(), n) };
                    }
                    res.push(t0.elapsed().as_secs_f64() / it as f64 * 1e6);
                }
                eprintln!("{ty:?} T={t}: int8 {:.0} us, x2 {:.0} us ({:.2}x), weights {:.2} MB", res[0], res[1], res[1] / res[0], q.len() as f64 / 1e6);
            }
        }
    }

    #[test]
    fn kernels_x2_match_f32() {
        // residual int8 activations must reproduce dequantised-weights x f32-activations closely
        let pool = Pool::new(3);
        for ty in [QType::Q8, QType::Q4A, QType::Q4S, QType::Q5A, QType::Q6S] {
            let (n, k, t) = (40usize, 2048usize, 3usize);
            let mut s = 7u64;
            let w: Vec<f32> = (0..n * k).map(|_| rnd(&mut s) * 0.05).collect();
            let x: Vec<f32> = (0..t * k).map(|_| rnd(&mut s) * 2.0).collect();
            let q = quantize(ty, &w, n, k, None);
            let m = QMat { ty, n, k, ptr: q.as_ptr() };
            let (mut e1, mut e2, mut nn) = (0f64, 0f64, 0f64);
            for x2 in [false, true] {
                let mut a = Act::new();
                a.x2 = x2;
                a.quantize(&x, t, k);
                let mut out = vec![0f32; t * n];
                matmul(&pool, &m, &a, &mut out);
                let mut row = vec![0f32; k];
                for r in 0..n {
                    m.dequant_row(r, &mut row);
                    for ti in 0..t {
                        let acc: f64 = (0..k).map(|c| row[c] as f64 * x[ti * k + c] as f64).sum();
                        let e = (out[ti * n + r] as f64 - acc).powi(2);
                        if x2 { e2 += e; nn += acc * acc; } else { e1 += e; }
                    }
                }
            }
            let (r1, r2) = ((e1 / nn).sqrt(), (e2 / nn).sqrt());
            assert!(r2 < r1 / 50.0 && r2 < 1e-4, "{ty:?}: int8 rel err {r1:.2e}, x2 {r2:.2e}");
        }
    }

    #[test]
    fn kernels_match_dequant() {
        let pool = Pool::new(3);
        for ty in [QType::Q8, QType::Q4A, QType::Q4S, QType::Q5A, QType::Q6S, QType::Bf16, QType::F32] {
            for &(n, k, t) in &[(37usize, 64usize, 1usize), (40, 2048, 3), (17, 512, 9)] {
                let mut s = 99u64;
                let w: Vec<f32> = (0..n * k).map(|_| rnd(&mut s) * 0.05).collect();
                let x: Vec<f32> = (0..t * k).map(|_| rnd(&mut s) * 2.0).collect();
                let q = quantize(ty, &w, n, k, None);
                let m = QMat { ty, n, k, ptr: q.as_ptr() };
                let mut a = Act::new();
                a.quantize(&x, t, k);
                let mut out = vec![0f32; t * n];
                matmul(&pool, &m, &a, &mut out);
                // reference: dequantised weights x dequantised activations
                let mut row = vec![0f32; k];
                let mut werr = 0f64;
                let mut wn = 0f64;
                for r in 0..n {
                    m.dequant_row(r, &mut row);
                    for c in 0..k {
                        werr += ((row[c] - w[r * k + c]) as f64).powi(2);
                        wn += (w[r * k + c] as f64).powi(2);
                    }
                    for ti in 0..t {
                        let mut acc = 0f64;
                        for c in 0..k {
                            let xa = if matches!(ty, QType::Bf16 | QType::F32) { x[ti * k + c] } else { a.xq[ti * k + c] as f32 * a.xd[ti * k / G + c / G] };
                            acc += row[c] as f64 * xa as f64;
                        }
                        let got = out[ti * n + r] as f64;
                        assert!((got - acc).abs() <= 1e-3 * acc.abs().max(1.0), "{ty:?} n={n} k={k} t={t} r={r}: {got} vs {acc}");
                    }
                }
                let rel = (werr / wn).sqrt();
                let lim = match ty {
                    QType::Q8 => 0.01,
                    QType::Q4A => 0.12,
                    QType::Q4S => 0.15,
                    QType::Q5A => 0.06,
                    QType::Q6S => 0.035,
                    _ => 0.005,
                };
                eprintln!("{ty:?} n={n} k={k} t={t} weight rel err {rel:.5}");
                assert!(rel < lim, "{ty:?} weight rel err {rel}");
            }
        }
    }
}

/// Cross-check helper for tools/qsim.py and tools/qwen4_ref.py: with VARGFELL_QDUMP=<dir> set,
/// writes a weight matrix, its importance vector and the q5a/q6s/q4a encodings.
#[cfg(test)]
mod dump {
    use super::*;
    #[test]
    fn qdump() {
        let Some(dir) = std::env::var_os("VARGFELL_QDUMP") else { return };
        let dir = std::path::PathBuf::from(dir);
        let (n, k) = (64usize, 512usize);
        let mut s = 7u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 20001) as f32 - 10000.0) / 10000.0
        };
        // heavy-ish tails: cube of a uniform plus a few outliers
        let w: Vec<f32> = (0..n * k).map(|i| { let u = r(); 0.02 * u * u * u + if i % 97 == 0 { 0.05 * r() } else { 0.0 } }).collect();
        let imp: Vec<f32> = (0..k).map(|_| 0.1 + r().abs()).collect();
        let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ib: Vec<u8> = imp.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("w.f32"), wb).unwrap();
        std::fs::write(dir.join("imp.f32"), ib).unwrap();
        for ty in [QType::Q4A, QType::Q5A, QType::Q6S] {
            std::fs::write(dir.join(format!("{}.bin", ty.name())), quantize(ty, &w, n, k, Some(&imp))).unwrap();
        }
    }
}
