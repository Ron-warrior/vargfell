// Vargfell NPU (Hexagon cDSP) protocol + HVX kernels, shared by
//   npu/skel.c          -> libvargfell_skel.so (runs in an unsigned PD on the phone's cDSP via FastRPC)
//   npu/test_kernels.c  -> freestanding Hexagon Linux test binary (runs under qemu-hexagon -cpu v73 in CI)
// Built with upstream clang/lld only (no Qualcomm SDK, no Qualcomm headers or files).
// The Rust host side mirrors the constants below in crates/vargfell-core/src/npu.rs: keep them in sync.
//
// Every kernel here is alignment-agnostic (unaligned HVX loads/stores) except vgf_bw_sum, which needs a
// 128-byte aligned pointer (the host passes page-aligned rpcmem buffers).
#ifndef VGF_NPU_H
#define VGF_NPU_H

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <stddef.h>

#define VGF_NPU_MAGIC 0x5647464eu /* "VGFN" */
#define VGF_NPU_PROTO 1u
#define VGF_NPU_ARCH 73u

// FastRPC method ids. 0 = open and 1 = close are called by the FastRPC framework itself.
enum {
    VGF_M_OPEN = 0,
    VGF_M_CLOSE = 1,
    VGF_M_PING = 2,   // no args: round-trip latency
    VGF_M_INFO = 3,   // out u32[32]: see VGF_INFO_*
    VGF_M_POWER = 4,  // in u32[4] {mode}, out u32[4] {rc1, rc2}: 1 = HVX power-up vote, 2 = turbo DCVS + bus vote
    VGF_M_BW = 5,     // in u32[8] {mode, passes, len, va}, [in buf data when mode 0], out u32[8]
    VGF_M_MAP = 6,    // in u32[8] {op, fd, len, stride}, out u32[8]: op 1 = HAP_mmap2 + read-touch + unmap
    VGF_M_X2DOT = 7,  // in u32[4] {rows, k}, W, Q1, Q2, WD(f32), XD(f32); out f32[rows], u32[8]
    VGF_M_INT8 = 8,   // in u32[4] {n}, a, b; out [satadd n][max n][dot4 n bytes], u32[8]
    VGF_M_FP16 = 9,   // in u32[4] {n}, a, b, c (fp16 bits); out [a*b+c n][a+b n] (fp16 bits), u32[8]
};

// INFO output words
enum {
    VGF_INFO_MAGIC = 0,
    VGF_INFO_PROTO = 1,
    VGF_INFO_ARCH = 2,
    VGF_INFO_SYMS = 3,          // bitmask of VGF_SYM_* resolved on the DSP
    VGF_INFO_HVX_LOCK_RC = 4,   // qurt_hvx_lock(128B) return code (0xffffffff = symbol missing)
    VGF_INFO_HVX_SELFTEST = 5,  // 1 = a vector add on the DSP gave the expected lanes
    VGF_INFO_VTCM_QUERY_RC = 6, // compute_resource_query_VTCM rc
    VGF_INFO_VTCM_TOTAL = 7,    // bytes
    VGF_INFO_VTCM_AVAIL = 8,    // bytes
    VGF_INFO_VTCM_ACQ_RC = 9,   // 0 = acquired, else failure step
    VGF_INFO_VTCM_ACQ_SIZE = 10, // bytes actually granted when asking for 8 MB (min 256 KB)
    VGF_INFO_TICKS_LO = 11,     // qurt_sysclock_get_hw_ticks (19.2 MHz)
    VGF_INFO_TICKS_HI = 12,
    VGF_INFO_WORDS = 32,
};

enum {
    VGF_SYM_HAP_MMAP2 = 1u << 0,
    VGF_SYM_HAP_MUNMAP2 = 1u << 1,
    VGF_SYM_HAP_POWER_SET = 1u << 2,
    VGF_SYM_QURT_HVX_LOCK = 1u << 3,
    VGF_SYM_QURT_TICKS = 1u << 4,
    VGF_SYM_VTCM_QUERY = 1u << 5,
    VGF_SYM_VTCM_ACQUIRE = 1u << 6,
};

// Status codes written to out[0] by the skel (the FastRPC return value stays 0 so the host can read them).
#define VGF_OK 0u
#define VGF_E_ARGS 0xE0000001u
#define VGF_E_ALIGN 0xE0000002u
#define VGF_E_NOSYM 0xE0000003u
#define VGF_E_MMAP 0xE0000004u
#define VGF_E_MODE 0xE0000005u

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

static inline HVX_Vector vgf_ldu(const void *p) { return *(const HVX_UVector *)p; }
static inline void vgf_stu(void *p, HVX_Vector v) { *(HVX_UVector *)p = v; }

// q8 group-32 weights x residual int8 "x2" activations (Vargfell's dot_q8_x2):
//   row = sum_g wd[g] * xd[g] * (254 * dot(W_g, Q1_g) + dot(W_g, Q2_g))
// Integer group dots are exact (vrmpy); the f32 combine runs in the same order as the CPU reference
// (build with -ffp-contract=off so no fused multiply-add changes the rounding).
// k must be a multiple of 128. gchk = rolling checksum of the int32 group dots (d1, d2) of all rows.
static inline void vgf_x2dot_rows(const int8_t *W, const int8_t *q1, const int8_t *q2, const float *wd,
                                  const float *xd, uint32_t rows, uint32_t k, float *out, uint32_t *gchk) {
    HVX_Vector lanes_v[3];
    int32_t *l1 = (int32_t *)&lanes_v[0], *l2 = (int32_t *)&lanes_v[1], *lc = (int32_t *)&lanes_v[2];
    uint32_t ng = k / 32, chk = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const int8_t *w = W + (size_t)r * k;
        const float *wdr = wd + (size_t)r * ng;
        float acc = 0.0f;
        for (uint32_t v = 0; v < k / 128; v++) {
            HVX_Vector wv = vgf_ldu(w + v * 128);
            HVX_Vector p1 = Q6_Vw_vrmpy_VbVb(wv, vgf_ldu(q1 + v * 128));
            HVX_Vector p2 = Q6_Vw_vrmpy_VbVb(wv, vgf_ldu(q2 + v * 128));
            // 254*p1 + p2 per lane (fits int32: |p| <= 4*127*127 per lane)
            lanes_v[0] = p1;
            lanes_v[1] = p2;
            lanes_v[2] = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyi_VwRh(p1, 0x00fe00fe), p2);
            for (uint32_t q = 0; q < 4; q++) {
                int32_t d1 = 0, d2 = 0, c = 0;
                for (uint32_t l = 0; l < 8; l++) { d1 += l1[q * 8 + l]; d2 += l2[q * 8 + l]; c += lc[q * 8 + l]; }
                uint32_t g = v * 4 + q;
                chk = chk * 31u + (uint32_t)d1 + 7u * (uint32_t)d2;
                acc += wdr[g] * xd[g] * (float)c;
            }
        }
        out[r] = acc;
    }
    *gchk = chk;
}

// Read `len` bytes `passes` times with HVX, summing u32 lanes (wrapping); p must be 128-byte aligned and
// len a multiple of 512. Returns the wrapping u32 sum of all words read.
static inline uint32_t vgf_bw_sum(const uint8_t *p, uint32_t len, uint32_t passes) {
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    for (uint32_t it = 0; it < passes; it++) {
        const HVX_Vector *v = (const HVX_Vector *)p;
        uint32_t n = len / 512;
        for (uint32_t i = 0; i < n; i++) {
            a0 = Q6_Vw_vadd_VwVw(a0, v[0]);
            a1 = Q6_Vw_vadd_VwVw(a1, v[1]);
            a2 = Q6_Vw_vadd_VwVw(a2, v[2]);
            a3 = Q6_Vw_vadd_VwVw(a3, v[3]);
            v += 4;
        }
    }
    HVX_Vector s = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a0, a1), Q6_Vw_vadd_VwVw(a2, a3));
    HVX_Vector tmp[1];
    tmp[0] = s;
    const uint32_t *w = (const uint32_t *)tmp;
    uint32_t sum = 0;
    for (int i = 0; i < 32; i++) sum += w[i];
    return sum;
}

// INT8 sanity: saturating add, signed max, 4-way dot (vrmpy). n multiple of 128.
// out layout: [satadd int8 n][max int8 n][dot4 int32 n/4]
static inline void vgf_int8_ops(const int8_t *a, const int8_t *b, uint32_t n, int8_t *out) {
    int8_t *sat = out, *mx = out + n;
    int32_t *dot = (int32_t *)(out + 2 * n);
    for (uint32_t i = 0; i < n; i += 128) {
        HVX_Vector va = vgf_ldu(a + i), vb = vgf_ldu(b + i);
        vgf_stu(sat + i, Q6_Vb_vadd_VbVb_sat(va, vb));
        vgf_stu(mx + i, Q6_Vb_vmax_VbVb(va, vb));
        vgf_stu(dot + i / 4, Q6_Vw_vrmpy_VbVb(va, vb));
    }
}

// FP16 sanity through the v68+ qf16 path: out1 = hf(qf16(a*b) + c), out2 = hf(qf16(a + b)).
// n multiple of 64 (64 halfs per vector).
static inline void vgf_fp16_ops(const uint16_t *a, const uint16_t *b, const uint16_t *c, uint32_t n, uint16_t *out) {
    uint16_t *o1 = out, *o2 = out + n;
    for (uint32_t i = 0; i < n; i += 64) {
        HVX_Vector va = vgf_ldu(a + i), vb = vgf_ldu(b + i), vc = vgf_ldu(c + i);
        HVX_Vector prod = Q6_Vqf16_vmpy_VhfVhf(va, vb);
        vgf_stu(o1 + i, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(prod, vc)));
        vgf_stu(o2 + i, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(va, vb)));
    }
}

// Tiny HVX self-test used by INFO: lanes i + (i * 3) must come out of a vector add.
static inline uint32_t vgf_hvx_selftest(void) {
    HVX_Vector buf[2];
    uint32_t *x = (uint32_t *)&buf[0], *y = (uint32_t *)&buf[1];
    for (uint32_t i = 0; i < 32; i++) { x[i] = i; y[i] = i * 3u; }
    buf[0] = Q6_Vw_vadd_VwVw(buf[0], buf[1]);
    for (uint32_t i = 0; i < 32; i++)
        if (x[i] != i * 4u) return 0;
    return 1;
}

// ---------------------------------------------------------------------------------------------
// Scalar references (used by the qemu tests; the Rust host has its own copies)
// ---------------------------------------------------------------------------------------------

static inline float vgf_ref_x2_row(const int8_t *w, const int8_t *q1, const int8_t *q2, const float *wdr,
                                   const float *xd, uint32_t k, uint32_t *chk) {
    float acc = 0.0f;
    for (uint32_t g = 0; g < k / 32; g++) {
        int32_t d1 = 0, d2 = 0;
        for (uint32_t j = 0; j < 32; j++) { d1 += w[g * 32 + j] * q1[g * 32 + j]; d2 += w[g * 32 + j] * q2[g * 32 + j]; }
        *chk = *chk * 31u + (uint32_t)d1 + 7u * (uint32_t)d2;
        acc += wdr[g] * xd[g] * (float)(254 * d1 + d2);
    }
    return acc;
}

static inline float vgf_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { // subnormal
            e = 113;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            u = s | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    union { uint32_t u; float f; } x = {u};
    return x.f;
}

static inline uint16_t vgf_f2h(float f) { // round to nearest even, normal range only (tests stay in range)
    union { float f; uint32_t u; } x = {f};
    uint32_t s = (x.u >> 16) & 0x8000u;
    int32_t e = (int32_t)((x.u >> 23) & 0xff) - 127 + 15;
    uint32_t m = x.u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s; // flush tiny values (not produced by the tests)
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    uint32_t h = s | ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)h;
}

#endif
