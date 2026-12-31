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
#define VGF_NPU_PROTO 2u
#define VGF_NPU_ARCH 73u

// FastRPC method ids. 0 = open and 1 = close are called by the FastRPC framework itself.
enum {
    VGF_M_OPEN = 0,
    VGF_M_CLOSE = 1,
    VGF_M_PING = 2,     // no args: round-trip latency
    VGF_M_INFO = 3,     // out u32[32]: see VGF_INFO_*
    VGF_M_POWER = 4,    // in u32[4] {mode}, out u32[4] {status, rc1, rc2, rc3}: see VGF_PWR_*
    VGF_M_BW = 5,       // in u32[8] {mode, passes, len, fd, nthreads, flags}, [in buf data when mode 0], out u32[16]
    VGF_M_MAP = 6,      // in u32[8] {op, fd, len, stride}, out u32[8]: op 1 = HAP_mmap2 + read-touch + unmap
    VGF_M_X2DOT = 7,    // in u32[4] {rows, k}, W, Q1, Q2, WD(f32), XD(f32); out f32[rows], u32[8]
    VGF_M_INT8 = 8,     // in u32[4] {n}, a, b; out [satadd n][max n][dot4 n bytes], u32[8]
    VGF_M_FP16 = 9,     // in u32[4] {n}, a, b, c (fp16 bits); out [a*b+c n][a+b n] (fp16 bits), u32[8]
    VGF_M_DOORBELL = 10, // in u32[8] {fd, len, idle_ms, max_ms, flags}, out u32[8]: persistent shared-memory server
    VGF_M_VTCM = 11,    // in u32[16] (see m_vtcm), in act buf, out u32[32]
    VGF_M_EXPERT = 12,  // in u32[16] (see m_expert), in act buf, out f32 buf, out u32[16]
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
    VGF_INFO_VTCM_ACQ_RC = 9,   // 0 = acquired, else VGF_VTCM_E_* step (or VGF_E_NOSYM)
    VGF_INFO_VTCM_ACQ_SIZE = 10, // bytes granted (strategy 1: v2 single page of the available size)
    VGF_INFO_TICKS_LO = 11,     // qurt_sysclock_get_hw_ticks (19.2 MHz)
    VGF_INFO_TICKS_HI = 12,
    VGF_INFO_MAX_THREADS = 13,  // worker threads the skel can start (VGF_MAXTH)
    VGF_INFO_PRIO = 14,         // priority of the FastRPC thread (0xffffffff = unknown)
    VGF_INFO_VTCM_ASK = 15,     // bytes asked for by the INFO acquire
    VGF_INFO_WORDS = 32,
};

enum {
    VGF_SYM_HAP_MMAP2 = 1u << 0,
    VGF_SYM_HAP_MUNMAP2 = 1u << 1,
    VGF_SYM_HAP_POWER_SET = 1u << 2,
    VGF_SYM_QURT_HVX_LOCK = 1u << 3,
    VGF_SYM_QURT_TICKS = 1u << 4,
    VGF_SYM_VTCM_QUERY = 1u << 5,
    VGF_SYM_VTCM_ACQUIRE = 1u << 6,   // compute_resource_* v2 set (attr_init, set_vtcm_param_v2, acquire, get_vtcm_ptr_v2, release)
    VGF_SYM_THREAD = 1u << 7,         // qurt_thread_create + qurt_thread_join
    VGF_SYM_VTCM_V1 = 1u << 8,        // compute_resource_attr_set_vtcm_param + attr_get_vtcm_ptr
    VGF_SYM_VTCM_LEGACY = 1u << 9,    // HAP_request_VTCM + HAP_release_VTCM
    VGF_SYM_THREAD_PRIO = 1u << 10,   // qurt_thread_get_id + qurt_thread_get_priority
};

// Status codes written to out[0] by the skel (the FastRPC return value stays 0 so the host can read them).
#define VGF_OK 0u
#define VGF_E_ARGS 0xE0000001u
#define VGF_E_ALIGN 0xE0000002u
#define VGF_E_NOSYM 0xE0000003u
#define VGF_E_MMAP 0xE0000004u
#define VGF_E_MODE 0xE0000005u
#define VGF_E_BUSY 0xE0000006u    // another call is using the worker threads
#define VGF_E_THREAD 0xE0000007u  // qurt_thread_create failed for at least one worker (out words say how many ran)
#define VGF_E_VTCM 0xE0000008u    // VTCM acquire failed or too small
#define VGF_E_TIMEOUT 0xE0000009u

// VTCM acquire failure steps (VGF_INFO_VTCM_ACQ_RC and m_vtcm probe words)
#define VGF_VTCM_E_ACQUIRE 1u // compute_resource_acquire returned 0 / HAP_request_VTCM returned NULL
#define VGF_VTCM_E_PTR 2u     // acquired but the pointer query failed
#define VGF_VTCM_STRATEGIES 6u

// Power modes (VGF_M_POWER in[0])
#define VGF_PWR_HVX 1u   // HAP_power_set_HVX power_up
#define VGF_PWR_TURBO 2u // DCVS v3: DCVS off, core + bus TURBO_PLUS, sleep disabled; + mips/bus-bandwidth vote
#define VGF_PWR_MAX 3u   // apptype compute; DCVS v3: DCVS off, sleep latency 10 us, core NOM_PLUS..TURBO_PLUS (target
                         // TURBO_PLUS), bus MAX; sleep disabled; + mips/bus-bandwidth vote
#define VGF_PWR_BURST 4u // DCVS v3: DCVS off, core + bus MAX corner, sleep latency 10 us, sleep disabled

// HAP_power_request_t byte offsets. Hexagon's ABI packs enums into the smallest integer that holds their values,
// so most enum fields are one byte. Offsets were checked by compiling the public header layout for
// hexagonv73 with upstream clang (sizeof 120); the Hexagon SDK uses the same ABI. We write bytes, not structs, so
// this file needs no SDK header.
enum {
    VGF_PR_TYPE = 0,                 // request type (enum, 1 byte)
    VGF_PR_SIZE = 120,
    VGF_PR_TYPE_MIPS_BW = 1, VGF_PR_TYPE_HVX = 2, VGF_PR_TYPE_APPTYPE = 3, VGF_PR_TYPE_DCVS_V3 = 12,
    VGF_PR_HVX_POWER_UP = 8,
    VGF_PR_APPTYPE = 8, VGF_PR_APPTYPE_COMPUTE = 4,
    VGF_PR_MIPS_SET = 8, VGF_PR_MIPS_PER_THREAD = 12, VGF_PR_MIPS_TOTAL = 16, VGF_PR_BW_SET = 20,
    VGF_PR_BW_BYTES = 24, VGF_PR_BW_PCT = 32, VGF_PR_MIPS_LAT_SET = 34, VGF_PR_MIPS_LAT = 36,
    VGF_PR_D3_SET_DCVS = 8, VGF_PR_D3_DCVS_ENABLE = 9, VGF_PR_D3_OPTION = 10, VGF_PR_D3_SET_LATENCY = 11,
    VGF_PR_D3_LATENCY = 12, VGF_PR_D3_SET_CORE = 16, VGF_PR_D3_CORE_TARGET = 20, VGF_PR_D3_CORE_MIN = 21,
    VGF_PR_D3_CORE_MAX = 22, VGF_PR_D3_SET_BUS = 36, VGF_PR_D3_BUS_TARGET = 40, VGF_PR_D3_BUS_MIN = 41,
    VGF_PR_D3_BUS_MAX = 42, VGF_PR_D3_SET_SLEEP = 84, VGF_PR_D3_SLEEP_DISABLE = 85,
    VGF_CORNER_NOM_PLUS = 5, VGF_CORNER_TURBO = 6, VGF_CORNER_TURBO_PLUS = 7, VGF_CORNER_MAX = 255,
};

// Worker threads (qurt) and limits
#define VGF_MAXTH 4u      // v73 cDSP: 4 HVX-128B contexts
#define VGF_MAXT 4u       // tokens per matvec call (decode 1, MTP verify 3)
#define VGF_STACK 16384u  // bytes per worker stack (static, two banks)

// BW flags
#define VGF_BW_L2FETCH 1u

// Doorbell shared-buffer layout (byte offsets in the fastrpc_mmap-ed rpcmem buffer; separate cache lines)
#define VGF_DB_REQ 0u     // host -> DSP: sequence number (VGF_DB_STOP ends the server)
#define VGF_DB_ACK 256u   // DSP -> host: last sequence number seen
#define VGF_DB_STATE 512u // DSP -> host: 1 = serving, 2 = exited
#define VGF_DB_STOP 0xffffffffu
#define VGF_DB_CACHEOPS 1u // flags bit 0: DSP invalidates the request line before each read and cleans the ack line
// doorbell exit reasons (out[2])
#define VGF_DB_R_STOP 1u
#define VGF_DB_R_IDLE 2u
#define VGF_DB_R_MAX 3u

// Expert matvec ("x2 matvec") DSP weight layout, per matrix [n rows, k cols], n % 32 == 0, k % 32 == 0:
//   for each row block rb (32 rows), for each 32-column group g: one 1152-byte block =
//     8 HVX vectors of weights: vector j, byte 4*r + c = W[32*rb + r][32*g + 4*j + c] + 128 (unsigned)
//     1 HVX vector of 32 f32 scales: scale[32*rb + r][g]
// so one vrmpy(vector, 4 activation bytes) gives the 4-column partial dot of 32 rows at once.
#define VGF_BLK 1152u
#define VGF_MV_HVX 1u     // combine the group sums with HVX qf32 (else scalar f32, the qemu-testable path)
#define VGF_MV_L2FETCH 2u // l2fetch the next blocks while computing
#define VGF_EX_VERIFY 4u  // m_expert: run one expert on the calling thread and return its outputs
#define VGF_EX_INLINE 8u  // m_expert: no worker threads; the calling thread runs every job
// Qwen4-35B-A3B routed/shared expert: hidden 2048, moe_intermediate 512. gate_up = [1024, 2048] (gate and up rows
// fused), down = [2048, 512].
#define VGF_EX_HID 2048u
#define VGF_EX_INTER 512u
#define VGF_EX_GU_BYTES ((2u * VGF_EX_INTER / 32u) * (VGF_EX_HID / 32u) * VGF_BLK)  // 2,359,296
#define VGF_EX_DN_BYTES ((VGF_EX_HID / 32u) * (VGF_EX_INTER / 32u) * VGF_BLK)       // 1,179,648
#define VGF_EX_BYTES (VGF_EX_GU_BYTES + VGF_EX_DN_BYTES)                            // 3,538,944
// x2 activations for one token and input width k ("xact", built by the host): q1[k] int8, q2[k] int8,
// c1[k/32] i32 = 128*sum(q1 in group), c2[k/32] i32 = 128*sum(q2 in group), xa[k/32] f32 = 254*xd2, xb[k/32] f32 = xd2.
// row = sum_g scale * (xa * (a1 - c1) + xb * (a2 - c2)), a = vrmpy sums against the +128 weights.
#define VGF_XACT_BYTES(k) (2u * (k) + 16u * ((k) / 32u))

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

// Cache maintenance and prefetch (user-mode Hexagon instructions; qemu treats them as no-ops).
static inline void vgf_dc_inval(const volatile void *p) { __asm__ volatile("dccleaninva(%0)" ::"r"(p) : "memory"); }
static inline void vgf_dc_clean(const volatile void *p) { __asm__ volatile("dccleana(%0)" ::"r"(p) : "memory"); }
static inline void vgf_barrier(void) { __asm__ volatile("barrier" ::: "memory"); }
static inline void vgf_pause(void) { __asm__ volatile("pause(#64)" ::: "memory"); }
// l2fetch(Rs, Rt): Rt = stride[31:16] | width[15:8] | height[7:0]; here width = stride = 128 bytes, `lines` rows.
static inline void vgf_l2fetch(const void *p, uint32_t lines) {
    __asm__ volatile("l2fetch(%0,%1)" ::"r"(p), "r"((128u << 16) | (128u << 8) | (lines & 0xffu)) : "memory");
}

// vgf_bw_sum with l2fetch 16 KB ahead of the reads (never past p + len).
static inline uint32_t vgf_bw_sum_pf(const uint8_t *p, uint32_t len, uint32_t passes) {
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    for (uint32_t it = 0; it < passes; it++) {
        const HVX_Vector *v = (const HVX_Vector *)p;
        uint32_t n = len / 512;
        for (uint32_t i = 0; i < n; i++) {
            if ((i & 7u) == 0 && (i + 40u) * 512u + 4096u <= len) vgf_l2fetch(p + (i + 32u) * 512u, 32);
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

// HVX copy; dst, src 128-byte aligned, len a multiple of 512.
static inline void vgf_copy(void *dst, const void *src, uint32_t len) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    for (uint32_t i = 0; i < len / 512; i++) {
        HVX_Vector x0 = s[0], x1 = s[1], x2 = s[2], x3 = s[3];
        d[0] = x0; d[1] = x1; d[2] = x2; d[3] = x3;
        d += 4;
        s += 4;
    }
}

// x2 activations of one token (layout VGF_XACT_BYTES, see above)
typedef struct {
    const int8_t *q1, *q2;
    const int32_t *c1, *c2;
    const float *xa, *xb;
} vgf_xact_t;

static inline void vgf_xact_bind(vgf_xact_t *a, const uint8_t *base, uint32_t k) {
    uint32_t ng = k / 32;
    a->q1 = (const int8_t *)base;
    a->q2 = (const int8_t *)(base + k);
    a->c1 = (const int32_t *)(base + 2 * k);
    a->c2 = (const int32_t *)(base + 2 * k + 4 * ng);
    a->xa = (const float *)(base + 2 * k + 8 * ng);
    a->xb = (const float *)(base + 2 * k + 12 * ng);
}

static inline uint32_t vgf_fbits(float f) { union { float f; uint32_t u; } x = {f}; return x.u; }

// Row blocks [rb0, rb1) of a VGF_BLK-layout matrix [n, k] times T tokens of x2 activations.
// out[t * ld + row] = sum_g scale[row][g] * (xa[g] * (a1 - c1[g]) + xb[g] * (a2 - c2[g])).
// HVX path: a1 - c1 and a2 - c2 are converted to float exactly with the 1.5*2^23 trick (|value| < 2^22 since
// |sum of 32 int8*int8| <= 516,128), then combined in qf32. Scalar path: c = 254*a1 + a2 - (254*c1 + c2) in int32
// (exact), then acc += scale * (xb * (float)c) in f32 on the scalar unit (bit-exact vs vgf_ref_mv).
static inline __attribute__((always_inline)) void vgf_mv_x2_t(const uint8_t *mat, uint32_t k, const vgf_xact_t *x,
                                                              const uint32_t T, uint32_t rb0, uint32_t rb1, float *out,
                                                              uint32_t ld, const uint32_t hvx, uint32_t l2f) {
    const uint32_t ng = k / 32;
    const size_t rb_bytes = (size_t)ng * VGF_BLK;
    const HVX_Vector M = Q6_V_vsplat_R(0x4B400000); // 12582912.0f
    for (uint32_t rb = rb0; rb < rb1; rb++) {
        const uint8_t *p = mat + (size_t)rb * rb_bytes;
        const uint8_t *pend = mat + (size_t)rb1 * rb_bytes;
        HVX_Vector acc[VGF_MAXT];
        float sacc[VGF_MAXT][32];
        for (uint32_t t = 0; t < T; t++) {
            acc[t] = Q6_V_vzero();
            if (!hvx)
                for (uint32_t r = 0; r < 32; r++) sacc[t][r] = 0.0f;
        }
        for (uint32_t g = 0; g < ng; g++) {
            const uint8_t *b = p + (size_t)g * VGF_BLK;
            if (l2f && (g & 7u) == 0 && b + 5u * 8u * VGF_BLK <= pend) vgf_l2fetch(b + 4u * 8u * VGF_BLK, 72);
            const HVX_Vector *v = (const HVX_Vector *)b;
            HVX_Vector w0 = v[0], w1 = v[1], w2 = v[2], w3 = v[3], w4 = v[4], w5 = v[5], w6 = v[6], w7 = v[7];
            for (uint32_t t = 0; t < T; t++) {
                const uint32_t *qa = (const uint32_t *)(x[t].q1 + g * 32);
                const uint32_t *qb = (const uint32_t *)(x[t].q2 + g * 32);
                HVX_Vector s1 = Q6_Vw_vrmpy_VubRb(w0, qa[0]);
                HVX_Vector s2 = Q6_Vw_vrmpy_VubRb(w0, qb[0]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w1, qa[1]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w1, qb[1]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w2, qa[2]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w2, qb[2]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w3, qa[3]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w3, qb[3]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w4, qa[4]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w4, qb[4]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w5, qa[5]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w5, qb[5]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w6, qa[6]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w6, qb[6]);
                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, w7, qa[7]);
                s2 = Q6_Vw_vrmpyacc_VwVubRb(s2, w7, qb[7]);
                if (hvx) {
                    HVX_Vector f1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vsplat_R((int32_t)(0x4B400000u - (uint32_t)x[t].c1[g])));
                    HVX_Vector f2 = Q6_Vw_vadd_VwVw(s2, Q6_V_vsplat_R((int32_t)(0x4B400000u - (uint32_t)x[t].c2[g])));
                    f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(f1, M));
                    f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(f2, M));
                    HVX_Vector u = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(f1, Q6_V_vsplat_R((int32_t)vgf_fbits(x[t].xa[g]))),
                                                            Q6_Vqf32_vmpy_VsfVsf(f2, Q6_V_vsplat_R((int32_t)vgf_fbits(x[t].xb[g]))));
                    acc[t] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[t], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(u), v[8]));
                } else {
                    HVX_Vector cbuf[1];
                    cbuf[0] = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyi_VwRh(s1, 0x00fe00fe), s2),
                                              Q6_V_vsplat_R(254 * x[t].c1[g] + x[t].c2[g]));
                    const int32_t *c = (const int32_t *)cbuf;
                    const float *sc = (const float *)(b + 1024);
                    const float xb = x[t].xb[g];
                    for (uint32_t r = 0; r < 32; r++) sacc[t][r] += sc[r] * (xb * (float)c[r]);
                }
            }
        }
        for (uint32_t t = 0; t < T; t++) {
            float *o = out + (size_t)t * ld + (size_t)rb * 32;
            if (hvx) vgf_stu(o, Q6_Vsf_equals_Vqf32(acc[t]));
            else
                for (uint32_t r = 0; r < 32; r++) o[r] = sacc[t][r];
        }
    }
}

// Dispatch on token count and combine path (each case compiles to its own unrolled loop).
static inline void vgf_mv_x2(const uint8_t *mat, uint32_t k, const vgf_xact_t *x, uint32_t T, uint32_t rb0, uint32_t rb1,
                             float *out, uint32_t ld, uint32_t flags) {
    uint32_t l2f = (flags & VGF_MV_L2FETCH) != 0;
    if (flags & VGF_MV_HVX) {
        switch (T) {
        case 1: vgf_mv_x2_t(mat, k, x, 1, rb0, rb1, out, ld, 1, l2f); break;
        case 2: vgf_mv_x2_t(mat, k, x, 2, rb0, rb1, out, ld, 1, l2f); break;
        case 3: vgf_mv_x2_t(mat, k, x, 3, rb0, rb1, out, ld, 1, l2f); break;
        default: vgf_mv_x2_t(mat, k, x, 4, rb0, rb1, out, ld, 1, l2f); break;
        }
    } else {
        switch (T) {
        case 1: vgf_mv_x2_t(mat, k, x, 1, rb0, rb1, out, ld, 0, l2f); break;
        case 2: vgf_mv_x2_t(mat, k, x, 2, rb0, rb1, out, ld, 0, l2f); break;
        case 3: vgf_mv_x2_t(mat, k, x, 3, rb0, rb1, out, ld, 0, l2f); break;
        default: vgf_mv_x2_t(mat, k, x, 4, rb0, rb1, out, ld, 0, l2f); break;
        }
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

// Scalar reference of vgf_mv_x2's scalar path for one row (same f32 order -> bit-exact). W = signed weights row,
// s = scale row [k/32], one token.
static inline float vgf_ref_mv_row(const int8_t *w, const float *s, const vgf_xact_t *x, uint32_t k) {
    float acc = 0.0f;
    for (uint32_t g = 0; g < k / 32; g++) {
        int32_t d1 = 0, d2 = 0;
        for (uint32_t j = 0; j < 32; j++) { d1 += w[g * 32 + j] * x->q1[g * 32 + j]; d2 += w[g * 32 + j] * x->q2[g * 32 + j]; }
        acc += s[g] * (x->xb[g] * (float)(254 * d1 + d2));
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
