// DSP-side unit tests for the Vargfell HVX kernels (npu/vgf_npu.h), run in CI with
//   qemu-hexagon -cpu v73 build/npu/test_kernels      (no DSP runtime: every weak symbol is NULL)
//   qemu-hexagon -cpu v73 build/npu/test_rt           (-DVGF_TEST_RT: a simulated DSP runtime below - worker
//                                                      threads are real Linux threads (clone), HAP_mmap2 maps
//                                                      test buffers, VTCM is a 4 MB static buffer, HAP_power_set
//                                                      records the request bytes)
// Freestanding Hexagon Linux ELF (raw syscalls, no libc), so upstream clang + qemu-user are enough.
// The test data generator matches crates/vargfell-core/src/npu.rs (NpuRng), so the x2dot checksum printed
// here is the same golden value the Rust tests and the on-phone NPU check expect.
#include "vgf_npu.h"
// The FastRPC entry point itself, with the DSP runtime symbols left unresolved (weak = NULL), so the method
// marshaling (argument indices, sizes, status words) is tested exactly as the phone will call it.
#include "skel.c"
#ifdef VGF_TEST_RT
#include "test_rt.h" // definitions of the weak DSP runtime symbols declared in skel.c
#endif

#define K 2048
#define NG (K / 32)
#define ROWS 64
#define N8 1024
#define N16 1024
#define BWLEN (64 * 1024)

static long sys3(long n, long a, long b, long c) {
    register long r0 asm("r0") = a;
    register long r1 asm("r1") = b;
    register long r2 asm("r2") = c;
    register long r6 asm("r6") = n;
    asm volatile("trap0(#1)" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r6) : "memory");
    return r0;
}
static void put(const char *s) { long n = 0; while (s[n]) n++; sys3(64, 1, (long)s, n); }
static void putu(uint32_t v) { char b[12]; int i = 11; b[i] = 0; do { b[--i] = '0' + v % 10; v /= 10; } while (v); put(b + i); }
static void puth(uint32_t v) { char b[11] = "0x00000000"; for (int i = 0; i < 8; i++) { int d = (v >> (28 - 4 * i)) & 15; b[2 + i] = d < 10 ? '0' + d : 'a' + d - 10; } put(b); }

// --- NpuRng (same as Rust) ---
static uint32_t st;
static uint32_t nxt(void) { st = st * 1664525u + 1013904223u; return st; }
static int8_t rnd8(void) { int v = (int)((nxt() >> 24) & 0xff) - 128; return v == -128 ? -127 : (int8_t)v; }
static float rndscale(void) { return (float)((nxt() >> 8) & 0xffff) * 0x1p-16f * 0.01f + 1e-4f; }
static uint16_t rndh(void) { return vgf_f2h((float)((nxt() >> 8) & 0xffff) * 0x1p-16f * 4.0f - 2.0f); }

static int8_t W[ROWS * K] __attribute__((aligned(128)));
static int8_t Q1[K + 128] __attribute__((aligned(128)));
static int8_t Q2[K] __attribute__((aligned(128)));
static float WD[ROWS * NG], XD[NG], OUT[ROWS];
static int8_t A8[N8] __attribute__((aligned(128))), B8[N8] __attribute__((aligned(128)));
static int8_t O8[3 * N8] __attribute__((aligned(128)));
static uint16_t AH[N16], BH[N16], CH[N16], OH[2 * N16];
static uint8_t BW[BWLEN] __attribute__((aligned(128)));

static int failures;
static void verdict(const char *name, int ok) { put(ok ? "PASS " : "FAIL "); put(name); put("\n"); if (!ok) failures++; }

static void gen_x2(void) {
    st = 12345;
    for (int r = 0; r < ROWS; r++) { for (int i = 0; i < K; i++) W[r * K + i] = rnd8(); for (int g = 0; g < NG; g++) WD[r * NG + g] = rndscale(); }
    for (int i = 0; i < K; i++) Q1[i] = rnd8();
    for (int i = 0; i < K; i++) Q2[i] = rnd8();
    for (int g = 0; g < NG; g++) XD[g] = rndscale();
}

static void test_x2dot(void) {
    gen_x2();
    uint32_t chk_hvx = 0, chk_ref = 0, f32x = 0;
    vgf_x2dot_rows(W, Q1, Q2, WD, XD, ROWS, K, OUT, &chk_hvx);
    int bad = 0;
    for (int r = 0; r < ROWS; r++) {
        float ref = vgf_ref_x2_row(W + r * K, Q1, Q2, WD + r * NG, XD, K, &chk_ref);
        union { float f; uint32_t u; } a = {ref}, b = {OUT[r]};
        if (a.u != b.u) bad++;
        f32x = f32x * 31u + b.u;
    }
    put("x2dot rows "); putu(ROWS); put(" k "); putu(K); put(" group checksum "); puth(chk_hvx); put(" (ref "); puth(chk_ref);
    put(") f32 row mismatches "); putu(bad); put(" f32 checksum "); puth(f32x); put("\n");
    verdict("x2dot (q8 x x2, bit-exact vs scalar reference)", bad == 0 && chk_hvx == chk_ref);

    // unaligned activations: same rows from a misaligned copy of Q1 must give identical bits
    int8_t *q1u = Q1 + 1;
    for (int i = K - 1; i >= 0; i--) q1u[i] = Q1[i];
    uint32_t chk_u = 0;
    float first = OUT[0];
    vgf_x2dot_rows(W, q1u, Q2, WD, XD, ROWS, K, OUT, &chk_u);
    union { float f; uint32_t u; } a = {first}, b = {OUT[0]};
    verdict("x2dot with unaligned input", chk_u == chk_hvx && a.u == b.u);
}

static void test_bw(void) {
    st = 777;
    uint32_t *w = (uint32_t *)BW, ref = 0;
    for (int i = 0; i < BWLEN / 4; i++) { w[i] = nxt(); ref += w[i]; }
    uint32_t got = vgf_bw_sum(BW, BWLEN, 3);
    put("bw_sum got "); puth(got); put(" want "); puth(ref * 3u); put("\n");
    verdict("bandwidth reader checksum", got == ref * 3u);
}

static void test_int8(void) {
    st = 4242;
    for (int i = 0; i < N8; i++) { A8[i] = (int8_t)(nxt() >> 24); B8[i] = (int8_t)(nxt() >> 24); }
    vgf_int8_ops(A8 + 0, B8, N8, O8);
    int bad = 0;
    const int32_t *dot = (const int32_t *)(O8 + 2 * N8);
    for (int i = 0; i < N8; i++) {
        int s = A8[i] + B8[i]; s = s > 127 ? 127 : s < -128 ? -128 : s;
        int m = A8[i] > B8[i] ? A8[i] : B8[i];
        if (O8[i] != s || O8[N8 + i] != m) bad++;
    }
    for (int i = 0; i < N8 / 4; i++) {
        int32_t d = 0;
        for (int j = 0; j < 4; j++) d += A8[4 * i + j] * B8[4 * i + j];
        if (dot[i] != d) bad++;
    }
    put("int8 mismatches "); putu(bad); put("\n");
    verdict("int8 ops (vaddb:sat, vmaxb, vrmpy)", bad == 0);
}

// fp16 unit in the last place at |x| (subnormal spacing below 2^-14)
static float ulp16(float x) {
    union { float f; uint32_t u; } v = {x};
    int e = (int)((v.u >> 23) & 0xff) - 127;
    if (e < -14) e = -14;
    union { uint32_t u; float f; } r = {(uint32_t)(e - 10 + 127) << 23};
    return r.f;
}

// qf16 a*b+c rounds twice (the product to qf16, then the sum to hf), so the right reference is the two-step
// IEEE fp16 computation and the right bound is one ulp per rounding step: |got - exact| <= ulp(a*b) + ulp(result).
// (Report v1 compared against a single rounding with a 4-ulp tolerance, which cancellation near zero breaks.)
static void test_fp16(void) {
    st = 999;
    for (int i = 0; i < N16; i++) { AH[i] = rndh(); BH[i] = rndh(); CH[i] = rndh(); }
    vgf_fp16_ops(AH, BH, CH, N16, OH);
    int bad = 0, exact = 0;
    for (int i = 0; i < N16; i++) {
        float a = vgf_h2f(AH[i]), b = vgf_h2f(BH[i]), c = vgf_h2f(CH[i]);
        float p = a * b, r1 = p + c, r2 = a + b;
        float g1 = vgf_h2f(OH[i]), g2 = vgf_h2f(OH[N16 + i]);
        float e1 = g1 - r1, e2 = g2 - r2;
        if (e1 < 0) e1 = -e1;
        if (e2 < 0) e2 = -e2;
        if (!(e1 <= ulp16(p) + ulp16(r1)) || !(e2 <= ulp16(r2))) bad++;
        uint16_t two = vgf_f2h(vgf_h2f(vgf_f2h(p)) + c);
        if (OH[i] == two && OH[N16 + i] == vgf_f2h(r2)) exact++;
    }
    put("fp16 (qf16) outside the two-rounding bound "); putu(bad); put(", equal to IEEE two-step "); putu(exact); put("\n");
    verdict("fp16 ops via qf16 (a*b+c, a+b) within the two-rounding bound", bad == 0);
}

#define MK(m, i, o) ((((uint32_t)(m) & 0x1f) << 24) | (((uint32_t)(i) & 0xff) << 16) | (((uint32_t)(o) & 0xff) << 8))
static remote_arg A(void *p, size_t n) { remote_arg a; a.buf.pv = p; a.buf.nLen = n; return a; }

static void test_invoke(void) {
    // open: 2 in bufs (len, uri), 1 out handle
    char uri[] = "file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    uint32_t ulen = sizeof uri;
    remote_arg op[3] = {A(&ulen, 4), A(uri, sizeof uri)};
    op[2].h64 = 0;
    int rc = vargfell_skel_handle_invoke(0, (0u << 24) | (2u << 16) | 1u, op);
    verdict("invoke open returns a handle", rc == 0 && op[2].h64 != 0);
    verdict("invoke ping", vargfell_skel_handle_invoke(1, MK(VGF_M_PING, 0, 0), 0) == 0);

    static uint32_t info[VGF_INFO_WORDS];
    remote_arg ia[1] = {A(info, sizeof info)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_INFO, 0, 1), ia);
    put("info magic "); puth(info[0]); put(" proto "); putu(info[1]); put(" arch "); putu(info[2]); put(" syms "); puth(info[3]);
    put(" hvx_lock "); puth(info[4]); put(" selftest "); putu(info[5]); put("\n");
#ifdef VGF_TEST_RT
    verdict("invoke info (simulated runtime: every symbol, VTCM acquired at 4 MB)",
            rc == 0 && info[0] == VGF_NPU_MAGIC && info[1] == VGF_NPU_PROTO && info[5] == 1 && info[3] == 0x7ffu &&
                info[9] == 0 && info[10] == (4u << 20) && info[13] == VGF_MAXTH && info[14] == 0xC0);
#else
    verdict("invoke info", rc == 0 && info[0] == VGF_NPU_MAGIC && info[1] == VGF_NPU_PROTO && info[5] == 1 && info[3] == 0 &&
                               info[9] == VGF_E_NOSYM && info[13] == 0);
#endif

    gen_x2();
    static uint32_t p[4], stw[8];
    p[0] = ROWS; p[1] = K;
    remote_arg xa[8] = {A(p, 16), A(W, sizeof W), A(Q1, K), A(Q2, K), A(WD, sizeof WD), A(XD, sizeof XD), A(OUT, sizeof OUT), A(stw, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_X2DOT, 6, 2), xa);
    uint32_t f32x = 0;
    for (int r = 0; r < ROWS; r++) { union { float f; uint32_t u; } b = {OUT[r]}; f32x = f32x * 31u + b.u; }
    put("invoke x2dot status "); puth(stw[0]); put(" gchk "); puth(stw[1]); put(" f32 checksum "); puth(f32x); put("\n");
    verdict("invoke x2dot = golden (gchk 0x6b264d37, f32 0x14aeb850)", rc == 0 && stw[0] == 0 && stw[1] == 0x6b264d37u && f32x == 0x14aeb850u);

    // bad sizes must be refused with a status, not crash
    remote_arg xb[8] = {A(p, 16), A(W, 100), A(Q1, K), A(Q2, K), A(WD, sizeof WD), A(XD, sizeof XD), A(OUT, sizeof OUT), A(stw, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_X2DOT, 6, 2), xb);
    verdict("invoke x2dot rejects a short buffer", rc == 0 && stw[0] == VGF_E_ARGS);

    static uint32_t bp[8], bo[16];
    bp[0] = 0; bp[1] = 2; bp[2] = BWLEN; bp[4] = 0;
    remote_arg ba[3] = {A(bp, 32), A(BW, BWLEN), A(bo, 64)};
    uint32_t ref = 0;
    for (int i = 0; i < BWLEN / 4; i++) ref += ((uint32_t *)BW)[i];
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 2, 1), ba);
    verdict("invoke bandwidth (arg buffer, calling thread)", rc == 0 && bo[0] == 0 && bo[1] == ref * 2u);
    bp[5] = VGF_BW_L2FETCH;
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 2, 1), ba);
    verdict("invoke bandwidth (arg buffer, l2fetch)", rc == 0 && bo[0] == 0 && bo[1] == ref * 2u);
    bp[5] = 0;
#ifndef VGF_TEST_RT
    bp[0] = 1; bp[3] = 5;
    remote_arg bm[2] = {A(bp, 32), A(bo, 64)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 1, 1), bm);
    verdict("invoke bandwidth (mapped) reports the missing HAP_mmap2", rc == 0 && bo[0] == VGF_E_NOSYM);
    bp[0] = 0; bp[4] = 2;
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 2, 1), ba);
    verdict("invoke bandwidth (2 threads) reports the missing qurt_thread_create", rc == 0 && bo[0] == VGF_E_NOSYM);
    static uint32_t dbp[8], dbo[8];
    dbp[0] = 3; dbp[1] = 8192; dbp[2] = 10; dbp[3] = 100;
    remote_arg da[2] = {A(dbp, 32), A(dbo, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_DOORBELL, 1, 1), da);
    verdict("invoke doorbell reports the missing runtime", rc == 0 && dbo[0] == VGF_E_NOSYM);
#endif

    static uint32_t np[4], ns[8];
    np[0] = N8;
    remote_arg na[5] = {A(np, 16), A(A8, N8), A(B8, N8), A(O8, sizeof O8), A(ns, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_INT8, 3, 2), na);
    verdict("invoke int8", rc == 0 && ns[0] == 0);
    verdict("invoke unknown method fails", vargfell_skel_handle_invoke(1, MK(30, 0, 0), 0) != 0);
}

// ---- x2 matvec (VGF_BLK layout) ------------------------------------------------------------------

// Pack signed weights W [n x k] and scales S [n x k/32] into the VGF_BLK layout.
static void pack_blk(uint8_t *dst, const int8_t *W, const float *S, uint32_t n, uint32_t k) {
    uint32_t ng = k / 32;
    for (uint32_t rb = 0; rb < n / 32; rb++)
        for (uint32_t g = 0; g < ng; g++) {
            uint8_t *b = dst + ((size_t)rb * ng + g) * VGF_BLK;
            for (uint32_t j = 0; j < 8; j++)
                for (uint32_t r = 0; r < 32; r++)
                    for (uint32_t c = 0; c < 4; c++) b[j * 128 + 4 * r + c] = (uint8_t)(W[(size_t)(rb * 32 + r) * k + g * 32 + 4 * j + c] + 128);
            float *sc = (float *)(b + 1024);
            for (uint32_t r = 0; r < 32; r++) sc[r] = S[(size_t)(rb * 32 + r) * ng + g];
        }
}

// Row `row` of a VGF_BLK matrix back to signed weights + scales.
static void unpack_row(const uint8_t *mat, uint32_t k, uint32_t row, int8_t *w, float *s) {
    uint32_t ng = k / 32, rb = row / 32, r = row % 32;
    for (uint32_t g = 0; g < ng; g++) {
        const uint8_t *b = mat + ((size_t)rb * ng + g) * VGF_BLK;
        for (uint32_t j = 0; j < 8; j++)
            for (uint32_t c = 0; c < 4; c++) w[g * 32 + 4 * j + c] = (int8_t)(b[j * 128 + 4 * r + c] - 128);
        s[g] = ((const float *)(b + 1024))[r];
    }
}

// x2 activations (q1, q2, xd2 random) for one token into the xact layout.
static void make_xact(uint8_t *dst, uint32_t k) {
    uint32_t ng = k / 32;
    int8_t *q1 = (int8_t *)dst, *q2 = (int8_t *)(dst + k);
    int32_t *c1 = (int32_t *)(dst + 2 * k), *c2 = (int32_t *)(dst + 2 * k + 4 * ng);
    float *xa = (float *)(dst + 2 * k + 8 * ng), *xb = (float *)(dst + 2 * k + 12 * ng);
    for (uint32_t i = 0; i < k; i++) { q1[i] = rnd8(); q2[i] = rnd8(); }
    for (uint32_t g = 0; g < ng; g++) {
        int32_t a = 0, b = 0;
        for (uint32_t j = 0; j < 32; j++) { a += q1[g * 32 + j]; b += q2[g * 32 + j]; }
        c1[g] = 128 * a;
        c2[g] = 128 * b;
        float xd2 = rndscale() * (1.0f / 254.0f); // no float divide: freestanding test binaries have no __hexagon_divsf3
        xa[g] = 254.0f * xd2;
        xb[g] = xd2;
    }
}

#define MVN 96
#define MVK 256
static int8_t MW[MVN * MVK];
static float MS[MVN * (MVK / 32)];
static uint8_t MBLK[(MVN / 32) * (MVK / 32) * VGF_BLK] __attribute__((aligned(128)));
static uint8_t MACT[VGF_MAXT * VGF_XACT_BYTES(MVK)] __attribute__((aligned(128)));
static float MOUT[VGF_MAXT * MVN];

static void test_mv(void) {
    st = 2468;
    for (int i = 0; i < MVN * MVK; i++) MW[i] = rnd8();
    for (int i = 0; i < MVN * (MVK / 32); i++) MS[i] = rndscale();
    pack_blk(MBLK, MW, MS, MVN, MVK);
    for (uint32_t t = 0; t < VGF_MAXT; t++) make_xact(MACT + t * VGF_XACT_BYTES(MVK), MVK);
    vgf_xact_t x[VGF_MAXT];
    for (uint32_t t = 0; t < VGF_MAXT; t++) vgf_xact_bind(&x[t], MACT + t * VGF_XACT_BYTES(MVK), MVK);
    int bad = 0;
    for (uint32_t T = 1; T <= VGF_MAXT; T++)
        for (uint32_t l2 = 0; l2 < 2; l2++) {
            for (uint32_t i = 0; i < VGF_MAXT * MVN; i++) MOUT[i] = -1.0f;
            vgf_mv_x2(MBLK, MVK, x, T, 0, MVN / 32, MOUT, MVN, l2 ? VGF_MV_L2FETCH : 0);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t r = 0; r < MVN; r++) {
                    float ref = vgf_ref_mv_row(MW + r * MVK, MS + r * (MVK / 32), &x[t], MVK);
                    if (vgf_fbits(ref) != vgf_fbits(MOUT[t * MVN + r])) bad++;
                }
        }
    // a row-block range writes only its rows
    for (uint32_t i = 0; i < VGF_MAXT * MVN; i++) MOUT[i] = -1.0f;
    vgf_mv_x2(MBLK, MVK, x, 2, 1, 2, MOUT, MVN, 0);
    int range_ok = MOUT[0] == -1.0f && MOUT[64] == -1.0f && MOUT[MVN + 31] == -1.0f && MOUT[32] != -1.0f && MOUT[MVN + 63] != -1.0f;
    // unpack_row round trip
    int8_t w[MVK];
    float s[MVK / 32];
    unpack_row(MBLK, MVK, 37, w, s);
    int rt_ok = 1;
    for (int i = 0; i < MVK; i++) rt_ok &= w[i] == MW[37 * MVK + i];
    for (int g = 0; g < MVK / 32; g++) rt_ok &= vgf_fbits(s[g]) == vgf_fbits(MS[37 * (MVK / 32) + g]);
    put("x2 matvec (scalar combine) T=1..4, l2fetch off/on: row mismatches "); putu(bad); put("\n");
    verdict("x2 matvec (VGF_BLK layout, vrmpy(ub,b) + int32 combine) bit-exact vs scalar reference", bad == 0);
    verdict("x2 matvec row-block range + layout round trip", range_ok && rt_ok);

    static uint8_t cp[4096] __attribute__((aligned(128)));
    vgf_copy(cp, MBLK, 4096);
    int cp_ok = 1;
    for (int i = 0; i < 4096; i++) cp_ok &= cp[i] == MBLK[i];
    verdict("HVX copy", cp_ok);
}

#ifdef VGF_TEST_RT
// ---- simulated-runtime tests: threads, mapped buffers, power images, doorbell, VTCM, experts ----------------

static uint8_t RBW[1u << 20] __attribute__((aligned(4096)));
#define NPOOL 3
static uint8_t RPOOL[NPOOL * VGF_EX_BYTES] __attribute__((aligned(4096)));
static uint8_t RACT[VGF_MAXT * (VGF_XACT_BYTES(VGF_EX_HID) + VGF_XACT_BYTES(VGF_EX_INTER))] __attribute__((aligned(128)));
static float RVER[NPOOL][VGF_MAXT * (2 * VGF_EX_INTER + VGF_EX_HID)];
static uint8_t RDB[8192] __attribute__((aligned(4096)));
static uint8_t host_stack[16384] __attribute__((aligned(128)));
static volatile uint32_t host_done, host_ok;
#define DB_N 2000u

static void db_host(void *a) {
    (void)a;
    volatile uint32_t *req = (volatile uint32_t *)(RDB + VGF_DB_REQ);
    volatile uint32_t *ack = (volatile uint32_t *)(RDB + VGF_DB_ACK);
    volatile uint32_t *state = (volatile uint32_t *)(RDB + VGF_DB_STATE);
    uint32_t ok = 1;
    for (uint64_t i = 0; *state != 1; i++) if (i > 500000000ull) { ok = 0; break; }
    for (uint32_t s = 1; ok && s <= DB_N; s++) {
        *req = s;
        uint64_t i = 0;
        while (*ack != s) if (++i > 500000000ull) { ok = 0; break; }
    }
    *req = VGF_DB_STOP;
    host_ok = ok;
    __atomic_store_n(&host_done, 1u, __ATOMIC_RELEASE);
}

static void test_rt_power(void) {
    static uint32_t pin[4], pout[4];
    remote_arg pa[2] = {A(pin, 16), A(pout, 16)};
    int ok = 1;
    rt_nreq = 0;
    for (uint32_t m = 1; m <= 4; m++) {
        pin[0] = m;
        ok &= vargfell_skel_handle_invoke(1, MK(VGF_M_POWER, 1, 1), pa) == 0 && pout[0] == 0;
    }
    // 1: HVX; 2: dcvs_v3 + mips; 3: apptype + dcvs_v3 + mips; 4: dcvs_v3
    ok &= rt_nreq == 7;
    ok &= rt_req[0][0] == 2 && rt_req[0][8] == 1;
    const uint8_t *t = rt_req[1];
    ok &= t[0] == 12 && t[8] == 1 && t[9] == 0 && t[11] == 0 && t[16] == 1 && t[20] == 7 && t[21] == 7 && t[22] == 7 &&
          t[36] == 1 && t[40] == 7 && t[84] == 1 && t[85] == 1;
    const uint8_t *mb = rt_req[2];
    ok &= mb[0] == 1 && mb[8] == 1 && *(const uint32_t *)(mb + 12) == 2000 && mb[20] == 1 &&
          *(const uint64_t *)(mb + 24) == 60000000000ull && mb[32] == 100;
    ok &= rt_req[3][0] == 3 && rt_req[3][8] == 4;
    const uint8_t *x = rt_req[4];
    ok &= x[0] == 12 && x[9] == 0 && x[11] == 1 && *(const uint32_t *)(x + 12) == 10 && x[20] == 7 && x[21] == 5 && x[22] == 7 &&
          x[40] == 255 && x[41] == 255 && x[42] == 255 && x[85] == 1;
    ok &= rt_req[5][0] == 1 && *(const uint32_t *)(rt_req[5] + 16) == 16000 && rt_req[5][34] == 1 && *(const uint32_t *)(rt_req[5] + 36) == 10;
    ok &= rt_req[6][0] == 12 && rt_req[6][20] == 255 && rt_req[6][21] == 255 && rt_req[6][22] == 255;
    verdict("power votes: HAP_power_request_t byte images (HVX, turbo, max, burst)", ok);
}

static void test_rt_bw(void) {
    st = 555;
    uint32_t ref = 0;
    for (uint32_t i = 0; i < sizeof RBW / 4; i++) { ((uint32_t *)RBW)[i] = nxt(); ref += ((uint32_t *)RBW)[i]; }
    rt_register_fd(2, RBW, sizeof RBW);
    static uint32_t bp[8], bo[16];
    remote_arg bm[2] = {A(bp, 32), A(bo, 64)};
    int ok = 1;
    for (uint32_t l2 = 0; l2 < 2; l2++)
        for (uint32_t n = 0; n <= VGF_MAXTH; n++) {
            bp[0] = 1; bp[1] = 3; bp[2] = sizeof RBW; bp[3] = 2; bp[4] = n; bp[5] = l2;
            int rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 1, 1), bm);
            int good = rc == 0 && bo[0] == 0 && bo[1] == ref * 3u && bo[7] == (n ? n : 1) && bo[6] == (n ? n : 1);
            if (!good) { put("  bw threads "); putu(n); put(" l2fetch "); putu(l2); put(" status "); puth(bo[0]); put(" sum "); puth(bo[1]); put("\n"); }
            ok &= good;
        }
    put("bw: worker stack size seen by qurt_thread_create "); putu(rt_seen_stack_size); put(", priority "); puth(rt_seen_prio); put("\n");
    verdict("mapped bandwidth on 1-4 worker threads (+ calling thread), l2fetch off/on: checksums", ok && rt_seen_stack_size == VGF_STACK && rt_seen_prio == 0xC0);
}

static void test_rt_expert(void) {
    st = 8642;
    for (uint32_t i = 0; i < sizeof RPOOL / 4; i++) ((uint32_t *)RPOOL)[i] = nxt();
    // scales: small positive floats in every block
    for (uint32_t e = 0; e < NPOOL; e++)
        for (uint32_t b = 0; b < VGF_EX_BYTES / VGF_BLK; b++) {
            float *sc = (float *)(RPOOL + (size_t)e * VGF_EX_BYTES + (size_t)b * VGF_BLK + 1024);
            for (int r = 0; r < 32; r++) sc[r] = rndscale();
        }
    rt_register_fd(4, RPOOL, sizeof RPOOL);
    const uint32_t T = 3;
    for (uint32_t t = 0; t < T; t++) make_xact(RACT + t * VGF_XACT_BYTES(VGF_EX_HID), VGF_EX_HID);
    for (uint32_t t = 0; t < T; t++) make_xact(RACT + T * VGF_XACT_BYTES(VGF_EX_HID) + t * VGF_XACT_BYTES(VGF_EX_INTER), VGF_EX_INTER);
    static uint32_t ep[16], es[16];
    remote_arg ea[4] = {A(ep, 64), A(RACT, sizeof RACT), A(RVER[0], sizeof RVER[0]), A(es, 64)};
    // verify mode for each expert (scalar combine), checked row by row against the scalar reference
    int bad = 0;
    for (uint32_t e = 0; e < NPOOL; e++) {
        for (int i = 0; i < 16; i++) ep[i] = 0;
        ep[0] = VGF_EX_VERIFY; ep[2] = T; ep[4] = 4; ep[5] = sizeof RPOOL; ep[6] = VGF_EX_BYTES; ep[7] = NPOOL; ep[8] = e;
        ea[2] = A(RVER[e], sizeof RVER[e]);
        int rc = vargfell_skel_handle_invoke(1, MK(VGF_M_EXPERT, 2, 2), ea);
        if (rc != 0 || es[0] != 0) bad += 1000;
    }
    vgf_xact_t xg[3], xd[3];
    for (uint32_t t = 0; t < T; t++) {
        vgf_xact_bind(&xg[t], RACT + t * VGF_XACT_BYTES(VGF_EX_HID), VGF_EX_HID);
        vgf_xact_bind(&xd[t], RACT + T * VGF_XACT_BYTES(VGF_EX_HID) + t * VGF_XACT_BYTES(VGF_EX_INTER), VGF_EX_INTER);
    }
    static int8_t w[VGF_EX_HID];
    static float s[VGF_EX_HID / 32];
    const uint8_t *e1 = RPOOL + VGF_EX_BYTES; // expert 1
    for (uint32_t r = 0; r < 2 * VGF_EX_INTER; r += 7) {
        unpack_row(e1, VGF_EX_HID, r, w, s);
        for (uint32_t t = 0; t < T; t++)
            if (vgf_fbits(vgf_ref_mv_row(w, s, &xg[t], VGF_EX_HID)) != vgf_fbits(RVER[1][t * 2 * VGF_EX_INTER + r])) bad++;
    }
    for (uint32_t r = 0; r < VGF_EX_HID; r += 5) {
        unpack_row(e1 + VGF_EX_GU_BYTES, VGF_EX_INTER, r, w, s);
        for (uint32_t t = 0; t < T; t++)
            if (vgf_fbits(vgf_ref_mv_row(w, s, &xd[t], VGF_EX_INTER)) != vgf_fbits(RVER[1][T * 2 * VGF_EX_INTER + t * VGF_EX_HID + r])) bad++;
    }
    put("expert verify (T=3, gate_up 1024x2048 + down 2048x512): mismatches "); putu(bad); put("\n");
    verdict("expert matvec (verify mode) bit-exact vs scalar reference", bad == 0);

    // worker mode: 1-4 threads, 7 jobs over 3 experts; each thread's last output must equal the verify output
    int ok = 1;
    const uint32_t njobs = 7, mul = 2, add = 1;
    for (uint32_t n = 0; n <= VGF_MAXTH; n++) {
        for (int i = 0; i < 16; i++) ep[i] = 0;
        ep[0] = n ? 0 : VGF_EX_INLINE; ep[1] = n; ep[2] = T; ep[3] = njobs; ep[4] = 4; ep[5] = sizeof RPOOL; ep[6] = VGF_EX_BYTES;
        ep[7] = NPOOL; ep[9] = mul; ep[10] = add;
        ea[2] = A(RVER[0], sizeof RVER[0]); // unused in this mode
        int rc = vargfell_skel_handle_invoke(1, MK(VGF_M_EXPERT, 2, 2), ea);
        uint32_t nt = n ? n : 1;
        int good = rc == 0 && es[0] == 0 && es[6] == njobs && es[4] == nt;
        for (uint32_t idx = 0; idx < nt && good; idx++) {
            uint32_t q = idx;
            while (q + nt < njobs) q += nt;
            uint32_t e = (q * mul + add) % NPOOL;
            for (uint32_t i = 0; i < T * (2 * VGF_EX_INTER + VGF_EX_HID); i++)
                if (vgf_fbits(g_ex_out[idx][i]) != vgf_fbits(RVER[e][i])) { good = 0; break; }
        }
        if (!good) { put("  expert threads "); putu(n); put(" status "); puth(es[0]); put(" jobs "); putu(es[6]); put("\n"); }
        ok &= good;
    }
    verdict("expert matvec on 1-4 worker threads (+ inline): every thread's output = verify output", ok);

    // VTCM: probe every strategy, then the staging benchmark on expert gate_up matrices
    static uint32_t vp[16], vo[32];
    remote_arg va[3] = {A(vp, 64), A(RACT, sizeof RACT), A(vo, 128)};
    for (int i = 0; i < 16; i++) vp[i] = 0;
    vp[0] = 1;
    int rc = vargfell_skel_handle_invoke(1, MK(VGF_M_VTCM, 2, 1), va);
    int vok = rc == 0 && vo[0] == 0 && vo[1] == (4u << 20);
    for (uint32_t s2 = 1; s2 <= VGF_VTCM_STRATEGIES; s2++) vok &= vo[1 + 2 * s2] == 0 && vo[2 + 2 * s2] == (4u << 20);
    verdict("VTCM probe: 6 acquire strategies (simulated 4 MB)", vok);
    for (int i = 0; i < 16; i++) vp[i] = 0;
    vp[0] = 2; vp[1] = 1; vp[2] = 4; vp[3] = sizeof RPOOL; vp[4] = 0; vp[5] = 2 * VGF_EX_INTER; vp[6] = VGF_EX_HID; vp[7] = 1;
    vp[8] = 3; vp[9] = 0; vp[10] = NPOOL; vp[11] = VGF_EX_BYTES; vp[12] = 0;
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_VTCM, 2, 1), va);
    put("vtcm bench status "); puth(vo[0]); put(" size "); putu(vo[2]); put(" equal "); putu(vo[12]); put(" matrix bytes "); putu(vo[11]); put("\n");
    verdict("VTCM staging benchmark: DDR and VTCM outputs bit-identical, VTCM released",
            rc == 0 && vo[0] == 0 && vo[12] == 1 && vo[11] == VGF_EX_GU_BYTES && rt_vtcm_held == 0);
}

static void test_rt_doorbell(void) {
    rt_register_fd(3, RDB, sizeof RDB);
    for (uint32_t i = 0; i < sizeof RDB; i++) RDB[i] = 0;
    host_done = 0;
    host_ok = 0;
    if (rt_clone(db_host, 0, host_stack + sizeof host_stack) < 0) { verdict("doorbell: simulated host thread", 0); return; }
    static uint32_t dp[8], dout[8];
    dp[0] = 3; dp[1] = sizeof RDB; dp[2] = 5000; dp[3] = 60000; dp[4] = VGF_DB_CACHEOPS;
    remote_arg da[2] = {A(dp, 32), A(dout, 32)};
    int rc = vargfell_skel_handle_invoke(1, MK(VGF_M_DOORBELL, 1, 1), da);
    while (!__atomic_load_n(&host_done, __ATOMIC_ACQUIRE)) {}
    put("doorbell: served "); putu(dout[1]); put(" reason "); putu(dout[2]); put(" last "); putu(dout[5]); put("\n");
    verdict("doorbell: persistent server answers 2000 host sequence numbers, exits on STOP",
            rc == 0 && dout[0] == 0 && host_ok == 1 && dout[1] == DB_N && dout[2] == VGF_DB_R_STOP && dout[5] == DB_N &&
                *(volatile uint32_t *)(RDB + VGF_DB_STATE) == 2);
    for (uint32_t i = 0; i < sizeof RDB; i++) RDB[i] = 0;
    dp[2] = 30; dp[4] = 0;
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_DOORBELL, 1, 1), da);
    verdict("doorbell: exits on its idle timeout when no host writes", rc == 0 && dout[0] == 0 && dout[1] == 0 && dout[2] == VGF_DB_R_IDLE);
}
#endif

int main(void) {
    put("vargfell npu kernel tests (HVX v73, 128B)\n");
    verdict("hvx self-test", vgf_hvx_selftest() == 1);
    test_x2dot();
    test_bw();
    test_int8();
    test_invoke();
    test_mv();
#ifdef VGF_TEST_RT
    test_rt_power();
    test_rt_bw();
    test_rt_doorbell();
    test_rt_expert();
#endif
#ifdef VGF_TEST_NO_QF16
    // upstream qemu-hexagon (10.x) aborts on the v68+ HVX float (qf16/qf32) encodings, so under qemu the
    // fp16 kernel is only compiled; it runs for real in the phone's NPU check (VGF_M_FP16).
    (void)test_fp16;
    put("SKIP fp16 ops via qf16 (not emulated by upstream qemu-hexagon; verified by the on-phone NPU check)\n");
#else
    test_fp16();
#endif
    put(failures ? "RESULT FAIL\n" : "RESULT PASS\n");
    return failures != 0;
}

void _start(void) {
    int rc = main();
    sys3(94, rc, 0, 0); // exit_group
    for (;;) {}
}
