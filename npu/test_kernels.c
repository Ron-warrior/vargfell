// DSP-side unit tests for the Vargfell HVX kernels (npu/vgf_npu.h), run in CI with
//   qemu-hexagon -cpu v73 build/npu/test_kernels
// Freestanding Hexagon Linux ELF (raw syscalls, no libc), so upstream clang + qemu-user are enough.
// The test data generator matches crates/vargfell-core/src/npu.rs (NpuRng), so the x2dot checksum printed
// here is the same golden value the Rust tests and the on-phone NPU check expect.
#include "vgf_npu.h"
// The FastRPC entry point itself, with the DSP runtime symbols left unresolved (weak = NULL), so the method
// marshaling (argument indices, sizes, status words) is tested exactly as the phone will call it.
#include "skel.c"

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
static float rndscale(void) { return (float)((nxt() >> 8) & 0xffff) / 65536.0f * 0.01f + 1e-4f; }
static uint16_t rndh(void) { return vgf_f2h((float)((nxt() >> 8) & 0xffff) / 65536.0f * 4.0f - 2.0f); }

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

static void test_fp16(void) {
    st = 999;
    for (int i = 0; i < N16; i++) { AH[i] = rndh(); BH[i] = rndh(); CH[i] = rndh(); }
    vgf_fp16_ops(AH, BH, CH, N16, OH);
    int bad = 0;
    uint32_t worst = 0;
    for (int i = 0; i < N16; i++) {
        float a = vgf_h2f(AH[i]), b = vgf_h2f(BH[i]), c = vgf_h2f(CH[i]);
        float r1 = a * b + c, r2 = a + b;
        float g1 = vgf_h2f(OH[i]), g2 = vgf_h2f(OH[N16 + i]);
        // tolerance: 4 ulp of fp16 at the result magnitude + 2^-12 absolute (cancellation near zero)
        float t1 = (r1 < 0 ? -r1 : r1) * (4.0f / 1024.0f) + (1.0f / 4096.0f);
        float t2 = (r2 < 0 ? -r2 : r2) * (4.0f / 1024.0f) + (1.0f / 4096.0f);
        float e1 = g1 - r1, e2 = g2 - r2;
        if (e1 < 0) e1 = -e1;
        if (e2 < 0) e2 = -e2;
        if (!(e1 <= t1) || !(e2 <= t2)) {
            if (bad < 4) { put("  fp16 i="); putu(i); put(" got "); puth(OH[i]); put(" "); puth(OH[N16 + i]);
                put(" want "); puth(vgf_f2h(r1)); put(" "); puth(vgf_f2h(r2)); put("\n"); }
            bad++;
        }
        uint32_t d1 = OH[i] > vgf_f2h(r1) ? OH[i] - vgf_f2h(r1) : vgf_f2h(r1) - OH[i];
        if (d1 > worst && d1 < 1000) worst = d1;
    }
    put("fp16 (qf16) mismatches "); putu(bad); put(" worst ulp a*b+c "); putu(worst); put("\n");
    verdict("fp16 ops via qf16 (a*b+c, a+b)", bad == 0);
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
    verdict("invoke info", rc == 0 && info[0] == VGF_NPU_MAGIC && info[5] == 1 && info[3] == 0 && info[9] == VGF_E_NOSYM);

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

    static uint32_t bp[4], bo[8];
    bp[0] = 0; bp[1] = 2; bp[2] = BWLEN;
    remote_arg ba[3] = {A(bp, 16), A(BW, BWLEN), A(bo, 32)};
    uint32_t ref = 0;
    for (int i = 0; i < BWLEN / 4; i++) ref += ((uint32_t *)BW)[i];
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 2, 1), ba);
    verdict("invoke bandwidth (arg buffer)", rc == 0 && bo[0] == 0 && bo[1] == ref * 2u);
    bp[0] = 1; bp[3] = 5;
    remote_arg bm[2] = {A(bp, 16), A(bo, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_BW, 1, 1), bm);
    verdict("invoke bandwidth (mapped) reports the missing HAP_mmap2", rc == 0 && bo[0] == VGF_E_NOSYM);

    static uint32_t np[4], ns[8];
    np[0] = N8;
    remote_arg na[5] = {A(np, 16), A(A8, N8), A(B8, N8), A(O8, sizeof O8), A(ns, 32)};
    rc = vargfell_skel_handle_invoke(1, MK(VGF_M_INT8, 3, 2), na);
    verdict("invoke int8", rc == 0 && ns[0] == 0);
    verdict("invoke unknown method fails", vargfell_skel_handle_invoke(1, MK(30, 0, 0), 0) != 0);
}

int main(void) {
    put("vargfell npu kernel tests (HVX v73, 128B)\n");
    verdict("hvx self-test", vgf_hvx_selftest() == 1);
    test_x2dot();
    test_bw();
    test_int8();
    test_invoke();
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
