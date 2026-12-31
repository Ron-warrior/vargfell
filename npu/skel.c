// libvargfell_skel.so: Vargfell's own Hexagon cDSP library, loaded into an *unsigned* protection domain
// through FastRPC (the phone's libcdsprpc.so). Zero SDK: upstream clang/lld, no Qualcomm headers; the few
// DSP runtime functions used (HAP_*, qurt_*, compute_resource_*) are declared weak, so a firmware that lacks
// one still loads the library and the check reports which symbol is missing instead of failing to open.
//
// URI: file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp
// Methods: see vgf_npu.h. Every method validates the argument counts and sizes in `sc` before touching a
// buffer, writes a status word, and returns 0 so the host can read the status (a non-zero FastRPC return
// value is reserved for transport errors).
#include "vgf_npu.h"

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;

#define SC_METHOD(sc) (((sc) >> 24) & 0x1f)
#define SC_IN(sc) (((sc) >> 16) & 0xff)
#define SC_OUT(sc) (((sc) >> 8) & 0xff)
#define SC_HIN(sc) (((sc) >> 4) & 0x0f)
#define SC_HOUT(sc) ((sc) & 0x0f)

// DSP runtime (QuRT / HAP), resolved by the DSP loader when present.
extern int HAP_power_set(void *ctx, void *req) __attribute__((weak));
extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int32_t off) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
extern int compute_resource_query_VTCM(unsigned int app_id, unsigned int *total, void *total_layout, unsigned int *avail,
                                       void *avail_layout) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(void *attr, uint32_t size, uint32_t min_size, uint32_t single_page)
    __attribute__((weak));
extern uint32_t compute_resource_acquire(void *attr, uint32_t timeout_us) __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **ptr, uint32_t *size) __attribute__((weak));
extern int compute_resource_release(uint32_t ctx_id) __attribute__((weak));

#define QURT_HVX_MODE_128B 1

static int g_pwr_ctx = 1;

static uint64_t ticks(void) { return qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0; }

static void zero(void *p, size_t n) { volatile uint8_t *b = (volatile uint8_t *)p; for (size_t i = 0; i < n; i++) b[i] = 0; }

static uint32_t syms(void) {
    uint32_t m = 0;
    if (HAP_mmap2) m |= VGF_SYM_HAP_MMAP2;
    if (HAP_munmap2) m |= VGF_SYM_HAP_MUNMAP2;
    if (HAP_power_set) m |= VGF_SYM_HAP_POWER_SET;
    if (qurt_hvx_lock) m |= VGF_SYM_QURT_HVX_LOCK;
    if (qurt_sysclock_get_hw_ticks) m |= VGF_SYM_QURT_TICKS;
    if (compute_resource_query_VTCM) m |= VGF_SYM_VTCM_QUERY;
    if (compute_resource_attr_init && compute_resource_attr_set_vtcm_param_v2 && compute_resource_acquire &&
        compute_resource_attr_get_vtcm_ptr_v2 && compute_resource_release)
        m |= VGF_SYM_VTCM_ACQUIRE;
    return m;
}

static int hvx_begin(void) { return qurt_hvx_lock ? qurt_hvx_lock(QURT_HVX_MODE_128B) : -1; }
static void hvx_end(int rc) { if (rc == 0 && qurt_hvx_unlock) qurt_hvx_unlock(); }

// Buffer i of the call, with a minimum length; NULL when missing or too short.
static void *arg(uint32_t sc, remote_arg *pra, uint32_t i, size_t min_len) {
    if (i >= SC_IN(sc) + SC_OUT(sc)) return 0;
    if (pra[i].buf.nLen < min_len || !pra[i].buf.pv) return 0;
    return pra[i].buf.pv;
}

static int m_info(uint32_t sc, remote_arg *pra) {
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), VGF_INFO_WORDS * 4);
    if (!out) return 0;
    zero(out, VGF_INFO_WORDS * 4);
    out[VGF_INFO_MAGIC] = VGF_NPU_MAGIC;
    out[VGF_INFO_PROTO] = VGF_NPU_PROTO;
    out[VGF_INFO_ARCH] = VGF_NPU_ARCH;
    out[VGF_INFO_SYMS] = syms();
    int lk = hvx_begin();
    out[VGF_INFO_HVX_LOCK_RC] = qurt_hvx_lock ? (uint32_t)lk : 0xffffffffu;
    out[VGF_INFO_HVX_SELFTEST] = vgf_hvx_selftest();
    hvx_end(lk);
    if (compute_resource_query_VTCM) {
        unsigned int total = 0, avail = 0;
        uint32_t lay1[64], lay2[64];
        zero(lay1, sizeof lay1);
        zero(lay2, sizeof lay2);
        out[VGF_INFO_VTCM_QUERY_RC] = (uint32_t)compute_resource_query_VTCM(0, &total, lay1, &avail, lay2);
        out[VGF_INFO_VTCM_TOTAL] = total;
        out[VGF_INFO_VTCM_AVAIL] = avail;
    } else out[VGF_INFO_VTCM_QUERY_RC] = VGF_E_NOSYM;
    if (syms() & VGF_SYM_VTCM_ACQUIRE) {
        uint64_t attr[16];
        zero(attr, sizeof attr);
        compute_resource_attr_init(attr);
        compute_resource_attr_set_vtcm_param_v2(attr, 8u << 20, 256u << 10, 0);
        uint32_t ctx = compute_resource_acquire(attr, 200000u);
        if (ctx) {
            void *p = 0;
            uint32_t sz = 0;
            int rc = compute_resource_attr_get_vtcm_ptr_v2(attr, &p, &sz);
            out[VGF_INFO_VTCM_ACQ_RC] = rc == 0 && p ? 0u : 2u;
            out[VGF_INFO_VTCM_ACQ_SIZE] = sz;
            compute_resource_release(ctx);
        } else out[VGF_INFO_VTCM_ACQ_RC] = 1u;
    } else out[VGF_INFO_VTCM_ACQ_RC] = VGF_E_NOSYM;
    uint64_t t = ticks();
    out[VGF_INFO_TICKS_LO] = (uint32_t)t;
    out[VGF_INFO_TICKS_HI] = (uint32_t)(t >> 32);
    return 0;
}

// mode 1: HVX power-up vote (HAP_power_set_HVX). mode 2: performance votes (DCVS v3 turbo + bus/MIPS),
// same request layout hexagon-qwen4 uses on v73-v79 (MIT, https://github.com/afsozer/hexagon-qwen4).
static int m_power(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 4);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 16);
    if (!in || !out) return 0;
    out[0] = out[1] = out[2] = out[3] = 0;
    if (!HAP_power_set) { out[0] = VGF_E_NOSYM; return 0; }
    uint8_t req[128] __attribute__((aligned(8)));
    if (in[0] == 1) {
        zero(req, sizeof req);
        req[0x00] = 2; // HAP_power_set_HVX
        req[0x08] = 1; // power_up
        out[1] = (uint32_t)HAP_power_set(&g_pwr_ctx, req);
    } else if (in[0] == 2) {
        zero(req, sizeof req);
        req[0x00] = 0x0c;
        req[0x08] = 1; req[0x09] = 0;
        req[0x10] = 1; req[0x14] = 7; req[0x15] = 7; req[0x16] = 7;
        req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
        req[0x3c] = 1; req[0x40] = 7; req[0x41] = 7; req[0x42] = 7;
        req[0x54] = 1; req[0x55] = 1;
        out[1] = (uint32_t)HAP_power_set(&g_pwr_ctx, req);
        zero(req, sizeof req);
        req[0x00] = 0x01; // HAP_power_set_mips_bw
        req[0x08] = 1;
        *(uint32_t *)(req + 0x0c) = 2000u;
        *(uint32_t *)(req + 0x10) = 2000u;
        req[0x14] = 1;
        *(uint64_t *)(req + 0x18) = 60000000000ULL;
        *(uint16_t *)(req + 0x20) = 100u;
        out[2] = (uint32_t)HAP_power_set(&g_pwr_ctx, req);
    } else out[0] = VGF_E_MODE;
    return 0;
}

// in u32 {mode, passes, len, unused}; mode 0: data = in buffer 1 (FastRPC maps the rpcmem pages);
// mode 1: data = HAP_mmap2(fd=in[3]) of a buffer the host fastrpc_mmap-ed (FD_DELAYED).
// out u32 {status, checksum, ticks_lo, ticks_hi, hvx_lock_rc, va}
static int m_bw(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 16);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 32);
    if (!in || !out) return 0;
    zero(out, 32);
    uint32_t mode = in[0], passes = in[1], len = in[2];
    const uint8_t *p = 0;
    void *mapped = 0;
    if (mode == 0) p = (const uint8_t *)arg(sc, pra, 1, len);
    else if (mode == 1) {
        if (!HAP_mmap2 || !HAP_munmap2) { out[0] = VGF_E_NOSYM; return 0; }
        mapped = HAP_mmap2(0, len, 3, 0, (int)in[3], 0);
        if (mapped == (void *)-1 || !mapped) { out[0] = VGF_E_MMAP; return 0; }
        p = (const uint8_t *)mapped;
    } else { out[0] = VGF_E_MODE; return 0; }
    if (!p || (len & 511u)) { out[0] = VGF_E_ARGS; goto done; }
    if (((uintptr_t)p) & 127u) { out[0] = VGF_E_ALIGN; goto done; }
    {
        int lk = hvx_begin();
        uint64_t t0 = ticks();
        out[1] = vgf_bw_sum(p, len, passes);
        uint64_t dt = ticks() - t0;
        hvx_end(lk);
        out[2] = (uint32_t)dt;
        out[3] = (uint32_t)(dt >> 32);
        out[4] = (uint32_t)lk;
        out[5] = (uint32_t)(uintptr_t)p;
    }
done:
    if (mapped) HAP_munmap2(mapped, len);
    return 0;
}

// in u32 {op, fd, len, stride}; op 1: HAP_mmap2 the host's fastrpc_mmap-ed (FD_DELAYED) buffer, read one
// u32 every `stride` bytes (wrapping sum), unmap. out u32 {status, sum, reads, va}
static int m_map(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 16);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 32);
    if (!in || !out) return 0;
    zero(out, 32);
    if (in[0] != 1) { out[0] = VGF_E_MODE; return 0; }
    if (!HAP_mmap2 || !HAP_munmap2) { out[0] = VGF_E_NOSYM; return 0; }
    uint32_t len = in[2], stride = in[3];
    if (stride < 4 || (stride & 3u)) { out[0] = VGF_E_ARGS; return 0; }
    void *va = HAP_mmap2(0, len, 3, 0, (int)in[1], 0);
    if (va == (void *)-1 || !va) { out[0] = VGF_E_MMAP; return 0; }
    const volatile uint8_t *b = (const volatile uint8_t *)va;
    uint32_t sum = 0, n = 0;
    for (uint64_t off = 0; off + 4 <= len; off += stride) { sum += *(const volatile uint32_t *)(b + off); n++; }
    out[1] = sum;
    out[2] = n;
    out[3] = (uint32_t)(uintptr_t)va;
    out[0] = (uint32_t)HAP_munmap2(va, len);
    return 0;
}

// in: u32 {rows, k}, W[rows*k], Q1[k], Q2[k], WD f32[rows*k/32], XD f32[k/32]; out: f32[rows], u32 {status, gchk, ticks...}
static int m_x2dot(uint32_t sc, remote_arg *pra) {
    if (SC_IN(sc) != 6 || SC_OUT(sc) != 2) return 0;
    uint32_t *st = (uint32_t *)arg(sc, pra, 7, 32);
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 8);
    if (!st || !in) return 0;
    zero(st, 32);
    uint32_t rows = in[0], k = in[1];
    if (!rows || !k || (k & 127u) || rows > 4096 || k > 65536) { st[0] = VGF_E_ARGS; return 0; }
    const int8_t *W = (const int8_t *)arg(sc, pra, 1, (size_t)rows * k);
    const int8_t *q1 = (const int8_t *)arg(sc, pra, 2, k);
    const int8_t *q2 = (const int8_t *)arg(sc, pra, 3, k);
    const float *wd = (const float *)arg(sc, pra, 4, (size_t)rows * (k / 32) * 4);
    const float *xd = (const float *)arg(sc, pra, 5, (k / 32) * 4);
    float *out = (float *)arg(sc, pra, 6, (size_t)rows * 4);
    if (!W || !q1 || !q2 || !wd || !xd || !out) { st[0] = VGF_E_ARGS; return 0; }
    int lk = hvx_begin();
    uint64_t t0 = ticks();
    vgf_x2dot_rows(W, q1, q2, wd, xd, rows, k, out, &st[1]);
    uint64_t dt = ticks() - t0;
    hvx_end(lk);
    st[2] = (uint32_t)dt;
    st[3] = (uint32_t)(dt >> 32);
    st[4] = (uint32_t)lk;
    return 0;
}

static int m_int8(uint32_t sc, remote_arg *pra) {
    if (SC_IN(sc) != 3 || SC_OUT(sc) != 2) return 0;
    uint32_t *st = (uint32_t *)arg(sc, pra, 4, 32);
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 4);
    if (!st || !in) return 0;
    zero(st, 32);
    uint32_t n = in[0];
    if (!n || (n & 127u) || n > (1u << 20)) { st[0] = VGF_E_ARGS; return 0; }
    const int8_t *a = (const int8_t *)arg(sc, pra, 1, n), *b = (const int8_t *)arg(sc, pra, 2, n);
    int8_t *out = (int8_t *)arg(sc, pra, 3, 3 * (size_t)n);
    if (!a || !b || !out) { st[0] = VGF_E_ARGS; return 0; }
    int lk = hvx_begin();
    vgf_int8_ops(a, b, n, out);
    hvx_end(lk);
    st[4] = (uint32_t)lk;
    return 0;
}

static int m_fp16(uint32_t sc, remote_arg *pra) {
    if (SC_IN(sc) != 4 || SC_OUT(sc) != 2) return 0;
    uint32_t *st = (uint32_t *)arg(sc, pra, 5, 32);
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 4);
    if (!st || !in) return 0;
    zero(st, 32);
    uint32_t n = in[0];
    if (!n || (n & 63u) || n > (1u << 20)) { st[0] = VGF_E_ARGS; return 0; }
    const uint16_t *a = (const uint16_t *)arg(sc, pra, 1, 2 * (size_t)n);
    const uint16_t *b = (const uint16_t *)arg(sc, pra, 2, 2 * (size_t)n);
    const uint16_t *c = (const uint16_t *)arg(sc, pra, 3, 2 * (size_t)n);
    uint16_t *out = (uint16_t *)arg(sc, pra, 4, 4 * (size_t)n);
    if (!a || !b || !c || !out) { st[0] = VGF_E_ARGS; return 0; }
    int lk = hvx_begin();
    vgf_fp16_ops(a, b, c, n, out);
    hvx_end(lk);
    st[4] = (uint32_t)lk;
    return 0;
}

__attribute__((visibility("default"))) int vargfell_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    (void)h;
    switch (SC_METHOD(sc)) {
    case VGF_M_OPEN: { // framework: (uri len, uri) -> out handle
        uint32_t idx = SC_IN(sc) + SC_OUT(sc) + SC_HIN(sc);
        if (SC_HOUT(sc) >= 1) pra[idx].h64 = 0x56474631ULL;
        return 0;
    }
    case VGF_M_CLOSE: return 0;
    case VGF_M_PING: return 0;
    case VGF_M_INFO: return m_info(sc, pra);
    case VGF_M_POWER: return m_power(sc, pra);
    case VGF_M_BW: return m_bw(sc, pra);
    case VGF_M_MAP: return m_map(sc, pra);
    case VGF_M_X2DOT: return m_x2dot(sc, pra);
    case VGF_M_INT8: return m_int8(sc, pra);
    case VGF_M_FP16: return m_fp16(sc, pra);
    default: return -1;
    }
}
