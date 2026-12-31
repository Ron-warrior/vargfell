// libvargfell_skel.so: Vargfell's own Hexagon cDSP library, loaded into an *unsigned* protection domain
// through FastRPC (the phone's libcdsprpc.so). Zero SDK: upstream clang/lld, no Qualcomm headers; the few
// DSP runtime functions used (HAP_*, qurt_*, compute_resource_*) are declared weak, so a firmware that lacks
// one still loads the library and the check reports which symbol is missing instead of failing to open.
//
// URI: file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp
// Methods: see vgf_npu.h. Every method validates the argument counts and sizes in `sc` before touching a
// buffer, writes a status word, and returns 0 so the host can read the status (a non-zero FastRPC return
// value is reserved for transport errors).
//
// Protocol 2 (report v2) adds: worker threads (qurt_thread_create, one HVX context each) for the bandwidth and
// expert benchmarks, the persistent shared-memory doorbell server, VTCM acquire strategies + staging benchmark,
// the "x2 matvec" expert kernel (vgf_mv_x2) and the corrected power votes.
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
extern int qurt_thread_create(unsigned int *tid, void *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));
extern int compute_resource_query_VTCM(unsigned int app_id, unsigned int *total, void *total_layout, unsigned int *avail,
                                       void *avail_layout) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(void *attr, uint32_t size, uint32_t min_page_size, uint32_t min_size)
    __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param(void *attr, uint32_t size, uint8_t single_page) __attribute__((weak));
extern uint32_t compute_resource_acquire(void *attr, uint32_t timeout_us) __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **ptr, uint32_t *size) __attribute__((weak));
extern void *compute_resource_attr_get_vtcm_ptr(void *attr) __attribute__((weak));
extern int compute_resource_release(uint32_t ctx_id) __attribute__((weak));
extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page) __attribute__((weak));
extern int HAP_release_VTCM(void *p) __attribute__((weak));

#define QURT_HVX_MODE_128B 1
#define TICKS_PER_MS 19200u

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
    if (qurt_thread_create && qurt_thread_join) m |= VGF_SYM_THREAD;
    if (compute_resource_attr_init && compute_resource_attr_set_vtcm_param && compute_resource_acquire &&
        compute_resource_attr_get_vtcm_ptr && compute_resource_release)
        m |= VGF_SYM_VTCM_V1;
    if (HAP_request_VTCM && HAP_release_VTCM) m |= VGF_SYM_VTCM_LEGACY;
    if (qurt_thread_get_id && qurt_thread_get_priority) m |= VGF_SYM_THREAD_PRIO;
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

static void put64(uint32_t *o, uint64_t v) { o[0] = (uint32_t)v; o[1] = (uint32_t)(v >> 32); }

// Hexagon has no divide instruction and the skel links no compiler runtime: divide by shift-subtract.
static uint32_t udivmod(uint32_t a, uint32_t b, uint32_t *rem) {
    uint32_t q = 0, r = 0;
    for (int i = 31; i >= 0; i--) {
        r = (r << 1) | ((a >> i) & 1u);
        if (r >= b) { r -= b; q |= 1u << i; }
    }
    if (rem) *rem = r;
    return q;
}
static uint32_t umod(uint32_t a, uint32_t b) { uint32_t r; udivmod(a, b, &r); return r; }

// ---------------------------------------------------------------------------------------------
// Worker threads. Each worker locks its own HVX context, waits at a start barrier, runs fn(idx, n, ctx),
// records its own start/end ticks and sets `done`. The caller joins every worker and also waits for the done
// flags, so the result is safe whether QuRT creates the threads joinable or detached. Two stack banks
// alternate between runs, so a detached thread still unwinding cannot share a stack with the next run.
// ---------------------------------------------------------------------------------------------

typedef void (*vgf_job_fn)(uint32_t idx, uint32_t n, void *ctx);

typedef struct {
    vgf_job_fn fn;
    void *ctx;
    uint32_t idx, n;
    unsigned int tid;
    int create_rc;
    int lock_rc;
    volatile uint32_t done;
    uint64_t t0, t1;
} vgf_worker_t;

// qurt_thread_attr_t as laid out by QuRT (name[16], tcb_partition, stid/affinity, priority, autostack/asid,
// bus_priority, timetest_id, stack_size, stack_addr, detach_state); padded generously.
typedef struct {
    char name[16];
    uint8_t tcb_partition;
    uint8_t stid;
    uint16_t priority;
    uint8_t autostack;
    uint8_t bus_priority;
    uint16_t timetest_id;
    uint32_t stack_size;
    void *stack_addr;
    uint16_t detach_state;
    uint16_t pad0;
    uint32_t reserved[8];
} vgf_thread_attr_t;

static vgf_worker_t g_w[VGF_MAXTH];
static uint8_t g_stack[2][VGF_MAXTH][VGF_STACK] __attribute__((aligned(128)));
static uint32_t g_bank;
static volatile uint32_t g_ready, g_go, g_busy;

typedef struct {
    uint32_t created, ready, lock_or;
    uint64_t wall;      // max(t1) - min(t0) over the workers that ran
    uint32_t per[VGF_MAXTH]; // per-worker ticks (t1 - t0), truncated
} vgf_run_stats_t;

static void worker_main(void *a) {
    vgf_worker_t *w = (vgf_worker_t *)a;
    int lk = hvx_begin();
    w->lock_rc = lk;
    __atomic_add_fetch(&g_ready, 1u, __ATOMIC_ACQ_REL);
    uint64_t ts = ticks();
    while (!__atomic_load_n(&g_go, __ATOMIC_ACQUIRE)) {
        vgf_pause();
        if (ts && ticks() - ts > 3000ull * TICKS_PER_MS) break; // never: the caller always sets go
    }
    w->t0 = ticks();
    w->fn(w->idx, w->n, w->ctx);
    w->t1 = ticks();
    hvx_end(lk);
    __atomic_store_n(&w->done, 1u, __ATOMIC_RELEASE);
}

static uint32_t thread_prio(void) {
    if (qurt_thread_get_id && qurt_thread_get_priority) {
        int p = qurt_thread_get_priority(qurt_thread_get_id());
        if (p >= 1 && p <= 254) return (uint32_t)p;
    }
    return 0xC0; // FastRPC's default thread priority
}

// Runs fn on n worker threads (1..VGF_MAXTH). Returns VGF_OK, VGF_E_NOSYM, VGF_E_BUSY or VGF_E_THREAD.
static uint32_t run_workers(uint32_t n, vgf_job_fn fn, void *ctx, vgf_run_stats_t *st) {
    zero(st, sizeof *st);
    if (!qurt_thread_create || !qurt_thread_join) return VGF_E_NOSYM;
    if (n < 1 || n > VGF_MAXTH) return VGF_E_ARGS;
    if (__atomic_exchange_n(&g_busy, 1u, __ATOMIC_ACQ_REL)) return VGF_E_BUSY;
    __atomic_store_n(&g_ready, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_go, 0u, __ATOMIC_RELEASE);
    uint32_t bank = g_bank;
    g_bank ^= 1u;
    uint16_t prio = (uint16_t)thread_prio();
    uint32_t created = 0;
    for (uint32_t i = 0; i < n; i++) {
        vgf_worker_t *w = &g_w[i];
        w->fn = fn;
        w->ctx = ctx;
        w->idx = i;
        w->n = n;
        w->tid = 0;
        w->lock_rc = -1;
        w->done = 0;
        w->t0 = w->t1 = 0;
        vgf_thread_attr_t attr;
        zero(&attr, sizeof attr);
        attr.name[0] = 'v'; attr.name[1] = 'g'; attr.name[2] = 'f'; attr.name[3] = 'w'; attr.name[4] = (char)('0' + i);
        attr.stid = 0xff;
        attr.priority = prio;
        attr.bus_priority = 255;
        attr.timetest_id = 0xfffe;
        attr.stack_size = VGF_STACK;
        attr.stack_addr = g_stack[bank][i];
        w->create_rc = qurt_thread_create(&w->tid, &attr, worker_main, w);
        if (w->create_rc != 0) break;
        created++;
    }
    // start barrier: every created worker holds its HVX context (or gave up trying) before the clock starts
    uint64_t t0 = ticks();
    uint64_t spins = 0;
    while (__atomic_load_n(&g_ready, __ATOMIC_ACQUIRE) < created) {
        vgf_pause();
        spins++;
        if (t0 ? ticks() - t0 > 1000ull * TICKS_PER_MS : spins > 50000000ull) break;
    }
    st->ready = __atomic_load_n(&g_ready, __ATOMIC_ACQUIRE);
    __atomic_store_n(&g_go, 1u, __ATOMIC_RELEASE);
    for (uint32_t i = 0; i < created; i++) {
        int status = 0;
        qurt_thread_join(g_w[i].tid, &status);
    }
    for (uint32_t i = 0; i < created; i++)
        while (!__atomic_load_n(&g_w[i].done, __ATOMIC_ACQUIRE)) vgf_pause();
    uint64_t mn = ~0ull, mx = 0;
    for (uint32_t i = 0; i < created; i++) {
        vgf_worker_t *w = &g_w[i];
        if (w->t0 < mn) mn = w->t0;
        if (w->t1 > mx) mx = w->t1;
        st->per[i] = (uint32_t)(w->t1 - w->t0);
        st->lock_or |= (uint32_t)w->lock_rc;
    }
    st->created = created;
    st->wall = created && mx >= mn ? mx - mn : 0;
    __atomic_store_n(&g_busy, 0u, __ATOMIC_RELEASE);
    return created == n ? VGF_OK : VGF_E_THREAD;
}

// ---------------------------------------------------------------------------------------------
// VTCM
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t attr[16]; // compute_res_attr_t is 64 bytes; doubled for safety
    uint32_t ctx;
    void *legacy;
    void *ptr;
    uint32_t size;
} vgf_vtcm_t;

// Strategy s (1..VGF_VTCM_STRATEGIES) for `size` bytes. Returns 0 (acquired: v->ptr, v->size), VGF_VTCM_E_* or
// VGF_E_NOSYM.
//   1: v2(size, min_page = size, min_size = size)  (single page of exactly `size`, as llama.cpp's Hexagon backend)
//   2: v2(size, 0, 0)          3: v1(size, single_page = 1)        4: v1(size, single_page = 0)
//   5: v2(size, min_page 256 KB, min_size 256 KB) (anything from 256 KB)    6: legacy HAP_request_VTCM(size, 1)
static uint32_t vtcm_acquire(vgf_vtcm_t *v, uint32_t s, uint32_t size) {
    zero(v, sizeof *v);
    if (s == 6) {
        if (!HAP_request_VTCM || !HAP_release_VTCM) return VGF_E_NOSYM;
        v->legacy = HAP_request_VTCM(size, 1);
        if (!v->legacy) return VGF_VTCM_E_ACQUIRE;
        v->ptr = v->legacy;
        v->size = size;
        return 0;
    }
    int v1 = s == 3 || s == 4;
    if (!compute_resource_attr_init || !compute_resource_acquire || !compute_resource_release) return VGF_E_NOSYM;
    if (v1 ? !(compute_resource_attr_set_vtcm_param && compute_resource_attr_get_vtcm_ptr)
           : !(compute_resource_attr_set_vtcm_param_v2 && compute_resource_attr_get_vtcm_ptr_v2))
        return VGF_E_NOSYM;
    compute_resource_attr_init(v->attr);
    if (s == 1) compute_resource_attr_set_vtcm_param_v2(v->attr, size, size, size);
    else if (s == 2) compute_resource_attr_set_vtcm_param_v2(v->attr, size, 0, 0);
    else if (s == 3) compute_resource_attr_set_vtcm_param(v->attr, size, 1);
    else if (s == 4) compute_resource_attr_set_vtcm_param(v->attr, size, 0);
    else compute_resource_attr_set_vtcm_param_v2(v->attr, size, 256u << 10, 256u << 10);
    v->ctx = compute_resource_acquire(v->attr, 100000u);
    if (!v->ctx) return VGF_VTCM_E_ACQUIRE;
    if (v1) {
        v->ptr = compute_resource_attr_get_vtcm_ptr(v->attr);
        v->size = v->ptr ? size : 0;
    } else {
        void *p = 0;
        uint32_t sz = 0;
        if (compute_resource_attr_get_vtcm_ptr_v2(v->attr, &p, &sz) == 0) {
            v->ptr = p;
            v->size = sz;
        }
    }
    if (!v->ptr) {
        compute_resource_release(v->ctx);
        v->ctx = 0;
        return VGF_VTCM_E_PTR;
    }
    return 0;
}

static void vtcm_release(vgf_vtcm_t *v) {
    if (v->legacy && HAP_release_VTCM) HAP_release_VTCM(v->legacy);
    if (v->ctx && compute_resource_release) compute_resource_release(v->ctx);
    v->legacy = 0;
    v->ctx = 0;
    v->ptr = 0;
}

static void vtcm_query(uint32_t *rc, uint32_t *total, uint32_t *avail) {
    if (!compute_resource_query_VTCM) { *rc = VGF_E_NOSYM; *total = *avail = 0; return; }
    unsigned int t = 0, a = 0;
    uint32_t lay1[64], lay2[64];
    zero(lay1, sizeof lay1);
    zero(lay2, sizeof lay2);
    *rc = (uint32_t)compute_resource_query_VTCM(0, &t, lay1, &a, lay2);
    *total = t;
    *avail = a;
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
    vtcm_query(&out[VGF_INFO_VTCM_QUERY_RC], &out[VGF_INFO_VTCM_TOTAL], &out[VGF_INFO_VTCM_AVAIL]);
    // ask for what is there (v1 of this check asked for 8 MB on a 4 MB part and was refused)
    uint32_t ask = out[VGF_INFO_VTCM_AVAIL] ? out[VGF_INFO_VTCM_AVAIL] : out[VGF_INFO_VTCM_TOTAL];
    if (!ask) ask = 4u << 20;
    if (ask > (4u << 20)) ask = 4u << 20;
    out[VGF_INFO_VTCM_ASK] = ask;
    vgf_vtcm_t v;
    out[VGF_INFO_VTCM_ACQ_RC] = vtcm_acquire(&v, 1, ask);
    out[VGF_INFO_VTCM_ACQ_SIZE] = v.size;
    vtcm_release(&v);
    uint64_t t = ticks();
    out[VGF_INFO_TICKS_LO] = (uint32_t)t;
    out[VGF_INFO_TICKS_HI] = (uint32_t)(t >> 32);
    out[VGF_INFO_MAX_THREADS] = (syms() & VGF_SYM_THREAD) ? VGF_MAXTH : 0;
    out[VGF_INFO_PRIO] = (syms() & VGF_SYM_THREAD_PRIO) ? thread_prio() : 0xffffffffu;
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Power votes. Requests are byte images of HAP_power_request_t (offsets in vgf_npu.h).
// ---------------------------------------------------------------------------------------------

static void put_u32(uint8_t *b, uint32_t off, uint32_t v) { for (int i = 0; i < 4; i++) b[off + i] = (uint8_t)(v >> (8 * i)); }
static void put_u64(uint8_t *b, uint32_t off, uint64_t v) { for (int i = 0; i < 8; i++) b[off + i] = (uint8_t)(v >> (8 * i)); }

// Exposed for the qemu test (it checks the byte images).
static uint8_t g_last_req[VGF_PR_SIZE] __attribute__((aligned(8)));

static int power_call(uint8_t *req) {
    for (uint32_t i = 0; i < VGF_PR_SIZE; i++) g_last_req[i] = req[i];
    return HAP_power_set(&g_pwr_ctx, req);
}

static void req_dcvs_v3(uint8_t *req, uint8_t core_min, uint8_t core_max, uint8_t core_target, uint8_t bus, uint32_t latency) {
    zero(req, VGF_PR_SIZE);
    req[VGF_PR_TYPE] = VGF_PR_TYPE_DCVS_V3;
    req[VGF_PR_D3_SET_DCVS] = 1;
    req[VGF_PR_D3_DCVS_ENABLE] = 0; // DCVS off: the corners below hold
    if (latency) {
        req[VGF_PR_D3_SET_LATENCY] = 1;
        put_u32(req, VGF_PR_D3_LATENCY, latency);
    }
    req[VGF_PR_D3_SET_CORE] = 1;
    req[VGF_PR_D3_CORE_TARGET] = core_target;
    req[VGF_PR_D3_CORE_MIN] = core_min;
    req[VGF_PR_D3_CORE_MAX] = core_max;
    req[VGF_PR_D3_SET_BUS] = 1;
    req[VGF_PR_D3_BUS_TARGET] = bus;
    req[VGF_PR_D3_BUS_MIN] = bus;
    req[VGF_PR_D3_BUS_MAX] = bus;
    req[VGF_PR_D3_SET_SLEEP] = 1;
    req[VGF_PR_D3_SLEEP_DISABLE] = 1;
}

static void req_mips_bw(uint8_t *req, uint32_t mips_thread, uint32_t mips_total, uint32_t latency) {
    zero(req, VGF_PR_SIZE);
    req[VGF_PR_TYPE] = VGF_PR_TYPE_MIPS_BW;
    req[VGF_PR_MIPS_SET] = 1;
    put_u32(req, VGF_PR_MIPS_PER_THREAD, mips_thread);
    put_u32(req, VGF_PR_MIPS_TOTAL, mips_total);
    req[VGF_PR_BW_SET] = 1;
    put_u64(req, VGF_PR_BW_BYTES, 60000000000ull);
    req[VGF_PR_BW_PCT] = 100;
    if (latency) {
        req[VGF_PR_MIPS_LAT_SET] = 1;
        put_u32(req, VGF_PR_MIPS_LAT, latency);
    }
}

// out u32 {status, rc1, rc2, rc3}
static int m_power(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 4);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 16);
    if (!in || !out) return 0;
    out[0] = out[1] = out[2] = out[3] = 0;
    if (!HAP_power_set) { out[0] = VGF_E_NOSYM; return 0; }
    uint8_t req[VGF_PR_SIZE] __attribute__((aligned(8)));
    switch (in[0]) {
    case VGF_PWR_HVX:
        zero(req, sizeof req);
        req[VGF_PR_TYPE] = VGF_PR_TYPE_HVX;
        req[VGF_PR_HVX_POWER_UP] = 1;
        out[1] = (uint32_t)power_call(req);
        break;
    case VGF_PWR_TURBO:
        req_dcvs_v3(req, VGF_CORNER_TURBO_PLUS, VGF_CORNER_TURBO_PLUS, VGF_CORNER_TURBO_PLUS, VGF_CORNER_TURBO_PLUS, 0);
        out[1] = (uint32_t)power_call(req);
        req_mips_bw(req, 2000u, 2000u, 0);
        out[2] = (uint32_t)power_call(req);
        break;
    case VGF_PWR_MAX:
        zero(req, sizeof req);
        req[VGF_PR_TYPE] = VGF_PR_TYPE_APPTYPE;
        req[VGF_PR_APPTYPE] = VGF_PR_APPTYPE_COMPUTE;
        out[3] = (uint32_t)power_call(req);
        req_dcvs_v3(req, VGF_CORNER_NOM_PLUS, VGF_CORNER_TURBO_PLUS, VGF_CORNER_TURBO_PLUS, VGF_CORNER_MAX, 10);
        out[1] = (uint32_t)power_call(req);
        req_mips_bw(req, 4000u, 16000u, 10);
        out[2] = (uint32_t)power_call(req);
        break;
    case VGF_PWR_BURST:
        req_dcvs_v3(req, VGF_CORNER_MAX, VGF_CORNER_MAX, VGF_CORNER_MAX, VGF_CORNER_MAX, 10);
        out[1] = (uint32_t)power_call(req);
        break;
    default:
        out[0] = VGF_E_MODE;
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Bandwidth: in u32 {mode, passes, len, fd, nthreads, flags}; mode 0: data = in buffer 1; mode 1: data =
// HAP_mmap2(fd) of a buffer the host fastrpc_mmap-ed (FD_DELAYED). nthreads 0 = the FastRPC thread itself
// (report v1 behaviour), 1..4 = worker threads each reading 1/n of the buffer.
// out u32[16] {status, checksum, ticks_lo, ticks_hi, lock_rc (OR), va, ready, created, per-thread ticks x4}
// ---------------------------------------------------------------------------------------------

typedef struct {
    const uint8_t *p;
    uint32_t len, passes, flags;
    uint32_t sum[VGF_MAXTH];
} vgf_bw_job_t;

static void bw_job(uint32_t idx, uint32_t n, void *c) {
    vgf_bw_job_t *j = (vgf_bw_job_t *)c;
    uint32_t slice = udivmod(j->len, n, 0) & ~511u;
    uint32_t off = slice * idx;
    uint32_t len = idx + 1 == n ? j->len - off : slice;
    j->sum[idx] = (j->flags & VGF_BW_L2FETCH) ? vgf_bw_sum_pf(j->p + off, len, j->passes) : vgf_bw_sum(j->p + off, len, j->passes);
}

static int m_bw(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 24);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 64);
    if (!in || !out) return 0;
    zero(out, 64);
    uint32_t mode = in[0], passes = in[1], len = in[2], nth = in[4];
    const uint8_t *p = 0;
    void *mapped = 0;
    if (nth > VGF_MAXTH) { out[0] = VGF_E_ARGS; return 0; }
    if (mode == 0) p = (const uint8_t *)arg(sc, pra, 1, len);
    else if (mode == 1) {
        if (!HAP_mmap2 || !HAP_munmap2) { out[0] = VGF_E_NOSYM; return 0; }
        mapped = HAP_mmap2(0, len, 3, 0, (int)in[3], 0);
        if (mapped == (void *)-1 || !mapped) { out[0] = VGF_E_MMAP; return 0; }
        p = (const uint8_t *)mapped;
    } else { out[0] = VGF_E_MODE; return 0; }
    if (!p || (len & 511u) || !len) { out[0] = VGF_E_ARGS; goto done; }
    if (((uintptr_t)p) & 127u) { out[0] = VGF_E_ALIGN; goto done; }
    {
        vgf_bw_job_t j;
        zero(&j, sizeof j);
        j.p = p;
        j.len = len;
        j.passes = passes;
        j.flags = in[5];
        if (nth == 0) {
            int lk = hvx_begin();
            uint64_t t0 = ticks();
            bw_job(0, 1, &j);
            uint64_t dt = ticks() - t0;
            hvx_end(lk);
            put64(&out[2], dt);
            out[4] = (uint32_t)lk;
            out[6] = out[7] = 1;
            out[8] = (uint32_t)dt;
        } else {
            vgf_run_stats_t st;
            out[0] = run_workers(nth, bw_job, &j, &st);
            put64(&out[2], st.wall);
            out[4] = st.lock_or;
            out[6] = st.ready;
            out[7] = st.created;
            for (uint32_t i = 0; i < VGF_MAXTH; i++) out[8 + i] = st.per[i];
        }
        uint32_t sum = 0;
        for (uint32_t i = 0; i < VGF_MAXTH; i++) sum += j.sum[i];
        out[1] = sum;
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

// ---------------------------------------------------------------------------------------------
// Doorbell: a persistent DSP-side server on a shared rpcmem word. The host keeps this call open (it blocks in
// its own thread), writes sequence numbers at VGF_DB_REQ and spins on VGF_DB_ACK. The server exits on
// VGF_DB_STOP, after idle_ms without a new request, or after max_ms in total.
// in u32 {fd, len, idle_ms, max_ms, flags}; out u32 {status, served, reason, loops_lo, loops_hi, last_seq}
// ---------------------------------------------------------------------------------------------

static void doorbell_serve(volatile uint8_t *base, uint32_t idle_ms, uint32_t max_ms, uint32_t flags, uint32_t *out) {
    volatile uint32_t *req = (volatile uint32_t *)(base + VGF_DB_REQ);
    volatile uint32_t *ack = (volatile uint32_t *)(base + VGF_DB_ACK);
    volatile uint32_t *state = (volatile uint32_t *)(base + VGF_DB_STATE);
    int ops = (flags & VGF_DB_CACHEOPS) != 0;
    *state = 1;
    if (ops) { vgf_dc_clean(state); vgf_barrier(); }
    uint64_t t0 = ticks(), tlast = t0, loops = 0;
    uint32_t last = *ack, served = 0, reason = 0;
    const uint64_t idle = (uint64_t)idle_ms * TICKS_PER_MS, maxt = (uint64_t)max_ms * TICKS_PER_MS;
    for (;;) {
        if (ops) vgf_dc_inval(req);
        uint32_t v = *req;
        loops++;
        if (v != last) {
            if (v == VGF_DB_STOP) { reason = VGF_DB_R_STOP; break; }
            *ack = v;
            if (ops) { vgf_dc_clean(ack); vgf_barrier(); }
            last = v;
            served++;
            tlast = ticks();
        } else if ((loops & 255u) == 0) {
            uint64_t now = ticks();
            if (now - tlast > idle) { reason = VGF_DB_R_IDLE; break; }
            if (now - t0 > maxt) { reason = VGF_DB_R_MAX; break; }
        }
    }
    *state = 2;
    if (ops) { vgf_dc_clean(state); vgf_barrier(); }
    out[1] = served;
    out[2] = reason;
    put64(&out[3], loops);
    out[5] = last;
}

static int m_doorbell(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 20);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 32);
    if (!in || !out) return 0;
    zero(out, 32);
    uint32_t len = in[1], idle_ms = in[2], max_ms = in[3];
    if (len < 4096 || !idle_ms || !max_ms || max_ms > 120000u) { out[0] = VGF_E_ARGS; return 0; }
    if (!qurt_sysclock_get_hw_ticks || !HAP_mmap2 || !HAP_munmap2) { out[0] = VGF_E_NOSYM; return 0; }
    void *va = HAP_mmap2(0, len, 3, 0, (int)in[0], 0);
    if (va == (void *)-1 || !va) { out[0] = VGF_E_MMAP; return 0; }
    doorbell_serve((volatile uint8_t *)va, idle_ms, max_ms, in[4], out);
    HAP_munmap2(va, len);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// VTCM: op 1 = try every acquire strategy (acquire + release); op 2 = staging benchmark with one strategy.
// in u32 {op, strategy, fd, pool_len, mat_off, n, k, T, reps, flags, nmats, mat_stride, size}
// in buf 1: T x2 activations (VGF_XACT_BYTES(k) each)
// out u32[32]: op 1: {status, total, avail, [rc, size] x 6}
//              op 2: {status, acq rc, vtcm size, ddr ticks lo/hi, resident ticks lo/hi, staged ticks lo/hi,
//                     outputs equal (1/0), lock rc, vtcm va, matrix bytes}
// ---------------------------------------------------------------------------------------------

static float g_vt_out[2][VGF_MAXT * 2048] __attribute__((aligned(128)));

static int m_vtcm(uint32_t sc, remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 52);
    uint32_t *out = (uint32_t *)arg(sc, pra, SC_IN(sc), 128);
    if (!in || !out) return 0;
    zero(out, 128);
    if (in[0] == 1) {
        uint32_t qrc, total, avail;
        vtcm_query(&qrc, &total, &avail);
        out[1] = total;
        out[2] = avail;
        uint32_t size = in[12] ? in[12] : (avail ? avail : 4u << 20);
        for (uint32_t s = 1; s <= VGF_VTCM_STRATEGIES; s++) {
            vgf_vtcm_t v;
            out[1 + 2 * s] = vtcm_acquire(&v, s, size);
            out[2 + 2 * s] = v.size;
            vtcm_release(&v);
        }
        return 0;
    }
    if (in[0] != 2) { out[0] = VGF_E_MODE; return 0; }
    uint32_t strat = in[1], pool_len = in[3], mat_off = in[4], n = in[5], k = in[6], T = in[7], reps = in[8];
    uint32_t flags = in[9], nmats = in[10], stride = in[11], size = in[12];
    uint32_t mbytes = (n / 32) * (k / 32) * VGF_BLK;
    if (!n || !k || (n & 31u) || (k & 31u) || k > 2048 || n > 2048 || !T || T > VGF_MAXT || !reps || !nmats ||
        (mat_off & 127u) || (stride & 127u) || (uint64_t)mat_off + (uint64_t)(nmats - 1) * stride + mbytes > pool_len) {
        out[0] = VGF_E_ARGS;
        return 0;
    }
    const uint8_t *act = (const uint8_t *)arg(sc, pra, 1, (size_t)T * VGF_XACT_BYTES(k));
    if (!act) { out[0] = VGF_E_ARGS; return 0; }
    if (!HAP_mmap2 || !HAP_munmap2) { out[0] = VGF_E_NOSYM; return 0; }
    vgf_xact_t x[VGF_MAXT];
    for (uint32_t t = 0; t < T; t++) vgf_xact_bind(&x[t], act + t * VGF_XACT_BYTES(k), k);
    vgf_vtcm_t v;
    out[1] = vtcm_acquire(&v, strat, size ? size : mbytes);
    out[2] = v.size;
    out[11] = mbytes;
    if (out[1] != 0 || v.size < mbytes || ((uintptr_t)v.ptr & 127u)) {
        out[0] = VGF_E_VTCM;
        vtcm_release(&v);
        return 0;
    }
    out[10] = (uint32_t)(uintptr_t)v.ptr;
    void *va = HAP_mmap2(0, pool_len, 3, 0, (int)in[2], 0);
    if (va == (void *)-1 || !va) { out[0] = VGF_E_MMAP; vtcm_release(&v); return 0; }
    const uint8_t *pool = (const uint8_t *)va;
    uint8_t *vt = (uint8_t *)v.ptr;
    int lk = hvx_begin();
    out[9] = (uint32_t)lk;
    uint32_t nrb = n / 32;
    // (a) straight from DDR, rotating through nmats matrices
    uint64_t t0 = ticks();
    for (uint32_t r = 0; r < reps; r++)
        vgf_mv_x2(pool + mat_off + (size_t)umod(r, nmats) * stride, k, x, T, 0, nrb, g_vt_out[0], n, flags);
    uint64_t ta = ticks() - t0;
    // reference output of matrix 0 from DDR
    vgf_mv_x2(pool + mat_off, k, x, T, 0, nrb, g_vt_out[0], n, flags);
    // (b) resident in VTCM: copy matrix 0 once, then compute from VTCM
    vgf_copy(vt, pool + mat_off, mbytes);
    t0 = ticks();
    for (uint32_t r = 0; r < reps; r++) vgf_mv_x2(vt, k, x, T, 0, nrb, g_vt_out[1], n, flags);
    uint64_t tb = ticks() - t0;
    uint32_t equal = 1;
    for (uint32_t i = 0; i < T * n; i++)
        if (vgf_fbits(g_vt_out[0][i]) != vgf_fbits(g_vt_out[1][i])) { equal = 0; break; }
    // (c) staged: copy each matrix DDR -> VTCM with HVX, then compute from VTCM
    t0 = ticks();
    for (uint32_t r = 0; r < reps; r++) {
        vgf_copy(vt, pool + mat_off + (size_t)umod(r, nmats) * stride, mbytes);
        vgf_mv_x2(vt, k, x, T, 0, nrb, g_vt_out[1], n, flags);
    }
    uint64_t tc = ticks() - t0;
    hvx_end(lk);
    put64(&out[3], ta);
    put64(&out[5], tb);
    put64(&out[7], tc);
    out[12] = equal;
    HAP_munmap2(va, pool_len);
    vtcm_release(&v);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Expert benchmark: Qwen4 expert = gate_up [1024 x 2048] + down [2048 x 512], VGF_BLK layout, VGF_EX_BYTES each,
// back to back in a pool the host fastrpc_mmap-ed. Job j runs expert (j * perm_mul + perm_add) % n_pool.
// Worker i runs jobs i, i + n, ... (one thread owns a whole expert: no sync inside an expert).
// in u32[16] {flags, nthreads, T, njobs, fd, pool_len, expert_bytes, n_pool, verify_e, perm_mul, perm_add}
// in buf 1: T x xact(2048) then T x xact(512)
// out buf 2: verify outputs f32 [T][1024] then [T][2048]
// out buf 3: u32[16] {status, wall lo, wall hi, lock_or, created, ready, jobs, per-thread ticks x4, checksum}
// ---------------------------------------------------------------------------------------------

static float g_ex_out[VGF_MAXTH][VGF_MAXT * (2 * VGF_EX_INTER + VGF_EX_HID)] __attribute__((aligned(128)));

typedef struct {
    const uint8_t *pool;
    uint32_t flags, T, njobs, n_pool, perm_mul, perm_add, expert_bytes;
    vgf_xact_t xg[VGF_MAXT], xd[VGF_MAXT];
    uint32_t chk[VGF_MAXTH], jobs[VGF_MAXTH];
} vgf_ex_job_t;

static void expert_run(const uint8_t *e, const vgf_ex_job_t *j, float *o) {
    float *ogu = o, *odn = o + j->T * 2 * VGF_EX_INTER;
    vgf_mv_x2(e, VGF_EX_HID, j->xg, j->T, 0, 2 * VGF_EX_INTER / 32, ogu, 2 * VGF_EX_INTER, j->flags);
    vgf_mv_x2(e + VGF_EX_GU_BYTES, VGF_EX_INTER, j->xd, j->T, 0, VGF_EX_HID / 32, odn, VGF_EX_HID, j->flags);
}

static void ex_job(uint32_t idx, uint32_t n, void *c) {
    vgf_ex_job_t *j = (vgf_ex_job_t *)c;
    float *o = g_ex_out[idx];
    uint32_t chk = 0, cnt = 0;
    for (uint32_t q = idx; q < j->njobs; q += n) {
        uint32_t e = umod(q * j->perm_mul + j->perm_add, j->n_pool); // m_expert bounds this below 2^32
        expert_run(j->pool + (size_t)e * j->expert_bytes, j, o);
        chk = chk * 31u + vgf_fbits(o[0]) + vgf_fbits(o[j->T * 2 * VGF_EX_INTER]);
        cnt++;
    }
    j->chk[idx] = chk;
    j->jobs[idx] = cnt;
}

static int m_expert(uint32_t sc, remote_arg *pra) {
    if (SC_IN(sc) != 2 || SC_OUT(sc) != 2) return 0;
    uint32_t *st = (uint32_t *)arg(sc, pra, 3, 64);
    const uint32_t *in = (const uint32_t *)arg(sc, pra, 0, 44);
    if (!st || !in) return 0;
    zero(st, 64);
    uint32_t flags = in[0], nth = in[1], T = in[2], njobs = in[3], pool_len = in[5], ebytes = in[6], n_pool = in[7];
    if (!T || T > VGF_MAXT || nth > VGF_MAXTH || ebytes < VGF_EX_BYTES || (ebytes & 127u) || !n_pool ||
        (uint64_t)n_pool * ebytes > pool_len || in[8] >= n_pool || njobs > (1u << 20) || in[9] > 4096u || in[10] > (1u << 20)) {
        st[0] = VGF_E_ARGS;
        return 0;
    }
    const uint8_t *act = (const uint8_t *)arg(sc, pra, 1, (size_t)T * (VGF_XACT_BYTES(VGF_EX_HID) + VGF_XACT_BYTES(VGF_EX_INTER)));
    float *vout = (float *)arg(sc, pra, 2, (size_t)T * (2 * VGF_EX_INTER + VGF_EX_HID) * 4);
    if (!act || !vout) { st[0] = VGF_E_ARGS; return 0; }
    if (!HAP_mmap2 || !HAP_munmap2) { st[0] = VGF_E_NOSYM; return 0; }
    void *va = HAP_mmap2(0, pool_len, 3, 0, (int)in[4], 0);
    if (va == (void *)-1 || !va) { st[0] = VGF_E_MMAP; return 0; }
    vgf_ex_job_t j;
    zero(&j, sizeof j);
    j.pool = (const uint8_t *)va;
    j.flags = flags & (VGF_MV_HVX | VGF_MV_L2FETCH);
    j.T = T;
    j.njobs = njobs;
    j.n_pool = n_pool;
    j.perm_mul = in[9] ? in[9] : 1;
    j.perm_add = in[10];
    j.expert_bytes = ebytes;
    for (uint32_t t = 0; t < T; t++) {
        vgf_xact_bind(&j.xg[t], act + t * VGF_XACT_BYTES(VGF_EX_HID), VGF_EX_HID);
        vgf_xact_bind(&j.xd[t], act + T * VGF_XACT_BYTES(VGF_EX_HID) + t * VGF_XACT_BYTES(VGF_EX_INTER), VGF_EX_INTER);
    }
    if (flags & VGF_EX_VERIFY) {
        int lk = hvx_begin();
        uint64_t t0 = ticks();
        expert_run(j.pool + (size_t)in[8] * ebytes, &j, vout);
        put64(&st[1], ticks() - t0);
        hvx_end(lk);
        st[3] = (uint32_t)lk;
        st[6] = 1;
    } else if ((flags & VGF_EX_INLINE) || nth == 0) {
        int lk = hvx_begin();
        uint64_t t0 = ticks();
        ex_job(0, 1, &j);
        put64(&st[1], ticks() - t0);
        hvx_end(lk);
        st[3] = (uint32_t)lk;
        st[4] = st[5] = 1;
        st[6] = j.jobs[0];
        st[11] = j.chk[0];
    } else {
        vgf_run_stats_t rs;
        st[0] = run_workers(nth, ex_job, &j, &rs);
        put64(&st[1], rs.wall);
        st[3] = rs.lock_or;
        st[4] = rs.created;
        st[5] = rs.ready;
        uint32_t jobs = 0, chk = 0;
        for (uint32_t i = 0; i < VGF_MAXTH; i++) { jobs += j.jobs[i]; chk ^= j.chk[i]; st[7 + i] = rs.per[i]; }
        st[6] = jobs;
        st[11] = chk;
    }
    HAP_munmap2(va, pool_len);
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
    case VGF_M_DOORBELL: return m_doorbell(sc, pra);
    case VGF_M_VTCM: return m_vtcm(sc, pra);
    case VGF_M_EXPERT: return m_expert(sc, pra);
    default: return -1;
    }
}
