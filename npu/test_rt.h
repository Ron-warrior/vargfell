// Simulated DSP runtime for npu/test_kernels.c built with -DVGF_TEST_RT (qemu-hexagon, Linux user mode).
// Defines the weak QuRT / HAP / compute_resource symbols that skel.c declares, so the threaded, mapped and VTCM
// paths of the skel run under qemu exactly as written:
//   qurt_thread_create/join -> Linux clone() threads on the caller-provided stack (read from the attr at the
//                              offsets QuRT uses: stack_size @24, stack_addr @28)
//   qurt_sysclock_get_hw_ticks -> clock_gettime(CLOCK_MONOTONIC) scaled to 19.2 MHz
//   HAP_mmap2(fd)            -> pointer registered with rt_register_fd()
//   compute_resource_* / HAP_request_VTCM -> one static 4 MB "VTCM"
//   HAP_power_set            -> records every request (byte image) for the layout checks
// Not part of the DSP library.

static long rt_sys3(long n, long a, long b, long c) {
    register long r0 __asm__("r0") = a;
    register long r1 __asm__("r1") = b;
    register long r2 __asm__("r2") = c;
    register long r6 __asm__("r6") = n;
    __asm__ volatile("trap0(#1)" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r6) : "memory");
    return r0;
}

// clone(CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM) running fn(arg) on stack_top, then exit (thread only).
static long rt_clone(void (*fn)(void *), void *arg, void *stack_top) {
    long ret;
    __asm__ volatile("r16 = %1\n"
                     "r17 = %2\n"
                     "r0 = ##0x50f00\n"
                     "r1 = %3\n"
                     "r2 = #0\n"
                     "r3 = #0\n"
                     "r4 = #0\n"
                     "r6 = #220\n"
                     "trap0(#1)\n"
                     "p0 = cmp.eq(r0, #0)\n"
                     "if (!p0) jump 1f\n"
                     "r0 = r17\n"
                     "callr r16\n"
                     "r0 = #0\n"
                     "r6 = #93\n"
                     "trap0(#1)\n"
                     "1:\n"
                     "%0 = r0\n"
                     : "=r"(ret)
                     : "r"(fn), "r"(arg), "r"(stack_top)
                     : "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r16", "r17", "r28", "r31", "p0", "memory");
    return ret;
}

#define RT_MAXTHREADS 16
typedef struct {
    void (*entry)(void *);
    void *arg;
    volatile uint32_t done;
    volatile uint32_t used;
} rt_thread_t;
static rt_thread_t rt_threads[RT_MAXTHREADS];
static uint32_t rt_seen_stack_size, rt_seen_prio, rt_created_total;

static void rt_tramp(void *a) {
    rt_thread_t *t = (rt_thread_t *)a;
    t->entry(t->arg);
    __atomic_store_n(&t->done, 1u, __ATOMIC_RELEASE);
}

int qurt_thread_create(unsigned int *tid, void *attr, void (*entry)(void *), void *arg) {
    const uint8_t *a = (const uint8_t *)attr;
    uint32_t size = *(const uint32_t *)(a + 24);
    uint8_t *stack = *(uint8_t *const *)(a + 28);
    rt_seen_stack_size = size;
    rt_seen_prio = *(const uint16_t *)(a + 18);
    if (!stack || size < 4096) return 2;
    for (uint32_t i = 0; i < RT_MAXTHREADS; i++) {
        rt_thread_t *t = &rt_threads[i];
        if (__atomic_load_n(&t->used, __ATOMIC_ACQUIRE)) continue;
        t->used = 1;
        t->done = 0;
        t->entry = entry;
        t->arg = arg;
        *tid = i + 100;
        uint8_t *top = (uint8_t *)(((uintptr_t)(stack + size)) & ~(uintptr_t)127);
        if (rt_clone(rt_tramp, t, top) < 0) { t->used = 0; return 3; }
        rt_created_total++;
        return 0;
    }
    return 4;
}

int qurt_thread_join(unsigned int tid, int *status) {
    if (tid < 100 || tid >= 100 + RT_MAXTHREADS) return 1;
    rt_thread_t *t = &rt_threads[tid - 100];
    while (!__atomic_load_n(&t->done, __ATOMIC_ACQUIRE)) {}
    // give the clone a moment to leave the trampoline before its slot is reused
    for (volatile int i = 0; i < 2000; i++) {}
    __atomic_store_n(&t->used, 0u, __ATOMIC_RELEASE);
    if (status) *status = 0;
    return 0;
}

unsigned int qurt_thread_get_id(void) { return 1; }
int qurt_thread_get_priority(unsigned int tid) { (void)tid; return 0xC0; }

static uint32_t rt_hvx_locks;
int qurt_hvx_lock(int mode) { (void)mode; __atomic_add_fetch(&rt_hvx_locks, 1u, __ATOMIC_ACQ_REL); return 0; }
int qurt_hvx_unlock(void) { return 0; }

uint64_t qurt_sysclock_get_hw_ticks(void) {
    long ts[2] = {0, 0};
    rt_sys3(113, 1, (long)ts, 0); // clock_gettime(CLOCK_MONOTONIC)
    return (uint64_t)(uint32_t)ts[0] * 19200000ull + (uint64_t)(uint32_t)ts[1] * 192ull / 10000ull;
}

// fd table for HAP_mmap2
static struct { void *p; size_t len; } rt_fd[8];
static void rt_register_fd(int fd, void *p, size_t len) { rt_fd[fd].p = p; rt_fd[fd].len = len; }
static uint32_t rt_maps, rt_unmaps;
void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int32_t off) {
    (void)addr; (void)prot; (void)flags; (void)off;
    if (fd < 0 || fd >= 8 || !rt_fd[fd].p || len > rt_fd[fd].len) return (void *)-1;
    rt_maps++;
    return rt_fd[fd].p;
}
int HAP_munmap2(void *addr, size_t len) { (void)addr; (void)len; rt_unmaps++; return 0; }

// power requests log
#define RT_MAXREQ 16
static uint8_t rt_req[RT_MAXREQ][VGF_PR_SIZE];
static uint32_t rt_nreq;
int HAP_power_set(void *ctx, void *req) {
    (void)ctx;
    if (rt_nreq < RT_MAXREQ) {
        for (uint32_t i = 0; i < VGF_PR_SIZE; i++) rt_req[rt_nreq][i] = ((const uint8_t *)req)[i];
        rt_nreq++;
    }
    return 0;
}

// VTCM: one 4 MB region; compute_res attr = {size, min_page, min_size, single_page, v2, ptr, granted}
static uint8_t rt_vtcm[4u << 20] __attribute__((aligned(4096)));
static uint32_t rt_vtcm_held;
int compute_resource_query_VTCM(unsigned int app_id, unsigned int *total, void *tl, unsigned int *avail, void *al) {
    (void)app_id; (void)tl; (void)al;
    *total = sizeof rt_vtcm;
    *avail = rt_vtcm_held ? 0 : sizeof rt_vtcm;
    return 0;
}
int compute_resource_attr_init(void *attr) { zero(attr, 64); return 0; }
int compute_resource_attr_set_vtcm_param_v2(void *attr, uint32_t size, uint32_t min_page, uint32_t min_size) {
    uint32_t *a = (uint32_t *)attr;
    a[0] = size; a[1] = min_page; a[2] = min_size; a[4] = 2;
    return 0;
}
int compute_resource_attr_set_vtcm_param(void *attr, uint32_t size, uint8_t single_page) {
    uint32_t *a = (uint32_t *)attr;
    a[0] = size; a[3] = single_page; a[4] = 1;
    return 0;
}
uint32_t compute_resource_acquire(void *attr, uint32_t timeout_us) {
    (void)timeout_us;
    uint32_t *a = (uint32_t *)attr;
    uint32_t want = a[0];
    if (rt_vtcm_held) return 0;
    if (want > sizeof rt_vtcm) {
        if (a[4] == 2 && a[2] && a[2] <= sizeof rt_vtcm) want = sizeof rt_vtcm; // v2 with a minimum: grant what exists
        else return 0;
    }
    rt_vtcm_held = 1;
    a[6] = want;
    return 7;
}
int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **ptr, uint32_t *size) {
    uint32_t *a = (uint32_t *)attr;
    if (!rt_vtcm_held) return 1;
    *ptr = rt_vtcm;
    *size = a[6];
    return 0;
}
void *compute_resource_attr_get_vtcm_ptr(void *attr) { (void)attr; return rt_vtcm_held ? rt_vtcm : 0; }
int compute_resource_release(uint32_t ctx_id) { if (ctx_id != 7) return 1; rt_vtcm_held = 0; return 0; }
void *HAP_request_VTCM(unsigned int size, unsigned int single_page) {
    (void)single_page;
    if (rt_vtcm_held || size > sizeof rt_vtcm) return 0;
    rt_vtcm_held = 2;
    return rt_vtcm;
}
int HAP_release_VTCM(void *p) { if (p != rt_vtcm || rt_vtcm_held != 2) return 1; rt_vtcm_held = 0; return 0; }

// compiler runtime helpers the test code (not the skel) may need
uint32_t __hexagon_udivsi3(uint32_t a, uint32_t b) { return udivmod(a, b, 0); }
uint32_t __hexagon_umodsi3(uint32_t a, uint32_t b) { return umod(a, b); }
