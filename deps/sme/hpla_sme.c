// Residue products for Ozaki scheme II on Arm SME (Apple M4 and later): exact int16 x int16 -> int64 matrix products
// with the 4-way widening outer product SMOPA (FEAT_SME_I16I64). Built on first use by src/ozaki/sme.jl with
//   clang -O3 -mcpu=apple-m4 -shared -o libhpla_sme.dylib hpla_sme.c
//
// Packed layouts (k grouped by 4, the depth of one SMOPA):
//   A panel of 32 rows: A[pa + g*128 + v*32 + r*4 + q] = a[row 8v + r][k 4g + q]   (v = 0..3, r = 0..7, q = 0..3)
//   B panel of 16 cols: B[pb + g*64  + w*32 + c*4 + q] = b[k 4g + q][col 8w + c]   (w = 0..1, c = 0..7)
// Panel ip of A starts at A + ip*astride, panel jp of B at B + jp*bstride (strides in int16 elements).
// The 32 x 16 block of C is held in the eight 8 x 8 int64 tiles ZA0.D..ZA7.D (tile 2v + w).
// Every product |a b| <= 2^30, so sums of up to 2^32 terms are exact in int64.

#include <arm_sme.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>

#define HPLA_SME_ABI_VERSION 4

int hpla_sme_abi_version(void) { return HPLA_SME_ABI_VERSION; }

__arm_locally_streaming uint64_t hpla_sme_svl_bytes(void) { return svcntb(); }

// C[i + j*ldc] (+)= sum_k a[i][k] b[k][j] for i < 32*mp, j < 16*np, k < 4*kg; C column-major int64.
// accumulate bit 0 = 0: overwrite C; 1: add to C. With S != C (same layout and ldc), C = S + the product: S is read, C
// written. Bit 1 (HPLA_SME_HALF): the last B panel has at most 8 used columns; only its columns 0..7 are computed, read
// and written (tiles ZA0, 2, 4, 6), columns 8..15 of C are left alone.
#define HPLA_SME_HALF 2
// Called in streaming mode with ZA live (hpla_sme_gemm_i16i64, hpla_sme_run_jobs): entering streaming mode and
// allocating ZA cost about 14 ns per job in the job pool on an Apple M6 (docs/design/t1_qr.md).
static void hpla_sme_gemm_src(int64_t *C, const int64_t *S, int64_t ldc, const int16_t *A, int64_t astride,
                              const int16_t *B, int64_t bstride, int64_t mp, int64_t np, int64_t kg, int32_t flags)
    __arm_streaming __arm_inout("za") {
    int32_t accumulate = flags & 1;
    int64_t npf = (flags & HPLA_SME_HALF) ? np - 1 : np;   // full B panels; panel npf (if < np) is half
    svbool_t pt = svptrue_b16();
    svbool_t p64 = svptrue_b64();
    svcount_t pc = svptrue_c16();
    // A panel outer, B panels inner: the working set is one A panel and the np B panels (about 1 MiB for np = 16,
    // K = 2000), which stays in the L2 cache while the CPU cores work on other data.
    for (int64_t ip = 0; ip < mp; ip++) {
        const int16_t *a0 = A + ip * astride;
        for (int64_t jp = 0; jp < npf; jp++) {
            const int16_t *b0 = B + jp * bstride;
            int64_t *c0 = C + ip * 32 + jp * 16 * ldc;
            const int64_t *s0 = S + ip * 32 + jp * 16 * ldc;
            if (accumulate) {
#define LD(t, v, w) for (int c = 0; c < 8; c++) svld1_ver_za64(t, c, p64, s0 + (v) * 8 + ((w) * 8 + c) * ldc);
                LD(0, 0, 0) LD(1, 0, 1) LD(2, 1, 0) LD(3, 1, 1) LD(4, 2, 0) LD(5, 2, 1) LD(6, 3, 0) LD(7, 3, 1)
#undef LD
            } else {
                svzero_za();
            }
            int64_t g = 0;
            for (; g + 1 < kg; g += 2) {
                svint16x4_t a = svld1_s16_x4(pc, a0 + g * 128);
                svint16x2_t b = svld1_s16_x2(pc, b0 + g * 64);
                svint16x4_t a2 = svld1_s16_x4(pc, a0 + g * 128 + 128);
                svint16x2_t b2 = svld1_s16_x2(pc, b0 + g * 64 + 64);
                svint16_t bv0 = svget2(b, 0), bv1 = svget2(b, 1);
                svmopa_za64_s16_m(0, pt, pt, svget4(a, 0), bv0);
                svmopa_za64_s16_m(1, pt, pt, svget4(a, 0), bv1);
                svmopa_za64_s16_m(2, pt, pt, svget4(a, 1), bv0);
                svmopa_za64_s16_m(3, pt, pt, svget4(a, 1), bv1);
                svmopa_za64_s16_m(4, pt, pt, svget4(a, 2), bv0);
                svmopa_za64_s16_m(5, pt, pt, svget4(a, 2), bv1);
                svmopa_za64_s16_m(6, pt, pt, svget4(a, 3), bv0);
                svmopa_za64_s16_m(7, pt, pt, svget4(a, 3), bv1);
                svint16_t cv0 = svget2(b2, 0), cv1 = svget2(b2, 1);
                svmopa_za64_s16_m(0, pt, pt, svget4(a2, 0), cv0);
                svmopa_za64_s16_m(1, pt, pt, svget4(a2, 0), cv1);
                svmopa_za64_s16_m(2, pt, pt, svget4(a2, 1), cv0);
                svmopa_za64_s16_m(3, pt, pt, svget4(a2, 1), cv1);
                svmopa_za64_s16_m(4, pt, pt, svget4(a2, 2), cv0);
                svmopa_za64_s16_m(5, pt, pt, svget4(a2, 2), cv1);
                svmopa_za64_s16_m(6, pt, pt, svget4(a2, 3), cv0);
                svmopa_za64_s16_m(7, pt, pt, svget4(a2, 3), cv1);
            }
            for (; g < kg; g++) {
                svint16x4_t a = svld1_s16_x4(pc, a0 + g * 128);
                svint16x2_t b = svld1_s16_x2(pc, b0 + g * 64);
                svint16_t bv0 = svget2(b, 0), bv1 = svget2(b, 1);
                svmopa_za64_s16_m(0, pt, pt, svget4(a, 0), bv0);
                svmopa_za64_s16_m(1, pt, pt, svget4(a, 0), bv1);
                svmopa_za64_s16_m(2, pt, pt, svget4(a, 1), bv0);
                svmopa_za64_s16_m(3, pt, pt, svget4(a, 1), bv1);
                svmopa_za64_s16_m(4, pt, pt, svget4(a, 2), bv0);
                svmopa_za64_s16_m(5, pt, pt, svget4(a, 2), bv1);
                svmopa_za64_s16_m(6, pt, pt, svget4(a, 3), bv0);
                svmopa_za64_s16_m(7, pt, pt, svget4(a, 3), bv1);
            }
#define ST(t, v, w) for (int c = 0; c < 8; c++) svst1_ver_za64(t, c, p64, c0 + (v) * 8 + ((w) * 8 + c) * ldc);
            ST(0, 0, 0) ST(1, 0, 1) ST(2, 1, 0) ST(3, 1, 1) ST(4, 2, 0) ST(5, 2, 1) ST(6, 3, 0) ST(7, 3, 1)
#undef ST
        }
        if (npf < np) {   // half panel: the left 8 columns only (tiles 2v, w = 0)
            const int16_t *b0 = B + npf * bstride;
            int64_t *c0 = C + ip * 32 + npf * 16 * ldc;
            const int64_t *s0 = S + ip * 32 + npf * 16 * ldc;
            if (accumulate) {
#define LD(t, v) for (int c = 0; c < 8; c++) svld1_ver_za64(t, c, p64, s0 + (v) * 8 + c * ldc);
                LD(0, 0) LD(2, 1) LD(4, 2) LD(6, 3)
#undef LD
            } else {
                svzero_za();
            }
            for (int64_t g = 0; g < kg; g++) {
                svint16x4_t a = svld1_s16_x4(pc, a0 + g * 128);
                svint16_t bv0 = svld1_s16(pt, b0 + g * 64);
                svmopa_za64_s16_m(0, pt, pt, svget4(a, 0), bv0);
                svmopa_za64_s16_m(2, pt, pt, svget4(a, 1), bv0);
                svmopa_za64_s16_m(4, pt, pt, svget4(a, 2), bv0);
                svmopa_za64_s16_m(6, pt, pt, svget4(a, 3), bv0);
            }
#define ST(t, v) for (int c = 0; c < 8; c++) svst1_ver_za64(t, c, p64, c0 + (v) * 8 + c * ldc);
            ST(0, 0) ST(2, 1) ST(4, 2) ST(6, 3)
#undef ST
        }
    }
}

__arm_new("za") __arm_locally_streaming
void hpla_sme_gemm_i16i64(int64_t *C, int64_t ldc, const int16_t *A, int64_t astride, const int16_t *B,
                          int64_t bstride, int64_t mp, int64_t np, int64_t kg, int32_t accumulate) {
    hpla_sme_gemm_src(C, C, ldc, A, astride, B, bstride, mp, np, kg, accumulate);
}

// ---------------------------------------------------------------------------------------------------------------------
// Job pool. Apple silicon has one SME unit per cluster type: the performance cores share a fast one, the efficiency
// cores a slower one (Apple M6: int16 -> int64 about 1.1 and 0.5 T multiply-adds per second). Which unit a thread uses
// depends on the core it runs on, which macOS chooses; the quality-of-service class steers it. Two persistent workers,
// one user-interactive (P unit) and one background (E unit), take jobs from a shared counter. A batch is started with
// hpla_sme_start and returns at once, so the caller's threads can work on the CPU meanwhile; hpla_sme_wait blocks until
// it is done.

typedef struct {
    int64_t *C;
    int64_t ldc;
    const int16_t *A;
    int64_t astride;
    const int16_t *B;
    int64_t bstride;
    int64_t mp, np, kg;
    int64_t accumulate;         // bit 0: add; bit 1: HPLA_SME_HALF
    const int64_t *S;           // the sums added to (accumulate = 1): NULL for C itself
} hpla_sme_job;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_start = PTHREAD_COND_INITIALIZER, g_cv_done = PTHREAD_COND_INITIALIZER;
static const hpla_sme_job *g_jobs;
static int64_t g_njobs, g_gen;
static _Atomic int64_t g_next;
static int g_running, g_started, g_use[2];
static _Atomic int64_t g_count[2];          // jobs done by each worker (statistics)
static uint64_t g_t0, g_dt;                 // start of the current batch, duration of the last one (ns)

// Take jobs from the shared counter until none is left; streaming mode is entered once per batch, not once per job.
// The counters are relaxed: a sequentially consistent add (LDADDAL) waits for the job's SME stores of C to drain, 50 to
// 100 ns per one-block job on an Apple M6 under load (docs/design/t1_qr.md). The jobs and g_next are published, and the
// results of C handed back, under g_mu.
__arm_new("za") __arm_locally_streaming
static void hpla_sme_run_jobs(const hpla_sme_job *jobs, int64_t n, int kind) {
    int64_t j;
    while ((j = atomic_fetch_add_explicit(&g_next, 1, memory_order_relaxed)) < n) {
        const hpla_sme_job *b = &jobs[j];
        hpla_sme_gemm_src(b->C, b->S ? b->S : b->C, b->ldc, b->A, b->astride, b->B, b->bstride, b->mp, b->np, b->kg,
                          (int32_t)b->accumulate);
        atomic_fetch_add_explicit(&g_count[kind], 1, memory_order_relaxed);
    }
}

static void *hpla_sme_worker(void *arg) {
    int kind = (int)(intptr_t)arg;
    pthread_set_qos_class_self_np(kind ? QOS_CLASS_BACKGROUND : QOS_CLASS_USER_INTERACTIVE, 0);
    int64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (g_gen == seen) pthread_cond_wait(&g_cv_start, &g_mu);
        seen = g_gen;
        const hpla_sme_job *jobs = g_jobs;
        int64_t n = g_njobs;
        int use = g_use[kind];
        pthread_mutex_unlock(&g_mu);
        // A worker that takes no part in this batch is not counted in g_running: the batch must not wait for it to be
        // scheduled (the E worker runs at background QoS and woke late while the CPU threads were busy, so batches of
        // small products took 4 times their SME time, docs/worklog/2026-12-11_0658.md).
        if (!use) continue;
        hpla_sme_run_jobs(jobs, n, kind);
        pthread_mutex_lock(&g_mu);
        if (--g_running == 0) {
            g_dt = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - g_t0;
            pthread_cond_broadcast(&g_cv_done);
        }
        pthread_mutex_unlock(&g_mu);
    }
    return 0;
}

// Start the jobs on the P worker and (use_e != 0) the E worker and return; the jobs array and the memory the jobs point
// to must stay valid until hpla_sme_wait returns. One batch at a time (the caller serializes; a batch still running is
// waited for first). Returns 0 on success, -1 if the workers could not be started.
int32_t hpla_sme_start(const hpla_sme_job *jobs, int64_t njobs, int32_t use_p, int32_t use_e) {
    pthread_mutex_lock(&g_mu);
    while (g_running > 0) pthread_cond_wait(&g_cv_done, &g_mu);
    if (!g_started) {
        for (intptr_t k = 0; k < 2; k++) {
            pthread_t th;
            if (pthread_create(&th, 0, hpla_sme_worker, (void *)k) != 0) { pthread_mutex_unlock(&g_mu); return -1; }
            pthread_detach(th);
        }
        g_started = 1;
    }
    if (!use_p && !use_e) use_p = 1;
    g_jobs = jobs; g_njobs = njobs; atomic_store(&g_next, 0);
    g_use[0] = use_p != 0; g_use[1] = use_e != 0; g_running = g_use[0] + g_use[1]; g_gen++;
    g_t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mu);
    return 0;
}

// Wait until the batch started last is done; return its duration in nanoseconds (from start to the last job's end).
int64_t hpla_sme_wait(void) {
    pthread_mutex_lock(&g_mu);
    while (g_running > 0) pthread_cond_wait(&g_cv_done, &g_mu);
    int64_t dt = (int64_t)g_dt;
    pthread_mutex_unlock(&g_mu);
    return dt;
}

// Start and wait.
int32_t hpla_sme_run(const hpla_sme_job *jobs, int64_t njobs, int32_t use_p, int32_t use_e) {
    int32_t r = hpla_sme_start(jobs, njobs, use_p, use_e);
    if (r == 0) hpla_sme_wait();
    return r;
}

int64_t hpla_sme_jobs_done(int32_t kind) { return atomic_load(&g_count[kind & 1]); }
