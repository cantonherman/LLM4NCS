#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "NcsLdlFactorExport.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// Aligned Memory Helper
// ============================================================================
template <typename T>
struct AlignedBuffer {
    T* data = nullptr;
    size_t cap = 0;

    AlignedBuffer() = default;
    ~AlignedBuffer() { std::free(data); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& o) noexcept : data(o.data), cap(o.cap) {
        o.data = nullptr;
        o.cap = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) {
            std::free(data);
            data = o.data;
            cap = o.cap;
            o.data = nullptr;
            o.cap = 0;
        }
        return *this;
    }

    void ensure(size_t n) {
        if (n <= cap) return;
        std::free(data);
        size_t bytes = ((n * sizeof(T) + 63) & ~size_t(63));
        if (bytes == 0) bytes = 64;
        data = static_cast<T*>(std::aligned_alloc(64, bytes));
        if (!data) throw std::bad_alloc();
        cap = bytes / sizeof(T);
    }
};

inline void AtomicSubDouble(double* ptr, double val) noexcept {
    if (val == 0.0) return;
    std::atomic_ref<double> ref(*ptr);
    ref.fetch_sub(val, std::memory_order_relaxed);
}

// ============================================================================
// Hardware Topology Discovery & CCD-Aware Physical Core Mapping
// ============================================================================
struct CpuTopology {
    std::vector<cpu_set_t> ccdMasks; // [ccdIdx] -> all allowed logical CPUs belonging to that L3 CCD
    std::vector<int> ccdPhysCount;   // [ccdIdx] -> physical core count in that L3 CCD
    int totalAllowed = 1;

    static CpuTopology discover() {
        CpuTopology topo;
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) {
            int hc = (int)std::thread::hardware_concurrency();
            for (int c = 0; c < std::max(1, hc) && c < CPU_SETSIZE; ++c) CPU_SET(c, &allowed);
        }

        std::vector<int> avail;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &allowed)) avail.push_back(c);
        }
        if (avail.empty()) {
            cpu_set_t m;
            CPU_ZERO(&m);
            CPU_SET(0, &m);
            topo.ccdMasks.push_back(m);
            topo.ccdPhysCount.push_back(1);
            topo.totalAllowed = 1;
            return topo;
        }
        topo.totalAllowed = (int)avail.size();

        auto readFirstInt = [](const std::string& path, int fallback) -> int {
            FILE* fp = std::fopen(path.c_str(), "r");
            if (!fp) return fallback;
            int val = fallback;
            if (std::fscanf(fp, "%d", &val) != 1) val = fallback;
            std::fclose(fp);
            return val;
        };

        std::vector<std::pair<int, int>> l3AndCpu;
        std::vector<uint8_t> seenCore(CPU_SETSIZE, 0);
        std::vector<std::pair<int, int>> l3Phys;

        for (int cpu : avail) {
            std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            int firstSib = readFirstInt(base + "/topology/thread_siblings_list", cpu);
            int l3Id = readFirstInt(base + "/cache/index3/id", 0);
            l3AndCpu.emplace_back(l3Id, cpu);
            if (firstSib >= 0 && firstSib < CPU_SETSIZE && !seenCore[firstSib]) {
                seenCore[firstSib] = 1;
                l3Phys.emplace_back(l3Id, firstSib);
            }
        }

        std::sort(l3AndCpu.begin(), l3AndCpu.end());
        std::vector<int> uniqueL3;
        for (auto [l3, cpu] : l3AndCpu) {
            if (uniqueL3.empty() || uniqueL3.back() != l3) uniqueL3.push_back(l3);
        }

        topo.ccdMasks.resize(uniqueL3.size());
        topo.ccdPhysCount.assign(uniqueL3.size(), 0);
        for (size_t idx = 0; idx < uniqueL3.size(); ++idx) {
            CPU_ZERO(&topo.ccdMasks[idx]);
            int targetL3 = uniqueL3[idx];
            for (auto [l3, cpu] : l3AndCpu) {
                if (l3 == targetL3) CPU_SET(cpu, &topo.ccdMasks[idx]);
            }
            for (auto [l3, pcpu] : l3Phys) {
                if (l3 == targetL3) topo.ccdPhysCount[idx]++;
            }
            if (topo.ccdPhysCount[idx] == 0) topo.ccdPhysCount[idx] = 1;
        }
        return topo;
    }

    // Assign each tid in [0, T) to a CCD index so threads spread across all CCDs evenly
    // while adjacent tids share the same CCD L3 cache, without single-core preemption starvation!
    std::vector<int> buildCcdAssignment(int T) const {
        std::vector<int> assign(T, 0);
        const int nCcds = (int)ccdMasks.size();
        if (nCcds <= 1) return assign;

        std::vector<int> quota(nCcds, 0);
        int rem = T;
        while (rem > 0) {
            for (int c = 0; c < nCcds && rem > 0; ++c) {
                quota[c]++;
                rem--;
            }
        }
        int tid = 0;
        for (int c = 0; c < nCcds; ++c) {
            for (int k = 0; k < quota[c]; ++k) {
                assign[tid++] = c;
            }
        }
        return assign;
    }
};

static const CpuTopology& GetCpuTopology() {
    static const CpuTopology topo = CpuTopology::discover();
    return topo;
}

// ============================================================================
// Anti-Preemption Low-Latency Spin-Barrier & Persistent Worker Pool
// ============================================================================
struct alignas(64) SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<int> phase{0};
    int total = 1;

    void reset(int nThreads) noexcept {
        arrived.store(0, std::memory_order_relaxed);
        phase.store(0, std::memory_order_relaxed);
        total = nThreads;
    }

    inline void wait(int& localPhase) noexcept {
        if (total <= 1) return;
        const int nextPhase = localPhase ^ 1;
        localPhase = nextPhase;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == total - 1) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(nextPhase, std::memory_order_release);
        } else {
            int spins = 0;
            while (phase.load(std::memory_order_acquire) != nextPhase) {
                if (++spins < 4096) {
                    _mm_pause();
                } else {
                    sched_yield();
                    spins = 0;
                }
            }
        }
    }
};

class PersistentSpinPool {
public:
    using TaskFn = void (*)(int tid, int numThreads, void* arg);

private:
    struct alignas(64) Worker {
        std::atomic<uint64_t> reqGen{0};
        std::atomic<uint64_t> ackGen{0};
        std::atomic<int> sleeping{0};
        std::mutex mtx;
        std::condition_variable cv;
        int targetCcd = -1;
        int lastPinnedCcd = -1;
        std::thread thr;
    };

    std::mutex manageMtx_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::atomic<bool> stop_{false};
    uint64_t callCounter_ = 0;

    int activeThreads_ = 1;
    TaskFn curFn_ = nullptr;
    void* curArg_ = nullptr;

    void workerLoop(int tid, Worker* self) {
        uint64_t myGen = 0;
        const auto& topo = GetCpuTopology();
        while (!stop_.load(std::memory_order_relaxed)) {
            uint64_t g = self->reqGen.load(std::memory_order_acquire);
            if (g == myGen) {
                bool woke = false;
                for (int spin = 0; spin < 32000; ++spin) {
                    _mm_pause();
                    g = self->reqGen.load(std::memory_order_acquire);
                    if (g != myGen || stop_.load(std::memory_order_relaxed)) {
                        woke = true;
                        break;
                    }
                }
                if (!woke) {
                    self->sleeping.store(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(self->mtx);
                    self->cv.wait(lk, [&]() {
                        return self->reqGen.load(std::memory_order_acquire) != myGen ||
                               stop_.load(std::memory_order_relaxed);
                    });
                    self->sleeping.store(0, std::memory_order_relaxed);
                    g = self->reqGen.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_relaxed)) break;
            if (g == myGen) continue;
            myGen = g;

            const int ccd = self->targetCcd;
            if (ccd >= 0 && ccd < (int)topo.ccdMasks.size() && ccd != self->lastPinnedCcd) {
                if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &topo.ccdMasks[ccd]) == 0) {
                    self->lastPinnedCcd = ccd;
                }
            }

            curFn_(tid, activeThreads_, curArg_);
            self->ackGen.store(myGen, std::memory_order_release);
        }
    }

    void ensureWorkers(int neededWorkers) {
        if ((int)workers_.size() >= neededWorkers) return;
        std::lock_guard<std::mutex> lk(manageMtx_);
        while ((int)workers_.size() < neededWorkers) {
            int tid = (int)workers_.size() + 1;
            auto w = std::make_unique<Worker>();
            Worker* raw = w.get();
            w->thr = std::thread(&PersistentSpinPool::workerLoop, this, tid, raw);
            workers_.push_back(std::move(w));
        }
    }

public:
    PersistentSpinPool() = default;
    ~PersistentSpinPool() {
        stop_.store(true, std::memory_order_seq_cst);
        for (auto& w : workers_) {
            {
                std::lock_guard<std::mutex> lk(w->mtx);
                w->cv.notify_one();
            }
            if (w->thr.joinable()) w->thr.join();
        }
    }

    template <typename F>
    void parallelRun(int numThreads, const std::vector<int>& ccdMap, F&& func) {
        if (numThreads <= 1) {
            func(0, 1);
            return;
        }
        ensureWorkers(numThreads - 1);

        struct CallCtx {
            F* fPtr;
        } ctx{&func};

        auto trampoline = [](int tid, int T, void* arg) {
            auto* c = static_cast<CallCtx*>(arg);
            (*c->fPtr)(tid, T);
        };

        activeThreads_ = numThreads;
        curFn_ = trampoline;
        curArg_ = &ctx;
        const uint64_t nextGen = ++callCounter_;

        for (int wIdx = 0; wIdx < numThreads - 1; ++wIdx) {
            Worker* w = workers_[wIdx].get();
            w->targetCcd = ((int)ccdMap.size() > wIdx + 1) ? ccdMap[wIdx + 1] : -1;
            w->reqGen.store(nextGen, std::memory_order_seq_cst);
            if (w->sleeping.load(std::memory_order_seq_cst) != 0) {
                std::lock_guard<std::mutex> lk(w->mtx);
                w->cv.notify_one();
            }
        }

        func(0, numThreads);

        for (int wIdx = 0; wIdx < numThreads - 1; ++wIdx) {
            Worker* w = workers_[wIdx].get();
            int spins = 0;
            while (w->ackGen.load(std::memory_order_acquire) != nextGen) {
                if (++spins < 4096) {
                    _mm_pause();
                } else {
                    sched_yield();
                    spins = 0;
                }
            }
        }
    }
};

static PersistentSpinPool& GetSpinPool() {
    static PersistentSpinPool pool;
    return pool;
}

// ============================================================================
// AVX-512 Micro-Kernels for nRhs == 1 (4-Column Unrolled Zen 4)
// ============================================================================

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1;
        w[col + 2] = w2;
        w[col + 3] = w3;

        __m512d vw0 = _mm512_set1_pd(w0);
        __m512d vw1 = _mm512_set1_pd(w1);
        __m512d vw2 = _mm512_set1_pd(w2);
        __m512d vw3 = _mm512_set1_pd(w3);

        int row = col + 4;
        for (; row + 8 <= m; row += 8) {
            __m512d vw = _mm512_loadu_pd(w + row);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c0 + row), vw0, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c1 + row), vw1, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c2 + row), vw2, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c3 + row), vw3, vw);
            _mm512_storeu_pd(w + row, vw);
        }
        if (row < m) {
            __mmask8 mask = (__mmask8)((1u << (m - row)) - 1u);
            __m512d vw = _mm512_maskz_loadu_pd(mask, w + row);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + row), vw0, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + row), vw1, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + row), vw2, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + row), vw3, vw);
            _mm512_mask_storeu_pd(w + row, mask, vw);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        int row = col + 1;
        __m512d vwc = _mm512_set1_pd(wc);
        for (; row + 8 <= m; row += 8) {
            __m512d vw = _mm512_loadu_pd(w + row);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c0 + row), vwc, vw);
            _mm512_storeu_pd(w + row, vw);
        }
        for (; row < m; ++row) {
            w[row] -= c0[row] * wc;
        }
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col;
        const int c2i = col - 1;
        const int c1i = col - 2;
        const int c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();

        int row = c3i + 1;
        for (; row + 8 <= m; row += 8) {
            __m512d vx = _mm512_loadu_pd(x + row);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + row), vx, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + row), vx, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + row), vx, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + row), vx, s3);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        double d1 = _mm512_reduce_add_pd(s1);
        double d2 = _mm512_reduce_add_pd(s2);
        double d3 = _mm512_reduce_add_pd(s3);
        for (; row < m; ++row) {
            double xr = x[row];
            d0 += c0[row] * xr;
            d1 += c1[row] * xr;
            d2 += c2[row] * xr;
            d3 += c3[row] * xr;
        }

        double x3 = x[c3i] - d3;
        x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3;
        x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2;
        x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1;
        x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        __m512d s0 = _mm512_setzero_pd();
        int row = col + 1;
        for (; row + 8 <= m; row += 8) {
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + row), _mm512_loadu_pd(x + row), s0);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        for (; row < m; ++row) d0 += c0[row] * x[row];
        x[col] -= d0;
    }
}

template <int Mode>
inline void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                            const double* __restrict panel,
                            const double* __restrict curX,
                            const int32_t* __restrict rowIds,
                            double* __restrict x,
                            int colHi,
                            const int32_t* __restrict colToTop,
                            double* __restrict topBuf,
                            int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;

    if (m == 1) {
        const double x0 = curX[0];
        if (x0 == 0.0) return;
        const double* c0 = panel;
        if constexpr (Mode == 0) {
            for (int r = rBeg; r < rEnd; ++r) x[rowIds[r]] -= c0[r] * x0;
        } else if constexpr (Mode == 1) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= c0[r] * x0; ++r; }
            for (; r < rEnd; ++r) {
                int tc = colToTop[rowIds[r]];
                if (tc < topDirtyLo) topDirtyLo = tc;
                if (tc > topDirtyHi) topDirtyHi = tc;
                topBuf[tc] += c0[r] * x0;
            }
        } else if constexpr (Mode == 2) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= c0[r] * x0; ++r; }
            for (; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0);
        } else {
            for (int r = rBeg; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0);
        }
        return;
    }

    if (m == 2) {
        const double x0 = curX[0], x1 = curX[1];
        if (x0 == 0.0 && x1 == 0.0) return;
        const double* c0 = panel, *c1 = panel + lda;
        if constexpr (Mode == 0) {
            for (int r = rBeg; r < rEnd; ++r) x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1);
        } else if constexpr (Mode == 1) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1); ++r; }
            for (; r < rEnd; ++r) {
                int tc = colToTop[rowIds[r]];
                if (tc < topDirtyLo) topDirtyLo = tc;
                if (tc > topDirtyHi) topDirtyHi = tc;
                topBuf[tc] += (c0[r] * x0 + c1[r] * x1);
            }
        } else if constexpr (Mode == 2) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1); ++r; }
            for (; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0 + c1[r] * x1);
        } else {
            for (int r = rBeg; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0 + c1[r] * x1);
        }
        return;
    }

    alignas(64) double tmp[64];

    auto scatterChunk = [&](int r0, int cnt) {
        if constexpr (Mode == 0) {
            for (int k = 0; k < cnt; ++k) {
                if (k + 12 < cnt) _mm_prefetch(reinterpret_cast<const char*>(&x[rowIds[r0 + k + 12]]), _MM_HINT_T0);
                x[rowIds[r0 + k]] -= tmp[k];
            }
        } else if constexpr (Mode == 1) {
            int k = 0;
            while (k < cnt && rowIds[r0 + k] < colHi) {
                x[rowIds[r0 + k]] -= tmp[k];
                ++k;
            }
            for (; k < cnt; ++k) {
                int tc = colToTop[rowIds[r0 + k]];
                if (tc < topDirtyLo) topDirtyLo = tc;
                if (tc > topDirtyHi) topDirtyHi = tc;
                topBuf[tc] += tmp[k];
            }
        } else if constexpr (Mode == 2) {
            int k = 0;
            while (k < cnt && rowIds[r0 + k] < colHi) {
                x[rowIds[r0 + k]] -= tmp[k];
                ++k;
            }
            for (; k < cnt; ++k) AtomicSubDouble(&x[rowIds[r0 + k]], tmp[k]);
        } else {
            for (int k = 0; k < cnt; ++k) AtomicSubDouble(&x[rowIds[r0 + k]], tmp[k]);
        }
    };

    int r0 = rBeg;
    // 64-row x 4-column unrolled AVX-512 register-blocked kernel
    for (; r0 + 64 <= rEnd; r0 += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m512d vx0 = _mm512_set1_pd(curX[col + 0]);
            __m512d vx1 = _mm512_set1_pd(curX[col + 1]);
            __m512d vx2 = _mm512_set1_pd(curX[col + 2]);
            __m512d vx3 = _mm512_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            const double* p2 = p1 + lda;
            const double* p3 = p2 + lda;

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  8), vx1, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 16), vx1, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 24), vx1, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 32), vx1, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 40), vx1, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 48), vx1, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 56), vx1, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  8), vx2, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 16), vx2, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 24), vx2, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 32), vx2, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 40), vx2, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 48), vx2, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 56), vx2, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  8), vx3, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 16), vx3, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 24), vx3, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 32), vx3, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 40), vx3, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 48), vx3, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 56), vx3, a7);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);
        }

        _mm512_store_pd(tmp +  0, a0); _mm512_store_pd(tmp +  8, a1);
        _mm512_store_pd(tmp + 16, a2); _mm512_store_pd(tmp + 24, a3);
        _mm512_store_pd(tmp + 32, a4); _mm512_store_pd(tmp + 40, a5);
        _mm512_store_pd(tmp + 48, a6); _mm512_store_pd(tmp + 56, a7);
        scatterChunk(r0, 64);
    }

    for (; r0 + 16 <= rEnd; r0 += 16) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        int col = 0;
        for (; col + 2 <= m; col += 2) {
            __m512d vx0 = _mm512_set1_pd(curX[col]), vx1 = _mm512_set1_pd(curX[col + 1]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 8), vx1, a1);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
        }
        _mm512_store_pd(tmp + 0, a0);
        _mm512_store_pd(tmp + 8, a1);
        scatterChunk(r0, 16);
    }

    if (r0 < rEnd) {
        const int rem = rEnd - r0;
        if (rem >= 8) {
            const int rem2 = rem - 8;
            __mmask8 mask = (__mmask8)((1u << rem2) - 1u);
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0), vx0, a0);
                if (rem2 > 0) a1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0 + 8), vx0, a1);
            }
            _mm512_store_pd(tmp, a0);
            if (rem2 > 0) _mm512_mask_storeu_pd(tmp + 8, mask, a1);
        } else {
            __mmask8 mask = (__mmask8)((1u << rem) - 1u);
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0), vx0, a0);
            }
            _mm512_mask_storeu_pd(tmp, mask, a0);
        }
        scatterChunk(r0, rem);
    }
}

inline void L21GemvToBuf1(int m, int lda,
                          const double* __restrict panel,
                          const double* __restrict curX,
                          double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;

    if (m == 1) {
        const double x0 = curX[0];
        if (x0 == 0.0) {
            std::memset(outBuf, 0, (size_t)cnt * sizeof(double));
            return;
        }
        const double* c0 = panel + m;
        __m512d vx0 = _mm512_set1_pd(x0);
        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            _mm512_storeu_pd(outBuf + k, _mm512_mul_pd(_mm512_loadu_pd(c0 + k), vx0));
        }
        for (; k < cnt; ++k) outBuf[k] = c0[k] * x0;
        return;
    }

    if (m == 2) {
        const double x0 = curX[0], x1 = curX[1];
        if (x0 == 0.0 && x1 == 0.0) {
            std::memset(outBuf, 0, (size_t)cnt * sizeof(double));
            return;
        }
        const double* c0 = panel + m;
        const double* c1 = panel + lda + m;
        __m512d vx0 = _mm512_set1_pd(x0), vx1 = _mm512_set1_pd(x1);
        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            __m512d v = _mm512_mul_pd(_mm512_loadu_pd(c0 + k), vx0);
            v = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + k), vx1, v);
            _mm512_storeu_pd(outBuf + k, v);
        }
        for (; k < cnt; ++k) outBuf[k] = c0[k] * x0 + c1[k] * x1;
        return;
    }

    int r0 = m;
    for (; r0 + 64 <= lda; r0 += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m512d vx0 = _mm512_set1_pd(curX[col + 0]);
            __m512d vx1 = _mm512_set1_pd(curX[col + 1]);
            __m512d vx2 = _mm512_set1_pd(curX[col + 2]);
            __m512d vx3 = _mm512_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            const double* p2 = p1 + lda;
            const double* p3 = p2 + lda;

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  8), vx1, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 16), vx1, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 24), vx1, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 32), vx1, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 40), vx1, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 48), vx1, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 56), vx1, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  8), vx2, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 16), vx2, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 24), vx2, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 32), vx2, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 40), vx2, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 48), vx2, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 56), vx2, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  8), vx3, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 16), vx3, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 24), vx3, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 32), vx3, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 40), vx3, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 48), vx3, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 56), vx3, a7);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);
        }

        double* dst = outBuf + (r0 - m);
        _mm512_storeu_pd(dst +  0, a0); _mm512_storeu_pd(dst +  8, a1);
        _mm512_storeu_pd(dst + 16, a2); _mm512_storeu_pd(dst + 24, a3);
        _mm512_storeu_pd(dst + 32, a4); _mm512_storeu_pd(dst + 40, a5);
        _mm512_storeu_pd(dst + 48, a6); _mm512_storeu_pd(dst + 56, a7);
    }

    for (; r0 + 16 <= lda; r0 += 16) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        int col = 0;
        for (; col + 2 <= m; col += 2) {
            __m512d vx0 = _mm512_set1_pd(curX[col]), vx1 = _mm512_set1_pd(curX[col + 1]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 8), vx1, a1);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
        }
        double* dst = outBuf + (r0 - m);
        _mm512_storeu_pd(dst + 0, a0);
        _mm512_storeu_pd(dst + 8, a1);
    }

    if (r0 < lda) {
        const int rem = lda - r0;
        double* dst = outBuf + (r0 - m);
        if (rem >= 8) {
            const int rem2 = rem - 8;
            __mmask8 mask = (__mmask8)((1u << rem2) - 1u);
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0), vx0, a0);
                if (rem2 > 0) a1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0 + 8), vx0, a1);
            }
            _mm512_storeu_pd(dst, a0);
            if (rem2 > 0) _mm512_mask_storeu_pd(dst + 8, mask, a1);
        } else {
            __mmask8 mask = (__mmask8)((1u << rem) - 1u);
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0), vx0, a0);
            }
            _mm512_mask_storeu_pd(dst, mask, a0);
        }
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel,
                                const int32_t* __restrict rowIds,
                                const double* __restrict x,
                                double* __restrict uBuf,
                                double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }

    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }

    if (m == 2) {
        const double* c0 = panel + rBeg;
        const double* c1 = panel + lda + rBeg;
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < cnt; ++k) {
            double xv = x[rowIds[rBeg + k]];
            s0 += c0[k] * xv;
            s1 += c1[k] * xv;
        }
        wOut[0] = s0;
        wOut[1] = s1;
        return;
    }

    for (int k = 0; k < cnt; ++k) {
        if (k + 20 < cnt) _mm_prefetch(reinterpret_cast<const char*>(&x[rowIds[rBeg + k + 20]]), _MM_HINT_T0);
        uBuf[k] = x[rowIds[rBeg + k]];
    }

    int col = 0;
    for (; col + 8 <= m; col += 8) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = panel + (size_t)(col + 1) * lda + rBeg;
        const double* c2 = panel + (size_t)(col + 2) * lda + rBeg;
        const double* c3 = panel + (size_t)(col + 3) * lda + rBeg;
        const double* c4 = panel + (size_t)(col + 4) * lda + rBeg;
        const double* c5 = panel + (size_t)(col + 5) * lda + rBeg;
        const double* c6 = panel + (size_t)(col + 6) * lda + rBeg;
        const double* c7 = panel + (size_t)(col + 7) * lda + rBeg;

        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        __m512d s4 = _mm512_setzero_pd(), s5 = _mm512_setzero_pd();
        __m512d s6 = _mm512_setzero_pd(), s7 = _mm512_setzero_pd();

        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            __m512d vu = _mm512_load_pd(uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + k), vu, s3);
            s4 = _mm512_fmadd_pd(_mm512_loadu_pd(c4 + k), vu, s4);
            s5 = _mm512_fmadd_pd(_mm512_loadu_pd(c5 + k), vu, s5);
            s6 = _mm512_fmadd_pd(_mm512_loadu_pd(c6 + k), vu, s6);
            s7 = _mm512_fmadd_pd(_mm512_loadu_pd(c7 + k), vu, s7);
        }
        if (k < cnt) {
            __mmask8 mask = (__mmask8)((1u << (cnt - k)) - 1u);
            __m512d vu = _mm512_maskz_load_pd(mask, uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + k), vu, s3);
            s4 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c4 + k), vu, s4);
            s5 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c5 + k), vu, s5);
            s6 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c6 + k), vu, s6);
            s7 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c7 + k), vu, s7);
        }

        wOut[col + 0] = _mm512_reduce_add_pd(s0);
        wOut[col + 1] = _mm512_reduce_add_pd(s1);
        wOut[col + 2] = _mm512_reduce_add_pd(s2);
        wOut[col + 3] = _mm512_reduce_add_pd(s3);
        wOut[col + 4] = _mm512_reduce_add_pd(s4);
        wOut[col + 5] = _mm512_reduce_add_pd(s5);
        wOut[col + 6] = _mm512_reduce_add_pd(s6);
        wOut[col + 7] = _mm512_reduce_add_pd(s7);
    }

    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = panel + (size_t)(col + 1) * lda + rBeg;
        const double* c2 = panel + (size_t)(col + 2) * lda + rBeg;
        const double* c3 = panel + (size_t)(col + 3) * lda + rBeg;
        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            __m512d vu = _mm512_load_pd(uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + k), vu, s3);
        }
        if (k < cnt) {
            __mmask8 mask = (__mmask8)((1u << (cnt - k)) - 1u);
            __m512d vu = _mm512_maskz_load_pd(mask, uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + k), vu, s3);
        }
        wOut[col + 0] = _mm512_reduce_add_pd(s0);
        wOut[col + 1] = _mm512_reduce_add_pd(s1);
        wOut[col + 2] = _mm512_reduce_add_pd(s2);
        wOut[col + 3] = _mm512_reduce_add_pd(s3);
    }

    for (; col < m; ++col) {
        const double* c0 = panel + (size_t)col * lda + rBeg;
        __m512d s0 = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), _mm512_load_pd(uBuf + k), s0);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        for (; k < cnt; ++k) d0 += c0[k] * uBuf[k];
        wOut[col] = d0;
    }
}

// ============================================================================
// Multi-RHS Micro-Kernels (Row-Major yP: n x nRhs)
// ============================================================================

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f,
                             const double* __restrict panel,
                             int swapBeg, int swapEnd,
                             int p2x2Beg, int p2x2End,
                             double* __restrict curX,
                             double* __restrict w) noexcept {
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }

    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    for (int col = 0; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            __m512d vl = _mm512_set1_pd(lij);
            int c = 0;
            for (; c + 8 <= nRhs; c += 8) {
                __m512d vw = _mm512_loadu_pd(wRow + c);
                vw = _mm512_fnmadd_pd(vl, _mm512_loadu_pd(wCol + c), vw);
                _mm512_storeu_pd(wRow + c, vw);
            }
            if (c < nRhs) {
                __mmask8 mask = (__mmask8)((1u << (nRhs - c)) - 1u);
                __m512d vw = _mm512_maskz_loadu_pd(mask, wRow + c);
                vw = _mm512_fnmadd_pd(vl, _mm512_maskz_loadu_pd(mask, wCol + c), vw);
                _mm512_mask_storeu_pd(wRow + c, mask, vw);
            }
        }
    }

    for (int i = 0; i < m; ++i) {
        const double di = f.diagInv[bj + i];
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; ++c) xi[c] = di * wi[c];
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        const double q = f.q2x2[k];
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; ++c) {
            x0[c] += q * w1[c];
            x1[c] += q * w0[c];
        }
    }
}

template <int Mode>
inline void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                const double* __restrict panel,
                                const double* __restrict curX,
                                const int32_t* __restrict rowIds,
                                double* __restrict yP,
                                int colHi,
                                const int32_t* __restrict colToTop,
                                double* __restrict topBuf,
                                int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;

    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);

        int r0 = rBeg;
        for (; r0 + 8 <= rEnd; r0 += 8) {
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
            __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
            __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();

            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vx, a0);
                a1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vx, a1);
                a2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vx, a2);
                a3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vx, a3);
                a4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vx, a4);
                a5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vx, a5);
                a6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vx, a6);
                a7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vx, a7);
            }

            alignas(64) double out[8][8];
            _mm512_store_pd(out[0], a0); _mm512_store_pd(out[1], a1);
            _mm512_store_pd(out[2], a2); _mm512_store_pd(out[3], a3);
            _mm512_store_pd(out[4], a4); _mm512_store_pd(out[5], a5);
            _mm512_store_pd(out[6], a6); _mm512_store_pd(out[7], a7);

            for (int k = 0; k < 8; ++k) {
                const int row = rowIds[r0 + k];
                if constexpr (Mode == 0) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                    vd = _mm512_sub_pd(vd, _mm512_load_pd(out[k]));
                    _mm512_mask_storeu_pd(dst, cMask, vd);
                } else if constexpr (Mode == 1) {
                    if (row < colHi) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                        vd = _mm512_sub_pd(vd, _mm512_load_pd(out[k]));
                        _mm512_mask_storeu_pd(dst, cMask, vd);
                    } else {
                        int tc = colToTop[row];
                        if (tc < topDirtyLo) topDirtyLo = tc;
                        if (tc > topDirtyHi) topDirtyHi = tc;
                        double* dst = topBuf + (size_t)tc * nRhs + c0;
                        __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                        vd = _mm512_add_pd(vd, _mm512_load_pd(out[k]));
                        _mm512_mask_storeu_pd(dst, cMask, vd);
                    }
                } else if constexpr (Mode == 2) {
                    if (row < colHi) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                        vd = _mm512_sub_pd(vd, _mm512_load_pd(out[k]));
                        _mm512_mask_storeu_pd(dst, cMask, vd);
                    } else {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out[k][c]);
                    }
                } else {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out[k][c]);
                }
            }
        }

        for (; r0 < rEnd; ++r0) {
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(panel[(size_t)col * lda + r0]), vx, a0);
            }
            alignas(64) double out0[8];
            _mm512_store_pd(out0, a0);
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                vd = _mm512_sub_pd(vd, a0);
                _mm512_mask_storeu_pd(dst, cMask, vd);
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                    vd = _mm512_sub_pd(vd, a0);
                    _mm512_mask_storeu_pd(dst, cMask, vd);
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                    vd = _mm512_add_pd(vd, a0);
                    _mm512_mask_storeu_pd(dst, cMask, vd);
                }
            } else if constexpr (Mode == 2) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    __m512d vd = _mm512_maskz_loadu_pd(cMask, dst);
                    vd = _mm512_sub_pd(vd, a0);
                    _mm512_mask_storeu_pd(dst, cMask, vd);
                } else {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
                }
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel,
                              const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;

    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);

        int r0 = m;
        for (; r0 + 8 <= lda; r0 += 8) {
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
            __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
            __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();

            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vx, a0);
                a1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vx, a1);
                a2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vx, a2);
                a3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vx, a3);
                a4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vx, a4);
                a5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vx, a5);
                a6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vx, a6);
                a7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vx, a7);
            }

            const size_t base = (size_t)(r0 - m) * nRhs + c0;
            _mm512_mask_storeu_pd(outBuf + base + (size_t)0 * nRhs, cMask, a0);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)1 * nRhs, cMask, a1);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)2 * nRhs, cMask, a2);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)3 * nRhs, cMask, a3);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)4 * nRhs, cMask, a4);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)5 * nRhs, cMask, a5);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)6 * nRhs, cMask, a6);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)7 * nRhs, cMask, a7);
        }

        for (; r0 < lda; ++r0) {
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(panel[(size_t)col * lda + r0]), vx, a0);
            }
            _mm512_mask_storeu_pd(outBuf + (size_t)(r0 - m) * nRhs + c0, cMask, a0);
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel,
                                    const int32_t* __restrict rowIds,
                                    const double* __restrict yP,
                                    double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;

    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(yP + (size_t)rowIds[rBeg + k + 12] * nRhs), _MM_HINT_T0);
        }
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }

    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double* l0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* l1 = panel + (size_t)(col + 1) * lda + rBeg;
            const double* l2 = panel + (size_t)(col + 2) * lda + rBeg;
            const double* l3 = panel + (size_t)(col + 3) * lda + rBeg;
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                __m512d vu = _mm512_maskz_loadu_pd(cMask, uBuf + (size_t)k * nRhs + c0);
                s0 = _mm512_fmadd_pd(_mm512_set1_pd(l0[k]), vu, s0);
                s1 = _mm512_fmadd_pd(_mm512_set1_pd(l1[k]), vu, s1);
                s2 = _mm512_fmadd_pd(_mm512_set1_pd(l2[k]), vu, s2);
                s3 = _mm512_fmadd_pd(_mm512_set1_pd(l3[k]), vu, s3);
            }
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 0) * nRhs + c0, cMask, s0);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 1) * nRhs + c0, cMask, s1);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 2) * nRhs + c0, cMask, s2);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 3) * nRhs + c0, cMask, s3);
        }
        for (; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            __m512d s0 = _mm512_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                __m512d vu = _mm512_maskz_loadu_pd(cMask, uBuf + (size_t)k * nRhs + c0);
                s0 = _mm512_fmadd_pd(_mm512_set1_pd(l0[k]), vu, s0);
            }
            _mm512_mask_storeu_pd(wOut + (size_t)col * nRhs + c0, cMask, s0);
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs,
                              bool applyUpdate,
                              const NcsLdlFactorData& f,
                              const double* __restrict panel,
                              int swapBeg, int swapEnd,
                              int p2x2Beg, int p2x2End,
                              double* __restrict curX,
                              const double* __restrict w) noexcept {
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            const double di = f.diagInv[bj + i];
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; ++c) xi[c] -= di * wi[c];
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            const double q = f.q2x2[k];
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; ++c) {
                x0[c] -= q * w1[c];
                x1[c] -= q * w0[c];
            }
        }
    }

    for (int col = m - 1; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            __m512d vl = _mm512_set1_pd(lij);
            int c = 0;
            for (; c + 8 <= nRhs; c += 8) {
                __m512d vx = _mm512_loadu_pd(xCol + c);
                vx = _mm512_fnmadd_pd(vl, _mm512_loadu_pd(xRow + c), vx);
                _mm512_storeu_pd(xCol + c, vx);
            }
            if (c < nRhs) {
                __mmask8 mask = (__mmask8)((1u << (nRhs - c)) - 1u);
                __m512d vx = _mm512_maskz_loadu_pd(mask, xCol + c);
                vx = _mm512_fnmadd_pd(vl, _mm512_maskz_loadu_pd(mask, xRow + c), vx);
                _mm512_mask_storeu_pd(xCol + c, mask, vx);
            }
        }
    }

    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

// ============================================================================
// Execution Plan & ABA-Safe Fingerprint
// ============================================================================

inline uint64_t FastHashBytes(const void* data, size_t nBytes, uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept {
    if (!data || nBytes == 0) return seed;
    const auto* p8 = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (nBytes * 0xBF58476D1CE4E5B9ULL);
    size_t i = 0;
    for (; i + 8 <= nBytes; i += 8) {
        uint64_t v;
        std::memcpy(&v, p8 + i, 8);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31);
    }
    if (i < nBytes) {
        uint64_t v = 0;
        std::memcpy(&v, p8 + i, nBytes - i);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
    }
    return h;
}

struct SubtreeRange {
    int supLo;
    int supHi;
    int colHi;
    int64_t work;
};

struct TopLevelGroup {
    std::vector<int> smallNodes;
    std::vector<int32_t> smallTopIdx;
    std::vector<int64_t> smallSendOff;
    std::vector<int> bigNodes;
    std::vector<int32_t> bigTopIdx;
};

struct PullSegment {
    int64_t sendRowPos;
    int32_t rowPos;
    int32_t len;
};

struct PlanFingerprint {
    const NcsLdlFactorData* facPtr = nullptr;
    const void* memPtr = nullptr;
    uint64_t memBytes = 0;
    int32_t nOld = 0, n = 0, nSup = 0, num2x2 = 0, numSwapPairs = 0, hasScale = 0;
    int64_t nFacNz = 0;
    const int32_t* supColStart = nullptr;
    const int32_t* supRowPtr = nullptr;
    const double* values = nullptr;
    const double* diagInv = nullptr;
    uint64_t structHash = 0;
    int numThreads = 0;
    bool deterministic = false;

    static uint64_t hashIntArrayBounded(const int32_t* arr, int len, uint64_t h) noexcept {
        if (!arr || len <= 0) return h;
        if (len <= 16384) {
            return FastHashBytes(arr, (size_t)len * sizeof(int32_t), h);
        }
        const int step = len / 4096;
        for (int i = 0; i < len; i += step) {
            h ^= (uint64_t)(uint32_t)arr[i];
            h *= 0x94D049BB133111EBULL;
            h ^= (h >> 31);
        }
        h ^= (uint64_t)(uint32_t)arr[len - 1];
        return h * 0x94D049BB133111EBULL;
    }

    static uint64_t computeHash(const NcsLdlFactorData& f) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        h = hashIntArrayBounded(f.supColStart, f.nSup + 1, h);
        h = hashIntArrayBounded(f.supRowPtr, f.nSup + 1, h);
        h = hashIntArrayBounded(f.supParent, f.nSup, h);
        h = hashIntArrayBounded(f.numSwaps, f.nSup, h);
        h = hashIntArrayBounded(f.row2x2, f.num2x2, h);
        h = hashIntArrayBounded(f.swaps, 2 * f.numSwapPairs, h);
        h = hashIntArrayBounded(f.permInv, f.n, h);
        h = hashIntArrayBounded(f.oldToNew, f.nOld, h);
        if (f.nFacNz > 0 && f.values) {
            int64_t step = std::max<int64_t>(1, f.nFacNz / 64);
            for (int64_t i = 0; i < f.nFacNz; i += step) {
                uint64_t bits;
                std::memcpy(&bits, &f.values[i], 8);
                h ^= bits;
                h *= 0x94D049BB133111EBULL;
            }
        }
        if (f.hasScale != 0 && f.rhsScale && f.n > 0) {
            int step = std::max(1, f.n / 64);
            for (int i = 0; i < f.n; i += step) {
                uint64_t bits;
                std::memcpy(&bits, &f.rhsScale[i], 8);
                h ^= bits;
                h *= 0x94D049BB133111EBULL;
            }
        }
        return h;
    }

    bool matches(const NcsLdlFactorData& f, int th, bool det) const noexcept {
        if (facPtr != &f || memPtr != f._mem || memBytes != f._memBytes || numThreads != th || deterministic != det) return false;
        if (nOld != f.nOld || n != f.n || nSup != f.nSup || nFacNz != f.nFacNz) return false;
        if (num2x2 != f.num2x2 || numSwapPairs != f.numSwapPairs || hasScale != f.hasScale) return false;
        if (supColStart != f.supColStart || supRowPtr != f.supRowPtr || values != f.values || diagInv != f.diagInv) return false;
        return structHash == computeHash(f);
    }

    static PlanFingerprint make(const NcsLdlFactorData& f, int th, bool det) noexcept {
        PlanFingerprint fp;
        fp.facPtr = &f;
        fp.memPtr = f._mem;
        fp.memBytes = f._memBytes;
        fp.nOld = f.nOld; fp.n = f.n; fp.nSup = f.nSup;
        fp.num2x2 = f.num2x2; fp.numSwapPairs = f.numSwapPairs; fp.hasScale = f.hasScale;
        fp.nFacNz = f.nFacNz;
        fp.supColStart = f.supColStart; fp.supRowPtr = f.supRowPtr;
        fp.values = f.values; fp.diagInv = f.diagInv;
        fp.structHash = computeHash(f);
        fp.numThreads = th;
        fp.deterministic = det;
        return fp;
    }
};

struct FactorPlan {
    PlanFingerprint fp;
    int effThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;
    bool identityOldToNew = true;

    std::vector<int32_t> inGatherIdx;
    std::vector<double> permScale;

    std::vector<int32_t> swapOff;
    std::vector<int32_t> p2x2Off;
    int maxSupSize = 1;
    int maxRowsRest = 0;

    std::vector<std::vector<SubtreeRange>> threadSubtrees;
    int nTopCols = 0;
    std::vector<int32_t> colToTop;
    std::vector<int32_t> topToCol;

    std::vector<TopLevelGroup> fwdTopLevels;
    std::vector<TopLevelGroup> bwdTopLevels;

    int64_t totalSendRows = 0;
    std::vector<int32_t> topSupPullPtr;
    std::vector<PullSegment> pullSegs;
};

static std::shared_ptr<const FactorPlan> BuildFactorPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    auto plan = std::make_shared<FactorPlan>();
    plan->fp = PlanFingerprint::make(f, reqThreads, deterministic);
    plan->deterministic = deterministic;

    plan->identityOldToNew = (f.nOld == f.n);
    std::vector<int32_t> newToOld(f.n, 0);
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        int iNew = f.oldToNew[iOld];
        if (iNew != iOld) plan->identityOldToNew = false;
        if (iNew >= 0) newToOld[iNew] = iOld;
    }
    plan->inGatherIdx.resize(f.n);
    if (f.hasScale != 0) plan->permScale.resize(f.n);
    for (int p = 0; p < f.n; ++p) {
        int iNew = f.permInv[p];
        plan->inGatherIdx[p] = newToOld[iNew];
        if (f.hasScale != 0) plan->permScale[p] = f.rhsScale[iNew];
    }

    plan->swapOff.resize(f.nSup + 1, 0);
    plan->p2x2Off.resize(f.nSup + 1, 0);
    int64_t totalWork = 0;
    std::vector<int64_t> nodeWork(f.nSup, 0);
    for (int j = 0; j < f.nSup; ++j) {
        plan->swapOff[j + 1] = plan->swapOff[j] + f.numSwaps[j];
        int sz = f.supColStart[j + 1] - f.supColStart[j];
        int nr = f.supRowPtr[j + 1] - f.supRowPtr[j];
        plan->maxSupSize = std::max(plan->maxSupSize, sz);
        plan->maxRowsRest = std::max(plan->maxRowsRest, nr - sz);
        nodeWork[j] = (int64_t)nr * sz + 24;
        totalWork += nodeWork[j];
    }
    for (int k = 0; k < f.num2x2; ++k) {
        int j = f.idSup[f.row2x2[k]];
        plan->p2x2Off[j + 1]++;
    }
    for (int j = 0; j < f.nSup; ++j) {
        plan->p2x2Off[j + 1] += plan->p2x2Off[j];
    }

    int T = std::max(1, reqThreads);
    if (totalWork < 32768 || f.nSup <= 1) {
        plan->effThreads = 1;
        return plan;
    }
    plan->effThreads = T;
    plan->cpuMap = GetCpuTopology().buildCcdAssignment(T);

    std::vector<int32_t> subMin(f.nSup), subMax(f.nSup), subCnt(f.nSup, 1);
    std::vector<int64_t> subWork = nodeWork;
    bool postOrdered = true;
    for (int j = 0; j < f.nSup; ++j) {
        subMin[j] = j;
        subMax[j] = j;
        int p = f.supParent[j];
        if (p != f.nSup && (p <= j || p < 0 || p > f.nSup)) postOrdered = false;
    }
    if (postOrdered) {
        for (int j = 0; j < f.nSup; ++j) {
            int p = f.supParent[j];
            if (p < f.nSup) {
                if (subMin[j] < subMin[p]) subMin[p] = subMin[j];
                if (subMax[j] > subMax[p]) subMax[p] = subMax[j];
                subCnt[p] += subCnt[j];
                subWork[p] += subWork[j];
            }
        }
        for (int j = 0; j < f.nSup; ++j) {
            if (subMax[j] != j || (j - subMin[j] + 1) != subCnt[j]) {
                postOrdered = false;
                break;
            }
        }
    }

    std::vector<uint8_t> inBottom(f.nSup, 0);
    std::vector<SubtreeRange> rawSubtrees;

    if (postOrdered) {
        // Use totalWork / (2.5 * T) so Top Tree stays lean while LPT keeps >94% balance!
        const int64_t wCut = std::max<int64_t>((totalWork * 2) / (5 * T), 8192);
        for (int j = 0; j < f.nSup; ++j) {
            int p = f.supParent[j];
            bool selfSmall = (subWork[j] <= wCut);
            bool parentBigOrRoot = (p == f.nSup) || (subWork[p] > wCut);
            if (selfSmall && parentBigOrRoot) {
                rawSubtrees.push_back({subMin[j], j, f.supColStart[j + 1], subWork[j]});
                for (int s = subMin[j]; s <= j; ++s) inBottom[s] = 1;
            }
        }

        std::vector<SubtreeRange> merged;
        merged.reserve(rawSubtrees.size());
        for (const auto& st : rawSubtrees) {
            if (!merged.empty() &&
                merged.back().supHi + 1 == st.supLo &&
                merged.back().work + st.work <= wCut) {
                merged.back().supHi = st.supHi;
                merged.back().colHi = st.colHi;
                merged.back().work += st.work;
            } else {
                merged.push_back(st);
            }
        }

        std::vector<int> order(merged.size());
        for (size_t i = 0; i < merged.size(); ++i) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (merged[a].work != merged[b].work) return merged[a].work > merged[b].work;
            return a < b;
        });

        using P = std::pair<int64_t, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int t = 0; t < T; ++t) pq.push({0, t});

        plan->threadSubtrees.resize(T);
        for (int idx : order) {
            auto [load, tid] = pq.top();
            pq.pop();
            plan->threadSubtrees[tid].push_back(merged[idx]);
            pq.push({load + merged[idx].work, tid});
        }
        for (int t = 0; t < T; ++t) {
            std::sort(plan->threadSubtrees[t].begin(), plan->threadSubtrees[t].end(),
                      [](const SubtreeRange& a, const SubtreeRange& b) { return a.supLo < b.supLo; });
        }
    }

    std::vector<int> topNodes;
    for (int j = 0; j < f.nSup; ++j) {
        if (!inBottom[j]) topNodes.push_back(j);
    }

    if (!topNodes.empty()) {
        plan->colToTop.assign(f.n, -1);
        int topColCursor = 0;
        for (int j : topNodes) {
            int bj = f.supColStart[j], cEnd = f.supColStart[j + 1];
            for (int c = bj; c < cEnd; ++c) {
                plan->colToTop[c] = topColCursor++;
                plan->topToCol.push_back(c);
            }
        }
        plan->nTopCols = topColCursor;

        std::vector<int> fwdLv(f.nSup, -1);
        int maxFwdLv = 0;
        for (int j : topNodes) {
            int lv = 0;
            for (int ci = f.childrenPtr[j]; ci < f.childrenPtr[j + 1]; ++ci) {
                int ch = f.childrenIds[ci];
                if (!inBottom[ch]) lv = std::max(lv, fwdLv[ch] + 1);
            }
            fwdLv[j] = lv;
            maxFwdLv = std::max(maxFwdLv, lv);
        }

        std::vector<int> bwdLv(f.nSup, -1);
        int maxBwdLv = 0;
        for (int idx = (int)topNodes.size() - 1; idx >= 0; --idx) {
            int j = topNodes[idx];
            int p = f.supParent[j];
            int lv = (p == f.nSup || inBottom[p]) ? 0 : (bwdLv[p] + 1);
            bwdLv[j] = lv;
            maxBwdLv = std::max(maxBwdLv, lv);
        }

        auto isBigNode = [&](int j, int levelNodeCount) -> bool {
            int sz = f.supColStart[j + 1] - f.supColStart[j];
            int r = (f.supRowPtr[j + 1] - f.supRowPtr[j]) - sz;
            if (r < 384) return false;
            if (levelNodeCount == 1) return (int64_t)r * sz >= 16384;
            return ((int64_t)r * sz >= 65536) && (levelNodeCount <= 4 || (int64_t)r * sz >= 262144);
        };

        std::vector<std::vector<int>> tmpFwd(maxFwdLv + 1), tmpBwd(maxBwdLv + 1);
        for (int j : topNodes) {
            tmpFwd[fwdLv[j]].push_back(j);
            tmpBwd[bwdLv[j]].push_back(j);
        }

        const int nTopSup = (int)topNodes.size();
        std::vector<int32_t> supToTopIdx;
        if (deterministic) {
            supToTopIdx.assign(f.nSup, -1);
            for (int ti = 0; ti < nTopSup; ++ti) supToTopIdx[topNodes[ti]] = ti;
        }

        plan->fwdTopLevels.resize(maxFwdLv + 1);
        for (int l = 0; l <= maxFwdLv; ++l) {
            int cnt = (int)tmpFwd[l].size();
            auto& grp = plan->fwdTopLevels[l];
            for (int j : tmpFwd[l]) {
                if (isBigNode(j, cnt)) {
                    grp.bigNodes.push_back(j);
                    if (deterministic) grp.bigTopIdx.push_back(supToTopIdx[j]);
                } else {
                    grp.smallNodes.push_back(j);
                    if (deterministic) grp.smallTopIdx.push_back(supToTopIdx[j]);
                }
            }
        }

        if (deterministic) {
            std::vector<int64_t> topSendOff(nTopSup, -1);
            int64_t totalSendRows = 0;
            for (int l = 0; l <= maxFwdLv; ++l) {
                auto& grp = plan->fwdTopLevels[l];
                const size_t nSmall = grp.smallNodes.size();
                grp.smallSendOff.assign(nSmall, -1);
                if (nSmall >= 2) {
                    for (size_t si = 0; si < nSmall; ++si) {
                        int j = grp.smallNodes[si];
                        int m = f.supColStart[j + 1] - f.supColStart[j];
                        int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                        if (lda > m) {
                            grp.smallSendOff[si] = totalSendRows;
                            topSendOff[grp.smallTopIdx[si]] = totalSendRows;
                            totalSendRows += (lda - m);
                        }
                    }
                }
            }
            plan->totalSendRows = totalSendRows;

            if (totalSendRows > 0) {
                std::vector<int32_t> pullCounts(nTopSup, 0);
                for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                    if (topSendOff[srcTi] < 0) continue;
                    int j = topNodes[srcTi];
                    int m = f.supColStart[j + 1] - f.supColStart[j];
                    int rowStart = f.supRowPtr[j];
                    int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    int r = m;
                    while (r < lda) {
                        int dstSup = f.idSup[rowIds[r]];
                        int dstHi = f.supColStart[dstSup + 1];
                        int dstTi = supToTopIdx[dstSup];
                        if (dstTi >= 0) pullCounts[dstTi]++;
                        ++r;
                        while (r < lda && rowIds[r] < dstHi) ++r;
                    }
                }
                plan->topSupPullPtr.assign(nTopSup + 1, 0);
                for (int ti = 0; ti < nTopSup; ++ti) {
                    plan->topSupPullPtr[ti + 1] = plan->topSupPullPtr[ti] + pullCounts[ti];
                }
                plan->pullSegs.resize(plan->topSupPullPtr[nTopSup]);

                std::vector<int32_t> writePos = plan->topSupPullPtr;
                for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                    int64_t baseSend = topSendOff[srcTi];
                    if (baseSend < 0) continue;
                    int j = topNodes[srcTi];
                    int m = f.supColStart[j + 1] - f.supColStart[j];
                    int rowStart = f.supRowPtr[j];
                    int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    int r = m;
                    while (r < lda) {
                        int rStart = r;
                        int dstSup = f.idSup[rowIds[r]];
                        int dstHi = f.supColStart[dstSup + 1];
                        int dstTi = supToTopIdx[dstSup];
                        ++r;
                        while (r < lda && rowIds[r] < dstHi) ++r;
                        if (dstTi >= 0) {
                            plan->pullSegs[writePos[dstTi]++] = PullSegment{
                                baseSend + (rStart - m),
                                rowStart + rStart,
                                r - rStart
                            };
                        }
                    }
                }
            }
        }

        plan->bwdTopLevels.resize(maxBwdLv + 1);
        for (int l = 0; l <= maxBwdLv; ++l) {
            int cnt = (int)tmpBwd[l].size();
            for (int j : tmpBwd[l]) {
                if (isBigNode(j, cnt)) plan->bwdTopLevels[l].bigNodes.push_back(j);
                else plan->bwdTopLevels[l].smallNodes.push_back(j);
            }
        }
    }

    return plan;
}

static std::shared_ptr<const FactorPlan> GetOrBuildPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    static std::mutex mtx;
    static std::vector<std::shared_ptr<const FactorPlan>> cache;
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < cache.size(); ++i) {
            if (cache[i]->fp.matches(f, reqThreads, deterministic)) {
                auto hit = cache[i];
                if (i > 0) {
                    cache.erase(cache.begin() + (ptrdiff_t)i);
                    cache.insert(cache.begin(), hit);
                }
                return hit;
            }
        }
    }
    auto built = BuildFactorPlan(f, reqThreads, deterministic);
    {
        std::lock_guard<std::mutex> lock(mtx);
        cache.insert(cache.begin(), built);
        if (cache.size() > 8) cache.pop_back();
    }
    return built;
}

struct PaddedAtomicInt {
    alignas(64) std::atomic<int> val{0};
};

struct Workspace {
    AlignedBuffer<double> yP;
    AlignedBuffer<double> sendBuf;
    std::vector<AlignedBuffer<double>> wPriv;
    std::vector<AlignedBuffer<double>> uPriv;
    std::vector<AlignedBuffer<double>> topPriv;
    std::vector<int> dirtyLo;
    std::vector<int> dirtyHi;
    SpinBarrier barrier;
    std::unique_ptr<PaddedAtomicInt[]> dynCursors;
    size_t dynCap = 0;

    void ensureDynCursors(size_t n) {
        if (n > dynCap) {
            dynCursors = std::make_unique<PaddedAtomicInt[]>(n);
            dynCap = n;
        }
        for (size_t i = 0; i < n; ++i) {
            dynCursors[i].val.store(0, std::memory_order_relaxed);
        }
    }
};

static Workspace& AcquireWorkspace(std::unique_lock<std::mutex>& outLock) {
    static std::mutex wsMtx;
    static Workspace ws;
    outLock = std::unique_lock<std::mutex>(wsMtx, std::try_to_lock);
    if (outLock.owns_lock()) return ws;
    thread_local Workspace tlWs;
    return tlWs;
}

// ============================================================================
// Complete Solve Drivers (V2 SpinPool + Sparse-Dirty TopBuf + Prefetch)
// ============================================================================

inline void ApplyPullSegments1(int ti, const FactorPlan& plan, const NcsLdlFactorData& f,
                               const double* __restrict sendBuf, double* __restrict yP) noexcept {
    const int pBeg = plan.topSupPullPtr[ti];
    const int pEnd = plan.topSupPullPtr[ti + 1];
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = plan.pullSegs[p];
        const double* __restrict sPtr = sendBuf + seg.sendRowPos;
        const int32_t* __restrict rPtr = f.supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            yP[rPtr[k]] -= sPtr[k];
        }
    }
}

inline void ApplyPullSegmentsMulti(int ti, int nRhs, const FactorPlan& plan, const NcsLdlFactorData& f,
                                   const double* __restrict sendBuf, double* __restrict yP) noexcept {
    const int pBeg = plan.topSupPullPtr[ti];
    const int pEnd = plan.topSupPullPtr[ti + 1];
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = plan.pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = f.supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            int c = 0;
            for (; c + 8 <= nRhs; c += 8) {
                __m512d vd = _mm512_loadu_pd(dst + c);
                vd = _mm512_sub_pd(vd, _mm512_loadu_pd(src + c));
                _mm512_storeu_pd(dst + c, vd);
            }
            if (c < nRhs) {
                __mmask8 mask = (__mmask8)((1u << (nRhs - c)) - 1u);
                __m512d vd = _mm512_maskz_loadu_pd(mask, dst + c);
                vd = _mm512_sub_pd(vd, _mm512_maskz_loadu_pd(mask, src + c));
                _mm512_mask_storeu_pd(dst + c, mask, vd);
            }
        }
    }
}

static void ExecuteBackSolve1(const NcsLdlFactorData& f, const FactorPlan& plan,
                              double* rhs, Workspace& ws) {
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = plan.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n);
    double* __restrict yP = ws.yP.data;

    // Allow up to 131072 top columns (1 MB per thread) with sparse dirty-range tracking;
    // in deterministic mode always enable topPriv so Step 3a never falls back to atomics.
    const bool useTopBuf = (T > 1 && plan.nTopCols > 0 && (plan.deterministic || plan.nTopCols <= 131072));
    const bool useSendBuf = (T > 1 && plan.deterministic && plan.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)plan.totalSendRows + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) {
            int oldSz = (int)ws.topPriv.size();
            ws.topPriv.resize(T);
            for (int t = oldSz; t < T; ++t) {
                ws.topPriv[t].ensure((size_t)plan.nTopCols + 8);
                std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
            }
        }
        ws.dirtyLo.assign(T, plan.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    for (int t = 0; t < T; ++t) {
        ws.wPriv[t].ensure((size_t)plan.maxSupSize + 8);
        ws.uPriv[t].ensure((size_t)std::max(1, plan.maxRowsRest) + 8);
        if (useTopBuf && ws.topPriv[t].cap < (size_t)plan.nTopCols + 8) {
            ws.topPriv[t].ensure((size_t)plan.nTopCols + 8);
            std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
        }
    }

    const int32_t* __restrict inGather = plan.inGatherIdx.data();
    const double* __restrict pScale = hasScale ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = plan.nTopCols > 0 ? plan.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = plan.nTopCols > 0 ? plan.topToCol.data() : nullptr;

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        if (!hasScale) {
            for (int p = 0; p < n; ++p) yP[p] = rhs[inGather[p]];
        } else {
            for (int p = 0; p < n; ++p) yP[p] = rhs[inGather[p]] * pScale[p];
        }

        for (int j = 0; j < f.nSup; ++j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
            std::memcpy(w, curX, (size_t)m * sizeof(double));
            UnitLowerTrsv1(m, panel, lda, w);
            for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                const int j2 = f.row2x2[k] - bj;
                const double q = f.q2x2[k];
                curX[j2] += q * w[j2 + 1];
                curX[j2 + 1] += q * w[j2];
            }
            if (lda > m) {
                L21GemvScatter1<0>(m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
            }
        }

        for (int j = f.nSup - 1; j >= 0; --j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (lda > m) {
                L21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                    const int j2 = f.row2x2[k] - bj;
                    const double q = f.q2x2[k];
                    curX[j2] -= q * w[j2 + 1];
                    curX[j2 + 1] -= q * w[j2];
                }
            }
            UnitLowerTransTrsv1(m, panel, lda, curX);
            for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
        }

        if (plan.identityOldToNew) {
            if (!hasScale) {
                for (int i = 0; i < n; ++i) rhs[i] = yP[f.perm[i]];
            } else {
                for (int i = 0; i < n; ++i) rhs[i] = yP[f.perm[i]] * f.rhsScale[i];
            }
        } else {
            for (int iOld = 0; iOld < nOld; ++iOld) {
                int iNew = f.oldToNew[iOld];
                rhs[iOld] = (iNew < 0) ? 0.0 : (hasScale ? yP[f.perm[iNew]] * f.rhsScale[iNew] : yP[f.perm[iNew]]);
            }
        }
        return;
    }

    ws.barrier.reset(T);
    const size_t nDynPhases = plan.fwdTopLevels.size() + plan.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        int barPhase = 0;
        size_t dynIdx = 0;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict sendBuf = useSendBuf ? ws.sendBuf.data : nullptr;

        // Steps 0 + 1 + 2: Fused gather + scale + permute with software prefetch
        {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            if (!hasScale) {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) _mm_prefetch(reinterpret_cast<const char*>(&rhs[inGather[p + 24]]), _MM_HINT_T0);
                    yP[p] = rhs[inGather[p]];
                }
            } else {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) _mm_prefetch(reinterpret_cast<const char*>(&rhs[inGather[p + 24]]), _MM_HINT_T0);
                    yP[p] = rhs[inGather[p]] * pScale[p];
                }
            }
        }
        ws.barrier.wait(barPhase);

        // Step 3a: Bottom Independent Subtrees (Forward)
        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            int myDirtyLo = plan.nTopCols, myDirtyHi = -1;
            // Note: topPriv[tid] is ALWAYS kept zeroed after reduction (self-cleaning invariant!),
            // so ZERO full-array memset is needed before subtree execution!

            for (const SubtreeRange& st : myTrees) {
                const int colHi = st.colHi;
                for (int j = st.supLo; j <= st.supHi; ++j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                    std::memcpy(w, curX, (size_t)m * sizeof(double));
                    UnitLowerTrsv1(m, panel, lda, w);
                    for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                    for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                        const int j2 = f.row2x2[k] - bj;
                        const double q = f.q2x2[k];
                        curX[j2] += q * w[j2 + 1];
                        curX[j2 + 1] += q * w[j2];
                    }
                    if (lda > m) {
                        if (plan.nTopCols == 0 || rowIds[lda - 1] < colHi) {
                            L21GemvScatter1<0>(m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        } else if (useTopBuf) {
                            L21GemvScatter1<1>(m, lda, m, lda, panel, curX, rowIds, yP, colHi, colToTop, topBuf, myDirtyLo, myDirtyHi);
                        } else {
                            L21GemvScatter1<2>(m, lda, m, lda, panel, curX, rowIds, yP, colHi, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        }
                    }
                }
            }

            if (useTopBuf) {
                ws.dirtyLo[tid] = myDirtyLo;
                ws.dirtyHi[tid] = myDirtyHi;
            }
            ws.barrier.wait(barPhase);

            // Sparse-range self-cleaning reduction of topPriv into yP!
            if (useTopBuf) {
                const int nTop = plan.nTopCols;
                const int chunk = (nTop + numT - 1) / numT;
                const int tcBeg = std::min(nTop, tid * chunk);
                const int tcEnd = std::min(nTop, (tid + 1) * chunk);

                if (tcBeg < tcEnd) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        double sum = 0.0;
                        for (int t = 0; t < numT; ++t) {
                            if (tc >= ws.dirtyLo[t] && tc <= ws.dirtyHi[t]) {
                                double v = ws.topPriv[t].data[tc];
                                uint64_t bits;
                                std::memcpy(&bits, &v, sizeof(bits));
                                if (bits != 0) {
                                    sum += v;
                                    ws.topPriv[t].data[tc] = 0.0;
                                }
                            }
                        }
                        if (sum != 0.0) yP[topToCol[tc]] -= sum;
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Step 3b: Top Tree Forward Solve
        int dummyLo = 0, dummyHi = -1;
        for (const TopLevelGroup& grp : plan.fwdTopLevels) {
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                if (nSmall == 1) {
                    if (tid == 0) {
                        const int j = grp.smallNodes[0];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[0], plan, f, sendBuf, yP);
                        for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        std::memcpy(w, curX, (size_t)m * sizeof(double));
                        UnitLowerTrsv1(m, panel, lda, w);
                        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] += q * w[j2 + 1];
                            curX[j2 + 1] += q * w[j2];
                        }
                        if (lda > m) {
                            L21GemvScatter1<0>(m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                    }
                } else {
                    while (true) {
                        int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nSmall) break;
                        const int j = grp.smallNodes[idx];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[idx], plan, f, sendBuf, yP);
                        for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        std::memcpy(w, curX, (size_t)m * sizeof(double));
                        UnitLowerTrsv1(m, panel, lda, w);
                        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] += q * w[j2 + 1];
                            curX[j2 + 1] += q * w[j2];
                        }
                        if (lda > m) {
                            if (plan.deterministic) {
                                L21GemvToBuf1(m, lda, panel, curX, sendBuf + grp.smallSendOff[idx]);
                            } else {
                                L21GemvScatter1<3>(m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }

            for (size_t bi = 0; bi < grp.bigNodes.size(); ++bi) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (tid == 0) {
                    if (useSendBuf) ApplyPullSegments1(grp.bigTopIdx[bi], plan, f, sendBuf, yP);
                    for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    std::memcpy(w, curX, (size_t)m * sizeof(double));
                    UnitLowerTrsv1(m, panel, lda, w);
                    for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                    for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                        const int j2 = f.row2x2[k] - bj;
                        const double q = f.q2x2[k];
                        curX[j2] += q * w[j2 + 1];
                        curX[j2 + 1] += q * w[j2];
                    }
                }
                ws.barrier.wait(barPhase);

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 63) / 64;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 64);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 64);
                    if (rBeg < rEnd) {
                        L21GemvScatter1<0>(m, lda, rBeg, rEnd, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
        }

        // Step 4a: Top Tree Backward Solve
        for (const TopLevelGroup& grp : plan.bwdTopLevels) {
            for (int j : grp.bigNodes) {
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 31) / 32;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 32);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 32);
                    if (rBeg < rEnd) {
                        L21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::memset(w, 0, (size_t)m * sizeof(double));
                    }
                    ws.barrier.wait(barPhase);

                    if (tid == 0) {
                        double* w0 = ws.wPriv[0].data;
                        for (int t = 1; t < numT; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (int i = 0; i < m; ++i) w0[i] += wt[i];
                        }
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w0[j2 + 1];
                            curX[j2 + 1] -= q * w0[j2];
                        }
                        UnitLowerTransTrsv1(m, panel, lda, curX);
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                    ws.barrier.wait(barPhase);
                } else {
                    if (tid == 0) {
                        UnitLowerTransTrsv1(m, panel, lda, curX);
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                    ws.barrier.wait(barPhase);
                }
            }

            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                while (true) {
                    int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nSmall) break;
                    const int j = grp.smallNodes[idx];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (lda > m) {
                        L21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                    UnitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Step 4b: Bottom Independent Subtrees Backward Solve
        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            for (int ti = (int)myTrees.size() - 1; ti >= 0; --ti) {
                const SubtreeRange& st = myTrees[ti];
                for (int j = st.supHi; j >= st.supLo; --j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (lda > m) {
                        L21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                    UnitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.barrier.wait(barPhase);
        }

        // Steps 5 + 6 + 7: Fused unpermute + unscale + expand with software prefetch
        if (plan.identityOldToNew) {
            const int chunk = (n + numT - 1) / numT;
            const int iBeg = std::min(n, tid * chunk);
            const int iEnd = std::min(n, (tid + 1) * chunk);
            if (!hasScale) {
                for (int i = iBeg; i < iEnd; ++i) {
                    if (i + 24 < iEnd) _mm_prefetch(reinterpret_cast<const char*>(&yP[f.perm[i + 24]]), _MM_HINT_T0);
                    rhs[i] = yP[f.perm[i]];
                }
            } else {
                for (int i = iBeg; i < iEnd; ++i) {
                    if (i + 24 < iEnd) _mm_prefetch(reinterpret_cast<const char*>(&yP[f.perm[i + 24]]), _MM_HINT_T0);
                    rhs[i] = yP[f.perm[i]] * f.rhsScale[i];
                }
            }
        } else {
            const int chunk = (nOld + numT - 1) / numT;
            const int iBeg = std::min(nOld, tid * chunk);
            const int iEnd = std::min(nOld, (tid + 1) * chunk);
            for (int iOld = iBeg; iOld < iEnd; ++iOld) {
                const int iNew = f.oldToNew[iOld];
                rhs[iOld] = (iNew < 0) ? 0.0 : (hasScale ? yP[f.perm[iNew]] * f.rhsScale[iNew] : yP[f.perm[iNew]]);
            }
        }
    });
}

static void ExecuteBackSolveMulti(const NcsLdlFactorData& f, const FactorPlan& plan,
                                  double* rhs, int nRhs, Workspace& ws) {
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = plan.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n * nRhs);
    double* __restrict yP = ws.yP.data;

    const bool useTopBuf = (T > 1 && plan.nTopCols > 0 &&
                            (plan.deterministic || (size_t)plan.nTopCols * nRhs <= 131072));
    const bool useSendBuf = (T > 1 && plan.deterministic && plan.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)plan.totalSendRows * nRhs + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) {
            int oldSz = (int)ws.topPriv.size();
            ws.topPriv.resize(T);
            for (int t = oldSz; t < T; ++t) {
                ws.topPriv[t].ensure((size_t)plan.nTopCols * nRhs + 8);
                std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
            }
        }
        ws.dirtyLo.assign(T, plan.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    for (int t = 0; t < T; ++t) {
        ws.wPriv[t].ensure((size_t)plan.maxSupSize * nRhs + 8);
        ws.uPriv[t].ensure((size_t)std::max(1, plan.maxRowsRest) * nRhs + 8);
        if (useTopBuf && ws.topPriv[t].cap < (size_t)plan.nTopCols * nRhs + 8) {
            ws.topPriv[t].ensure((size_t)plan.nTopCols * nRhs + 8);
            std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
        }
    }

    const int32_t* __restrict inGather = plan.inGatherIdx.data();
    const double* __restrict pScale = hasScale ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = plan.nTopCols > 0 ? plan.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = plan.nTopCols > 0 ? plan.topToCol.data() : nullptr;

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        for (int p = 0; p < n; ++p) {
            const int iOld = inGather[p];
            double* dst = yP + (size_t)p * nRhs;
            if (!hasScale) {
                for (int c = 0; c < nRhs; ++c) dst[c] = rhs[(size_t)c * nOld + iOld];
            } else {
                const double sc = pScale[p];
                for (int c = 0; c < nRhs; ++c) dst[c] = rhs[(size_t)c * nOld + iOld] * sc;
            }
        }

        for (int j = 0; j < f.nSup; ++j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + (size_t)bj * nRhs;

            ForwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
            if (lda > m) {
                L21GemmScatterMulti<0>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
            }
        }

        for (int j = f.nSup - 1; j >= 0; --j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + (size_t)bj * nRhs;

            if (lda > m) {
                L21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
            }
            BackwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
        }

        for (int iOld = 0; iOld < nOld; ++iOld) {
            const int iNew = f.oldToNew[iOld];
            if (iNew < 0) {
                for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = 0.0;
            } else {
                const double* src = yP + (size_t)f.perm[iNew] * nRhs;
                if (!hasScale) {
                    for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = src[c];
                } else {
                    const double sc = f.rhsScale[iNew];
                    for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = src[c] * sc;
                }
            }
        }
        return;
    }

    ws.barrier.reset(T);
    const size_t nDynPhases = plan.fwdTopLevels.size() + plan.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        int barPhase = 0;
        size_t dynIdx = 0;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict sendBuf = useSendBuf ? ws.sendBuf.data : nullptr;

        {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            for (int p = pBeg; p < pEnd; ++p) {
                const int iOld = inGather[p];
                double* dst = yP + (size_t)p * nRhs;
                if (!hasScale) {
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhs[(size_t)c * nOld + iOld];
                } else {
                    const double sc = pScale[p];
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhs[(size_t)c * nOld + iOld] * sc;
                }
            }
        }
        ws.barrier.wait(barPhase);

        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            int myDirtyLo = plan.nTopCols, myDirtyHi = -1;

            for (const SubtreeRange& st : myTrees) {
                const int colHi = st.colHi;
                for (int j = st.supLo; j <= st.supHi; ++j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    ForwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                    if (lda > m) {
                        if (plan.nTopCols == 0 || rowIds[lda - 1] < colHi) {
                            L21GemmScatterMulti<0>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        } else if (useTopBuf) {
                            L21GemmScatterMulti<1>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, colHi, colToTop, topBuf, myDirtyLo, myDirtyHi);
                        } else {
                            L21GemmScatterMulti<2>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, colHi, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        }
                    }
                }
            }

            if (useTopBuf) {
                ws.dirtyLo[tid] = myDirtyLo;
                ws.dirtyHi[tid] = myDirtyHi;
            }
            ws.barrier.wait(barPhase);

            if (useTopBuf) {
                const int nTop = plan.nTopCols;
                const int chunk = (nTop + numT - 1) / numT;
                const int tcBeg = std::min(nTop, tid * chunk);
                const int tcEnd = std::min(nTop, (tid + 1) * chunk);
                if (tcBeg < tcEnd) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        double* dst = yP + (size_t)topToCol[tc] * nRhs;
                        for (int t = 0; t < numT; ++t) {
                            if (tc >= ws.dirtyLo[t] && tc <= ws.dirtyHi[t]) {
                                double* src = ws.topPriv[t].data + (size_t)tc * nRhs;
                                for (int c = 0; c < nRhs; ++c) {
                                    double v = src[c];
                                    uint64_t bits;
                                    std::memcpy(&bits, &v, sizeof(bits));
                                    if (bits != 0) {
                                        dst[c] -= v;
                                        src[c] = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        int dummyLo = 0, dummyHi = -1;
        for (const TopLevelGroup& grp : plan.fwdTopLevels) {
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                if (nSmall == 1) {
                    if (tid == 0) {
                        const int j = grp.smallNodes[0];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + (size_t)bj * nRhs;

                        if (useSendBuf) ApplyPullSegmentsMulti(grp.smallTopIdx[0], nRhs, plan, f, sendBuf, yP);
                        ForwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                        if (lda > m) {
                            L21GemmScatterMulti<0>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                    }
                } else {
                    while (true) {
                        int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nSmall) break;
                        const int j = grp.smallNodes[idx];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + (size_t)bj * nRhs;

                        if (useSendBuf) ApplyPullSegmentsMulti(grp.smallTopIdx[idx], nRhs, plan, f, sendBuf, yP);
                        ForwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                        if (lda > m) {
                            if (plan.deterministic) {
                                L21GemmToBufMulti(m, lda, nRhs, panel, curX, sendBuf + (size_t)grp.smallSendOff[idx] * nRhs);
                            } else {
                                L21GemmScatterMulti<3>(m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
            for (size_t bi = 0; bi < grp.bigNodes.size(); ++bi) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (tid == 0) {
                    if (useSendBuf) ApplyPullSegmentsMulti(grp.bigTopIdx[bi], nRhs, plan, f, sendBuf, yP);
                    ForwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
                ws.barrier.wait(barPhase);
                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 15) / 16;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 16);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 16);
                    if (rBeg < rEnd) {
                        L21GemmScatterMulti<0>(m, lda, rBeg, rEnd, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
        }

        for (const TopLevelGroup& grp : plan.bwdTopLevels) {
            for (int j : grp.bigNodes) {
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 15) / 16;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 16);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 16);
                    if (rBeg < rEnd) {
                        L21TransGatherGemmMulti(m, lda, rBeg, rEnd, nRhs, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::memset(w, 0, (size_t)m * nRhs * sizeof(double));
                    }
                    ws.barrier.wait(barPhase);
                    if (tid == 0) {
                        double* w0 = ws.wPriv[0].data;
                        const size_t len = (size_t)m * nRhs;
                        for (int t = 1; t < numT; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (size_t i = 0; i < len; ++i) w0[i] += wt[i];
                        }
                        BackwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w0);
                    }
                    ws.barrier.wait(barPhase);
                } else {
                    if (tid == 0) {
                        BackwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, nullptr);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                while (true) {
                    int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nSmall) break;
                    const int j = grp.smallNodes[idx];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    if (lda > m) {
                        L21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
                    }
                    BackwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
                ws.barrier.wait(barPhase);
            }
        }

        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            for (int ti = (int)myTrees.size() - 1; ti >= 0; --ti) {
                const SubtreeRange& st = myTrees[ti];
                for (int j = st.supHi; j >= st.supLo; --j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    if (lda > m) {
                        L21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
                    }
                    BackwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
            }
            ws.barrier.wait(barPhase);
        }

        {
            const int chunk = (nOld + numT - 1) / numT;
            const int iBeg = std::min(nOld, tid * chunk);
            const int iEnd = std::min(nOld, (tid + 1) * chunk);
            for (int iOld = iBeg; iOld < iEnd; ++iOld) {
                const int iNew = f.oldToNew[iOld];
                if (iNew < 0) {
                    for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = 0.0;
                } else {
                    const double* src = yP + (size_t)f.perm[iNew] * nRhs;
                    if (!hasScale) {
                        for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = src[c];
                    } else {
                        const double sc = f.rhsScale[iNew];
                        for (int c = 0; c < nRhs; ++c) rhs[(size_t)c * nOld + iOld] = src[c] * sc;
                    }
                }
            }
        }
    });
}

static int DefaultThreadCount() noexcept {
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env && *env) {
        int v = std::atoi(env);
        if (v > 0) return v;
    }
    return std::max(1, GetCpuTopology().totalAllowed);
}

static bool EnvDeterministicEnabled() noexcept {
    const char* env = std::getenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
    if (!env || !*env) return false;
    if (env[0] == '0' && env[1] == '\0') return false;
    if ((env[0] == 'f' || env[0] == 'F') && (env[1] == '\0' || env[1] == 'a' || env[1] == 'A')) return false;
    if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) return false;
    if ((env[0] == 'n' || env[0] == 'N') && (env[1] == '\0' || env[1] == 'o' || env[1] == 'O')) return false;
    return true;
}

} // anonymous namespace

extern "C" __attribute__((visibility("default")))
int ncs_ldl_external_backsolve(const NcsLdlFactorData* factor, double* rhs, int nRhs,
                               const NcsLdlBackSolveContext* ctx) {
    if (factor == nullptr) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->magic != NCS_LDL_EXPORT_MAGIC ||
        factor->version != NCS_LDL_EXPORT_VERSION ||
        factor->scalarType != NCS_LDL_SCALAR_REAL_DOUBLE) {
        return NCS_LDL_RETCODE_NOT_IMPLEMENTED;
    }
    if (nRhs < 0 || (nRhs > 0 && rhs == nullptr)) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->n < 0 || factor->nOld < factor->n || factor->nSup < 0) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (nRhs == 0) {
        return NCS_LDL_RETCODE_SUCCESS;
    }
    if (factor->n == 0) {
        std::memset(rhs, 0, (size_t)factor->nOld * (size_t)nRhs * sizeof(double));
        return NCS_LDL_RETCODE_SUCCESS;
    }

    int reqThreads = (ctx != nullptr && ctx->numThreads > 0) ? ctx->numThreads : DefaultThreadCount();
    if (reqThreads < 1) reqThreads = 1;
    const bool deterministic = (ctx != nullptr && ctx->reserved[0] != 0) || EnvDeterministicEnabled();

    try {
        auto plan = GetOrBuildPlan(*factor, reqThreads, deterministic);
        std::unique_lock<std::mutex> wsLock;
        Workspace& ws = AcquireWorkspace(wsLock);
        if (nRhs == 1) {
            ExecuteBackSolve1(*factor, *plan, rhs, ws);
        } else if (deterministic && nRhs > 32) {
            for (int cOff = 0; cOff < nRhs; cOff += 32) {
                int curRhs = std::min(32, nRhs - cOff);
                ExecuteBackSolveMulti(*factor, *plan, rhs + (size_t)cOff * factor->nOld, curRhs, ws);
            }
        } else {
            ExecuteBackSolveMulti(*factor, *plan, rhs, nRhs, ws);
        }
        return NCS_LDL_RETCODE_SUCCESS;
    } catch (...) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
}
