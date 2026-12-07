#ifndef NCS_EXT_PLATFORM_ARCH_HPP
#define NCS_EXT_PLATFORM_ARCH_HPP

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <dirent.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ncs_ext {

// ============================================================================
// Architecture-Portable Spin-Pause & Software Prefetch
// ============================================================================
inline void CpuSpinPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void PrefetchReadT0(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

inline bool VerboseLogEnabled() noexcept {
    const char* env = std::getenv("NCS_EXTERNAL_LDL_VERBOSE");
    return env && *env && env[0] != '0' && env[0] != 'f' && env[0] != 'F';
}

// ============================================================================
// 64-Byte Cache-Line Aligned Buffer (Portable POSIX / C11 Allocation)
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
        data = nullptr;
        size_t bytes = ((n * sizeof(T) + 63) & ~size_t(63));
        if (bytes == 0) bytes = 64;
#if defined(_POSIX_C_SOURCE) || defined(__linux__) || defined(__APPLE__)
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || !p) throw std::bad_alloc();
        data = static_cast<T*>(p);
#else
        data = static_cast<T*>(std::aligned_alloc(64, bytes));
        if (!data) throw std::bad_alloc();
#endif
        cap = bytes / sizeof(T);
    }
};

inline void AtomicSubDouble(double* ptr, double val) noexcept {
    if (val == 0.0) return;
    std::atomic_ref<double> ref(*ptr);
    ref.fetch_sub(val, std::memory_order_relaxed);
}

inline void AtomicAddDouble(double* ptr, double val) noexcept {
    if (val == 0.0) return;
    std::atomic_ref<double> ref(*ptr);
    ref.fetch_add(val, std::memory_order_relaxed);
}

// ============================================================================
// Cross-Architecture CPU / Cache / NUMA Topology & Adaptive Affinity Policy
// ============================================================================
enum class AffinityPolicy {
    Auto = 0, // Bind across L3/NUMA domains on multi-NUMA or partial-chip (T <= physCores/2); leave UMA high-T unconstrained
    On   = 1, // Always spread round-robin across discovered L3/NUMA domains
    Off  = 2  // Never call pthread_setaffinity_np
};

inline AffinityPolicy GetAffinityPolicy() noexcept {
    const char* env = std::getenv("NCS_EXTERNAL_LDL_AFFINITY");
    if (!env || !*env) return AffinityPolicy::Auto;
    if (env[0] == '0' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F'))) {
        return AffinityPolicy::Off;
    }
    if (env[0] == '1' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'n' || env[1] == 'N')) ||
        env[0] == 'c' || env[0] == 'C' || env[0] == 'n' || env[0] == 'N') {
        return AffinityPolicy::On;
    }
    return AffinityPolicy::Auto;
}

struct CpuTopology {
#if defined(__linux__)
    cpu_set_t baseAllowedMask{};
    std::vector<cpu_set_t> domainMasks;
#endif
    std::vector<int> domainPhysCount;
    int totalAllowed = 1;
    int totalPhysCores = 1;
    int numNumaNodes = 1;
    size_t l2CacheBytes = 512ULL * 1024ULL;
    size_t l3DomainBytes = 16ULL * 1024ULL * 1024ULL;

    static size_t parseCacheSizeFile(const std::string& path, size_t fallback) noexcept {
        FILE* fp = std::fopen(path.c_str(), "r");
        if (!fp) return fallback;
        char buf[64]{};
        if (!std::fgets(buf, sizeof(buf), fp)) {
            std::fclose(fp);
            return fallback;
        }
        std::fclose(fp);
        char* endp = nullptr;
        unsigned long long val = std::strtoull(buf, &endp, 10);
        if (val == 0) return fallback;
        if (endp) {
            while (*endp && std::isspace((unsigned char)*endp)) ++endp;
            if (*endp == 'K' || *endp == 'k') val *= 1024ULL;
            else if (*endp == 'M' || *endp == 'm') val *= 1024ULL * 1024ULL;
            else if (*endp == 'G' || *endp == 'g') val *= 1024ULL * 1024ULL * 1024ULL;
        }
        return (size_t)val;
    }

    static int readFirstIntFile(const std::string& path, int fallback) noexcept {
        FILE* fp = std::fopen(path.c_str(), "r");
        if (!fp) return fallback;
        int val = fallback;
        if (std::fscanf(fp, "%d", &val) != 1) val = fallback;
        std::fclose(fp);
        return val;
    }

    static int findCpuNumaNode(int cpu) noexcept {
        for (int node = 0; node < 16; ++node) {
            std::string p = "/sys/devices/system/node/node" + std::to_string(node) +
                            "/cpu" + std::to_string(cpu);
            FILE* fp = std::fopen((p + "/online").c_str(), "r");
            if (fp) {
                std::fclose(fp);
                return node;
            }
            // Note: cpu0 often has no 'online' file on some kernels; check topology dir
            fp = std::fopen((p + "/topology/core_id").c_str(), "r");
            if (fp) {
                std::fclose(fp);
                return node;
            }
        }
        return 0;
    }

    static CpuTopology discover() {
        CpuTopology topo;
#if defined(__linux__)
        CPU_ZERO(&topo.baseAllowedMask);
        if (sched_getaffinity(0, sizeof(cpu_set_t), &topo.baseAllowedMask) != 0) {
            int hc = (int)std::thread::hardware_concurrency();
            for (int c = 0; c < std::max(1, hc) && c < CPU_SETSIZE; ++c) CPU_SET(c, &topo.baseAllowedMask);
        }

        std::vector<int> avail;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &topo.baseAllowedMask)) avail.push_back(c);
        }
        if (avail.empty()) {
            CPU_SET(0, &topo.baseAllowedMask);
            topo.domainMasks.push_back(topo.baseAllowedMask);
            topo.domainPhysCount.push_back(1);
            return topo;
        }
        topo.totalAllowed = (int)avail.size();

        int c0 = avail[0];
        std::string c0Base = "/sys/devices/system/cpu/cpu" + std::to_string(c0);
        topo.l2CacheBytes = parseCacheSizeFile(c0Base + "/cache/index2/size", topo.l2CacheBytes);
        topo.l3DomainBytes = parseCacheSizeFile(c0Base + "/cache/index3/size", topo.l3DomainBytes);

        std::vector<uint8_t> seenCore(CPU_SETSIZE, 0);
        std::vector<uint8_t> seenNuma(64, 0);
        // Domain key combines (numaNode << 16) | l3Id so multi-socket / Kunpeng multi-die + EPYC CCDs both partition cleanly!
        std::vector<std::pair<int, int>> domAndCpu;
        std::vector<std::pair<int, int>> domAndPhys;

        int numaCount = 0;
        for (int cpu : avail) {
            std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            int firstSib = readFirstIntFile(base + "/topology/thread_siblings_list", cpu);
            int l3Id = readFirstIntFile(base + "/cache/index3/id", -1);
            int numaId = findCpuNumaNode(cpu);
            if (numaId >= 0 && numaId < 64 && !seenNuma[numaId]) {
                seenNuma[numaId] = 1;
                ++numaCount;
            }
            int domKey = (l3Id >= 0) ? ((numaId << 16) | (l3Id & 0xFFFF)) : numaId;
            domAndCpu.emplace_back(domKey, cpu);
            if (firstSib >= 0 && firstSib < CPU_SETSIZE && !seenCore[firstSib]) {
                seenCore[firstSib] = 1;
                domAndPhys.emplace_back(domKey, firstSib);
            }
        }
        topo.numNumaNodes = std::max(1, numaCount);
        topo.totalPhysCores = std::max(1, (int)domAndPhys.size());

        std::sort(domAndCpu.begin(), domAndCpu.end());
        std::vector<int> uniqueDoms;
        for (auto [dk, cpu] : domAndCpu) {
            if (uniqueDoms.empty() || uniqueDoms.back() != dk) uniqueDoms.push_back(dk);
        }

        topo.domainMasks.resize(uniqueDoms.size());
        topo.domainPhysCount.assign(uniqueDoms.size(), 0);
        for (size_t idx = 0; idx < uniqueDoms.size(); ++idx) {
            CPU_ZERO(&topo.domainMasks[idx]);
            int targetDom = uniqueDoms[idx];
            for (auto [dk, cpu] : domAndCpu) {
                if (dk == targetDom) CPU_SET(cpu, &topo.domainMasks[idx]);
            }
            for (auto [dk, pcpu] : domAndPhys) {
                if (dk == targetDom) topo.domainPhysCount[idx]++;
            }
            if (topo.domainPhysCount[idx] == 0) topo.domainPhysCount[idx] = 1;
        }
#else
        int hc = (int)std::thread::hardware_concurrency();
        topo.totalAllowed = std::max(1, hc);
        topo.totalPhysCores = topo.totalAllowed;
        topo.domainPhysCount.push_back(topo.totalPhysCores);
#endif
        return topo;
    }

    // Build per-thread domain assignment; -1 indicates unconstrained (restore baseAllowedMask).
    std::vector<int> buildDomainAssignment(int T) const {
        if (T <= 0) return {};
        const AffinityPolicy pol = GetAffinityPolicy();
        const int nDom = (int)domainPhysCount.size();
        if (pol == AffinityPolicy::Off || nDom <= 1) {
            return std::vector<int>(T, -1);
        }
        if (pol == AffinityPolicy::Auto) {
            // Respect external taskset / Slurm CPU binding if already constrained to <= T logical CPUs
            if (totalAllowed <= T) {
                return std::vector<int>(T, -1);
            }
            // On single-NUMA UMA nodes when T > totalPhysCores / 2 (e.g. T=16, 32 on 32C EPYC),
            // ablation showed leaving OS scheduling unconstrained across the full chip is 2%~4.5% faster.
            // Retain domain spreading when multi-NUMA (e.g. Kunpeng 920 4-die / dual-socket) or partial-chip (e.g. T=8).
            if (numNumaNodes <= 1 && T > totalPhysCores / 2) {
                return std::vector<int>(T, -1);
            }
        }

        std::vector<int> assign;
        assign.reserve(T);
        std::vector<int> used(nDom, 0);
        for (int t = 0; t < T; ++t) {
            int bestD = 0;
            double bestRatio = 1e30;
            for (int d = 0; d < nDom; ++d) {
                double ratio = (double)used[d] / (double)std::max(1, domainPhysCount[d]);
                if (ratio < bestRatio) {
                    bestRatio = ratio;
                    bestD = d;
                }
            }
            assign.push_back(bestD);
            used[bestD]++;
        }
        return assign;
    }

    // Adaptive per-thread topPriv capacity (doubles) scaled to L3 cache budget
    size_t adaptiveTopBufCap(int T) const noexcept {
        size_t totalL3 = l3DomainBytes * std::max<size_t>(1, domainPhysCount.size());
        size_t perThreadBytes = totalL3 / (size_t)std::max(1, 2 * T);
        size_t doubles = perThreadBytes / sizeof(double);
        return std::clamp<size_t>(doubles, 65536ULL, 262144ULL);
    }
};

inline const CpuTopology& GetCpuTopology() {
    static const CpuTopology topo = CpuTopology::discover();
    return topo;
}

// ============================================================================
// Anti-Preemption Hybrid Spin Barrier & Persistent Worker Pool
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
                    CpuSpinPause();
                } else {
                    std::this_thread::yield();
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
        int targetDom = -1;
        int lastPinnedDom = -1;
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
                    CpuSpinPause();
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

#if defined(__linux__)
            const int dom = self->targetDom;
            if (dom >= 0 && dom < (int)topo.domainMasks.size()) {
                if (dom != self->lastPinnedDom) {
                    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &topo.domainMasks[dom]) == 0) {
                        self->lastPinnedDom = dom;
                    }
                }
            } else if (dom < 0 && self->lastPinnedDom >= 0) {
                // Restore full allowed mask when transitioning from pinned (e.g. T=8) to unconstrained (e.g. T=16/32)
                if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &topo.baseAllowedMask) == 0) {
                    self->lastPinnedDom = -1;
                }
            }
#else
            (void)topo;
#endif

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
    void parallelRun(int numThreads, const std::vector<int>& domMap, F&& func) {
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
            w->targetDom = ((int)domMap.size() > wIdx + 1) ? domMap[wIdx + 1] : -1;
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
                    CpuSpinPause();
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }
};

inline PersistentSpinPool& GetSpinPool() {
    static PersistentSpinPool pool;
    return pool;
}

} // namespace ncs_ext

#endif // NCS_EXT_PLATFORM_ARCH_HPP
