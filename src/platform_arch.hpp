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
    static_assert(sizeof(double) == sizeof(uint64_t), "double must be 64-bit");
#if defined(__GNUC__) || defined(__clang__)
    auto* uptr = reinterpret_cast<uint64_t*>(ptr);
    uint64_t oldBits = __atomic_load_n(uptr, __ATOMIC_RELAXED);
    for (;;) {
        double oldVal;
        std::memcpy(&oldVal, &oldBits, sizeof(double));
        double newVal = oldVal - val;
        uint64_t newBits;
        std::memcpy(&newBits, &newVal, sizeof(double));
        if (__atomic_compare_exchange_n(uptr, &oldBits, newBits, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
#else
    auto* aptr = reinterpret_cast<std::atomic<uint64_t>*>(ptr);
    uint64_t oldBits = aptr->load(std::memory_order_relaxed);
    for (;;) {
        double oldVal;
        std::memcpy(&oldVal, &oldBits, sizeof(double));
        double newVal = oldVal - val;
        uint64_t newBits;
        std::memcpy(&newBits, &newVal, sizeof(double));
        if (aptr->compare_exchange_weak(oldBits, newBits, std::memory_order_relaxed)) {
            break;
        }
    }
#endif
}

inline void AtomicAddDouble(double* ptr, double val) noexcept {
    if (val == 0.0) return;
    static_assert(sizeof(double) == sizeof(uint64_t), "double must be 64-bit");
#if defined(__GNUC__) || defined(__clang__)
    auto* uptr = reinterpret_cast<uint64_t*>(ptr);
    uint64_t oldBits = __atomic_load_n(uptr, __ATOMIC_RELAXED);
    for (;;) {
        double oldVal;
        std::memcpy(&oldVal, &oldBits, sizeof(double));
        double newVal = oldVal + val;
        uint64_t newBits;
        std::memcpy(&newBits, &newVal, sizeof(double));
        if (__atomic_compare_exchange_n(uptr, &oldBits, newBits, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
#else
    auto* aptr = reinterpret_cast<std::atomic<uint64_t>*>(ptr);
    uint64_t oldBits = aptr->load(std::memory_order_relaxed);
    for (;;) {
        double oldVal;
        std::memcpy(&oldVal, &oldBits, sizeof(double));
        double newVal = oldVal + val;
        uint64_t newBits;
        std::memcpy(&newBits, &newVal, sizeof(double));
        if (aptr->compare_exchange_weak(oldBits, newBits, std::memory_order_relaxed)) {
            break;
        }
    }
#endif
}

// ============================================================================
// Cross-Architecture CPU / Cache / NUMA Topology & Adaptive Affinity Policy
// ============================================================================
enum class AffinityPolicy {
    Auto  = 0, // NUMA-local on multi-NUMA when T fits in 1 NUMA; L3-spread on UMA partial-chip; unconstrained otherwise
    On    = 1, // Always spread round-robin across discovered L3/NUMA domains
    Off   = 2, // Never call pthread_setaffinity_np
    Local = 3  // Always keep workers inside the caller's NUMA node
};

inline AffinityPolicy GetAffinityPolicy() noexcept {
    const char* env = std::getenv("NCS_EXTERNAL_LDL_AFFINITY");
    if (!env || !*env) return AffinityPolicy::Auto;
    if (env[0] == '0' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F'))) {
        return AffinityPolicy::Off;
    }
    if (env[0] == 'l' || env[0] == 'L') {
        return AffinityPolicy::Local;
    }
    if (env[0] == '1' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'n' || env[1] == 'N')) ||
        env[0] == 's' || env[0] == 'S' || env[0] == 'c' || env[0] == 'C' || env[0] == 'n' || env[0] == 'N') {
        return AffinityPolicy::On;
    }
    return AffinityPolicy::Auto;
}

struct CpuTopology {
#if defined(__linux__)
    cpu_set_t baseAllowedMask{};
    // Entries [0 .. nL3Domains - 1]: per-L3/NUMA domain masks
    // Entries [nL3Domains .. nL3Domains + nNumaNodes - 1]: per-NUMA whole-node masks
    std::vector<cpu_set_t> domainMasks;
#endif
    int nL3Domains = 1;
    std::vector<int> domainPhysCount;
    std::vector<int> domainNumaIdx;
    std::vector<int> numaIds;
    std::vector<int> numaPhysCount;
    std::vector<int> cpuToNumaIdx;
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
        for (int node = 0; node < 32; ++node) {
            std::string p = "/sys/devices/system/node/node" + std::to_string(node) +
                            "/cpu" + std::to_string(cpu);
            FILE* fp = std::fopen((p + "/online").c_str(), "r");
            if (fp) {
                std::fclose(fp);
                return node;
            }
            fp = std::fopen((p + "/topology/core_id").c_str(), "r");
            if (fp) {
                std::fclose(fp);
                return node;
            }
        }
        return 0;
    }

    int callerNumaIdx() const noexcept {
#if defined(__linux__)
        int cpu = sched_getcpu();
        if (cpu >= 0 && cpu < (int)cpuToNumaIdx.size()) {
            int ni = cpuToNumaIdx[cpu];
            if (ni >= 0 && ni < numNumaNodes) return ni;
        }
#endif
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
            topo.domainNumaIdx.push_back(0);
            topo.numaIds.push_back(0);
            topo.numaPhysCount.push_back(1);
            topo.nL3Domains = 1;
            return topo;
        }
        topo.totalAllowed = (int)avail.size();
        topo.cpuToNumaIdx.assign(CPU_SETSIZE, 0);

        int c0 = avail[0];
        std::string c0Base = "/sys/devices/system/cpu/cpu" + std::to_string(c0);
        topo.l2CacheBytes = parseCacheSizeFile(c0Base + "/cache/index2/size", topo.l2CacheBytes);
        topo.l3DomainBytes = parseCacheSizeFile(c0Base + "/cache/index3/size", topo.l3DomainBytes);

        std::vector<uint8_t> seenCore(CPU_SETSIZE, 0);
        struct CpuRec {
            int domKey;
            int numaId;
            int cpu;
            bool isPhys;
        };
        std::vector<CpuRec> recs;
        recs.reserve(avail.size());

        std::vector<int> rawNumas;
        for (int cpu : avail) {
            std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            int firstSib = readFirstIntFile(base + "/topology/thread_siblings_list", cpu);
            int l3Id = readFirstIntFile(base + "/cache/index3/id", -1);
            int numaId = findCpuNumaNode(cpu);
            rawNumas.push_back(numaId);
            int domKey = (l3Id >= 0) ? ((numaId << 16) | (l3Id & 0xFFFF)) : (numaId << 16);
            bool isPhys = false;
            if (firstSib >= 0 && firstSib < CPU_SETSIZE && !seenCore[firstSib]) {
                seenCore[firstSib] = 1;
                isPhys = true;
            }
            recs.push_back({domKey, numaId, cpu, isPhys});
        }

        std::sort(rawNumas.begin(), rawNumas.end());
        rawNumas.erase(std::unique(rawNumas.begin(), rawNumas.end()), rawNumas.end());
        topo.numaIds = rawNumas;
        topo.numNumaNodes = std::max(1, (int)topo.numaIds.size());
        topo.numaPhysCount.assign(topo.numNumaNodes, 0);

        auto findNumaIdx = [&](int nid) -> int {
            for (int i = 0; i < (int)topo.numaIds.size(); ++i) {
                if (topo.numaIds[i] == nid) return i;
            }
            return 0;
        };

        int physTotal = 0;
        for (const auto& r : recs) {
            int ni = findNumaIdx(r.numaId);
            if (r.cpu >= 0 && r.cpu < CPU_SETSIZE) topo.cpuToNumaIdx[r.cpu] = ni;
            if (r.isPhys) {
                ++physTotal;
                topo.numaPhysCount[ni]++;
            }
        }
        topo.totalPhysCores = std::max(1, physTotal);

        std::vector<int> uniqueDoms;
        uniqueDoms.reserve(recs.size());
        for (const auto& r : recs) uniqueDoms.push_back(r.domKey);
        std::sort(uniqueDoms.begin(), uniqueDoms.end());
        uniqueDoms.erase(std::unique(uniqueDoms.begin(), uniqueDoms.end()), uniqueDoms.end());

        topo.nL3Domains = std::max(1, (int)uniqueDoms.size());
        topo.domainMasks.resize((size_t)topo.nL3Domains + (size_t)topo.numNumaNodes);
        topo.domainPhysCount.assign(topo.nL3Domains, 0);
        topo.domainNumaIdx.assign(topo.nL3Domains, 0);

        for (int idx = 0; idx < topo.nL3Domains; ++idx) {
            CPU_ZERO(&topo.domainMasks[idx]);
            int targetDom = uniqueDoms[idx];
            int ni = 0;
            for (const auto& r : recs) {
                if (r.domKey == targetDom) {
                    CPU_SET(r.cpu, &topo.domainMasks[idx]);
                    ni = findNumaIdx(r.numaId);
                    if (r.isPhys) topo.domainPhysCount[idx]++;
                }
            }
            topo.domainNumaIdx[idx] = ni;
            if (topo.domainPhysCount[idx] == 0) topo.domainPhysCount[idx] = 1;
        }
        // Whole-NUMA masks appended at [nL3Domains + ni]
        for (int ni = 0; ni < topo.numNumaNodes; ++ni) {
            CPU_ZERO(&topo.domainMasks[topo.nL3Domains + ni]);
            for (const auto& r : recs) {
                if (findNumaIdx(r.numaId) == ni) {
                    CPU_SET(r.cpu, &topo.domainMasks[topo.nL3Domains + ni]);
                }
            }
            if (topo.numaPhysCount[ni] == 0) topo.numaPhysCount[ni] = 1;
        }
#else
        int hc = (int)std::thread::hardware_concurrency();
        topo.totalAllowed = std::max(1, hc);
        topo.totalPhysCores = topo.totalAllowed;
        topo.nL3Domains = 1;
        topo.domainPhysCount.push_back(topo.totalPhysCores);
        topo.domainNumaIdx.push_back(0);
        topo.numaIds.push_back(0);
        topo.numaPhysCount.push_back(topo.totalPhysCores);
#endif
        return topo;
    }

    // Build per-thread domain assignment; -1 indicates unconstrained (restore baseAllowedMask).
    // Indices [0 .. nL3Domains-1] select an L3 domain; [nL3Domains + ni] selects whole NUMA node ni.
    std::vector<int> buildDomainAssignment(int T) const {
        if (T <= 0) return {};
        const AffinityPolicy pol = GetAffinityPolicy();
        if (pol == AffinityPolicy::Off || (nL3Domains <= 1 && numNumaNodes <= 1)) {
            return std::vector<int>(T, -1);
        }

        auto spreadOverDoms = [&](const std::vector<int>& domList) -> std::vector<int> {
            std::vector<int> assign;
            assign.reserve(T);
            std::vector<int> used(domList.size(), 0);
            for (int t = 0; t < T; ++t) {
                int bestIdx = 0;
                double bestRatio = 1e30;
                for (size_t i = 0; i < domList.size(); ++i) {
                    int d = domList[i];
                    double ratio = (double)used[i] / (double)std::max(1, domainPhysCount[d]);
                    if (ratio < bestRatio) {
                        bestRatio = ratio;
                        bestIdx = (int)i;
                    }
                }
                assign.push_back(domList[bestIdx]);
                used[bestIdx]++;
            }
            return assign;
        };

        if (pol == AffinityPolicy::Local) {
            int ni = callerNumaIdx();
            return std::vector<int>(T, nL3Domains + ni);
        }

        if (pol == AffinityPolicy::Auto) {
            // Respect external taskset / Slurm CPU binding if already constrained to <= T logical CPUs
            if (totalAllowed <= T) {
                return std::vector<int>(T, -1);
            }
            if (numNumaNodes > 1) {
                // Multi-NUMA (e.g. 4-NUMA Kunpeng 920 or dual-socket EPYC):
                // Keep all threads strictly inside the caller's NUMA node whenever T fits in one NUMA node,
                // avoiding remote-DRAM bandwidth collapse and cross-socket spin-barrier stalls.
                int ni = callerNumaIdx();
                int localPhys = (ni >= 0 && ni < (int)numaPhysCount.size()) ? numaPhysCount[ni] : totalPhysCores;
                if (T <= localPhys) {
                    std::vector<int> localDoms;
                    for (int d = 0; d < nL3Domains; ++d) {
                        if (domainNumaIdx[d] == ni) localDoms.push_back(d);
                    }
                    if (localDoms.size() > 1 && T <= localPhys / 2) {
                        return spreadOverDoms(localDoms);
                    }
                    return std::vector<int>(T, nL3Domains + ni);
                }
                // When T exceeds a single NUMA node, leave OS scheduling unconstrained across allowed CPUs.
                return std::vector<int>(T, -1);
            }
            // Single-NUMA UMA:
            // On high-thread full-chip runs (T > totalPhysCores / 2), leaving OS unconstrained is 2%~4.5% faster.
            // On partial-chip runs (e.g. T=8 on 32C 4-CCD EPYC), spread across L3 domains for aggregate L3 bandwidth.
            if (T > totalPhysCores / 2) {
                return std::vector<int>(T, -1);
            }
        }

        std::vector<int> allDoms(nL3Domains);
        for (int d = 0; d < nL3Domains; ++d) allDoms[d] = d;
        return spreadOverDoms(allDoms);
    }

    // Adaptive per-thread topPriv capacity (doubles) scaled to active L3 cache budget
    size_t adaptiveTopBufCap(int T) const noexcept {
        int activeDoms = nL3Domains;
        if (numNumaNodes > 1) {
            int ni = callerNumaIdx();
            int localPhys = (ni >= 0 && ni < (int)numaPhysCount.size()) ? numaPhysCount[ni] : totalPhysCores;
            if (T <= localPhys) {
                int cnt = 0;
                for (int d = 0; d < nL3Domains; ++d) {
                    if (domainNumaIdx[d] == ni) ++cnt;
                }
                if (cnt > 0) activeDoms = cnt;
            }
        }
        size_t totalL3 = l3DomainBytes * (size_t)std::max(1, activeDoms);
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
                if (++spins < 2048) {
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
