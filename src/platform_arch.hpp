#ifndef NCS_EXT_PLATFORM_ARCH_HPP
#define NCS_EXT_PLATFORM_ARCH_HPP

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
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
// Architecture-Portable Spin-Pause, Calibrated Spin Budgets & Software Prefetch
// ============================================================================
// On x86_64 (Ice Lake / Zen 4), PAUSE takes ~40-140 cycles (~20-50 ns).
// On ARM64 non-SMT server cores (Kunpeng / Neoverse), YIELD executes as a 1-cycle
// NOP, which previously caused 4096 spins to expire in ~3 us and trigger Linux CFS
// sched_yield() storms + cross-NUMA migrations. ISB (~20-40 cycles) suppresses
// coherency bus polling and, paired with calibrated spin counts, matches x86 timing.
#if defined(__aarch64__) || defined(_M_ARM64)
constexpr int kBarrierSpinLimit = 16384;
constexpr int kPoolIdleSpinLimit = 131072;
#else
constexpr int kBarrierSpinLimit = 4096;
constexpr int kPoolIdleSpinLimit = 32000;
#endif

inline void CpuSpinPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("isb" ::: "memory");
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

inline void PrefetchWriteT0(void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 1, 3);
#else
    (void)ptr;
#endif
}

inline const char* GetEnvWithFallback(const char* primary, const char* legacy) noexcept {
    const char* v = std::getenv(primary);
    if (v && *v) return v;
    if (legacy) {
        v = std::getenv(legacy);
        if (v && *v) return v;
    }
    return nullptr;
}

inline bool VerboseLogEnabled() noexcept {
    const char* env = GetEnvWithFallback("NCS_LDL_BACKSOLVE_VERBOSE", "NCS_EXTERNAL_LDL_VERBOSE");
    return env && *env && env[0] != '0' && env[0] != 'f' && env[0] != 'F';
}

inline int EnvTopThreadsOverride() noexcept {
    const char* env = GetEnvWithFallback("NCS_LDL_BACKSOLVE_TOP_THREADS", nullptr);
    if (!env || !*env) return 0;
    int v = std::atoi(env);
    return (v > 0) ? v : 0;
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
    Auto  = 0, // Default: unconstrained on uniform 2-NUMA & full-chip UMA; socket/page-aware contiguous on hierarchical 4+ NUMA; L3-spread on 1-NUMA multi-CCD partial-chip
    Off   = 1, // Never call pthread_setaffinity_np
    On    = 2, // Contiguous block spread across discovered L3/NUMA domains
    Local = 3, // Keep workers inside the caller's NUMA node
    Numa  = 4  // Force page-distribution-weighted contiguous NUMA placement
};

inline AffinityPolicy GetAffinityPolicy() noexcept {
    const char* env = GetEnvWithFallback("NCS_LDL_BACKSOLVE_AFFINITY", "NCS_EXTERNAL_LDL_AFFINITY");
    if (!env || !*env) return AffinityPolicy::Auto;
    if (env[0] == '0' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F'))) {
        return AffinityPolicy::Off;
    }
    if (env[0] == 'a' || env[0] == 'A') {
        return AffinityPolicy::Auto;
    }
    if (env[0] == 'l' || env[0] == 'L') {
        return AffinityPolicy::Local;
    }
    if (env[0] == 'n' || env[0] == 'N' || env[0] == 'p' || env[0] == 'P') {
        return AffinityPolicy::Numa;
    }
    if (env[0] == '1' || ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'n' || env[1] == 'N')) ||
        env[0] == 's' || env[0] == 'S' || env[0] == 'c' || env[0] == 'C') {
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
    std::vector<int> numaDist; // [ni * numNumaNodes + nj], default 10 (self) / 20 (other)
    int maxNumaDist = 10;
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

        // Parse NUMA distance matrix from /sys/devices/system/node/node<id>/distance
        topo.numaDist.assign((size_t)topo.numNumaNodes * (size_t)topo.numNumaNodes, 20);
        for (int ni = 0; ni < topo.numNumaNodes; ++ni) {
            topo.numaDist[(size_t)ni * (size_t)topo.numNumaNodes + (size_t)ni] = 10;
            std::string dPath = "/sys/devices/system/node/node" + std::to_string(topo.numaIds[ni]) + "/distance";
            FILE* fp = std::fopen(dPath.c_str(), "r");
            if (!fp) continue;
            std::vector<int> rowDists;
            int dv = 0;
            while (std::fscanf(fp, "%d", &dv) == 1) rowDists.push_back(dv);
            std::fclose(fp);
            for (int nj = 0; nj < topo.numNumaNodes; ++nj) {
                int rawId = topo.numaIds[nj];
                if (rawId >= 0 && rawId < (int)rowDists.size() && rowDists[rawId] > 0) {
                    topo.numaDist[(size_t)ni * (size_t)topo.numNumaNodes + (size_t)nj] = rowDists[rawId];
                    if (rowDists[rawId] > topo.maxNumaDist) topo.maxNumaDist = rowDists[rawId];
                }
            }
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
        topo.numaDist.assign(1, 10);
        topo.maxNumaDist = 10;
#endif
        return topo;
    }

    int numaDistance(int ni, int nj) const noexcept {
        if (ni < 0 || ni >= numNumaNodes || nj < 0 || nj >= numNumaNodes) return 20;
        const size_t idx = (size_t)ni * (size_t)numNumaNodes + (size_t)nj;
        if (idx < numaDist.size()) return numaDist[idx];
        return (ni == nj) ? 10 : 20;
    }

    // Order NUMA nodes by proximity to anchor node (keeps intra-socket NUMA pairs adjacent)
    std::vector<int> orderedNumaIndices(int anchorNi) const {
        std::vector<int> order(numNumaNodes);
        for (int i = 0; i < numNumaNodes; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            int da = numaDistance(anchorNi, a);
            int db = numaDistance(anchorNi, b);
            if (da != db) return da < db;
            return a < b;
        });
        return order;
    }

    // Contiguous block assignment across domains (keeps adjacent tid, tid+1 in same NUMA/L3 domain)
    static std::vector<int> assignContiguousWeighted(int T, const std::vector<int>& domList,
                                                     const std::vector<double>& weights,
                                                     const std::vector<int>& caps) {
        const int K = (int)domList.size();
        if (T <= 0 || K <= 0) return std::vector<int>(std::max(0, T), -1);
        std::vector<int> counts(K, 0);
        double wSum = 0.0;
        for (int i = 0; i < K; ++i) wSum += std::max(0.0, weights[i]);
        if (wSum <= 0.0) {
            for (int i = 0; i < K; ++i) wSum += (double)std::max(1, caps[i]);
        }
        // Always give slot 0 to domList[0] (anchor / caller NUMA) when possible
        int remaining = T;
        if (remaining > 0 && caps[0] > 0) {
            counts[0] = 1;
            remaining--;
        }
        while (remaining > 0) {
            int best = -1;
            double bestScore = -1.0;
            for (int i = 0; i < K; ++i) {
                if (counts[i] >= caps[i]) continue;
                double wi = (weights[i] > 0.0) ? weights[i] : 1e-6;
                double score = wi / (double)(counts[i] + 1);
                if (score > bestScore) {
                    bestScore = score;
                    best = i;
                }
            }
            if (best < 0) {
                // Overflow capacities evenly if T > sum(caps)
                int minIdx = 0;
                for (int i = 1; i < K; ++i) {
                    if (counts[i] < counts[minIdx]) minIdx = i;
                }
                counts[minIdx]++;
            } else {
                counts[best]++;
            }
            remaining--;
        }
        std::vector<int> assign;
        assign.reserve(T);
        for (int i = 0; i < K; ++i) {
            for (int c = 0; c < counts[i]; ++c) assign.push_back(domList[i]);
        }
        return assign;
    }

    // Sample page NUMA residency of a large buffer using raw Linux SYS_move_pages (zero libnuma dependency)
    bool sampleBufferNumaPages(const void* ptr, size_t nBytes, std::vector<int>& outCounts) const noexcept {
        outCounts.assign(numNumaNodes, 0);
#if defined(__linux__) && defined(SYS_move_pages)
        if (!ptr || nBytes < 65536 || numNumaNodes <= 1) return false;
        long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0) ps = 4096;
        const uintptr_t pageMask = ~((uintptr_t)ps - 1u);
        constexpr int kSamples = 128;
        void* pages[kSamples];
        int status[kSamples];
        const auto base = reinterpret_cast<uintptr_t>(ptr);
        for (int i = 0; i < kSamples; ++i) {
            size_t off = (size_t)(((double)i + 0.5) / (double)kSamples * (double)nBytes);
            if (off >= nBytes) off = nBytes - 1;
            pages[i] = reinterpret_cast<void*>((base + off) & pageMask);
            status[i] = -1;
        }
        long rc = syscall(SYS_move_pages, 0, (unsigned long)kSamples, pages,
                          static_cast<const int*>(nullptr), status, 0);
        if (rc != 0) return false;
        int valid = 0;
        for (int i = 0; i < kSamples; ++i) {
            int rawNid = status[i];
            if (rawNid < 0) continue;
            for (int ni = 0; ni < numNumaNodes; ++ni) {
                if (numaIds[ni] == rawNid) {
                    outCounts[ni]++;
                    valid++;
                    break;
                }
            }
        }
        return valid >= 16;
#else
        (void)ptr;
        (void)nBytes;
        return false;
#endif
    }

    // Batch-query physical NUMA node indices for arbitrary addresses (for NUMA Owner-Computes scheduling)
    bool queryAddressesNumaNodes(const std::vector<const void*>& addrs,
                                 std::vector<int>& outNumaIdx) const noexcept {
        outNumaIdx.assign(addrs.size(), -1);
#if defined(__linux__) && defined(SYS_move_pages)
        if (addrs.empty() || numNumaNodes <= 1) return false;
        long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0) ps = 4096;
        const uintptr_t pageMask = ~((uintptr_t)ps - 1u);
        constexpr size_t kBatch = 256;
        void* pages[kBatch];
        int status[kBatch];
        size_t valid = 0;
        for (size_t off = 0; off < addrs.size(); off += kBatch) {
            const size_t cnt = std::min(kBatch, addrs.size() - off);
            for (size_t i = 0; i < cnt; ++i) {
                const auto base = reinterpret_cast<uintptr_t>(addrs[off + i]);
                pages[i] = reinterpret_cast<void*>(base & pageMask);
                status[i] = -1;
            }
            long rc = syscall(SYS_move_pages, 0, (unsigned long)cnt, pages,
                              static_cast<const int*>(nullptr), status, 0);
            if (rc != 0) return false;
            for (size_t i = 0; i < cnt; ++i) {
                const int rawNid = status[i];
                if (rawNid < 0) continue;
                for (int ni = 0; ni < numNumaNodes; ++ni) {
                    if (numaIds[ni] == rawNid) {
                        outNumaIdx[off + i] = ni;
                        valid++;
                        break;
                    }
                }
            }
        }
        return valid > 0;
#else
        (void)addrs;
        return false;
#endif
    }

    int domainToNumaIdx(int dom) const noexcept {
        if (dom < 0) return -1;
        if (dom < nL3Domains) {
            return (dom < (int)domainNumaIdx.size()) ? domainNumaIdx[dom] : 0;
        }
        const int ni = dom - nL3Domains;
        return (ni >= 0 && ni < numNumaNodes) ? ni : -1;
    }

    // Phase-adaptive elastic thread budget for Top Tree (single-RHS):
    // Uses a Roofline L3-domain invariant on BOTH 1-NUMA and multi-NUMA:
    //   - Tiny top trees (topWork < 64K doubles, e.g. boyd1/boyd2): return full T directly so
    //     HybridGate never parks excess threads for a sub-20us top tree.
    //   - Bandwidth-bound fat TopTrees (avgWorkPerLevel >= bwThreshold ~2 MB) or 1-NUMA heavy bigNode
    //     chains (nBigLevels >= 16, e.g. mouse_gene, cond-mat-2005): preserve full T up to hwCap.
    //   - Multi-NUMA latency-bound thin bigNode chains (avgWorkPerLevel < bwThreshold && nBigLevels >= 16,
    //     e.g. cond-mat-2005 on 2-NUMA Xeon / 4-NUMA ARM64): cap to 1 NUMA socket (perNuma) to eliminate
    //     cross-socket UPI/interconnect barrier storms while preserving bigNode GEMV throughput.
    //   - Purely thin smallNode top trees (nBigLevels < 16, e.g. Spielman/ca2010/ecology1/darcy003/mario002):
    //     collapse to 1 L3 domain (ccdCores on 1-NUMA, min(8, perNuma) on multi-NUMA).
    int recommendedTopThreads(int T, int64_t topWork, int nTopLevels, int nBigLevels) const noexcept {
        if (T <= 1) return 1;
        const int ov = EnvTopThreadsOverride();
        if (ov > 0) return std::clamp(ov, 1, T);

        if (topWork < 65536LL) {
            return T;
        }

        const int64_t avgWorkPerLevel = topWork / (int64_t)std::max(1, nTopLevels);
        const int64_t l3Doubles = (int64_t)(l3DomainBytes / sizeof(double));
        const int64_t bwThreshold = std::clamp<int64_t>(l3Doubles / 16, 200000LL, 327680LL);

        if (numNumaNodes <= 1) {
            const int halfCores = std::max(8, totalPhysCores / 2);
            if (T <= halfCores) return T;
            if (avgWorkPerLevel >= bwThreshold || nBigLevels >= 16) {
                return std::min(T, totalPhysCores);
            }
            const int ccdCores = (!domainPhysCount.empty() && domainPhysCount[0] > 0)
                                     ? std::clamp(domainPhysCount[0], 8, halfCores)
                                     : 8;
            return std::min(T, ccdCores);
        }

        const int perNuma = std::min(16, std::max(8, totalPhysCores / (2 * numNumaNodes)));
        const int hwCap = perNuma * numNumaNodes;
        if (avgWorkPerLevel >= bwThreshold) {
            return std::clamp(T, 1, hwCap);
        }
        const int thinCap = (nBigLevels >= 16) ? perNuma : std::min(8, perNuma);
        return std::min(T, thinCap);
    }

    // Build per-thread domain assignment; -1 indicates unconstrained (restore baseAllowedMask).
    // Indices [0 .. nL3Domains-1] select an L3 domain; [nL3Domains + ni] selects whole NUMA node ni.
    std::vector<int> buildAdaptiveDomainAssignment(int T, const void* factorValues = nullptr,
                                                   size_t factorBytes = 0,
                                                   bool localizeLatencyBound = false) const {
        if (T <= 0) return {};
        const AffinityPolicy pol = GetAffinityPolicy();
        if (pol == AffinityPolicy::Off || (nL3Domains <= 1 && numNumaNodes <= 1)) {
            return std::vector<int>(T, -1);
        }

        const int anchorNi = callerNumaIdx();

        if (pol == AffinityPolicy::Local) {
            return std::vector<int>(T, nL3Domains + anchorNi);
        }

        // Helper: contiguous socket-ordered assignment across a NUMA subset
        auto buildNumaContiguous = [&](const std::vector<int>& numaList,
                                       const std::vector<double>& weights) -> std::vector<int> {
            std::vector<int> doms;
            std::vector<int> caps;
            doms.reserve(numaList.size());
            caps.reserve(numaList.size());
            for (int ni : numaList) {
                doms.push_back(nL3Domains + ni);
                caps.push_back(std::max(1, numaPhysCount[ni]));
            }
            return assignContiguousWeighted(T, doms, weights, caps);
        };

        auto buildPageWeightedNuma = [&]() -> std::vector<int> {
            std::vector<int> order = orderedNumaIndices(anchorNi);
            std::vector<int> pageCounts;
            std::vector<double> weights(order.size(), 1.0);
            if (sampleBufferNumaPages(factorValues, factorBytes, pageCounts)) {
                int totalPages = 0;
                for (int c : pageCounts) totalPages += c;
                if (totalPages > 0) {
                    for (size_t i = 0; i < order.size(); ++i) {
                        double frac = (double)pageCounts[order[i]] / (double)totalPages;
                        // Blend 85% measured page distribution + 15% uniform floor for active controllers
                        weights[i] = (frac >= 0.05) ? (0.85 * frac + 0.15 / (double)order.size()) : 0.02;
                    }
                }
            }
            return buildNumaContiguous(order, weights);
        };

        if (pol == AffinityPolicy::Numa && numNumaNodes > 1) {
            return buildPageWeightedNuma();
        }

        if (pol == AffinityPolicy::Auto) {
            // Respect external taskset / Slurm CPU binding if already constrained to <= T logical CPUs
            if (totalAllowed <= T) {
                return std::vector<int>(T, -1);
            }
            if (numNumaNodes > 1) {
                // Hierarchical multi-NUMA (e.g. 2-socket x 2-die 4-NUMA ARM64 where intra-socket dist=12,
                // cross-socket dist=35..40): deterministic socket/page-aware contiguous placement eliminates
                // cross-socket OS migration jitter and 8-thread remote-barrier overhead.
                // Uniform 2-NUMA (e.g. 2-socket Intel Xeon, dist=20): leave large bandwidth-bound factors
                // unconstrained for full dual-socket DRAM bandwidth, but pin small barrier-bound factors
                // (e.g. cond-mat-2005: <256 MB, >=32 thin top levels) onto caller's local socket to prevent
                // cross-UPI barrier storms when all T threads fit inside one socket.
                if (numNumaNodes >= 4 && maxNumaDist >= 25) {
                    std::vector<int> localSocketNodes;
                    int localSocketCores = 0;
                    for (int ni : orderedNumaIndices(anchorNi)) {
                        if (numaDistance(anchorNi, ni) <= 16) {
                            localSocketNodes.push_back(ni);
                            localSocketCores += numaPhysCount[ni];
                        }
                    }
                    const bool smallFactor = (factorBytes > 0 && factorBytes < 256ULL * 1024ULL * 1024ULL);
                    if (!localSocketNodes.empty() && T <= localSocketCores && (T <= 8 || smallFactor)) {
                        std::vector<double> eq(localSocketNodes.size(), 1.0);
                        return buildNumaContiguous(localSocketNodes, eq);
                    }
                    return buildPageWeightedNuma();
                }
                if (localizeLatencyBound && anchorNi >= 0 && anchorNi < (int)numaPhysCount.size() &&
                    T <= numaPhysCount[anchorNi]) {
                    return std::vector<int>(T, nL3Domains + anchorNi);
                }
                return std::vector<int>(T, -1);
            }
            // Single-NUMA UMA:
            // Spread contiguously across L3 domains on partial-chip runs (T < totalPhysCores, e.g. T=8/16
            // on 32C multi-CCD EPYC) to saturate all CCD memory channels. At full-chip (T >= totalPhysCores),
            // leave OS unconstrained (-1) because caller thread tid==0 is not migrated by PersistentSpinPool;
            // pinning workers 1..T-1 into exact per-CCD capacities while tid==0 lands on an arbitrary CCD
            // causes 9-on-8 SMT stacking and first-call migration storms.
            if (T >= totalPhysCores) {
                return std::vector<int>(T, -1);
            }
        }

        // Contiguous L3/NUMA spread (AffinityPolicy::On or UMA partial-chip Auto)
        if (numNumaNodes > 1) {
            std::vector<int> order = orderedNumaIndices(anchorNi);
            std::vector<double> eq(order.size(), 1.0);
            return buildNumaContiguous(order, eq);
        }
        std::vector<int> allDoms(nL3Domains);
        std::vector<double> w(nL3Domains, 1.0);
        std::vector<int> caps(nL3Domains, 1);
        for (int d = 0; d < nL3Domains; ++d) {
            allDoms[d] = d;
            caps[d] = std::max(1, domainPhysCount[d]);
            w[d] = (double)caps[d];
        }
        return assignContiguousWeighted(T, allDoms, w, caps);
    }

    std::vector<int> buildDomainAssignment(int T) const {
        return buildAdaptiveDomainAssignment(T, nullptr, 0);
    }

    // Adaptive per-thread topPriv capacity (doubles) scaled to active L3 cache budget
    size_t adaptiveTopBufCap(int T) const noexcept {
        size_t totalL3 = l3DomainBytes * (size_t)std::max(1, nL3Domains);
        size_t perThreadBytes = totalL3 / (size_t)std::max(1, 2 * T);
        size_t doubles = perThreadBytes / sizeof(double);
        return std::clamp<size_t>(doubles, 65536ULL, 524288ULL);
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
                if (++spins < kBarrierSpinLimit) {
                    CpuSpinPause();
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }
};

// Hybrid Spin-Then-Park Gate for Asymmetric Thread Budgets (T_top < T):
// Active tid < Ttop threads synchronize cleanly and open the gate; excess tid >= Ttop threads
// spin briefly for sub-50us top trees then truly sleep on a condition_variable (0% CPU, full turbo boost).
struct alignas(64) HybridGate {
    std::atomic<int> arrived{0};
    std::atomic<int> gen{0};
    std::atomic<int> waiters{0};
    std::mutex mtx;
    std::condition_variable cv;

    int snapshotGen() const noexcept {
        return gen.load(std::memory_order_relaxed);
    }

    void resetArrived() noexcept {
        arrived.store(0, std::memory_order_relaxed);
    }

    inline void arriveAndOpen(int activeCount, int& localGen) noexcept {
        const int nextGen = localGen + 1;
        localGen = nextGen;
        if (activeCount <= 1 || arrived.fetch_add(1, std::memory_order_acq_rel) == activeCount - 1) {
            arrived.store(0, std::memory_order_relaxed);
            gen.store(nextGen, std::memory_order_seq_cst);
            if (waiters.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mtx);
                cv.notify_all();
            }
        } else {
            int spins = 0;
            while (gen.load(std::memory_order_acquire) != nextGen) {
                if (++spins < kBarrierSpinLimit) {
                    CpuSpinPause();
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }

    inline void waitParked(int& localGen) noexcept {
        const int nextGen = localGen + 1;
        localGen = nextGen;
        for (int s = 0; s < 16384; ++s) {
            if (gen.load(std::memory_order_acquire) == nextGen) return;
            CpuSpinPause();
        }
        waiters.fetch_add(1, std::memory_order_seq_cst);
        if (gen.load(std::memory_order_seq_cst) != nextGen) {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&]() { return gen.load(std::memory_order_acquire) == nextGen; });
        }
        waiters.fetch_sub(1, std::memory_order_relaxed);
    }
};

// Cache-line-isolated work-stealing deque (LIFO local pop for cache locality, FIFO steal for largest subtrees)
struct alignas(64) WorkDeque {
    std::atomic<int> approxSize{0};
    std::atomic<int> lockFlag{0};
    std::vector<int32_t> buf;
    size_t head = 0;

    inline void acquireLock() noexcept {
        while (lockFlag.exchange(1, std::memory_order_acquire) != 0) {
            while (lockFlag.load(std::memory_order_relaxed) != 0) {
                CpuSpinPause();
            }
        }
    }
    inline void releaseLock() noexcept {
        lockFlag.store(0, std::memory_order_release);
    }
    void clear() {
        buf.clear();
        head = 0;
        approxSize.store(0, std::memory_order_relaxed);
        lockFlag.store(0, std::memory_order_relaxed);
    }
    inline void pushBack(int32_t v) {
        acquireLock();
        if (head > 0 && head == buf.size()) {
            buf.clear();
            head = 0;
        }
        buf.push_back(v);
        approxSize.store((int)(buf.size() - head), std::memory_order_relaxed);
        releaseLock();
    }
    inline bool popBack(int32_t& out) noexcept {
        if (approxSize.load(std::memory_order_relaxed) <= 0) return false;
        acquireLock();
        if (head >= buf.size()) {
            approxSize.store(0, std::memory_order_relaxed);
            releaseLock();
            return false;
        }
        out = buf.back();
        buf.pop_back();
        approxSize.store((int)(buf.size() - head), std::memory_order_relaxed);
        releaseLock();
        return true;
    }
    inline bool tryStealFront(int32_t& out) noexcept {
        if (approxSize.load(std::memory_order_relaxed) <= 0) return false;
        if (lockFlag.exchange(1, std::memory_order_acquire) != 0) return false;
        if (head >= buf.size()) {
            approxSize.store(0, std::memory_order_relaxed);
            releaseLock();
            return false;
        }
        out = buf[head++];
        approxSize.store((int)(buf.size() - head), std::memory_order_relaxed);
        releaseLock();
        return true;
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
                for (int spin = 0; spin < kPoolIdleSpinLimit; ++spin) {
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
                if (++spins < kBarrierSpinLimit) {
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
