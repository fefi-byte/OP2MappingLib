// Inference engine of the learned map generator; see net.hpp.
#include "net.hpp"
#include "timing.hpp"
#ifdef OM_GPU
#include "gpu.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86_FP))) || defined(OM_FORCE_SSE)
#include <emmintrin.h>
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>   // the int8 products (SSE2, AVX2, AVX-512 BW; chosen at run time)
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace om::nn {

// ---------------------------------------------------------------------------
// Large buffers

namespace {
constexpr size_t kBigBytes = size_t(1) << 20;

/// Freed large blocks kept for reuse, by size class, up to a total set per
/// run (bigKeep): a fresh block from the system costs a page fault on every
/// page at first use. On Windows the C runtime hands blocks this large
/// straight to VirtualAlloc and back to the system when freed, so every layer
/// of a network on a large map faulted in (and zeroed) tens of megabytes
/// again; such faults hardly get faster with more threads. The C library's
/// heaps on Linux would keep everything instead. The limit does not depend on
/// the thread count.
struct Keep {
    std::mutex m;
    std::map<size_t, std::vector<void*>> free;
    size_t bytes = 0, limit = size_t(16) << 20;
};
Keep& keep() {
    static Keep* k = new Keep;   // never destroyed: blocks may be freed during exit
    return *k;
}
/// Size class: rounded up to an eighth of the highest power of two below it.
size_t sizeClass(size_t bytes) {
    size_t top = 1;
    while (top <= bytes / 2) top *= 2;
    const size_t step = std::max<size_t>(4096, top / 8);
    return (bytes + step - 1) / step * step;
}
void* sysAlloc(size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#else
    return std::malloc(bytes);
#endif
}
void sysFree(void* p, size_t bytes) noexcept {
#if defined(__linux__)
    munmap(p, bytes);
#else
    (void)bytes;
    std::free(p);
#endif
}
}  // namespace

void* bigAlloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    if (bytes >= kBigBytes) {
        const size_t cls = sizeClass(bytes);
        {
            Keep& k = keep();
            std::lock_guard<std::mutex> lock(k.m);
            auto it = k.free.find(cls);
            if (it != k.free.end() && !it->second.empty()) {
                void* p = it->second.back();
                it->second.pop_back();
                k.bytes -= cls;
                return p;
            }
        }
        void* p = sysAlloc(cls);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void* p = std::malloc(bytes);
    if (!p) throw std::bad_alloc();
    return p;
}

void bigFree(void* p, size_t bytes) noexcept {
    if (!p) return;
    if (bytes >= kBigBytes) {
        const size_t cls = sizeClass(bytes);
        {
            Keep& k = keep();
            std::lock_guard<std::mutex> lock(k.m);
            if (k.bytes + cls <= k.limit) {
                try {
                    k.free[cls].push_back(p);
                    k.bytes += cls;
                    return;
                } catch (...) {
                }
            }
        }
        sysFree(p, cls);
        return;
    }
    std::free(p);
}

void bigKeep(size_t bytes) noexcept {
    Keep& k = keep();
    std::lock_guard<std::mutex> lock(k.m);
    k.limit = std::max(k.limit, bytes);
}

void bigRelease() noexcept {
    Keep& k = keep();
    std::lock_guard<std::mutex> lock(k.m);
    for (auto& [cls, list] : k.free)
        for (void* p : list) sysFree(p, cls);
    k.free.clear();
    k.bytes = 0;
    k.limit = size_t(16) << 20;
}

// ---------------------------------------------------------------------------
// Deterministic math

namespace {
/// detExp for x in [-708, 709] without library calls: floor by truncation
/// (|t| < 1100) and 2^k built from its bits (k >= -1021, so 2^k is a normal
/// number and p * 2^k one exact product, as std::ldexp gives it). The same
/// float steps as before, so the same bits; std::floor and std::ldexp were
/// calls into the C runtime (slow on Windows). Branch-free, so a loop over
/// it vectorises.
inline double expCore(double x) {
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
    const double t = x * 1.44269504088896338700 + 0.5;
    const int ti = static_cast<int>(t);                          // truncation
    const int ki = ti - (static_cast<double>(ti) > t ? 1 : 0);   // floor(t)
    const double k = static_cast<double>(ki);
    const double r = (x - k * ln2hi) - k * ln2lo;   // |r| <= 0.35
    // Taylor series up to r^13 / 13!: the rest is below 1e-17 for |r| <= 0.35.
    double p = 1.0 / 6227020800.0;
    static const double c[13] = {1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0,
                                 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0};
    for (double ci : c) p = p * r + ci;
    const uint64_t bits = static_cast<uint64_t>(static_cast<int64_t>(ki) + 1023) << 52;
    double scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return p * scale;
}
}  // namespace

double detExp(double x) {
    if (x >= -708.0 && x <= 709.0) return expCore(x);
    if (x < -745.0) return 0.0;
    if (x > 709.0) return HUGE_VAL;
    // -745 <= x < -708 (and NaN): the result may be subnormal; ldexp rounds it once.
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
    const double k = std::floor(x * 1.44269504088896338700 + 0.5);
    const double r = (x - k * ln2hi) - k * ln2lo;
    double p = 1.0 / 6227020800.0;
    static const double c[13] = {1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0,
                                 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0};
    for (double ci : c) p = p * r + ci;
    return std::ldexp(p, static_cast<int>(k));
}

double detLog(double x) {
    if (!(x > 0)) return -HUGE_VAL;
    int e = 0;
    double m;   // x = m * 2^e, m in [0.5, 1); as std::frexp, which is a call into the C runtime
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const int be = static_cast<int>(bits >> 52 & 0x7ff);
    if (be != 0 && be != 0x7ff) {   // normal number: exponent and mantissa from the bits, exact
        e = be - 1022;
        bits = (bits & ~(uint64_t(0x7ff) << 52)) | (uint64_t(1022) << 52);
        std::memcpy(&m, &bits, sizeof m);
    } else {
        m = std::frexp(x, &e);
    }
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        --e;
    }
    // log(m) = 2 atanh(f), f = (m - 1) / (m + 1), |f| <= 0.172
    const double f = (m - 1.0) / (m + 1.0), s = f * f;
    double p = 0.0;
    for (int n = 23; n >= 1; n -= 2) p = p * s + 1.0 / n;
    return e * 0.69314718055994530942 + 2.0 * f * p;
}

float detErf(float xf) {
    // Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7.
    const double x = xf, ax = std::fabs(x);
    const double t = 1.0 / (1.0 + 0.3275911 * ax);
    const double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t *
                               detExp(-ax * ax);
    return static_cast<float>(x < 0 ? -y : y);
}

// ---------------------------------------------------------------------------
// Pool

Pool::Pool(int threads) {
    for (int i = 1; i < std::max(1, threads); ++i) workers_.emplace_back([this, i] { work(i); });
}

Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    start_.notify_all();
    for (auto& t : workers_) t.join();
}

namespace {
inline void cpuRelax() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86_FP))
    _mm_pause();
#endif
}
}  // namespace

bool Pool::claim(uint32_t round, int n, int& item) {
    uint64_t t = ticket_.load(std::memory_order_acquire);
    for (;;) {
        if (uint32_t(t >> 32) != round || uint32_t(t) >= uint32_t(n)) return false;
        if (ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            item = int(uint32_t(t));
            return true;
        }
    }
}

void Pool::work(int) {
    uint32_t seen = 0;
    for (;;) {
        // Wait for a new round: spin a little (jobs come in quick succession
        // while a network runs), then sleep.
        uint32_t round = uint32_t(ticket_.load(std::memory_order_acquire) >> 32);
        for (int spin = 0; round == seen && spin < 20000 && !stop_.load(std::memory_order_relaxed); ++spin) {
            cpuRelax();
            round = uint32_t(ticket_.load(std::memory_order_acquire) >> 32);
        }
        if (round == seen) {
            std::unique_lock<std::mutex> lk(m_);
            sleepers_.fetch_add(1);
            start_.wait(lk, [&] { return stop_.load() || uint32_t(ticket_.load() >> 32) != seen; });
            sleepers_.fetch_sub(1);
            if (stop_) return;
            round = uint32_t(ticket_.load() >> 32);
        }
        if (stop_) return;
        seen = round;
        // job_ and n_ were written before the round was published.
        const std::function<void(int)>* job = job_.load(std::memory_order_acquire);
        const int n = n_.load(std::memory_order_acquire);
        int i;
        while (claim(round, n, i)) {
            (*job)(i);
            finished_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
}

void Pool::run(int n, const std::function<void(int)>& f) {
    if (n <= 0) return;
    if (workers_.empty() || n == 1 || serial_) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    // Only this thread starts rounds, and only after the last one has finished.
    // First close the last round for good (no item left for any n): a worker
    // still holding its round number may read the new job_ and n_ below, and
    // must then fail to claim. The release stores make the close visible to
    // whoever sees the new job_ or n_.
    const uint32_t last = uint32_t(ticket_.load() >> 32), round = last + 1;
    ticket_.store(uint64_t(last) << 32 | 0xffffffffu);
    job_.store(&f, std::memory_order_release);
    n_.store(n, std::memory_order_release);
    finished_.store(0, std::memory_order_relaxed);
    ticket_.store(uint64_t(round) << 32);   // publishes job_, n_ and the reset count
    if (sleepers_.load() > 0) {
        { std::lock_guard<std::mutex> lk(m_); }
        start_.notify_all();
    }
    int i;
    while (claim(round, n, i)) {
        f(i);
        finished_.fetch_add(1, std::memory_order_acq_rel);
    }
    while (finished_.load(std::memory_order_acquire) < n) cpuRelax();
}

// ---------------------------------------------------------------------------
// Weights

namespace {

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    void need(size_t n) const {
        if (static_cast<size_t>(end - p) < n) throw std::runtime_error("network file is truncated");
    }
    uint32_t u32() {
        need(4);
        const uint32_t v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        p += 4;
        return v;
    }
    uint16_t u16() {
        need(2);
        const uint16_t v = static_cast<uint16_t>(p[0] | p[1] << 8);
        p += 2;
        return v;
    }
    uint8_t u8() {
        need(1);
        return *p++;
    }
};

float halfToFloat(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal: normalise
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                --exp;
            }
            bits = sign | exp << 23 | (man & 0x3ff) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | man << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | man << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

Weights Weights::parse(const uint8_t* data, size_t len) {
    if (!data || len < 12 || std::memcmp(data, "OMNN", 4) != 0) throw std::runtime_error("not a network file (OMNN)");
    Reader r{data + 4, data + len};
    if (r.u32() != 1) throw std::runtime_error("unsupported network file version");
    const uint32_t count = r.u32();
    Weights out;
    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t nl = r.u16();
        r.need(nl);
        std::string name(reinterpret_cast<const char*>(r.p), nl);
        r.p += nl;
        const uint8_t type = r.u8(), rank = r.u8();
        T t;
        size_t n = 1;
        for (int d = 0; d < rank; ++d) {
            t.shape.push_back(static_cast<int>(r.u32()));
            n *= static_cast<size_t>(t.shape.back());
        }
        switch (type) {
        case 0:
            r.need(n * 4);
            t.f.resize(n);
            for (size_t k = 0; k < n; ++k) {
                const uint32_t bits = r.u32();
                std::memcpy(&t.f[k], &bits, 4);
            }
            break;
        case 1:
            r.need(n * 2);
            t.f.resize(n);
            for (size_t k = 0; k < n; ++k) t.f[k] = halfToFloat(r.u16());
            break;
        case 2:
            r.need(n);
            t.b.assign(r.p, r.p + n);
            r.p += n;
            break;
        case 3:
            r.need(n * 2);
            t.s.resize(n);
            for (size_t k = 0; k < n; ++k) t.s[k] = r.u16();
            break;
        default:
            throw std::runtime_error("network file: unknown tensor type in " + name);
        }
        out.t_[name] = std::move(t);
    }
    return out;
}

const Weights::T& Weights::get(const std::string& name) const {
    auto it = t_.find(name);
    if (it == t_.end()) throw std::runtime_error("network file lacks tensor " + name);
    return it->second;
}

const float* Weights::f(const std::string& name, size_t count) const {
    const T& t = get(name);
    if (t.f.size() != count) throw std::runtime_error("network file: tensor " + name + " has the wrong size");
    return t.f.data();
}
const std::vector<uint8_t>& Weights::u8(const std::string& name) const { return get(name).b; }
const std::vector<uint16_t>& Weights::u16(const std::string& name) const { return get(name).s; }
std::vector<int> Weights::shape(const std::string& name) const { return get(name).shape; }

// ---------------------------------------------------------------------------
// Layers

namespace {

// Hot loops get an AVX2 variant where the toolchain can pick one at run time.
// No FMA: a fused multiply-add rounds differently, and every platform must
// give the same bits (the build also disables contraction).
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && defined(__linux__) && !defined(__clang__)
#define OM_HOT __attribute__((target_clones("avx2", "default")))
#else
#define OM_HOT
#endif

// Clang (also clang-cl for Windows, where target_clones is not available):
// each hot function is built twice, with and without AVX2, and haveAvx2()
// picks one on the first call. OM_NO_AVX2=1 forces the plain variant.
#if defined(__clang__) && (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    !defined(OM_NO_DISPATCH)
#define OM_DISPATCH 1
bool haveAvx2() {
    static const bool v = [] {
        if (const char* e = std::getenv("OM_NO_AVX2"); e && *e && *e != '0') return false;
        unsigned r[4];
        auto cpuid = [&r](unsigned leaf) {
#if defined(_MSC_VER)
            int q[4];
            __cpuidex(q, int(leaf), 0);
            for (int i = 0; i < 4; ++i) r[i] = unsigned(q[i]);
#else
            __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0);
        if (r[0] < 7) return false;
        cpuid(1);
        if (!(r[2] & (1u << 27)) || !(r[2] & (1u << 28))) return false;   // OSXSAVE, AVX
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        (void)hi;
        if ((lo & 6u) != 6u) return false;   // the system saves xmm and ymm
        cpuid(7);
        return (r[1] & (1u << 5)) != 0;   // AVX2
    }();
    return v;
}
#define OM_INL inline __attribute__((always_inline))
/// OM_HOT_FN(ret, name, (params), (args)) { body }: name() calls the AVX2 or
/// the plain copy of body.
#define OM_HOT_FN(ret, name, params, args)                                                          \
    OM_INL ret name##Body params;                                                                    \
    __attribute__((target("avx2"), noinline)) ret name##Avx2 params { return name##Body args; }     \
    __attribute__((noinline)) ret name##Base params { return name##Body args; }                      \
    ret name params { return haveAvx2() ? name##Avx2 args : name##Base args; }                       \
    OM_INL ret name##Body params
#else
#define OM_HOT_FN(ret, name, params, args) OM_HOT ret name params
#endif

constexpr int kCoTask = 48;    // output channels per task (a multiple of kG)
constexpr int kPTask = 512;    // pixels per task

// 8-float vectors: GCC/Clang vector types, SSE2 intrinsics for MSVC on x86.
// Without either the scalar loops run; every path does the same operations
// per value in the same order (and no fused multiply-add), so all give the
// same bits.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(OM_NO_VEC) && !defined(OM_FORCE_SSE)
#define OM_VEC 1
#pragma GCC diagnostic ignored "-Wpsabi"   // 32-byte vectors without AVX: internal functions only
typedef float v8 __attribute__((vector_size(32)));
typedef int32_t vi8 __attribute__((vector_size(32)));
inline v8 load8(const float* p) {
    v8 v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline void store8(float* p, v8 v) { std::memcpy(p, &v, sizeof v); }
inline v8 splat(float f) { return v8{f, f, f, f, f, f, f, f}; }
inline v8 vabs(v8 x) { return x < 0 ? -x : x; }
inline v8 vsignOf(v8 x, v8 y) { return x < 0 ? -y : y; }      // -y where x < 0
inline v8 vatLeast(v8 z, float lo) { return z < splat(lo) ? splat(lo) : z; }
inline vi8 vtrunc(v8 x) { return __builtin_convertvector(x, vi8); }
inline v8 vfloat(vi8 n) { return __builtin_convertvector(n, v8); }
inline v8 vpow2(vi8 n) {   // 2^n for n in the normal range
    const vi8 bits = (n + 127) << 23;
    v8 v;
    std::memcpy(&v, &bits, sizeof v);
    return v;
}
#elif ((defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86_FP))) || defined(OM_FORCE_SSE)) && !defined(OM_NO_VEC)
#define OM_VEC 1
struct v8 { __m128 a, b; };
struct vi8 { __m128i a, b; };
inline v8 operator+(v8 x, v8 y) { return {_mm_add_ps(x.a, y.a), _mm_add_ps(x.b, y.b)}; }
inline v8 operator-(v8 x, v8 y) { return {_mm_sub_ps(x.a, y.a), _mm_sub_ps(x.b, y.b)}; }
inline v8 operator*(v8 x, v8 y) { return {_mm_mul_ps(x.a, y.a), _mm_mul_ps(x.b, y.b)}; }
inline v8 operator/(v8 x, v8 y) { return {_mm_div_ps(x.a, y.a), _mm_div_ps(x.b, y.b)}; }
inline v8 operator-(v8 x) { return {_mm_xor_ps(x.a, _mm_set1_ps(-0.f)), _mm_xor_ps(x.b, _mm_set1_ps(-0.f))}; }
inline v8& operator+=(v8& x, v8 y) { return x = x + y; }
inline v8 load8(const float* p) { return {_mm_loadu_ps(p), _mm_loadu_ps(p + 4)}; }
inline void store8(float* p, v8 v) {
    _mm_storeu_ps(p, v.a);
    _mm_storeu_ps(p + 4, v.b);
}
inline v8 splat(float f) { return {_mm_set1_ps(f), _mm_set1_ps(f)}; }
inline __m128 sel(__m128 m, __m128 yes, __m128 no) { return _mm_or_ps(_mm_and_ps(m, yes), _mm_andnot_ps(m, no)); }
inline v8 vsignOf(v8 x, v8 y) {
    const v8 n = -y;
    const __m128 z = _mm_setzero_ps();
    return {sel(_mm_cmplt_ps(x.a, z), n.a, y.a), sel(_mm_cmplt_ps(x.b, z), n.b, y.b)};
}
inline v8 vabs(v8 x) { return vsignOf(x, x); }
inline v8 vatLeast(v8 z, float lo) {
    const __m128 l = _mm_set1_ps(lo);
    return {sel(_mm_cmplt_ps(z.a, l), l, z.a), sel(_mm_cmplt_ps(z.b, l), l, z.b)};
}
inline vi8 vtrunc(v8 x) { return {_mm_cvttps_epi32(x.a), _mm_cvttps_epi32(x.b)}; }
inline v8 vfloat(vi8 n) { return {_mm_cvtepi32_ps(n.a), _mm_cvtepi32_ps(n.b)}; }
inline v8 vpow2(vi8 n) {
    const __m128i k = _mm_set1_epi32(127);
    return {_mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(n.a, k), 23)),
            _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(n.b, k), 23))};
}
#endif

constexpr int kG = 6;   // gemm register block: 6 output channels x 16 pixels (12 accumulators)

#if defined(__GNUC__) || defined(__clang__)
#define OM_INLINE inline __attribute__((always_inline))
#else
#define OM_INLINE __forceinline
#endif

#ifdef OM_VEC
/// R output rows x 16 pixels from ps: out[r][p] = b[r] + sum_j w(j, r) * rows[j][p],
/// w(j, r) = wt[j * js + r]. The sum runs over j in order.
template <int R>
OM_INLINE void gemmTile(int jn, const float* wt, int js, const float* b, const float* const* rows, int ps, float* out,
                        size_t P) {
    v8 a[R][2];
    for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = splat(b ? b[r] : 0.f);
    for (int j = 0; j < jn; ++j) {
        const v8 x0 = load8(rows[j] + ps), x1 = load8(rows[j] + ps + 8);
        const float* wj = wt + size_t(j) * js;
        for (int r = 0; r < R; ++r) {
            const v8 wv = splat(wj[r]);
            a[r][0] += wv * x0;
            a[r][1] += wv * x1;
        }
    }
    for (int r = 0; r < R; ++r) {
        store8(out + size_t(r) * P + ps, a[r][0]);
        store8(out + size_t(r) * P + ps + 8, a[r][1]);
    }
}
#endif

#if defined(OM_VEC) && !defined(OM_FORCE_SSE) && defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define OM_AVX512 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
typedef float v16 __attribute__((vector_size(64)));

/// As gemmTile, 32 pixels with 16-float vectors (AVX-512): the same operations per value.
template <int R>
__attribute__((target("avx512f,avx512vl"), always_inline)) inline void gemmTile32(int jn, const float* wt, int js,
                                                                                const float* b, const float* const* rows,
                                                                                int ps, float* out, size_t P) {
    v16 a[R][2];
    for (int r = 0; r < R; ++r) {
        const float bv = b ? b[r] : 0.f;
        a[r][0] = a[r][1] = v16{bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv, bv};
    }
    for (int j = 0; j < jn; ++j) {
        v16 x0, x1;
        std::memcpy(&x0, rows[j] + ps, sizeof x0);
        std::memcpy(&x1, rows[j] + ps + 16, sizeof x1);
        const float* wj = wt + size_t(j) * js;
        for (int r = 0; r < R; ++r) {
            const float f = wj[r];
            const v16 wv = v16{f, f, f, f, f, f, f, f, f, f, f, f, f, f, f, f};
            a[r][0] += wv * x0;
            a[r][1] += wv * x1;
        }
    }
    for (int r = 0; r < R; ++r) {
        std::memcpy(out + size_t(r) * P + ps, &a[r][0], sizeof(v16));
        std::memcpy(out + size_t(r) * P + ps + 16, &a[r][1], sizeof(v16));
    }
}

/// gemmBlock's 32-pixel strips on AVX-512; returns where the strips end.
__attribute__((target("avx512f,avx512vl"))) int gemmStrips512(int co0, int co1, int p0, int p1, int jn, const float* W,
                                                              const float* Wp, const float* b, const float* const* rows,
                                                              int P, float* out) {
    const int coFull = co0 + (co1 - co0) / kG * kG;
    int ps = p0;
    for (; ps + 32 <= p1; ps += 32) {
        for (int cs = co0; cs < coFull; cs += kG)
            gemmTile32<kG>(jn, Wp + size_t(cs / kG) * jn * kG, kG, b ? b + cs : nullptr, rows, ps, out + size_t(cs) * P,
                           size_t(P));
        for (int co = coFull; co < co1; ++co)
            gemmTile32<1>(jn, W + size_t(co) * jn, 1, b ? b + co : nullptr, rows, ps, out + size_t(co) * P, size_t(P));
    }
    return ps;
}
#pragma GCC diagnostic pop

bool haveAvx512() {
    static const bool v = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
                          !std::getenv("OM_NO_AVX512");
    return v;
}
#endif

/// Register blocks of gemm: rows [co0, co1) x pixels [p0, p1); co0 is a
/// multiple of kG. Wp holds the weights of each block of kG rows interleaved:
/// Wp[(blk * jn + j) * kG + r]; rows past the last full block use W.
OM_HOT_FN(void, gemmBlock,
          (int co0, int co1, int p0, int p1, int jn, const float* W, const float* Wp, const float* b,
           const float* const* rows, int P, float* out),
          (co0, co1, p0, p1, jn, W, Wp, b, rows, P, out)) {
#ifdef OM_VEC
    const int coFull = co0 + (co1 - co0) / kG * kG;
    int ps = p0;
#ifdef OM_AVX512
    if (haveAvx512()) ps = gemmStrips512(co0, co1, p0, p1, jn, W, Wp, b, rows, P, out);
#endif
    // A 16-pixel strip of every input row stays in L1 while all channel blocks use it.
    for (; ps + 16 <= p1; ps += 16) {
        for (int cs = co0; cs < coFull; cs += kG)
            gemmTile<kG>(jn, Wp + size_t(cs / kG) * jn * kG, kG, b ? b + cs : nullptr, rows, ps, out + size_t(cs) * P,
                         size_t(P));
        for (int co = coFull; co < co1; ++co)
            gemmTile<1>(jn, W + size_t(co) * jn, 1, b ? b + co : nullptr, rows, ps, out + size_t(co) * P, size_t(P));
    }
    const int vecEnd = ps;
#else
    (void)Wp;
    const int vecEnd = p0;
#endif
    // The pixel tail the vector loop left (all of it without vectors).
    for (int co = co0; co < co1; ++co)
        for (int p = vecEnd; p < p1; ++p) {
            float acc = b ? b[co] : 0.f;
            for (int j = 0; j < jn; ++j) acc += W[size_t(co) * jn + j] * rows[j][p];
            out[size_t(co) * P + p] = acc;
        }
}

/// Depthwise 5x5 of one channel over its zero-padded plane; terms in (ky, kx) order.
OM_HOT_FN(void, dwChannel, (const float* s, float* o, const float* k, float bias, int H, int W, int pw),
          (s, o, k, bias, H, W, pw)) {
    for (int y = 0; y < H; ++y) {
        int xs = 0;
#ifdef OM_VEC
        for (; xs + 8 <= W; xs += 8) {
            v8 a = splat(bias);
            for (int ky = 0; ky < 5; ++ky) {
                const float* row = s + size_t(y + ky) * pw + xs;
                for (int kx = 0; kx < 5; ++kx) a += splat(k[ky * 5 + kx]) * load8(row + kx);
            }
            store8(o + size_t(y) * W + xs, a);
        }
#endif
        for (; xs < W; ++xs) {
            float a = bias;
            for (int ky = 0; ky < 5; ++ky)
                for (int kx = 0; kx < 5; ++kx) a += k[ky * 5 + kx] * s[size_t(y + ky) * pw + xs + kx];
            o[size_t(y) * W + xs] = a;
        }
    }
}

/// Wp for gemm: W (cout x jn) with each block of kG rows interleaved.
std::vector<float> packRows(int cout, int jn, const float* W) {
    std::vector<float> Wp(size_t(cout / kG) * jn * kG);
    for (int blk = 0; blk < cout / kG; ++blk)
        for (int j = 0; j < jn; ++j)
            for (int r = 0; r < kG; ++r) Wp[(size_t(blk) * jn + j) * kG + r] = W[size_t(blk * kG + r) * jn + j];
    return Wp;
}

/// out[co][p] = b[co] + sum_j W[co][j] * rows[j][p], j in order (whatever the blocking).
/// Wp: W packed by packRows.
void gemm(int cout, int jn, const float* W, const float* Wp, const float* b, const std::vector<const float*>& rows, int P,
          float* out, Pool& pool) {
    gen::timing::Scope tm("nn: 1x1 / gemm");
    // Tasks of kCoTask channels (a multiple of kG) x pTask pixels; small planes
    // get narrower pixel strips, so that every thread has work.
    const int cb = (cout + kCoTask - 1) / kCoTask;
    int pTask = kPTask;
    const int want = 3 * pool.threads();
    while (pTask > 64 && cb * ((P + pTask - 1) / pTask) < want) pTask /= 2;
    const int pb = (P + pTask - 1) / pTask;
    pool.run(cb * pb, [&](int task) {
        const int co0 = (task / pb) * kCoTask, p0 = (task % pb) * pTask;
        const int co1 = std::min(cout, co0 + kCoTask), p1 = std::min(P, p0 + pTask);
        gemmBlock(co0, co1, p0, p1, jn, W, Wp, b, rows.data(), P, out);
    });
}

/// Zero-padded copy of x (pad cells on every side).
Floats padded(const Act& x, int pad, Pool& pool) {
    const int ph = x.h + 2 * pad, pw = x.w + 2 * pad;
    Floats o(size_t(x.c) * ph * pw);
    pool.run(x.c, [&](int c) {
        std::memset(&o[size_t(c) * ph * pw], 0, sizeof(float) * size_t(ph) * pw);
        for (int y = 0; y < x.h; ++y)
            std::memcpy(&o[(size_t(c) * ph + y + pad) * pw + pad], x.ch(c) + size_t(y) * x.w, sizeof(float) * size_t(x.w));
    });
    return o;
}

// ---------------------------------------------------------------------------
// int8 products (quality fast and sketch; see "int8" in docs/learned-generator.md)
//
// Weights: int8 per output row with a float scale (max |w| / 127). Inputs:
// int8 per pixel (column) with a float scale (max over the column's rows of
// |x| / 127), made on the fly. The sum over j is an exact int32 (|sum| <=
// jn * 127 * 127 < 2^31), so its order does not matter and every path (scalar,
// SSE2, AVX2, AVX-512) gives the same integer; the float steps after it are
// the same few operations everywhere: out = (float(acc) * sw[co]) * sx[p] + b[co].
// The int8 values are kept as int16 in pairs of j side by side, as pmaddwd
// wants them (two products summed into one int32 per pixel).

/// q = x * inv rounded half away from zero, clamped to [-127, 127] (branch-free,
/// so the compiler can vectorise it; the same float operations either way).
inline int32_t quant1(float x, float inv) {
    const float v = x * inv;
    const float r = v + (v < 0.f ? -0.5f : 0.5f);
    const float c = r > 127.f ? 127.f : (r < -127.f ? -127.f : r);
    return static_cast<int32_t>(c);   // truncation
}


/// rows (jn float rows of P pixels) -> X: int16 [jp][P2][2] (jp = j / 2, odd jn
/// padded with a zero row), sx[p] = max_j |x| / 127 (0 for an all-zero column).
/// Columns P..P2 are zero. Scalar code; the vector variants below do the same
/// float operations per value (max is exact, so its order does not matter).
void quantScalar(const float* const* rows, int jn, int p0, int p1, int P2, int16_t* X, float* sx) {
    for (int p = p0; p < p1; ++p) {
        float m = 0.f;
        for (int j = 0; j < jn; ++j) {
            const float a = std::fabs(rows[j][p]);
            m = a > m ? a : m;
        }
        sx[p] = m > 0.f ? m / 127.f : 0.f;
        const float inv = m > 0.f ? 127.f / m : 0.f;
        for (int j = 0; j < jn; j += 2) {
            int16_t* d = X + (size_t(j / 2) * P2 + p) * 2;
            d[0] = static_cast<int16_t>(quant1(rows[j][p], inv));
            d[1] = j + 1 < jn ? static_cast<int16_t>(quant1(rows[j + 1][p], inv)) : int16_t(0);
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
/// SSE2: 4 pixels at a time; returns where it stopped.
int quantSse2(const float* const* rows, int jn, int p0, int p1, int P2, int16_t* X, float* sx) {
    const __m128 sign = _mm_set1_ps(-0.f), zero = _mm_setzero_ps(), half = _mm_set1_ps(0.5f), mhalf = _mm_set1_ps(-0.5f);
    const __m128 hi = _mm_set1_ps(127.f), lo = _mm_set1_ps(-127.f), k127 = _mm_set1_ps(127.f);
    const __m128i low16 = _mm_set1_epi32(0xffff);
    auto q = [&](__m128 x, __m128 inv) {
        const __m128 v = _mm_mul_ps(x, inv);
        const __m128 neg = _mm_cmplt_ps(v, zero);
        const __m128 r = _mm_add_ps(v, _mm_or_ps(_mm_and_ps(neg, mhalf), _mm_andnot_ps(neg, half)));
        return _mm_cvttps_epi32(_mm_min_ps(_mm_max_ps(r, lo), hi));
    };
    int p = p0;
    for (; p + 4 <= p1; p += 4) {
        __m128 m = zero;
        for (int j = 0; j < jn; ++j) m = _mm_max_ps(m, _mm_andnot_ps(sign, _mm_loadu_ps(rows[j] + p)));
        const __m128 pos = _mm_cmpgt_ps(m, zero);
        _mm_storeu_ps(sx + p, _mm_and_ps(pos, _mm_div_ps(m, k127)));
        const __m128 inv = _mm_and_ps(pos, _mm_div_ps(k127, m));
        for (int j = 0; j < jn; j += 2) {
            const __m128i a = q(_mm_loadu_ps(rows[j] + p), inv);
            const __m128i b = j + 1 < jn ? q(_mm_loadu_ps(rows[j + 1] + p), inv) : _mm_setzero_si128();
            const __m128i pr = _mm_or_si128(_mm_and_si128(a, low16), _mm_slli_epi32(b, 16));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(X + (size_t(j / 2) * P2 + p) * 2), pr);
        }
    }
    return p;
}
#define OM_QUANT_SSE2 1
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
/// AVX2: 8 pixels at a time; returns where it stopped.
__attribute__((target("avx2"), noinline)) int quantAvx2(const float* const* rows, int jn, int p0, int p1, int P2,
                                                        int16_t* X, float* sx) {
    const __m256 sign = _mm256_set1_ps(-0.f), zero = _mm256_setzero_ps(), half = _mm256_set1_ps(0.5f),
                 mhalf = _mm256_set1_ps(-0.5f), hi = _mm256_set1_ps(127.f), lo = _mm256_set1_ps(-127.f),
                 k127 = _mm256_set1_ps(127.f);
    const __m256i low16 = _mm256_set1_epi32(0xffff);
    int p = p0;
    for (; p + 8 <= p1; p += 8) {
        __m256 m = zero;
        for (int j = 0; j < jn; ++j) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(rows[j] + p)));
        const __m256 pos = _mm256_cmp_ps(m, zero, _CMP_GT_OQ);
        _mm256_storeu_ps(sx + p, _mm256_and_ps(pos, _mm256_div_ps(m, k127)));
        const __m256 inv = _mm256_and_ps(pos, _mm256_div_ps(k127, m));
        for (int j = 0; j < jn; j += 2) {
            __m256i a, b = _mm256_setzero_si256();
            {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(rows[j] + p), inv);
                const __m256 r = _mm256_add_ps(v, _mm256_blendv_ps(half, mhalf, _mm256_cmp_ps(v, zero, _CMP_LT_OQ)));
                a = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
            }
            if (j + 1 < jn) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(rows[j + 1] + p), inv);
                const __m256 r = _mm256_add_ps(v, _mm256_blendv_ps(half, mhalf, _mm256_cmp_ps(v, zero, _CMP_LT_OQ)));
                b = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
            }
            const __m256i pr = _mm256_or_si256(_mm256_and_si256(a, low16), _mm256_slli_epi32(b, 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(X + (size_t(j / 2) * P2 + p) * 2), pr);
        }
    }
    return p;
}
#define OM_QUANT_AVX2 1
#endif

/// The float step after the integer sum, the same in every path.
inline float dequant1(int32_t acc, float sw, float sx, float b) { return (static_cast<float>(acc) * sw) * sx + b; }

/// Scalar rows [co0, co1) x pixels [p0, p1).
void qgemmScalar(int co0, int co1, int p0, int p1, int jp, const int16_t* Wq, const float* sw, const float* b,
                 const int16_t* const* xr, const float* sx, int P, float* out) {
    for (int co = co0; co < co1; ++co) {
        const int16_t* w = Wq + size_t(co) * jp * 2;
        for (int p = p0; p < p1; ++p) {
            int32_t acc = 0;
            for (int j = 0; j < jp; ++j) {
                const int16_t* x = xr[j] + size_t(p) * 2;
                acc += int32_t(x[0]) * w[2 * j] + int32_t(x[1]) * w[2 * j + 1];
            }
            out[size_t(co) * P + p] = dequant1(acc, sw[co], sx[p], b ? b[co] : 0.f);
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
#define OM_Q_SSE2 1
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#define OM_Q_AVX2 1
#endif
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define OM_Q_AVX512 1
#endif

#ifdef OM_Q_SSE2
/// SSE2: R rows x 8 pixels.
template <int R>
OM_INLINE void qTileSse2(int jp, const int16_t* wt, int js, const int16_t* const* xr, int ps, int32_t* acc) {
    __m128i a[R][2];
    for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = _mm_setzero_si128();
    for (int j = 0; j < jp; ++j) {
        const int16_t* x = xr[j] + size_t(ps) * 2;
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 8));
        const int16_t* wj = wt + size_t(j) * js * 2;
        for (int r = 0; r < R; ++r) {
            int32_t pair;
            std::memcpy(&pair, wj + 2 * r, 4);
            const __m128i wv = _mm_set1_epi32(pair);
            a[r][0] = _mm_add_epi32(a[r][0], _mm_madd_epi16(x0, wv));
            a[r][1] = _mm_add_epi32(a[r][1], _mm_madd_epi16(x1, wv));
        }
    }
    for (int r = 0; r < R; ++r) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + r * 8), a[r][0]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + r * 8 + 4), a[r][1]);
    }
}
#endif

#ifdef OM_Q_AVX2
/// AVX2: R rows x 16 pixels. The two variants carry their own target
/// attribute on purpose: with "avxvnni" enabled the compiler may fuse
/// vpmaddwd + vpaddd into vpdpwssd by itself, so the variant without VNNI
/// must be built for plain AVX2 only (it crashed CPUs without AVX-VNNI).
#define OM_Q_TILE_AVX2(NAME, TGT, VNNI)                                                                   \
    template <int R>                                                                                       \
    __attribute__((target(TGT), always_inline)) inline void NAME(int jp, const int16_t* wt, int js,        \
                                                                 const int16_t* const* xr, int ps,         \
                                                                 int32_t* acc) {                           \
        __m256i a[R][2];                                                                                   \
        for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = _mm256_setzero_si256();                            \
        for (int j = 0; j < jp; ++j) {                                                                     \
            const int16_t* x = xr[j] + size_t(ps) * 2;                                                     \
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));                    \
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16));               \
            const int16_t* wj = wt + size_t(j) * js * 2;                                                   \
            for (int r = 0; r < R; ++r) {                                                                  \
                int32_t pair;                                                                              \
                std::memcpy(&pair, wj + 2 * r, 4);                                                         \
                const __m256i wv = _mm256_set1_epi32(pair);                                                \
                a[r][0] = VNNI(a[r][0], x0, wv);                                                           \
                a[r][1] = VNNI(a[r][1], x1, wv);                                                           \
            }                                                                                              \
        }                                                                                                  \
        for (int r = 0; r < R; ++r) {                                                                      \
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * 16), a[r][0]);                        \
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * 16 + 8), a[r][1]);                    \
        }                                                                                                  \
    }
#define OM_Q_MADD_AVX2(a, x, w) _mm256_add_epi32(a, _mm256_madd_epi16(x, w))
#define OM_Q_DP_AVX2(a, x, w) _mm256_dpwssd_avx_epi32(a, x, w)   // the same exact sums in one instruction
OM_Q_TILE_AVX2(qTileAvx2, "avx2", OM_Q_MADD_AVX2)
OM_Q_TILE_AVX2(qTileAvxVnni, "avx2,avxvnni", OM_Q_DP_AVX2)
#endif

#ifdef OM_Q_AVX512
/// AVX-512 (BW): R rows x 32 pixels; target per variant as for AVX2.
#define OM_Q_TILE_AVX512(NAME, TGT, VNNI)                                                                 \
    template <int R>                                                                                       \
    __attribute__((target(TGT), always_inline)) inline void NAME(int jp, const int16_t* wt, int js,        \
                                                                 const int16_t* const* xr, int ps,         \
                                                                 int32_t* acc) {                           \
        __m512i a[R][2];                                                                                   \
        for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = _mm512_setzero_si512();                            \
        for (int j = 0; j < jp; ++j) {                                                                     \
            const int16_t* x = xr[j] + size_t(ps) * 2;                                                     \
            const __m512i x0 = _mm512_loadu_si512(x);                                                      \
            const __m512i x1 = _mm512_loadu_si512(x + 32);                                                 \
            const int16_t* wj = wt + size_t(j) * js * 2;                                                   \
            for (int r = 0; r < R; ++r) {                                                                  \
                int32_t pair;                                                                              \
                std::memcpy(&pair, wj + 2 * r, 4);                                                         \
                const __m512i wv = _mm512_set1_epi32(pair);                                                \
                a[r][0] = VNNI(a[r][0], x0, wv);                                                           \
                a[r][1] = VNNI(a[r][1], x1, wv);                                                           \
            }                                                                                              \
        }                                                                                                  \
        for (int r = 0; r < R; ++r) {                                                                      \
            _mm512_storeu_si512(acc + r * 32, a[r][0]);                                                    \
            _mm512_storeu_si512(acc + r * 32 + 16, a[r][1]);                                               \
        }                                                                                                  \
    }
#define OM_Q_MADD_AVX512(a, x, w) _mm512_add_epi32(a, _mm512_madd_epi16(x, w))
#define OM_Q_DP_AVX512(a, x, w) _mm512_dpwssd_epi32(a, x, w)
OM_Q_TILE_AVX512(qTileAvx512, "avx512f,avx512bw", OM_Q_MADD_AVX512)
OM_Q_TILE_AVX512(qTileAvx512Vnni, "avx512f,avx512bw,avx512vnni", OM_Q_DP_AVX512)
#endif

/// Writes an R x N block of sums as floats (scalar: the same as dequant1 per value).
template <int R, int N>
OM_INLINE void qStore(const int32_t* acc, int co, int ps, const float* sw, const float* b, const float* sx, int P,
                      float* out) {
    for (int r = 0; r < R; ++r) {
        const float s = sw[co + r], bb = b ? b[co + r] : 0.f;
        float* o = out + size_t(co + r) * P + ps;
        for (int i = 0; i < N; ++i) o[i] = dequant1(acc[r * N + i], s, sx[ps + i], bb);
    }
}

#ifdef OM_Q_AVX2
/// AVX-VNNI (vpdpwssd on ymm): CPUID leaf 7, subleaf 1, EAX bit 4 (AVX2 checked before).
bool haveAvxVnni() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int q[4];
    __cpuidex(q, 0, 0);
    if (q[0] < 7) return false;
    __cpuidex(q, 7, 1);
    for (int i = 0; i < 4; ++i) r[i] = unsigned(q[i]);
#else
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(7, 1, r[0], r[1], r[2], r[3]);
#endif
    return (r[0] & (1u << 4)) != 0;
}
#endif

enum class QIsa { Scalar, Sse2, Avx2, AvxVnni, Avx512, Avx512Vnni };

QIsa qIsa() {
    static const QIsa v = [] {
        auto off = [](const char* n) {
            const char* e = std::getenv(n);
            return e && *e && *e != '0';
        };
        if (off("OM_INT8_SCALAR")) return QIsa::Scalar;
#if defined(OM_Q_AVX512)
        if (!off("OM_NO_AVX512") && !off("OM_NO_AVX2") && __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw"))
            return !off("OM_NO_VNNI") && __builtin_cpu_supports("avx512vnni") ? QIsa::Avx512Vnni : QIsa::Avx512;
#endif
#if defined(OM_Q_AVX2)
#if defined(OM_DISPATCH)
        const bool avx2 = haveAvx2();
#else
        const bool avx2 = !off("OM_NO_AVX2") && __builtin_cpu_supports("avx2");
#endif
        if (avx2) return !off("OM_NO_VNNI") && haveAvxVnni() ? QIsa::AvxVnni : QIsa::Avx2;
#endif
#ifdef OM_Q_SSE2
        return QIsa::Sse2;
#else
        return QIsa::Scalar;
#endif
    }();
    return v;
}

void quantCols(const float* const* rows, int jn, int p0, int p1, int P2, int16_t* X, float* sx) {
    int p = p0;
    const QIsa isa = qIsa();
#ifdef OM_QUANT_AVX2
    if (isa != QIsa::Scalar && isa != QIsa::Sse2) p = quantAvx2(rows, jn, p, p1, P2, X, sx);
#endif
#ifdef OM_QUANT_SSE2
    if (isa != QIsa::Scalar) p = quantSse2(rows, jn, p, p1, P2, X, sx);
#endif
    (void)isa;
    quantScalar(rows, jn, p, p1, P2, X, sx);
}

#ifdef OM_Q_AVX2
/// Strips over a tile kernel; each instance gets the tile's target (see qTileAvx2).
#define OM_Q_STRIPS(NAME, TGT, TILE, N)                                                                   \
    __attribute__((target(TGT), noinline)) int NAME(int co0, int co1, int p0, int p1, int jp,              \
                                                    const int16_t* Wq, const int16_t* Wp, const float* sw, \
                                                    const float* b, const int16_t* const* xr,              \
                                                    const float* sx, int P, float* out) {                  \
        const int coFull = co0 + (co1 - co0) / kG * kG;                                                    \
        alignas(64) int32_t acc[kG * N];                                                                   \
        int ps = p0;                                                                                       \
        for (; ps + N <= p1; ps += N) {                                                                    \
            for (int cs = co0; cs < coFull; cs += kG) {                                                    \
                TILE<kG>(jp, Wp + size_t(cs / kG) * jp * kG * 2, kG, xr, ps, acc);                         \
                qStore<kG, N>(acc, cs, ps, sw, b, sx, P, out);                                             \
            }                                                                                              \
            for (int co = coFull; co < co1; ++co) {                                                        \
                TILE<1>(jp, Wq + size_t(co) * jp * 2, 1, xr, ps, acc);                                     \
                qStore<1, N>(acc, co, ps, sw, b, sx, P, out);                                              \
            }                                                                                              \
        }                                                                                                  \
        return ps;                                                                                         \
    }
OM_Q_STRIPS(qStripsAvx2, "avx2", qTileAvx2, 16)
OM_Q_STRIPS(qStripsAvxVnni, "avx2,avxvnni", qTileAvxVnni, 16)
#endif

#ifdef OM_Q_AVX512
OM_Q_STRIPS(qStripsAvx512, "avx512f,avx512bw", qTileAvx512, 32)
OM_Q_STRIPS(qStripsAvx512Vnni, "avx512f,avx512bw,avx512vnni", qTileAvx512Vnni, 32)
#endif

#ifdef OM_Q_SSE2
int qStripsSse2(int co0, int co1, int p0, int p1, int jp, const int16_t* Wq, const int16_t* Wp, const float* sw,
                const float* b, const int16_t* const* xr, const float* sx, int P, float* out) {
    const int coFull = co0 + (co1 - co0) / kG * kG;
    alignas(16) int32_t acc[kG * 8];
    int ps = p0;
    for (; ps + 8 <= p1; ps += 8) {
        for (int cs = co0; cs < coFull; cs += kG) {
            qTileSse2<kG>(jp, Wp + size_t(cs / kG) * jp * kG * 2, kG, xr, ps, acc);
            qStore<kG, 8>(acc, cs, ps, sw, b, sx, P, out);
        }
        for (int co = coFull; co < co1; ++co) {
            qTileSse2<1>(jp, Wq + size_t(co) * jp * 2, 1, xr, ps, acc);
            qStore<1, 8>(acc, co, ps, sw, b, sx, P, out);
        }
    }
    return ps;
}
#endif

void qgemmBlock(int co0, int co1, int p0, int p1, int jp, const int16_t* Wq, const int16_t* Wp, const float* sw,
                const float* b, const int16_t* const* xr, const float* sx, int P, float* out) {
    int ps = p0;
    switch (qIsa()) {
#ifdef OM_Q_AVX512
        case QIsa::Avx512Vnni: ps = qStripsAvx512Vnni(co0, co1, ps, p1, jp, Wq, Wp, sw, b, xr, sx, P, out); break;
        case QIsa::Avx512: ps = qStripsAvx512(co0, co1, ps, p1, jp, Wq, Wp, sw, b, xr, sx, P, out); break;
#endif
#ifdef OM_Q_AVX2
        case QIsa::AvxVnni: ps = qStripsAvxVnni(co0, co1, ps, p1, jp, Wq, Wp, sw, b, xr, sx, P, out); break;
        case QIsa::Avx2: ps = qStripsAvx2(co0, co1, ps, p1, jp, Wq, Wp, sw, b, xr, sx, P, out); break;
#endif
#ifdef OM_Q_SSE2
        case QIsa::Sse2: ps = qStripsSse2(co0, co1, ps, p1, jp, Wq, Wp, sw, b, xr, sx, P, out); break;
#endif
        default: break;
    }
    qgemmScalar(co0, co1, ps, p1, jp, Wq, sw, b, xr, sx, P, out);
}

/// gemm with the int8 weights of `c` (Conv::q*). Each task takes a strip of
/// pixels with all output rows: it quantises the strip's columns into a
/// buffer of its thread (small enough to stay in cache), then runs the
/// integer product over it.
void qgemm(const Conv& c, const std::vector<const float*>& rows, int P, float* out, Pool& pool) {
    gen::timing::Scope tm("nn: 1x1 / gemm int8");
    const int jn = static_cast<int>(rows.size()), jp = (jn + 1) / 2, cout = c.cout;
    int pTask = kPTask;
    const int want = 3 * pool.threads();
    while (pTask > 32 && (P + pTask - 1) / pTask < want) pTask /= 2;
    const int pb = (P + pTask - 1) / pTask;
    pool.run(pb, [&](int task) {
        const int p0 = task * pTask, p1 = std::min(P, p0 + pTask), n = p1 - p0;
        const int n2 = (n + 31) / 32 * 32;
        thread_local std::vector<int16_t> xbuf;
        thread_local std::vector<float> sbuf;
        if (xbuf.size() < size_t(jp) * n2 * 2) xbuf.resize(size_t(jp) * n2 * 2);
        if (sbuf.size() < size_t(n2)) sbuf.resize(size_t(n2));
        std::vector<const float*> r(rows.size());
        for (size_t j = 0; j < rows.size(); ++j) r[j] = rows[j] + p0;
        quantCols(r.data(), jn, 0, n, n2, xbuf.data(), sbuf.data());
        std::vector<const int16_t*> xr(static_cast<size_t>(jp));
        for (int j = 0; j < jp; ++j) xr[size_t(j)] = xbuf.data() + size_t(j) * n2 * 2;
        qgemmBlock(0, cout, 0, n, jp, c.qw.data(), c.qwp.data(), c.qs.data(), c.b, xr.data(), sbuf.data(), P, out + p0);
    });
}

/// k x k, stride 1, same padding, as int8 (Conv::operator()): one scale for the
/// whole input (max |x| / 127), the input quantised once into zero-padded
/// planes of channel pairs; the product runs on the padded width like the
/// float path, over rows (channel pair, ky, kx) shifted in the padded plane.
/// The weights were stored in that order at load.
void qconvK(const Conv& c, const Act& x, float* wide, Pool& pool) {
    gen::timing::Scope tm("nn: conv k x k int8");
    const int k = c.k, pad = k / 2, H = x.h, Wd = x.w, pw = Wd + 2 * pad, ph = H + 2 * pad, cp = x.c / 2;
    const size_t plane = size_t(ph) * pw;
    std::vector<float> chMax(static_cast<size_t>(x.c));
    pool.run(x.c, [&](int ch) {
        const float* s = x.ch(ch);
        float m = 0.f;
        for (size_t i = 0; i < x.plane(); ++i) {
            const float a = std::fabs(s[i]);
            m = a > m ? a : m;
        }
        chMax[size_t(ch)] = m;
    });
    float m = 0.f;
    for (float v : chMax) m = v > m ? v : m;
    const float sx = m > 0.f ? m / 127.f : 0.f, inv = m > 0.f ? 127.f / m : 0.f;
    // The shifted rows of the last plane read a little past it.
    std::vector<int16_t, BigAllocator<int16_t>> X(size_t(cp) * plane * 2 + size_t(2 * pad + 64) * 2);
    pool.run(cp, [&](int q) {
        int16_t* d = X.data() + size_t(q) * plane * 2;
        std::memset(d, 0, sizeof(int16_t) * plane * 2);
        const float* s0 = x.ch(2 * q);
        const float* s1 = x.ch(2 * q + 1);
        for (int y = 0; y < H; ++y) {
            int16_t* row = d + (size_t(y + pad) * pw + pad) * 2;
            for (int xx = 0; xx < Wd; ++xx) {
                row[2 * xx] = static_cast<int16_t>(quant1(s0[size_t(y) * Wd + xx], inv));
                row[2 * xx + 1] = static_cast<int16_t>(quant1(s1[size_t(y) * Wd + xx], inv));
            }
        }
    });
    std::memset(X.data() + size_t(cp) * plane * 2, 0, sizeof(int16_t) * size_t(2 * pad + 64) * 2);
    const int jp = cp * k * k, P = H * pw;
    std::vector<const int16_t*> xr(static_cast<size_t>(jp));
    for (int q = 0; q < cp; ++q)
        for (int ky = 0; ky < k; ++ky)
            for (int kx = 0; kx < k; ++kx)
                xr[(size_t(q) * k + ky) * k + kx] = X.data() + (size_t(q) * plane + size_t(ky) * pw + kx) * 2;
    std::vector<float> sxs(static_cast<size_t>(P), sx);
    int pTask = kPTask;
    const int want = 3 * pool.threads();
    while (pTask > 32 && (P + pTask - 1) / pTask < want) pTask /= 2;
    const int pb = (P + pTask - 1) / pTask;
    pool.run(pb, [&](int task) {
        const int p0 = task * pTask, p1 = std::min(P, p0 + pTask);
        qgemmBlock(0, c.cout, p0, p1, jp, c.qw.data(), c.qwp.data(), c.qs.data(), c.b, xr.data(), sxs.data(), P, wide);
    });
}

}  // namespace

void Conv::load(const Weights& wt, const std::string& name, int in, int out, int kernel, int strideK) {
    cin = in;
    cout = out;
    k = kernel;
    stride = strideK;
    w = wt.f(name + ".weight", size_t(out) * in * kernel * kernel);
    b = wt.f(name + ".bias", size_t(out));
    packed = packRows(cout, cin * k * k, w);
    // int8 weights per output row (scale max |w| / 127), as int16 in pairs of j.
    const int jn = cin * k * k, jp = (jn + 1) / 2;
    qw.assign(size_t(cout) * jp * 2, 0);
    qs.assign(size_t(cout), 0.f);
    for (int co = 0; co < cout; ++co) {
        const float* r = w + size_t(co) * jn;
        float m = 0.f;
        for (int j = 0; j < jn; ++j) m = std::max(m, std::fabs(r[j]));
        if (m == 0.f) continue;
        qs[size_t(co)] = m / 127.f;
        const float inv = 127.f / m;
        if (k > 1 && stride == 1) {   // pairs of channels: j' = ((c / 2) * k + ky) * k + kx, then c % 2
            for (int ch = 0; ch < cin; ++ch)
                for (int t = 0; t < k * k; ++t)
                    qw[size_t(co) * jp * 2 + (size_t(ch / 2) * k * k + t) * 2 + size_t(ch % 2)] =
                        static_cast<int16_t>(quant1(r[size_t(ch) * k * k + t], inv));
        } else {
            for (int j = 0; j < jn; ++j) qw[size_t(co) * jp * 2 + size_t(j)] = static_cast<int16_t>(quant1(r[j], inv));
        }
    }
    qwp.assign(size_t(cout / kG) * jp * kG * 2, 0);
    for (int blk = 0; blk < cout / kG; ++blk)
        for (int j = 0; j < jp; ++j)
            for (int r = 0; r < kG; ++r)
                for (int e = 0; e < 2; ++e)
                    qwp[((size_t(blk) * jp + j) * kG + r) * 2 + e] = qw[size_t(blk * kG + r) * jp * 2 + 2 * size_t(j) + e];
}

Act Conv::operator()(const Act& x, Pool& pool) const {
    if (x.c != cin) throw std::runtime_error("conv: channel count mismatch");
    if (k == 1) {
        Act y(cout, x.h, x.w, Act::Uninit{});
        std::vector<const float*> rows(static_cast<size_t>(cin));
        for (int c = 0; c < cin; ++c) rows[size_t(c)] = x.ch(c);
        if (pool.int8())
            qgemm(*this, rows, int(x.plane()), y.v.data(), pool);
        else
            gemm(cout, cin, w, packed.data(), b, rows, int(x.plane()), y.v.data(), pool);
        return y;
    }
    if (stride == k) {   // k x k, stride k, no padding: rearrange, then a 1x1 product
        const int oh = x.h / k, ow = x.w / k, P = oh * ow;
        Floats col(size_t(cin) * k * k * P);
        std::vector<const float*> rows(size_t(cin) * k * k);
        for (size_t j = 0; j < rows.size(); ++j) rows[j] = col.data() + j * P;
        pool.run(cin * k * k, [&](int jj) {
            const int c = jj / (k * k), ky = jj / k % k, kx = jj % k;
            float* d = col.data() + size_t(jj) * P;
            const float* s = x.ch(c);
            for (int yy = 0; yy < oh; ++yy)
                for (int xx = 0; xx < ow; ++xx) d[yy * ow + xx] = s[size_t(yy * k + ky) * x.w + xx * k + kx];
        });
        Act y(cout, oh, ow, Act::Uninit{});
        if (pool.int8())
            qgemm(*this, rows, P, y.v.data(), pool);
        else
            gemm(cout, cin * k * k, w, packed.data(), b, rows, P, y.v.data(), pool);
        return y;
    }
    // k x k, stride 1, same padding: a product like the 1x1 case over a
    // zero-padded copy. Input row j = (c, ky, kx) is the padded plane of c
    // shifted by (ky, kx); the product runs on the padded width (the extra
    // columns are dropped), so every value is the bias plus its terms in
    // (c, ky, kx) order, as before.
    gen::timing::Scope tm("nn: conv k x k");
    const int pad = k / 2, H = x.h, Wd = x.w, pw = Wd + 2 * pad, ph = H + 2 * pad;
    if (pool.int8() && int8 && cin % 2 == 0) {
        Floats wide(size_t(cout) * H * pw);
        qconvK(*this, x, wide.data(), pool);
        Act y(cout, H, Wd, Act::Uninit{});
        pool.run(cout, [&](int co) {
            for (int yy = 0; yy < H; ++yy)
                std::memcpy(y.ch(co) + size_t(yy) * Wd, wide.data() + (size_t(co) * H + yy) * pw, sizeof(float) * size_t(Wd));
        });
        return y;
    }
    Floats xp = padded(x, pad, pool);
    xp.resize(xp.size() + size_t(2 * pad) + 16, 0.f);   // the shifted rows of the last plane read a little past it
    const int P = H * pw;
    std::vector<const float*> rows(size_t(cin) * k * k);
    for (int c = 0; c < cin; ++c)
        for (int ky = 0; ky < k; ++ky)
            for (int kx = 0; kx < k; ++kx) rows[(size_t(c) * k + ky) * k + kx] = xp.data() + (size_t(c) * ph + ky) * pw + kx;
    Floats wide(size_t(cout) * P);
    gemm(cout, cin * k * k, w, packed.data(), b, rows, P, wide.data(), pool);
    Floats().swap(xp);
    Act y(cout, H, Wd, Act::Uninit{});
    pool.run(cout, [&](int co) {
        for (int yy = 0; yy < H; ++yy)
            std::memcpy(y.ch(co) + size_t(yy) * Wd, wide.data() + (size_t(co) * H + yy) * pw, sizeof(float) * size_t(Wd));
    });
    return y;
}

namespace {

/// Sum of n floats in a fixed order: 8 lanes (element i goes to lane i % 8),
/// then the lanes in order. Vectorises, and gives the same bits everywhere.
OM_HOT_FN(double, laneSum, (const float* v, size_t n, double centre), (v, n, centre)) {
    double lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; ++l) lane[l] += double(v[i + size_t(l)]) - centre;
    for (; i < n; ++i) lane[i % 8] += double(v[i]) - centre;
    double s = 0;
    for (double l : lane) s += l;
    return s;
}

OM_HOT_FN(double, laneSquares, (const float* v, size_t n, double mean), (v, n, mean)) {
    double lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; ++l) {
            const double d = double(v[i + size_t(l)]) - mean;
            lane[l] += d * d;
        }
    for (; i < n; ++i) {
        const double d = double(v[i]) - mean;
        lane[i % 8] += d * d;
    }
    double s = 0;
    for (double l : lane) s += l;
    return s;
}

}  // namespace

namespace {

/// Mean and 1 / deviation of each of the 8 groups of x (GroupNorm, eps 1e-5):
/// per channel in parallel, then per group in channel order.
void groupStats(const Act& x, Pool& pool, double* mean, double* inv) {
    groupStatsOf(x.v.data(), x.c, x.plane(), pool, mean, inv);
}

}  // namespace

void groupStatsOf(const float* data, int channels, size_t P, Pool& pool, double* mean, double* inv) {
    const int groups = 8, per = channels / groups;
    auto ch = [&](int c) { return data + size_t(c) * P; };
    std::vector<double> part(static_cast<size_t>(channels));
    pool.run(channels, [&](int c) { part[size_t(c)] = laneSum(ch(c), P, 0.0); });
    for (int g = 0; g < groups; ++g) {
        double s = 0;
        for (int c = g * per; c < (g + 1) * per; ++c) s += part[size_t(c)];
        mean[g] = s / (double(per) * double(P));
    }
    pool.run(channels, [&](int c) { part[size_t(c)] = laneSquares(ch(c), P, mean[c / per]); });
    for (int g = 0; g < groups; ++g) {
        double s = 0;
        for (int c = g * per; c < (g + 1) * per; ++c) s += part[size_t(c)];
        inv[g] = 1.0 / std::sqrt(s / (double(per) * double(P)) + 1e-5);
    }
}

namespace {

/// The normalised value of channel c: (s - m) * sc + sh, as float.
struct NormOf {
    float m, sc, sh;
    NormOf(const double* mean, const double* inv, const float* gamma, const float* beta, int c, int per)
        : m(static_cast<float>(mean[c / per])), sc(static_cast<float>(inv[c / per]) * gamma[c]), sh(beta[c]) {}
    float operator()(float s) const { return (s - m) * sc + sh; }
};

}  // namespace

void groupNorm(Act& x, const float* gamma, const float* beta, Pool& pool) {
    gen::timing::Scope tm("nn: group norm");
    const int per = x.c / 8;
    const size_t P = x.plane();
    double mean[8], inv[8];
    groupStats(x, pool, mean, inv);
    pool.run(x.c, [&](int c) {
        float* s = x.ch(c);
        const NormOf f(mean, inv, gamma, beta, c, per);
        for (size_t p = 0; p < P; ++p) s[p] = f(s[p]);
    });
}

namespace {

// GELU with erf from Abramowitz and Stegun 7.1.26 and a float exp of its own:
// the vector and the scalar path do the same float operations in the same
// order, so every build gives the same bits.
constexpr float kLog2e = 1.44269504f, kLn2Hi = 0.693145752f, kLn2Lo = 1.42860677e-6f;
constexpr float kE2 = 1.f / 2, kE3 = 1.f / 6, kE4 = 1.f / 24, kE5 = 1.f / 120, kE6 = 1.f / 720, kE7 = 1.f / 5040;

/// exp(z) for z in [-87, 0].
inline float expNeg(float z) {
    const int n = static_cast<int>(z * kLog2e - 0.5f);
    const float nf = static_cast<float>(n);
    const float r = (z - nf * kLn2Hi) - nf * kLn2Lo;
    const float p = ((((((kE7 * r + kE6) * r + kE5) * r + kE4) * r + kE3) * r + kE2) * r + 1.f) * r + 1.f;
    const int32_t bits = (n + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, 4);
    return p * scale;
}

inline float geluOne(float x) {
    const float a = std::fabs(x) * 0.707106781f;
    const float t = 1.f / (1.f + 0.3275911f * a);
    const float z = -(a * a);
    const float e = expNeg(z < -87.f ? -87.f : z);
    const float y = 1.f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * e;
    const float erf = x < 0 ? -y : y;
    return 0.5f * x * (1.f + erf);
}

#ifdef OM_VEC
OM_HOT_FN(void, geluRow, (float* s, size_t n), (s, n)) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const v8 x = load8(s + i);
        const v8 a = vabs(x) * splat(0.707106781f);
        const v8 t = splat(1.f) / (splat(1.f) + splat(0.3275911f) * a);
        const v8 z = vatLeast(-(a * a), -87.f);
        const vi8 n8 = vtrunc(z * splat(kLog2e) - splat(0.5f));
        const v8 nf = vfloat(n8);
        const v8 r = (z - nf * splat(kLn2Hi)) - nf * splat(kLn2Lo);
        const v8 p = ((((((splat(kE7) * r + splat(kE6)) * r + splat(kE5)) * r + splat(kE4)) * r + splat(kE3)) * r + splat(kE2)) * r +
                      splat(1.f)) * r + splat(1.f);
        const v8 e = p * vpow2(n8);
        const v8 y = splat(1.f) - ((((splat(1.061405429f) * t - splat(1.453152027f)) * t + splat(1.421413741f)) * t -
                                   splat(0.284496736f)) * t + splat(0.254829592f)) * t * e;
        store8(s + i, splat(0.5f) * x * (splat(1.f) + vsignOf(x, y)));
    }
    for (; i < n; ++i) s[i] = geluOne(s[i]);
}
#else
void geluRow(float* s, size_t n) {
    for (size_t i = 0; i < n; ++i) s[i] = geluOne(s[i]);
}
#endif

}  // namespace

namespace {
/// detExp over a block of at most 64 values in place (vectorised; values
/// outside [-708, 709], and NaN, go through detExp one by one afterwards).
OM_HOT_FN(void, expBlock, (double* v, int n), (v, n)) {
    double x[64];
    for (int i = 0; i < n; ++i) x[i] = v[i];
    for (int i = 0; i < n; ++i) {
        const double xi = x[i];
        v[i] = expCore(xi < -708.0 ? -708.0 : (xi > 709.0 ? 709.0 : xi));
    }
    for (int i = 0; i < n; ++i)
        if (!(x[i] >= -708.0 && x[i] <= 709.0)) v[i] = detExp(x[i]);
}
}  // namespace

void detExpRow(double* v, int n) {
    for (int i = 0; i < n; i += 64) expBlock(v + i, std::min(64, n - i));
}

void gelu(Act& x, Pool& pool) {
    gen::timing::Scope tm("nn: gelu");
    pool.run(x.c, [&](int c) { geluRow(x.ch(c), x.plane()); });
}

void addUp2(Act& into, const Act& x, Pool& pool) {
    pool.run(into.c, [&](int c) {
        float* d = into.ch(c);
        const float* s = x.ch(c);
        for (int y = 0; y < into.h; ++y)
            for (int xx = 0; xx < into.w; ++xx) d[size_t(y) * into.w + xx] += s[size_t(y / 2) * x.w + xx / 2];
    });
}

void Sep::load(const Weights& wt, const std::string& name, int channels) {
    c = channels;
    ng = wt.f(name + ".n.weight", size_t(c));
    nb = wt.f(name + ".n.bias", size_t(c));
    aw = wt.f(name + ".a.weight", size_t(c) * 25);
    ab = wt.f(name + ".a.bias", size_t(c));
    b.load(wt, name + ".b", c, 2 * c, 1);
    cc.load(wt, name + ".c", 2 * c, c, 1);
}

void Sep::operator()(Act& x, Pool& pool) const {
    // Two passes over the planes instead of one per step: on large maps the
    // planes are far larger than the caches, and the steps were bound by
    // memory, not by the arithmetic (so more threads did not help).
    const int H = x.h, W = x.w;
    const int pw = W + 4, ph = H + 4;
    const size_t P = x.plane();
    Act d(c, H, W, Act::Uninit{});
    {
        // GroupNorm of x straight into a zero-padded copy, then the depthwise 5x5.
        Floats tp(size_t(c) * ph * pw);
        {
            gen::timing::Scope tm("nn: group norm");
            const int per = c / 8;
            double mean[8], inv[8];
            groupStats(x, pool, mean, inv);
            pool.run(c, [&](int ch) {
                const NormOf f(mean, inv, ng, nb, ch, per);
                float* o = &tp[size_t(ch) * ph * pw];
                std::memset(o, 0, sizeof(float) * size_t(pw) * 2);
                for (int y = 0; y < H; ++y) {
                    float* row = o + size_t(y + 2) * pw;
                    const float* s = x.ch(ch) + size_t(y) * W;
                    row[0] = row[1] = 0.f;
                    for (int xx = 0; xx < W; ++xx) row[xx + 2] = f(s[xx]);
                    row[W + 2] = row[W + 3] = 0.f;
                }
                std::memset(o + size_t(H + 2) * pw, 0, sizeof(float) * size_t(pw) * 2);
            });
        }
        gen::timing::Scope tm("nn: depthwise 5x5");
        pool.run(c, [&](int ch) {   // depthwise 5x5, padding 2, terms in (ky, kx) order
            dwChannel(&tp[size_t(ch) * ph * pw], d.ch(ch), aw + size_t(ch) * 25, ab[ch], H, W, pw);
        });
    }
    // x += cc(gelu(b(d))), strip by strip of pixels: the 2c-channel middle
    // stays in the cache of the thread. Every value is the same sum in the
    // same order as with whole planes.
    gen::timing::Scope tm("nn: 1x1, gelu, 1x1");
    const int c2 = b.cout;
    int strip = std::max(64, (32768 / c2) / 16 * 16);
    const int want = 3 * pool.threads();
    while (strip > 64 && (P + size_t(strip) - 1) / size_t(strip) < size_t(want)) strip /= 2;
    const int strips = static_cast<int>((P + size_t(strip) - 1) / size_t(strip));
    const bool q8 = pool.int8();
    pool.run(strips, [&](int si) {
        const size_t p0 = size_t(si) * size_t(strip);
        const int n = static_cast<int>(std::min(P - p0, size_t(strip)));
        thread_local std::vector<float> buf;
        thread_local std::vector<const float*> rows;
        buf.resize(size_t(c2 + c) * size_t(strip));
        rows.resize(size_t(std::max(c, c2)));
        float* e = buf.data();
        float* f = e + size_t(c2) * n;
        for (int j = 0; j < c; ++j) rows[size_t(j)] = d.ch(j) + p0;
        if (q8) {
            // int8 (quality fast and sketch): each pixel column is quantised
            // on its own, so strips give the same values as whole planes.
            const int n2 = (n + 31) / 32 * 32;
            thread_local std::vector<int16_t> xbuf;
            thread_local std::vector<float> sbuf;
            thread_local std::vector<const int16_t*> xr;
            xbuf.resize(size_t(std::max(c, c2) + 1) / 2 * size_t(n2) * 2);
            sbuf.resize(size_t(n2));
            xr.resize(size_t(std::max(c, c2) + 1) / 2);
            auto prod = [&](const Conv& cv, int jn, float* out) {
                const int jp = (jn + 1) / 2;
                quantCols(rows.data(), jn, 0, n, n2, xbuf.data(), sbuf.data());
                for (int j = 0; j < jp; ++j) xr[size_t(j)] = xbuf.data() + size_t(j) * n2 * 2;
                qgemmBlock(0, cv.cout, 0, n, jp, cv.qw.data(), cv.qwp.data(), cv.qs.data(), cv.b, xr.data(), sbuf.data(), n,
                           out);
            };
            prod(b, c, e);
            for (int j = 0; j < c2; ++j) geluRow(e + size_t(j) * n, size_t(n));
            for (int j = 0; j < c2; ++j) rows[size_t(j)] = e + size_t(j) * n;
            prod(cc, c2, f);
        } else {
            gemmBlock(0, c2, 0, n, c, b.w, b.packed.data(), b.b, rows.data(), n, e);
            for (int j = 0; j < c2; ++j) geluRow(e + size_t(j) * n, size_t(n));
            for (int j = 0; j < c2; ++j) rows[size_t(j)] = e + size_t(j) * n;
            gemmBlock(0, c, 0, n, c2, cc.w, cc.packed.data(), cc.b, rows.data(), n, f);
        }
        for (int ch = 0; ch < c; ++ch) {
            float* dst = x.ch(ch) + p0;
            const float* src = f + size_t(ch) * n;
            for (int i = 0; i < n; ++i) dst[i] += src[i];
        }
    });
}

void Body::load(const Weights& wt, const std::string& p, int width, int nh1, int nh2, int nh3, int nv2) {
    w = width;
    auto seps = [&](std::vector<Sep>& out, const std::string& name, int n, int ch) {
        out.resize(size_t(n));
        for (int i = 0; i < n; ++i) out[size_t(i)].load(wt, p + name + "." + std::to_string(i), ch);
    };
    seps(v1, "v1", 2, w);
    d1.load(wt, p + "d1", w, 2 * w, 2, 2);
    seps(h1, "h1", nh1, 2 * w);
    d2.load(wt, p + "d2", 2 * w, 2 * w, 2, 2);
    seps(h2, "h2", nh2, 2 * w);
    u2.load(wt, p + "u2", 2 * w, 2 * w, 1);
    seps(h3, "h3", nh3, 2 * w);
    u1.load(wt, p + "u1", 2 * w, w, 1);
    seps(v2, "v2", nv2, w);
    ng = wt.f(p + "n.weight", size_t(w));
    nb = wt.f(p + "n.bias", size_t(w));
}

void Body::operator()(Act& h, Pool& pool) const {
    for (const Sep& s : v1) s(h, pool);
    Act a = d1(h, pool);
    for (const Sep& s : h1) s(a, pool);
    Act c = d2(a, pool);
    for (const Sep& s : h2) s(c, pool);
    addUp2(a, u2(c, pool), pool);
    for (const Sep& s : h3) s(a, pool);
    addUp2(h, u1(a, pool), pool);
    for (const Sep& s : v2) s(h, pool);
    groupNorm(h, ng, nb, pool);
}

Act borderPlanes(int h, int w, float reach) {
    Act p(4, h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            auto f = [&](float d) { return std::min(1.f, std::max(0.f, 1.f - d / reach)); };
            p.ch(0)[i] = f(float(y));
            p.ch(1)[i] = f(float(h - 1 - y));
            p.ch(2)[i] = f(float(x));
            p.ch(3)[i] = f(float(w - 1 - x));
        }
    return p;
}

void SketchNet::load(const Weights& wt) {
    const std::string p = "sketch.";
    width = wt.shape(p + "ew.weight").at(1);
    ew = wt.f(p + "ew.weight", size_t(10) * width);
    eb = wt.f(p + "eb.weight", size_t(6) * width);
    ez = wt.f(p + "ez.weight", size_t(3) * width);
    pos.load(wt, p + "p", 4, width, 1);
    ein.load(wt, p + "ein", width, width, 3);
    body.load(wt, p, width, 2, 3, 2, 2);
    ow.load(wt, p + "ow", width, 9, 1);
    ob.load(wt, p + "ob", width, 5, 1);
}

void SketchNet::run(int h, int w, const int32_t* wall, const int32_t* ground, const int32_t* zone, Act& wallLogits,
                    Act& groundLogits, Pool& pool) const {
#ifdef OM_GPU
    // oml#19: on the GPU where the pool allows it (setting "device"); "check"
    // (OM_MAPGEN_GPU) and the first run also on the CPU, comparing the bits
    // (the CPU result is kept; on a difference the GPU is switched off).
    static std::atomic<bool> tested{false};
    const int gm = gpu::mode(pool);
    if (gm != 0 && pool.int8()) {
        Act gw, gg;
        bool ok;
        {
            gen::timing::Scope tm("nn: sketch net on the GPU");
            ok = gpu::sketchRun(*this, h, w, wall, ground, zone, gw, gg, pool);
        }
        if (ok) pool.countRun(true);
        if (ok && gm == 1 && tested) {
            wallLogits = std::move(gw);
            groundLogits = std::move(gg);
            return;
        }
        if (ok) {
            runCpu(h, w, wall, ground, zone, wallLogits, groundLogits, pool);
            size_t diff = 0, n = 0;
            auto cmp = [&](const Act& a, const Act& b) {
                n += b.v.size();
                if (a.v.size() != b.v.size()) { diff += b.v.size(); return; }
                for (size_t i = 0; i < a.v.size(); ++i) diff += std::memcmp(&a.v[i], &b.v[i], 4) != 0;
            };
            cmp(gw, wallLogits);
            cmp(gg, groundLogits);
            if (gm == 2) std::fprintf(stderr, "gpu check: sketch %dx%d, %zu of %zu values differ\n", w, h, diff, n);
            gpu::verified("sketch network", diff == 0);
            tested = true;
            return;
        }
    }
#endif
    pool.countRun(false);
    runCpu(h, w, wall, ground, zone, wallLogits, groundLogits, pool);
}

void SketchNet::runCpu(int h, int w, const int32_t* wall, const int32_t* ground, const int32_t* zone, Act& wallLogits,
                       Act& groundLogits, Pool& pool) const {
    Act x = pos(borderPlanes(h, w, 8.f), pool);
    const size_t P = size_t(h) * w;
    pool.run(width, [&](int c) {
        float* d = x.ch(c);
        for (size_t i = 0; i < P; ++i)
            d[i] = ((ew[size_t(wall[i]) * width + c] + eb[size_t(ground[i]) * width + c]) + ez[size_t(zone[i]) * width + c]) + d[i];
    });
    Act hh = ein(x, pool);
    x = Act();
    body(hh, pool);
    wallLogits = ow(hh, pool);
    groundLogits = ob(hh, pool);
}

void TileNet::load(const Weights& wt) {
    const std::string p = "tiles.";
    const auto es = wt.shape(p + "emb.weight");
    width = es.at(1);
    vocab = es.at(0) - 2;
    emb = wt.f(p + "emb.weight", size_t(vocab + 2) * width);
    ew = wt.f(p + "ew.weight", size_t(10) * width);
    eb = wt.f(p + "eb.weight", size_t(6) * width);
    bias = wt.f(p + "bias", size_t(vocab));
    ow = wt.f(p + "o.weight", size_t(width) * width);
    obias = wt.f(p + "o.bias", size_t(width));
    pos.load(wt, p + "pos", 4, width, 1);
    ein.load(wt, p + "ein", width, width, 3);
    sk0.load(wt, p + "sk.0", width, width, 5);
    sk0.int8 = false;
    sk2.load(wt, p + "sk.2", width, width, 1);
    body.load(wt, p, width, 3, 3, 2, 3);
}

Act TileNet::sketchFeatures(int h, int w, const int32_t* wall, const int32_t* ground, Pool& pool) const {
    Pool::SerialBelow small(pool, size_t(h) * w, 256);
    Act s(width, h, w, Act::Uninit{});
    const size_t P = size_t(h) * w;
    pool.run(width, [&](int c) {
        float* d = s.ch(c);
        for (size_t i = 0; i < P; ++i) d[i] = ew[size_t(wall[i]) * width + c] + eb[size_t(ground[i]) * width + c];
    });
    Act k = sk0(s, pool);
    gelu(k, pool);
    return sk2(k, pool);
}

Act TileNet::features(int h, int w, const int32_t* tiles, const Act& posPlanes, const Act& sketch, Pool& pool) const {
#ifdef OM_GPU
    // oml#19: on the GPU as SketchNet::run (windows of at least
    // OM_MAPGEN_GPU_MIN cells, measuring).
    static const size_t minCells = [] {
        const char* e = std::getenv("OM_MAPGEN_GPU_MIN");
        return e && *e ? size_t(std::strtoull(e, nullptr, 10)) : size_t(0);
    }();
    static std::atomic<bool> tested{false};
    const int gm = gpu::mode(pool);
    if (gm != 0 && pool.int8() && size_t(h) * w >= minCells) {
        Act g;
        bool ok;
        {
            gen::timing::Scope tm("nn: tile net on the GPU");
            ok = gpu::tileFeatures(*this, h, w, tiles, posPlanes, sketch, g, pool);
        }
        if (ok) pool.countRun(true);
        if (ok && gm == 1 && tested) return g;
        if (ok) {
            Act c = featuresCpu(h, w, tiles, posPlanes, sketch, pool);
            size_t diff = 0;
            for (size_t i = 0; i < c.v.size(); ++i) diff += std::memcmp(&g.v[i], &c.v[i], 4) != 0;
            static std::atomic<long> calls{0}, bad{0};
            ++calls;
            if (diff) ++bad;
            if (gm == 2 && (diff || calls % 500 == 0))
                std::fprintf(stderr, "gpu check: tiles %dx%d, %zu of %zu values differ (calls %ld, differing %ld)\n", w, h,
                             diff, c.v.size(), long(calls), long(bad));
            gpu::verified("tile network", diff == 0);
            tested = true;
            return c;
        }
    }
#endif
    pool.countRun(false);
    return featuresCpu(h, w, tiles, posPlanes, sketch, pool);
}

Act TileNet::featuresCpu(int h, int w, const int32_t* tiles, const Act& posPlanes, const Act& sketch, Pool& pool) const {
    Pool::SerialBelow small(pool, size_t(h) * w, 256);
    Act x = pos(posPlanes, pool);
    const size_t P = size_t(h) * w;
    pool.run(width, [&](int c) {
        float* d = x.ch(c);
        const float* k = sketch.ch(c);
        for (size_t i = 0; i < P; ++i) d[i] = (emb[size_t(tiles[i]) * width + c] + d[i]) + k[i];
    });
    Act hh = ein(x, pool);
    x = Act();
    body(hh, pool);
    return hh;
}

namespace {

/// project for cells [i0, i0 + n), n <= 16: the same sums as the scalar loop
/// below (c in order, no fused multiply-add), only 16 cells side by side.
OM_HOT_FN(void, projectBlock,
          (const Act& hh, const int* idx, int n, int C, int V, const float* ow, const float* obias, const float* emb,
           const float* bias, float* out),
          (hh, idx, n, C, V, ow, obias, emb, bias, out)) {
#ifdef OM_VEC
    std::vector<float> hv(size_t(C) * 16, 0.f), o(size_t(C) * 16);
    for (int c = 0; c < C; ++c)
        for (int k = 0; k < n; ++k) hv[size_t(c) * 16 + k] = hh.ch(c)[size_t(idx[k])];
    for (int r = 0; r < C; ++r) {
        v8 a0 = splat(obias[r]), a1 = a0;
        const float* wr = ow + size_t(r) * C;
        for (int c = 0; c < C; ++c) {
            const v8 wv = splat(wr[c]);
            a0 += wv * load8(&hv[size_t(c) * 16]);
            a1 += wv * load8(&hv[size_t(c) * 16 + 8]);
        }
        store8(&o[size_t(r) * 16], a0);
        store8(&o[size_t(r) * 16 + 8], a1);
    }
    float res[16];
    for (int j = 0; j < V; ++j) {
        const float* e = emb + size_t(j) * C;
        v8 a0 = splat(0.f), a1 = a0;
        for (int c = 0; c < C; ++c) {
            const v8 ev = splat(e[c]);
            a0 += load8(&o[size_t(c) * 16]) * ev;
            a1 += load8(&o[size_t(c) * 16 + 8]) * ev;
        }
        store8(res, a0 / splat(8.f) + splat(bias[j]));
        store8(res + 8, a1 / splat(8.f) + splat(bias[j]));
        for (int k = 0; k < n; ++k) out[size_t(k) * V + j] = res[k];
    }
#else
    std::vector<float> hv(static_cast<size_t>(C)), o(static_cast<size_t>(C));
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < C; ++c) hv[size_t(c)] = hh.ch(c)[size_t(idx[i])];
        for (int r = 0; r < C; ++r) {
            float a = obias[r];
            for (int c = 0; c < C; ++c) a += ow[size_t(r) * C + c] * hv[size_t(c)];
            o[size_t(r)] = a;
        }
        float* row = out + size_t(i) * V;
        for (int j = 0; j < V; ++j) {
            const float* e = emb + size_t(j) * C;
            float a = 0.f;
            for (int c = 0; c < C; ++c) a += o[size_t(c)] * e[c];
            row[j] = a / 8.f + bias[j];
        }
    }
#endif
}

}  // namespace

void TileNet::project(const Act& hh, const std::vector<int>& idx, std::vector<float>& logits, Pool& pool) const {
    Pool::SerialBelow small(pool, idx.size(), 64);
    const int n = static_cast<int>(idx.size()), V = vocab, C = width;
    logits.assign(size_t(n) * V, 0.f);
    const int blocks = (n + 15) / 16;
    pool.run(blocks, [&](int bi) {
        const int i0 = bi * 16;
        projectBlock(hh, idx.data() + i0, std::min(16, n - i0), C, V, ow, obias, emb, bias, logits.data() + size_t(i0) * V);
    });
}

std::string vectorPath() {
    std::string s;
#if !defined(OM_VEC)
    s = "scalar";
#elif defined(OM_FORCE_SSE) || (defined(_MSC_VER) && !defined(__clang__))
    s = "SSE2 (intrinsics)";
#elif defined(OM_DISPATCH)
    s = haveAvx2() ? "AVX2 (run-time choice)" : "SSE2 (run-time choice, no AVX2)";
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && defined(__linux__)
#ifdef OM_AVX512
    if (haveAvx512())
        s = "AVX-512 + AVX2 (run-time choice)";
    else
#endif
        s = __builtin_cpu_supports("avx2") ? "AVX2 (run-time choice)" : "SSE2 (run-time choice, no AVX2)";
#else
    s = "vector types, no run-time choice";
#endif
    s += ", ";
#if defined(__clang__) && defined(_MSC_VER)
    s += "clang-cl " __clang_version__;
#elif defined(__clang__)
    s += "Clang " __clang_version__;
#elif defined(__GNUC__)
    s += "GCC " __VERSION__;
#elif defined(_MSC_VER)
    s += "MSVC " + std::to_string(_MSC_FULL_VER);
#else
    s += "unknown compiler";
#endif
#if defined(__x86_64__) || defined(_M_X64)
    s += ", x64";
#elif defined(__i386__) || defined(_M_IX86)
    s += ", x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    s += ", arm64";
#endif
    // The int8 products (quality fast and sketch) choose their own path.
    static const char* const qNames[] = {"scalar", "SSE2", "AVX2", "AVX-VNNI", "AVX-512", "AVX-512 VNNI"};
    s += "; int8: ";
    s += qNames[static_cast<int>(qIsa())];
    return s;
}

}  // namespace om::nn
