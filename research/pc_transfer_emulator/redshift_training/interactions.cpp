// Observe accepted teacher crossings without changing its absorption or transport.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
#include <omp.h>

namespace samples {
constexpr int bins = 128;
constexpr int per_bin = 512;
constexpr int uniform_limit = 54888;
using Key = std::uint64_t;
using Entry = std::pair<Key, double>;
using Pool = std::vector<Entry>;
struct Worker {
    std::array<Pool, bins> stratified;
    Pool uniform;
    Key crossings = 0, eligible = 0;
};
struct alignas(64) Plane { Key ordinal = 0; };
static std::vector<Worker> workers;
static std::array<Plane, 128> planes;
static Key salt;

// SplitMix64 is a permutation. Distinct physical crossings have distinct keys,
// regardless of which OpenMP worker processed a plane.
Key mix(Key x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void retain(Pool& pool, size_t limit, const Entry& value) {
    if (pool.size() == limit) {
        if (value.first >= pool.front().first) return;
        std::pop_heap(pool.begin(), pool.end());
        pool.back() = value;
    } else {
        pool.push_back(value);
    }
    std::push_heap(pool.begin(), pool.end());
}

void observe(long double photons, long double atoms, long double depth, int plane) {
    auto& worker = workers[omp_get_thread_num()];
    ++worker.crossings;
    const double p = double(photons), h = double(atoms), k = double(depth);
    const double gap = k * std::abs(p-h);
    // The deployed network bypasses these interactions before computing F(t).
    if (p <= 0 || h <= 0 || k <= 0 || gap >= 40.) return;
    const double t = std::exp(-gap) * (-std::expm1(-k * std::min(p,h)));
    ++worker.eligible;
    const Key key = mix((planes[plane].ordinal++ * 128 + plane) ^ salt);
    const Entry value(key, t);
    retain(worker.stratified[std::min(bins-1, int(t*bins))], per_bin, value);
    retain(worker.uniform, uniform_limit, value);
}
}  // namespace samples

#define PC_PACKED_COLLISION(P,H,K) (samples::observe((P),(H),(K),x), absorption((P),(H),(K)))
#include "../../pc_analytic/packed_reference.cpp"

extern "C" void sample_begin(int threads, std::uint64_t salt) {
    samples::workers.clear();
    samples::workers.resize(threads);
    samples::planes = {};
    samples::salt = salt;
}

extern "C" int sample_capacity() { return samples::bins * samples::per_bin; }

extern "C" int sample_finish(double* values, std::uint64_t* keys, std::uint64_t* counts) {
    using namespace samples;
    Worker combined;
    for (const Worker& w : workers) {
        combined.crossings += w.crossings;
        combined.eligible += w.eligible;
        for (int j = 0; j < bins; ++j)
            for (const auto& e : w.stratified[j]) retain(combined.stratified[j], per_bin, e);
        for (const auto& e : w.uniform) retain(combined.uniform, uniform_limit, e);
    }
    std::map<Key, double> selected;
    for (const auto& bucket : combined.stratified)
        selected.insert(bucket.begin(), bucket.end());
    // Sparse coverage in t must not discard a snapshot's available budget.
    std::sort(combined.uniform.begin(), combined.uniform.end());
    for (const auto& e : combined.uniform) {
        if (selected.size() >= uniform_limit) break;
        selected.insert(e);
    }
    int i = 0;
    for (const auto& e : selected) {
        keys[i] = e.first;
        values[i++] = e.second;
    }
    counts[0] = combined.crossings;
    counts[1] = combined.eligible;
    workers.clear();
    return i;
}
