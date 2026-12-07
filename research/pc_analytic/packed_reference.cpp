// Optional packed implementation of the 96-direction finite-opacity teacher.
// Compile this translation unit separately from the stock library. Including
// the stock source leaves its byte hash and its campaign provenance untouched.
#include "transport_kernel.cpp"
#include <cfloat>
#include <cstring>
#include <stdexcept>

// Alternative feature extractors share the same periodic propagation order.
#ifndef PC_PACKED_COLLISION
#define PC_PACKED_COLLISION(photons, atoms, depth) absorption(photons, atoms, depth)
#endif

namespace packed_reference {
using Bits = std::uint64_t;
constexpr int Directions = 96;
constexpr int Batches = 32;

long double absorption(long double photons, long double atoms, long double k) {
    if (photons <= 0 || atoms <= 0 || k <= 0 || LDBL_MANT_DIG != 64)
        return absorbed(photons, atoms, k);
    const auto small = std::min(photons, atoms);
    const auto a = k * small;
    if (a >= 0.5L) {
        // The correction is below half an x87 ulp of small.
        if (k * std::abs(photons - atoms) >= 64.L) return small;
        return absorbed(photons, atoms, k);
    }
    const auto b = k * std::max(photons, atoms);
    // For b >= 46, -expm1(-b) rounds to precisely one in x87 precision.
    const long double fb = b >= 46.L ? 1.L : -std::expm1(-b);
    const long double value = a < 0x1p-67L ? (a * fb) / k
                                           : -std::log1p(std::expm1(-a) * fb) / k;
    return std::min(small, std::max(0.L, value));
}

struct Crossing {
    int ray;
    std::array<int, 3> offset;
    bool escape;
};
struct Event {
    double depth = 0.;
    std::vector<Crossing> faces;
};

std::vector<Event> timeline(int n, const double* vectors, double opacity) {
    struct Trace {
        std::array<double, 3> next{};
        std::array<int, 3> offset{};
        double last = 0.;
        bool escaped = false;
    };
    std::array<Trace, Directions> rays{};
    for (int d = 0; d < Directions; ++d) {
        for (int a = 0; a < 3; ++a) {
            double speed = std::abs(vectors[3*d+a]);
            rays[d].next[a] = speed > 1e-15 ? .5 / speed : INFINITY;
        }
    }
    std::vector<Event> events;
    for (;;) {
        double distance = INFINITY;
        for (const auto& ray : rays) {
            if (!ray.escaped) distance = std::min(distance, *std::min_element(ray.next.begin(), ray.next.end()));
        }
        if (!std::isfinite(distance)) return events;
        Event event;
        const double epsilon = 128*DBL_EPSILON*std::max(distance, 1.);
        for (int d = 0; d < Directions; ++d) {
            auto& ray = rays[d];
            if (ray.escaped) continue;
            Crossing face{d, ray.offset, false};
            bool crosses = false;
            for (int a = 0; a < 3; ++a) {
                if (ray.next[a] > distance + epsilon) continue;
                crosses = true;
                double v = vectors[3*d+a];
                ray.offset[a] += v > 0 ? 1 : -1;
                ray.next[a] += 1./std::abs(v);
                face.escape |= ray.offset[a] < -n/2 || ray.offset[a] > n/2-1;
            }
            if (!crosses) continue;
            const double depth = opacity*(distance - ray.last);
            if (!event.faces.empty() && std::abs(depth-event.depth) > 1e-12*std::max(event.depth, depth))
                throw std::runtime_error("Quadrature contains unequal simultaneous chords");
            if (event.faces.empty()) event.depth = depth;
            event.faces.push_back(face);
            ray.last = distance;
            ray.escaped = face.escape;
        }
        events.push_back(std::move(event));
    }
}

int first_bit(Bits mask) { return __builtin_ctzll(mask); }
int before_bit(Bits mask, Bits bit) { return __builtin_popcountll(mask & (bit-1)); }

// Flux is either zero, the original donor flux or the double value produced
// after partial absorption. Only the third case needs a stored number.
struct Tile {
    Bits partial = 0;
    std::vector<double> values;
};

struct Rays {
    int n, wrap, chunks, rows;
    size_t tiles_per_ray;
    const double *source, *weights;
    double fraction;
    std::vector<Bits> emitting, alive;
    std::vector<Tile> tiles;

    Rays(int side, const double* src, const double* w)
        : n(side), wrap(n-1), chunks((n+63)/64), rows(n*n), tiles_per_ray((size_t)rows*chunks),
          source(src), weights(w), fraction(0), emitting(tiles_per_ray),
          alive(tiles_per_ray*Directions), tiles(alive.size()) {
        for (int i = 0; i < rows*n; ++i) {
            if (source[i] > 0) emitting[(i/n)*chunks + (i%n)/64] |= Bits(1) << ((i%n)&63);
        }
    }
    size_t row_start(int d, int row) const { return (size_t)d*tiles_per_ray + row*chunks; }
    double original(int d, int cell) const { return (weights[d]*source[cell])*fraction; }
    void reset(double dose, int threads) {
        fraction = dose;
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int d = 0; d < Directions; ++d) {
            auto start = row_start(d, 0);
            std::copy(emitting.begin(), emitting.end(), alive.begin()+start);
            for (size_t i = start; i < start+tiles_per_ray; ++i) {
                tiles[i].partial = 0;
                tiles[i].values.clear();
            }
        }
    }
    Bits align(const Bits* words, int begin) const {
        const int z = begin & wrap;
        if (n < 64) return z ? (words[0] >> z) | (words[0] << (n-z)) : words[0];
        const int h = z >> 6, shift = z & 63;
        return shift ? (words[h] >> shift) | (words[(h+1)%chunks] << (64-shift)) : words[h];
    }
    double flux(int d, int row, int z) const {
        Bits bit = Bits(1) << (z&63);
        const auto& tile = tiles[row_start(d, row)+(z>>6)];
        return tile.partial & bit ? tile.values[before_bit(tile.partial, bit)] : original(d, row*n+z);
    }
    long double total(int d) const {
        long double sum = 0.;
        for (int row = 0; row < rows; ++row) {
            for (int h = 0; h < chunks; ++h) {
                for (Bits bits = alive[row_start(d,row)+h]; bits; bits &= bits-1)
                    sum += flux(d, row, 64*h+first_bit(bits));
            }
        }
        return sum;
    }
    long double update(int d, int row, int h, Bits active, int shift, const long double* survival) {
        auto index = row_start(d, row)+h;
        auto& tile = tiles[index];
        Bits prior_mask = tile.partial, next_mask = prior_mask;
        double updated[64];
        long double used = 0.;
        for (Bits bits = active; bits; bits &= bits-1) {
            const Bits bit = bits & -bits;
            const int k = first_bit(bits), z = 64*h+k;
            const auto initial = original(d, row*n+z);
            const double prior = prior_mask & bit ? tile.values[before_bit(prior_mask, bit)] : initial;
            const double next = static_cast<double>(prior*survival[(z+shift)&wrap]);
            used += static_cast<long double>(prior)-next;
            updated[k] = next;
            if (next == 0.) {
                alive[index] &= ~bit;
                next_mask &= ~bit;
            } else if (next != initial) {
                next_mask |= bit;
            }
        }
        if (next_mask == prior_mask) {
            for (Bits bits = active & next_mask; bits; bits &= bits-1) {
                const Bits bit = bits & -bits;
                tile.values[before_bit(prior_mask, bit)] = updated[first_bit(bit)];
            }
        } else {
            double packed[64];
            int size = 0;
            for (Bits bits = next_mask; bits; bits &= bits-1) {
                const Bits bit = bits & -bits;
                packed[size++] = active & bit ? updated[first_bit(bit)] : tile.values[before_bit(prior_mask, bit)];
            }
            tile.values.assign(packed, packed+size);
            tile.partial = next_mask;
        }
        return used;
    }
};

void apply(const Event& event, Rays& rays, const double* capacity, double* ions,
           std::vector<Bits>& neutral, std::vector<long double>& absorbed_per_plane, int threads) {
    const int n = rays.n, wrap = rays.wrap, chunks = rays.chunks, plane = n*n;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<long double> incident(plane), survival(plane);
        std::vector<int> touched;
        touched.reserve(plane);
        #pragma omp for schedule(static)
        for (int x = 0; x < n; ++x) {
            touched.clear();
            for (const auto& face : event.faces) {
                const int source_x = (x-face.offset[0]) & wrap;
                for (int y = 0; y < n; ++y) {
                    const int row = source_x*n + ((y-face.offset[1]) & wrap);
                    const auto* live = &rays.alive[rays.row_start(face.ray, row)];
                    for (int h = 0; h < chunks; ++h) {
                        Bits bits = neutral[(x*n+y)*chunks+h];
                        if (!bits) continue;
                        bits &= rays.align(live, 64*h-face.offset[2]);
                        for (; bits; bits &= bits-1) {
                            int z = 64*h+first_bit(bits), pos = y*n+z;
                            if (incident[pos] == 0.) touched.push_back(pos);
                            incident[pos] += rays.flux(face.ray, row, (z-face.offset[2]) & wrap);
                        }
                    }
                }
            }
            for (int pos : touched) {
                int cell = x*plane+pos;
                auto photons = incident[pos];
                auto used = PC_PACKED_COLLISION(photons, std::max(0., capacity[cell]-ions[cell]), event.depth);
                ions[cell] = std::min(capacity[cell], static_cast<double>(ions[cell]+used));
                survival[pos] = (photons-used)/photons;
                incident[pos] = 0.;
            }
            long double consumed = 0.;
            for (const auto& face : event.faces) {
                const int sx = (x-face.offset[0]) & wrap;
                for (int sy = 0; sy < n; ++sy) {
                    const int row = sx*n+sy, y = (sy+face.offset[1]) & wrap;
                    const auto* targets = &neutral[(x*n+y)*chunks];
                    for (int h = 0; h < chunks; ++h) {
                        Bits active = rays.alive[rays.row_start(face.ray,row)+h] & rays.align(targets, 64*h+face.offset[2]);
                        if (active) consumed += rays.update(face.ray, row, h, active, face.offset[2], &survival[y*n]);
                    }
                }
            }
            absorbed_per_plane[x] = consumed;
            for (int pos : touched) {
                int cell = x*plane+pos, z = pos%n;
                if (ions[cell] >= capacity[cell]) neutral[(cell/n)*chunks+z/64] &= ~(Bits(1) << (z&63));
            }
        }
    }
}
}

extern "C" int pc_packed_reference(int n, int threads, const double* source, const double* weights,
        const double* capacity, const double* directions, double opacity, double tolerance,
        double* ions, long double* unresolved, double* escaped, int* crossings) {
    using namespace packed_reference;
    if (n < 4 || n > 128 || (n & (n-1))) return 1;
    try {
        const int cells = n*n*n;
        const auto total = fixed_block_total((std::int64_t)cells*Directions, threads,
                    [&](std::int64_t i) { return weights[i/cells]*source[i%cells]; });
        const auto atoms = fixed_block_total(cells, threads, [&](std::int64_t i) { return capacity[i]; });
        const auto tolerance_per_batch = tolerance*std::min(total, atoms)/Batches;
        const auto events = timeline(n, directions, opacity);
        Rays rays(n, source, weights);
        std::vector<Bits> neutral(rays.tiles_per_ray);
        for (int i = 0; i < cells; ++i)
            if (capacity[i] > ions[i]) neutral[(i/n)*rays.chunks+(i%n)/64] |= Bits(1) << ((i%n)&63);
        std::vector<long double> absorbed_per_plane(n);
        for (int b = 0; b < Batches; ++b) {
            const double fraction = b == Batches-1 ? 1.-double(b)/Batches : 1./Batches;
            rays.reset(fraction, threads);
            auto live = total*fraction;
            std::array<bool, Directions> done{};
            for (const auto& e : events) {
                // Loss estimates only trigger the inventory scan. Termination
                // always uses the explicitly reduced surviving ray inventory.
                if (live <= tolerance_per_batch*1.1L+1e-20L) {
                    std::array<long double, Directions> totals{};
                    #pragma omp parallel for num_threads(threads)
                    for (int d = 0; d < Directions; ++d) if (!done[d]) totals[d] = rays.total(d);
                    live = 0.;
                    for (auto value : totals) live += value;
                    if (live <= tolerance_per_batch) { *unresolved += live; break; }
                }
                apply(e, rays, capacity, ions, neutral, absorbed_per_plane, threads);
                for (auto value : absorbed_per_plane) live -= value;
                std::array<long double, Directions> escaped_now{};
                #pragma omp parallel for num_threads(threads)
                for (size_t j = 0; j < e.faces.size(); ++j) {
                    const auto& face = e.faces[j];
                    if (face.escape) escaped_now[face.ray] = rays.total(face.ray);
                }
                for (const auto& face : e.faces) if (face.escape) {
                    live -= escaped_now[face.ray];
                    escaped[face.ray] += static_cast<double>(escaped_now[face.ray]);
                    done[face.ray] = true;
                }
                ++*crossings;
            }
        }
        return 0;
    } catch (const std::exception&) { return 2; }
}
