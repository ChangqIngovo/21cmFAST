// Single-exposure counterpart of island_exposure.cpp.  All sums run in
// direction, distance order, irrespective of the requested OpenMP team size.
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <vector>

namespace {
constexpr int edges[] = {0, 1, 3, 6, 11, 17, 128};
constexpr int channels = 5;

// At a fixed stencil offset the periodic translation is a bijection. Each
// thread owns a disjoint group of source rows and hence disjoint destinations
// for this step. The barrier before changing offsets preserves update order.
template <class Visit>
inline void translate(int n, int off, int first, int last, const Visit &visit) {
    const int mask = n - 1;
    const int dx = off / (n * n), dy = off / n, dz = off & mask;
    for (int r = first; r < last; ++r) {
        const int row = (((r / n + dx) & mask) * n + ((r + dy) & mask)) * n;
        for (int z = 0; z < n; ++z)
            visit(r * n + z, row + ((z + dz) & mask));
    }
    #pragma omp barrier
}

// Only the prefix to j, the increment at j+1, and the two four-knot
// neighborhoods are needed. The absolute sums avoid cancellation in the
// neighborhood differences. The other 139 knots are never materialized.
struct Moments {
    double prefix[5], extra[5], window[2];

    void add(int k, int j, double y, double m, double source, double onset) {
        if (k <= j + 1) {
            double *v = k <= j ? prefix : extra;
            v[0] += y;
            v[1] += y * m;
            v[2] += y * (m == onset);
            v[3] += y * source;
            v[4] += y * source * m;
        }
        if (k > j - 4 && k <= j + 4) window[0] += y;
        if (k > j - 3 && k <= j + 5) window[1] += y;
    }

    void collapse(double *out, int j, double fraction) const {
        for (int step = 0; step <= 1; ++step) {
            const double f = (j + step) / 128.0;
            const double scale = step ? fraction : 1.0 - fraction;
            const auto get = [&](int c) {
                return prefix[c] + (step ? extra[c] : 0.0);
            };
            const double a = get(0) * f;
            out[0] += scale * std::max(a - get(1), 0.0);
            out[1] += scale * a;
            out[2] += scale * window[step] * f;
            out[3] += scale * std::max(get(3) * f - get(4), 0.0);
            out[4] += scale * get(2) * f;
        }
    }
};
}

extern "C" int exposure_at(int n, int length, int width, int layers, int threads,
    double exposure, const int *offsets, const double *weights, const double *density,
    const double *source, double *time, double *blocks) {
    if (n < 8 || n > 128 || (n & (n - 1)) || length < 1 || length > 128 ||
        width < 1 || width > 1536 || layers < 1 || layers > 48 ||
        threads < 1 || threads > 32 || !(exposure >= 0 && exposure <= 140.0 / 128))
        return 1;
    const int N = n * n * n;
    for (int i = 0; i < width * length; ++i)
        if (offsets[i] >= N || offsets[i] < -1) return 2;
    const int j = std::min(139, int(128 * exposure));
    const double fraction = 128 * exposure - j;
    try {
        std::vector<double> peak(N);
        {
            std::vector<double> top(N), bottom(N);
            #pragma omp parallel num_threads(threads)
            {
                const int id = omp_get_thread_num(), team = omp_get_num_threads();
                const int first = n * n * id / team, last = n * n * (id + 1) / team;
                for (int i = first * n; i < last * n; ++i)
                    time[i] = std::min(1.1, density[i] / (source[i] + 1.e-14));
                for (int layer = 0; layer < layers; ++layer) {
                    const int span = std::min(length, 1 + 2 * layer);
                    for (int i = first * n; i < last * n; ++i) {
                        top[i] = density[i];
                        bottom[i] = source[i];
                    }
                    #pragma omp barrier
                    for (int h = 0; h < width; ++h) {
                        for (int l = 0; l < span; ++l) {
                            const int off = offsets[h * length + l];
                            if (off < 0) break;
                            translate(n, off, first, last, [&](int i, int a) {
                                const double m = l ? peak[i] : time[i];
                                if (time[a] > m) {
                                    const double y = weights[h] * source[i];
                                    top[a] += m * y;
                                    bottom[a] += y;
                                }
                                peak[i] = std::max(m, time[a]);
                            });
                        }
                    }
                    for (int i = first * n; i < last * n; ++i)
                        time[i] = std::min(1.1, top[i] / (bottom[i] + 1.e-14));
                }
            }
        }
        // Recompute earlier maxima when entering a new band so only one
        // band's accumulator (12 doubles per cell) needs to be resident.
        std::vector<Moments> buf(N);
        #pragma omp parallel num_threads(threads)
        {
            const int id = omp_get_thread_num(), team = omp_get_num_threads();
            const int first = n * n * id / team, last = n * n * (id + 1) / team;
            for (int band = 0; band < 6 && edges[band] < length; ++band) {
                const int end = std::min(length, edges[band + 1]);
                for (int h = 0; h < width; ++h) {
                    for (int l = 0; l < end; ++l) {
                        const int off = offsets[h * length + l];
                        if (off < 0) break;
                        translate(n, off, first, last, [&](int i, int a) {
                            const double m = l ? peak[i] : time[i];
                            if (l >= edges[band]) {
                                const int k = 1 + int(128 * m);
                                if (k <= std::min(140, j + 5))
                                    buf[a].add(k, j, weights[h] * source[i], m, source[i], time[i]);
                            }
                            peak[i] = std::max(m, time[a]);
                        });
                    }
                }
                for (int i = first * n; i < last * n; ++i) {
                    buf[i].collapse(blocks + (band * N + i) * channels, j, fraction);
                    buf[i] = {};
                }
                #pragma omp barrier
            }
        }
    } catch (...) { return 3; }
    return 0;
}
