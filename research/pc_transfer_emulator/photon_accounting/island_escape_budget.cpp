// Pool the photons that reach the end of each periodic path once its cells open.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <omp.h>
#include <cstdint>
#include <new>
#include <vector>

extern "C" int terminal_exposure(int n, int directions, int threads, int samples,
    const std::int32_t* start, const std::int32_t* offsets, const double* weights,
    const double* emitted, const double* onset, const double* epochs, double* escape, double* flux) {
    if (n < 1 || n > 128 || directions < 1 || samples < 1 || threads < 1 || threads > 32) return 1;
    try {
        const int count = n * n * n;
        std::vector<int> donors;
        for (int i = 0; i < count; ++i)
            if (emitted[i] > 0 && onset[i] < 1) donors.push_back(i);
        std::vector<double> totals(directions*samples), rates(directions*samples);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int d = 0; d < directions; ++d) {
            double* rays = totals.data() + d*samples;
            double* arriving = rates.data() + d*samples;
            for (int i : donors) {
                const int x = i / (n*n), y = i / n % n, z = i % n;
                double last_opening = onset[i];
                for (int j = start[d]; j < start[d+1] && last_opening < 1; ++j) {
                    int a = x + offsets[3*j], b = y + offsets[3*j+1], c = z + offsets[3*j+2];
                    if (a >= n) a -= n;
                    if (b >= n) b -= n;
                    if (c >= n) c -= n;
                    last_opening = std::max(last_opening, onset[(a*n+b)*n+c]);
                }
                for(int k=samples-1; k >= 0 && epochs[k] > last_opening; --k) {
                    rays[k] += emitted[i]*(epochs[k]-last_opening);
                    arriving[k] += emitted[i];
                }
            }
            for(int k=0; k<samples; ++k) {rays[k] *= weights[d]; arriving[k] *= weights[d];}
        }
        for(int k=0; k<samples; ++k) {
            escape[k] = 0; flux[k] = 0;
            for(int d=0; d<directions; ++d) {
                escape[k] += totals[d*samples+k];
                flux[k] += rates[d*samples+k];
            }
        }
    } catch (const std::bad_alloc&) { return 2; }
    return 0;
}

// During a pulse q each cell emits q*rate and contains H atoms.  The
// optically thick part max(q*rate-H,0) is affine beyond its threshold.
// Only energies where the finite-opacity correction is measurable need
// transcendental arithmetic.
extern "C" int local_surplus_curve(int cells, int samples, int threads, double depth,
                                   const double* rate, const double* atoms,
                                   const double* q, double* output) {
    if (cells <= 0 || samples <= 0 || threads <= 0 || threads > 32 || !(depth > 0))
        return 1;
    try {
        const int stride = samples + 1;
        std::vector<long double> gains(static_cast<size_t>(threads) * stride);
        std::vector<long double> offsets(gains.size()), partial(gains.size());
        #pragma omp parallel num_threads(threads)
        {
            const size_t base = static_cast<size_t>(omp_get_thread_num()) * stride;
            #pragma omp for schedule(static)
            for (int i = 0; i < cells; ++i) {
                if (rate[i] == 0) continue;
                const double h = atoms[i], r = rate[i];
                const int onset = std::upper_bound(q, q + samples, h/r) - q;
                gains[base + onset] += r;
                offsets[base + onset] += h;
                // At omitted energies the per-cell correction is at most exp(-36)/depth.
                const int begin = std::lower_bound(q, q + samples, (h - 36./depth)/r) - q;
                const int end = std::upper_bound(q + begin, q + samples, (h + 36./depth)/r) - q;
                for (int j = begin; j < end; ++j) {
                    const double p = q[j] * r;
                    const double correction = std::exp(-depth * std::abs(p-h))
                                              * (-std::expm1(-depth * std::min(p,h)));
                    partial[base + j] += std::log1p(correction) / depth;
                }
            }
        }
        long double gain = 0, intercept = 0;
        for (int j = 0; j < samples; ++j) {
            long double correction = 0;
            for (int i = 0; i < threads; ++i) {
                const size_t k = static_cast<size_t>(i) * stride + j;
                gain += gains[k];
                intercept += offsets[k];
                correction += partial[k];
            }
            output[j] = static_cast<double>((q[j] * gain - intercept + correction)/cells);
        }
        return 0;
    } catch (const std::bad_alloc&) { return 2; }
}
