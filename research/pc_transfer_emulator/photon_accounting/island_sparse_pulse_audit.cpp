// Approximate 32-pulse transport for offline labels. Active characteristics are
// scheduled by their physical crossing distance on the folded source domain.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
struct Packet {
    int donor, step, target;
    double photons;
};
struct Buckets {
    std::vector<std::vector<Packet>> bins;
    std::size_t reserved = 0, limit;
    explicit Buckets(int count, std::size_t bytes) : bins(count), limit(bytes / sizeof(Packet)) {}
    void add(int bin, Packet packet) {
        auto& v = bins[bin];
        if (v.size() == v.capacity()) {
            const auto next = std::max<std::size_t>(4, v.size() + (v.size() + 1) / 2);
            // A reallocation briefly holds both buffers. Also account for
            // packets in a bucket currently being processed.
            if (next > limit - reserved)
                throw std::length_error("packet memory");
            reserved -= v.capacity();
            v.reserve(next);
            reserved += v.capacity();
        }
        v.push_back(packet);
    }
};
double used(double photons, double atoms, double depth) {
    if (photons <= 0 || atoms <= 0 || depth <= 0)
        return 0;
    const double small = std::min(photons, atoms);
    const double a = depth * small, b = depth * std::max(photons, atoms);
    // Bound the exponentially small finite-opacity correction in this branch.
    if (b - a > 40 && b > 40)
        return small;
    const double absorption =
        a < .5
            ? -std::log1p(-std::expm1(-a) * std::expm1(-b)) / depth
            : small - std::log1p(std::exp(-depth * std::abs(photons - atoms)) * (-std::expm1(-a))) /
                          depth;
    return std::clamp(absorption, 0.0, small);
}
}  // namespace

extern "C" int sparse_pulse_audit(int n, int directions, int doses, int first_dose, int stop_dose,
                                  int nbins, std::uint64_t packet_bytes, double opacity,
                                  const std::int32_t* starts, const std::int32_t* offsets,
                                  const std::int32_t* bins, const double* chord,
                                  const double* weight, const double* source, const double* atoms,
                                  double* h, double* totals, double* escaped, double* pending,
                                  double* residual) {
    if (n < 2 || n > 128 || directions <= 0 || doses < 1 || first_dose < 0 ||
        first_dose >= stop_dose || stop_dose > doses || nbins < 1 || !(opacity > 0))
        return 1;
    try {
        const int count = n * n * n;
        std::vector<int> end(starts[directions]), x(count), y(count), z(count), touched;
        std::vector<double> incident(count), depths(count), survival(count), column(count),
            transmitted(count);
        long double total = 0.0L;
        for (int i = 0; i < count; ++i) {
            total += source[i];
            x[i] = i / (n * n);
            y[i] = (i / n) % n;
            z[i] = i % n;
        }
        for (int d = 0; d < directions; ++d)
            std::fill(end.begin() + starts[d], end.begin() + starts[d + 1], starts[d + 1]);
        Buckets events(nbins, packet_bytes);
        double edge = totals[0];
        double discarded = totals[1];
        for (int k = first_dose; k < stop_dose; ++k) {
            auto dispatch = [&](int donor, int step, double photons) {
                const int last = end[step];
                for (; step < last; ++step) {
                    int a = x[donor] + offsets[3 * step], b = y[donor] + offsets[3 * step + 1],
                        c = z[donor] + offsets[3 * step + 2];
                    if (a >= n)
                        a -= n;
                    if (b >= n)
                        b -= n;
                    if (c >= n)
                        c -= n;
                    const int target = (a * n + b) * n + c;
                    if (h[target] * opacity * chord[step] <= 1e-14)
                        continue;
                    events.add(bins[step], {donor, step, target, photons});
                    return;
                }
                edge += photons;
            };
            for (int i = 0; i < count; ++i) {
                const double pulse = source[i] / doses;
                if (pulse == 0)
                    continue;
                if (.5 * opacity * (h[i] - pulse) > 36) {
                    // All of the local pulse fits in an optically thick donor.
                    h[i] -= pulse;
                    continue;
                }
                for (int d = 0; d < directions; ++d)
                    dispatch(i, starts[d], pulse * weight[d]);
            }
            for (auto& bucket : events.bins) {
                // Neighbouring short chords may share one distance bucket.
                // Process their next visits after all current arrivals.
                while (!bucket.empty()) {
                    std::vector<Packet> active;
                    active.swap(bucket);
                    touched.clear();
                    for (const auto& p : active) {
                        const int i = p.target;
                        if (incident[i] == 0)
                            touched.push_back(i);
                        incident[i] += p.photons;
                        depths[i] += p.photons * opacity * chord[p.step];
                    }
                    for (int i : touched) {
                        const double depth = depths[i] / incident[i];
                        const double absorbed = used(incident[i], h[i], depth);
                        survival[i] = std::max(0., (incident[i] - absorbed) / incident[i]);
                        column[i] = survival[i] > 0 ? -std::log(survival[i]) / depth : 0.;
                        h[i] = std::max(0., h[i] - absorbed);
                        transmitted[i] = 0.;
                    }
                    for (auto& p : active) {
                        const int i = p.target;
                        p.photons *=
                            survival[i] > 0 ? std::exp(-opacity * chord[p.step] * column[i]) : 0.;
                        transmitted[i] += p.photons;
                    }
                    for (int i : touched) {
                        const double remaining = incident[i] * survival[i];
                        if (transmitted[i] > 0)
                            survival[i] = remaining / transmitted[i];
                        else {
                            survival[i] = 0.;
                            discarded += remaining;
                        }
                    }
                    for (const auto& p : active) {
                        const double photons = p.photons * survival[p.target];
                        if (photons < 1.e-20)
                            discarded += photons;
                        else if (p.step + 1 == end[p.step])
                            edge += photons;
                        else
                            dispatch(p.donor, p.step + 1, photons);
                    }
                    for (int i : touched)
                        incident[i] = depths[i] = 0.;
                    events.reserved -= active.capacity();
                }
            }
            const long double emitted = (k + 1) * total / doses;
            long double absorbed = 0.;
            for (int i = 0; i < count; ++i)
                absorbed += atoms[i] - h[i];
            escaped[k] = edge / count;
            pending[k] = discarded / count;
            residual[k] = static_cast<double>(std::abs(emitted - absorbed - edge - discarded) /
                                              (emitted > 0 ? emitted : 1.L));
        }
        totals[0] = edge;
        totals[1] = discarded;
    } catch (const std::bad_alloc&) {
        return 2;
    } catch (const std::length_error&) {
        return 2;
    }
    return 0;
}
