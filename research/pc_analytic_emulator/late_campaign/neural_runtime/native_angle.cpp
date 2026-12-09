// Fixed angular onset descriptors for the native-field network.
// Different direction groups deposit into private grids. The ordered reduction
// uses the same groups for every thread count. The input onset stays read-only.
#include "native_angle_prefix.hpp"

#include <omp.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

extern "C" int native_angles(int n, int ndir, int depth, int threads,
    const int32_t* start, const int32_t* offset, const double* weight,
    const double* source, const double* atoms, double* current,
    double near_gain, double far_gain, double* near, double* far, double* escape) {
    if (n < 8 || n > 128 || (ndir != 96 && ndir != 384 && ndir != 1536) ||
        depth < 1 || threads < 1 || threads > 32) return 1;
    constexpr int groups = 32;
    const int count = n*n*n;
    const bool radix_two = (n & (n - 1)) == 0;
    // Independent masked shifts give periodic coordinates on a binary grid
    // without three indexed wrap-table loads in the inner donor loop.
    const int zmask=n-1, ymask=(n-1)*n, xmask=(n-1)*n*n;
    const size_t N = static_cast<size_t>(count);
    bool local_only = true;
    for (int i=0; i<count; ++i) {
        if (source[i] > atoms[i] || (source[i] > 0. && current[i] < 1.)) {
            local_only = false;
            break;
        }
    }
    if (local_only) {
        std::fill(near, near+N, 0.);
        std::fill(far, far+N, 0.);
        std::fill(current, current+N, 1.);
        *escape = 0.;
        return 0;
    }
    try {
        std::vector<double> partial(4*N*groups), escaped(groups);
        std::vector<int> wrap(2*n);
        for (int i = 0; i < 2*n; ++i) wrap[i] = (i + n-n/2) % n;
        std::vector<unsigned short> xx(N), yy(N), zz(N);
        for (int i=0; i<count; ++i) {
            xx[i]=i/(n*n)+n/2; yy[i]=i/n%n+n/2; zz[i]=i%n+n/2;
        }
        std::vector<int> active;
        active.reserve(count);
        // The original quadratures retain their exact per-ray summation order.
        const bool share_prefixes = ndir == 1536 && radix_two;
        std::array<std::vector<angular_prefix::Segment>,groups> paths;
        if (share_prefixes) {
            for (int g=0; g<groups; ++g) {
                std::vector<int> rays;
                for (int d=g*ndir/groups; d<(g+1)*ndir/groups; ++d) rays.push_back(d);
                angular_prefix::build(paths[g],rays,0,start,offset,weight);
            }
        }
        for (int layer = 0; layer < depth; ++layer) {
            active.clear();
            for (int i = 0; i < count; ++i)
                if (source[i] > 0. && current[i] < 1.) active.push_back(i);
            if (active.empty()) {
                std::fill(near, near+N, 0.); std::fill(far, far+N, 0.);
                *escape = 0.;
                bool changed = false;
                for (int i=0; i<count; ++i) {
                    const double next = (source[i]>=atoms[i]) ? atoms[i]/source[i] : 1.;
                    changed |= next != current[i];
                    current[i]=next;
                }
                if (!changed) break;
                continue;
            }
            int allocation_failed = 0;
            #pragma omp parallel num_threads(threads) reduction(|:allocation_failed)
            {
                std::vector<int> donors;
                std::vector<double> arrival;
                if (!share_prefixes) {
                    try { donors.reserve(active.size()); arrival.resize(N); }
                    catch (const std::bad_alloc&) { allocation_failed = 1; }
                }
                #pragma omp for schedule(static)
                for (int g = 0; g < groups; ++g) {
                    if (allocation_failed) continue;
                    double* close = partial.data() + g*4*N;
                    double* distant = close + N;
                    double* rate = distant + N;
                    double* dose = rate + N;
                    std::fill(close, close + 4*N, 0.);
                    double tail = 0.;
                    if (share_prefixes) {
                        angular_prefix::Exposure wave{paths[g],offset,current,source,close,distant,rate,dose,
                                                       n,xmask,ymask,zmask,near_gain,far_gain};
                        try {
                            std::vector<angular_prefix::Donor> state;
                            state.reserve(active.size());
                            for (int i : active) state.push_back({i,current[i]});
                            wave.deposit(0,state);
                            escaped[g] = wave.escape;
                        } catch (const std::bad_alloc&) {
                            allocation_failed = 1;
                        }
                        continue;
                    }
                    for (int d = g*ndir/groups; d < (g+1)*ndir/groups; ++d) {
                        donors.assign(active.begin(),active.end());
                        for (int i : donors) arrival[i] = current[i];
                        for (int j=start[d]; j<start[d+1] && !donors.empty(); ++j) {
                            const int32_t* shift = offset + 3*j;
                            const int dx = shift[0]*n*n, dy = shift[1]*n, dz = shift[2];
                            const bool nearby = j-start[d] < 4;
                            double* pooled = nearby ? close : distant;
                            const double gain = nearby ? near_gain : far_gain;
                            size_t keep = 0;
                            for (int i : donors) {
                                const int target = radix_two
                                    ? (((i+dx)&xmask) | ((i+dy)&ymask) | ((i+dz)&zmask))
                                    : (wrap[xx[i]+shift[0]]*n + wrap[yy[i]+shift[1]])*n
                                      + wrap[zz[i]+shift[2]];
                                const double t = arrival[i], end = current[target];
                                const double intensity = source[i]*weight[d];
                                pooled[target] += intensity*(1.-t);
                                if (end > t) {
                                    rate[target] += gain*intensity;
                                    dose[target] += gain*intensity*(end-t);
                                }
                                arrival[i] = std::max(t,end);
                                if (arrival[i] < 1.) donors[keep++] = i;
                            }
                            donors.resize(keep);
                        }
                        for (int i : donors) tail += source[i]*weight[d]*(1.-arrival[i]);
                    }
                    escaped[g] = tail;
                }
            }
            if (allocation_failed) return 2;
            *escape = 0.;
            for (double part : escaped) *escape += part;
            int changed = 0;
            #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:changed)
            for (int i=0; i<count; ++i) {
                double a=0., b=0., rate=source[i], dose=source[i]*current[i];
                for (int g=0; g<groups; ++g) {
                    const double* p = partial.data() + i + g*4*N;
                    a+=p[0]; b+=p[N]; rate+=p[2*N]; dose+=p[3*N];
                }
                near[i]=a; far[i]=b;
                const double next = (source[i] + near_gain*a + far_gain*b < atoms[i] || rate<=0.)
                    ? 1. : std::clamp(current[i]+(atoms[i]-dose)/rate,0.,1.);
                changed |= next != current[i];
                current[i] = next;
            }
            if (!changed) break;
        }
    } catch (const std::bad_alloc&) { return 2; }
    return 0;
}
