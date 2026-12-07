// Ordinal arrival of an angular contribution within one exposure batch.
// Histograms use a fixed order of direction and distance at all thread counts.
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

struct DonorState {
    int index;
    int blocker;
    int bin;
    double latest;
};

extern "C" int arrival_ranks(
    int n, int selected, int bins, int threads, const int* indices, const double* source,
    const double* atoms, const double* onset, const int* starts, const int* offsets,
    const double* weights, const int* first, const int* chord, double* result) {
    if (n < 8 || n > 128 || bins < 1 || bins > 96 || threads < 1 || selected < 0) return 1;
    const int cells = n*n*n;
    try {
        std::vector<float> histogram(static_cast<std::size_t>(cells)*bins);
        std::vector<int> row(cells, -1), wrap(2*n);
        std::vector<unsigned short> xx(cells), yy(cells), zz(cells);
        for (int i=0; i<selected; ++i) row[indices[i]] = i;
        for (int j=0; j<2*n; ++j) wrap[j] = (j+n-n/2)%n;
        for (int i=0; i<cells; ++i) {
            xx[i]=i/(n*n)+n/2; yy[i]=i/n%n+n/2; zz[i]=i%n+n/2;
        }
        const int workers = std::min(threads, cells);
        std::vector<std::vector<DonorState>> pools(workers);
        for (auto& pool : pools) pool.reserve((cells+workers-1)/workers+1);
        for (int pass=0; pass<2; ++pass) {
            #pragma omp parallel num_threads(workers)
            {
                const int tid = omp_get_thread_num(), team = omp_get_num_threads();
                auto& live = pools[tid];
                const int begin = static_cast<long long>(cells)*tid/team;
                const int end = static_cast<long long>(cells)*(tid+1)/team;
                for (int d=0; d<96; ++d) {
                    live.clear();
                    for (int i=begin; i<end; ++i) {
                        if (source[i]<=0. || onset[i]>=1.) continue;
                        live.push_back({i,i,first[d],onset[i]});
                        if (pass==0) histogram[static_cast<std::size_t>(i)*bins+first[d]]
                            += source[i]*weights[d];
                    }
                    #pragma omp barrier
                    for (int j=starts[d]; j<starts[d+1]; ++j) {
                        const int* shift = offsets+3*j;
                        const int near_far = j-starts[d] < 4 ? 0 : 1;
                        std::size_t retained = 0;
                        // At fixed (d,j) the periodic donor-to-receiver map is bijective.
                        for (auto state : live) {
                            const int i = state.index;
                            const int receiver = (wrap[xx[i]+shift[0]]*n
                                + wrap[yy[i]+shift[1]])*n + wrap[zz[i]+shift[2]];
                            const double incoming = source[i]*weights[d];
                            const double next = onset[receiver];
                            if (pass == 0) {
                                if (state.latest < next && next < 1.)
                                    histogram[static_cast<std::size_t>(receiver)*bins+chord[j]] += incoming;
                            } else if (row[receiver] >= 0) {
                                const float* h = histogram.data()+static_cast<std::size_t>(state.blocker)*bins;
                                const double hi=h[state.bin], lo=state.bin ? h[state.bin-1] : 0.;
                                const double tick=32.*state.latest, fraction=tick-std::floor(tick);
                                const double transmitted = hi==lo ? double(lo>=fraction)
                                    : std::clamp((hi-fraction)/(hi-lo),0.,1.);
                                const double scaled = incoming/atoms[receiver];
                                const double dose = scaled*(1.-state.latest);
                                const double rank = .5*(hi+lo)-.5;
                                double* r = result+static_cast<std::size_t>(row[receiver])*8+near_far;
                                r[0] += dose;
                                r[2] += scaled*(transmitted-1.+fraction)/32.;
                                r[4] += scaled*rank/32.;
                                r[6] += dose*rank;
                            }
                            if (next >= 1.) continue;
                            if (next > state.latest) {
                                state.latest=next; state.blocker=receiver; state.bin=chord[j];
                            }
                            live[retained++] = state;
                        }
                        live.resize(retained);
                        #pragma omp barrier
                    }
                }
            }
            if (pass==0) {
                #pragma omp parallel for schedule(static) num_threads(workers)
                for (int i=0; i<cells; ++i) {
                    float* h=histogram.data()+static_cast<std::size_t>(i)*bins;
                    for (int j=1; j<bins; ++j) h[j]+=h[j-1];
                    const double total=h[bins-1];
                    if (total>0.) for (int j=0; j<bins; ++j) h[j]/=total;
                }
            }
        }
    } catch (const std::bad_alloc&) {return 2;}
    return 0;
}
