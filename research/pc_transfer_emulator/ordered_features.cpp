// Fixed-depth, donor-centred angular pooling over immutable site thresholds.
// A site's hidden state describes when it opens; no radiation grids are evolved.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <new>
#include <omp.h>

namespace {
constexpr int batches = 32;
struct Site { int batch; int rank; float through; };
struct Donor { int i; int batch; double through; };

inline void block(Donor& d, Site site, int rank) {
    if (site.batch < d.batch) return;
    const double t = site.rank < 0 ? site.through : rank > site.rank ? 1. : (rank < site.rank ? 0. : site.through);
    if (site.batch > d.batch) {
        d.batch = site.batch;
        d.through = t;
    } else {
        d.through *= t;
    }
    if (!d.through) { ++d.batch; d.through=1.; }
}
}

extern "C" int ordered_features(int n, int ranks, int threads, int layers,
    const int* starts, const int* offsets, const int* rank, const double* weights,
    const double* source, const double* atoms, const double* onset,
    double* neutral, double* escaped) {
    if (n < 2 || n > 128 || ranks < 1 || threads < 1 || layers < 1) return 1;
    const int cells=n*n*n;
    const int bins=std::max(batches,ranks);
    try {
        std::vector<Site> state(cells), next(cells);
        std::vector<float> hist(static_cast<size_t>(cells)*bins);
        std::vector<double> needed(cells), tails(threads*96);
        std::vector<int> coords(3*cells), wrap(2*n);
        for(int i=0;i<2*n;++i) wrap[i]=(i+n-n/2)%n;
        for(int i=0;i<cells;++i) {
            coords[3*i]=i/(n*n)+n/2; coords[3*i+1]=i/n%n+n/2; coords[3*i+2]=i%n+n/2;
            const double t=batches*onset[i];
            state[i]={int(std::floor(t)),-1,float(1.-(t-std::floor(t)))};
        }
        for(int layer=0;layer<layers;++layer) {
            for(int pass=0;pass<2;++pass) {
                std::fill(hist.begin(),hist.end(),0.f);
                std::fill(tails.begin(),tails.end(),0.);
                #pragma omp parallel num_threads(threads)
                {
                    const int tid=omp_get_thread_num();
                    const int begin=int((long long)cells*tid/omp_get_num_threads());
                    const int end=int((long long)cells*(tid+1)/omp_get_num_threads());
                    std::vector<Donor> live;
                    live.reserve(end-begin);
                    for(int dir=0;dir<96;++dir) {
                        live.clear();
                        for(int i=begin;i<end;++i) if(source[i]>0.) live.push_back({i,0,1.});
                        #pragma omp barrier
                        for(int j=starts[dir];j<starts[dir+1];++j) {
                            const int* delta=offsets+3*j;
                            const int r=rank[j];
                            size_t keep=0;
                            for(auto d:live) {
                                const int* p=coords.data()+3*d.i;
                                const int i=(wrap[p[0]+delta[0]]*n+wrap[p[1]+delta[1]])*n+wrap[p[2]+delta[2]];
                                const double volume=source[d.i]*weights[dir];
                                float* h=hist.data()+size_t(i)*bins;
                                if (pass==0) {
                                    h[d.batch]+=float(volume*d.through);
                                    if(d.batch+1<batches) h[d.batch+1]+=float(volume*(1.-d.through));
                                } else if (next[i].batch<batches && next[i].batch>=d.batch) {
                                    h[r]+=float(volume*(next[i].batch==d.batch ? d.through : 1.));
                                }
                                block(d,state[i],r);
                                if(d.batch<batches) live[keep++]=d;
                            }
                            live.resize(keep);
                            #pragma omp barrier
                        }
                        for(auto d:live) tails[tid*96+dir]+=source[d.i]*weights[dir]*(batches-d.batch-1.+d.through)/batches;
                    }
                }
                #pragma omp parallel for schedule(static) num_threads(threads)
                for(int i=0;i<cells;++i) {
                    const float* h=hist.data()+size_t(i)*bins;
                    if(pass==0) {
                        next[i]={batches,ranks,0.f};
                        double intensity=0., dose=0.;
                        const double need=atoms[i]*batches;
                        for(int j=0;j<batches;++j) {
                            intensity+=h[j];
                            if(next[i].batch==batches && dose+intensity>=need) {
                                next[i].batch=j;
                                needed[i]=need-dose;
                            }
                            dose+=intensity;
                        }
                        neutral[i]=std::clamp(1.-dose/need,0.,1.);
                    } else if(next[i].batch<batches) {
                        double left=needed[i];
                        for(int j=0;j<ranks;++j) {
                            if(h[j]>0. && left<=h[j]) {
                                next[i].rank=j;
                                next[i].through=float(std::clamp(1.-left/h[j],0.,1.));
                                break;
                            }
                            left-=h[j];
                        }
                    }
                }
            }
            state.swap(next);
        }
        *escaped=0.;
        for(double val:tails) *escaped+=val;
    } catch(const std::bad_alloc&) { return 2; }
    return 0;
}
