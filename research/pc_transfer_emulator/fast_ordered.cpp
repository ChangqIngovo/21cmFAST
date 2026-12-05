// Single-pass learned-feature stencil. The immutable field of opening
// batches supplies the evaluation point for each site's crossing histogram.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <new>
#include <omp.h>

namespace {
constexpr int batches=32;
constexpr int ranks=32;
struct Site { int batch, rank; float through; };
struct Donor { int index, batch; float through, rate; };
inline void block(Donor& d, Site site, int rank) {
    if (site.batch<d.batch) return;
    const float t = site.rank<0 ? site.through : rank>site.rank ? 1.f :
                                            (rank<site.rank ? 0.f : site.through);
    if (site.batch>d.batch) {
        d.batch=site.batch;
        d.through=t;
    } else {
        d.through*=t;
    }
    if (d.through==0.f) { ++d.batch; d.through=1.f; }
}
}

extern "C" int fast_ordered(int n, int threads, int layers,
    const int* starts, const int* offsets, const int* rank, const double* weights,
    const double* source, const double* atoms, const double* onset,
    double* neutral, double* escaped) {
    if(n<2 || n>128 || threads<1 || layers<1) return 1;
    const int cells=n*n*n;
    try {
        std::vector<Site> state(cells), next(cells);
        std::vector<float> hist(size_t(cells)*(ranks+batches));
        std::vector<double> tails(threads*96);
        std::vector<unsigned short> x(cells),y(cells),z(cells);
        std::vector<int> wx(2*n),wy(2*n),wz(2*n);
        for(int i=0;i<2*n;++i) {
            wz[i]=(i+n-n/2)%n; wy[i]=wz[i]*n; wx[i]=wy[i]*n;
        }
        for(int i=0;i<cells;++i) {
            x[i]=i/(n*n)+n/2; y[i]=i/n%n+n/2; z[i]=i%n+n/2;
            const double t=batches*onset[i];
            state[i]={int(std::floor(t)),-1,float(1.-(t-std::floor(t)))};
        }
        for(int layer=0;layer<layers;++layer) {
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
                    for(int i=begin;i<end;++i) {
                        if(source[i]>0.) live.push_back({i,0,1.f,float(source[i]*weights[dir])});
                    }
                    #pragma omp barrier
                    for(int j=starts[dir];j<starts[dir+1];++j) {
                        const int* delta=offsets+3*j;
                        const int r=rank[j];
                        float* arc=hist.data()+size_t(r+batches)*cells;
                        size_t keep=0;
                        for(auto d:live) {
                            const int a=d.index;
                            const int i=wx[x[a]+delta[0]]+wy[y[a]+delta[1]]+wz[z[a]+delta[2]];
                            float* h=hist.data()+i+size_t(d.batch)*cells;
                            *h += d.rate*d.through;
                            if(d.batch+1<batches && d.through<1.f)
                                h[cells]+=d.rate*(1.f-d.through);
                            const Site site=state[i];
                            if(site.batch==d.batch) arc[i]+=d.rate*d.through;
                            else if(site.batch>d.batch) arc[i]+=d.rate;
                            block(d,site,r);
                            if(d.batch<batches) live[keep++]=d;
                        }
                        live.resize(keep);
                        #pragma omp barrier
                    }
                    double tail=0.;
                    for(auto d:live) tail+=d.rate*(batches-d.batch-1.+d.through);
                    tails[tid*96+dir]=tail/batches;
                }
            }
            #pragma omp parallel for schedule(static) num_threads(threads)
            for(int i=0;i<cells;++i) {
                next[i]={batches,-1,0.f};
                double rate=0., dose=0.;
                const double threshold=batches*atoms[i];
                for(int b=0;b<batches;++b) {
                    rate+=hist[size_t(b)*cells+i];
                    if(next[i].batch==batches && dose+rate>=threshold) {
                        const double left=threshold-dose;
                        next[i]={b,-1,float(std::clamp(1.-left/rate,0.,1.))};
                        if(b==state[i].batch) {
                            double rest=left;
                            for(int h=0;h<ranks;++h) {
                                const float e=hist[size_t(h+batches)*cells+i];
                                if(e>0. && rest<=e) {
                                    next[i].rank=h;
                                    next[i].through=float(std::clamp(1.-rest/e,0.,1.));
                                    break;
                                }
                                rest-=e;
                            }
                        }
                    }
                    dose+=rate;
                }
                neutral[i]=std::clamp(1.-dose/threshold,0.,1.);
            }
            state.swap(next);
        }
        *escaped=0.;
        for(double val:tails) *escaped+=val;
    } catch(const std::bad_alloc&) {return 2;}
    return 0;
}
