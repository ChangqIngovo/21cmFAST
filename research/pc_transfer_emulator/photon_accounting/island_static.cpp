// Static directional feature maps. Each layer reads the same normalized
// native sources and the previous onset estimate. No propagated intensities,
// dose histories or neutral fractions enter the network.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

namespace {
constexpr int lanes = 16;
constexpr int channels = 8;
constexpr int tile = 2048;

// A periodic spatial shift is a permutation. Divide each row into two
// contiguous segments so that all inner loops can be vectorized.
template<bool readout>
void pool(int n, int first, int limit, const int* starts, const int* offsets,
          const double* weights, const float* s, const float* t, int span, float* f) {
    const int N=n*n*n;
    const int rows=std::min(tile/n,n*n);
    const int mask=n-1;
    alignas(64) float peaks[tile];
    for(int h=first;h<limit;++h) {
        const float w=weights[h];
        const int stop=std::min(starts[h]+span,starts[h+1]);
        for(int row=0; row<n*n; row+=rows) {
            std::copy_n(t+row*n,rows*n,peaks);
            for(int j=starts[h]; j<stop; ++j) {
                const int dx=offsets[3*j],dy=offsets[3*j+1],dz=offsets[3*j+2];
                const int depth=j-starts[h];
                for(int r=row;r<row+rows;++r){
                    const int dest=(((r/n+dx)&mask)*n+((r+dy)&mask))*n;
                    for(int part=0;part<2;++part){
                        const int lo=part?n-dz:0,hi=part?n:n-dz;
                        const int start=dest+dz-part*n;
                        #pragma omp simd
                        for(int z=lo;z<hi;++z){
                            const int k=(r-row)*n+z;
                            const int a=start+z;
                            const float m=peaks[k], th=t[a];
                            const float flux=w*s[r*n+z];
                            if constexpr (readout) {
                                const float gain=flux*std::max(1.f-m,0.f);
                                f[a]+=gain;
                                f[N+a]+=(m<1.f?flux:0.f);
                                f[2*N+a]+=flux*std::max(.96875f-m,0.f);
                                f[3*N+a]+=flux*std::max(1.03125f-m,0.f);
                                f[4*N+a]+=(depth<6?gain:0.f);
                                f[5*N+a]+=(m==t[r*n+z]?gain:0.f);
                                f[6*N+a]+=gain*gain;
                            } else {
                                const float v=(th>m?flux:0.f);
                                f[a]+=v;
                                f[N+a]+=v*m;
                            }
                            peaks[k]=std::max(m,th);
                        }
                    }
                }
            }
            if constexpr (readout) {
                for(int k=0;k<rows*n;++k)
                    f[7*N+row*n+k]+=w*s[row*n+k]*std::max(1.f-peaks[k],0.f);
            }
        }
    }
}
}

extern "C" int static_features(int n, int nd, int threads, int layers,
    const int* spans,const int* starts,const int* offsets,const double* weights,
    const float* d,const float* s,float* t,float* result,double* history) {
    if(n<8 || n>128 || (n&(n-1)) || nd<1 || nd>1536 ||
       threads<1 || threads>32 || layers<1 || layers>96) return -1;
    const int N=n*n*n;
    try {
        std::vector<float> sums(2*lanes*N);
        for(int i=0;i<N;++i)t[i]=std::min(1.1f,d[i]/(s[i]+1.e-15f));
        int used=0;
        for(int it=0;it<layers;++it) {
            std::fill(sums.begin(),sums.end(),0.f);
            #pragma omp parallel for num_threads(threads) schedule(static)
            for(int h=0;h<lanes;++h)
                pool<false>(n,h*nd/lanes,(h+1)*nd/lanes,starts,offsets,weights,
                            s,t,spans[it],sums.data()+h*2*N);
            double delta=0;
            for(int i=0;i<N;++i) {
                double num=d[i],den=s[i];
                for(int h=0;h<lanes;++h){
                    den+=sums[2*h*N+i];
                    num+=sums[(2*h+1)*N+i];
                }
                const float u=std::min(1.1,num/(den+1.e-14));
                delta+=std::abs(std::min(1.03f,u)-std::min(1.03f,t[i]));
                t[i]=u;
            }
            history[it]=delta/N;
            used=it+1;
            if(it>1 && spans[it-1]>=starts[nd] && spans[it]==spans[it-1]
               && delta/N<2.e-7) break;
        }
        sums.assign(channels*lanes*N,0.f);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int h=0;h<lanes;++h)
            pool<true>(n,h*nd/lanes,(h+1)*nd/lanes,starts,offsets,weights,
                       s,t,starts[nd],sums.data()+h*channels*N);
        for(int i=0;i<channels*N;++i){
            double val=0;
            for(int h=0;h<lanes;++h) val+=sums[h*channels*N+i];
            result[i]=val;
        }
        return used;
    } catch (...) {return -2;}
}
