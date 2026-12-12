// Directional max pooling of activation thresholds over the fixed stencil.
// Both the stencil and the threshold field are independent of the query dose.
#include <algorithm>
#include <cmath>

extern "C" int pool_horizon(const int* offsets, const double* weight, const double* t,
                            const double* source, double* out) {
    constexpr int n=8, N=512;
    int move[N][N];
    double peak[N];
    for(int j=0;j<N;++j)
        for(int i=0;i<N;++i)
            move[j][i]=(((i/64+j/64)%n)*n+(i/n+j/n)%n)*n+(i+j)%n;
    for(int h=0;h<1536;++h){
        std::copy_n(t,N,peak);
        for(int l=0;l<76;++l){
            int j=offsets[h*76+l];
            if(j<0) break;
            if(j>=N) return 1;
            auto q=move[j];
            for(int i=0;i<N;++i)
                peak[i]=std::max(peak[i],t[q[i]]);
        }
        for(int i=0;i<N;++i){
            if(!(peak[i]>=0)) return 1;
            if(peak[i]>=1.1) continue;
            const int j=int(1000*peak[i]);
            if(j>1099) continue;
            out[j*2]+=weight[h]*source[i]/N;
            out[j*2+1]+=weight[h]*source[i]/N*peak[i];
        }
    }
    return 0;
}
