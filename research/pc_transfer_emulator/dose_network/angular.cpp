#include <algorithm>
#include <cmath>
#include <omp.h>
#include <new>
#include <vector>
constexpr int bands=6;
extern "C" int angular_pool(int n,int threads,const int* starts,const int* offsets,const int* groups,
              const double* weights,const float* source,const float* gates,
              const float* left,float* out) try {
    const int N=n*n*n,m=n-1; std::vector<float> partial(size_t(N)*threads*bands,0.f);
    #pragma omp parallel num_threads(threads)
    {
        float* sums=partial.data()+size_t(N)*bands*omp_get_thread_num();
        #pragma omp for schedule(static)
        for(int i=0;i<N;i++){
            const double start=gates[i];
            if(start<1e-6||source[i]<=0)continue;
            const int x=i/(n*n),y=i/n%n,z=i%n;
            for(int d=0;d<96;d++){
                double t=start;const double rate=source[i]*weights[d];const int end=starts[d+1];
                for(int j=starts[d]+1;j<end;j++){
                    const int *p=offsets+3*j;const int r=(((x+p[0])&m)*n+((y+p[1])&m))*n+((z+p[2])&m);
                    const size_t a=size_t(groups[j])*N+r;
                    if(left[r]>1e-10) sums[a]+=float(rate*t);
                    t*=gates[a];if(t<1e-6)break;
                }
            }
        }
    }
    #pragma omp parallel for num_threads(threads)
    for(int i=0;i<bands*N;i++){
        double total=0.;for(int j=0;j<threads;j++)total+=partial[size_t(N)*bands*j+i];out[i]=float(total);
    }
    return 0;
} catch (const std::bad_alloc&) {
    return 1;
}
