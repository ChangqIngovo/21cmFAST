// Causal opaque-dose feature. Each batch traverses periodic, source-centred
// ray paths with a strict minimum of incident photons and remaining atoms.
// A stream stores only surviving packets in donor coordinates.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <cstdint>
struct Ray {int id; float p;};
struct Face {int d,dx,dy,dz,origin,escape;};
extern "C" int ordered_opaque(int n,int m,const int* starts,const Face* faces,
    const double* weights,const double* source,const double* cap,double* ion,double* diag,int *iterations){
    if((n&(n-1))!=0 || n<2) return 1;
    int N=n*n*n,mask=n-1, shift=0;
    while(1<<shift!=n)++shift;
    std::vector<std::vector<Ray>> rays(96);
    std::vector<double> inc(N), pass(N);
    std::vector<int> touched; touched.reserve(N);
    long double src=0,total=0,escaped=0,retained=0;
    for(int i=0;i<N;i++){src+=source[i];total+=cap[i];}
    for(int b=0;b<32;b++){
        int unused=96;
        long double live=0;
        std::vector<long double> sums(96);
        for(auto &r:rays)r.clear();
        auto receiver=[=](int i, const Face &v){
            return (((((i>>(shift*2))+v.dx)&mask)*n+(((i>>shift)+v.dy)&mask))*n)+((i+v.dz)&mask);
        };
        for(int j=0;j<m;j++){
            const Face* first=faces+starts[j],*last=faces+starts[j+1];
            if(!unused && live<=1e-7L*std::min(src,total)/32.){retained+=live;break;}
            if(first->origin){
                // All source-centred rays in this event share their quadrature weight.
                for(const Face *r=first;r<last;++r){ if(!r->origin || std::abs(weights[first->d]-weights[r->d])>1e-15) return 2; }
                auto &sample=rays[first->d];
                long double thissum=0.;
                const double weight=weights[first->d]/32.;
                for(int i=0;i<N;i++){
                    double p=source[i]*weight;
                    long double arrival=(long double)p*(last-first);
                    if(!arrival) continue;
                    long double used=std::min(arrival,(long double)std::max(0.,cap[i]-ion[i]));
                    ion[i]=std::min(cap[i],(double)(ion[i]+used));
                    double rest=(double)(p*((arrival-used)/arrival));
                    if(rest>0){sample.push_back({i,float(rest)});thissum+=sample.back().p;}
                }
                for(const Face *r=first;r<last;++r){
                    if(r!=first) rays[r->d]=sample;
                    sums[r->d]=thissum;
                }
                unused-=last-first;
            }else{
                touched.clear();
                for(const Face *r=first;r<last;++r){
                    for(const auto &p:rays[r->d]){
                        int i=receiver(p.id,*r);
                        if(inc[i]==0.)touched.push_back(i);
                        inc[i]+=p.p;
                    }
                }
                for(int i:touched){
                    long double p=inc[i],used=std::min(p,(long double)std::max(0.,cap[i]-ion[i]));
                    ion[i]=std::min(cap[i],(double)(ion[i]+used));
                    pass[i]=(double)((p-used)/p);inc[i]=0.;
                }
                for(const Face *r=first;r<last;++r){
                    auto &ray=rays[r->d]; int keep=0;
                    long double thissum=0.;
                    for(auto p:ray){
                        p.p*=pass[receiver(p.id,*r)];
                        if(p.p>0.){thissum+=p.p;if(!r->escape)ray[keep++]=p;}
                    }
                    if(r->escape) escaped+=thissum;
                    ray.resize(keep);sums[r->d]=r->escape?0.:thissum;
                }
            }
            live=0.;for(long double v:sums) live+=v;
            ++*iterations;
        }
    }
    long double ab=0.;for(int i=0;i<N;i++)ab+=ion[i];
    diag[0]=double(escaped);diag[1]=double(retained);diag[2]=double((src-ab-retained-escaped)/std::max(src,1e-300L));
    return 0;
}
