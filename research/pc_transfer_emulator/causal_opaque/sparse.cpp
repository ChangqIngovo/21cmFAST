// Sparse angular response for native fields with few locally overexposed cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
struct Packet { int donor; double photons; };
struct Face { int direction, dx, dy, dz, origin, escape; };
}

extern "C" int sparse_opaque(int n, int events, const int* starts, const Face* faces,
    const double* weights, const double* source, const double* capacity, double* ions,
    double* diagnostics, int* steps) {
    if (n<8 || n>128 || (n & (n-1))) return 1;
    const int volume=n*n*n, mask=n-1;
    int shift=0;
    while ((1<<shift)<n) ++shift;
    int first_outer=0, origins=0;
    std::vector<double> group_dose;
    for (;first_outer<events && faces[starts[first_outer]].origin; ++first_outer) {
        auto first=faces+starts[first_outer], last=faces+starts[first_outer+1];
        long double group_weight=0.;
        for (auto f=first; f!=last; ++f) {
            if (!f->origin) return 2;
            group_weight+=weights[f->direction];
            ++origins;
        }
        group_dose.push_back(static_cast<double>(group_weight/32.));
    }
    if (origins!=96) return 2;
    long double sum_weights=0., atoms=0., total=0., escaped=0., retained=0.;
    for (int d=0;d<96;++d) sum_weights+=weights[d];
    std::vector<double> dose(volume), received(volume), survival(volume);
    for (int i=0;i<volume;++i) {
        atoms+=capacity[i]; total+=source[i]; dose[i]=source[i]*static_cast<double>(sum_weights/32.);
    }
    std::array<std::vector<Packet>,96> rays;
    std::vector<int> touched;
    const long double tolerance=1.e-7L*std::min(total,atoms)/32.;
    auto target=[=](int id, const Face& f) {
        return (((((id>>(2*shift))+f.dx)&mask)*n+(((id>>shift)+f.dy)&mask))*n)+((id+f.dz)&mask);
    };
    for (int b=0;b<32;++b) {
        std::array<long double,96> live{};
        for(auto& ray:rays) ray.clear();
        for (int i=0;i<volume;++i) {
            double remaining=capacity[i]-ions[i];
            if (remaining>=dose[i]) {
                ions[i]=std::min(capacity[i], ions[i]+dose[i]);
                continue;
            }
            for (int e=0;e<first_outer;++e) {
                auto first=faces+starts[e],last=faces+starts[e+1];
                double group=source[i]*group_dose[e];
                if (group<=remaining) { remaining-=group; continue; }
                double outgoing_fraction=(group-remaining)/group;
                remaining=0.;
                for (auto f=first;f!=last;++f) {
                    double outgoing=outgoing_fraction*source[i]*(weights[f->direction]/32.);
                    rays[f->direction].push_back({i,outgoing});
                    live[f->direction]+=outgoing;
                }
            }
            ions[i]=capacity[i];
        }
        for(int e=first_outer;e<events;++e) {
            long double sum=0.;for(auto count:live)sum+=count;
            if(sum<=tolerance) {retained+=sum;break;}
            auto first=faces+starts[e],last=faces+starts[e+1];
            bool any=false;
            for(auto f=first;f!=last;++f) {
                const auto& ray=rays[f->direction];
                any|=!ray.empty();
                for(auto packet:ray) {
                    int i=target(packet.donor,*f);
                    if(ions[i]>=capacity[i]) continue;
                    if(received[i]==0.)touched.push_back(i);
                    received[i]+=packet.photons;
                }
            }
            if(!any)continue;
            for(int i:touched) {
                double used=std::min(received[i],capacity[i]-ions[i]);
                survival[i]=(received[i]-used)/received[i];
                ions[i]=std::min(capacity[i],ions[i]+used);
            }
            for(auto f=first;f!=last;++f) {
                auto& ray=rays[f->direction];
                if(ray.empty())continue;
                if(touched.empty()) {
                    if(f->escape){escaped+=live[f->direction];live[f->direction]=0.;ray.clear();}
                    continue;
                }
                size_t keep=0;long double photons=0.;
                for (auto packet:ray){
                    int i=target(packet.donor,*f);
                    if(received[i]>0.) packet.photons*=survival[i];
                    if(packet.photons>0.){
                        photons+=packet.photons;
                        if(!f->escape) ray[keep++]=packet;
                    }
                }
                if(f->escape)escaped+=photons;
                live[f->direction]=f->escape?0.:photons;
                ray.resize(keep);
            }
            for(int i:touched)received[i]=0.;
            touched.clear();
            ++*steps;
        }
    }
    long double absorbed=0.;for(int i=0;i<volume;++i)absorbed+=ions[i];
    diagnostics[0]=static_cast<double>(escaped);diagnostics[1]=static_cast<double>(retained);
    diagnostics[2]=static_cast<double>((total-absorbed-retained-escaped)/std::max(total,1.e-300L));
    return 0;
}
