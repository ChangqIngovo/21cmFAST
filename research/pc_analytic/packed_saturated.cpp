// The ordinary implementation supplies the exact timeline, held photon packets,
// collision and reduction arithmetic. It also remains available for comparisons.
#ifndef PC_SATURATED_HAS_PACKED
#define pc_packed_reference pc_packed_unshortened
#include "packed_reference.cpp"
#undef pc_packed_reference
#endif
#ifndef PC_SATURATED_FIRST_BATCH
#define PC_SATURATED_FIRST_BATCH 0
#endif

namespace transparent {
using namespace packed_reference;
using Inventory = std::array<long double, Directions>;

Inventory pristine_totals(const double* source, const double* weights, int cells,
                          double fraction, int threads) {
    std::array<int, Directions> representative{};
    Inventory sums{};
    for (int d=0; d<Directions; ++d) {
        int first=0;
        while (first < d && weights[first] != weights[d]) ++first;
        representative[d]=first;
    }
    // Rays::total sums the nonzero donor fluxes in increasing linear cell
    // order. Pristine rays with bit-identical weights have identical sums.
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for (int d=0; d<Directions; ++d) {
        if (representative[d] != d) continue;
        long double value=0.;
        for (int i=0; i<cells; ++i) {
            double photon=(weights[d]*source[i])*fraction;
            value+=photon;
        }
        sums[d]=value;
    }
    for (int d=0; d<Directions; ++d) sums[d]=sums[representative[d]];
    return sums;
}

void finish(const std::vector<Event>& events, size_t begin, long double live, long double threshold,
            std::array<bool,Directions>& done, const Inventory& sums,
            long double* unresolved, double* escaped, int* crossings) {
    for (size_t e=begin; e<events.size(); ++e) {
        if (live <= threshold*1.1L+1.e-20L) {
            live=0.;
            for (int d=0; d<Directions; ++d) if (!done[d]) live+=sums[d];
            if (live<=threshold) { *unresolved+=live; break; }
        }
        for (const auto& face:events[e].faces) {
            if (!face.escape) continue;
            live-=sums[face.ray];
            escaped[face.ray]+=static_cast<double>(sums[face.ray]);
            done[face.ray]=true;
        }
        ++*crossings;
    }
}
}

extern "C" int pc_packed_reference(int n, int threads, const double* source, const double* weights,
        const double* capacity, const double* directions, double opacity, double tolerance,
        double* ions, long double* unresolved, double* escaped, int* crossings) {
    using namespace packed_reference;
    if (n<4 || n>128 || (n & (n-1))) return 1;
    try {
        const int cells=n*n*n;
        const auto total=fixed_block_total((std::int64_t)cells*Directions,threads,
                    [&](std::int64_t i){return weights[i/cells]*source[i%cells];});
        const auto atoms=fixed_block_total(cells,threads,[&](std::int64_t i){return capacity[i];});
        const auto threshold=tolerance*std::min(total,atoms)/Batches;
        const auto events=timeline(n,directions,opacity);
        Rays rays(n,source,weights);
        std::vector<Bits> neutral(rays.tiles_per_ray);
        for (int i=0; i<cells; ++i)
            if (capacity[i]>ions[i]) neutral[(i/n)*rays.chunks+(i%n)/64]|=Bits(1)<<((i%n)&63);
        auto saturated=[&](){return std::none_of(neutral.begin(),neutral.end(),[](Bits w){return w!=0;});};
        bool transparent=saturated();
        transparent::Inventory pristine{};
        double cached_fraction=-1.;
        std::vector<long double> absorbed_per_plane(n);
        for (int b=PC_SATURATED_FIRST_BATCH;b<Batches;++b) {
            const double fraction=b==Batches-1 ? 1.-double(b)/Batches : 1./Batches;
            auto live=total*fraction;
            std::array<bool,Directions> done{};
            if (transparent) {
                if (cached_fraction!=fraction) {
                    pristine=transparent::pristine_totals(source,weights,cells,fraction,threads);
                    cached_fraction=fraction;
                }
                transparent::finish(events,0,live,threshold,done,pristine,unresolved,escaped,crossings);
                continue;
            }
            rays.reset(fraction,threads);
            for (size_t j=0;j<events.size();++j) {
                const auto& e=events[j];
                if (live<=threshold*1.1L+1.e-20L) {
                    transparent::Inventory sums{};
                    #pragma omp parallel for num_threads(threads)
                    for (int d=0;d<Directions;++d) if(!done[d]) sums[d]=rays.total(d);
                    live=0.;for(auto x:sums) live+=x;
                    if(live<=threshold){*unresolved+=live;break;}
                }
                apply(e,rays,capacity,ions,neutral,absorbed_per_plane,threads);
                for(auto x:absorbed_per_plane) live-=x;
                transparent::Inventory escaped_now{};
                #pragma omp parallel for num_threads(threads)
                for(size_t k=0;k<e.faces.size();++k) {
                    const auto& face=e.faces[k];
                    if(face.escape) escaped_now[face.ray]=rays.total(face.ray);
                }
                for(const auto& face:e.faces) if(face.escape) {
                    live-=escaped_now[face.ray];
                    escaped[face.ray]+=static_cast<double>(escaped_now[face.ray]);
                    done[face.ray]=true;
                }
                ++*crossings;
                if (saturated()) {
                    transparent=true;
                    if(j+1==events.size()) break;
                    transparent::Inventory sums{};
                    #pragma omp parallel for num_threads(threads)
                    for (int d=0;d<Directions;++d) if(!done[d]) sums[d]=rays.total(d);
                    transparent::finish(events,j+1,live,threshold,done,sums,unresolved,escaped,crossings);
                    break;
                }
            }
        }
        return 0;
    } catch(const std::exception&) { return 2; }
}
