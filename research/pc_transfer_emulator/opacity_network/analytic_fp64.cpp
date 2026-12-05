#include <algorithm>
#include <cmath>
// Original analytic collision, evaluated in float64 with the same depth-gap cutoff as the ReLU.
static inline long double compact_exact(long double photons,long double atoms,long double depth) {
    if (photons<=0 || atoms<=0) return 0;
    const long double smaller=std::min(photons,atoms);
    const double p=double(photons), h=double(atoms), k=double(depth);
    const double m=std::min(p,h), km=k*m, gap=k*std::abs(p-h);
    if(gap>=40.)return smaller;
    if(km<=.5) {
        const double frac=-std::expm1(-km)*(-std::expm1(-k*std::max(p,h)));
        return std::clamp((long double)(-std::log1p(-frac)/k),0.L,smaller);
    }
    const double t=std::exp(-gap)*(-std::expm1(-km));
    return std::clamp((long double)(m-std::log1p(t)/k),0.L,smaller);
}
#define PC_PACKED_COLLISION(P,H,K) compact_exact((P),(H),(K))
#include "../../pc_analytic/packed_reference.cpp"
