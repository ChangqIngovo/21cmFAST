#include <algorithm>
#include <cmath>

inline long double neural_absorption(long double photons, long double remaining, long double k_long) {
    if(remaining<=0.L || photons<=0.L) return 0.L;
    const double p=double(photons), h=double(remaining), k=double(k_long);
    const double m=std::min(p,h);
    const double d=k*std::abs(p-h);
    if(d>=40.) return std::min(photons,remaining);
    const double t=std::exp(-d)*(-std::expm1(-k*m));
    const double j=16.*t;
    const int i=std::min(15,int(j));
    const double F=opacity_response[i]+(j-i)*(opacity_response[i+1]-opacity_response[i]);
    const double transfer=m-(t/k)*(1.-t*F);
    return std::clamp((long double)transfer,0.L,std::min(photons,remaining));
}

#define PC_PACKED_COLLISION(photons, atoms, depth) neural_absorption(photons, atoms, depth)
#include "../../pc_analytic/packed_reference.cpp"
