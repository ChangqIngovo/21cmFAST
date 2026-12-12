// Static, periodic max-pooling features for the small-cube neural readout.
// No time integration. All requested intensities share a single activation map.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int bands=6, channels=5, bins=141;
int band(int i) {
    return (i>=1)+(i>=3)+(i>=6)+(i>=11)+(i>=17);
}
}

extern "C" int activation_features(int n, int length, int width, int layers,
    const int* offsets, const double* weights, const double* density,
    const double* source, double* time, double* result) {
    if ((n!=8 && n!=16) || width<1 || length<1 || layers<1) return 1;
    const int N=n*n*n;
    try {
        std::vector<std::uint16_t> shifts(N*N);
        std::vector<double> top(N),bottom(N),peak(N);
        for (int j=0;j<N;++j) {
            int x=j/(n*n),y=j/n%n,z=j%n;
            for (int i=0;i<N;++i)
                shifts[j*N+i]=(((i/(n*n)+x)%n)*n+(i/n+y)%n)*n+(i+z)%n;
        }
        for (int i=0;i<N;++i)
            time[i]=std::min(1.1,density[i]/(source[i]+1.e-14));
        // Each layer uses a larger set of periodic patches. The input to
        // the threshold update is the previous layer at all grid cells.
        for (int layer=0;layer<layers;++layer) {
            std::copy_n(density,N,top.begin());
            std::copy_n(source,N,bottom.begin());
            int span=std::min(length,1+2*layer);
            for (int h=0;h<width;++h) {
                std::copy_n(time,N,peak.begin());
                for (int l=0;l<span;++l) {
                    int off=offsets[h*length+l];
                    if (off<0) break;
                    if (off>=N) return 2;
                    const auto* q=shifts.data()+off*N;
                    for (int i=0;i<N;++i) {
                        const int a=q[i];
                        const double m=peak[i];
                        if (time[a]>m) {
                            const double y=weights[h]*source[i];
                            top[a]+=m*y;
                            bottom[a]+=y;
                            peak[i]=time[a];
                        }
                    }
                }
            }
            for (int i=0;i<N;++i)
                time[i]=std::min(1.1,top[i]/(bottom[i]+1.e-14));
        }
        // Binned hinge coefficients for every ordered-dose knot. A prefix
        // sum makes subsequent activations O(1) in the stencil size.
        for (int h=0;h<width;++h) {
            std::copy_n(time,N,peak.begin());
            for (int l=0;l<length;++l) {
                const int off=offsets[h*length+l];
                if (off<0) break;
                if (off>=N) return 2;
                const auto* q=shifts.data()+off*N;
                const int group=band(l);
                for (int i=0;i<N;++i) {
                    const int a=q[i];
                    const double m=peak[i];
                    const int j=1+int(128*m);
                    if (j<bins) {
                        double* v=result+((a*bands+group)*bins+j)*channels;
                        const double y=weights[h]*source[i];
                        v[0]+=y;
                        v[1]+=y*m;
                        v[2]+=y*(m==time[i]);
                        v[3]+=y*source[i];
                        v[4]+=y*source[i]*m;
                    }
                    peak[i]=std::max(m,time[a]);
                }
            }
        }
        for (int i=0;i<N*bands;++i) {
            double* v=result+i*bins*channels;
            for (int j=channels;j<bins*channels;++j) v[j]+=v[j-channels];
        }
    } catch (...) {return 3;}
    return 0;
}
