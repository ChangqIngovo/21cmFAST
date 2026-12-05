// Receiver-centred source pooling. Group donor offsets by the phase of the
// repeating lattice crossing sequence. A neutral blocker ends that phase.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int sparse_readout(int n,int threads,const int* starts,const int* offsets,
    const int* periods,const double* weights,const double* source,const double* capacity,
    const double* onset,const unsigned char* evaluate,double* features) {
    const int cells=n*n*n;
    #pragma omp parallel for schedule(dynamic,128) num_threads(threads)
    for(int i=0;i<cells;++i) {
        if(!evaluate[i]) continue;
        const int center[3]={i/(n*n),i/n%n,i%n};
        double near=0.,far=0.,ordinal=0.,distant=0.,active_rate=0.,active_dose=0.;
        for(int d=0;d<96;++d) {
            const int per=periods[d];const int* o=offsets+3*starts[d];
            const int last=starts[d+1]-starts[d]-1;
            for(int phase=0;phase<per && phase<=last;++phase) {
                const int stop=last-(last-phase)%per;
                int x=center[0],y=center[1],z=center[2],p=phase;
                double latest=0.;int blocker=0; double local=0.;
                for(int j=1;j<=stop;++j) {
                    const int jstep=p?p:per;
                    const int* b=o+3*jstep;const int* a=b-3;
                    x+=a[0]-b[0];y+=a[1]-b[1];z+=a[2]-b[2];
                    if(x<0) x+=n; else if(x>=n) x-=n;
                    if(y<0) y+=n; else if(y>=n) y-=n;
                    if(z<0) z+=n; else if(z>=n) z-=n;
                    const int donor=(x*n+y)*n+z;
                    const double t=onset[donor];
                    if(t>=1.) break;
                    if(t>latest) {
                        latest=t; blocker=j;
                        local=std::min(1.,source[donor]*t/capacity[donor]);
                    }
                    p=jstep-1;
                    if(p) continue;
                    const double rate=weights[d]*source[donor]/capacity[i];
                    const double dose=rate*(1.-latest);
                    if(onset[i]>latest) {
                        active_rate+=rate; active_dose+=rate*(onset[i]-latest);
                    }
                    if(j<=4) near+=dose; else far+=dose;
                    const double f=32.*latest-std::floor(32.*latest);
                    const int before=j-blocker;
                    const double cumulative= before==0 ? .5*local :
                        1.-(1.-local)/(1.+.16*before);
                    const double pass=std::clamp(.5+4.*(cumulative-f),0.,1.);
                    ordinal+=rate*(pass-(1.-f))/32.;
                    distant+=dose*before/(8.+before);
                }
            }
        }
        double* out=features+size_t(i)*6;
        out[0]=near;out[1]=far;out[2]=ordinal;out[3]=distant;out[4]=active_rate;out[5]=active_dose;
    }
    return 0;
}
