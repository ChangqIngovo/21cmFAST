// Sparse finite-opacity PC replay for epochs in which most native cells have
// sufficient atoms to absorb all 32 of their local emission pulses.
#ifndef PC_SPARSE_HAS_PACKED_INCLUDE
#include "packed_reference.cpp"
#endif
#ifndef PC_SPARSE_COLLISION
#define PC_SPARSE_COLLISION(p,h,k) packed_reference::absorption(p,h,k)
#endif
#ifndef PC_SPARSE_BATCHES
#define PC_SPARSE_BATCHES 32
#endif
namespace {
struct Packet { int donor; double photons; };
struct Host { int cell; std::array<long double,3> dose; };
inline long double finite_absorption(long double p,long double h,double k){
    // At positive p this gate changes physical absorbed photons by less than
    // p*exp(-80); long-double evaluations of the stock small-dose branch can
    // leave a roundoff-sized numerical remainder here.
    if ((h-p)*k > 80.L) return p;
    return PC_SPARSE_COLLISION(p,h,k);
}
inline int destination(int donor,const std::array<int,3>& shift,int bits,int mask){
    return (((((donor>>(2*bits))+shift[0])&mask)<<bits |
              (((donor>>bits)+shift[1])&mask))<<bits) |
              ((donor+shift[2])&mask);
}
}
extern "C" int sparse_highz(int n,const double* src,const double* w,const double* c,
    const double* directions,double k,double tolerance,double* ions,long double* unresolved,
    double* escaped,std::int64_t* stats){
    using namespace packed_reference;
    if(n<4 || n>128 || (n&(n-1)))return 1;
    const int N=n*n*n,mask=n-1,bits=__builtin_ctz(n);
    try{
        const auto events=timeline(n,directions,k);
        if(events.size()<3)return 2;
        std::array<bool,96> first{};
        for(int g=0;g<3;++g){
            for(const auto& f:events[g].faces){
                if(first[f.ray] || f.offset!=std::array<int,3>{} || f.escape)return 2;
                first[f.ray]=true;
            }
        }
        if(std::find(first.begin(),first.end(),false)!=first.end())return 2;
        double min_k=std::min({events[0].depth,events[1].depth,events[2].depth});
        long double total=0,atoms=0;
        for(int i=0;i<N;++i){total+=src[i];atoms+=c[i];}
        if(total==0)return 0;
        const long double threshold=tolerance*std::min(total,atoms)/32.L;
        std::vector<unsigned char> explicit_host(N);
        std::vector<Host> hosts;
        auto promote=[&](int i){
            Host h{i,{}};
            for(int g=0;g<3;++g)for(auto& f:events[g].faces)
                h.dose[g]+=(w[f.ray]*src[i])*(1./32);
            hosts.push_back(h);explicit_host[i]=1;
        };
        for(int i=0;i<N;++i)
            if((c[i]-src[i]*(PC_SPARSE_BATCHES/32.))*min_k<=80.)promote(i);
        stats[0]=hosts.size();
        std::vector<long double> incident(N),survival(N);
        std::vector<int> touched;
        std::array<std::vector<Packet>,96> beams;
        std::array<long double,96> totals{};
        for(int b=0;b<PC_SPARSE_BATCHES;++b){
            for(auto& beam:beams)beam.clear();
            totals.fill(0.);
            // The first three simultaneous groups are the three possible source-
            // cell half chords. No packet can reach a second cell earlier.
            for(auto& host:hosts){
                int i=host.cell;
                for(int g=0;g<3;++g){
                    const long double photons=host.dose[g];
                    if(photons==0.)continue;
                    const long double remaining=std::max(0.,c[i]-ions[i]);
                    const long double used=finite_absorption(photons,remaining,events[g].depth);
                    ions[i]=std::min(c[i],static_cast<double>(ions[i]+used));
                    if(used==photons)continue;
                    const long double transmission=(photons-used)/photons;
                    for(auto& face:events[g].faces){
                        int d=face.ray;
                        const double flux=static_cast<double>(((w[d]*src[i])*(1./32))*transmission);
                        if(flux>0.){beams[d].push_back({i,flux});totals[d]+=flux;}
                    }
                }
            }
            stats[1]+=3;
            for(size_t j=3;j<=events.size();++j){
                long double live=0.;for(long double val:totals)live+=val;
                if(live<=threshold){*unresolved+=live;break;}
                if(j==events.size())return 3;
                const auto& e=events[j];
                touched.clear();
                for(auto& f:e.faces)for(const auto& p:beams[f.ray]){
                    int v=destination(p.donor,f.offset,bits,mask);
                    if(incident[v]==0.)touched.push_back(v);
                    incident[v]+=p.photons;
                }
                for(int v:touched){
                    if(!explicit_host[v]){
                        // Every preceding first chord at this site is opaque at
                        // the margin above. They contribute the known local dose.
                        ions[v]=src[v]*((b+1)/32.);
                        promote(v);
                    }
                    auto photons=incident[v];
                    const long double used=finite_absorption(photons,std::max(0.,c[v]-ions[v]),e.depth);
                    ions[v]=std::min(c[v],static_cast<double>(ions[v]+used));
                    survival[v]=(photons-used)/photons;
                    incident[v]=0.;
                }
                for(auto& f:e.faces){
                    auto& beam=beams[f.ray];
                    double escaped_here=0.;
                    size_t keep=0;long double sum=0.;
                    for(auto packet:beam){
                        const int v=destination(packet.donor,f.offset,bits,mask);
                        packet.photons=static_cast<double>(packet.photons*survival[v]);
                        if(packet.photons>0.){sum+=packet.photons;if(!f.escape)beam[keep++]=packet;}
                    }
                    beam.resize(keep);
                    if(f.escape){escaped[f.ray]+=static_cast<double>(sum);sum=0.;}
                    totals[f.ray]=sum;
                }
                ++stats[1];
            }
        }
        for(int i=0;i<N;++i)if(!explicit_host[i])ions[i]=src[i]*(PC_SPARSE_BATCHES/32.);
        stats[2]=hosts.size();
        return 0;
    } catch(const std::exception&){return 4;}
}
