#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// A path node terminates at a donor and has its receiver as the implicit root.
// The interval [node+1, end[node]) contains its ancestors farther down the ray.
struct Node{int x,y,z,parent,end;double weight;};
extern "C" int saturate(int n,int passes,int threads,int count,const Node* paths,
                        const double* s,const double*c,double retired,
                        uint8_t* upper,int *reports,int frozen_batch,const uint8_t* enabled) {
 const int N=n*n*n,B=32,mask=n-1;
 if(n<8 || n>128 || (n&mask) || count>100000 || passes<1) return -1;
 std::vector<uint8_t> next(N);
 for(int k=0;k<passes;k++){
  int still=0,changed=0;
  #pragma omp parallel num_threads(threads) reduction(+:still,changed)
  {
   std::vector<uint8_t> times(count);
   #pragma omp for schedule(static)
   for(int i=0;i<N;i++){
    const int old=upper[i];
    if(old<=frozen_batch || (enabled && !enabled[i])){next[i]=old;still+=old>B;continue;}
    const int x=i/(n*n),y=(i/n)&mask,z=i&mask;
    std::array<double,32> hist{};
    // The complete origin emission is processed before any possible global retirement.
    hist[0]=s[i]>1.e-31 ? s[i]*(1.-1.e-5) : 0.;
    for(int j=0;j<count;){
     auto p=paths[j];int q=(((x+p.x)&mask)*n+((y+p.y)&mask))*n+((z+p.z)&mask);
     int b=upper[q];if(p.parent>=0)b=std::max(b,int(times[p.parent]));
     if(b>=std::min(B,old-1)){j=p.end;continue;}
     times[j]=static_cast<uint8_t>(b);
     if(p.weight>0 && s[q]>1.e-31) hist[b]+=s[q]*p.weight*(1.-1.e-5);
     j++;
    }
    const double needed=(c[i]*(1.+1.e-6)+retired)*B;
    double rate=0.,dose=0.;int bound=old;
    for(int b=0;b<std::min(B,old-1);b++){
     rate+=hist[b];dose+=rate;
     if(dose>needed){bound=b+1;break;}
    }
    next[i]=bound;still+=bound>B;changed+=bound<old;
   }
  }
  std::copy(next.begin(),next.end(),upper);
  reports[2*k]=still;reports[2*k+1]=changed;
  if(!still || !changed) return k+1;
 }
 return passes;
}
