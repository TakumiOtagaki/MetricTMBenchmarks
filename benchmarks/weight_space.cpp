// Exact TM-score exclusions on the eight-site integer GCAA coordinate lattice.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <boost/multiprecision/cpp_int.hpp>

using boost::multiprecision::cpp_int;
using I = std::int64_t;
using J = __int128_t;
constexpr int N=8, Q=8192;
using A=std::array<int,N>;
struct Box { A lo,hi; int first,second; };
struct Context { I stat[N][16]; I d2; const I *energy; const I *limits; const I *reference; int flags; };

static bool pd(cpp_int a[4][4]){
    cpp_int old=1;
    for(int k=0;k<3;++k){
        cpp_int pivot=a[k][k];
        if(pivot<=0)return false;
        for(int i=k+1;i<4;++i)for(int j=i;j<4;++j){
            a[i][j]=(pivot*a[i][j]-a[i][k]*a[k][j])/old;
            a[j][i]=a[i][j];
        }
        old=pivot;
    }
    return a[3][3]>0;
}

// Weighted Horn test for min sum_i weights_i ||g x_i-y_i||^2 > threshold.
static bool horn(const Context& c,const std::array<I,N>& weights,I threshold){
    if(threshold<0)return true;
    I W=0, sums[16]={};
    for(int i=0;i<N;++i){W+=weights[i]; for(int k=0;k<16;++k)sums[k]+=weights[i]*c.stat[i][k];}
    if(!W)return false;
    J energy=J(W)*(sums[6]-threshold);
    for(int i=0;i<6;++i)energy-=J(sums[i])*sums[i];
    J h[3][3];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)h[i][j]=J(W)*sums[7+3*i+j]-J(sums[i])*sums[3+j];
    J diag[4]={h[0][0]+h[1][1]+h[2][2],h[0][0]-h[1][1]-h[2][2],
               h[1][1]-h[0][0]-h[2][2],h[2][2]-h[0][0]-h[1][1]};
    J off[6]={h[1][2]-h[2][1],h[2][0]-h[0][2],h[0][1]-h[1][0],
              h[0][1]+h[1][0],h[0][2]+h[2][0],h[1][2]+h[2][1]};
    cpp_int a[4][4];int t=0;
    for(int i=0;i<4;++i){
        J v=energy-2*diag[i];
        if(v<=0)return false;
        a[i][i]=cpp_int(v);
        for(int j=i+1;j<4;++j)a[i][j]=a[j][i]=cpp_int(-2*off[t++]);
    }
    return pd(a);
}

static I floor_div(I a,I b){return a>=0?a/b:-((-a+b-1)/b);}
static I ceil_div(I a,I b){return -floor_div(-a,b);}

static bool chord(const Context& c,const Box& b,bool use_reference){
    std::array<I,N> w{};
    I intercept=0;
    for(int i=0;i<N;++i){
        I l=b.lo[i],h=b.hi[i],v=l*h;
        if(use_reference && l)
            v=c.reference[i]*c.reference[i];
        w[i]=5*v;
        if(!use_reference || v==l*h){
            intercept+=(Q-l)*(Q-h);
        }else{
            I first=floor_div((Q-l)*(Q*l-v),l);
            I last=floor_div((Q-h)*(Q*h-v),h);
            intercept+=std::min(first,last);
        }
    }
    return horn(c,w,c.d2*(I(N)*Q*Q-5*intercept));
}

static void order(Box& b,int i,int j){
    b.hi[i]=std::min(b.hi[i],b.hi[j]);
    b.lo[j]=std::max(b.lo[j],b.lo[i]);
}

static bool contract(const Context& c,Box& b){
    for(int pass=0;pass<3;++pass){
        A oldlo=b.lo,oldhi=b.hi;
        if(b.second>=0)order(b,b.first,b.second);
        for(int i=0;i<N;++i)if(i!=b.first && i!=b.second)
            order(b,b.second>=0?b.second:b.first,i);
        int H=0;
        for(int i=0;i<N;++i)H+=b.hi[i];
        if(5*H<4*N*Q)return true;
        for(int i=0;i<N;++i){
            b.lo[i]=std::max(b.lo[i],4*N*Q/5-(H-b.hi[i]));
            if(b.hi[i]<b.lo[i])return true;
        }
        if(c.flags&1){
            A snaplo=b.lo,snaphi=b.hi;
            I cap=*std::max_element(c.energy,c.energy+256)+1;
            I sq[N],energy_sum[256]={};
            int lo_sum[256]={},hi_sum[256]={};
            for(int i=0;i<N;++i) sq[i]=b.lo[i]? std::min(cap,ceil_div(c.d2*(Q-b.lo[i]),b.lo[i])):cap;
            for(int mask=1;mask<256;++mask){
                int i=__builtin_ctz(unsigned(mask)), prev=mask&(mask-1);
                energy_sum[mask]=energy_sum[prev]+sq[i];
                lo_sum[mask]=lo_sum[prev]+snaplo[i];
                hi_sum[mask]=hi_sum[prev]+snaphi[i];
                if(energy_sum[mask]<c.energy[mask] || lo_sum[mask]>c.limits[mask] ||
                   5*(c.limits[mask]+H-hi_sum[mask])<4*N*Q) return true;
                for(int ids=mask;ids;ids&=ids-1){
                    int j=__builtin_ctz(unsigned(ids));
                    I need=c.energy[mask]-energy_sum[mask]+sq[j];
                    if(need>0)b.hi[j]=std::min(b.hi[j],int(ceil_div(Q*c.d2,c.d2+need)));
                    b.hi[j]=std::min(b.hi[j],int(c.limits[mask]-(lo_sum[mask]-snaplo[j])));
                }
            }
            for(int i=0;i<N;++i)if(b.hi[i]<b.lo[i])return true;
        }
        if(oldlo==b.lo && oldhi==b.hi)break;
    }
    return false;
}

extern "C" int weight_reject(const I *stat,I d,const I *energy,const I *limits,const I *reference,
                             int ranks,int flags,I cap,I *counts){
    Context c{};c.d2=d*d;c.energy=energy;c.limits=limits;c.reference=reference;c.flags=flags;
    for(int i=0;i<N;++i)for(int j=0;j<16;++j)c.stat[i][j]=stat[16*i+j];
    std::vector<Box> stack;
    for(int i=0;i<N;++i)for(int jj=0;jj<(ranks==2?N:1);++jj){
        int j=ranks==2?jj:-1;if(j==i)continue;
        Box b;b.first=i;b.second=j;b.hi.fill(Q);
        // R-th smallest score >= 1 - (N/5)/R.
        for(int a=0;a<N;++a){
            int rank=a==i?1:(a==j?2:ranks+1);
            b.lo[a]=std::max(0,Q*(5*rank-N)/(5*rank));
        }
        stack.push_back(b);
    }
    bool unresolved=false;
    while(!stack.empty() && counts[0]<cap){
        Box b=stack.back();stack.pop_back();++counts[0];
        if(contract(c,b)){++counts[1];continue;}
        if(chord(c,b,false)){++counts[2];continue;}
        if((flags&2) && chord(c,b,true)){++counts[3];continue;}
        int k=-1;double best=-1;
        for(int i=0;i<N;++i)if(b.hi[i]-b.lo[i]>1){
            double width=std::sqrt(double(b.hi[i]))-std::sqrt(double(b.lo[i]));
            if(width>best){best=width;k=i;}
        }
        if(k<0){unresolved=true;++counts[4];continue;}
        double a=std::sqrt(double(b.lo[k])),z=std::sqrt(double(b.hi[k]));
        int mid=std::clamp(int((a+z)*(a+z)/4+.5),b.lo[k]+1,b.hi[k]-1);
        Box left=b,right=b;left.hi[k]=mid;right.lo[k]=mid;
        stack.push_back(right);stack.push_back(left);
    }
    counts[5]=stack.size();
    return stack.empty() && !unresolved;
}
