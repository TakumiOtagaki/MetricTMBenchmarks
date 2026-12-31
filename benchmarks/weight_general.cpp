// Source-conservative score-box certificate. C ABI documented in weight_general.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <boost/multiprecision/cpp_int.hpp>

namespace {
using I=std::int64_t;
using J=__int128_t;
using B=boost::multiprecision::cpp_int;
#ifndef METRICTM_MAX_SITES
#define METRICTM_MAX_SITES 64
#endif
static_assert(METRICTM_MAX_SITES<=256, "source arithmetic bounds assume at most 256 sites");
#ifndef METRICTM_SCORE_LEVELS
#define METRICTM_SCORE_LEVELS 16384
#endif
static_assert(METRICTM_SCORE_LEVELS>=256 && METRICTM_SCORE_LEVELS<=65536,
              "the adaptive-intercept and site-moment bounds assume at most 65536 levels");
constexpr int MAXN=METRICTM_MAX_SITES, Q=METRICTM_SCORE_LEVELS;
using Vec=std::array<int,MAXN>;
struct Box { Vec lo{},hi{};int first=-1; };
struct Trace { int n,rounding; I d,d2,tau_num,tau_den,stat[MAXN][16],gap[MAXN][MAXN],rmax[MAXN]; };

I root_up(J value){
    if(value<=0)return 0;
    I r=static_cast<I>(std::sqrt(static_cast<long double>(value)));
    while(J(r)*r>value)--r;
    while(J(r+1)*(r+1)<=value)++r;
    return r+(J(r)*r!=value);
}
I root_down(J value){I r=root_up(value);return r-(J(r)*r>value);}
J ceil_positive(J a,J b){return (a+b-1)/b;}

bool prep(Trace& t,const I *a,const I *b,int n,I d,int rounding,I num=4,I den=5){
    if(num<1||num>den||den>1000000)return false;
    if(n<1||n>MAXN||d<=0||d>100000000||(rounding!=0&&rounding!=1))return false;
    t.n=n;t.d=d;t.d2=d*d;t.rounding=rounding;t.tau_num=num;t.tau_den=den;
    // A mean score at least tau forces one residual at most d*sqrt((1-tau)/tau).
    I good_radius=root_up(ceil_positive(J(t.d2)*(den-num),num));
    for(int i=0;i<n;++i){
        I *s=t.stat[i];s[6]=0;
        for(int c=0;c<3;++c){
            J x=J(a[3*i+c])-a[c],y=J(b[3*i+c])-b[c];
            if(x< -100000000||x>100000000||y< -100000000||y>100000000)return false;
            s[c]=I(x);s[c+3]=I(y);s[6]+=I(x*x+y*y);
        }
        for(int c=0;c<3;++c)for(int k=0;k<3;++k)s[7+3*c+k]=s[c]*s[k+3];
    }
    for(int i=0;i<n;++i){
        I far=0;
        for(int j=0;j<n;++j){
            I xx=0,yy=0;
            for(int k=0;k<3;++k){
                I u=t.stat[i][k]-t.stat[j][k],v=t.stat[i][3+k]-t.stat[j][3+k];
                xx+=u*u;yy+=v*v;
            }
            // Each internal distance can shift by at most sqrt(3) ticks.
            far=std::max(far,root_up(xx)+root_up(yy)+4*rounding);
            t.gap[i][j]=std::max<I>(0,std::max(root_down(xx)-root_up(yy),
                                                 root_down(yy)-root_up(xx))-4*rounding);
        }
        t.rmax[i]=far+good_radius;
    }
    return true;
}

bool pd(B a[4][4]){
    B old=1;
    for(int k=0;k<3;++k){
        B pivot=a[k][k];
        if(pivot<=0)return false;
        for(int i=k+1;i<4;++i)for(int j=i;j<4;++j){
            a[i][j]=(pivot*a[i][j]-a[i][k]*a[k][j])/old;
            a[j][i]=a[i][j];
        }
        old=pivot;
    }
    return a[3][3]>0;
}

// Exact upper enclosure on grid weighted SSE, with weights in units of 5*Q².
J weighted_cutoff(const Trace& t,I intercept){
    J budget=J(t.d2)*5*Q*Q*t.n*(t.tau_den-t.tau_num);
    return ceil_positive(budget,t.tau_den)-J(t.d2)*intercept;
}

bool chord(const Trace& t,const Box& b){
    I W=0,C=0;
    J s[16]={};
    for(int i=0;i<t.n;++i){
        I w=5*I(b.lo[i])*b.hi[i];
        W+=w;C+=I(Q-b.lo[i])*(Q-b.hi[i]);
        for(int k=0;k<16;++k)s[k]+=J(w)*t.stat[i][k];
    }
    J threshold=weighted_cutoff(t,5*C);
    if(threshold<0)return true;
    if(!W)return false;
    if(t.rounding){
        // ||weighted residual_grid|| <= ||weighted residual_source||+sqrt(3W).
        threshold+=3*J(W)+2*J(root_up(threshold))*root_up(3*J(W));
    }
    B energy=B(W)*(B(s[6])-B(threshold));
    for(int k=0;k<6;++k)energy-=B(s[k])*B(s[k]);
    B h[3][3];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)h[i][j]=B(W)*B(s[7+3*i+j])-B(s[i])*B(s[j+3]);
    B diag[4]={h[0][0]+h[1][1]+h[2][2],h[0][0]-h[1][1]-h[2][2],
               h[1][1]-h[0][0]-h[2][2],h[2][2]-h[0][0]-h[1][1]};
    B off[6]={h[1][2]-h[2][1],h[2][0]-h[0][2],h[0][1]-h[1][0],
              h[0][1]+h[1][0],h[0][2]+h[2][0],h[1][2]+h[2][1]};
    B a[4][4];int k=0;
    for(int i=0;i<4;++i){
        a[i][i]=energy-2*diag[i];if(a[i][i]<=0)return false;
        for(int j=i+1;j<4;++j)a[i][j]=a[j][i]=-2*off[k++];
    }
    return pd(a);
}

bool contract(const Trace& t,Box& b){
    for(int iter=0;iter<2;++iter){
        if(b.first>=0)for(int i=0;i<t.n;++i){
            b.hi[b.first]=std::min(b.hi[b.first],b.hi[i]);
            b.lo[i]=std::max(b.lo[i],b.lo[b.first]);
        }
        int tot=0;for(int i=0;i<t.n;++i)tot+=b.hi[i];
        I need=t.tau_num*t.n*Q;
        if(t.tau_den*tot<need)return true;
        I upper[MAXN];
        for(int i=0;i<t.n;++i){
            b.lo[i]=std::max(b.lo[i],int(need/t.tau_den)-(tot-b.hi[i]));
            if(b.hi[i]<b.lo[i])return true;
            upper[i]=t.rmax[i];
            if(b.lo[i]>0){
                J num=J(t.d2)*(Q-b.lo[i]);
                upper[i]=std::min(upper[i],root_up(ceil_positive(num,b.lo[i])));
            }
        }
        for(int j=0;j<t.n;++j){
            I lower=0;
            for(int i=0;i<t.n;++i)lower=std::max(lower,t.gap[i][j]-upper[i]);
            b.hi[j]=std::min(b.hi[j],int(ceil_positive(J(Q)*t.d2,J(t.d2)+J(lower)*lower)));
            if(b.hi[j]<b.lo[j])return true;
        }
    }
    return false;
}
}

static int search_weight(const std::int64_t *x,const std::int64_t *y,int n,
                         std::int64_t d,int rounding,std::int64_t cap,std::int64_t *counts,
                         const std::int64_t *lo,const std::int64_t *hi,std::int64_t scale){
    if(!x||!y||!counts||cap<1)return -1;
    for(int k=0;k<6;++k)counts[k]=0;
    Trace t{};
    if(!prep(t,x,y,n,d,rounding))return -1;
    std::vector<Box> stack;
    for(int a=0;a<(n<=10?n:1);++a){
        Box b;b.first=n<=10?a:-1;
        for(int i=0;i<n;++i){
            b.hi[i]=Q;
            b.lo[i]=int(J(Q)*t.d2/(J(t.d2)+J(t.rmax[i])*t.rmax[i]));
            if(b.first>=0 && i!=a)b.lo[i]=std::max(b.lo[i],Q*(10-n)/10);
        }
        if(lo && hi){
            if(scale<1||scale>1000000000)return -1;
            for(int i=0;i<n;++i){
                if(lo[i]<0||hi[i]>scale||lo[i]>hi[i])return -1;
                b.lo[i]=std::max(b.lo[i],int(lo[i]*Q/scale));
                b.hi[i]=std::min(b.hi[i],int((hi[i]*Q+scale-1)/scale));
            }
        }
        stack.push_back(b);
    }
    while(!stack.empty()&&counts[0]<cap){
        Box b=stack.back();stack.pop_back();++counts[0];
        if(contract(t,b)){++counts[1];continue;}
        if(chord(t,b)){++counts[2];continue;}
        int k=-1;double best=-1;
        for(int i=0;i<n;++i)if(b.hi[i]-b.lo[i]>1){
            double width=std::sqrt(double(b.hi[i]))-std::sqrt(double(b.lo[i]));
            if(width>best){best=width;k=i;}
        }
        if(k<0){++counts[4];continue;}
        double u=std::sqrt(double(b.lo[k])),v=std::sqrt(double(b.hi[k]));
        int cut=std::clamp(int((u+v)*(u+v)/4+.5),b.lo[k]+1,b.hi[k]-1);
        Box right=b;right.lo[k]=cut;b.hi[k]=cut;
        stack.push_back(right);stack.push_back(b);
    }
    counts[5]=stack.size();
    return stack.empty() && counts[4]==0;
}

extern "C" int weight_general(const std::int64_t *x,const std::int64_t *y,int n,
                              std::int64_t d,int rounding,std::int64_t cap,std::int64_t *counts){
    return search_weight(x,y,n,d,rounding,cap,counts,nullptr,nullptr,1);
}

// The caller must supply proven per-site score bounds with the given common scale.
extern "C" int weight_general_bounded(const std::int64_t *x,const std::int64_t *y,int n,
        std::int64_t d,int rounding,std::int64_t cap,std::int64_t *counts,
        const std::int64_t *lo,const std::int64_t *hi,std::int64_t scale){
    if(!lo||!hi)return -1;
    return search_weight(x,y,n,d,rounding,cap,counts,lo,hi,scale);
}
