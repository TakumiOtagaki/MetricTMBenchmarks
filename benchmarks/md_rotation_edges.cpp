// Four quaternion charts, with translation-free directed two-site discrepancies.
// The exported kernel is for L=22, d=6000 on a nearest 10^-4 angstrom source grid.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using I=int64_t;
using V=std::array<I,3>;
using Q=std::array<I,4>;
namespace {
#ifndef MT_ROT_EDGE_LENGTH
#define MT_ROT_EDGE_LENGTH 22
#endif
#ifndef MT_ROT_EDGE_SCALE
#define MT_ROT_EDGE_SCALE 6000
#endif
constexpr int N=MT_ROT_EDGE_LENGTH, D=MT_ROT_EDGE_SCALE, STEP=8, U=1000000, CAP=16*D/STEP;
static_assert(N>=2 && N<=256 && D>=8 && D<=100000,"verified input range");
constexpr I FS=65536;
I sqr(const V &v){return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];}
I root(I x){
#ifdef MT_ROT_INTEGER_REPLAY
    if(x==0)return 0;
    int bits=64-__builtin_clzll(static_cast<uint64_t>(x));
    I r=I(1)<<((bits+1)/2);
    while(true){I v=(r+x/r)/2;if(v>=r)return r;r=v;}
#else
    I r=I(std::sqrt(double(x)));
    while((r+1)*(r+1)<=x)++r;
    while(r*r>x)--r;
    return r;
#endif
}
I ceilroot(I x){I r=root(x);return r+(r*r<x);}
struct Table{
    int pen[CAP+1],loss[CAP+1];
    Table(){for(int k=0;k<=CAP;++k){
        I g=I(k)*STEP,p=g*g,d=I(D)*D;
        loss[k]=int(U*p/(p+d));
        pen[k]=3*p<=4*d?int(2*U*p/(4*d+p)):int(U*(3*g-ceilroot(p+4*d))/(2*g));
    }}
};
const Table T;
int bin(I g){return int(std::clamp<I>(g/STEP,0,CAP));}
struct Engine{
    V x[N],y[N],z[N];
    I length[N][N],basic[N][N],error[N][N],radius[N][N];
    int w[N][N],epoch[N][N]{},stamp=0,pi[N];
    bool secant=false; int boxes,cap,levels,visits=0,deepest=0,clipped[3]{};
    bool directed(int a,int b,I angle){
        if(epoch[a][b]==stamp)return true;
        if(a==b){radius[a][b]=0;error[a][b]=6;w[a][b]=0;epoch[a][b]=stamp;return true;}
        V v;
        for(int j=0;j<3;++j)v[j]=z[a][j]-z[b][j];
        I e=(angle*length[a][b]+FS-1)/FS+6;
        I g=std::max<I>(basic[a][b],root(sqr(v))-e);
        error[a][b]=error[b][a]=e;radius[a][b]=radius[b][a]=g;
        w[a][b]=w[b][a]=T.pen[bin(g)];
        epoch[a][b]=epoch[b][a]=stamp;
        return true;
    }
    // One orthant/subbox for the residual of a hypothetical best-fitting
    // site a, whose norm must be at most d/2 at cutoff 0.8.
    bool anchor_box(int a,const V &lo,const V &hi) const {
        V nearest;
        for(int k=0;k<3;++k)nearest[k]=std::max({I(0),lo[k],-hi[k]});
        I minimum=root(sqr(nearest));
        if(2*minimum>D)return true;
        I sum=0,low[N],largest_error=0;
        for(int j=0;j<N;++j){
            if(j!=a){
                for(int k=0;k<3;++k){
                    I h=z[j][k]-z[a][k];
                    nearest[k]=std::max({I(0),lo[k]+h,-hi[k]-h});
                }
            }
            low[j]=j==a?minimum:std::max(minimum,root(sqr(nearest))-error[a][j]);
            sum+=T.loss[bin(low[j])];
            if(5*sum>I(N)*U)return true;
            largest_error=std::max(largest_error,error[a][j]);
        }
        if(!secant||largest_error>D)return false;
        using Wide=__int128;
        const I d2=I(D)*D, scale=1024*d2;
        Wide intercept=0, floor=0;
        I weight_sum=0;
        V moment{};
        for(int j=0;j<N;++j){
            V v,far;
            for(int k=0;k<3;++k){
                v[k]=z[j][k]-z[a][k];far[k]=std::max(std::abs(lo[k]+v[k]),std::abs(hi[k]+v[k]));
            }
            I length=ceilroot(sqr(far)),e=j==a?0:error[a][j];
            I sq1=low[j]*low[j],sq2=(length+e)*(length+e);
            I w=std::clamp<I>(I(std::round(1024.*d2/(d2+sq1)*d2/(d2+sq2))),0,1024);
            Wide best=0;
            for(I val:{sq1,sq2}){
                I den=d2+val;
                I upper=(U*d2+den-1)/den;
                best=std::max(best,Wide(scale)*upper+Wide(U)*w*val);
            }
            intercept+=best;weight_sum+=w;
            floor+=Wide(w)*(sqr(v)-2*e*length);
            for(int k=0;k<3;++k)moment[k]+=w*v[k];
        }
        if(!weight_sum)return false;
        for(int k=0;k<3;++k){
            I m=moment[k],a0=lo[k],b0=hi[k];
            if(-m<weight_sum*a0)floor+=Wide(weight_sum)*a0*a0+Wide(2)*m*a0;
            else if(-m>weight_sum*b0)floor+=Wide(weight_sum)*b0*b0+Wide(2)*m*b0;
            else floor-=(Wide(m)*m+weight_sum-1)/weight_sum;
        }
        floor=std::max<Wide>(0,floor);
        return 5*(intercept-Wide(U)*floor)<Wide(4)*N*scale*U;
    }
    bool box_cover(int a,const V &lo,const V &hi,int remaining) const{
        if(anchor_box(a,lo,hi))return true;
        if(!remaining)return false;
        V mid;
        for(int k=0;k<3;++k)mid[k]=lo[k]+(hi[k]-lo[k])/2;
        for(int bits=0;bits<8;++bits){
            V l,h;
            for(int k=0;k<3;++k){
                bool pos=(bits>>k)&1;
                l[k]=pos?mid[k]:lo[k];
                h[k]=pos?hi[k]:mid[k];
            }
            if(!box_cover(a,l,h,remaining-1))return false;
        }
        return true;
    }
    bool rejected(const Q &q){
        ++stamp;
        I s=q[0],a=q[1],b=q[2],c=q[3],n=s*s+a*a+b*b+c*c;
        I mat[3][3]={{n-2*(b*b+c*c),2*(a*b-c*s),2*(a*c+b*s)},
                     {2*(a*b+c*s),n-2*(a*a+c*c),2*(b*c-a*s)},
                     {2*(a*c-b*s),2*(b*c+a*s),n-2*(a*a+b*b)}};
        for(int i=0;i<N;++i)for(int k=0;k<3;++k){
            __int128 sum=0;
#ifdef MT_ROT_INTEGER_REPLAY
            // Rodrigues' quaternion expression, independent of the matrix above.
            I u[3]={a,b,c},cross[3];
            for(int j=0;j<3;++j)cross[j]=u[(j+1)%3]*x[i][(j+2)%3]-u[(j+2)%3]*x[i][(j+1)%3];
            sum=__int128(n)*x[i][k]+2*(__int128(s)*cross[k]+__int128(u[(k+1)%3])*cross[(k+2)%3]-__int128(u[(k+2)%3])*cross[(k+1)%3]);
#else
            for(int j=0;j<3;++j)sum+=__int128(mat[k][j])*x[i][j];
#endif
            sum+=(sum>=0?n/2:-n/2);
            z[i][k]=I(sum/n)-y[i][k];
        }
        const I angle=std::min<I>(2*FS,root(12*FS*FS/n)+1);
        I packed=0;
        for(int i=0;i<N;++i){
            int j=pi[i];
            directed(i,j,angle);packed+=w[i][j];
            if(5*packed>I(2)*N*U){++clipped[0];return true;}
        }
        bool used_boxes=false;
        for(int h=0;h<N;++h){
            for(int j=0;j<N;++j)directed(h,j,angle);
            bool viable=false;
            for(int split=0;split<4;++split){
                I low=D*split/8, high=(D*(split+1)+7)/8;
                int e[N];I total=0;
                for(int j=0;j<N;++j){
                    e[j]=T.loss[bin(std::max(low,radius[h][j]-high))];
                    total+=e[j];
                }
                if(5*total>I(N)*U)continue;
                total=0;
                for(int j=0;j<N;++j)total+=std::max(w[j][pi[j]],e[j]+e[pi[j]]);
                if(5*total<=I(2)*N*U){viable=true;break;}
            }
            if(!viable)continue;
            if(boxes<0)return false;
            used_boxes=true;
            const I bound=(D+1)/2;
            V lo{-bound,-bound,-bound},hi{bound,bound,bound};
            // At very broad rotations, translation refinement pays little.
            if(!box_cover(h,lo,hi,n>=64?boxes:0))return false;
        }
        ++clipped[used_boxes?2:1];return true;
    }
    bool cover(int chart,Q q,int depth){
        if(visits>=cap)return false;
        ++visits;deepest=std::max(deepest,depth);
        if(rejected(q))return true;
        if(depth>=levels)return false;
        for(int bits=0;bits<8;++bits){
            Q v=q;int k=0;
            for(int j=0;j<4;++j){v[j]=2*q[j];if(j!=chart)v[j]+=((bits>>k++)&1)?1:-1;}
            if(!cover(chart,v,depth+1))return false;
        }
        return true;
    }
};
}
extern "C" int md_rotation_edges(const int64_t *x,const int64_t *y,const int32_t *perm,
                                 int cap,int levels,int boxes,int64_t *stats){
    bool secant=boxes>=10;
    if(secant)boxes-=10;
    if(cap<1||cap>10000000||levels<1||levels>18||boxes< -1||boxes>4)return -1;
    Engine e;e.cap=cap;e.levels=levels;e.boxes=boxes;e.secant=secant;
    bool seen[N]{};
    for(int i=0;i<N;++i){
        if(perm[i]<0||perm[i]>=N||seen[perm[i]])return -1;
        e.pi[i]=perm[i];seen[perm[i]]=true;
        for(int k=0;k<3;++k){
            if(x[3*i+k]<-5000000||x[3*i+k]>5000000||y[3*i+k]<-5000000||y[3*i+k]>5000000)return -1;
            e.x[i][k]=x[3*i+k];e.y[i][k]=y[3*i+k];
        }
    }
    for(int i=0;i<N;++i)for(int j=0;j<N;++j){
        V a,b;
        for(int k=0;k<3;++k){a[k]=e.x[i][k]-e.x[j][k];b[k]=e.y[i][k]-e.y[j][k];}
        I lx=root(sqr(a)),ly=root(sqr(b));
        e.length[i][j]=lx+1;
        e.basic[i][j]=std::max<I>(0,std::abs(lx-ly)-5);
    }
    bool yes=true;
    for(int chart=0;chart<4;++chart){Q q{};q[chart]=1;if(!e.cover(chart,q,0)){yes=false;break;}}
    stats[0]=e.visits;stats[1]=e.deepest;
    for(int k=0;k<3;++k)stats[k+2]=e.clipped[k];
    return yes;
}
extern "C" int md_rotation_length(){return N;}
extern "C" int md_rotation_scale(){return D;}
