// Independent dense R2454 fractional assignment on original-decimal length intervals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
namespace {
using I=int64_t;
constexpr int L=22,E=L*(L-1)/2, D=600000,U=10000000,STEP=32,MAXBIN=20*D/STEP;
int exact_pen(I gap){
    if(gap<=0)return 0;
    I v=gap*gap,d2=I(D)*D;
    if(3*v<=4*d2)return int((__int128(2)*U*v)/(4*d2+v));
    I square=v+4*d2;
    I r=I(std::sqrt(double(square)));
    while((r+1)*(r+1)<=square)++r;
    while(r*r>square)--r;
    if(r*r<square)++r;
    return int(I(U)*(3*gap-r)/(2*gap));
}
int lut[MAXBIN+1];
int edge[L][L];
int index_sorted(int i,int j){if(i>j)std::swap(i,j);return i*(2*L-i-1)/2+j-i-1;}
struct Pair {
    const int32_t *x,*y;
    int get(int e,bool precise=false) const {
        I g=std::max<I>(0,std::abs(I(x[e])-y[e])-1);
        return precise?exact_pen(g):lut[std::min<I>(g/STEP,MAXBIN)];
    }
    bool fixed(const int32_t *matching) const{
        for(int m=0;m<8;++m){
            int total=0;
            for(int k=0;k<L/2;++k){total+=get(matching[m*L/2+k]);if(5*total>L*U)return true;}
        }
        return false;
    }
    bool forward(bool reverse) const{
        bool used[L]{};int total=0;
        for(int s=0;s<L;++s){
            int i=reverse?L-s-1:s;
            if(used[i])continue;
            int best=-1;I gap=-1;
            for(int b=s+1;b<L;++b){
                int j=reverse?L-b-1:b;if(used[j])continue;
                int e=edge[i][j];I g=std::abs(I(x[e])-y[e]);
                if(g>gap){gap=g;best=j;}
            }
            if(best<0)break;
            used[i]=used[best]=true;total+=get(edge[i][best]);
            if(5*total>L*U)return true;
        }
        return false;
    }
    bool assignment(bool fine) const{
        int w[L][L]{};
        for(int i=0;i<L;++i)for(int j=i+1;j<L;++j)w[i][j]=w[j][i]=get(edge[i][j],fine);
        I u[L+1]{},v[L+1]{};
        int p[L+1]{},prev[L+1]{};
        for(int i=1;i<=L;++i){
            p[0]=i;int j0=0;
            I slack[L+1];bool used[L+1]{};
            std::fill(slack,slack+L+1,I(1)<<55);
            do{
                used[j0]=true;int r=p[j0],j1=0;I delta=I(1)<<55;
                for(int j=1;j<=L;++j)if(!used[j]){
                    I c=-I(w[r-1][j-1])-u[r]-v[j];
                    if(c<slack[j]){slack[j]=c;prev[j]=j0;}
                    if(slack[j]<delta){delta=slack[j];j1=j;}
                }
                for(int j=0;j<=L;++j)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else slack[j]-=delta;
                j0=j1;
            }while(p[j0]);
            do{int j1=prev[j0];p[j0]=p[j1];j0=j1;}while(j0);
        }
        bool visited[L]{};int total=0;
        for(int j=1;j<=L;++j){int row=p[j]-1;if(row<0||row>=L||visited[row])return false;
            visited[row]=true;total+=w[row][j-1];}
        return I(5)*total>I(2)*L*U;
    }
};
}
extern "C" int md_fractional_verify(const int32_t* lengths,int n,const int32_t* matching,
                                    uint8_t* stages,int64_t* counts) {
    if(n<2||n>20000)return -1;
    for(int k=0;k<=MAXBIN;++k)lut[k]=exact_pen(I(k)*STEP);
    for(int i=0;i<L;++i)for(int j=i+1;j<L;++j)edge[i][j]=edge[j][i]=index_sorted(i,j);
    for(int m=0;m<8;++m){
        bool used[L]{};
        for(int k=0;k<L/2;++k){
            int e=matching[m*L/2+k];if(e<0||e>=E)return -2;
            for(int i=0;i<L;++i)for(int j=i+1;j<L;++j)if(edge[i][j]==e){
                if(used[i]||used[j])return -3;used[i]=used[j]=true;
            }
        }
    }
    for(I h=0;h<I(n)*E;++h)if(lengths[h]<0||lengths[h]>200000000)return -4;
    std::fill(counts,counts+6,0);
    I h=0;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j,++h){
        Pair pair{lengths+I(i)*E,lengths+I(j)*E};
        int stage=0;
        if(pair.fixed(matching))stage=1;
        else if(pair.forward(false))stage=2;
        else if(pair.forward(true))stage=3;
        else if(pair.assignment(false))stage=4;
        else if(pair.assignment(true))stage=5;
        stages[h]=stage;++counts[stage];
    }
    return 0;
}
