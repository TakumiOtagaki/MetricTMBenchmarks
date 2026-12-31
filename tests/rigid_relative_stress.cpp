// g++ -O2 -std=c++17 tests/rigid_relative_stress.cpp -o /tmp/relative-test
#include "../benchmarks/rigid_search/relative.cpp"
#include <iostream>
#include <random>

using L3=std::array<long double,3>;
using L4=std::array<long double,4>;
L3 rotate(const L4& q,const L3& x) {
    const auto w=q[0],a=q[1],b=q[2],c=q[3];
    const auto n=w*w+a*a+b*b+c*c, dot=a*x[0]+b*x[1]+c*x[2];
    L3 cross={b*x[2]-c*x[1],c*x[0]-a*x[2],a*x[1]-b*x[0]};
    L3 result;
    for(int k=0;k<3;k++)result[k]=((2*w*w-n)*x[k]+2*q[k+1]*dot+2*w*cross[k])/n;
    return result;
}
int main() {
    std::mt19937_64 gen(813021);
    auto uniform=[&](long double low,long double high){return std::uniform_real_distribution<long double>(low,high)(gen);};
    int cuts=0;
    for(int ex=0;ex<30000;++ex){
        RelativeSearch s;s.d=30000;s.d_lower=s.d-1;s.d2=s.d*s.d;s.length=8;s.tau_num=1;s.tau_den=2;s.use_curvature=true;
        const int chart=ex%4;Q q;L4 cq,rq;
        for(int k=0;k<4;k++){q[k]=(k==chart ? 4096 : std::llround(uniform(-4000,4000)));cq[k]=q[k];rq[k]=q[k]+(k==chart ? 0 : uniform(-1,1));}
        const int half=1+ex%60;
        Box box={V{-half,-half,-half},V{half,half,half}};
        L3 translation;
        for(auto& k:translation)k=uniform(-half,half);
        long double total=0,d=uniform(s.d_lower,s.d);
        for(int i=0;i<s.length;++i) {
            V p,y,del;
            L3 original,dy,disp;
            for(int k=0;k<3;++k){
                p[k]=std::llround(uniform(-45000,45000));
                del[k]=ex%8==0 ? 0 : std::llround(uniform(-40000,40000));
                original[k]=p[k]+uniform(-.5,.5);
                disp[k]=(del[k]+uniform(-.5,.5))/GRID_RATIO;
            }
            L3 px=rotate(cq,original),dd=rotate(cq,disp);
            for(int k=0;k<3;++k){
                y[k]=std::llround(px[k]+(ex%2 ? 10 : -10)*dd[k]+uniform(-100,100));
                dy[k]=y[k]+uniform(-.5,.5);
            }
            auto b=rotate(rq,original);
            auto drift=rotate(rq,disp);
            long double e2=0,h2=0;
            for(int k=0;k<3;++k){auto e=b[k]+translation[k]-dy[k];e2+=e*e;h2+=(e+drift[k])*(e+drift[k]);}
            total+=d*d/(d*d+h2)-d*d/(d*d+e2);
            s.x.push_back(p);s.y.push_back(y);s.size2.push_back(norm2(p));
            s.delta.push_back(del);s.delta_radius.push_back(floor_root(norm2(del))+2);
        }
        Cell cell;
        if(!s.geometry(q,cell))return 3;
        if(s.dominates(q,cell,box)){
            if(total<=0)return 1;
            ++cuts;
        }
    }
    int reduced=0;
    for(int ex=0;ex<18000;++ex){
        RelativeSearch s;s.d=10000;s.d_lower=9999;s.d2=s.d*s.d;s.length=12;s.tau_num=1;s.tau_den=2;s.use_curvature=true;
        Q q;L4 trueq;
        const int c=ex%4;
        for(int k=0;k<4;k++){q[k]=(k==c ? 1024 : std::llround(uniform(-980,980)));trueq[k]=q[k]+(k==c ? 0 : uniform(-1,1));}
        L3 t,offset;for(auto& k:t)k=uniform(-5000,5000);
        L3 previous;
        for(int i=0;i<s.length;++i){
            if(i%2==0)for(auto& k:offset)k=uniform(-5000,5000);
            V x,y;L3 original;
            for(int k=0;k<3;++k){
                original[k]=ex%2==0 && i%2==1 ? previous[k] : uniform(-50000,50000);
                x[k]=std::llround(original[k]);
            }
            previous=original;
            auto rot=rotate(trueq,original);
            for(int k=0;k<3;++k)y[k]=std::llround(rot[k]+t[k]+(i%2 ? -1:1)*offset[k]);
            s.x.push_back(x);s.y.push_back(y);s.size2.push_back(norm2(x));
        }
        Cell cell;
        if(!s.geometry(q,cell))return 4;
        Box box;
        for(int k=0;k<3;++k){
            box[0][k]=static_cast<I>(std::floor(t[k]))-std::llround(uniform(10,2200));
            box[1][k]=static_cast<I>(std::ceil(t[k]))+std::llround(uniform(10,2200));
        }
        const auto before=box;
        if(!s.stationary_translation(cell,box))return 5;
        for(int k=0;k<3;++k)if(t[k]<box[0][k] || t[k]>box[1][k])return 6;
        if(box!=before)++reduced;
        if(ex%2==0 && !s.torque_possible(cell,box))return 7;
    }
    std::cout << reduced << " tightened boxes out of 18000 exact stationary translations, zero lost\n";
    std::cout << "30000 uncertain poses; " << cuts << " strict relative cell cuts, zero contradictions\n";
    return cuts>3000 && reduced>3000 ? 0:2;
}
