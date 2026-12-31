// Fixed-correspondence, exact integer inputs. The upper bound at a chart center
// retains sub-grid coordinates for the Taylor test around a stationary pose.
#include "rigid_search/relative.cpp"

namespace {
struct PreciseSearch : RelativeSearch {
    I extra_visits=0;
    static constexpr I H=32, S=I(1)<<48, D=I(1)<<20;

    bool precise_taylor(const Q& q,const Cell& cell,const Box& box) const {
        I w=q[0],a=q[1],b=q[2],c=q[3],n=cell.quaternion_norm2;
        I mat[3][3]={{n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)},
                     {2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)},
                     {2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)}};
        V mid,half;
        for(int k=0;k<3;++k){
            mid[k]=(box[1][k]+box[0][k])*H/2;
            half[k]=(box[1][k]-box[0][k])*H/2;
            if(half[k]>d*H/3)return false;
        }
        const I h=floor_root(norm2(half))+1;
        const I A=floor_root(12*D*D/n)+1;
        const I ds=d*H,ds2=ds*ds;
        Wide grad[3]={},torque[3]={},upper=0;
        for(I i=0;i<length;++i){
            V p,r,g;Wide r2=0,p2=0;
            for(int k=0;k<3;++k){
                Wide num=0;
                for(int j=0;j<3;++j)num+=Wide(mat[k][j])*x[i][j]*H;
                p[k]=(num+(num>=0?n/2:-n/2))/n;
                r[k]=p[k]+mid[k]-H*y[i][k];
                r2+=Wide(r[k])*r[k];p2+=Wide(p[k])*p[k];
            }
            // These guards only decline the optional Taylor bound. They leave
            // a wide margin for int64 root products and int128 squared divisors.
            if(p2>(Wide(1)<<60) || r2>(Wide(1)<<60))return false;
            const I den=ds2+I(r2), plen=floor_root(I(p2))+1;
            upper+=(Wide(S)*ds2+den-1)/den;
            I l1=0;
            for(int k=0;k<3;++k){
                g[k]=(-Wide(2)*ds2*r[k]*S)/(Wide(den)*den);
                grad[k]+=g[k];l1+=std::abs(g[k]);
            }
            for(int k=0;k<3;++k)torque[k]+=Wide(p[(k+1)%3])*g[(k+2)%3]-Wide(p[(k+2)%3])*g[(k+1)%3];
            // A/D bounds 2 sin(theta/2). Rodrigues therefore bounds the
            // skew component by A/D and the remainder by A²/(2D²). The rounded center
            // p lies within one sub-tick of the exact center. Rotating p moves
            // that error by a norm-preserving map, so one sub-tick suffices.
            const I drift=h+I(ceil_nonnegative(Wide(A)*plen,D))+1;
            const I nonlinear=I(ceil_nonnegative(Wide(A)*A*plen,Wide(2)*D*D))+1;
            upper+=Wide(nonlinear)*l1+2*drift+ceil_nonnegative(Wide(S)*drift*drift,Wide(4)*ds2);
            if(tau_den*upper>=Wide(tau_num)*length*S)return false;
        }
        for(int k=0;k<3;++k){
            upper+=(grad[k]<0?-grad[k]:grad[k])*half[k];
            upper+=ceil_nonnegative((torque[k]<0?-torque[k]:torque[k])*A,D);
        }
        return tau_den*upper<Wide(tau_num)*length*S;
    }

    bool extra(const Q& q,const Cell& cell,Box box,int depth){
        ++extra_visits;
        if(!stationary_translation(cell,box) || !torque_possible(cell,box) || precise_taylor(q,cell,box))return true;
        if(RelativeSearch::translations_done(q,cell,box,0))return true;
        if(depth<=0)return false;
        int k=0;
        for(int j=1;j<3;++j)if(box[1][j]-box[0][j]>box[1][k]-box[0][k])k=j;
        if(box[1][k]-box[0][k]<=1)return false;
        const I mid=box[0][k]+(box[1][k]-box[0][k])/2;
        Box left=box;left[1][k]=mid;box[0][k]=mid;
        return extra(q,cell,left,depth-1)&&extra(q,cell,box,depth-1);
    }

    bool visit(int chart,const Q& q,int depth){
        if(rotations>=max_nodes)return false;
        ++rotations;deepest=std::max<I>(deepest,depth);
        Cell cell;
        if(!geometry(q,cell))return true;
        if(RelativeSearch::translations_done(q,cell,cell.translation,depth<3?0:translation_depth))return true;
        if(depth>=13 && extra(q,cell,cell.translation,30))return true;
        if(depth>=DEPTH_LIMIT)return false;
        for(int bits=0;bits<8;++bits){
            Q child;int k=0;
            for(int j=0;j<4;++j){child[j]=2*q[j];if(j!=chart)child[j]+=((bits>>(k++))&1)?1:-1;}
            if(!visit(chart,child,depth+1))return false;
        }
        return true;
    }
};
}

extern "C" int md_exact_stationary(const I* x,const I* y,I d,I cap,int depth,const I* weights,I sse,I num,I den,I* stats){
    if(!x||!y||!weights||!stats||d<1||d>1000000||cap<1||depth<0||depth>36||sse<0||num<1||den<=num||den>1000000||10*num<den)return -1;
    PreciseSearch z;
    z.length=22;z.d=d;z.d_lower=d;z.d2=d*d;z.max_nodes=cap;z.translation_depth=depth;z.tau_num=num;z.tau_den=den;
    z.use_curvature=true;z.least_squares=sse;
    V ox{},oy{};
    for(int i=0;i<66;++i){
        if(x[i]<-COORD_LIMIT||x[i]>COORD_LIMIT||y[i]<-COORD_LIMIT||y[i]>COORD_LIMIT)return -1;
        ox[i%3]+=x[i];oy[i%3]+=y[i];
    }
    for(int k=0;k<3;++k){ox[k]/=22;oy[k]/=22;}
    for(int i=0;i<22;++i){
        V a,b;
        if(weights[i]<0||weights[i]>1024)return -1;
        for(int k=0;k<3;++k){a[k]=x[3*i+k]-ox[k];b[k]=y[3*i+k]-oy[k];}
        z.x.push_back(a);z.y.push_back(b);z.size2.push_back(norm2(a));z.weights.push_back(weights[i]);
    }
    int status=1;
    for(int ch=0;ch<4;++ch){Q q{};q[ch]=1;if(!z.visit(ch,q,0)){status=0;break;}}
    stats[0]=z.rotations;stats[1]=z.translations;stats[2]=z.extra_visits;stats[3]=z.deepest;
    return status;
}
