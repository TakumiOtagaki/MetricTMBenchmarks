// Threshold decision for fixed correspondence using an integer rotation cover.
// Input points are rounded to the nearest 1/10000 angstrom per component.
// The mathematical contract and exhaustive coverage are in rigid_search.md.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using I = int64_t;
using V = std::array<I,3>;
using Q = std::array<I,4>;
using Box = std::array<V,2>;
constexpr I PRECISION = 1000000;
constexpr I COORD_LIMIT = 10000000;
// Existing archive proof runs used 17. A separately compiled high-precision
// library may extend the quaternion chart; keep squared norms in int64.
#ifndef METRICTM_ROTATION_DEPTH
#define METRICTM_ROTATION_DEPTH 17
#endif
constexpr I DEPTH_LIMIT = METRICTM_ROTATION_DEPTH;
static_assert(DEPTH_LIMIT >= 1 && DEPTH_LIMIT <= 21, "unsupported chart depth");

// Translation only bisects integer intervals at their midpoints. Subdivision
// depth is a recursion budget, never a shift count or exponent in a product.
#ifndef METRICTM_TRANSLATION_DEPTH
#define METRICTM_TRANSLATION_DEPTH 25
#endif
constexpr int TRANSLATION_DEPTH_LIMIT = METRICTM_TRANSLATION_DEPTH;
static_assert(TRANSLATION_DEPTH_LIMIT >= 0 && TRANSLATION_DEPTH_LIMIT <= 36,
              "unsupported translation depth");

I norm2(const V& x) { return x[0]*x[0]+x[1]*x[1]+x[2]*x[2]; }

// The floating estimate never defines the result.
I floor_root(I n) {
    I r = static_cast<I>(std::sqrt(static_cast<double>(n)));
    while ((r+1)*(r+1)<=n) ++r;
    while (r*r>n) --r;
    return r;
}

struct Cell {
    std::vector<V> center;
    std::vector<I> error;
    Box translation;
    I quaternion_norm2=1;
};

struct Search {
    std::vector<V> x, y;
    std::vector<I> size2, weights;
    I least_squares=0;
    I tau_num=4, tau_den=5;
    bool local_quadratic=false, use_taylor=false, use_contraction=false, use_curvature=false;
    I d, d2, length, max_nodes, translation_depth;
    I rotations=0, translations=0, clipped=0, deepest=0;

    bool geometry(const Q& q, Cell& cell) const {
        const I w=q[0], a=q[1], b=q[2], c=q[3], n=w*w+a*a+b*b+c*c;
        cell.quaternion_norm2=n;
        const I mat[3][3]={{n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)},
                             {2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)},
                             {2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)}};
        cell.center.resize(length);
        cell.error.resize(length);
        for (I i=0;i<length;++i) {
            for (int k=0;k<3;++k) {
                __int128 sum=0;
                for (int j=0;j<3;++j) sum+=static_cast<__int128>(mat[k][j])*x[i][j];
                if (use_curvature) sum += (sum>=0 ? n/2 : -n/2);
                cell.center[i][k]=y[i][k]-static_cast<I>(sum/n);
            }
            // <sqrt(3) truncation + <=sqrt(3) input rounding, and one root unit.
            cell.error[i]=floor_root(12*size2[i]/n)+(use_curvature ? 4:5);
        }
        for (int k=0;k<3;++k) {
            cell.translation[0][k]=std::numeric_limits<I>::lowest();
            cell.translation[1][k]=std::numeric_limits<I>::max();
        }
        std::vector<I> low(length), high(length);
        for (I eighths: {8,11,12,16,20,24,32,48}) {
            // r >= (eighths/8) d sqrt((1-tau)/tau), with an integer ceiling.
            using Wide = __int128;
            Wide top=Wide(d2)*(tau_den-tau_num)*eighths*eighths;
            I bottom=tau_num*64;
            I radius=floor_root(static_cast<I>(top/bottom));
            if (Wide(radius)*radius*bottom<top) ++radius;
            const I r2=radius*radius;
            I outside=static_cast<I>(Wide(length)*(tau_den-tau_num)*(d2+r2)/(Wide(tau_den)*r2));
            const I count=std::max<I>(1,length-outside);
            for (int k=0;k<3;++k) {
                for (I i=0;i<length;++i) {
                    low[i]=cell.center[i][k]-cell.error[i]-radius;
                    high[i]=cell.center[i][k]+cell.error[i]+radius;
                }
                std::nth_element(low.begin(),low.begin()+count-1,low.end());
                std::nth_element(high.begin(),high.begin()+length-count,high.end());
                cell.translation[0][k]=std::max(cell.translation[0][k],low[count-1]);
                cell.translation[1][k]=std::min(cell.translation[1][k],high[length-count]);
                if (cell.translation[0][k]>cell.translation[1][k]) return false;
            }
        }
        return true;
    }

    // f(s)=d²/(d²+s) is convex in squared residual s. The maximum of
    // f(s)+w*s/(1024*d²) on [a,b] occurs at an endpoint. Subtracting a
    // global lower bound on sum w*s restores the rigid coupling among sites.
    bool quadratic_reject(const Cell& cell, const Box& t) const {
        using Wide = __int128;
        const Wide scale=Wide(1024)*d2;
        const Wide limit=Wide(tau_num)*length*PRECISION*scale;
        Wide sum=-Wide(least_squares)*PRECISION;
        for (I i=0;i<length;++i) {
            V near,far;
            for (int k=0;k<3;++k) {
                I left=t[0][k]-cell.center[i][k], right=t[1][k]-cell.center[i][k];
                near[k]=std::max({I(0),left,-right});
                far[k]=std::max(std::abs(left),std::abs(right));
            }
            I lo=std::max<I>(0,floor_root(norm2(near))-cell.error[i]);
            I hi=floor_root(norm2(far))+1+cell.error[i];
            Wide largest=0;
            for (I radius: {lo,hi}) {
                I sq=radius*radius, den=d2+sq, num=PRECISION*d2;
                I score=num/den+(num%den!=0);
                largest=std::max(largest,scale*score+Wide(PRECISION)*weights[i]*sq);
            }
            sum+=largest;
            if (tau_den*sum>=limit) return false;
        }
        return tau_den*sum<limit;
    }

    // A cell-specific secant in squared residual. All sites must share one
    // translation. Its weighted least-squares minimum in a box is explicit.
    bool local_reject(const Cell& cell, const Box& box) const {
        using Wide = __int128;
        constexpr I B=1024;
        const Wide scale=Wide(B)*d2;
        I total_weight=0;
        V moment={};
        Wide intercept=0, second_moment=0, uncertainty=0;
        for (I i=0;i<length;++i) {
            V near,far;
            for (int k=0;k<3;++k) {
                I l=box[0][k]-cell.center[i][k], r=box[1][k]-cell.center[i][k];
                near[k]=std::max({I(0),l,-r});
                far[k]=std::max(std::abs(l),std::abs(r));
            }
            I e=cell.error[i], center_hi=floor_root(norm2(far))+1;
            I lo=std::max<I>(0,floor_root(norm2(near))-e), hi=center_hi+e;
            I a=lo*lo, b=hi*hi;
            // Only chooses a weight. Every integer in [0,B] gives a valid test.
            I w=std::clamp<I>(std::llround(double(B)*d2/(d2+a)*d2/(d2+b)),0,B);
            total_weight+=w;
            for (int k=0;k<3;++k) moment[k]+=w*cell.center[i][k];
            second_moment+=Wide(w)*norm2(cell.center[i]);
            uncertainty+=Wide(2)*w*e*center_hi;
            Wide largest=0;
            for (I sq: {a,b}) {
                I den=d2+sq, num=PRECISION*d2;
                I score=num/den+(num%den!=0);
                largest=std::max(largest,scale*score+Wide(PRECISION)*w*sq);
            }
            intercept+=largest;
        }
        if (!total_weight) return false;
        Wide floor=second_moment-uncertainty;
        for (int k=0;k<3;++k) {
            I l=box[0][k], r=box[1][k], v=moment[k];
            if (v<total_weight*l) floor+=Wide(total_weight)*l*l-Wide(2)*v*l;
            else if (v>total_weight*r) floor+=Wide(total_weight)*r*r-Wide(2)*v*r;
            else floor-=(Wide(v)*v+total_weight-1)/total_weight;
        }
        floor=std::max<Wide>(0,floor);
        return tau_den*(intercept-Wide(PRECISION)*floor)<Wide(tau_num)*length*PRECISION*scale;
    }

    // Ratio of a safe local upper Hessian eigenvalue to its global
    // maximum 1/(2 d^2), rounded upward on a 1/1024 table.
    I curvature_ratio(const V& r,I drift) const {
        static const auto ratios=[]() {
            std::array<I,4097> values{};
            for (I k=0;k<=4096;++k) {
                const I den=(64+k)*(64+k)*(64+k);
                const I num=std::max<I>(0,12*k-256)*4096*1024;
                values[k]=(num+den-1)/den;
            }
            return values;
        }();
        const I length_floor=floor_root(norm2(r));
        const I lo=std::max<I>(0,length_floor-drift);
        const I hi=length_floor+1+drift;
        using Wide=__int128;
        if (Wide(hi)*hi<d2)
            return ratios[static_cast<I>((Wide(64)*hi*hi+d2-1)/d2)];
        if (Wide(lo)*lo>d2)
            return ratios[static_cast<I>(std::min<Wide>(4096,Wide(64)*lo*lo/d2))];
        return 1024;
    }

    // Aggregate translation gradients and rotational torques before taking
    // their absolute values. At a stationary pose both first-order terms vanish.
    bool taylor_reject(const Cell& cell,const Box& box) const {
        using Wide=__int128;
        constexpr I S=I(1)<<36, D=I(1)<<20;
        const I A=std::min(2*D,floor_root(12*D*D/cell.quaternion_norm2)+1);
        V mid,half;
        for (int k=0;k<3;++k) {
            mid[k]=box[0][k]+(box[1][k]-box[0][k])/2;
            half[k]=box[1][k]-mid[k];
        }
        const I h=floor_root(norm2(half))+1;
        if (2*h>d || cell.quaternion_norm2<100) return false;
        Wide upper=0, torque[3]={}, grad[3]={};
        const Wide limit=Wide(tau_num)*length*S;
        for (I i=0;i<length;++i) {
            V r,p,g;
            for (int k=0;k<3;++k) {
                r[k]=mid[k]-cell.center[i][k];
                p[k]=y[i][k]-cell.center[i][k];
            }
            const I den=d2+norm2(r);
            upper+=(Wide(S)*d2+den-1)/den;
            I gnorm=0;
            for (int k=0;k<3;++k) {
                g[k]=static_cast<I>((-Wide(2)*d2*r[k]*S)/(Wide(den)*den));
                grad[k]+=g[k];
                gnorm+=std::abs(g[k]);
            }
            for (int k=0;k<3;++k) torque[k]+=Wide(p[(k+1)%3])*g[(k+2)%3]-Wide(p[(k+2)%3])*g[(k+1)%3];
            const I plen=floor_root(norm2(p))+1;
            const I rounding=use_curvature ? 3 : 4;
            const I drift=h+(A*plen+D-1)/D+rounding;
            const Wide nonlinear=(Wide(A)*A*plen+Wide(2)*D*D-1)/(Wide(2)*D*D)+rounding;
            const I ratio=use_curvature ? curvature_ratio(r,drift):1024;
            const Wide denom=Wide(4096)*d2;
            upper+=nonlinear*gnorm+2*drift+(Wide(ratio)*S*drift*drift+denom-1)/denom;
            if (tau_den*upper>=limit) return false;
        }
        Wide torque_sum=0,torque_largest=0;
        for (int k=0;k<3;++k) {
            upper+=(grad[k]>=0 ? grad[k]:-grad[k])*half[k];
            Wide size=torque[k]>=0 ? torque[k]:-torque[k];
            torque_sum+=size;
            torque_largest=std::max(torque_largest,size);
            if (!use_curvature) upper+=(size*A+D-1)/D;
        }
        // Euclidean norm <= largest + half the sum of the other magnitudes.
        if (use_curvature) upper+=((torque_sum+torque_largest)*A+2*D-1)/(2*D);
        return tau_den*upper<limit;
    }

    // If all the other sites attain their individual upper bounds, how
    // much must this site still score? A positive answer confines translation
    // to a ball around its site center. Intersect its coordinate projections.
    bool contract(const Cell& cell, Box& box, I sum) const {
        using Wide = __int128;
        if (Wide(tau_den)*(sum-PRECISION)>=Wide(tau_num)*length*PRECISION)
            return true;
        const Box initial=box;
        for (I i=0;i<length;++i) {
            V near;
            for (int k=0;k<3;++k)
                near[k]=std::max({I(0),initial[0][k]-cell.center[i][k],cell.center[i][k]-initial[1][k]});
            const I e=cell.error[i];
            const I a=std::max<I>(0,floor_root(norm2(near))-e);
            const I den=d2+a*a, num=PRECISION*d2;
            const I cap=num/den+(num%den!=0);
            const I needed=tau_num*length*PRECISION-tau_den*(sum-cap);
            if (needed<=0) continue;
            const I full=tau_den*PRECISION;
            if (needed>full) return false;
            Wide top=Wide(d2)*(full-needed);
            // Avoid forming a radius larger than this box can use.
            V far;
            for (int k=0;k<3;++k)
                far[k]=std::max(std::abs(initial[0][k]-cell.center[i][k]),std::abs(initial[1][k]-cell.center[i][k]));
            if (top>=Wide(needed)*norm2(far)) continue;
            I radius=floor_root(static_cast<I>(top/needed));
            if (Wide(radius)*radius*needed<top) ++radius;
            const I envelope=radius+e;
            for (int k=0;k<3;++k) {
                const I others=near[(k+1)%3]*near[(k+1)%3]+near[(k+2)%3]*near[(k+2)%3];
                const I available=envelope*envelope-others;
                if (available<0) return false;
                // Real translations may lie strictly between grid points.
                I extent=floor_root(available);
                if (extent*extent<available) ++extent;
                box[0][k]=std::max(box[0][k],cell.center[i][k]-extent);
                box[1][k]=std::min(box[1][k],cell.center[i][k]+extent);
                if (box[0][k]>box[1][k]) return false;
            }
        }
        return true;
    }

    bool translation_reject(const Cell& cell, Box t, int depth) {
        if (translations<std::numeric_limits<I>::max()) ++translations;
        I sum=0;
        const I nominal=PRECISION*d2;
        for (I i=0;i<length;++i) {
            V delta;
            for (int k=0;k<3;++k)
                delta[k]=std::max({I(0),t[0][k]-cell.center[i][k],cell.center[i][k]-t[1][k]});
            I residual=std::max<I>(0,floor_root(norm2(delta))-cell.error[i]);
            I denom=d2+residual*residual;
            sum+=nominal/denom+(nominal%denom!=0);
        }
        if (tau_den*sum<tau_num*length*PRECISION) return true;
        if (use_contraction && !contract(cell,t,sum)) return true;
        if (use_taylor && taylor_reject(cell,t)) return true;
        if (local_quadratic && t[1][0]-t[0][0]<=5*d && t[1][1]-t[0][1]<=5*d &&
            t[1][2]-t[0][2]<=5*d && local_reject(cell,t)) return true;
        if (!weights.empty() && quadratic_reject(cell,t)) return true;
        if (depth==0) return false;
        int axis=0;
        for (int k=1;k<3;++k) if (t[1][k]-t[0][k]>t[1][axis]-t[0][axis]) axis=k;
        if (t[1][axis]-t[0][axis]<=1) return false;
        const I mid=t[0][axis]+(t[1][axis]-t[0][axis])/2;
        Box sub=t;
        sub[1][axis]=mid;
        if (!translation_reject(cell,sub,depth-1)) return false;
        sub[0][axis]=mid;
        sub[1][axis]=t[1][axis];
        return translation_reject(cell,sub,depth-1);
    }

    bool region(int chart, Q q, int depth) {
        if (rotations>=max_nodes) return false;
        ++rotations;
        deepest=std::max<I>(deepest,depth);
        Cell cell;
        if (!geometry(q,cell)) { ++clipped; return true; }
        if (translation_reject(cell,cell.translation,depth<3 ? 0:translation_depth)) return true;
        if (depth>=DEPTH_LIMIT) return false;
        for (int bits=0;bits<8;++bits) {
            Q child;
            int k=0;
            for (int j=0;j<4;++j) {
                child[j]=2*q[j];
                if (j!=chart) child[j]+=((bits>>(k++))&1) ? 1 : -1;
            }
            if (!region(chart,child,depth+1)) return false;
        }
        return true;
    }
};
}

// Returns 1 only if all four quaternion charts were eliminated. Time/precision
// limits return 0. Restrict integer ranges before performing any products.
static int decide(const int64_t* x, const int64_t* y, int64_t length,
                             int64_t d, int64_t max_nodes, int translation_depth,
                             int64_t* statistics, const int64_t* weights, int64_t least_squares, bool local=false, I tau_num=4, I tau_den=5, bool taylor=false, bool contraction=false, bool curvature=false) {
    if (length<1 || length>10000 || d<1 || d>1000000 || max_nodes<1 ||
        translation_depth<0 || translation_depth>TRANSLATION_DEPTH_LIMIT) return -1;
    if (tau_den<2 || tau_den>1000000 || tau_num<=0 || tau_num>=tau_den ||
        10*tau_num<tau_den) return -1;
    Search search;
    search.tau_num=tau_num; search.tau_den=tau_den;
    search.local_quadratic=local; search.use_taylor=taylor; search.use_contraction=contraction; search.use_curvature=curvature;
    search.d=d; search.d2=d*d; search.length=length;
    search.max_nodes=max_nodes; search.translation_depth=translation_depth;
    if (weights) {
        if (least_squares<0) return -1;
        search.least_squares=least_squares;
        for (I i=0;i<length;++i) {
            if (weights[i]<0 || weights[i]>1024) return -1;
            search.weights.push_back(weights[i]);
        }
    }
    V ox{},oy{};
    for (I i=0;i<3*length;++i) {
        if (x[i]<-COORD_LIMIT || x[i]>COORD_LIMIT || y[i]<-COORD_LIMIT || y[i]>COORD_LIMIT)
            return -1;
        ox[i%3]+=x[i]; oy[i%3]+=y[i];
    }
    for (int k=0;k<3;++k) { ox[k]/=length; oy[k]/=length; }
    for (I i=0;i<length;++i) {
        V p,z;
        for (int k=0;k<3;++k) { p[k]=x[3*i+k]-ox[k]; z[k]=y[3*i+k]-oy[k]; }
        search.x.push_back(p); search.y.push_back(z); search.size2.push_back(norm2(p));
    }
    int status=1;
    for (int chart=0;chart<4;++chart) {
        Q q={0,0,0,0}; q[chart]=1;
        if (!search.region(chart,q,0)) { status=0; break; }
    }
    statistics[0]=search.rotations;
    statistics[1]=search.translations;
    statistics[2]=search.clipped;
    statistics[3]=search.deepest;
    return status;
}

extern "C" int rigid_reject(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats) {
    return decide(x,y,length,d,max_nodes,depth,stats,nullptr,0);
}

// least_squares must be a proven lower bound computed on the same x,y,weights.
extern "C" int rigid_reject_quadratic(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats, const int64_t* weights, int64_t least_squares) {
    return decide(x,y,length,d,max_nodes,depth,stats,weights,least_squares);
}

extern "C" int rigid_reject_local(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats) {
    return decide(x,y,length,d,max_nodes,depth,stats,nullptr,0,true);
}

extern "C" int rigid_reject_at(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats, int64_t numerator,
    int64_t denominator, int use_local) {
    if (use_local<0 || use_local>4) return -1;
    return decide(x,y,length,d,max_nodes,depth,stats,nullptr,0,use_local!=0,numerator,denominator,use_local>=2,use_local>=3,use_local==4);
}

extern "C" int rigid_reject_combined(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats, const int64_t* weights, int64_t least_squares) {
    return decide(x,y,length,d,max_nodes,depth,stats,weights,least_squares,true);
}

extern "C" int rigid_reject_taylor(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats) {
    return decide(x,y,length,d,max_nodes,depth,stats,nullptr,0,true,4,5,true);
}

// Same score cutoff and modes as rigid_reject_at, with one globally
// valid weighted-SSE lower bound supplied for these sites and weights.
extern "C" int rigid_reject_weighted_at(const int64_t* x, const int64_t* y, int64_t length,
    int64_t d, int64_t max_nodes, int depth, int64_t* stats, int64_t numerator,
    int64_t denominator, int mode, const int64_t* weights, int64_t least_squares) {
    if (mode<0 || mode>4 || weights==nullptr) return -1;
    return decide(x,y,length,d,max_nodes,depth,stats,weights,least_squares,
                  mode!=0,numerator,denominator,mode>=2,mode>=3,mode==4);
}
