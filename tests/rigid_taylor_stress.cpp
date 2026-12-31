// An independently evaluated feasible pose inside each sampled Taylor cell.
#include "../benchmarks/rigid_search/certify.cpp"
#include <iostream>
#include <random>

using Real = long double;
using RealVector = std::array<Real, 3>;

RealVector rotate_vector(const std::array<Real, 4>& q, const RealVector& p) {
    const Real w=q[0], a=q[1], b=q[2], c=q[3];
    const Real n=w*w+a*a+b*b+c*c;
    const RealVector cross={b*p[2]-c*p[1], c*p[0]-a*p[2], a*p[1]-b*p[0]};
    const RealVector twice={b*cross[2]-c*cross[1], c*cross[0]-a*cross[2],
                            a*cross[1]-b*cross[0]};
    RealVector result;
    for (int k=0; k<3; ++k) result[k]=p[k]+2*(w*cross[k]+twice[k])/n;
    return result;
}

bool check_curvature_bins() {
    using Wide=__int128;
    Search search;
    for (I scale: {17,64,257,1000}) {
        search.d=scale;
        search.d2=scale*scale;
        for (I distance=0; distance<=10*scale; ++distance) {
            for (I drift: {0,1,3,9,32}) {
                const I lo=std::max<I>(0,distance-drift), hi=distance+drift;
                // The radial eigenvalue peaks at r=d; both endpoints are exact
                // for this axis-aligned test residual.
                const I radius=std::clamp(scale,lo,hi);
                const I sq=radius*radius;
                const I denom=search.d2+sq;
                const I weight=search.curvature_ratio({distance,0,0},drift);
                const Wide rhs=Wide(4096)*search.d2*search.d2*std::max<I>(0,3*sq-search.d2);
                if (Wide(weight)*denom*denom*denom<rhs || weight<0 || weight>1024) return false;
            }
        }
    }
    return true;
}

int main() {
    std::mt19937_64 generator(10491547);
    auto uniform=[&](Real lo, Real hi) {
        return std::uniform_real_distribution<Real>(lo,hi)(generator);
    };
    int feasible=0, rejected=0, curved_rejected=0, near=0, contradictions=0, curved_contradictions=0;
    int near_contradictions=0;
    if (!check_curvature_bins()) return 1;
    for (int rep=0; rep<100000; ++rep) {
        Search search;
        search.d=std::uniform_int_distribution<int>(70,2000)(generator);
        search.d2=search.d*search.d;
        search.length=3+generator()%20;
        Q center={static_cast<I>(256L<<(generator()%7)),0,0,0};
        for (int k=1; k<4; ++k) center[k]=static_cast<I>(uniform(-center[0],center[0]));
        std::array<Real,4> q={static_cast<Real>(center[0]),0,0,0};
        for (int k=1; k<4; ++k) q[k]=center[k]+uniform(-1,1);
        RealVector translation={uniform(-4000,4000),uniform(-4000,4000),uniform(-4000,4000)};
        Box box;
        Real score=0;
        const Real noise=uniform(.2,1.);
        for (int k=0; k<3; ++k) {
            const I half=1+generator()%12;
            box[0][k]=static_cast<I>(std::floor(translation[k]))-half;
            box[1][k]=static_cast<I>(std::ceil(translation[k]))+half;
        }
        for (int i=0; i<search.length; ++i) {
            RealVector x, residual;
            V rounded_x,rounded_y;
            for (int k=0; k<3; ++k) {
                x[k]=uniform(-4000,4000);
                rounded_x[k]=static_cast<I>(std::round(x[k]));
                residual[k]=uniform(-1,1)*search.d*noise;
            }
            const auto placed=rotate_vector(q,x);
            Real squared=0;
            for (int k=0; k<3; ++k) {
                rounded_y[k]=static_cast<I>(std::round(placed[k]+translation[k]+residual[k]));
                squared+=residual[k]*residual[k];
            }
            search.x.push_back(rounded_x);
            search.y.push_back(rounded_y);
            search.size2.push_back(norm2(rounded_x));
            score+=search.d2/(search.d2+squared);
        }
        score/=search.length;
        Cell cell;
        // Populate the chart-center sites, independently of its translation filter.
        search.geometry(center,cell);
        const bool excludes=search.taylor_reject(cell,box);
        feasible+=score>=.8L;
        rejected+=excludes;
        near+=std::abs(score-.8L)<.0001L;
        contradictions+=excludes && score>=.8L;

        // Changing the rounding convention also changes the rotation-cell center.
        search.use_curvature=true;
        Cell curved;
        search.geometry(center,curved);
        const bool curved_excludes=search.taylor_reject(curved,box);
        curved_rejected+=curved_excludes;
        curved_contradictions+=curved_excludes && score>=.8L;
        // All 100,000 sampled poses clear this pair-specific cutoff, even if
        // their result on the common 0.8 cutoff was negative.
        search.tau_den=100000;
        search.tau_num=static_cast<I>(std::floor(score*search.tau_den));
        if (search.tau_num>0) near_contradictions+=search.taylor_reject(curved,box);
    }
    std::cout<<"trials=100000 feasible="<<feasible<<" taylor_rejections="<<rejected
             <<" within_0.0001="<<near<<" contradictions="<<contradictions<<"\n";
    std::cout<<"curvature_bins=passed mode4_rejections="<<curved_rejected
             <<" mode4_contradictions="<<curved_contradictions
             <<" near_cutoff_contradictions="<<near_contradictions<<"\n";
    return (contradictions || curved_contradictions || near_contradictions) ? 1 : 0;
}
