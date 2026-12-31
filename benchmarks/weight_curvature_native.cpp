// Include the existing score-box implementation once in this separate research library.
#include "weight_general.cpp"

namespace {
using Mat4=std::array<std::array<B,4>,4>;

// Floating-point Jacobi rotations propose a reference quaternion and shifts.
// The integer Rayleigh/Sylvester checks certify all bounds used for pruning.
void propose_eigen(const Mat4& exact,double& largest,double& second,std::array<I,4>& p){
    double a[4][4],v[4][4]={};
    double scale=0;
    for(int i=0;i<4;++i){
        v[i][i]=1;
        for(int j=0;j<4;++j){
            a[i][j]=exact[i][j].convert_to<double>();
            scale=std::max(scale,std::abs(a[i][j]));
        }
    }
    for(int rotation=0;rotation<64;++rotation){
        int u=0,w=1;
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)
            if(std::abs(a[i][j])>std::abs(a[u][w])){u=i;w=j;}
        if(std::abs(a[u][w])<=scale*1e-15)break;
        double angle=.5*std::atan2(2*a[u][w],a[w][w]-a[u][u]);
        double c=std::cos(angle),s=std::sin(angle),uu=a[u][u],ww=a[w][w],uw=a[u][w];
        a[u][u]=c*c*uu-2*s*c*uw+s*s*ww;
        a[w][w]=s*s*uu+2*s*c*uw+c*c*ww;
        a[u][w]=a[w][u]=0;
        for(int k=0;k<4;++k){
            if(k!=u&&k!=w){
                double ku=a[k][u],kw=a[k][w];
                a[k][u]=a[u][k]=c*ku-s*kw;
                a[k][w]=a[w][k]=s*ku+c*kw;
            }
            double vu=v[k][u],vw=v[k][w];
            v[k][u]=c*vu-s*vw;v[k][w]=s*vu+c*vw;
        }
    }
    std::array<int,4> order={0,1,2,3};
    std::sort(order.begin(),order.end(),[&](int i,int j){return a[i][i]<a[j][j];});
    largest=a[order[3]][order[3]];
    second=a[order[2]][order[2]];
    for(int i=0;i<4;++i)p[i]=std::llround(v[i][order[3]]*10000000.);
}

bool below_top(const Mat4& K,const B& u){
    B shift[4][4];
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)
        shift[i][j]=(i==j?u:B(0))-K[i][j];
    return pd(shift);
}
bool positive3(const B mat[3][3]){
    const B& a=mat[0][0];const B& b=mat[0][1];const B& c=mat[0][2];
    const B& d=mat[1][1];const B& e=mat[1][2];const B& f=mat[2][2];
    return a>0 && a*d>b*b && a*(d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d)>0;
}
B divide_up(const B& n,const B& d){return (n+d-1)/d;}
I safe_radius(const B& num,const B& den){
    // Larger than the entire input domain; saturating a radius cannot be used
    // as an upper bound unless we explicitly skip that contraction.
    B ratio=divide_up(num,den);
    if(ratio>B(1000000000)*1000000000)return -1;
    return root_up(ratio.convert_to<J>());
}
std::array<J,3> cross(const std::array<J,3>& a,const std::array<J,3>& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
struct Pose {
    std::array<I,MAXN> weights{};
    std::array<I,4> p{};
    std::array<I,MAXN> source_residual2_hi{};
    I lower=0;
    bool has_residuals=false;
};

// A global TM maximizer minimizes weighted SSE for its own squared site scores.
J fixed_point_budget(const Trace& t,const Box& box,const std::array<I,MAXN>& weights,
                     const Pose& reference,J old_budget){
    if(!reference.has_residuals)return old_budget;
    J total=0;
    for(int i=0;i<t.n;++i){
        if(box.lo[i]==0 && weights[i])return old_budget;
        auto endpoint=[&](I k) -> J {
            if(k==0)return 0;
            J slope=ceil_positive(J(weights[i])*t.d2*(Q-k),k);
            return slope+5*J(k)*k*reference.source_residual2_hi[i]-5*J(k)*(Q-k)*t.d2;
        };
        total+=std::max(endpoint(box.lo[i]),endpoint(box.hi[i]));
    }
    return std::min(total,old_budget);
}

// Convexity of w(1/q-1)+a*q²(z_ref-z) bounds it by its endpoint chord.
// Maximizing the resulting linear upper subject to the mean-score cutoff
// is fractional knapsack. The budget is rounded up to a whole score tick.
J joint_budget(const Trace& t,const Box& box,const std::array<I,MAXN>& weights,
               const Pose& reference,J previous){
    struct Gain{J amount;int width;};
    std::array<J,MAXN> lo_sse{},hi_sse{},lo_opt{},hi_opt{};
    I allowed=-(t.tau_num*t.n*Q/t.tau_den);
    for(int i=0;i<t.n;++i){
        I l=box.lo[i],h=box.hi[i];
        allowed+=h;
        if(l==0 && weights[i])return previous;
        auto terms=[&](I k,J& sq,J& opt){
            if(k)sq=ceil_positive(J(weights[i])*t.d2*(Q-k),k);
            if(reference.has_residuals)
                opt=5*J(k)*k*reference.source_residual2_hi[i]-5*J(k)*(Q-k)*t.d2;
        };
        terms(l,lo_sse[i],lo_opt[i]);terms(h,hi_sse[i],hi_opt[i]);
    }
    if(allowed<0)return -1;
    // The multiplier is in quarters. Zero applies to every qualifying pose.
    for(int alpha4: {0,1,2,4,8,16}){
        if(alpha4 && !reference.has_residuals)break;
        J total=0;int count=0;
        std::array<Gain,MAXN> gains{};
        for(int i=0;i<t.n;++i){
            J left=4*lo_sse[i]+alpha4*lo_opt[i];
            J right=4*hi_sse[i]+alpha4*hi_opt[i];
            total+=right;
            int width=box.hi[i]-box.lo[i];
            if(width && left>right)gains[count++]={left-right,width};
        }
        std::sort(gains.begin(),gains.begin()+count,[](const Gain& a,const Gain& b){
            return a.amount*b.width>b.amount*a.width;
        });
        I rem=allowed;
        for(int k=0;k<count && rem;++k){
            I use=std::min<I>(rem,gains[k].width);
            total+=ceil_positive(gains[k].amount*use,gains[k].width);
            rem-=use;
        }
        // C++ signed division rounds toward zero, hence up for negatives.
        previous=std::min(previous,total>=0?ceil_positive(total,4):total/4);
    }
    return previous;
}

// Exclude the current box or intersect its site scores with a curvature enclosure.
bool narrow(const Trace& t,Box& box,const std::array<I,MAXN>& weights,
            Vec& hint,Pose& best,I& skipped,int stationary){
    I W=0,intercept=0;
    std::array<J,16> s{};
    for(int i=0;i<t.n;++i){
        I w=weights[i],l=box.lo[i],h=box.hi[i];
        W+=w;
        if(w==5*l*h){
            intercept+=5*I(Q-l)*(Q-h);
        }else{
            if(l==0 && w)return false;
            auto flooring=[](I a,I b){return a>=0?a/b:-((-a+b-1)/b);};
            I a=l?flooring((Q-l)*(5*Q*l-w),l):5*I(Q)*Q;
            I b=h?flooring((Q-h)*(5*Q*h-w),h):5*I(Q)*Q;
            intercept+=std::min(a,b);
        }
        for(int k=0;k<16;++k)s[k]+=J(w)*t.stat[i][k];
    }
    J cutoff=weighted_cutoff(t,intercept);
    if(stationary==1)cutoff=fixed_point_budget(t,box,weights,best,cutoff);
    if(stationary>=2)cutoff=joint_budget(t,box,weights,best,cutoff);
    if(cutoff<0)return true;
    if(!W)return false;
    if(t.rounding)cutoff+=3*J(W)+2*J(root_up(cutoff))*root_up(3*J(W));
    B T=cutoff;
    B energy=B(W)*B(s[6]);
    for(int k=0;k<6;++k)energy-=B(s[k])*B(s[k]);
    B H[3][3];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)
        H[i][j]=B(W)*B(s[7+3*i+j])-B(s[i])*B(s[3+j]);
    Mat4 K{};
    B trace=H[0][0]+H[1][1]+H[2][2];
    K[0][0]=trace;
    K[0][1]=K[1][0]=H[1][2]-H[2][1];
    K[0][2]=K[2][0]=H[2][0]-H[0][2];
    K[0][3]=K[3][0]=H[0][1]-H[1][0];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)
        K[i+1][j+1]=H[i][j]+H[j][i]-(i==j?trace:B(0));
    // Check the threshold first. Many boxes need no eigenvector proposal.
    B threshold=energy-B(W)*T;
    B shift[4][4];
    bool possible_pd=true;
    for(int i=0;i<4;++i)for(int j=0;j<4;++j){
        shift[i][j]=(i==j?threshold:B(0))-2*K[i][j];
        if(i==j && shift[i][i]<=0)possible_pd=false;
    }
    if(possible_pd && pd(shift))return true;
    std::array<I,4> p{};B P=0,ray=0,scale=1;
    double top_estimate,second_estimate;
    propose_eigen(K,top_estimate,second_estimate,p);
    int axis=0;
    for(int i=0;i<4;++i){
        P+=B(p[i])*p[i];
        if(std::abs(p[i])>std::abs(p[axis]))axis=i;
        for(int j=0;j<4;++j){B magnitude=abs(K[i][j]);if(magnitude>scale)scale=magnitude;}
    }
    if(!P){++skipped;return false;}
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)ray+=B(p[i])*K[i][j]*p[j];
    B base=scale/1000000000000LL+1,step=base;
    B top=B(top_estimate)+step;
    while(!below_top(K,top)){top+=step;step*=2;}
    B V=(energy-2*top)/W;if(V<0)V=0;
    if(T<V)return true;
    int other[3];int c=0;
    for(int j=0;j<4;++j)if(j!=axis)other[c++]=j;
    B gram[3][3],sub[3][3],trans[3][3];
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){
        int u=other[i],v=other[j];I pa=p[axis];
        gram[i][j]=(i==j?pa*pa:0)+p[u]*p[v];
        sub[i][j]=B(pa)*pa*K[u][v]-B(pa)*p[v]*K[u][axis]
                  -B(pa)*p[u]*K[axis][v]+B(p[u])*p[v]*K[axis][axis];
    }
    B second=B(second_estimate)+base;step=base;
    while(true){
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)trans[i][j]=second*gram[i][j]-sub[i][j];
        if(positive3(trans))break;
        second+=step;step*=2;
    }
    // ray/P may be negative on a fully degenerate covariance; round down.
    B raylow=ray/P;if(ray<0 && ray%P!=0)--raylow;
    B gap=raylow-second;
    if(gap<=0){++skipped;return false;}
    B reference=divide_up(energy*P-2*ray,B(W)*P);
    if(reference<V){++skipped;return false;}
    B rden=B(W)*P,rden2=rden*rden,dsq=rden2*t.d2;
    std::array<J,3> pv={p[1],p[2],p[3]};
    I pose_score=0;
    std::array<I,MAXN> residuals{};bool valid_reference=true;
    for(int i=0;i<t.n;++i){
        std::array<J,3> xi{},yi{};
        B offset=0;
        for(int h=0;h<3;++h){
            xi[h]=J(W)*t.stat[i][h]-s[h];yi[h]=J(W)*t.stat[i][3+h]-s[h+3];
            offset+=B(xi[h])*B(xi[h]);
        }
        auto first=cross(pv,xi);auto last=cross(pv,first);
        B rho=0;
        for(int h=0;h<3;++h){
            B e=P*B(xi[h]-yi[h])+2*(B(p[0])*B(first[h])+B(last[h]));
            rho+=e*e;
        }
        hint[i]=(B(Q)*dsq/(dsq+rho)).convert_to<int>();
        I rhi=safe_radius(rho,rden2);
        if(rhi<0){++skipped;valid_reference=false;continue;}
        I rlo=rhi-((B(rhi)*rhi*rden2==rho)?0:1);
        if(t.rounding){
            I real_hi=rhi+2;
            residuals[i]=real_hi*real_hi;
            pose_score+=I(J(1000000000)*t.d2/(J(t.d2)+J(real_hi)*real_hi));
        }else{
            if(stationary)residuals[i]=divide_up(rho,rden2).convert_to<I>();
            pose_score+=(B(1000000000)*dsq/(dsq+rho)).convert_to<I>();
        }
        I radius=safe_radius((T-V)*(gap+2*offset),B(W)*gap);
        I extra=safe_radius(2*offset*(reference-V),B(W)*gap);
        if(radius<0||extra<0)continue;
        I total=radius+extra+2*t.rounding;
        I lower=std::max<I>(0,rlo-total),upper=rhi+total;
        box.lo[i]=std::max(box.lo[i],int(J(Q)*t.d2/(J(t.d2)+J(upper)*upper)));
        box.hi[i]=std::min(box.hi[i],int(ceil_positive(J(Q)*t.d2,J(t.d2)+J(lower)*lower)));
    }
    if(pose_score>best.lower){
        best.lower=pose_score;best.p=p;best.weights=weights;
        if(stationary && valid_reference){best.source_residual2_hi=residuals;best.has_residuals=true;}
    }
    for(int i=0;i<t.n;++i)if(box.lo[i]>box.hi[i])return true;
    return false;
}
}

extern "C" int weight_curvature_cutoff(const I *x,const I *y,int n,I d,int rounding,I cap,
                                const I *low,const I *high,I scale,int adaptive,int allow_positive,
                                I *counts,I *best_w,I *best_p,I num,I den){
    if(!x||!y||!counts||!best_w||!best_p||!low||!high||cap<1||scale<1||scale>1000000000)return -1;
    for(int k=0;k<8;++k)counts[k]=0;
    Trace t{};if(!prep(t,x,y,n,d,rounding,num,den))return -1;
    Box root;
    for(int i=0;i<n;++i){
        if(low[i]<0||high[i]>scale||low[i]>high[i])return -1;
        root.lo[i]=std::max(int(low[i]*Q/scale),int(J(Q)*t.d2/(J(t.d2)+J(t.rmax[i])*t.rmax[i])));
        root.hi[i]=int((high[i]*Q+scale-1)/scale);
    }
    std::vector<Box> todo={root};Pose best;
    while(!todo.empty()&&counts[0]<cap){
        Box b=todo.back();todo.pop_back();++counts[0];bool negative=false;
        Vec hint{};hint.fill(Q/2);
        for(int it=0;it<3;++it){
            if(contract(t,b)){negative=true;break;}
            Vec L=b.lo,H=b.hi;
            std::array<I,MAXN>w{};
            for(int i=0;i<n;++i)w[i]=5*I(b.lo[i])*b.hi[i];
            ++counts[4];
            if(narrow(t,b,w,hint,best,counts[5],std::max(0,adaptive-1))){negative=true;break;}
            if(adaptive){
                bool changed=false;
                for(int i=0;i<n;++i){
                    I base=5*I(b.lo[i])*b.hi[i],v=base,q=hint[i],l=b.lo[i],h=b.hi[i];
                    if(q>h)v=0;
                    else if(q<l && q>0)v=std::min<I>(20*I(Q)*Q,std::max<I>(base+1,I(J(base)*l*l/(q*q))));
                    w[i]=v;changed|=v!=base;
                }
                if(changed){++counts[4];if(narrow(t,b,w,hint,best,counts[5],std::max(0,adaptive-1))){negative=true;break;}}
            }
            if(L==b.lo&&H==b.hi)break;
        }
        if(allow_positive && den*best.lower>=num*I(n)*1000000000)break;
        if(negative){++counts[1];continue;}
        int j=-1;double largest=-1,largest_gap=0;int predicted=-1;
        for(int i=0;i<n;++i)if(b.hi[i]-b.lo[i]>1){
            double width=std::sqrt(double(b.hi[i]))-std::sqrt(double(b.lo[i]));
            if(width>largest){largest=width;j=i;}
        }
        if(j<0){++counts[2];continue;}
        if(adaptive)for(int i=0;i<n;++i){
            int l=b.lo[i],h=b.hi[i],q=hint[i];
            if(l<q && q<h && h-l>1){
                double local=double(q-l)*(h-q)/q;
                if(local>largest_gap){largest_gap=local;j=i;int fifth=(h-l)/5;predicted=std::clamp(q,l+fifth,h-fifth);}
            }
        }
        double a=std::sqrt(double(b.lo[j])),z=std::sqrt(double(b.hi[j]));
        int split=predicted<0?int((a+z)*(a+z)/4+.5):predicted;
        split=std::clamp(split,b.lo[j]+1,b.hi[j]-1);
        Box right=b;right.lo[j]=split;b.hi[j]=split;todo.push_back(right);todo.push_back(b);
    }
    counts[3]=todo.size();counts[6]=best.lower;
    for(int i=0;i<n;++i)best_w[i]=best.weights[i];
    for(int i=0;i<4;++i)best_p[i]=best.p[i];
    if(allow_positive&&den*best.lower>=num*I(n)*1000000000)return 2;
    return todo.empty()&&!counts[2];
}


extern "C" int weight_curvature(const I *x,const I *y,int n,I d,int rounding,I cap,
                                const I *low,const I *high,I scale,int adaptive,int allow_positive,
                                I *counts,I *best_w,I *best_p){
    return weight_curvature_cutoff(x,y,n,d,rounding,cap,low,high,scale,adaptive,allow_positive,
                                   counts,best_w,best_p,4,5);
}
