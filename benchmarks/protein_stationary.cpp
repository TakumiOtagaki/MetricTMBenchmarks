// Absolute cutoff search on protein traces. The schedule caps translation
// subdivision in broad rotation boxes. Whenever a cap is reached, the
// quaternion box is subdivided; a work limit returns unclassified.
#define rigid_rank_relative original_rigid_rank_relative
#include "rigid_search/relative.cpp"
#undef rigid_rank_relative
#include <numeric>

namespace {
constexpr I GAP_GRID=256;
constexpr size_t GAP_LAST=32*GAP_GRID;

struct ProteinSearch : RelativeSearch {
    struct Edge {int i,j; I length;};
    std::vector<std::vector<Edge>> matchings;
    std::array<I,GAP_LAST+1> edge_loss;
    std::vector<V> centers;

    void prepare() {
        centers.resize(length);
        for(size_t h=0;h<edge_loss.size();h++){
            I g=static_cast<I>(h),d=GAP_GRID;
            if(3*g*g<=4*d*d){edge_loss[h]=2*PRECISION*g*g/(4*d*d+g*g);continue;}
            I z=g*g+4*d*d,r=floor_root(z);
            edge_loss[h]=PRECISION*(3*g-r-(r*r<z))/(2*g);
        }
        // The limit in the final bin is a conservative lower bound for
        // arbitrarily large shifts, since edge loss increases with the gap.
        const V dirs[]={{1,0,0},{0,1,0},{0,0,1},{1,1,1},{1,1,-1},{1,-1,1},{-1,1,1}};
        for(V dir:dirs) {
            std::vector<int> order(length);std::iota(order.begin(),order.end(),0);
            auto projection=[&](int i){I v=0;for(int k=0;k<3;k++)v+=dir[k]*x[i][k];return v;};
            std::sort(order.begin(),order.end(),[&](int a,int b){return projection(a)<projection(b);});
            matchings.emplace_back();
            for(int k=0;k<length/2;k++){
                int i=order[k],j=order[length-1-k];V v;
                for(int h=0;h<3;h++)v[h]=x[i][h]-x[j][h];
                matchings.back().push_back({i,j,floor_root(norm2(v))+1});
            }
        }
    }
    bool pairs_exclude(const Q& q) {
        const I w=q[0],a=q[1],b=q[2],c=q[3],n=w*w+a*a+b*b+c*c;
        const I m[3][3]={{n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)},
                        {2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)},
                        {2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)}};
        for(int i=0;i<length;i++)for(int k=0;k<3;k++){
            Wide v=0;for(int j=0;j<3;j++)v+=Wide(m[k][j])*x[i][j];
            centers[i][k]=y[i][k]-static_cast<I>((v+(v>=0?n/2:-n/2))/n);
        }
        constexpr I A=1<<20;
        I angle=std::min(2*A,floor_root(12*A*A/n)+1);
        for(const auto &matching:matchings){
            I sum=0;
            for(const Edge& e:matching){
                V v;for(int k=0;k<3;k++)v[k]=centers[e.i][k]-centers[e.j][k];
                // Two rounded centers <=sqrt(3) ticks, and the two actual
                // x endpoints and two y endpoints <=2sqrt(3) ticks total.
                I g=floor_root(norm2(v))-(angle*e.length+A-1)/A-6;
                if(g>0)sum+=edge_loss[std::min<I>(GAP_LAST,g*GAP_GRID/d)];
                if(tau_den*sum>(tau_den-tau_num)*length*PRECISION)return true;
            }
        }
        return false;
    }
    // Convexity of q(z)=1/(1+z) gives an upper bound separable in
    // the three components of translation. Its coefficients are chosen
    // at a proposed translation but any nonnegative simplex vector is safe.
    struct Site1 {I lo,hi; int weight;};
    static constexpr int UNIT1=256, WK=32, LAST1=16*UNIT1;
    using Lookup=std::array<std::array<int,LAST1+1>,WK+1>;
    static const Lookup& one_table() {
        static const Lookup b=[](){
            Lookup lut{};
            for(I k=1;k<=WK;k++)for(I h=0;h<=LAST1;h++){
                I num=PRECISION*k*k*UNIT1*UNIT1;
                I den=WK*(k*UNIT1*UNIT1+WK*h*h);
                lut[k][h]=static_cast<int>((num+den-1)/den);
            }
            return lut;
        }();return b;
    }
    I one_max(const std::vector<Site1>& a,I lo,I hi,int depth,I previous) const {
        const auto& lut=one_table();I total=0;
        for(const Site1& s:a) {
            I gap=std::min<I>(LAST1,std::max({I(0),s.lo-hi,lo-s.hi}));
            total+=lut[s.weight][gap];
        }
        // previous is a lower limit of interest: a sibling with an upper
        // at least this large already determines the parent's maximum.
        if(total<=previous || depth<=0 || hi-lo<=2)return total;
        I mid=lo+(hi-lo)/2;
        I left=one_max(a,lo,mid,depth-1,previous);
        return std::max(left,one_max(a,mid,hi,depth-1,std::max(left,previous)));
    }
    bool separable(const Cell& cell,int depth) const {
        V mean{};I W=0;
        for(I i=0;i<length;i++){W+=weights[i];for(int k=0;k<3;k++)mean[k]+=weights[i]*cell.center[i][k];}
        if(W==0)return false;
        for(int k=0;k<3;k++)mean[k]/=W;
        std::vector<Site1> sites[3];for(int k=0;k<3;k++)sites[k].reserve(length);
        for(I i=0;i<length;i++){
            V square;I sum=0;
            // A moderate isotropic term prevents a tiny component at this
            // trial translation from dominating a wide translation interval.
            for(int k=0;k<3;k++){I v=cell.center[i][k]-mean[k];square[k]=v*v+d2/32+1;sum+=square[k];}
            I remaining=WK;
            for(int k=0;k<3;k++){
                I w=k==2?remaining:WK*square[k]/sum;remaining-=w;
                I c=cell.center[i][k],e=cell.error[i];
                I lo=static_cast<I>(floor_signed(Wide(c-e)*UNIT1,d));
                I hi=static_cast<I>(-floor_signed(-Wide(c+e)*UNIT1,d));
                sites[k].push_back({lo,hi,static_cast<int>(w)});
            }
        }
        I total=0;
        for(int k=0;k<3;k++){
            I lo=static_cast<I>(floor_signed(Wide(cell.translation[0][k])*UNIT1,d));
            I hi=static_cast<I>(-floor_signed(-Wide(cell.translation[1][k])*UNIT1,d));
            total+=one_max(sites[k],lo,hi,depth,0);
            if(tau_den*total>=tau_num*length*PRECISION)return false;
        }
        return tau_den*total<tau_num*length*PRECISION;
    }
    // At an attaining motion for cutoff tau, sum_i q_i² >= L tau².
    // A weighted mean with weights in [0,1] and mass at least k lies
    // above the mean of the k smallest coordinate lower endpoints and
    // below the mean of the k largest coordinate upper endpoints.
    bool mass_center(Cell& cell) const {
        I min_mass=static_cast<I>(Wide(length)*tau_num*tau_num/(Wide(tau_den)*tau_den));
        if(min_mass<1)return true;
        std::vector<I> lo(length),hi(length);
        for(int h=0;h<3;h++) {
            for(I i=0;i<length;i++){lo[i]=cell.center[i][h]-cell.error[i];hi[i]=cell.center[i][h]+cell.error[i];}
            std::nth_element(lo.begin(),lo.begin()+min_mass-1,lo.end());
            std::nth_element(hi.begin(),hi.begin()+min_mass-1,hi.end(),std::greater<I>());
            I a=0,b=0;
            for(I i=0;i<min_mass;i++){a+=lo[i];b+=hi[i];}
            cell.translation[0][h]=std::max(cell.translation[0][h],static_cast<I>(floor_signed(a,min_mass)));
            cell.translation[1][h]=std::min(cell.translation[1][h],static_cast<I>(-floor_signed(-b,min_mass)));
            if(cell.translation[0][h]>cell.translation[1][h])return false;
        }
        return true;
    }
    bool mass_contract(Cell& cell) const {
        constexpr I B=1024;
        I base=Wide(length)*B*B*tau_num*tau_num/(Wide(tau_den)*tau_den);
        std::vector<I> low(length),ex(length);
        std::array<std::vector<I>,6> v,order;
        for(int k=0;k<6;k++){
            v[k].resize(length);order[k].resize(length);std::iota(order[k].begin(),order[k].end(),0);
            for(I i=0;i<length;i++)v[k][i]=(k%2?-cell.center[i][k/2]:cell.center[i][k/2])-cell.error[i];
            std::sort(order[k].begin(),order[k].end(),[&](I a,I b){return v[k][a]<v[k][b];});
        }
        for(int pass=0;pass<4;pass++) {
            I a=0,b=0,score=0,slack=0;
            I threshold=(B*tau_num+tau_den/2)/tau_den;
            for(I i=0;i<length;i++){
                V near,far;
                for(int h=0;h<3;h++){
                    I l=cell.translation[0][h]-cell.center[i][h],r=cell.translation[1][h]-cell.center[i][h];
                    near[h]=std::max({I(0),l,-r});far[h]=std::max(std::abs(l),std::abs(r));
                }
                I e=cell.error[i],r0=std::max(I(0),floor_root(norm2(near))-e),r1=floor_root(norm2(far))+1+e;
                I lo=B*d_lower*d_lower/(d_lower*d_lower+r1*r1);
                I hi=(B*d2+d2+r0*r0-1)/(d2+r0*r0);
                low[i]=lo*lo;ex[i]=hi*hi-low[i];a+=low[i];b+=hi*hi;score+=hi;
                I gap=std::max({I(0),lo-threshold,threshold-hi});slack+=gap*gap;
            }
            if(tau_den*score<tau_num*B*length)return false;
            I M=std::max({a,base,(2*threshold*B*length*tau_num/tau_den)-length*threshold*threshold+slack});
            if(b<M)return false;
            bool changed=false;
            for(int k=0;k<6;k++){
                I W=a,sum=0;
                for(I i=0;i<length;i++)sum+=v[k][i]*low[i];
                for(I i:order[k]){
                    I e=ex[i];
                    if(W<M){I take=std::min(e,M-W);W+=take;sum+=take*v[k][i];e-=take;}
                    if(W>=M){
                        if(v[k][i]*W>=sum)break;
                        W+=e;sum+=e*v[k][i];
                    }
                }
                if(W==0)continue;
                I bound=static_cast<I>(floor_signed(sum,W));
                if(k%2){
                    if(-bound<cell.translation[1][k/2]){cell.translation[1][k/2]=-bound;changed=true;}
                }else{
                    if(bound>cell.translation[0][k/2]){cell.translation[0][k/2]=bound;changed=true;}
                }
                if(cell.translation[0][k/2]>cell.translation[1][k/2])return false;
            }
            if(!changed)break;
        }
        return true;
    }
    bool visit(int chart,const Q& q,int depth) {
        if(rotations>=max_nodes)return false;
        ++rotations;deepest=std::max<I>(depth,deepest);
#if PROTEIN_DIRECTIONAL
        if(depth>=2 && pairs_exclude(q))return true;
#endif
        Cell cell;
        if(!geometry(q,cell))return true;
#if PROTEIN_MASS
        if(!mass_center(cell))return true;
#endif
#if PROTEIN_CONTRACT
        if(depth>=2 && !mass_contract(cell))return true;
#endif
#if PROTEIN_SEPARABLE
        if(depth>=2 && separable(cell,4))return true;
#endif
        // A failed translation subsearch is not a negative certificate.
        // Refining rotation first often narrows all site centers at once.
        int td=std::min<int>(translation_depth,std::max(0,3*(depth-2)));
        if(depth==DEPTH_LIMIT)td=translation_depth;
        if(translations_done(q,cell,cell.translation,td))return true;
        if(depth>=DEPTH_LIMIT)return false;
        for(int bits=0;bits<8;bits++) {
            Q child;int k=0;
            for(int j=0;j<4;j++){child[j]=2*q[j];if(j!=chart)child[j]+=((bits>>(k++))&1)?1:-1;}
            if(!visit(chart,child,depth+1))return false;
        }
        return true;
    }
};
}
extern "C" int rigid_rank_relative(const I* x,const I* y,const I* diff,I L,I dlo,I dhi,I max_nodes,
                                   int depth,I* stats,I num,I den,const I* weights,I sse) {
    if(L<1||L>1000||dlo<1||dhi<dlo||dhi>1000000||depth<0||depth>25||max_nodes<1||
       max_nodes>20000000||den<2||den>1000000||num<=0||num>=den||num*10<den||sse<0)return -1;
    ProteinSearch s;s.d=dhi;s.d_lower=dlo;s.d2=dhi*dhi;s.length=L;s.tau_num=num;s.tau_den=den;
    s.max_nodes=max_nodes;s.translation_depth=depth;s.least_squares=sse;s.use_curvature=true;
    V ox{},oy{};
    for(I j=0;j<3*L;j++){
        if(x[j]<-COORD_LIMIT||x[j]>COORD_LIMIT||y[j]<-COORD_LIMIT||y[j]>COORD_LIMIT||diff[j]!=0)return -1;
        ox[j%3]+=x[j];oy[j%3]+=y[j];
    }
    for(int k=0;k<3;k++){ox[k]/=L;oy[k]/=L;}
    for(I i=0;i<L;i++){
        if(weights[i]<0||weights[i]>1024)return -1;
        V a,b;for(int k=0;k<3;k++){a[k]=x[3*i+k]-ox[k];b[k]=y[3*i+k]-oy[k];}
        s.x.push_back(a);s.y.push_back(b);s.size2.push_back(norm2(a));s.weights.push_back(weights[i]);
    }
    s.prepare();int flag=1;
    for(int k=0;k<4;k++){Q q{};q[k]=1;if(!s.visit(k,q,0)){flag=0;break;}}
    stats[0]=s.rotations;stats[1]=s.translations;stats[2]=0;stats[3]=s.deepest;return flag;
}
