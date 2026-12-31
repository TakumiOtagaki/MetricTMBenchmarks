// Prove that a nearby alternative model scores strictly higher than the query
// on every rigid pose still capable of reaching an incumbent cutoff.
#include "certify.cpp"

namespace {
using Wide=__int128;
constexpr I GRID_RATIO=1000;
constexpr I SCORE_SCALE=10000000000LL;
#ifndef METRICTM_STATIONARY_ROTATION
#define METRICTM_STATIONARY_ROTATION 0
#endif
#ifndef METRICTM_STATIONARY
#define METRICTM_STATIONARY 1
#endif
#ifndef METRICTM_RELATIVE_RATIO
#define METRICTM_RELATIVE_RATIO 0
#endif

Wide ceil_nonnegative(Wide a,Wide b) { return a/b+(a%b!=0); }
Wide floor_signed(Wide a,Wide b) { return a/b-(a<0 && a%b!=0); }

struct RelativeSearch : Search {
    std::vector<V> delta;
    std::vector<I> delta_radius;
    I d_lower;
    I relative_cells=0, margin_ticks=0;
    bool compare_models=false;

    bool dominates(const Q& q,const Cell& cell,const Box& box) const {
        V mid,half;
        for(int k=0;k<3;++k) {
            mid[k]=box[0][k]+(box[1][k]-box[0][k])/2;
            half[k]=box[1][k]-mid[k];
        }
        const I half_radius=floor_root(norm2(half))+1;
        if(half_radius>d/4 || cell.quaternion_norm2<80) return false;
        const I n=cell.quaternion_norm2,w=q[0],a=q[1],b=q[2],c=q[3];
        const I mat[3][3]={{n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)},
                             {2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)},
                             {2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)}};
        const I low2=d_lower*d_lower;
        Wide floor=0;
        for(I i=0;i<length;++i) {
            V e,p;
            for(int k=0;k<3;++k) {
                e[k]=mid[k]-cell.center[i][k];
                if(std::abs(e[k])>30000000) return false;
                Wide num=0;
                for(int j=0;j<3;++j) num+=Wide(mat[k][j])*delta[i][j];
                num+=(num>=0 ? n/2 : -n/2);
                p[k]=static_cast<I>(num/n);
            }
            I h=delta_radius[i];
            I eh=floor_root(12*norm2(delta[i])/n)+4;
            I ee=half_radius+cell.error[i];
            I dot=-(e[0]*p[0]+e[1]*p[1]+e[2]*p[2]);
            // The score derivative is -2*d^2*e/(d^2+|e|^2)^2.
#if METRICTM_RELATIVE_RATIO
            // Independent enclosure of the difference of two reciprocal scores.
            // All numerators here have units of squared fine-grid ticks.
            I eabs=floor_root(norm2(e));
            Wide g=Wide(2)*GRID_RATIO*dot-Wide(2)*GRID_RATIO*(ee*h+(eabs+1)*eh)-Wide(h)*h;
            I elow=std::max<I>(0,eabs-ee);
            I ehigh=eabs+1+ee;
            I hceil=(h+GRID_RATIO-1)/GRID_RATIO;
            I lowA=std::max<I>(0,elow-hceil),highA=ehigh+hceil;
            I left=g>=0 ? d2+ehigh*ehigh:low2+elow*elow;
            I right=g>=0 ? d2+highA*highA:low2+lowA*lowA;
            // Limit the optional interval test before any 128-bit products.
            // The ordinary score test continues if any site exceeds this scale.
            if(g>Wide(10000000000000000LL) || g<-Wide(10000000000000000LL))return false;
            floor+=floor_signed(Wide(SCORE_SCALE)*(g>=0 ? low2 : d2)*g,Wide(GRID_RATIO)*GRID_RATIO*left*right);
#else
            I den=norm2(e)+(dot>=0 ? d2 : low2);
            floor+=floor_signed(Wide(SCORE_SCALE)*2*(dot>=0 ? low2 : d2)*dot,Wide(GRID_RATIO)*den*den);
            floor-=ceil_nonnegative(Wide(SCORE_SCALE)*eh,Wide(GRID_RATIO)*d_lower);
            floor-=ceil_nonnegative(Wide(SCORE_SCALE)*(2*ee*GRID_RATIO+h)*h,
                                    Wide(GRID_RATIO)*GRID_RATIO*low2);
#endif
        }
        return floor>Wide(length)*margin_ticks;
    }

    // A global maximizer has zero translation gradient. Its translation is
    // the weighted mean of the centers y_i-Rx_i for positive weights s_i².
    bool stationary_translation(const Cell& cell,Box& box) const {
        constexpr I P=100000;
        for(int pass=0;pass<4;++pass) {
            V mid;for(int k=0;k<3;++k)mid[k]=box[0][k]+(box[1][k]-box[0][k])/2;
            Wide low[3]={},high[3]={};
            I denlow=0,denhigh=0;
            for(I i=0;i<length;++i) {
                V near,far;
                for(int k=0;k<3;++k){
                    I a=box[0][k]-cell.center[i][k],b=box[1][k]-cell.center[i][k];
                    near[k]=std::max({I(0),a,-b});far[k]=std::max(std::abs(a),std::abs(b));
                }
                I e=cell.error[i];
                I a=std::max<I>(0,floor_root(norm2(near))-e),b=floor_root(norm2(far))+1+e;
                I dlo2=d_lower*d_lower;
                I sl=P*dlo2/(dlo2+b*b), sh=static_cast<I>(ceil_nonnegative(Wide(P)*d2,d2+a*a));
                I wl=sl*sl,wh=sh*sh;denlow+=wl;denhigh+=wh;
                for(int k=0;k<3;++k){
                    I l=cell.center[i][k]-mid[k]-e,h=cell.center[i][k]-mid[k]+e;
                    low[k]+=Wide(l)*(l>=0 ? wl:wh);
                    high[k]+=Wide(h)*(h>=0 ? wh:wl);
                }
            }
            if(!denlow)return true;
            bool changed=false;
            for(int k=0;k<3;++k){
                Wide a=mid[k]+floor_signed(low[k],low[k]>=0 ? denhigh:denlow);
                Wide b=mid[k]-floor_signed(-high[k],high[k]>=0 ? denlow:denhigh);
                if(a>box[1][k] || b<box[0][k])return false;
                if(a>box[0][k]){box[0][k]=static_cast<I>(a);changed=true;}
                if(b<box[1][k]){box[1][k]=static_cast<I>(b);changed=true;}
            }
            if(!changed)break;
        }
        return true;
    }

    // At a rotationally stationary pose sum s_i² (Rx_i cross e_i)=0.
    bool torque_possible(const Cell& cell,const Box& box) const {
        constexpr I P=100000;
        Wide low[3]={},high[3]={};
        for(I i=0;i<length;++i) {
            V pl,ph,el,eh,near,far;
            I u=cell.error[i];
            for(int k=0;k<3;++k){
                I p=y[i][k]-cell.center[i][k];
                pl[k]=p-u;ph[k]=p+u;
                el[k]=box[0][k]-cell.center[i][k]-u;eh[k]=box[1][k]-cell.center[i][k]+u;
                near[k]=std::max({I(0),el[k],-eh[k]});far[k]=std::max(std::abs(el[k]),std::abs(eh[k]));
            }
            I dlo2=d_lower*d_lower;
            I sl=P*dlo2/(dlo2+norm2(far)),sh=static_cast<I>(ceil_nonnegative(Wide(P)*d2,d2+norm2(near)));
            I wl=sl*sl,wh=sh*sh;
            for(int k=0;k<3;k++){
                int a=(k+1)%3,b=(k+2)%3;
                const I pos[4]={pl[a]*el[b],pl[a]*eh[b],ph[a]*el[b],ph[a]*eh[b]};
                const I neg[4]={pl[b]*el[a],pl[b]*eh[a],ph[b]*el[a],ph[b]*eh[a]};
                I l=*std::min_element(pos,pos+4)-*std::max_element(neg,neg+4);
                I h=*std::max_element(pos,pos+4)-*std::min_element(neg,neg+4);
                low[k]+=Wide(l)*(l>=0?wl:wh);
                high[k]+=Wide(h)*(h>=0?wh:wl);
            }
        }
        for(int k=0;k<3;k++)if(low[k]>0 || high[k]<0)return false;
        return true;
    }

    bool translations_done(const Q& q,const Cell& cell,Box box,int depth) {
        ++translations;
        I sum=0;
        for(I i=0;i<length;++i) {
            V a;
            for(int k=0;k<3;++k) a[k]=std::max({I(0),box[0][k]-cell.center[i][k],cell.center[i][k]-box[1][k]});
            I r=std::max<I>(0,floor_root(norm2(a))-cell.error[i]);
            I den=d2+r*r;
            sum+=PRECISION*d2/den+(PRECISION*d2%den!=0);
        }
        if(tau_den*sum<tau_num*length*PRECISION || !contract(cell,box,sum) || taylor_reject(cell,box))return true;
#if METRICTM_STATIONARY
        if(cell.quaternion_norm2>=80 && !stationary_translation(cell,box))return true;
        if(taylor_reject(cell,box))return true;
#if METRICTM_STATIONARY_ROTATION
        if(cell.quaternion_norm2>=80 && !torque_possible(cell,box))return true;
#endif
#endif
        if(compare_models && dominates(q,cell,box)){++relative_cells;return true;}
        if(box[1][0]-box[0][0]<=5*d && box[1][1]-box[0][1]<=5*d && box[1][2]-box[0][2]<=5*d && local_reject(cell,box))return true;
        if(quadratic_reject(cell,box))return true;
        if(depth==0)return false;
        int k=0;
        for(int j=1;j<3;++j)if(box[1][j]-box[0][j]>box[1][k]-box[0][k])k=j;
        if(box[1][k]-box[0][k]<=1)return false;
        const I mid=box[0][k]+(box[1][k]-box[0][k])/2;
        Box left=box;left[1][k]=mid;box[0][k]=mid;
        return translations_done(q,cell,left,depth-1) && translations_done(q,cell,box,depth-1);
    }

    bool rotations_done(int chart,const Q& q,int depth) {
        if(rotations>=max_nodes)return false;
        ++rotations;deepest=std::max<I>(depth,deepest);
        Cell cell;
        if(!geometry(q,cell) || translations_done(q,cell,cell.translation,depth<3?0:translation_depth))return true;
        if(depth>=DEPTH_LIMIT)return false;
        for(int bits=0;bits<8;++bits) {
            Q child;int k=0;
            for(int j=0;j<4;++j){child[j]=2*q[j];if(j!=chart)child[j]+=((bits>>(k++))&1)?1:-1;}
            if(!rotations_done(chart,child,depth+1))return false;
        }
        return true;
    }
};
}

extern "C" int rigid_rank_relative_margin(const I* x,const I* y,const I* diff,I length,I dlo,I dhi,I max_nodes,
                                   int depth,I* stats,I num,I den,const I* weights,I sse,I margin_ticks) {
    if(margin_ticks < -SCORE_SCALE || margin_ticks>SCORE_SCALE || length<1 || length>1000 || dlo<1 || dhi<dlo || dhi>1000000 || depth<0 || depth>25 ||
       max_nodes<1 || max_nodes>20000000 || den<2 || den>1000000 || num<=0 || num>=den || num*10<den || sse<0)return -1;
    RelativeSearch solver;
    solver.margin_ticks=margin_ticks;solver.compare_models=margin_ticks<0;solver.d=dhi;solver.d_lower=dlo;solver.d2=dhi*dhi;solver.length=length;
    solver.tau_num=num;solver.tau_den=den;
    solver.max_nodes=max_nodes;solver.translation_depth=depth;solver.least_squares=sse;solver.use_curvature=true;
    V ox{},oy{};
    for(I j=0;j<3*length;++j){
        if(x[j]<-COORD_LIMIT || x[j]>COORD_LIMIT || y[j]<-COORD_LIMIT || y[j]>COORD_LIMIT ||
           diff[j]<-1000000 || diff[j]>1000000)return -1;
        ox[j%3]+=x[j];oy[j%3]+=y[j];
    }
    for(int k=0;k<3;++k){ox[k]/=length;oy[k]/=length;}
    for(I i=0;i<length;++i){
        if(weights[i]<0 || weights[i]>1024)return -1;
        V p,z,h;
        for(int k=0;k<3;++k){p[k]=x[3*i+k]-ox[k];z[k]=y[3*i+k]-oy[k];h[k]=diff[3*i+k];}
        solver.x.push_back(p);solver.y.push_back(z);solver.size2.push_back(norm2(p));
        solver.delta.push_back(h);solver.delta_radius.push_back(floor_root(norm2(h))+2);
        solver.compare_models=solver.compare_models || norm2(h)!=0;
        solver.weights.push_back(weights[i]);
    }
    int status=1;
    for(int chart=0;chart<4;++chart){Q q{};q[chart]=1;if(!solver.rotations_done(chart,q,0)){status=0;break;}}
    stats[0]=solver.rotations;stats[1]=solver.translations;stats[2]=solver.relative_cells;stats[3]=solver.deepest;
    return status;
}

extern "C" int rigid_rank_relative(const I* x,const I* y,const I* diff,I length,I dlo,I dhi,I max_nodes,
                                   int depth,I* stats,I num,I den,const I* weights,I sse) {
    return rigid_rank_relative_margin(x,y,diff,length,dlo,dhi,max_nodes,depth,stats,num,den,weights,sse,0);
}
