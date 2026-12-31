// Maximum clique by degeneracy ordering and greedy coloring of each candidate set.
// Edges are undirected. A finite search returns a clique and a rigorous size upper.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

namespace {
using Bits=std::vector<uint64_t>;
struct Solver {
    int n,words,desired; int64_t budget,nodes=0;
    bool halted=false;
    std::vector<Bits> adj;
    std::vector<int> path,best;
    bool contains(const Bits &b,int i) const {return (b[i/64]>>(i%64))&1;}
    void add(Bits &b,int i) const {b[i/64]|=uint64_t(1)<<(i%64);}
    void erase(Bits &b,int i) const {b[i/64]&=~(uint64_t(1)<<(i%64));}
    int first(const Bits &b,int begin=0) const {
        for(int k=begin;k<words;++k) if(b[k])return 64*k+__builtin_ctzll(b[k]);
        return -1;
    }
    Bits intersect(const Bits &a,const Bits &b) const {
        Bits z(words);
        for(int k=0;k<words;++k)z[k]=a[k]&b[k];
        return z;
    }
    int size(const Bits &a) const {
        int s=0;
        for(auto v:a)s+=__builtin_popcountll(v);
        return s;
    }
    int color(Bits pending,std::vector<int> *order=nullptr,std::vector<int> *bounds=nullptr) const {
        int count=0;
        while(first(pending)>=0){
            ++count;
            Bits available=pending;
            int v=first(available);
            while(v>=0){
                if(order){order->push_back(v);bounds->push_back(count);}
                erase(pending,v);erase(available,v);
                for(int k=v/64;k<words;++k)available[k]&=~adj[v][k];
                v=first(available,v/64);
            }
        }
        return count;
    }
    void record(){
        if(path.size()>best.size())best=path;
        if(desired>0 && int(best.size())>=desired)halted=true;
    }
    void expand(Bits p){
        if(nodes>=budget){halted=true;return;}
        ++nodes;
        std::vector<int> order,bounds;
        color(p,&order,&bounds);
        for(int k=int(order.size())-1;k>=0;--k){
            if(int(path.size())+bounds[k]<=int(best.size())||halted)return;
            const int v=order[k];
            Bits sub=intersect(p,adj[v]);
            path.push_back(v);
            if(first(sub)<0)record();else expand(std::move(sub));
            path.pop_back();
            erase(p,v);
        }
    }
};
}

extern "C" int64_t md_clique(int n,int m,const int32_t* left,const int32_t* right,
                             int desired,int64_t budget,int32_t* member,int64_t* stats){
    if(n<1||n>16000||m<0||budget<1)return -1;
    Solver s{n,(n+63)/64,desired,budget};
    std::vector<int> deg(n,0);
    for(int h=0;h<m;++h){
        int a=left[h],b=right[h];
        if(a<0||a>=b||b>=n)return -2;
        ++deg[a];++deg[b];
    }
    std::vector<int> original(n),idx(n),remaining(n);
    std::iota(original.begin(),original.end(),0);
    std::sort(original.begin(),original.end(),[&](int a,int b){return deg[a]==deg[b]?a<b:deg[a]>deg[b];});
    for(int i=0;i<n;++i){idx[original[i]]=i;remaining[i]=deg[original[i]];}
    s.adj.resize(n,Bits(s.words,0));
    for(int h=0;h<m;++h){
        int a=idx[left[h]],b=idx[right[h]];
        if(s.contains(s.adj[a],b))return -3;
        s.add(s.adj[a],b);s.add(s.adj[b],a);
    }
    using Entry=std::pair<int,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
    for(int v=0;v<n;++v)heap.emplace(remaining[v],v);
    Bits active(s.words,~uint64_t(0));
    if(n%64)active.back()=(uint64_t(1)<<(n%64))-1;
    struct Root{int v,upper;Bits neighbors;};
    std::vector<Root> roots;
    while(!heap.empty()){
        auto [degree,v]=heap.top();heap.pop();
        if(!s.contains(active,v)||remaining[v]!=degree)continue;
        s.erase(active,v);
        Bits next=s.intersect(s.adj[v],active);
        int bound=1+s.color(next);
        roots.push_back({v,bound,next});
        for(int k=0;k<s.words;++k){
            uint64_t z=next[k];
            while(z){int j=k*64+__builtin_ctzll(z);z&=z-1;heap.emplace(--remaining[j],j);}
        }
    }
    std::sort(roots.begin(),roots.end(),[](const Root&a,const Root&b){return a.upper>b.upper;});
    int initial=roots[0].upper,upper=initial;
    for(const Root &r:roots){
        if(r.upper<=int(s.best.size())){upper=s.best.size();break;}
        s.path={r.v};
        if(s.first(r.neighbors)<0)s.record();else s.expand(r.neighbors);
        if(s.halted){upper=std::max(r.upper,int(s.best.size()));break;}
        upper=s.best.size();
    }
    if(s.best.empty()){s.best={0};upper=std::max(1,upper);}
    for(int k=0;k<int(s.best.size());++k)member[k]=original[s.best[k]];
    stats[0]=s.best.size();stats[1]=upper;stats[2]=s.nodes;stats[3]=initial;
    return 0;
}

namespace {
struct Enumerator{
    Solver solver;
    int k,limit,found=0;
    int32_t *output;
    std::vector<int> path,original;
    bool full=false;
    void walk(Bits set,int need){
        if(full)return;
        if(need==0){
            for(int h=0;h<k;++h)output[found*k+h]=original[path[h]];
            ++found;full=found==limit;return;
        }
        if(solver.size(set)<need)return;
        std::vector<int> seq,col;
        solver.color(set,&seq,&col);
        for(int z=int(seq.size())-1;z>=0;--z){
            if(col[z]<need||full)return;
            int v=seq[z];path.push_back(v);
            if(need==1)walk(Bits{},0);
            else walk(solver.intersect(set,solver.adj[v]),need-1);
            path.pop_back();solver.erase(set,v);
        }
    }
};
}
extern "C" int md_k_cliques(int n,int m,const int32_t* left,const int32_t* right,
                            int k,int cap,int32_t* output){
    if(n<1||n>16000||m<0||k<2||k>64||cap<1)return -1;
    int words=(n+63)/64;
    Enumerator e{Solver{n,words,0,1},k,cap,0,output};
    auto &s=e.solver;
    std::vector<int> degree(n),index(n);
    for(int h=0;h<m;++h){
        if(left[h]<0||left[h]>=right[h]||right[h]>=n)return -2;
        ++degree[left[h]];++degree[right[h]];
    }
    e.original.resize(n);std::iota(e.original.begin(),e.original.end(),0);
    std::sort(e.original.begin(),e.original.end(),[&](int a,int b){return degree[a]==degree[b]?a<b:degree[a]>degree[b];});
    for(int h=0;h<n;++h)index[e.original[h]]=h;
    s.adj.resize(n,Bits(words,0));
    for(int h=0;h<m;++h){
        int a=index[left[h]],b=index[right[h]];
        if(s.contains(s.adj[a],b))return -3;
        s.add(s.adj[a],b);s.add(s.adj[b],a);
    }
    Bits active(words,~uint64_t(0));
    if(n%64)active.back()=(uint64_t(1)<<(n%64))-1;
    using Entry=std::pair<int,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
    std::vector<int> rem(n);
    for(int v=0;v<n;++v){rem[v]=degree[e.original[v]];heap.emplace(rem[v],v);}
    while(!heap.empty()&&!e.full){
        auto [d,v]=heap.top();heap.pop();
        if(!s.contains(active,v)||d!=rem[v])continue;
        s.erase(active,v);
        Bits next=s.intersect(s.adj[v],active);
        if(d>=k-1){e.path={v};e.walk(next,k-1);}
        for(int w=0;w<words;++w){
            uint64_t mask=next[w];
            while(mask){int z=64*w+__builtin_ctzll(mask);mask&=mask-1;heap.emplace(--rem[z],z);}
        }
    }
    return e.found;
}
