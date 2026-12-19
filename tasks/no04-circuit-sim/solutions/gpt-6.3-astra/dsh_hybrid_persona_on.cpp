#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;
using U = uint64_t;
struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};
constexpr U delta = 0x9E3779B97F4A7C15ULL;
static inline U mix64(U x){
    U z=x+delta;
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;
    z=(z^(z>>27))*0x94D049BB133111EBULL;
    return z^(z>>31);
}
static vector<U> small(const Circuit& c){
    int b=2+c.I+c.F;
    vector<U> v(b+c.G), nxt(c.F),ans(c.M);
    vector<int> order,seen(c.G);
    auto dfs=[&](auto &&self,int i)->void{
        i-=b;
        if(i<0||seen[i])return;
        seen[i]=1;
        self(self,c.in0[i]);self(self,c.in1[i]);self(self,c.in2[i]);
        order.push_back(i);
    };
    for(int i=0;i<c.G;i++)dfs(dfs,b+i);
    for(int m=0;m<c.M;m+=64){
        fill(v.begin(),v.end(),0); v[1]=~U(0);
        U s[64];
        int n=min(64,c.M-m);
        for(int k=0;k<n;k++)s[k]=mix64(c.seed^(m+k));
        for(int t=0;t<c.T;t++){
            fill_n(&v[2],c.I,U(0));
            for(int k=0;k<n;k++){
                U r=mix64(s[k]);s[k]+=delta;
                while(r){v[2+__builtin_ctzll(r)]|=U(1)<<k;r&=r-1;}
            }
            for(int i:order){
                U x=v[c.in0[i]],y=c.in1[i]<0?0:v[c.in1[i]],r;
                switch(c.type[i]){
                    case 0:r=x&y;break;case 1:r=x|y;break;case 2:r=x^y;break;
                    case 3:r=~(x&y);break;case 4:r=~(x|y);break;case 5:r=~(x^y);break;
                    case 6:r=~x;break;default:r=y^(x&(v[c.in2[i]]^y));
                }
                v[b+i]=r;
            }
            for(int j=0;j<c.O;j++){
                U w=mix64(U(t)*c.O+j),x=v[c.out[j]];
                for(int k=0;k<n;k++)ans[m+k]^=w&-((x>>k)&1);
            }
            for(int j=0;j<c.F;j++)nxt[j]=v[c.d[j]];
            copy(nxt.begin(),nxt.end(),v.begin()+2+c.I);
        }
    }
    return ans;
}
#include <sys/mman.h>
namespace {
using V = __m256i;
struct alignas(32) Word{V v;};
struct Gate{int op,a,b,d;};
struct Graph{
    int base;
    vector<Gate> g;
    vector<int> roots,last,ffs,link;
    struct Tile {int start=0,end=0,w=0,h=0; bool leading=false;vector<int> in,out;};
    vector<Tile> tiles;
    void adders(int mode,int flipAt){
        int N=g.size();
        vector<int> bind(N),sum(N),other(N);
        struct Cell {int a,b,ci,s,p,pc,t,co;};
        vector<Cell> cells(1);
        int full=0;
        for(int i=base;i<N;i++)if(g[i].op==2){
            auto [k,a,b,d]=g[i];
            if(g[a].op==2){other[a]=sum[a];sum[a]=i;}
            if(g[b].op==2){other[b]=sum[b];sum[b]=i;}
        }
        for(int i=base;i<N;i++)if(g[i].op==1){
            int x=g[i].a,y=g[i].b;
            if(x<base||y<base||g[x].op!=0||g[y].op!=0||bind[x]||bind[y]||bind[i])continue;
            for(int flip=0;flip<2&&!bind[i];flip++,swap(x,y)){
                int a=g[x].a,b=g[x].b;
                int s=g[y].a,ci=g[y].b;
                for(int ls=0;ls<2;ls++,swap(s,ci)){
                    if(bind[s]||g[s].op!=2)continue;
                    if(!((g[s].a==a&&g[s].b==b)||(g[s].a==b&&g[s].b==a)))continue;
                    int t=0;
                    for(int j:{sum[s],other[s]})if(j&&!bind[j]&&(g[j].a==ci||g[j].b==ci)){t=j;break;}
                    if(!t)continue;
                    int id=cells.size();
                    bind[i]=bind[x]=bind[y]=bind[s]=bind[t]=id;
                    cells.push_back({a,b,ci,s,x,y,t,i});full++;break;
                }
            }
        }
        if(full<10000)return;
        struct Row{vector<int> indices;int next=0,prev=0;};
        vector<Row> rows(1);
        vector<int> follow(full+1),lead(full+1);
        for(int i=1;i<=full;i++){
            int x=cells[i].ci,prev=bind[x];
            if(prev&&cells[prev].co==x)follow[prev]=i;
        }
        for(int i=1;i<=full;i++){
            int x=cells[i].ci,prev=bind[x];
            if(prev&&cells[prev].co==x)continue;
            Row r;
            for(int j=i;j;j=follow[j]){
                int b=cells[j].b;
                if(b<base||bind[b]||g[b].op!=0||g[b].b!=g[cells[i].b].b)break;
                r.indices.push_back(j);
                if(r.indices.size()>32)break;
            }
            if(r.indices.size()>=4&&r.indices.size()<=32){
                lead[i]=rows.size();rows.push_back(move(r));
            }
        }
        for(int i=1;i<(int)rows.size();i++){
            auto &cur=rows[i].indices;
            int carry=cells[cur.front()].ci;
            if(carry<base||bind[carry]||g[carry].op!=0)continue;
            int prev=lead[bind[g[carry].a]];
            if(!prev||rows[prev].next)continue;
            auto &pr=rows[prev].indices;
            if(pr.size()!=cur.size()||cells[pr.front()].t!=g[carry].a)continue;
            bool ok=true;
            for(int j=0;j<(int)cur.size();j++){
                if(cells[cur[j]].a!=(j+1<cur.size()?cells[pr[j+1]].t:cells[pr[j]].co))ok=false;
                if(g[cells[cur[j]].b].a!=g[cells[pr[j]].b].a)ok=false;
            }
            if(ok)rows[i].prev=prev,rows[prev].next=i;
        }
        vector<Tile> cand(1),order;

        for(int i=1;i<(int)rows.size();i++)if(!rows[i].prev && rows[i].next){
            Tile b;
            auto&first=rows[i].indices;
            int n=first.size();b.w=n;
            for(int x:first)b.in.push_back(g[cells[x].b].a);
            int before=0,pp=0,ha=0,hs=0;
            int carry=cells[first[0]].ci;
            if(carry>=base&&g[carry].op==0&&bind[carry]==0&&bind[g[carry].a]>0){
                int row=lead[bind[g[carry].a]];
                auto &prev=rows[row].indices;
                if(prev.size()+1==n&&g[carry].a==cells[prev[0]].t){
                    int co=cells[prev.back()].co;
                    hs=cells[first[n-2]].a;ha=cells[first[n-1]].a;pp=g[hs].a;
                    bool valid=hs>=base&&ha>=base&&pp>=base&&!bind[hs]&&!bind[ha]&&!bind[pp]&&
                        g[hs].op==2&&g[ha].op==0&&g[ha].a==pp&&g[ha].b==co&&g[hs].b==co&&
                        g[pp].op==0&&g[pp].a==b.in.back()&&g[pp].b==g[cells[prev[0]].b].b;
                    for(int k=0;k<n-1;k++){
                        if(k<n-2&&cells[first[k]].a!=cells[prev[k+1]].t)valid=false;
                        if(g[cells[prev[k]].b].a!=b.in[k]||bind[cells[prev[k]].b])valid=false;
                    }
                    if(valid)before=row;
                }
            }
            if(!before)for(int x:first)b.in.push_back(cells[x].a);
            else{
                b.leading=true;
                for(int x:rows[before].indices)b.in.push_back(cells[x].a);
                b.in.push_back(0);
            }
            for(int j=before?before:i;j;j=j==before?i:rows[j].next){
                int x=rows[j].indices.front();
                int ci=cells[x].ci;
                b.in.push_back(!b.h?ci:g[ci].b);
                b.in.push_back(g[cells[x].b].b);
                if(b.h)b.out.push_back(ci);
                for(int v:rows[j].indices){
                    auto c=cells[v];
                    for(int u:{c.b,c.s,c.p,c.t,c.pc,c.co})b.out.push_back(u);
                }
                if(j==before)for(int v:{pp,hs,ha})b.out.push_back(v);
                b.h++;
            }
            for(int u:b.out){if(bind[u]<0)return;bind[u]=-int(cand.size());}
            cand.push_back(move(b));
        }
        vector<int> id(N),stack;
        vector<Gate> fresh(base);fresh.reserve(N);
        for(int i=0;i<base;i++)id[i]=i;
        auto append=[&](int i){auto [k,a,b,d]=g[i];id[i]=fresh.size();fresh.push_back({k,id[a],id[b],id[d]});};
        bool ok=true;
        auto visit=[&](int u){
            stack.push_back(u);
            while(!stack.empty()){
                int i=stack.back();stack.pop_back();
                if(i<0){
                    i=~i;
                    if(bind[i]<0){
                        Tile &b=cand[-bind[i]];
                        b.start=fresh.size();
                        for(int u:b.out)append(u);
                        for(int &u:b.in)u=id[u];
                        b.end=fresh.size();order.push_back(b);
                    }else if(bind[i]){
                        auto [a,b,ci,s,p,pc,t,co]=cells[bind[i]];
                        append(s);append(p);append(t);append(pc);append(co);
                    }else append(i);
                    continue;
                }
                if(i<base)continue;
                if(bind[i]<0)i=cand[-bind[i]].out[0];
                else if(bind[i])i=cells[bind[i]].co;
                if(id[i]>0)continue;
                if(id[i]<0){ok=false;return;}
                id[i]=-1;
                stack.push_back(~i);
                if(bind[i]<0){
                    for(int x:cand[-bind[i]].in)stack.push_back(x);
                }else if(bind[i]){
                    auto [a,b,ci,s,p,pc,t,co]=cells[bind[i]];
                    if(mode&2)swap(a,b);
                    if(mode&1)stack.push_back(ci);
                    stack.push_back(b);
                    if(!(mode&3))stack.push_back(ci);
                    stack.push_back(a);
                    if((mode&3)==2)stack.push_back(ci);
                }else{
                    auto [k,a,b,d]=g[i];
                    if(k>=4)stack.push_back(d);
                    if(mode&4)swap(a,b);
                    stack.push_back(b);stack.push_back(a);
                }
            }
        };
        for(int j=0;j<roots.size();j++){
            int i=(j+flipAt)%roots.size();visit(roots[i]/2);if(!ok)return;
        }
        for(int &i:roots)i=id[i/2]*2+(i&1);
        tiles.swap(order);g.swap(fresh);
    }
    static inline int bitop(int k,int a,int b){
        switch(k){case 0:return a&b;case 1:return a|b;case 2:return a^b;default:return (~a)&b;}
    }
    bool simple=false;
    Graph(const Circuit& c) :base(2+c.I+c.F){
        bool arithmetic=count(c.type.begin(),c.type.end(),0)>c.G/3;
        simple=!arithmetic && count(c.type.begin(),c.type.end(),7)<c.G/4;
        int n=base+c.G;
        struct Raw {int a,b,d,op;};
        unique_ptr<Raw[]> raw(new Raw[n]);
        for(int i=0;i<c.G;i++)raw[i+base]={c.in0[i],c.in1[i],c.in2[i],c.type[i]};
        vector<int> stk;
        stk.reserve(c.G+1);
        raw[0].a=~0;raw[1].a=~1;
        for(int i=2;i<base;i++)raw[i].a=~(i*2);
        g.reserve(n);g.resize(base);
        auto visit=[&]<bool simplify>(int u){
            stk.push_back(u);
            while(!stk.empty()){
                int j=stk.back();stk.pop_back();
                if(j>=0){
                    if(raw[j].a<0)continue;
                    auto t=raw[j];
                    if(t.b>=base)__builtin_prefetch(&raw[t.b]);
                    if(t.a>=base)__builtin_prefetch(&raw[t.a]);
                    stk.push_back(~j);
                    if(t.d>=base)stk.push_back(t.d);
                    if(t.b>=base)stk.push_back(t.b);
                    if(t.a>=base)stk.push_back(t.a);
                    continue;
                }
                j=~j;
                auto t=raw[j];
                int a=(~raw[t.a].a),k=t.op;
                if(k==6){raw[j].a=~(a^1);continue;}
                int b=(~raw[t.b].a),d=0,neg;
                if(k==7){
                    d=(~raw[t.d].a);
                    if(a<2||b==d){raw[j].a=~(a==1?d:b);continue;}
                    if(b==(d^1)) {d=0;k=2;}
                    else if(simplify && (b<2||d<2||(a^b)<2||(a^d)<2)){
                        if((b^a)<2)b^=a;
                        if((d^a)<2)d^=a^1;
                        if(b<2&&d<2){raw[j].a=~(b==d?b:a^b);continue;}
                        if(b<2){k=b;a^=b;b=d;}
                        else{k=d;a^=1^d;}
                        d=0;
                    }
                    else{
                        if(a&1)swap(b,d);
                        neg=b&1;
                        k=4+((b^d)&1);
                    }
                }
                if(t.op!=7 || k<=2){
                    neg=k>=3;k%=3;
                    if(k==2){
                        if(a<2||b<2||((a^b)<2)){raw[j].a=~(neg^a^b);continue;}
                        neg^=(a^b)&1;
                    }else{
                        a^=k;b^=k;neg^=k;
                        if(a==0||b==0||(a^b)==1){raw[j].a=~(neg);continue;}
                        if(a==1||b==1||a==b){raw[j].a=~(neg^(a==1?b:a));continue;}
                        if((a^b)&1){if(b&1)swap(a,b); k=3;}
                        else {k=a&1;neg^=k;}
                    }
                }
                if constexpr(simplify){
                    if(k<4){
                        int u=a>>1,v=b>>1,i=max(u,v),x=min(u,v);
                        auto z=g[i];
                        if((z.a==x||z.b==x)&&z.op<4){
                            int y=z.a^z.b^x;
                            int table=z.a==x?bitop(z.op,10,12):bitop(z.op,12,10);
                            int truth=i==u?bitop(k,table,10):bitop(k,10,table);
                            if((truth&15)==table||((truth^15)&15)==table){raw[j].a=~((i*2)^neg^((truth^table)&1));continue;}
                            if(truth&1){neg^=1;truth^=15;}
                            switch(truth&15){
                                case 0:raw[j].a=~neg;continue;
                                case 10:raw[j].a=~(x*2+neg);continue;
                                case 12:raw[j].a=~(y*2+neg);continue;
                                case 2:swap(x,y);[[fallthrough]];
                                case 4:k=3;break;
                                case 6:k=2;break;case 8:k=0;break;case 14:k=1;break;
                            }
                            a=x*2;b=y*2;
                        }
                    }
                }
                raw[j].a=~(int(g.size())*2+neg);
                g.push_back({k,a>>1,b>>1,d>>1});
            }
            roots.push_back((~raw[u].a));
        };
        bool early=simple||arithmetic;
        for(auto *v:{early?&c.out:&c.d,early?&c.d:&c.out}){
            if(simple){for(int i:*v)visit.template operator()<true>(i);}
            else{for(int i:*v)visit.template operator()<false>(i);}
        }
        if(early)rotate(roots.begin(),roots.begin()+c.O,roots.end());
        if(arithmetic)adders(4,c.F);
        last.resize(g.size());
        ffs.resize(g.size(),-1);link.resize(c.F);
        for(int i=0;i<c.F;i++){
            int a=roots[i]/2;
            link[i]=ffs[a];ffs[a]=i;last[a]=a;
        }
        for(int i=c.F;i<roots.size();i++)last[roots[i]>>1]=int(g.size());
        for(int i=int(g.size())-1;i>=base;i--){
            if(last[i]==0)continue;
            auto [k,a,b,d]=g[i];
            if(last[a]<=a)last[a]=i;
            if(last[b]<=b)last[b]=i;
            if(k>=4&&last[d]<=d)last[d]=i;
        }
    }
};
struct Reads {
    struct Job {int column,at,n; int sel[8];};
    vector<Job> jobs;
    vector<int> slot;
    vector<unsigned char> taps;
    int width=0;
    Reads(const Graph&q){
        if(q.simple||!q.tiles.empty())return;
        int N=q.g.size(),depth=0;
        int count[9]={};
        for(int i=q.base;i<N;i++){
            auto [k,x,y,z]=q.g[i];
            if(k==4 && x<q.base && z<q.base && z>y)for(int h=6;h<=8;h++)if(z-y==(4096>>h))count[h]++;
        }
        for(int h=6;h<=8;h++)if(count[h]>10000)depth=h;
        if(!depth||q.base<4162)return;
        width=4096>>depth;
        int size=1<<depth;
        slot.resize(N);
        vector<int> roots;
        auto check=[&](auto &&self,int i,int h,int off,Job& j)->bool{
            if(h==0)return i==j.column+off*width;
            if(i<q.base)return false;
            auto [k,x,y,z]=q.g[i];
            if(k!=4 || x>=q.base)return false;
            if(off==0)j.sel[h-1]=x;
            if(j.sel[h-1]!=x)return false;
            return self(self,y,h-1,off,j)&&self(self,z,h-1,off+(1<<(h-1)),j);
        };
        auto walk=[&](auto &&self,int i,int h,int pos,auto f)->void{
            f(i,(1<<(depth-1-h))+pos);
            if(h){self(self,q.g[i].b,h-1,2*pos,f);self(self,q.g[i].d,h-1,2*pos+1,f);}
        };
        for(int i=q.base;i<N;i++)if(q.g[i].op==4){
            int a=i;for(int h=0;h<depth&&a>=q.base;h++)a=q.g[a].b;
            if(a<66||a>=66+width)continue;
            Job j{};j.column=a;j.at=i;
            if(check(check,i,depth,0,j)){
                walk(walk,i,depth-1,0,[&](int u,int){slot[u]=-1;});jobs.push_back(j);
            }
        }
        sort(jobs.begin(),jobs.end(),[](auto &a,auto &b){return a.column<b.column;});
        vector<char> needed(N);
        for(int r:q.roots)needed[r/2]=1;
        for(int i=q.base;i<N;i++)if(!slot[i]&&q.last[i]){
            auto [k,x,y,z]=q.g[i];needed[x]=needed[y]=needed[z]=1;
        }
        for(Job &j:jobs){
            int id=j.at; j.at=taps.size();
            walk(walk,id,depth-1,0,[&](int u,int pos){
                if(needed[u]&&slot[u]<0){slot[u]=q.base+2048+taps.size();taps.push_back(pos);}
            });
            j.n=taps.size()-j.at;
        }
    }
    template<int N,int G,bool Pair> static inline __attribute__((always_inline)) void reduce(V* __restrict b,const V* __restrict a,const Word* __restrict src,const Job &j){
        constexpr int h=__builtin_ctz(N/G)-1;
        if constexpr(G>=1){
            V x=src[j.sel[h-2]].v,y=src[j.sel[h-1]].v,z=src[j.sel[h]].v;
            auto mux=[](V s,V l,V r){if constexpr(Pair)return (~s&l)|(s&r);else return l^(s&(l^r));};
            for(int i=G;i<2*G;i++){
                V p,q,r,s;
                if constexpr(G==N/8){
                    int k=8*i-N;
                    p=a[k]^(x&a[k+1]);q=a[k+2]^(x&a[k+3]);r=a[k+4]^(x&a[k+5]);s=a[k+6]^(x&a[k+7]);
                }else{
                    int k=8*i;
                    p=mux(x,b[k],b[k+1]);q=mux(x,b[k+2],b[k+3]);r=mux(x,b[k+4],b[k+5]);s=mux(x,b[k+6],b[k+7]);
                }
                b[4*i]=p;b[4*i+1]=q;b[4*i+2]=r;b[4*i+3]=s;
                V m=mux(y,p,q),n=mux(y,r,s);
                b[2*i]=m;b[2*i+1]=n;b[i]=mux(z,m,n);
            }
            if constexpr(G>=8)reduce<N,G/8,Pair>(b,a,src,j);
            if constexpr(G==2){V x=src[j.sel[h+1]].v;b[1]=mux(x,b[2],b[3]);}
            if constexpr(G==4){
                V s=src[j.sel[h+1]].v,t=src[j.sel[h+2]].v;
                b[2]=mux(s,b[4],b[5]);b[3]=mux(s,b[6],b[7]);b[1]=mux(t,b[2],b[3]);
            }
        }else{
            V s=src[j.sel[h]].v;
            for(int i=G;i<2*G;i++)b[i]=(~s&b[2*i])|(s&b[2*i+1]);
            if constexpr(G>1)reduce<N,G/2,Pair>(b,a,src,j);
        }
    }
    template<int N,bool Pair> void eval(Word* __restrict dest,const Word* __restrict src) const {
        alignas(64) V buf[N],ar[N];
        int prev=-1;
        for(auto &j:jobs){
            if(j.column!=prev){
                prev=j.column;
                for(int i=0;i<N;i+=2){
                    ar[i]=src[prev+i*(4096/N)].v;
                    ar[i+1]=ar[i]^src[prev+(i+1)*(4096/N)].v;
                }
            }
            reduce<N,N/8,Pair>(buf,ar,src,j);
            for(int i=j.at;i<j.at+j.n;i++)dest[i].v=buf[taps[i]];
        }
    }
    void run(Word*dest,const Word*src,bool pair)const {
        if(width==16){if(pair)eval<256,true>(dest,src);else eval<256,false>(dest,src);}
        if(width==32){if(pair)eval<128,true>(dest,src);else eval<128,false>(dest,src);}
        if(width==64){if(pair)eval<64,true>(dest,src);else eval<64,false>(dest,src);}
    }
};
struct Writes {
    struct Tap {int src,id;};
    vector<Tap> taps;
    vector<int> offset,loc;
    int split=0, width=0, ports=0, start=0,end=0;
    Writes(const Graph&q,const Reads&r){
        int W=r.width;
        if(!W||r.jobs.empty()||q.link.size()<4096||q.base-int(q.link.size())!=66)return;
        int P=W==16?24:W==32?16:8;
        int N=q.g.size(),mx=0,last=0;
        vector<int> slot(N),mask(4096/W*P,-1),data(W*P,-1),nodes(4096*P);
        for(int j=0;j<4096;j++){
            int i=q.roots[j]/2;
            if(q.roots[j]&1)return;
            last=max(last,i);
            for(int p=P-1;p>=0;p--){
                if(i<q.base||slot[i]||r.slot[i])return;
                slot[i]=-1;nodes[j*P+p]=i;
                auto [k,x,y,z]=q.g[i];if(k!=4)return;
                mx=max({mx,x,z});
                int &m=mask[(j/W)*P+p],&d=data[p*W+(j%W)];
                if((m>=0&&m!=x)||(d>=0&&d!=z))return;
                m=x;d=z;
                if(x<q.base||z<q.base||r.slot[x]||r.slot[z])return;
                i=y;
            }
            if(i!=66+j)return;
        }
        if(mx>=last||last+1>=N)return;
        vector<char> needed(N);
        for(int i=4096;i<q.roots.size();i++)needed[q.roots[i]/2]=1;
        for(int i=q.base;i<N;i++)if(!slot[i]&&q.last[i]){
            auto [k,x,y,z]=q.g[i];
            if(i<=last&&(slot[x]||slot[y]||slot[z]))return;
            needed[x]=needed[y]=needed[z]=1;
        }
        int base=q.base+2048+r.taps.size();
        int next=base;
        for(auto a:{&mask,&data})for(int i:*a){if(slot[i])return;slot[i]=next++;}
        for(int j=0;j<4096;j+=W){
            offset.push_back(taps.size());
            for(int p=0;p<P;p++)for(int b=0;b<W;b++){
                int i=nodes[(j+b)*P+p];
                if(needed[i]){slot[i]=-next++;taps.push_back({p*W+b,i});}
            }
        }
        offset.push_back(taps.size());
        split=last+1; width=W;ports=P;loc.swap(slot);start=base;end=next;
    }
    template<int W,int P> void eval(Word * __restrict tmp,Word * __restrict out,const Word * __restrict in)const{
        const Word *mask=tmp+start,*data=mask+P*(4096/W);
        Word *tapped=tmp+start+P*(4096/W+W);
        alignas(64) V x[W*P];
        for(int i=0;i<4096;i+=W){
            for(int b=0;b<W;b+=8){
                V val[8];
                #pragma GCC unroll 8
                for(int k=0;k<8;k++)val[k]=in[66+i+b+k].v;
                for(int p=0;p<P;p++){
                    V s=mask[(i/W)*P+p].v;
                    #pragma GCC unroll 8
                    for(int k=0;k<8;k++){
                        V y=data[p*W+b+k].v;
                        val[k]=(val[k]&~s)|(s&y);
                        x[p*W+b+k]=val[k];
                    }
                }
                #pragma GCC unroll 8
                for(int k=0;k<8;k++)out[66+i+b+k].v=val[k];
            }
            for(int j=offset[i/W];j<offset[i/W+1];j++)tapped[j].v=x[taps[j].src];
        }
    }
    void run(Word*t,Word*out,const Word*in)const{
        if(width==16)eval<16,24>(t,out,in);
        if(width==32)eval<32,16>(t,out,in);
        if(width==64)eval<64,8>(t,out,in);
    }
};
struct Code{
    Reads reads;
    Writes writes;
    unsigned char *start,*p,*raw;
    
    size_t cap;
    int size=0;
    vector<int> output;
    using Fn=void(*)(Word*,Word*,Word*);
    Fn fn=nullptr,part2=nullptr;
    void byte(int x){*p++=x;}
    // rdi points to hot[4], rax/rcx/rdx/rsi to hot[12,20,28,36]
    int hot;
    bool sib=false;

    void addr(int reg,int operand){
        int m=(reg&7)*8;
        int index=operand-hot;
        if(sib&&index>=256)index+=32;
        if(operand<0)byte(0xc0+m+((~operand)&7));
        else if(index<0){byte(0x80+m+(sib?0:6));int off=operand*32;memcpy(p,&off,4);p+=4;}
        else if(operand>=2000000){byte(0x80+m+(sib?1:2));int off=(operand-2000000)*32;memcpy(p,&off,4);p+=4;}
        else if(sib&&index<256){
            // rdi, rax, rcx, rdx: base pointers for four rows
            // rbx, rbp, rsi: 4/12/20 row strides, scaled by 1/2/4/8
            static const int regs[4]={7,0,1,2};
            static const int idxs[8]={0,3,11,5,19,6,13,27};
            int base=regs[(index/8)%4],ix=idxs[index/32];
            if(!ix)byte(0x40+m+base);
            else{byte(0x40+m+4);byte(ix*8+base);}
            byte((index%8-4)*32);
        }else if(!sib&&(unsigned)index<24){
            static const int regs[3]={7,0,1};
            byte(0x40+m+regs[index/8]);byte((index%8-4)*32);
        }else {byte(0x80+m+7);int off=(index-4)*32;memcpy(p,&off,4);p+=4;}
    }
    void emit(int op,int dst,int a,int b){
        int x=(dst<8?128:0);
        int y=((15-a)<<3)|5;
        if(sib&&b>=0&&(b<hot||b>=2000000)){byte(0xc4);byte(x+65);byte(y);}
        else if(b<-8){byte(0xc4);byte(x+65);byte(y);}
        else {byte(0xc5);byte(x+y);}
        byte(op);addr(dst,b);
    }
    static constexpr int REG=14;
    Code(const Graph &q):reads(q),writes(q,reads){
        int far=0;
        if(q.simple)for(int i=q.base;i<q.g.size();i++)far+=q.last[i]-i>120&&q.last[i]-i<1024;
        cap=q.g.size()*64+4096+(1<<22);
        start=p=raw=(unsigned char*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
        if(start==MAP_FAILED)return;
        sib=far>int(q.g.size())/6;
        {
            start=p=(unsigned char*)(((uintptr_t)raw+2097151)&~uintptr_t(2097151));
            madvise(start,cap-(start-raw),MADV_HUGEPAGE);
        }
        if(writes.split)sib=false;
        hot=q.base;
        int A=hot+2048,S=A+32;
        constexpr int maxlen=7;
        unsigned char *cell[17][17]{};
        auto aux=[&](int op,int dst,int a,int disp){
            byte(0xc4);byte((dst<8?128:0)+65);byte(((15-a)<<3)|5);
            byte(op);int mod=(dst&7)*8;
            if(disp>=-128&&disp<128){byte(0x40+mod);byte(disp);}
            else {byte(0x80+mod);memcpy(p,&disp,4);p+=4;}
        };
        if(!q.tiles.empty()){
            for(int len=1;len<=maxlen;len++)for(int keep=0;keep<len;keep++){
                cell[len][keep]=p;
                int ci=1;
                for(int k=0;k<len;k++){
                    bool early=k==keep&&k<len-1;
                    int v=early?3:9,co=early?8:1;
                    aux(0xdb,v,0,(A+k-S-4)*32);
                    aux(0x6f,2,0,(k+1-4)*32);
                    emit(0xef,v+1,2,~v);
                    emit(0xdb,v+2,2,~v);
                    emit(0xef,v+3,ci,~(v+1));
                    emit(0xdb,v+4,ci,~(v+1));
                    emit(0xeb,co,v+2,~(v+4));
                    aux(0x7f,v+3,0,(k-4)*32);
                    ci=co;
                }
                byte(0x49);byte(0x81);byte(0xc0);
                int inc=len*32;memcpy(p,&inc,4);p+=4;
                byte(0xc3);
            }
        }

        auto entry=p;
        emit(0x76,15,15,~15);
        if(sib){
            byte(0x53);byte(0x55);
            byte(0x49);byte(0x89);byte(0xf0); // mov r8,rsi
            byte(0x49);byte(0x89);byte(0xd1); // mov r9,rdx
            for(int i:{0,1,2}){
                byte(0x48);byte(0x8d);byte(0x87+8*i);
                int offset=(i+1)*256;memcpy(p,&offset,4);p+=4;
            }
            for(int i:{3,5,6}){
                byte(0xb8+i);int n=(i==3?4:i==5?12:20)*256;
                memcpy(p,&n,4);p+=4;
            }
        }else for(int i:{0,1}){
            byte(0x48);byte(0x8d);byte(0x87+8*i);
            int offset=(i==6?4:i+1)*256;memcpy(p,&offset,4);p+=4;
        }
        int N=q.g.size();
        vector<int> mem(N),free,free2;
        int next=q.base,cold=q.base+2048+reads.taps.size();
        if(!q.tiles.empty())cold+=68;
        if(writes.split)cold=writes.end;
        for(int i=0;i<q.base;i++)mem[i]=i;
        auto load=[&](int a,int r){if(a<0)return ~a;emit(0x6f,r,0,a);return r;};
        int fbegin=hot-q.link.size();
        vector<int> ffslot(hot);
        for(int i=0;i<fbegin;i++)ffslot[i]=i;
        int nff=fbegin;
        for(int i=0;i<N;i++)for(int j=q.ffs[i];j>=0;j=q.link[j])ffslot[fbegin+j]=nff++;
        if(!reads.jobs.empty())iota(ffslot.begin(),ffslot.end(),0);
        int strategy=reads.jobs.empty()?2:0;
        vector<int> retired(q.link.size());
        iota(retired.begin(),retired.end(),fbegin);
        auto until=[&](int a){return writes.split&&a<4162?max(q.last[a],writes.split):q.last[a];};
        if(strategy){
            sort(retired.begin(),retired.end(),[&](int a,int b){return until(a)<until(b);});
            if(strategy==2&&reads.jobs.empty()){
                for(int i=0;i<retired.size();i++)ffslot[retired[i]]=fbegin+i;
            }
        }else retired.clear();
        int reclaim=0,now=0;
        for(int i=0;i<hot;i++)mem[i]=ffslot[i];
        auto save=[&](int i,int r){
            for(int j=q.ffs[i];j>=0;j=q.link[j]){
                if(q.roots[j]&1)emit(0xef,14,r,~15);
                emit(0x7f,(q.roots[j]&1)?14:r,0,2000000+ffslot[fbegin+j]);
            }
        };
        for(int i=0;i<hot;i++)if(q.ffs[i]>=0){emit(0x6f,14,0,mem[i]);
            for(int j=q.ffs[i];j>=0;j=q.link[j]){
                if(q.roots[j]&1)emit(0xef,13,14,~15);
                emit(0x7f,(q.roots[j]&1)?13:14,0,2000000+ffslot[fbegin+j]);
            }
        }
        if(!reads.jobs.empty())for(int i=q.base;i<N;i++)if(reads.slot[i]>0){
            mem[i]=reads.slot[i];
            if(q.ffs[i]>=0){
                emit(0x6f,0,0,mem[i]);save(i,0);
            }
        }
        // Look-ahead: register holds the value until its next use. Evict distant uses.
        vector<array<int,3>> uses(N);
        vector<int> first(N,N+1),reg(N,-1);
        for(int i=N-1;i>=q.base;i--)if(q.last[i]){
            auto [k,x,y,z]=q.g[i];
            uses[i]={first[x],first[y],first[z]};
            first[x]=first[y]=i;if(k>=4)first[z]=i;
        }
        int regto[REG]={};alignas(32) int till[16]={};
        for(int j=0;j<REG;j++)till[j]=((N+1)<<4)+15-j;
        int tilePos=0;
        int group=sib?2048:(!q.tiles.empty()?4096:0);
        vector<int> scheduled(N),order;

        int prior=0;
        if(group)for(int i=q.base;i<N;i++){
            bool boundary=group?((i-q.base)%group==0):false;
            if(boundary||i==N-1){
                int x=max(q.base,i-group);
                while(prior<q.tiles.size()&&q.tiles[prior].end<=x)prior++;
                if(prior<q.tiles.size())x=min(x,q.tiles[prior].start);
                sort(order.begin(),order.end(),[&](int a,int b){return q.last[a]<q.last[b];});
                for(int a:order){
                    if(reclaim<retired.size() && until(retired[reclaim])<x)scheduled[a]=ffslot[retired[reclaim++]];
                    else scheduled[a]=cold++;
                }
                order.clear();
            }
            if(q.last[i]>=N-44500&&q.last[i]<N&&q.last[i]-i>=4096)order.push_back(i);
        }
        auto reserve=[&](int u){
            if(scheduled[u]){mem[u]=scheduled[u];return;}
            if(mem[u])return;
            auto &f=q.last[u]-u<2048?free:free2;
            int &id=q.last[u]-u<2048?next:cold;
            if(!f.empty()){mem[u]=f.back();f.pop_back();}
            else if(q.last[u]-u>=2048&&reclaim<retired.size()&&until(retired[reclaim])<now){mem[u]=ffslot[retired[reclaim++]];}
            else mem[u]=id++;
        };
        for(int i=q.base;i<N;i++){
            now=i;
            if(tilePos<q.tiles.size()&&q.tiles[tilePos].start==i){
                const auto &m=q.tiles[tilePos++];
                for(int j=0;j<REG;j++){
                    int a=regto[j];
                    if(a&&q.last[a]>=i&&!mem[a]){reserve(a);emit(0x7f,j,0,mem[a]);}
                    reg[a]=-1;regto[j]=0;till[j]=((N+1)<<4)+15-j;
                }
                for(int j=0;j<m.w;j++){
                    emit(0x6f,2,0,mem[m.in[j]]);emit(0x7f,2,0,A+j);
                    emit(0x6f,2,0,mem[m.in[m.w+j]]);emit(0x7f,2,0,S+1+j);
                }
                int u=i;
                auto deliver=[&](int r){
                    if(q.last[u]>=m.end){reserve(u);emit(0x7f,r,0,mem[u]);}
                    if(q.ffs[u]>=0)save(u,r);
                    ++u;
                };
                for(int y=0;y<m.h;y++){
                    int a=mem[m.in[2*m.w+2*y]],b=mem[m.in[2*m.w+2*y+1]];
                    emit(0x6f,0,0,b);
                    if(y){emit(0x6f,1,0,S);emit(0xdb,1,1,a);deliver(1);}
                    else emit(0x6f,1,0,a);
                    byte(0x4c);byte(0x8d);byte(0x87);int off=(S-hot)*32;memcpy(p,&off,4);p+=4;
                    int side=m.w-int(!y&&m.leading);
                    for(int j=0;j<side;){
                        int len=0,keep=-1;
                        while(len<maxlen&&j+len<side){
                            bool needed=false;
                            int v=u+len*6;
                            for(int k=v;k<v+6;k++)needed|=(q.last[k]>=m.end||q.ffs[k]>=0);
                            ++len;
                            if(needed){if(keep>=0)break;keep=len-1;}
                        }
                        if(keep<0)keep=len-1;
                        int rel=cell[len][keep]-(p+5);byte(0xe8);memcpy(p,&rel,4);p+=4;
                        if(keep<len-1){
                            u+=6*keep;
                            for(int r=3;r<=8;r++)deliver(r);
                            u+=6*(len-2-keep);
                        }else u+=6*(len-1);
                        for(int r=9;r<=13;r++)deliver(r);
                        deliver(1);
                        j+=len;
                    }
                    if(side<m.w){
                        emit(0xdb,3,0,A+side);deliver(3);
                        emit(0xef,4,1,~3);emit(0x7f,4,0,S+side);deliver(4);
                        emit(0xdb,1,1,~3);deliver(1);
                    }
                    emit(0x7f,1,0,S+m.w);
                }
                for(int a:m.in)if(a>=q.base&&q.last[a]>=i&&q.last[a]<m.end&&mem[a]){
                    ((mem[a]>=q.base+2048||mem[a]<q.base)?free2:free).push_back(mem[a]);mem[a]=0;
                }
                i=m.end-1;
                continue;
            }
            if(i==writes.split){
                for(int j=0;j<REG;j++){
                    int a=regto[j];
                    if(a&&q.last[a]>=i&&!mem[a]){mem[a]=cold++;emit(0x7f,j,0,mem[a]);}
                    reg[a]=-1;regto[j]=0;till[j]=((N+1)<<4)+15-j;
                }
                byte(0xc5);byte(0xf8);byte(0x77);byte(0xc3);
                part2=(Fn)p;
                emit(0x76,15,15,~15);
                for(int b:{0,1}){byte(0x48);byte(0x8d);byte(0x87+8*b);int off=(b+1)*256;memcpy(p,&off,4);p+=4;}
                for(auto [src,a]:writes.taps){
                    mem[a]=-writes.loc[a];
                    if(q.ffs[a]>=0){emit(0x6f,0,0,mem[a]);save(a,0);}
                }
            }
            if(!q.last[i]||(!reads.jobs.empty()&&reads.slot[i])||(writes.split&&writes.loc[i]<0))continue;
            auto [k,x,y,z]=q.g[i];
            auto operand=[&](int u){return reg[u]>=0?~reg[u]:mem[u];};
            int a=operand(x),b=operand(y),d=operand(z);
            auto touch=[&](int u,int j){if(reg[u]>=0)till[reg[u]]=(j<<4)+15-reg[u];};
            touch(x,uses[i][0]);touch(y,uses[i][1]);if(k>=4)touch(z,uses[i][2]);
            auto v=_mm256_max_epi32(_mm256_load_si256((const V*)till),_mm256_load_si256((const V*)(till+8)));
            auto h=_mm_max_epi32(_mm256_extracti128_si256(v,1),_mm256_castsi256_si128(v));
            h=_mm_max_epi32(h,_mm_shuffle_epi32(h,0x4e));
            h=_mm_max_epi32(h,_mm_shuffle_epi32(h,0xb1));
            int r=15-(_mm_cvtsi128_si32(h)&15);
            int victim=regto[r];
            if(victim && q.last[victim]>i&&!mem[victim]){
                reserve(victim); emit(0x7f,r,0,mem[victim]);
            }
            reg[victim]=-1;
            reg[i]=r;regto[r]=i;till[r]=(first[i]<<4)+15-r;
            if(k<4){
                static const int ops[]={0xdb,0xeb,0xef,0xdf};
                if(k!=3&&a>=0&&b<0)swap(a,b);
                if(k!=3&&a<-8&&b<0&&b>=-8)swap(a,b);
                int t=load(a,14);
                emit(ops[k],r,t,b);
            }else{
                int t=load(b,14);
                emit(0xef,14,t,d);
                if(k==5)emit(0xef,14,14,~15);
                emit(0xdb,14,14,a);
                emit(0xef,r,14,b);
            }
            if(q.ffs[i]>=0)save(i,r);
            if(writes.split&&writes.loc[i]>0){mem[i]=writes.loc[i];emit(0x7f,r,0,mem[i]);}
            auto release=[&](int u){if(u>=q.base && q.last[u]==i && mem[u] && !(writes.split&&i<writes.split&&writes.loc[u]>0)) ((mem[u]>=q.base+2048||mem[u]<q.base)?free2:free).push_back(mem[u]);};
            release(x);if(y!=x)release(y);if(k>=4&&z!=x&&z!=y)release(z);
        }
        for(int j=0;j<REG;j++){
            int u=regto[j];
            if(u && q.last[u]==N){mem[u]=cold++;emit(0x7f,j,0,mem[u]);}
        }
        if(sib){byte(0x5d);byte(0x5b);}
        byte(0xc5);byte(0xf8);byte(0x77);byte(0xc3);
        size=max(cold,next)+(sib?32:0);
        for(int u:q.roots)output.push_back((mem[u>>1]+(sib&&mem[u>>1]>=hot+224?32:0))*2+(u&1));
        if(next>hot+2048)return;
        if(!mprotect(start,(p-start+2097151)&-2097152,PROT_READ|PROT_EXEC))fn=(Fn)entry;
    }
    ~Code(){if(start!=MAP_FAILED)munmap(raw,cap);}
};
template<int Shift> static inline __attribute__((always_inline)) void transposeStage(U *v){
    constexpr U mask=~U(0)/((U(1)<<Shift)+1);
    for(int i=0;i<64;i+=Shift*2){
        for(int j=i;j<i+Shift;j++){
            U d=((v[j]>>Shift)^v[j+Shift])&mask;
            v[j]^=d<<Shift;v[j+Shift]^=d;
        }
    }
    if constexpr(Shift>1)transposeStage<Shift/2>(v);
}
static inline void inputs(Word *p,U *s,int n){
    alignas(32) U buf[256];
    if(n<256)fill(buf+n,buf+256,U(0));
    for(int i=0;i<n;i++){buf[i]=mix64(s[i]);s[i]+=delta;}
    for(int i=0;i<256;i+=64)transposeStage<32>(buf+i);
    for(int i=0;i<64;i++)p[i].v=_mm256_set_epi64x(buf[i+192],buf[i+128],buf[i+64],buf[i]);
}
static inline V invert(V v,int tag){return v^_mm256_set1_epi32(-(tag&1));}
static void interpret(const Graph&q,Word* w){
    for(int i=q.base;i<int(q.g.size());i++){
        auto [k,a,b,d]=q.g[i];V x=w[a].v,y=w[b].v,z;
        switch(k){case 0:z=x&y;break;case 1:z=x|y;break;case 2:z=x^y;break;
        case 3:z=~x&y;break;default:z=y^(x&(y^invert(w[d].v,k)));}
        w[i].v=z;
    }
}
static vector<U> run(const Circuit &c,const Graph &q,const Code &code){
    vector<U> ret(c.M);
    vector<uint8_t> selectors(c.T*16*64);
    for(int t=0;t<c.T;t++){
        alignas(32) U row[64]={};
        for(int j=0;j<c.O;j++)row[j]=mix64(U(t)*c.O+j);
        transposeStage<32>(row);
        for(int j=0;j<c.O;j+=4)for(int i=0;i<64;i++)selectors[1024*t+16*j+i]=(row[i]>>j)&15;
    }
    int blocks=(c.M+255)/256;
    int threads=code.sib?4:8;
    if(!code.reads.jobs.empty()&&code.reads.width>=32)threads=6;
    if(!q.tiles.empty()&&code.fn&&code.p-code.start>2400000)threads=6;
    #pragma omp parallel for num_threads(min(threads,blocks)) schedule(static)
    for(int l=0;l<blocks;l++){
        int m=l*256,n=min(256,c.M-m);
        alignas(32) U s[256],h[256]={};
        for(int j=0;j<n;j++)s[j]=mix64(c.seed^(m+j));
        vector<Word> w(code.fn?code.size:q.g.size()),buf1(q.base),buf2(q.base),next(c.F);
        Word *cur=buf1.data(),*dest=buf2.data();
        const int *out=code.fn?code.output.data():q.roots.data();
        V digest[64]={};
        for(int t=0;t<c.T;t++){
            inputs((code.fn?cur:w.data())+2,s,n);
            if(code.fn){
                if(!code.reads.jobs.empty())code.reads.run(w.data()+q.base+2048+(code.sib?32:0),cur,true);
                code.fn(w.data()+code.hot+4,cur,dest);
                if(code.part2){code.writes.run(w.data(),dest,cur);code.part2(w.data()+code.hot+4,cur,dest);}
            }else interpret(q,w.data());
            for(int j=0;j<c.O;j+=4){
                alignas(32) V table[16];table[0]=_mm256_setzero_si256();
                for(int u=0;u<4;u++){
                    V x=_mm256_setzero_si256();
                    if(j+u<c.O){
                        int id=out[c.F+j+u];
                        x=invert((code.fn&&id/2<q.base?cur[id>>1]:w[id>>1]).v,id);
                    }
                    for(int k=0;k<(1<<u);k++)table[k+(1<<u)]=table[k]^x;
                }
                const uint8_t*index=selectors.data()+1024*t+16*j;
                for(int i=0;i<64;i++)digest[i]^=table[index[i]];
            }
            if(code.fn){swap(cur,dest);continue;}
            for(int f=0;f<c.F;f++){
                int id=out[f];next[f].v=invert(w[id>>1].v,id);
            }
            memcpy(w.data()+2+c.I,next.data(),32*c.F);
        }
        for(int i=0;i<64;i++){
            U temp[4];memcpy(temp,&digest[i],32);
            for(int k=0;k<4;k++)h[64*k+i]=temp[k];
        }
        for(int i=0;i<256;i+=64)transposeStage<32>(h+i);
        copy_n(h,n,ret.data()+m);
    }
    return ret;
}
}
vector<U> simulate(const Circuit &c){
    if(c.G<1024)return small(c);
    Graph q(c);
    Code code(q);
    auto ret=run(c,q,code);
    return ret;
}
