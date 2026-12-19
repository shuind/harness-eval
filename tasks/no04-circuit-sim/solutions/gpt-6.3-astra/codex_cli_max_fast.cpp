#include <algorithm>
#include <vector>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>

struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};

namespace {
using namespace std;
using U=uint64_t;
using V=__m256i;

constexpr U delta=0x9e3779b97f4a7c15ULL;
inline U mix(U x) {
    x+=delta;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline void transpose(U *x) {
    for (int s=1; s<64; s*=2) {
        U m=~U(0)/((U(1)<<s)+1);
        for (int j=0; j<64; j+=s*2)
            for (int k=j; k<j+s; ++k) {
                U b=((x[k]>>s)^x[k+s])&m;
                x[k]^=b<<s;
                x[k+s]^=b;
            }
    }
}

enum {AND=0xdb,OR=0xeb,XOR=0xef,ANDN=0xdf,MUX=0,MUXN=1};
struct Gate { int a,b,c,op; };

// A literal (2*i + inv) denotes signal i, possibly inverted.
// Make inversion free by selecting an appropriate instruction and polarity.
struct ReadPlan {
    struct Tree {
        uint16_t addr[8];int bit,begin,end,mid;
    };
    vector<Tree> trees;
    vector<uint8_t> taps;
    int width=0,offset=0;
    void init(const Circuit &c,vector<U> &links,int &B) {
        int f=c.I+2;
        if(c.F<4096 || c.G<200000)return;
        int counts[3]={};
        for(int i=0;i<4096;++i)if(c.type[i]==7 && c.in1[i]>=f && c.in2[i]<f+4096) {
            int w=c.in2[i]-c.in1[i];
            if(w==16)counts[0]++;
            if(w==32)counts[1]++;
            if(w==64)counts[2]++;
        }
        int ix=max_element(counts,counts+3)-counts;
        if(counts[ix]<400)return;
        width=16<<ix;
        int level=8-ix;
        int n=1<<level,N=B+c.G;
        constexpr U done=U(1)<<63;
        constexpr int mask=(1<<19)-1,child=1<<28;
        vector<int> fan(N);
        for(int i=B;i<N;i++){
            U z=links[i];
            int a=z&mask,b=(z>>19)&mask,d=(z>>38)&mask;
            fan[a]++;fan[b]++;fan[d]++;
            if((z>>57)==7&&a<B) {
                fan[b]|=child;
                fan[d]|=child;
            }
        }
        for(int x:c.d)fan[x]++;
        for(int x:c.out)fan[x]++;
        struct Candidate {Tree t;int root;};
        vector<Candidate> found;
        for(int i=B;i<N;i++)if(!(fan[i]&child) && (links[i]>>57)==7 && (links[i]&mask)<B){
            Tree t={};
            int y=i;
            for(int l=level-1;l>=0;--l){
                U z=links[y];
                if(y<B || (z>>57)!=7 || (z&mask)>=B){y=0;break;}
                t.addr[l]=z&mask;y=(z>>19)&mask;
            }
            if(y<f || y>=f+width)continue;
            t.bit=y-f;
            found.push_back({t,i});
        }
        sort(found.begin(),found.end(),[](const Candidate& a,const Candidate& b){
            return a.t.bit<b.t.bit;
        });
        offset=B;
        int ids[512];
        for(auto [t,r]:found){
            ids[1]=r;
            bool ok=true;
            for(int l=level-1,h=1;l>=0&&ok;l--,h*=2){
                for(int j=h;j<2*h;j++) {
                    U z=links[ids[j]];
                    if((z>>57)!=7 || int(z&mask)!=t.addr[l]){ok=false;break;}
                    ids[j*2]=(z>>19)&mask;ids[j*2+1]=(z>>38)&mask;
                }
            }
            if(!ok)continue;
            for(int j=0;j<n;j++)if(ids[j+n]!=f+t.bit+j*width){ok=false;break;}
            if(!ok)continue;
            t.begin=taps.size();
            for(int j=1;j<n;j++){
                int x=ids[j];
                if(j==1||(fan[x]&~child)>1){
                    links[x]=done|U(2*(offset+taps.size()));taps.push_back(j);
                }else links[x]=done;
            }
            t.end=taps.size();
            t.mid=t.end;
            while(t.mid>t.begin&&taps[t.mid-1]>=n/2)--t.mid;
            trees.push_back(t);
        }
        B+=taps.size();
        sort(trees.begin(),trees.end(),[&](const Tree&x,const Tree&y){
            if(x.bit!=y.bit)return x.bit<y.bit;
            int kx=x.end-x.begin,ky=y.end-y.begin;
            if(width==64)return kx<ky;
            if(x.mid-x.begin!=y.mid-y.begin)return x.mid-x.begin<y.mid-y.begin;
            return kx<ky;
        });
    }
    template<int L>
    __attribute__((always_inline)) static inline V eval(const V *f,const V *a,V *tmp,int k) {
        if constexpr(L==1)return f[0]^(f[1]&a[0]);
        else {
            V u=eval<L-1>(f,a,tmp,k*2);
            V v=eval<L-1>(f+(1<<(L-1)),a,tmp,k*2+1);
            return tmp[k]=u^(a[L-1]&(u^v));
        }
    }
    template<int L> void compute(V *v,int f0,const V *cur)const {
        constexpr int N=1<<L,W=4096/N;
        alignas(64) V ff[N],tmp[N],a[L];
        int bit=-1;
        for(auto& t:trees){
            V *out=v+offset+t.begin;
            if(t.bit!=bit) {
                bit=t.bit;
                for(int i=0;i<N;i+=2){
                    ff[i]=cur[bit+i*W];
                    ff[i+1]=ff[i]^cur[bit+(i+1)*W];
                }
            }
            #pragma GCC unroll 8
            for(int i=0;i<L;i++)a[i]=(cur-f0)[t.addr[i]];
            eval<L>(ff,a,tmp,1);
            for(int i=t.begin;i<t.mid;i++)*out++=tmp[taps[i]];
            for(int i=t.mid;i<t.end;i++){
                int k=taps[i]*2-N;
                *out++=ff[k]^(a[0]&ff[k+1]);
            }
        }
    }
    void calc(V *v,int f0,const V*cur)const {
        if(width==64)compute<6>(v,f0,cur);
        else if(width==32)compute<7>(v,f0,cur);
        else if(width==16)compute<8>(v,f0,cur);
    }
};

struct WritePlan {
    int cols=0,rows=0,p=0;
    int lo=-1,hi=-1;
    vector<int> sel,data,raw;
    bool prepare(const Circuit &c,int W,int B,int f, const vector<U> &edges) {
        constexpr int mask=(1<<19)-1;
        if(!W)return false;
        int j=c.d[0];
        for(;j>=B&&c.type[j-B]==7&&p<=24;j=c.in1[j-B])p++;
        if(p<8||p>24||p%8||j!=f)return false;
        cols=W;rows=4096/W;
        sel.resize(rows*p);data.resize(cols*p);raw.resize(4096*p);
        vector<char> used(c.G);
        for(int i=0;i<4096;++i) {
            int x=c.d[i];
            for(int k=p-1;k>=0;--k) {
                int u=x-B;
                U z=edges[x]; if(u<0||(z>>57)!=7||used[u])return false;
                used[u]=1;
                raw[i*p+k]=x;
                int &s=sel[i/W*p+k],&d=data[i%W*p+k];
                if(i%W&&int(z&mask)!=s)return false;
                if(i>=W&&int((z>>38)&mask)!=d)return false;
                s=z&mask;d=(z>>38)&mask;
                x=(z>>19)&mask;
            }
            if(x!=f+i)return false;
        }
        return true;
    }
    void insert(vector<Gate> &g,vector<U>&links,int f) {
        constexpr U done=U(1)<<63;
        for(int u:raw)if(links[u]&done)return;
        for(int&u:sel)u=int(links[u]);
        for(int&u:data)u=int(links[u]);
        lo=g.size();
        for(int i=0;i<4096;i++)for(int k=0;k<p;k++) {
            int s=sel[i/cols*p+k],d=data[i%cols*p+k];
            int j=g.size();
            g.push_back({s>>1,k?j-1:f+i,d>>1,4+(s&1)+2*(d&1)});
            links[raw[i*p+k]]=done|U(2*j);
        }
        hi=g.size();
    }
};

struct Product {
    vector<int> a,b,raw;
    int w=0,lo=0,hi=0;
    bool match(const vector<U> &edges,int B,const vector<int>&rows,const vector<int>&fa,
               const vector<int>&prev,const vector<int>&sum){
        w=int(rows.size())+1;
        if(w!=8&&w!=16&&w!=32)return false;
        auto is=[&](int x,int op){return x>=B && int(edges[x]>>57)==op;};
        auto A=[&](int x){return int(edges[x]&0x7ffff);};
        auto D=[&](int x){return int((edges[x]>>19)&0x7ffff);};
        a.resize(w);b.resize(w);
        int s[33]={},f[33]={};
        for(int y=1;y<w;y++){
            int z=rows[w-1-y];
            for(int x=w-1;x>=1;--x){
                if(!fa[z])return false;
                f[x]=z;z=prev[z];
            }
            if(!is(z,0)||!is(D(z),0))return false;
            f[0]=z;
            auto pi=[&](int x)->int{return x?D(A(f[x])):D(z);};
            auto si=[&](int x)->int{return x?A(A(f[x])):A(z);};
            if(y==1){
                s[w-1]=0;
                for(int x=0;x<w-1;x++) {
                    int gate=si(x);
                    if(!is(gate,0))return false;
                    if(!x)b[0]=D(gate);
                    if(D(gate)!=b[0])return false;
                    a[x+1]=A(gate);s[x]=gate;
                    raw.push_back(gate);
                }
                a[0]=A(pi(0));
            }
            b[y]=D(pi(0));
            for(int x=0;x<w;x++){
                int pp=pi(x);
                if(!is(pp,0)||D(pp)!=b[y]||A(pp)!=a[x]||si(x)!=s[x])return false;
            }
            int h=sum[A(z)];
            raw.push_back(pi(0));raw.push_back(z);
            raw.push_back(h&&D(h)==D(z)?h:0);
            for(int x=1;x<w;x++){
                int i=f[x];
                raw.push_back(pi(x));raw.push_back(A(i));raw.push_back(A(D(i)));
                raw.push_back(D(i));raw.push_back(i);raw.push_back(fa[i]);
                s[x-1]=fa[i];
            }
            s[w-1]=f[w-1];
        }
        return true;
    }
    void insert(vector<Gate>&g,vector<U>&links,int ix){
        for(int &x:a)x=int(links[x]);
        for(int &x:b)x=int(links[x]);
        lo=int(g.size());
        hi=lo+raw.size();
        g.resize(hi);
        for(int i=lo;i<hi;i++){
            int x=raw[i-lo];
            g[i].op=10000+ix;
            if(x)links[x]=(U(1)<<63)|U(i*2);
        }
    }
};

struct Network {
    vector<Product> products;
    WritePlan wr;
    ReadPlan read;
    int B,f0;
    vector<Gate> g;
    vector<int> d,out;
    vector<int> cache;
    int intern(int a,int b,int op) {
        int index=g.size();
        if(!cache.empty()){
            if(op!=ANDN && a>b)swap(a,b);
            uint32_t h=uint32_t(a)*0xabc98389u+uint32_t(b)*0x9e3779b1u+op*0x51ea67b9u;
            int &k=cache[h>>16];
            Gate prev=g[k];
            if(prev.a==a&&prev.b==b&&prev.op==op)return 2*k;
            k=index;
        }
        g.push_back({a,b,0,op});return 2*index;
    }
    int binary(int a,int b,int t) {
        if(t==2) {
            if(a<=1) return b^a;
            if(b<=1) return a^b;
            if((a>>1)==(b>>1)) return (a^b)&1;
            if(!cache.empty()){
                if(b>a)swap(a,b);
                auto y=g[a>>1];
                if(y.op==XOR){
                    if(y.a==(b>>1))return y.b*2+((a^b)&1);
                    if(y.b==(b>>1))return y.a*2+((a^b)&1);
                }
            }
            return intern(a>>1,b>>1,XOR)^((a^b)&1);
        }
        if(t==1) return binary(a^1,b^1,0)^1;
        if(a==0 || b==0 || (a^b)==1) return 0;
        if(a==1 || a==b) return b;
        if(b==1) return a;
        int op=AND,inv=0;
        if((a&b)&1) { op=OR;inv=1; }
        else if((a^b)&1) { op=ANDN; if(b&1) swap(a,b); }
        return intern(a>>1,b>>1,op)^inv;
    }
    bool simple=false;
    // If one operand is also an immediate input of the other one,
    // tabulate the composition on the two remaining variables.
    int reduceBinary(int a,int b,int op) {
        int inv=0;
        for(int pass=0;pass<8;pass++) {
            if((b>>1)>(a>>1))swap(a,b);
            if((a>>1)<B || (a>>1)==(b>>1) || b<2)break;
            Gate h=g[a>>1];
            if(h.op<AND||h.op>XOR)break;
            int p=b>>1;
            if(h.a!=p && h.b!=p)break;
            int l=h.a==p?10:12, r=h.b==p?10:12;
            int u=h.op==XOR?l^r:h.op==AND?l&r:h.op==ANDN?~l&r:l|r;
            if(a&1)u^=15;
            int v=(b&1)?5:10;
            int res=op==2?u^v:op==1?u|v:u&v;
            if(res&1){res^=15;inv^=1;}
            a=2*p;b=2*(h.a==p?h.b:h.a);
            switch(res){
                case 0:return inv;
                case 2:b^=1;op=0;break;
                case 4:a^=1;op=0;break;
                case 6:op=2;break;
                case 8:op=0;break;
                case 10:return a^inv;
                case 12:return b^inv;
                case 14:op=1;break;
            }
        }
        return binary(a,b,op)^inv;
    }
    int add(int a,int b,int c,int t) {
        if(simple&&t<6)return reduceBinary(a,b,t%3)^int(t>=3);
        if(t<6) return t<3?binary(a,b,t):(binary(a,b,t-3)^1);
        if(t==6) return a^1;
        if(a&1) { swap(b,c); a^=1; }
        if(!a || b==c) return b;
        if((b^c)==1) return binary(a,b,2);
        if(!b || b==a) return binary(a,c,0);
        if(!c || c==(a^1)) return binary(a^1,b,0);
        if(b==1 || b==(a^1)) return binary(a^1,c,1);
        if(c==1 || c==a) return binary(a,b,1);
        int r=2*g.size()+(b&1);
        g.push_back({a>>1,b>>1,c>>1,(b^c)&1});
        return r;
    }
    vector<int> mul_order(const Circuit &c,int B,const vector<U>& edges) {
        int N=B+c.G;
        vector<int> sum(N),fa(N),prev(N),next(N),height(N);
        for(int k=0;k<c.G;k++) if(c.type[k]==2)
            sum[c.in0[k]]=k+B;
        auto a=[&](int i){return int(edges[i]&0x7ffff);};
        auto b=[&](int i){return int((edges[i]>>19)&0x7ffff);};
        auto type=[&](int i)->int {return i<B?-1:int(edges[i]>>57);};
        for(int i=B;i<N;i++) {
            if(type(i)!=1 || type(a(i))!=0 || type(b(i))!=0)continue;
            int p=a(b(i)),q=a(i),z=b(b(i));
            if(type(p)!=2 || a(q)!=a(p) || b(q)!=b(p) ||
                !sum[p] || b(sum[p])!=z)continue;
            fa[i]=sum[p];prev[i]=z;
        }
        for(int i=B;i<N;i++)if(fa[i]&&fa[prev[i]]){
            if(next[prev[i]])return {};
            next[prev[i]]=i;
        }
        vector<int> tails;
        for(int i=B;i<N;i++)if(fa[i]&&!next[i]){
            int j=i,len=0;
            while(fa[j])j=prev[j],len++;
            height[i]=len;
            if(len>2)tails.push_back(i);
        }
        vector<int> successor(N);
        for(int i:tails) {
            int z=a(a(i));
            if(height[z]==height[i]){
                if(successor[z])return {};
                successor[z]=i;
            }
        }
        vector<int> order,producer(N,-1);
        vector<vector<int>> deps,ops;
        vector<int> rows,cells;
        order.reserve(c.G);
        for(int i:tails)if(!successor[i]){
            rows.clear();
            for(int j=i;height[j]==height[i];j=a(a(j)))rows.push_back(j);
            bool mul=rows.size()>1;
            int num=ops.size();
            auto &step=ops.emplace_back();
            auto &src=deps.emplace_back();
            Product m;
            if(mul && m.match(edges,B,rows,fa,prev,sum)){
                for(int e:m.a)step.push_back(e);
                for(int e:m.b)step.push_back(e);
                step.push_back(-1-int(products.size()));
                for(int x:m.raw)if(x)producer[x]=num;
                src.insert(src.end(),m.a.begin(),m.a.end());
                src.insert(src.end(),m.b.begin(),m.b.end());
                products.push_back(move(m));continue;
            }
            auto wire=[&](int x,bool pp) {
                if(pp && type(x)==0) {
                    src.push_back(a(x));src.push_back(b(x));
                    producer[x]=num;
                }else src.push_back(x);
            };
            for(int k=(int)rows.size()-1;k>=0;--k) {
                cells.clear();
                for(int j=rows[k];fa[j];j=prev[j])cells.push_back(j);
                int carry=prev[cells.back()];
                if(type(carry)==0) {
                    wire(a(carry),mul&&k==int(rows.size())-1);
                    wire(b(carry),mul);
                    producer[carry]=num;
                    step.push_back(carry);
                    if(sum[a(carry)] && b(sum[a(carry)])==b(carry)) {
                        producer[sum[a(carry)]]=num;step.push_back(sum[a(carry)]);
                    }
                }
                for(int l=int(cells.size())-1;l>=0;l--) {
                    int j=cells[l];
                    wire(a(a(j)),mul&&k==int(rows.size())-1);
                    wire(b(a(j)),mul);
                    producer[j]=producer[fa[j]]=producer[a(j)]=producer[b(j)]=producer[a(b(j))]=num;
                    step.push_back(j);step.push_back(fa[j]);
                }
            }
        }
        if(ops.size()>5000){products.clear();return {};}
        vector<int> mark(ops.size());
        auto visit=[&](auto&& visit,int i)->void {
            if(mark[i])return;
            mark[i]=1;
            for(int x:deps[i])if(producer[x]>=0)visit(visit,producer[x]);
            order.insert(order.end(),ops[i].begin(),ops[i].end());
        };
        for(int i=0;i<(int)ops.size();i++)visit(visit,i);
        return order;
    }
    explicit Network(const Circuit& c,bool optimize=true) {
        f0=2+c.I;B=f0+c.F;
        int N=B+c.G;
        g.reserve(N);
        g.resize(B);
        // Low bits hold the signal numbers until the node has been visited.
        constexpr U done=1ULL<<63;
        constexpr int mask=(1<<19)-1;
        vector<U> links(N);
        links[0]=done;
        links[1]=done|1;
        for(int i=2;i<B;++i) links[i]=done|U(2*i);
        for(int i=0;i<c.G;++i)
            links[B+i]=c.in0[i]|(U(max(0,c.in1[i]))<<19)|
                (U(max(0,c.in2[i]))<<38)|(U(c.type[i])<<57);
        int original=B;
        read.init(c,links,B);
        g.resize(B);
        vector<int> stack(c.G);
        vector<int> plan;
        int insertAt=-1;
        if(optimize && c.G>=200000 && !read.width && count(c.type.begin(),c.type.end(),0)>c.G/3)plan=mul_order(c,original,links);
        else if(wr.prepare(c,read.width,original,f0,links)){
            plan.insert(plan.end(),wr.sel.begin(),wr.sel.end());
            plan.insert(plan.end(),wr.data.begin(),wr.data.end());
            insertAt=plan.size();
        }
        simple=plan.empty()&&c.G>1000;
        if(read.width||simple)cache.resize(1<<16);
        {
            plan.insert(plan.begin(),c.out.begin(),c.out.end());
            if(insertAt>=0)insertAt+=c.out.size();
            plan.insert(plan.end(),c.d.begin(),c.d.end());
        }
        for(int ix=0;ix<(plan.empty()?c.G:int(plan.size()));++ix){
            if(ix==insertAt){
                wr.insert(g,links,f0);
                cache.clear();
            }
            int i=plan.empty()?ix+original:plan[ix];
            if(i<0){products[-1-i].insert(g,links,-1-i);continue;}
            if(links[i]&done) continue;
            int p=0,u=i;
            for(;;) {
                U w=links[u];
                int a=w&mask,b=(w>>19)&mask,z=(w>>38)&mask;
                U x=links[a],y=links[b],s=links[z];
                if((x&y&s)&done) {
                    links[u]=done | U(add(int(x),int(y),int(s),int(w>>57)));
                    if(!p) break;
                    u=stack[--p];
                } else {
                    stack[p++]=u;
                    u=!(x&done)?a:!(y&done)?b:z;
                }
            }
        }
        for(int x:c.d) d.push_back(int(links[x]));
        for(int x:c.out) out.push_back(int(links[x]));
    }
};
struct Code {
    struct Variant {
        int k,len,address;
        U mask;
    };
    struct Grouping {
        vector<Variant> methods;
        vector<int> calls;
        int cur=0;
        void push(int k,int len,U mask) {
            if(__builtin_popcountll(mask)>9){
                int n=len/2;
                auto low=mask&((U(1)<<(5*n))-1);
                push(k,n,low);
                push(k+n,len-n,mask>>(5*n));
                return;
            }
            int best=-1,score=0;
            for(int j=0;j<(int)methods.size();j++){
                auto &v=methods[j];
                if(v.k!=k||v.len!=len)continue;
                if(!(mask&~v.mask)){best=j;break;}
                int join=__builtin_popcountll(mask|v.mask);
                if(join>9)continue;
                int p=10*__builtin_popcountll(v.mask&mask)+join;
                if(best==-1 || p>score)best=j,score=p;
            }
            if(best==-1){
                best=methods.size();
                methods.push_back({k,len,0,mask});
            }else methods[best].mask|=mask;
            calls.push_back(best);
        }
        void add(const Product&m,const vector<int>&last,const vector<int>&first,int chunk) {
            int w=m.w;
            int id=m.lo+w-1;
            for(int y=1;y<w;y++){
                id+=3;
                for(int k=1;k<w;){
                    int len=min(chunk,w-k);
                    U mask=0;
                    for(int j=0;j<len;j++)for(int z=0;z<5;z++){
                        int t=id+j*6+z;
                        if(first[t]>=0||last[t]>t)mask|=U(1)<<(5*j+z);
                    }
                    mask&=~(U(1)<<(5*len-1));
                    push(k,len,mask);
                    k+=len;id+=6*len;
                }
            }
        }
    };
    void compile(Grouping& group){
        emit(0xe9);auto at=q;word(0);
        for(auto &v:group.methods) {
            v.address=q-base;
            int carry=14,next=5;
            for(int j=0;j<v.len;++j){
                auto choose=[&](int z,int preferred){return (v.mask>>(5*j+z))&1?next++:preferred;};
                int pp=choose(0,0),g=choose(1,1),x=choose(2,2),p=choose(3,3),c=choose(4,14);
                rr(AND,pp,15,~(b0+v.k+j));
                load(2,~(b0+32+v.k+j));
                rr(AND,g,2,pp);
                rr(XOR,x,2,pp);
                rr(AND,p,x,carry);
                rr(XOR,4,x,carry);
                rr(0x7f,4,0,~(b0+31+v.k+j));
                rr(OR,c,p,g);
                carry=c;
            }
            emit(0xc3);
        }
        int delta=q-at-4;memcpy(at,&delta,4);
    }
    unsigned char* base=nullptr;
    unsigned char* q=nullptr;
    size_t len;
    int space=0;
    vector<int> slot,ds,os;
    static constexpr int K=14,tmp=14,ones=15;
    int b0;
    struct Mode {int base,index,scale,add;};
    Mode mode[256];
    int nm=0;
    bool compact=false;
    void init_modes(int window){
        compact=true;
        emit(0x41);emit(0x54);
        emit(0x49);emit(0x89);emit(0xf4);
        emit(0x49);emit(0x89);emit(0xd5);
        auto set=[&](int r,int val){
            if(r>=8)emit(0x41);
            emit(0xb8+(r&7));word(val);
        };
        auto lea=[&](int r,int group){
            emit(0x48|(r>=8?4:0));emit(0x8d);emit(0x87+8*(r&7));
            word((b0+8*group+4)*32);
        };
        int base[]={0,1,3,5};
        int ix[]={6,2,8,9,10,11,14,15};
        int off[]={4,12,20,28,36,44,52,60};
        bool used[256]={};
        for(int j=0;j<4;j++)lea(base[j],j);
        for(int i=0;i<8;i++)set(ix[i],off[i]*256);
        for(int i=-1;i<8;i++)for(int k=0;k<(i<0?1:4);k++)
            for(int j=0;j<4;j++){
                int g=j+(i<0?0:off[i]<<k);
                if(g>=256||used[g]||g*8+8>window)continue;
                used[g]=true;
                mode[nm++]={base[j],i<0?-1:ix[i],k,g};
            }
        for(int i=0;i<256&&8*i+8<=window;i++)if(!used[i])mode[nm++]={7,-2,0,i};
    }
    static constexpr int bases[11]={0,1,3,5,8,9,10,11,13,14,15};
    int f0,fend;
    vector<int> rank;
    explicit Code(const Network &n,int window) {
        len=((n.g.size()*64+2097151)&~size_t(2097151));
        base=(unsigned char*)mmap(nullptr,len,PROT_READ|PROT_WRITE,
                                  MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(base==MAP_FAILED) {base=nullptr;return;}
        madvise(base,len,MADV_HUGEPAGE);q=base;
        int N=n.g.size();
        vector<int> last(N);
        slot.resize(N);
        for(int i=0;i<n.B;++i) slot[i]=i;
        f0=n.f0;fend=f0+n.d.size();
        vector<int> first(N,-1),link(n.d.size(),-1);
        rank.resize(fend);
        for(int j=0;j<(int)n.d.size();j++){
            int x=n.d[j]>>1;
            last[x]=x;
            link[j]=first[x];first[x]=j;
        }
        int pos=0;
        for(int i=0;i<N;i++) for(int j=first[i];j>=0;j=link[j])
            rank[f0+j]=n.read.width?j:pos++;
        for(int x:n.out) last[x>>1]=N+K;

        int keep=76;
        vector<int> to(N);
        auto &wr=n.wr;
        int lo=wr.lo,hi=wr.hi;
        for(int i=N-1;i>=n.B;--i) {
            if(n.g[i].op>=10000) {
                auto &m=n.products[n.g[i].op-10000];
                for(int x:m.a)last[x>>1]=max(last[x>>1],m.lo);
                for(int x:m.b)last[x>>1]=max(last[x>>1],m.lo);
                i=m.lo;continue;
            }
            if(i==hi-1) {
                for(int j=0;j<4096;j++)last[n.f0+j]=max(last[n.f0+j],hi-1);
                for(int x:wr.sel)last[x>>1]=max(last[x>>1],lo);
                for(int x:wr.data)last[x>>1]=max(last[x>>1],lo);
                i=lo;continue;
            }
            if(!last[i])continue;
            Gate h=n.g[i];
            auto use=[&](int a){
                if(last[a]<i)last[a]=i;
                if(i-a<=keep && n.g[a].op<10000 && !to[a] && (a>=hi || i<lo))to[a]=i;
            };
            use(h.a);use(h.b);use(h.c);

        }
        vector<signed char> reg(N,-1);
        vector<int> death(N,-1);
        int free=(1<<K)-1;
        int used[K]={};
        for(int i=n.B;i<N;++i)if(last[i]){
            if(death[i]!=-1)free|=death[i];
            if(to[i] && !free){
                int r=0;
                for(int j=1;j<K;j++)if(to[used[j]]>to[used[r]])r=j;
                int old=used[r];
                if(to[old]>to[i]) {
                    death[to[old]]&=~(1<<r);
                    to[old]=i;
                    free|=1<<r;
                }
            }
            if(to[i] && free) {
                int r=__builtin_ctz(free);
                used[r]=i;reg[i]=r; free^=1<<r;
                if(death[to[i]]==-1)death[to[i]]=0;
                death[to[i]]|=1<<r;
            }else { to[i]=i;reg[i]=K; }
        }
        b0=n.B;
        space=n.B+window;
        auto ptr=[&](int x,int i){
            return i<=to[x] && x>=n.B ? int(reg[x]):~slot[x];
        };
        emit(0x53);emit(0x55);emit(0x41);emit(0x55);emit(0x41);emit(0x56);emit(0x41);emit(0x57);
        if(n.products.empty()&&!n.read.width)init_modes(window);
        else         for(int j=0;j<11;j++){
            int r=bases[j];
            emit(0x48|(r>=8?4:0));emit(0x8d);emit(0x87+8*(r&7));
            int off=(n.B+8*j+4)*32; memcpy(q,&off,4);q+=4;
        }
        rr(0x76,ones,ones,ones);
        auto store_next=[&](int i,int r){
            for(int j=first[i];j!=-1;j=link[j]) {
                int src=r;
                if(n.d[j]&1) {
                    src=tmp;
                    rr(XOR,src,ones,r);

                }
                rr(0x7f,src,0,~(1000000+rank[f0+j]));
                if((n.d[j]&1)&&r==tmp&&link[j]!=-1)rr(XOR,tmp,ones,tmp);
            }
        };
        for(int i=0;i<n.B;i++)if(first[i]!=-1) {
            load(0,~i);store_next(i,0);
        }

        vector<int> expire(N,-1),pool;
        pool.reserve(window);
        for(int i=window-1;i>=(n.products.empty()?0:64);--i)pool.push_back(i+n.B);
        vector<int> prev(N,-1),unused;
        unused.reserve(N/4);
        for(int i=2;i<n.B;i++)if(last[i]<N){
            if(last[i]) { prev[i]=expire[last[i]]; expire[last[i]]=i; }
            else unused.push_back(i);
        }
        vector<unsigned char*> steps;
        int startSel=0;
        Grouping groups[33];
        bool built=false;
        for(int i=n.B;i<N;i++) {
            if(n.g[i].op>=10000) {
                auto &m=n.products[n.g[i].op-10000];
                int w=m.w;
                if(!built){
                    int chunk=w==8?4:5;
                    for(int j=i;j<N;j++)if(n.g[j].op>=10000) {
                        auto &p=n.products[n.g[j].op-10000];
                        groups[p.w].add(p,last,first,chunk);
                        j=p.hi-1;
                    }
                    for(auto &u:groups)if(!u.calls.empty())compile(u);
                    built=true;
                }
                auto &group=groups[w];
                int A=b0,S=b0+32;
                vector<int> fix;
                auto needed=[&](int id){return last[id]>id||first[id]>=0;};
                auto save=[&](int id,int r) {
                    if(last[id]>id) {
                        int x;
                        if(unused.empty())x=space++;
                        else x=unused.back(),unused.pop_back();
                        if(last[id]<N){prev[id]=expire[last[id]];expire[last[id]]=id;}
                        slot[id]=x;
                        rr(0x7f,r,0,~x);
                    }
                    for(int j=first[id];j!=-1;j=link[j]){
                        int off=1000000+rank[f0+j];
                        rr(0x7f,r,0,~off);
                        if(n.d[j]&1)fix.push_back(off);
                    }
                };
                auto get=[&](int x,int reg){
                    load(reg,~slot[x>>1]);
                    if(x&1)rr(XOR,reg,reg,~1);
                };
                int id=i;
                get(m.b[0],15);
                for(int x=0;x<w;x++) {
                    get(m.a[x],0);
                    rr(0x7f,0,0,~(A+x));
                    if(x) {
                        rr(AND,1,0,15);
                        rr(0x7f,1,0,~(S+x-1));
                        save(id++,1);
                    }
                }
                rr(XOR,0,0,0);
                rr(0x7f,0,0,~(S+w-1));
                for(int y=1;y<w;y++){
                    get(m.b[y],15);
                    rr(AND,0,15,~A);
                    rr(AND,14,0,~S);
                    save(id++,0);save(id++,14);
                    if(needed(id)){rr(XOR,1,0,~S);save(id,1);}
                    id++;
                    for(int k=1;k<w;){
                        auto v=group.methods[group.calls[group.cur++]];
                        emit(0xe8);word(v.address-int(q-base)-4);
                        int next=5;
                        for(int j=0;j<v.len;j++){
                            for(int z=0;z<5;z++){
                                int reg=(v.mask>>(5*j+z))&1?next++:14;
                                save(id+6*j+z,reg);
                            }
                            int x=id+6*j+5;
                            if(needed(x)){load(0,~(S+k+j-1));save(x,0);}
                        }
                        id+=6*v.len;
                        k+=v.len;
                    }
                    rr(0x7f,14,0,~(S+w-1));
                }
                rr(0x76,ones,ones,ones);
                for(int x:fix) {
                    rr(XOR,0,ones,~x);rr(0x7f,0,0,~x);
                }
                for(int k=expire[i];k>=0;k=prev[k]){
                    if(unsigned(slot[k]-b0)<unsigned(window))pool.push_back(slot[k]);
                    else unused.push_back(slot[k]);
                }
                i=m.hi-1;
                continue;
            }
            int r=reg[i];
            if(i==lo){
                startSel=space;
                auto gather=[&](int x){
                    if(x&1)rr(XOR,0,ones,~slot[x>>1]);else load(0,~slot[x>>1]);
                    rr(0x7f,0,0,~space);
                    space++;
                };
                for(int x:wr.sel)gather(x);
                for(int x:wr.data)gather(x);
                int rowtmp=space;space+=wr.p*wr.cols;
                emit(0x48);emit(0x8d);emit(0x87);word(32*(startSel+4));
                emit(0x48);emit(0x89);emit(0xf1);
                emit(0xe9);auto at=q;word(0);
                steps.push_back(q);
                for(int k=0;k<wr.p;k+=8){
                    for(int t=0;t<8;t++){
                        emit(0xc5);emit(0x7d);emit(0x6f);
                        if(!k){emit(0x40+(t<<3));emit(32*(t-4));}
                        else{emit(0x80+(t<<3));word(32*(k+t-4));}
                    }
                    for(int j=0;j<wr.cols;j+=4){
                        for(int t=0;t<4;t++) {
                            if(!k){
                                emit(0xc5);emit(0xfd);emit(0x6f);emit(0x81+((t+4)<<3));word((j+t)*32);
                            }else load(4+t,~(rowtmp+(k-1)*wr.cols+j+t));
                        }
                        for(int m=0;m<8;m++){
                            for(int t=0;t<4;t++){
                                int off=startSel+wr.sel.size()+(j+t)*wr.p+k+m;
                                rr(XOR,t,t+4,~off);
                                rr(AND,t,8+m,t);
                                rr(XOR,4+t,4+t,t);
                                rr(0x7f,4+t,0,~(rowtmp+(k+m)*wr.cols+j+t));
                            }
                        }
                    }
                }
                emit(0x48);emit(0x81);emit(0xc1);word(wr.cols*32);
                emit(0x48);emit(0x05);word(wr.p*32);
                emit(0xc3);
                int delta=q-at-4;memcpy(at,&delta,4);
            }
            if(i>=lo && i<hi){
                int u=i-lo;
                if(u%(wr.p*wr.cols)==0){
                    emit(0xe8);word(int(steps.front()-q)-4);
                }
                r=0;
                if(first[i]!=-1||last[i]>i)load(r,~(startSel+int(wr.sel.size()+wr.data.size())+(u%wr.p)*wr.cols+(u/wr.p%wr.cols)));
                if(i==hi-1){
                    emit(0x48);emit(0x8d);emit(0x87);word(32*(b0+4));
                    emit(0x48);emit(0x8d);emit(0x8f);word(32*(b0+12));
                    rr(0x76,ones,ones,ones);
                    for(int k=startSel;k<startSel+int(wr.sel.size()+2*wr.data.size());++k)unused.push_back(k);
                }else if(first[i]!=-1) {
                    for(int k=first[i];k!=-1;k=link[k])if(n.d[k]&1){rr(0x76,ones,ones,ones);break;}
                }
            } else {
            if(!last[i])continue;
            Gate h=n.g[i];
            int a=ptr(h.a,i),b=ptr(h.b,i);
            if(h.op>=AND) {
                if((a<0 || (b>=8 && a<8)) && b>=0 && h.op!=ANDN) swap(a,b);
                if(a<0) {load(tmp,a);a=tmp;}
                rr(h.op,r,a,b);
            }else{
                int z=ptr(h.c,i);
                if(b<0){
                    int use=(r!=a && r!=tmp && r!=z)?r:tmp;
                    load(use,b);b=use;
                }
                rr(XOR,tmp,b,z);
                rr(h.op?ANDN:AND,tmp,tmp,a);
                rr(XOR,r,tmp,b==tmp?ptr(h.b,i):b);
            }
            }
            for(int k=expire[i];k>=0;k=prev[k]){
                if(unsigned(slot[k]-b0)<unsigned(window))pool.push_back(slot[k]);
                else unused.push_back(slot[k]);
            }
            if(last[i]>to[i]) {
                int x;
                if((i<lo||i>=hi) && last[i]<=i+window && last[i]<N && !pool.empty()){
                    x=pool.back();pool.pop_back();
                    prev[i]=expire[last[i]]; expire[last[i]]=i;

                }else {
                    if(unused.empty())x=space++;
                    else x=unused.back(),unused.pop_back();
                    if(last[i]<N) {prev[i]=expire[last[i]];expire[last[i]]=i;}

                }
                slot[i]=x;
                rr(0x7f,r,0,~x);
            }
            if(first[i]!=-1)store_next(i,r);
        }
        if(compact){emit(0x41);emit(0x5c);}
        emit(0x41);emit(0x5f);emit(0x41);emit(0x5e);emit(0x41);emit(0x5d);emit(0x5d);emit(0x5b);
        for(int x:n.d) ds.push_back(2*slot[x>>1]+(x&1));
        for(int x:n.out) os.push_back(2*slot[x>>1]+(x&1));
        emit(0xc5);emit(0xf8);emit(0x77);emit(0xc3);
        if(mprotect(base,len,PROT_READ|PROT_EXEC)) {munmap(base,len);base=nullptr;}
    }
    ~Code(){if(base)munmap(base,len);}
    void emit(int x) {*q++=x;}
    void word(int a) {memcpy(q,&a,4);q+=4;}
    void load(int r,int addr) {rr(0x6f,r,0,addr);}
    // AVX2 reg,reg,reg or reg,reg,[rdi+disp32].
    void rr(int op,int r,int a,int b) {
        if(compact && b<0) {
            int loc=~b,idx=loc-b0;
            if(unsigned(idx)<unsigned(8*nm)){
                auto t=mode[idx>>3];
                int disp=((idx&7)-4)*32;
                if(t.index!=-2){
                    if(t.index<8){emit(0xc5); emit(0xfd^((r&8)<<4)^(a<<3));}
                    else {emit(0xc4); emit(((r&8)?0:128)|0x21); emit(0x7d^(a<<3));}
                    emit(op);
                    int dr=(disp||t.base==5)?0x40:0;
                    emit(dr+8*(r&7)+(t.index<0?t.base:4));
                    if(t.index>=0)emit(t.scale*64+(t.index&7)*8+t.base);
                    if(dr)emit(disp);
                    return;
                }else b=~(b0+8*t.add+(idx&7));
            }else if((loc>=f0&&loc<fend)||loc>=1000000) {
                emit(0xc4);emit(((r&8)?0:128)|0x41);emit(0x7d^(a<<3));
                emit(op);
                emit(0x84+8*(r&7)+(loc>=1000000));
                if(loc<1000000)emit(0x24);
                word(32*(loc>=1000000?loc-1000000:rank[loc]));
                return;
            }
        }
        if(!compact && b<0 && unsigned((~b)-b0)<88){
            int idx=(~b)-b0;
            int br=bases[idx>>3];
            if(br<8) { emit(0xc5); emit(0xfd^((r&8)<<4)^(a<<3)); }
            else {emit(0xc4);emit(((r&8)?0:128)|0x41);emit(0x7d^(a<<3));}
            emit(op);
            emit(0x40+8*(r&7)+(br&7));
            emit(32*((idx&7)-4));
            return;
        }
        if(b>=8) {
            emit(0xc4);emit(((r&8)?0:128)|0x41);emit(0x7d^(a<<3));
        } else {
            emit(0xc5);emit(0xfd^((r&8)<<4)^(a<<3));
        }
        emit(op);
        if(b>=0) emit(0xc0+((r&7)<<3)+b%8);
        else{
            int base=7,x=~b;
            if(x>=1000000){base=2;x-=1000000;}
            else if(x>=f0&&x<fend){base=6;x=rank[x];}
            emit(0x80+base+((r&7)<<3));
            int off=x*32;
            memcpy(q,&off,4);q+=4;
        }
    }
    void run(V* v,V *cur,V *nxt)const {
        reinterpret_cast<void(*)(V*,V*,V*)>(base)(v,cur,nxt);
    }
};
inline V readval(const V *v,int id) {
    return v[id>>1]^_mm256_set1_epi32(-(id&1));
}
void plain(const Network &n,V* v) {
    for(int i=n.B;i<(int)n.g.size();++i) {
        Gate h=n.g[i];
        V a=v[h.a],b=v[h.b];
        switch(h.op) {
            case AND:v[i]=a&b;break;
            case OR:v[i]=a|b;break;
            case XOR:v[i]=a^b;break;
            case ANDN:v[i]=~a&b;break;
            case MUX:v[i]=b^((v[h.c]^b)&a);break;
            case MUXN:v[i]=b^(~(v[h.c]^b)&a);break;
            default:v[i]=b^(((h.op&1)?~a:a)&(b^((h.op&2)?~v[h.c]:v[h.c])));
        }
    }
}

vector<U> run(const Circuit &c,const Network &n,const Code* code,int threads) {
    vector<U> result(c.M);
    const vector<int>& ds=code?code->ds:n.d;
    const vector<int>& os=code?code->os:n.out;
    vector<U> keys(c.T*c.O);
    for(int j=0;j<c.T*c.O;j++)keys[j]=mix(j);
    #pragma omp parallel num_threads(threads)
    {
        int sz=code?(code->space+c.I+2):int(n.g.size());
        int id=omp_get_thread_num();
        int shift=(id*4099)%16384;
        size_t bytes=((sz+c.F+shift*2+65535)&~65535)*32;
        V *mem=(V*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        madvise(mem,bytes,MADV_HUGEPAGE);
        V *v=mem+shift*2;
        const int f0=c.I+2;
        #pragma omp for schedule(dynamic,1)
        for(int start=0;start<c.M;start+=256) {
        memset(v,0,(f0+c.F)*32);
        V *cur=v+f0,*nxt=v+sz;
        alignas(32) U state[256],m[4][64];
        alignas(32) V h[64]={};
        for(int i=0;i<256;++i) state[i]=mix(c.seed^U(start+i));
        for(int t=0;t<c.T;++t) {
            for(int l=0;l<4;l++) {
                for(int j=0;j<64;j++){
                    U &s=state[l*64+j];
                    m[l][j]=mix(s);
                    s+=delta;
                }
                transpose(m[l]);
            }
            for(int j=0;j<c.I;++j)
                v[2+j]=_mm256_set_epi64x(m[3][j],m[2][j],m[1][j],m[0][j]);
            v[1]=_mm256_set1_epi32(-1);
            if(n.read.width){
                if(cur!=v+f0)memcpy(cur-f0,v,32*f0);
                n.read.calc(v,f0,cur);
            }
            if(code) code->run(v,cur,nxt); else plain(n,v);
            for(int j=0;j<c.O;++j) {
                int source=os[j]>>1;
                V x=(code&&source>=f0&&source<f0+c.F)?
                    (cur[code->rank[source]]^_mm256_set1_epi32(-(os[j]&1))):readval(v,os[j]);
                for(U k=keys[t*c.O+j];k;k&=k-1)
                    h[__builtin_ctzll(k)]^=x;
            }
            if(code)swap(cur,nxt);
            else {
                for(int j=0;j<c.F;++j)v[sz+j]=readval(v,ds[j]);
                memcpy(v+f0,v+sz,32*c.F);
            }
        }
        for(int j=0;j<64;++j) {
            U x[4];memcpy(x,h+j,32);
            for(int l=0;l<4;++l) m[l][j]=x[l];
        }
        for(int l=0;l<4;l++) {
            transpose(m[l]);
            for(int i=0;i<64 && start+64*l+i<c.M;++i)
                result[start+64*l+i]=m[l][i];
        }
        }
        munmap(mem,bytes);
    }
    return result;
}
}

std::vector<uint64_t> simulate(const Circuit& c) {
    Network n(c);
    if(c.G<1024) return run(c,n,nullptr,1);
    Code code(n,n.read.width?4608:1024);
    if(!code.base&&!n.products.empty())return run(c,Network(c,false),nullptr,8);
    auto r=run(c,n,code.base?&code:nullptr,4);
    return r;
}
