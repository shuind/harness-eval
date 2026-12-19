#include <memory>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
using namespace std;

struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};
namespace {
using U=uint64_t;
constexpr U inc=0x9E3779B97F4A7C15ULL;
inline U hash64(U z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Signed literals: an edge can include an inversion.
struct Gate { int t,a,b,c; };
struct Net {
    int PI,base; bool local=false;
    vector<Gate> g;
    vector<int> d, out;
    inline int add(int t,int a,int b,int c=0) {
        int n=g.size();g.push_back({t,a,b,c});return n*2;
    }
    int land(int x,int y){
        if (x<2) return x?y:0;
        if (y<2) return y?x:0;
        if ((x>>1)==(y>>1)) return x==y?x:0;
        if(local&&(y>>1)>(x>>1))swap(x,y);
        if(local&&x/2>=base){
            auto z=g[x/2];
            if(z.t==0){
                if(z.a==y||z.b==y){
                    if(!(x&1))return x;
                    int a=z.a^z.b^y^1;
                    return add(0,y,a);
                }
                if(z.a==(y^1)||z.b==(y^1))return (x&1)?y:0;
            }else if(z.t==2){
                if(z.a/2==y/2||z.b/2==y/2){
                    int a=z.a^z.b^y^1^(x&1);
                    return add(0,y,a);
                }
            }
        }
        return add(0,x,y);
    }
    int lxor(int x,int y){
        if(x<2)return y^x;
        if(y<2)return x^y;
        if((x>>1)==(y>>1))return x^y;
        if(local&&(y>>1)>(x>>1))swap(x,y);
        if(local&&x/2>=base){
            auto z=g[x/2];
            if(z.t==2&&(z.a/2==y/2||z.b/2==y/2))return z.a^z.b^y^(x&1);
            if(z.t==0&&(z.a/2==y/2||z.b/2==y/2)){
                int b=(z.a/2==y/2?z.a:z.b);
                return add(0,b,z.a^z.b^b^1)^(b^y)^(x&1);
            }
        }
        return add(2,x&-2,y&-2)^((x^y)&1);
    }
    int mux(int s,int x,int y){
        if(s<2)return s?y:x;
        if(x==y)return x;
        if(x==(y^1))return lxor(s,x);
        if(x==0||x==s)return land(s,y);
        if(y==0||y==(s^1))return land(s^1,x);
        if(x==1||x==(s^1))return land(s,y^1)^1;
        if(y==1||y==s)return land(s^1,x^1)^1;
        return add(7,s,x,y);
    }
    Net(const Circuit& c) {
        PI=c.I+2;base=c.F+PI;int n=base+c.G;
        local=count(c.type.begin(),c.type.end(),5)>60000;
        g.reserve(n);g.resize(base);
        // Pack randomly indexed links and the visit result into one cache access.
        struct Record { int a,b,z,id; };
        unique_ptr<Record[]> info(new Record[n]);
        for(int i=0;i<base;i++)info[i]={0,0,0,i<2?i:i*2};
        // Low two bits encode input complement and output complement;
        // normalize AND, NAND, OR and NOR before the walk.
        static constexpr int enc[]={0,3,4,2,1,6,8,9};
        for(int i=0;i<c.G;i++)info[base+i]={c.in0[i],max(0,c.in1[i]),max(0,c.in2[i]),enc[c.type[i]]-16};
        vector<int> stk;stk.reserve(n);
        auto visit=[&](int k){
            stk.push_back(k);
            while(!stk.empty()){
                int x=stk.back();stk.pop_back();
                auto [a,b,z,id]=info[x];
                if(id>=0)continue;
                int v;
                int aa=info[a].id,bb=info[b].id,zz=info[z].id;
                if((aa|bb|zz)<0){
                    stk.push_back(x);
                    if(zz<0)stk.push_back(z);
                    if(bb<0)stk.push_back(b);
                    if(aa<0)stk.push_back(a);
                    continue;
                }
                if(id<-12){int f=id&1;v=land(aa^f,bb^f)^((id&2)>>1);}
                else if(id<-8)v=lxor(aa,bb)^((id&2)>>1);
                else v=id==-8 ? aa^1:mux(aa,bb,zz);
                info[x].id=v;
            }
            return info[k].id;
        };
        for(int x:c.d)d.push_back(visit(x));
        for(int x:c.out)out.push_back(visit(x));
    }
    vector<int> refs() const {
        vector<int> r(g.size());
        for(int x:d)r[x/2]++;
        for(int x:out)r[x/2]++;
        for(int i=int(g.size())-1;i>=base;--i) if(r[i]){
            auto [t,a,b,s]=g[i];r[a/2]++;r[b/2]++;if(t==7)r[s/2]++;
        }
        return r;
    }
};

vector<U> simple(const Circuit& c,const Net& n){
    vector<U> ans(c.M);
    #pragma omp parallel for if(c.M>=128) schedule(static)
    for(int start=0;start<c.M;start+=64){
        int cnt=min(64,c.M-start);
        vector<U> f(n.g.size()),next(c.F); U st[64];
        for(int i=0;i<cnt;i++)st[i]=hash64((c.seed^(start+i))+inc);
        auto val=[&](int x){return f[x/2]^-U(x&1);};
        for(int step=0;step<c.T;++step){
            for(int j=0;j<c.I;j++)f[j+2]=0;
            for(int i=0;i<cnt;i++){
                U r=hash64(st[i]+=inc);
                for(int j=0;j<c.I;j++)f[j+2]|=((r>>j)&1)<<i;
            }
            for(int j=n.base;j<(int)n.g.size();j++){
                auto [t,x,y,z]=n.g[j];U a=val(x), b=val(y);
                f[j]=t==0?a&b:t==2?a^b:b^(a&(b^val(z)));
            }
            for(int j=0;j<c.O;j++){
                U r=val(n.out[j]),h=hash64(U(step)*c.O+j+inc);
                for(int i=0;i<cnt;i++)ans[start+i]^=h&-((r>>i)&1);
            }
            for(int i=0;i<c.F;i++)next[i]=val(n.d[i]);
            copy(next.begin(),next.end(),f.begin()+n.PI);
        }
    }
    return ans;
}
}

namespace {
void mergeDecode(Net& n){
    if(n.d.size()<4096)return;
    for(int i=0;i<64;i++)if(n.g[n.d[i]/2].t!=7)return;
    int N=n.g.size();
    vector<int> map(N),table(1<<16);
    for(int i=0;i<n.base;i++)map[i]=2*i;
    auto apply=[&](int x){return map[x/2]^(x&1);};

    for(int i=n.base;i<N;i++){
        auto &g=n.g[i];
        int a=g.a=apply(g.a),b=g.b=apply(g.b);g.c=apply(g.c);map[i]=i*2;
        if(g.t!=0 || (a/2>=n.base&&b/2>=n.base))continue;
        unsigned k=(unsigned(min(a,b))*2166136261u+unsigned(max(a,b))*12493261u)>>16;
        int &j=table[k];auto p=n.g[j];
        if(j&&((p.a==a&&p.b==b)||(p.a==b&&p.b==a))){map[i]=j*2;}
        else j=i;
    }
    for(auto &x:n.d)x=apply(x);
    for(auto &x:n.out)x=apply(x);
}
}
namespace {
// Identify xor / generate / propagate / sum / carry patterns. Contracting a
// group is only a scheduling hint; the actual gates are copied unchanged.
bool adderOrder(Net& n){
    int N=n.g.size(),B=n.base;
    int ops=0;for(int i=B;i<N;i++)ops+=n.g[i].t==0;
    if(ops<280000)return false;
    vector<int> which(N),sum(N);auto ref=n.refs();
    struct Group { int v[6]; };
    vector<Group> cells(1); cells.reserve(80000);
    for(int i=B;i<N;i++)if(n.g[i].t==2)sum[n.g[i].a/2]=i;
    for(int i=B;i<N;i++){
        auto [op,x,y,z]=n.g[i];if(op!=0 || !(x&1) || !(y&1))continue;
        x/=2;y/=2;
        if(x<B||y<B||n.g[x].t!=0||n.g[y].t!=0)continue;
        int uv=n.g[y].a/2,ci=n.g[y].b/2;
        if(n.g[uv].t!=2 || n.g[uv].a/2!=n.g[x].a/2 || n.g[uv].b/2!=n.g[x].b/2)continue;
        int ss=sum[uv];if(!ss || n.g[ss].b/2!=ci)continue;
        int pp=n.g[uv].b/2;
        if(pp<B || n.g[pp].t!=0 || which[pp] || ref[pp]!=2)pp=0;
        if(which[uv]||which[x]||which[y]||which[i]||which[ss])continue;
        Group g={pp,uv,x,ss,y,i};
        int id=cells.size();cells.push_back(g);
        for(int u:g.v)if(u)which[u]=id;
    }
    if(cells.size()<20000)return false;
    vector<int> map(N),stk;
    for(int i=0;i<B;i++)map[i]=i;
    vector<Gate> out(B);out.reserve(N);stk.reserve(N);
    auto push=[&](int i){if(i>=B&&map[i]<=0)stk.push_back(i);};
    auto lit=[&](int i){return 2*map[i/2]+(i&1);};
    auto append=[&](int i){auto [t,x,y,z]=n.g[i];map[i]=out.size();out.push_back({t,lit(x),lit(y),lit(z)});};
    for(int k=B;k<N;k++){
        if(which[k] && cells[which[k]].v[5]!=k)continue;
        push(k);
        while(!stk.empty()){
            int sk=stk.back();stk.pop_back();int i=abs(sk);
            if(map[i]>0)continue;
            int id=which[i];
            if(sk<0){
                if(!id)append(i);else for(int q:cells[id].v)if(q)append(q);
                continue;
            }
            if(map[i]<0)return false;
            stk.push_back(-i);map[i]=-1;
            if(id){
                auto &g=cells[id];
                int cin=n.g[g.v[4]].b/2;
                push(cin);
                int u=g.v[1];
                if(g.v[0]){push(n.g[g.v[0]].b/2);push(n.g[g.v[0]].a/2);}
                else push(n.g[u].b/2);
                push(n.g[u].a/2);
                for(int q:g.v)if(q)map[q]=-1;
            }else{
                auto g=n.g[i];push(g.c/2);push(g.b/2);push(g.a/2);
            }
        }
    }
    if(out.size()!=n.g.size())return false;
    for(int &x:n.d)x=lit(x);
    for(int &x:n.out)x=lit(x);
    n.g.swap(out);
    return true;
}
}
#include <sys/mman.h>
#include <memory>
namespace {
using V=__m256i;
struct alignas(32) Word { V v; };
struct Code {
    using Fn=void(*)(V*,V*,V*);
    unsigned char *data,*p;

    size_t bytes;
    int space=0,pi=0;
    vector<int> outputs;
    static constexpr int oldff=2000000, newff=4000000;
    static constexpr int tiny=288;
    struct TreeBlock { int idx[8]; int off,end; };
    vector<TreeBlock> forest;
    vector<int> selectors;

    vector<unsigned char> taps;
    int ncol=0, height=0, tapbase=0;
    template<int H>
    static __attribute__((always_inline)) inline V reduce(V* __restrict src,V* __restrict tmp,const V* __restrict sel){
        if constexpr(H==0)return src[0];
        else {
            V a=reduce<H-1>(src,tmp,sel);
            V b=reduce<H-1>(src+(1<<(H-1)),tmp+((1<<(H-1))-1),sel);
            V v=a^((a^b)&sel[H-1]);
            tmp[(1<<H)-2]=v;
            return v;
        }
    }
    template<int H>
    void readBank(V* __restrict buf,V* __restrict ff,V* __restrict src) const {
        constexpr int size=1<<H;
        for(int x=0;x<ncol;x++)for(int k=0;k<size;k++)src[x*size+k]=ff[x+k*ncol];
        alignas(64) V scratch[size];
        alignas(64) V selbuf[512];
        for(int j=0;j<(int)selectors.size();j++){
            int i=selectors[j];selbuf[j]=i<0?ff[~i]:buf[i];
        }
        const unsigned char* q=taps.data();
        V *dst=buf+tapbase;
        for(auto &r:forest){
            alignas(32) V sel[H];
            for(int j=0;j<H;j++){
                int i=r.idx[j];sel[j]=selbuf[i];
            }
            reduce<H>(src+r.off,scratch,sel);
            const unsigned char* end=taps.data()+r.end;
            while(q!=end)*dst++=scratch[*q++];
        }
    }
    int ports=0, maskbase=0, wdbase=0, intermediate=0;
    unsigned char *second=nullptr;
    vector<uint16_t> indices;
    vector<int> offsets;
    template<int W,int P>
    void writePort(V* __restrict buf,V* __restrict cur,V* __restrict nxt)const{
        V *dst=buf+intermediate;
        const V *d=buf+wdbase;
        alignas(64) V work[P*W];
        int at=0;
        for(int row=0;row<4096/W;row++){
            const V *m=buf+maskbase+row*P;
            for(int j=0;j<W;j+=4){
                V a=cur[row*W+j],b=cur[row*W+j+1],c=cur[row*W+j+2],z=cur[row*W+j+3];
                #pragma GCC unroll 8
                for(int k=0;k<P;k++){
                    int x=k*W+j;
                    a^=(a^d[x])&m[k];b^=(b^d[x+1])&m[k];c^=(c^d[x+2])&m[k];z^=(z^d[x+3])&m[k];
                    if(k<P-1){work[x]=a;work[x+1]=b;work[x+2]=c;work[x+3]=z;}
                }
                nxt[row*W+j]=a;nxt[row*W+j+1]=b;nxt[row*W+j+2]=c;nxt[row*W+j+3]=z;
            }
            while(at<offsets[row])*dst++=work[indices[at++]];
        }
    }
    void writes(V* buf,V* cur,V* next)const{
        if(ncol==64)writePort<64,8>(buf,cur,next);
        if(ncol==32)writePort<32,16>(buf,cur,next);
        if(ncol==16)writePort<16,24>(buf,cur,next);
        ((Fn)second)(buf,cur,next);
    }
    void bank(V* buf,V* ff,V* src)const{
        switch(height){
            case 6:readBank<6>(buf,ff,src);break;
            case 7:readBank<7>(buf,ff,src);break;
            case 8:readBank<8>(buf,ff,src);break;
        }
    }
    static constexpr int baseRegs[12]={7,0,1,3,5,8,9,10,11,13,14,15};
    void init(){
        b(0x53);b(0x55);for(int r=4;r<8;r++){b(0x41);b(0x50+r);}
        b(0x48);b(0x81);b(0xc7);w(128);
        for(int i=1;i<12;i++){
            int r=baseRegs[i];
            b(r<8?0x48:0x4c);b(0x8d);b(0x87+(r%8)*8);w(i*256);
        }
        // r12: scaled index for slots beyond the immediately addressable area.
        b(0x41);b(0xbc);w(96*32);

    }
    Code(size_t n):bytes(n*64+4096){
        data=p=(unsigned char*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    }
    ~Code(){if(data!=MAP_FAILED)munmap(data,bytes);}
    void b(int x){*p++=x;}
    void w(int x){memcpy(p,&x,4);p+=4;}
    enum {XOR=0xef,AND=0xdb,ANDN=0xdf,OR=0xeb,LD=0x6f,ST=0x7f};
    inline void op(int opcode,int dst,int a,int rhs){
        int flags=((dst&8)<<4)|(a<<3);
        int r=rhs, off=0, mod=0xc0,sib=-1;
        if(rhs<0){
            int m=~rhs;off=m*32-128;mod=128;r=7;
            if(m<tiny){
                int i=m>>3;
                if(i>=12){int g=i/12;r=baseRegs[i%12];sib=(g-1)*64+32+(r&7);}
                else r=baseRegs[i];
                off=(m%8-4)*32;mod=(off==0&&(r&7)!=5)?0:64;
            } else if(m>=oldff){
                if(m>=newff){r=2;off=(m-newff)*32;}
                else {r=6;off=(m-oldff)*32;}
            }
        }
        if(r<8&&sib<0){b(0xc5);b(0xfd^flags);}
        else { b(0xc4);b(0xe1^(flags&128)^((r&8)<<2)^(sib<0?0:64));b(0x7d^(flags&120)); }
        b(opcode);b(mod+((dst&7)<<3)+(sib<0?r&7:4));
        if(sib>=0)b(sib);
        if(mod==128)w(off);else if(mod==64)b(off);
    }
    void finish(){for(int r=7;r>=4;r--){b(0x41);b(0x58+r);}b(0x5d);b(0x5b);b(0xc5);b(0xf8);b(0x77);b(0xc3);}
};
struct Builder {
    static constexpr int inf=0x3fffffff;
    struct Slot {int first=inf, mem=-1, reg=-1, inv=0, home=-1, last=0, sense=-1;};
    struct Next {int a,b,c;};
    Code &e;
    vector<Slot> pos;
    vector<Next> links;
    vector<int> free_list, mid_list;
    int regs[16]={};
    alignas(32) int expiry[16];
    int base;
    static constexpr int delay=80000;
    vector<int> swaps;
    int N;
    int midStart;
    // Find complete equal-stride read trees. The kernel for a subtree depends
    // only on its stride and which intermediate levels have external fan-out.
    bool reads(const Net& n){
        int mux=0;
        for(int i=base;i<N;i++)mux+=n.g[i].t==7;
        if(mux<80000)return false;
        struct Tree {int start=0, stride=0, height=0, parent=0;};
        vector<Tree> tree(N);
        for(int i=n.PI;i<base;i++)tree[i].start=i;
        for(int i=base;i<N;i++){
            auto [t,s,x,y]=n.g[i];
            if(t!=7 || ((s|x|y)&1) || s/2>=base || s<4)continue;
            auto &a=tree[x/2],&b=tree[y/2];
            if(!a.start || b.start<=a.start || a.height!=b.height || a.height>=8)continue;
            int d=b.start-a.start;
            if(a.height && (a.stride!=b.stride || d!=(a.stride<<a.height)))continue;
            bool ok=true;
            for(int u=x/2,v=y/2;u>=base;u=n.g[u].b/2,v=n.g[v].b/2)
                if(n.g[u].a!=n.g[v].a){ok=false;break;}
            if(!ok)continue;
            tree[i]={a.start,a.height?a.stride:d,a.height+1,0};
            a.parent++;b.parent++;
        }
        vector<int> roots;
        for(int i=base;i<N;i++)if(tree[i].height>=4 && !tree[i].parent)roots.push_back(i);
        if(roots.empty())return false;
        vector<int> refs(N);
        for(int x:n.out)refs[x/2]++;
        for(int x:n.d)refs[x/2]++;
        for(int i=base;i<N;i++){auto g=n.g[i];refs[g.a/2]++;refs[g.b/2]++;refs[g.c/2]++;}
        // Only contract disjoint trees (any other DAG is left to the regular path).
        for(int i=base;i<N;i++)if(tree[i].parent>1)return false;
        for(int i=0;i<base-n.PI;i++)pos[n.PI+i].mem=Code::oldff+i;
        auto d=tree[roots[0]];
        if(d.height<6 || d.height>8 || (d.stride<<d.height)>base-n.PI)return false;
        for(int i:roots)if(tree[i].height!=d.height || tree[i].stride!=d.stride || tree[i].start>=n.PI+d.stride)return false;
        vector<int> select(base,-1);
        // Build a dense table for selectors before committing any changes.
        for(int i:roots)for(int j=i;j>=base;j=n.g[j].b/2){
            int k=n.g[j].a/2;
            if(select[k]<0){select[k]=e.selectors.size();e.selectors.push_back(k<n.PI?pos[k].mem:~(k-n.PI));}
        }
        if(e.selectors.size()>512)return false;
        sort(roots.begin(),roots.end(),[&](int i,int j){return make_pair(tree[i].start,n.g[i].a)<make_pair(tree[j].start,n.g[j].a);});
        e.ncol=d.stride;e.height=d.height;e.tapbase=e.space;
        e.forest.reserve(roots.size());e.taps.reserve(32000);
        for(int i:roots){
            Code::TreeBlock t={};
            t.off=(tree[i].start-n.PI)<<d.height;
            for(int j=i;j>=base;j=n.g[j].b/2){
                int k=n.g[j].a/2;
                t.idx[tree[j].height-1]=select[k];
            }
            int at=0;
            auto collect=[&](auto &self,int v)->void{
                if(v<base)return;
                self(self,n.g[v].b/2);self(self,n.g[v].c/2);
                pos[v].first=inf;
                if(refs[v]>1 || v==i){pos[v].mem=pos[v].home=e.space++;e.taps.push_back(at);}
                at++;
            };
            collect(collect,i);t.end=e.taps.size();e.forest.push_back(t);
        }
        return true;
    }
    static constexpr int promote=16;
    int split=-1;
    bool writePlan(const Net& n){
        int w=e.ncol,p=w==64?8:w==32?16:w==16?24:0;
        if(!p||base-n.PI<4096)return false;
        int R=4096/w;
        vector<int> ids(4096*p),mask(R*p),wd(w*p),owner(N),ext(N);
        int last=0;
        for(int i=0;i<4096;i++){
            int v=n.d[i];
            for(int k=p-1;k>=0;--k){
                if((v&1)||v/2<base||owner[v/2]||pos[v/2].home>=0)return false;
                int id=v/2;auto [t,a,b,c]=n.g[id];
                if(t!=7 || ((a|c)&1) || a/2<base || c/2<base)return false;
                int &s=mask[(i/w)*p+k],&d=wd[k*w+i%w];
                if((s&&s!=a/2)||(d&&d!=c/2))return false;
                s=a/2;d=c/2;last=max(last,max(s,d));
                owner[id]=1;ids[i*p+k]=id;v=b;
            }
            if(v!=2*(i+n.PI))return false;
        }
        for(int i:mask){if(owner[i]||pos[i].home>=0)return false;owner[i]=2;}
        for(int i:wd){if(owner[i]||pos[i].home>=0)return false;owner[i]=2;}
        int first=N;
        for(int i=base;i<N;i++)if(owner[i]!=1){auto [t,x,y,z]=n.g[i];
            for(int a:{x/2,y/2,z/2})if(owner[a]==1){first=min(first,i);ext[a]++;}}
        if(first<=last||last+1>=N)return false;
        for(int i=4096;i<base-n.PI;i++)ext[n.d[i]/2]++;
        for(int x:n.out)ext[x/2]++;
        e.ports=p;split=last+1;
        e.maskbase=e.space;for(int i:mask){pos[i].home=e.space++;pos[i].sense=0;}
        e.wdbase=e.space;for(int i:wd){pos[i].home=e.space++;pos[i].sense=0;}
        e.intermediate=e.space;
        for(int r=0;r<R;r++){
            for(int j=0;j<w;j++)for(int k=0;k<p;k++){
                int x=r*w+j,id=ids[x*p+k];auto &q=pos[id];
                q.first=inf;
                if(k==p-1)q.mem=q.home=Code::newff+x;
                else if(ext[id]){q.mem=q.home=e.space++;e.indices.push_back(k*w+j);}
            }
            e.offsets.push_back(e.indices.size());
        }
        return true;
    }
    Builder(Code& e,const Net& n):e(e),pos(n.g.size()),links(n.g.size()),base(n.base) {
        for(int i=0;i<16;i++)expiry[i]=i<14?inf:-1;
        N=n.g.size();
        for(int i=0;i<n.PI;i++)pos[i].mem=2*N+64+i;
        for(int v:n.d)pos[v/2].first=N;
        for(int v:n.out)pos[v/2].first=N;
        auto link=[&](int v,int i){auto &p=pos[v/2];int u=p.first;p.first=i;if(!p.last)p.last=i;return u;};
        int longn=0;
        for(int i=N-1;i>=base;--i)if(pos[i].first!=inf){
            auto [t,x,y,z]=n.g[i];
            auto &u=links[i];if(z)u.c=link(z,i);u.b=link(y,i);u.a=link(x,i);
        }
        e.space=2*N+64+n.PI;
        if(reads(n)){
            bool wp=writePlan(n);
            for(int i=wp?4096:0;i<n.d.size();i++){
                int x=n.d[i];auto &p=pos[x/2];
                if(x/2>=base && p.home<0){p.home=Code::newff+i;p.sense=x&1;}
                else swaps.push_back(i);
            }
        }else{
        int nf=0;
        for(int x:n.d)if(x/2>=base)pos[x/2].home=-2;
        for(int i=base;i<N;i++)if(pos[i].home==-2)pos[i].home=Code::newff+nf++;
        for(int i=0;i<(int)n.d.size();i++){
            int x=n.d[i],id=x/2;
            auto &p=pos[n.PI+i];
            if(id>=base && (pos[id].sense<0 || pos[id].sense==(x&1))){
                p.mem=pos[id].home-Code::newff+Code::oldff;
                pos[id].sense=x&1;
            }
            else{p.mem=Code::oldff+nf++;swaps.push_back(i);}
        }
        }
        for(int x:n.out){auto &p=pos[x/2];p.last=N;}
        auto reserve=[&](int i){auto &p=pos[i];if(i>=base && p.home<0 && p.last-i>delay)p.home=N+delay+longn++;};
        for(int i=base;i<N;i++)reserve(i);
    }
    int newslot(Slot &p){
        if(p.home>=0)return p.home;
        if(p.last-int(&p-pos.data())>1200){if(mid_list.empty())return midStart+med++;int x=mid_list.back();mid_list.pop_back();return x;}
        if(free_list.empty())return small++;
        int s=free_list.back();free_list.pop_back();return s;
    }
    int small=0,med=0;
    void drop(int id,int next){
        auto &p=pos[id];
        if(next==inf && p.home<0 && id>=base && p.mem>=0)(p.mem>=midStart?mid_list:free_list).push_back(p.mem);
    }
    int choose(){
        V a=_mm256_load_si256((const V*)expiry), b=_mm256_load_si256((const V*)(expiry+8));
        V t=_mm256_max_epi32(a,b);
        t=_mm256_max_epi32(t,_mm256_permute2x128_si256(t,t,1));
        t=_mm256_max_epi32(t,_mm256_shuffle_epi32(t,0x4e));
        t=_mm256_max_epi32(t,_mm256_shuffle_epi32(t,0xb1));
        unsigned mask=_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(t,a)))|
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(t,b)))<<8);
        return __builtin_ctz(mask);
    }
    void evict(int j){
        auto &p=pos[regs[j]];
        if(expiry[j]!=inf && p.mem<0){p.mem=newslot(p);e.op(Code::ST,j,0,~p.mem);}
        p.reg=-1;
    }
    int consume(int x,int nxt){
        auto &p=pos[x];int j=p.reg;
        if(j>=0)expiry[j]=nxt;

        return j<0?~p.mem:j;
    }
    void compact(const Net& n){
        int smallCapacity=min(N,1200+2),midCapacity=min(N,delay+2);
        int hi=0;
        for(int i=base;i<N;i++)if(pos[i].home>=N+delay && pos[i].home<2*N)hi=max(hi,pos[i].home+1-(N+delay));
        int start=smallCapacity+midCapacity+hi;
        {
            // Pack data in order of expected access frequency.
            for(int i=base;i<N;i++)if(pos[i].home>=N+delay && pos[i].home<2*N)pos[i].home=smallCapacity+(pos[i].home-N-delay);
            midStart=smallCapacity+hi;
            for(int i=0;i<n.PI;i++)pos[i].mem=start+i;
            e.pi=start;
            int diff=2*N+64-start;
            for(int i=base;i<N;i++)if(pos[i].home>=2*N && pos[i].home<Code::oldff){pos[i].home-=diff;if(pos[i].mem!=-1)pos[i].mem-=diff;}
            if(e.height){e.tapbase-=diff;for(int &j:e.selectors)if(j>=2*N)j-=diff;}
            if(e.ports){e.maskbase-=diff;e.wdbase-=diff;e.intermediate-=diff;}
            e.space-=diff;
        }
    }
    void compile(const Net& n){
        compact(n);
        using C=Code;
        e.init();
        for(int i=base;i<N;i++){
            if(i==split){
                for(int j=0;j<14;j++){evict(j);expiry[j]=inf;}
                e.finish();e.second=e.p;e.init();
            }
            auto &p=pos[i];if(p.first==inf)continue;
            auto [t,x,y,z]=n.g[i];auto l=links[i];
            int a=consume(x/2,l.a), b=consume(y/2,l.b), c=z?consume(z/2,l.c):0;
            int na=(x&1)^pos[x/2].inv, nb=(y&1)^pos[y/2].inv;
            int j=choose();
            // The destination may be an operand; its old value is used by the last instruction.
            // Do not let a spill overwrite a memory operand before it has been read.
            if(expiry[j]!=inf && p.first>=expiry[j])j=14;
            else {
                evict(j);regs[j]=i;expiry[j]=p.first;p.reg=j;
            }
            if(t!=7){
                int op;
                if(t==2){op=C::XOR;p.inv=na^nb;}
                else if(na==nb){op=na?C::OR:C::AND;p.inv=na;}
                else op=C::ANDN;
                bool flip=op==C::ANDN?!na:(a<0 ? (b>=0 || l.b<l.a) : b>=8&&a<8);
                if(flip)swap(a,b);
                if(a<0){
                    int dest=15,when=flip?l.b:l.a;
                    if(when-i<=promote){
                        int u=choose();
                        if(u!=j && u!=b && expiry[u]==inf){
                            dest=u;int v=(flip?y:x)/2;evict(u);regs[u]=v;expiry[u]=when;pos[v].reg=u;
                        }
                    }
                    e.op(C::LD,dest,0,a);a=dest;
                }
                e.op(op,j,a,b);
            }else{
                int nc=(z&1)^pos[z/2].inv;
                if(na){swap(b,c);swap(nb,nc);}
                p.inv=nb;
                if(b<0){e.op(C::LD,14,0,b);b=14;}
                e.op(C::XOR,15,b,c);
                e.op(nb==nc?C::AND:C::ANDN,15,15,a);
                e.op(C::XOR,j,15,b);
            }
            drop(x/2,l.a);drop(y/2,l.b);if(z)drop(z/2,l.c);
            if(p.sense>=0 && p.inv!=p.sense){e.op(C::XOR,j,j,~(e.pi+1));p.inv=p.sense;}
            if(j==14){p.mem=newslot(p);e.op(C::ST,j,0,~p.mem);}
        }
        for(int j=0;j<14;j++)evict(j);
        for(int v:swaps){
            auto &p=pos[n.d[v]/2];
            e.op(C::LD,0,0,~p.mem);
            if(p.inv^(n.d[v]&1))e.op(C::XOR,0,0,~(e.pi+1));
            e.op(C::ST,0,0,~(pos[n.PI+v].mem+C::newff-C::oldff));
        }
        e.finish();
        auto loc=[&](int x){auto p=pos[x/2];return 2*p.mem+((x&1)^p.inv);};

        for(int x:n.out)e.outputs.push_back(loc(x));
    }
};

template<int J> inline void transposeStage(V *r){
    const V mask=_mm256_set1_epi64x(~U(0)/((U(1)<<J)+1));
    for(int k=0;k<64;k+=J*2){
        #pragma GCC unroll 32
        for(int i=k;i<k+J;i++){
            V a=r[i],b=r[i+J];V t=(_mm256_srli_epi64(a,J)^b)&mask;
            r[i]=a^_mm256_slli_epi64(t,J);r[i+J]=b^t;
        }
    }
}
inline void transpose(V* a){
    transposeStage<32>(a);transposeStage<16>(a);transposeStage<8>(a);
    transposeStage<4>(a);transposeStage<2>(a);transposeStage<1>(a);
}
inline void digest(U* ans,V* raw,U first){
    transpose(raw);
    alignas(64) U tab[16][16];
    for(int j=0;j<16;j++){
        U *row=tab[j];
        U a=hash64(first+4*j+inc),b=hash64(first+4*j+1+inc),c=hash64(first+4*j+2+inc),d=hash64(first+4*j+3+inc);
        V x=_mm256_set_epi64x(a^b,b,a,0),y=x^_mm256_set1_epi64x(c),z=_mm256_set1_epi64x(d);
        _mm256_store_si256((V*)row,x);_mm256_store_si256((V*)(row+4),y);
        _mm256_store_si256((V*)(row+8),x^z);_mm256_store_si256((V*)(row+12),y^z);
    }
    for(int i=0;i<64;i++){
        alignas(32) U r[4];_mm256_store_si256((V*)r,raw[i]);
        for(int k=0;k<4;k++){
            U t=0;
            #pragma GCC unroll 16
            for(int j=0;j<16;j++)t^=tab[j][r[k]>>(j*4)&15];
            ans[i+64*k]^=t;
        }
    }
}
struct Context {
    vector<Word> state;
    int step=0;
    alignas(64) U st[256];
    alignas(64) U answers[256]={};
    void setup(const Circuit& c,int m){
        state.resize(c.F);
        for(int i=0;i<256;i++)st[i]=hash64((c.seed^(i+m))+inc);
    }
};
struct Worker {
    unique_ptr<Word[]> buf,src;
    vector<Word> f;
    Worker(const Code& e,int F):buf(new Word[e.space]),src(new Word[e.height?F:1]),f(F*2){}
    void run(const Circuit &c,const Code &e,Context& ctx,int amount){
        V *cur=(V*)f.data(),*next=cur+c.F;
        V* data=(V*)buf.get();
        V* pi0=data+e.pi;pi0[0]=_mm256_setzero_si256();pi0[1]=_mm256_set1_epi64x(-1);
        U *st=ctx.st;
        memcpy(cur,ctx.state.data(),c.F*32);
        int end=min(c.T,ctx.step+amount);
        for(int t=ctx.step;t<end;t++){
            for(int i=0;i<64;i++)pi0[i+2]=_mm256_set_epi64x(hash64(st[i+192]+=inc),hash64(st[i+128]+=inc),hash64(st[i+64]+=inc),hash64(st[i]+=inc));
            transpose(pi0+2);
            if(e.height)e.bank(data,cur,(V*)src.get());
            ((Code::Fn)e.data)(data,cur,next);
            if(e.ports)e.writes(data,cur,next);
            auto val=[&](int z)->V {
                int m=z/2;
                V w=m>=Code::newff?next[m-Code::newff]:m>=Code::oldff?cur[m-Code::oldff]:data[m];
                return w^_mm256_set1_epi64x(-U(z&1));
            };
            alignas(64) V raw[64]={};
            for(int j=0;j<c.O;j++)raw[j]=val(e.outputs[j]);
            digest(ctx.answers,raw,U(t)*c.O);
            swap(cur,next);
        }
        ctx.step=end;
        if(end<c.T)memcpy(ctx.state.data(),cur,c.F*32);
    }
};
vector<U> execute(const Circuit& c,const Code& e){
    int size=c.M/256;
    vector<Context> states(size);vector<U> ans(c.M);
    int chunk=48;
    vector<int> work;for(int i=0;i<size;i++)work.push_back(i);
    int threads=4;
    #pragma omp parallel num_threads(threads)
    {
        Worker worker(e,c.F);
        while(true){
            int k=-1;
            #pragma omp critical(sched)
            {
                if(!work.empty()){k=work.back();work.pop_back();}
            }
            if(k<0)break;
            auto &state=states[k];
            if(state.step==0)state.setup(c,256*k);
            worker.run(c,e,state,chunk);
            if(state.step==c.T)memcpy(ans.data()+256*k,state.answers,256*8);
            else {
                #pragma omp critical(sched)
                {
                    int used=work.size();
                    work.push_back(k);
                    for(int j=used;j>0&&states[work[j-1]].step<state.step;j--)swap(work[j],work[j-1]);
                }
            }
        }
    }
    return ans;
}
}
vector<U> simulate(const Circuit& c){
    Net n(c);
    if(c.M%256 || c.I!=64 || c.G<4096)return simple(c,n);
    mergeDecode(n);
    adderOrder(n);
    Code e(n.g.size());
    if(e.data==MAP_FAILED)return simple(c,n);
    Builder(e,n).compile(n);
    if(mprotect(e.data,e.p-e.data,PROT_READ|PROT_EXEC)!=0)return simple(c,n);
    vector<U> ans=execute(c,e);
    return ans;
}