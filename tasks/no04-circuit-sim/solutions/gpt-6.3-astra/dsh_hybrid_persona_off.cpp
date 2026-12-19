#include <cstdint>
#include <vector>
#include <algorithm>
#include <utility>
#include <memory>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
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
using U = uint64_t;
constexpr U step = 0x9E3779B97F4A7C15ULL;
static inline U mix(U z) {
    z += step;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
// Literals are (signal index << 1 | complement).
// A node with selector < 0 computes AND or XOR. Selectors in MUXes
// are always positive, so we use the plain signal index there.
constexpr int X=-1,A=-2;
struct Node { int a,b,s; };
struct Graph {
    int B;
    vector<Node> g;
    vector<int> d,out;
    int add(int a,int b,int s) {
        int k=g.size(); g.push_back({a,b,s}); return 2*k;
    }
    int con(int a,int b) {
        if(a<2) return a?b:0;
        if(b<2) return b?a:0;
        if((a>>1)==(b>>1)) return a==b?a:0;
        return add(a,b,A);
    }
    int ex(int a,int b) {
        if(a<2) return b^a;
        if(b<2) return a^b;
        int p=(a^b)&1;
        if((a>>1)==(b>>1)) return p;
        return add(a&-2,b&-2,X)^p;
    }
    int mux(int s,int a,int b) {
        if(s<2) return s?b:a;
        if((a>>1)==(b>>1)) return a==b?a:ex(s,a);
        if(s&1) swap(a,b);
        s&=-2;
        if(a<2) return con(s,b^a)^a;
        if(b<2) return con(s^1,a^b)^b;
        if((s>>1)==(a>>1)) return con(s,b^(a&1))^(a&1);
        if((s>>1)==(b>>1)) return con(s^1,a^((b&1)^1))^((b&1)^1);
        int p=a&1;
        return add(a^p,b^p,s>>1)^p;
    }
    int simplify(int t,int a,int b,int e) {
        switch(t){
        case 0:return con(a,b);
        case 1:return con(a^1,b^1)^1;
        case 2:return ex(a,b);
        case 3:return con(a,b)^1;
        case 4:return con(a^1,b^1);
        case 5:return ex(a,b)^1;
        case 6:return a^1;
        default:return mux(a,b,e);
        }
    }
    Graph(const Circuit& c):B(1+c.I+c.F),g(B),d(c.F),out(c.O) {
        const int start=B+1, N=start+c.G;
        g.reserve(N);
        struct Raw {int a,b,e,t;};
        unique_ptr<Raw[]> r(new Raw[N]);
        #pragma omp parallel for if(c.G>50000) num_threads(8) schedule(static)
        for(int i=0;i<c.G;i++)r[start+i]={c.in0[i],max(c.in1[i],0),max(c.in2[i],0),c.type[i]};
        r[0]={0,0,0,~0};r[1]={0,0,0,~1};
        for(int i=2;i<start;i++)r[i]={0,0,0,~(2*(i-1))};
        struct Frame {int k,t,b,e;};
        unique_ptr<Frame[]> st(new Frame[c.G+2]);
        Frame *sp=st.get();
        auto visit=[&](int x) {
            int k=x;
            int res;
            for(;;){
                auto v=r[k];
                if(v.t>=0){
                    *sp++={k,v.t,v.b,v.e};
                    __builtin_prefetch(&r[v.b],0,1);
                    k=v.a;
                    continue;
                }
                res=~v.t;
                while(true){
                    if(sp==st.get())return res;
                    auto &f=sp[-1];
                    if(f.t<8){
                        if(f.t==6){
                            res^=1;
                        }else{
                            k=f.b;
                            f.b=res;f.t+=8;
                            break;
                        }
                    }else if(f.t==15){
                        k=f.e;f.e=res;f.t=16;
                        break;
                    }else if(f.t==16){
                        res=mux(f.b,f.e,res);
                    }else{
                        res=simplify(f.t-8,f.b,res,0);
                    }
                    r[f.k].t=~res;
                    sp--;
                }
            }
        };
        for(int i=0;i<c.F;i++) d[i]=visit(c.d[i]);
        for(int j=0;j<c.O;j++) out[j]=visit(c.out[j]);
    }
};
struct alignas(32) V { __m256i x; };
// In-place transpose of a 64 x 64 binary matrix, LSB first.
static inline void transpose(U *p) {
    constexpr U masks[]={0x5555555555555555ULL,0x3333333333333333ULL,0x0f0f0f0f0f0f0f0fULL,0x00ff00ff00ff00ffULL,0x0000ffff0000ffffULL,0xffffffffULL};
    for (int j=1,h=0;j<64;j*=2,h++) {
        U m=masks[h];
        for (int i=0;i<64;i=(i+j+1)&~j) {
            U t=((p[i]>>j)^p[i+j])&m;
            p[i]^=t<<j; p[i+j]^=t;
        }
    }
}
struct Batch {
    alignas(64) U seed[256],res[256]{};
    Batch(U s,int start){for(int j=0;j<256;j++)seed[j]=mix(s^(start+j));}
    void input(V *p,int I,int t) {
        alignas(64) U mat[4][64];
        for(int i=0;i<4;i++) {
            for(int j=0;j<64;j++) mat[i][j]=mix(seed[i*64+j]+t*step);
            transpose(mat[i]);
        }
        for(int i=0;i<I;i++)p[i].x=_mm256_set_epi64x(mat[3][i],mat[2][i],mat[1][i],mat[0][i]);
    }
    void output(V *p,int O,int t) {
        alignas(64) U mat[4][64]{};
        U lut[8][256];
        for(int i=0;i<O;i++) {
            __m256i x=p[i].x;
            for(int j=0;j<4;j++) mat[j][i]=((U __attribute__((vector_size(32))))x)[j];
            U *z=lut[i/8];if(!(i%8))z[0]=0;
            U hash=mix(t*U(O)+i);
            int len=1<<(i%8);
            for(int j=0;j<len;j++)z[j+len]=z[j]^hash;
        }
        for(int i=0;i<4;i++) {
            transpose(mat[i]);
            for(int j=0;j<64;j++){
                U x=mat[i][j],r=0;
                for(int k=0;k<(O+7)/8;k++,x>>=8)r^=lut[k][x&255];
                res[i*64+j]^=r;
            }
        }
    }
};
static vector<U> generic(const Circuit& c,const Graph& a) {
    vector<U> ans(c.M);
    #pragma omp parallel for if(c.M>256) num_threads(16) schedule(static)
    for(int start=0;start<c.M;start+=256){
        vector<V> p(a.g.size()+c.F+c.O);
        V *d=p.data()+a.g.size(), *o=d+c.F;
        Batch batch(c.seed,start);
        for(int t=0;t<c.T;t++) {
            batch.input(p.data()+1,c.I,t);
            auto get=[&](int k) {return p[k>>1].x ^ _mm256_set1_epi32(-(k&1));};
            for(int i=a.B;i<(int)a.g.size();i++) {
                auto [u,v,s]=a.g[i];__m256i x=get(u),y=get(v);
                p[i].x=s==A?(x&y):s==X?(x^y):x^((x^y)&p[s].x);
            }
            for(int j=0;j<c.O;j++)o[j].x=get(a.out[j]);
            batch.output(o,c.O,t);
            for(int j=0;j<c.F;j++)d[j].x=get(a.d[j]);
            memcpy(&p[c.I+1],d,c.F*sizeof(V));
        }
        copy_n(batch.res,min(c.M-start,256),ans.begin()+start);
    }
    return ans;
}
// Read trees which have identical address lines at each level.
// Keep taps (including internal nodes) for the rest of the netlist.
struct ReadTrees {
    struct Port {
        int end;
        uint16_t start,s[8];
    };
    vector<Port> ports;
    vector<int> where;
    vector<uint8_t> taps;
    int R=0,lo=0;int remat=2;
    void find(const Circuit& c,const Graph& a){
        if(c.F<4096||c.G<100000)return;
        lo=1+c.I;
        int cnt[3]{};
        for(int i=a.B;i<(int)a.g.size();i++){
            auto [x,y,s]=a.g[i];
            if(s>=0&&y/2<a.B&&x/2<a.B){cnt[0]+=y-x==32;cnt[1]+=y-x==64;cnt[2]+=y-x==128;}
        }
        int w=max_element(cnt,cnt+3)-cnt;
        if(cnt[w]<50000)return;
        int W=16<<w;R=4096/W;remat=R==256?4:2;
        int n=a.g.size();vector<int> base(n,-1),len(n),roots;
        for(int i=lo;i<lo+4096;i++){len[i]=1;base[i]=i-lo;}
        for(int i=a.B;i<n;i++){
            auto [x,y,s]=a.g[i];if(s<0||s>=a.B||((x|y)&1))continue;
            x>>=1;y>>=1;
            if(len[x]>0&&len[x]==len[y]&&base[x]+len[x]*W==base[y]){
                base[i]=base[x];len[i]=2*len[x];
                if(len[i]==R)roots.push_back(i);
            }
        }
        if(roots.empty())return;
        where.resize(n,-1);
        vector<int> ext(n);
        sort(roots.begin(),roots.end(),[&](int x,int y){return base[x]<base[y];});
        for(int k:roots) {
            Port p={};p.start=base[k];
            int cur=k;
            for(int j=__builtin_ctz(R);j>0;j--){p.s[j-1]=a.g[cur].s;cur=a.g[cur].a/2;}
            int items[256];items[1]=k;
            for(int j=1;j<R;j++){
                int i=items[j];auto [x,y,s]=a.g[i];
                if(where[i]!=-1||s!=p.s[__builtin_ctz(len[i])-1]){
                    ports.clear();where.clear();R=0;return;
                }
                where[i]=-2;
                if(j<R/2){items[2*j]=x/2;items[2*j+1]=y/2;}
            }
            ports.push_back(p);
        }
        for(int i=a.B;i<n;i++)if(where[i]==-1){auto [x,y,s]=a.g[i];ext[x/2]=ext[y/2]=1;if(s>=0)ext[s]=1;}
        for(int x:a.d)ext[x/2]=1;
        for(int x:a.out)ext[x/2]=1;
        vector<int> extra(n),perm(roots.size());
        for(int i=a.B;i<n;i++)if(where[i]==-2){
            auto [x,y,s]=a.g[i];
            extra[i]=extra[x/2]+extra[y/2]+(ext[i]&&len[i]>remat);
        }
        for(int i=0;i<int(perm.size());i++)perm[i]=i;
        sort(perm.begin(),perm.end(),[&](int x,int y){
            return ports[x].start!=ports[y].start?ports[x].start<ports[y].start:extra[roots[x]]<extra[roots[y]];
        });
        vector<Port> p0=ports;
        for(int j=0;j<(int)roots.size();j++){
            ports[j]=p0[perm[j]];
            int items[256];items[1]=roots[perm[j]];
            for(int t=1;t<R;t++){
                int i=items[t];auto [x,y,s]=a.g[i];
                if(ext[i]&&len[i]>remat){
                    where[i]=taps.size();
                    taps.push_back(base[i]/W+len[i]/2);
                }
                if(t<R/2){items[t*2]=x/2;items[t*2+1]=y/2;}
            }
            ports[j].end=taps.size();
        }
    }
    static inline __m256i sel(__m256i a,__m256i b,__m256i s){return a^((a^b)&s);}
    template<int L,int D> static inline __attribute__((always_inline)) __m256i tree(const V* in,V *nodes,const V *s,const V *m){
        if constexpr(L==D){
            __m256i a=in[0].x ^ (m[1].x&in[1].x);
            if constexpr(D>=2)a^=(m[2].x&in[2].x)^(m[3].x&in[3].x);
            if constexpr(D>=3)a^=(m[4].x&in[4].x)^(m[5].x&in[5].x)^(m[6].x&in[6].x)^(m[7].x&in[7].x);
            return nodes[(1<<L)/2].x=a;
        } else {
            constexpr int H=1<<(L-1);
            __m256i a=tree<L-1,D>(in,nodes,s,m),b=tree<L-1,D>(in+H,nodes+H,s,m);
            return nodes[H].x=sel(a,b,s[L-1].x);
        }
    }
    template<int N,int D> void block(const V* p,V *scratch) const {
        alignas(64) V in[N],nodes[N],s[8],m[8];
        int last=-1,off=0;
        for(auto &port:ports){
            if(last!=port.start) {
                last=port.start;
                for(int i=0;i<N;i++)in[i]=p[lo+last+i*(4096/N)];
                for(int j=1;j<1<<D;j*=2){
                    for(int i=0;i<N;i+=2*j)for(int k=0;k<j;k++)in[i+k+j].x^=in[i+k].x;
                }
            }
            for(int j=0;j<__builtin_ctz(N);j++)s[j]=p[port.s[j]];
            m[1]=s[0];m[2]=s[1];m[3].x=s[1].x&s[0].x;
            if constexpr(D==3){m[4]=s[2];for(int k=1;k<4;k++)m[k+4].x=m[k].x&s[2].x;}
            constexpr int L=5;
            for(int i=0;i<N;i+=1<<L)tree<L,D>(in+i,nodes+i,s,m);
            for(int h=1<<L,hb=L;h<N;h*=2,hb++){
                for(int i=h;i<N;i+=2*h)nodes[i].x=sel(nodes[i-h/2].x,nodes[i+h/2].x,s[hb].x);
            }
            for(;off<port.end;off++)scratch[off]=nodes[taps[off]];
        }
    }
    template<int N> void run(const V* p,V* scratch)const {
        if(remat==1)block<N,1>(p,scratch);
        if(remat==2)block<N,2>(p,scratch);
        if(remat==4)block<N,3>(p,scratch);
    }
    void execute(const V* p,V* scratch) const {
        if(R==64)run<64>(p,scratch);
        if(R==128)run<128>(p,scratch);
        if(R==256)run<256>(p,scratch);
    }
};
// Emit AVX2 instructions for a topologically ordered circuit.
// Factor a rectangular array of write muxes, checking every selector,
// lane and incoming state wire. A write result may also feed other logic.
struct Writes {
    int W=0,P=0;
    int where=0,bbase=0,sbase=0;
    vector<int> b,sel,tap,uid,finals;
    void prepare(const Graph &a,const ReadTrees &r){
        if(r.ports.empty())return;
        int width=4096/r.R,ports=0;
        for(int k=a.d[0]/2;k>=a.B&&a.g[k].s>=0;k=a.g[k].a/2)ports++;
        if(ports<2||ports>32)return;
        b.resize(width*ports);sel.resize(r.R*ports);
        vector<int> is(a.g.size(),-1),use(a.g.size()),nodes(4096*ports);
        for(int i=0;i<4096;i++) {
            int k=a.d[i];
            for(int j=ports-1;j>=0;j--){
                if(k&1||k/2<a.B||is[k/2]>=0)return;
                auto [x,y,s]=a.g[k/2];
                if(s<0)return;
                int u=j*width+i%width,v=(i/width)*ports+j;
                if(i<width)b[u]=y;else if(b[u]!=y)return;
                if(i%width==0)sel[v]=s*2;else if(sel[v]!=s*2)return;
                is[k/2]=j;
                nodes[v*width+i%width]=k/2;
                k=x;
            }
            if(k!=2*(r.lo+i))return;
        }
        // All inputs must precede the non-array logic in the current schedule.
        int last=0;
        for(int i:b)last=max(last,i/2);
        for(int i:sel)last=max(last,i/2);
        if(last<a.B||last+1>=int(a.g.size()))return;
        for(int i=a.B;i<(int)a.g.size();i++)if(is[i]<0&&r.where[i]==-1){
            auto [x,y,s]=a.g[i];
            if(i<=last&&(is[x/2]>=0||is[y/2]>=0||(s>=0&&is[s]>=0)))return;
            use[x/2]=use[y/2]=1;if(s>=0)use[s]=1;
        }
        for(int i:b)if(is[i/2]>=0)return;
        for(int i:sel)if(is[i/2]>=0)return;
        for(int i=4096;i<(int)a.d.size();i++)use[a.d[i]/2]=1;
        for(int i=0;i<4096;i++)finals.push_back(a.d[i]/2);
        for(int i:a.out)use[i/2]=1;
        for(int i=0;i<(int)nodes.size();i++)if(use[nodes[i]]&&(i/width)%ports!=ports-1){
            tap.push_back(i);uid.push_back(nodes[i]);
        }
        P=ports;W=width;where=last+1;
    }
    template<int W> void apply(V* __restrict mem,const V* __restrict p,V* __restrict dst) const {
        if(!P)return;
        V* in=mem+bbase; V *ctrl=mem+sbase;
        V* save=mem+sbase+(4096/W)*P;
        alignas(64) V work[32*W];
        int t=0;
        for(int off=0;off<4096;off+=W){
            const V* src=p+off;
            V* tmp=work;
            for(int j=0;j<P;j++){
                __m256i s=ctrl++->x;
                for(int k=0;k<W;k+=8){
                    #pragma GCC unroll 8
                    for(int q=0;q<8;q++) {
                        __m256i x=src[k+q].x,y=in[j*W+k+q].x;
                        tmp[k+q].x=x^((x^y)&s);
                    }
                }
                src=tmp;tmp+=W;
            }
            for(int j=0;j<W;j++)dst[off+j]=src[j];
            int bound=(off+W)*P;
            while(t<(int)tap.size()&&tap[t]<bound){
                save[t]=work[tap[t]-off*P];t++;
            }
        }
    }
};
struct Code {
    uint8_t *base, *p;
    size_t cap;
    Code(size_t size):cap((size+4095)&~size_t(4095)) {
        base=(uint8_t*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        p=base;
    }
    ~Code(){ if(base!=MAP_FAILED)munmap(base,cap); }
    void b(int x){*p++=x;}
    void imm32(int x){memcpy(p,&x,4);p+=4;}
    // Negative second source operands denote memory instead of registers.
    int bound,limit;
    static constexpr int bases[]={0,1,3,8,9,10,11,13,5,14,15};
    static constexpr int baseCount=8;
    void op(int opcode,int dst,int a,int b2) {
        int rm=b2,mod=3,disp=0,index=-1;
        if(b2<0){
            int i=~b2;
            unsigned k=i-limit;
            unsigned group=(k>>3)/baseCount;
            int sc=__builtin_ctz(group|0x80000000u);
            if(group==0||(sc<4&&(group>>sc)<2*(size(bases)-baseCount))){
                unsigned block=group;
                rm=bases[(k>>3)%baseCount];
                if(block){
                    int reg=bases[baseCount+((block>>sc)/2)];
                    index=(sc<<6)|((reg&7)<<3)|(rm&7)|((reg&8)<<5);
                }
                disp=((int(k)&7)-4)*32;
                mod=disp==0&&(rm&7)!=5?0:1;
            }else{
                mod=2;
                if(i<bound){rm=6;disp=i*32;}
                else if(i<limit){rm=2;disp=(i-bound)*32;}
                else {rm=7;disp=(i-limit)*32;}
            }
        }else if(b2>=8&&a<8&&opcode!=0xdf){rm=a;a=b2;}
        int v=(a<<3)^0x7d;
        if(index>=0){
            if(index<=255&&rm<8){b(0xc5);b(v|((~dst&8)<<4));}
            else {b(0xc4);b(1|((~dst&8)<<4)|((~rm&8)<<2)|((~index&256)>>2));b(v);}
        }else if(rm<8) { b(0xc5);b(v|((~dst&8)<<4)); }
        else { b(0xc4);b(0x41|((~dst&8)<<4));b(v); }
        b(opcode);
        b((mod<<6)|((dst&7)<<3)|(index>=0?4:(rm&7)));if(index>=0)b(index);
        if(mod==2)imm32(disp);
        if(mod==1)b(disp);
    }
    void load(int r,int addr){op(0x6f,r,0,~addr);}
    void store(int r,int addr){op(0x7f,r,0,~addr);}
    void start(int m,int end){
        bound=m;limit=end;
        b(0xf3);b(0x0f);b(0x1e);b(0xfa);op(0x76,15,15,15);
        for(int j=0;j<(int)size(bases);j++) {
            int r=bases[j];
            if(r==3||r==5||r>=13){if(r>=8)b(0x41);b(0x50+(r&7));}
            if(j>=baseCount){
                if(r>=8)b(0x41);b(0xb8+(r&7));imm32((2*(j-baseCount)+1)*baseCount*256);continue;
            }
            b(r>=8?0x4c:0x48);b(0x8d);b(0x87|((r&7)<<3));imm32((j*8+4)*32);
        }
    }
    void end(){
        for(int j=size(bases)-1;j>=0;j--){
            int r=bases[j];
            if(r==3||r==5||r>=13){if(r>=8)b(0x41);b(0x58+(r&7));}
        }
        b(0xc5);b(0xf8);b(0x77);b(0xc3);
    }
    bool finish(){return mprotect(base,(p-base+4095)&~size_t(4095),PROT_READ|PROT_EXEC)==0;}
    int offset=0;
    void run2(V* frame,V* s,V* d)const{ ((void(*)(V*,V*,V*))(base+offset))(frame,s,d); }
    void run(V* frame,V* s,V* d)const{ ((void(*)(V*,V*,V*))base)(frame,s,d); }
};
constexpr int NR=15;
struct Value {
    int reg=-1,slot=-1,inv=0,output=-1;
};
struct Pool {
    vector<int> free;
    int end;
    Pool(int start):end(start){}
    int alloc(){
        if(free.empty())return end++;
        int x=free.back();free.pop_back();return x;
    }
    void release(int x){free.push_back(x);}
};
// Keep the two halves of a cache line close in consumer order.
struct Pairs {
    vector<int> spare;
    int group=384;
    void init(int n){if(group>0)spare.resize(n/group+1,-1);}
    int alloc(int use,Pool& p){
        if(group<=0)return p.alloc();
        int &x=spare[use/group];
        if(x>=0){int j=x;x=-1;return j;}
        if(!p.free.empty())return p.alloc();
        x=p.end+1;p.end+=2;return x-1;
    }
};
// Reverse next-use pass and forward furthest-next-use allocation.
// The high YMM register is reserved for transient results. Complement
// bits follow values to their consumers instead of emitting NOT gates.
struct Compiler {

    Pairs pairs;
    const Graph& a;
    Code& z;
    int n,limit;
    vector<Value> val;
    vector<int> next,last,links;
    vector<Node> again;
    int barrier=-1;int parity=0;
    int occupied=0,owner[NR],when[NR];
    Pool small,big;
    static constexpr int dt=328;
    int high=0;
    Pool fast=Pool(0);
    int slotFor(int k,int i){
        int gap=last[k]-i;
        if(gap>=3072)return pairs.alloc(last[k],big);
        if(gap<dt&&(!fast.free.empty()||fast.end<high))return limit+fast.alloc();
        return small.alloc();
    }
    Compiler(const Graph& a,Code& z):a(a),z(z),n(a.g.size()),limit(a.B+a.d.size()+a.out.size()),
       val(n),next(n),last(n),links(limit),again(n),small(limit),big(limit+n){
        // Isolate very short lifetimes in the disp8-only bank when the
        // allocation pressure is high in a long chain.
        if(n>460000&&count_if(a.g.begin()+a.B,a.g.end(),[](Node v){return v.s>=0;})>20000){
            high=112;
            pairs.group=1024;
        }
        small.end+=high;
    }
    void bind(int x,int pos) {
        Value &s=val[x/2];links[pos]=s.output;s.output=pos*2+(x&1);
        next[x/2]=n;
    }
    void analyze(const ReadTrees &trees,Writes &w) {
        if(!trees.where.empty()){
            int addr=big.end;
            big.end+=trees.taps.size();
            for(int i=a.B;i<n;i++)if(trees.where[i]>=0)val[i].slot=addr+trees.where[i];
        }
        pairs.init(n);
        for(int i=0;i<a.B;i++)val[i].slot=i;
        int pos=a.B;
        int skip=w.P?4096:0;
        pos+=skip;
        for(int i=skip;i<(int)a.d.size();i++)bind(a.d[i],pos++);
        for(int x:a.out)bind(x,pos++);
        if(w.P){
            w.bbase=big.end-limit;
            w.sbase=w.bbase+w.b.size();
            links.resize(big.end+w.b.size()+w.sel.size());
            for(int k:w.b)bind(k,big.end++);
            for(int k:w.sel)bind(k,big.end++);
            for(int k:w.uid)val[k].slot=big.end++;
            int off=a.B;for(int k:w.finals)val[k].slot=off++;
        }
        for(int i=n-1;i>=a.B;i--) {
            if(!next[i]||val[i].slot>=0)continue;
            auto use=[&](int j){
                int k=next[j];
                if(!k||k==n)last[j]=i;
                next[j]=i;
                return k==n?0:k;
            };
            auto [x,y,s]=a.g[i];
            again[i]={use(x>>1),use(y>>1),s>=0?use(s):0};
        }
    }
    inline __attribute__((always_inline)) int alloc(int i,int nx=-1) {
        unsigned f=(~occupied)&((1<<NR)-1);
        if(f){int r=__builtin_ctz(f);occupied|=1<<r;return r;}
        int r=0,best=when[0];
        #pragma GCC unroll 14
        for(int j=1;j<NR;j++){
            if(when[j]>best)r=j;
            best=max(best,when[j]);
        }
        if(nx>=when[r])return 15;
        int k=owner[r]; Value& v=val[k];
        v.reg=-1;
        if(v.slot<0){
            v.slot=slotFor(k,i);
            z.store(r,v.slot);
        }
        return r;
    }
    int load(int i,int k) {
        Value &v=val[k];
        if(v.reg<0){
            int r=alloc(i);
            owner[r]=k;when[r]=i;v.reg=r;z.load(r,v.slot);
        }
        return v.reg;
    }
    int operand(int k){auto &v=val[k];return v.reg<0?~v.slot:v.reg;}
    void used(int k,int nx) {
        auto &v=val[k];
        if(v.reg>=0){
            if(!nx) occupied&=~(1<<v.reg);
            when[v.reg]=nx;
        }
        if(!nx&&k>=a.B&&v.slot>=limit){
            if(v.slot<limit+high)fast.release(v.slot-limit);
            else (v.slot<limit+n?small:big).release(v.slot);
        }
    }
    void output(int i,int r) {
        for(int v=val[i].output;v>=0;v=links[v>>1]) {
            if((v&1)!=val[i].inv){z.op(0x76,15,15,15);z.op(0xef,15,r,15);z.store(15,v/2);}
            else {z.store(r,v/2);if(i>=a.B&&(v/2<limit||last[i]>=barrier))val[i].slot=v/2;}
        }
    }
    int generate(const ReadTrees &trees,Writes &w){
        barrier=w.where;analyze(trees,w);parity=(big.end-limit)&1;z.start(a.B,limit);
        for(int i=0;i<a.B;i++) if(val[i].output>=0){z.load(13,i);output(i,13);}
        for(int i=a.B;i<n;i++){
            if(i==w.where){
                for(int j=0;j<NR;j++)if(occupied>>j&1){
                    Value &u=val[owner[j]];u.reg=-1;
                    if(u.slot<0){u.slot=big.alloc();z.store(j,u.slot);}
                }
                occupied=0;z.end();z.offset=z.p-z.base;z.start(a.B,limit);
                for(auto vec:{&w.uid,&w.finals})for(int k:*vec)if(k<i)for(int v=val[k].output;v>=0;v=links[v>>1]){
                    if(v&1){z.op(0x76,15,15,15);z.op(0xef,15,15,~val[k].slot);}else z.load(15,val[k].slot);z.store(15,v/2);
                }
            }
            if(!next[i])continue;
            if(val[i].slot>=0){
                if(i<w.where&&(val[i].slot>=limit+w.sbase+int(w.sel.size())||val[i].slot<limit))continue;
                for(int v=val[i].output;v>=0;v=links[v>>1]){
                    if(v&1){z.op(0x76,15,15,15);z.op(0xef,15,15,~val[i].slot);}else z.load(15,val[i].slot);z.store(15,v/2);
                }
                continue;
            }
            auto [x,y,s]=a.g[i];
            auto [nx,ny,ns]=again[i];
            int u=x>>1,v=y>>1;
            int l=(x&1)^val[u].inv,h=(y&1)^val[v].inv;
            int op=0xef,neg=0;
            bool flip=false;
            if(s<0){
                if(s==X){neg=l^h;}
                else if(l==h){op=l?0xeb:0xdb;neg=l;}
                else {op=0xdf;flip=h;}
                if(op!=0xdf) flip=val[u].reg<0&&(val[v].reg>=0||(ny&&(!nx||ny<nx)));
            }else{
                flip=val[s].inv;neg=flip?h:l;
            }
            if(flip){swap(u,v);swap(nx,ny);}
            int r1=load(i,u),r2=operand(v);
            if(s>=0){
                z.op(0xef,15,r1,r2);
                z.op(l^h?0xdf:0xdb,15,15,operand(s));
                r2=15;
                used(s,ns);
            }
            used(u,nx);
            bool mem=val[v].reg<0;
            if(!mem)used(v,ny);
            int r=alloc(i,val[i].output>=0?-1:next[i]);
            z.op(op,r,r1,r2);
            if(mem)used(v,ny);
            val[i].inv=neg;
            if(r==15){
                if(next[i]!=n){int slot=slotFor(i,i);val[i].slot=slot;z.store(r,slot);}
                continue;
            }
            val[i].reg=r;
            owner[r]=i;when[r]=next[i];
            if(next[i]==n)occupied&=~(1<<r);
            if(val[i].output>=0)output(i,r);
        }
        z.end();
        return big.end;
    }
};
// Reorder independent operations of an array so that carry and sum
// reuse the propagate term in registers. No operation is replaced.
struct Scheduler {
    struct Cell { int x,y,c,t,p,q,out,sum; };
    Graph &a;
    int n;
    vector<int> cell;
    vector<Cell> all;
    Scheduler(Graph &a):a(a),n(a.g.size()),cell(n) {}
    void recognize(){
        auto &g=a.g;
        vector<int> sums(n);
        for(int i=a.B;i<n;i++)if(g[i].s==X)sums[g[i].a>>1]=i;
        all.reserve(n/6);all.push_back({});
        for(int i=a.B;i<n;i++){
            auto [u,v,s]=g[i];
            if(s!=A||!(u&1)||!(v&1))continue;
            u>>=1;v>>=1;
            if(u<a.B||v<a.B||g[u].s!=A||g[v].s!=A)continue;
            int t=g[v].a>>1, c=g[v].b>>1;
            if(t<a.B||g[t].s!=X||g[t].a/2!=g[u].a/2||g[t].b/2!=g[u].b/2)continue;
            int sum=sums[t];
            if(!sum||g[sum].b/2!=c||cell[t]||cell[u]||cell[v]||cell[i]||cell[sum])continue;
            cell[t]=cell[u]=cell[v]=cell[i]=cell[sum]=all.size();
            all.push_back({g[t].a>>1,g[t].b>>1,c,t,u,v,i,sum});
        }
    }
    bool run(int bs) {
        recognize();int count=all.size();
        if(count<n/20)return false;
        vector<int> row(count),prev(count),tail(count);
        for(int k=1;k<count;k++){
            auto &f=all[k];int j=cell[f.c];
            if(j&&all[j].out==f.c)tail[j]=k;
        }
        for(int k=count-1;k>=1;k--){
            if(tail[k])tail[k]=tail[tail[k]];else tail[k]=k;
        }
        for(int k=1;k<count;k++){
            auto &f=all[k];int j=cell[f.x];
            if(j&&tail[j]!=tail[k]&&all[j].sum==f.x&&f.y>=a.B&&a.g[f.y].s==A)prev[tail[k]]=tail[j];
        }
        for(int k=1;k<count;k++)if(tail[k]==k) {
            int h=k;int d=0;
            while(h){h=prev[h];if(++d>100)return false;}
            row[k]=d;
        }
        vector<int> at(n),st;
        st.reserve(n);
        vector<Node> g(a.B);g.reserve(n);
        for(int i=0;i<a.B;i++)at[i]=i+1;
        auto remap=[&](int x){return 2*(at[x>>1]-1)+(x&1);};
        auto emit=[&](int i){
            auto [x,y,s]=a.g[i];
            at[i]=g.size()+1;
            g.push_back({remap(x),remap(y),s<0?s:at[s]-1});
        };
        auto visit=[&](int root){
            st.push_back(root);
            while(!st.empty()){
                int i=st.back();st.pop_back();
                if(i<0){
                    i=-i;
                    if(int k=cell[i]){
                        auto &f=all[k];
                        emit(f.t);emit(f.p);emit(f.q);emit(f.sum);emit(f.out);
                    }else emit(i);
                    continue;
                }
                if(at[i]>0)continue;
                if(at[i]<0)return false;
                st.push_back(-i);
                if(int k=cell[i]){
                    auto &f=all[k];
                    at[f.t]=at[f.p]=at[f.q]=at[f.sum]=at[f.out]=-1;
                    st.push_back(f.y);
                    st.push_back(f.x);st.push_back(f.c);
                    if(tail[k]&&(row[tail[k]]-1)%bs==0&&prev[tail[k]])st.push_back(all[prev[tail[k]]].out);
                }else{
                    auto [x,y,s]=a.g[i];
                    at[i]=-1;
                    if(s>=0)st.push_back(s);
                    st.push_back(y>>1);st.push_back(x>>1);
                }
            }
            return true;
        };
        // Nearby depths tend to reuse the same multiplier intermediates.
        vector<int> depth(n),order=a.d;
        for(int i=a.B;i<n;i++){
            auto [x,y,s]=a.g[i];
            depth[i]=1+max(max(depth[x/2],depth[y/2]),s>=0?depth[s]:0);
        }
        int span=bs==2?64:bs==3?64:128;
        sort(order.begin(),order.end(),[&](int i,int j){
            int p=depth[i/2]/span,q=depth[j/2]/span;
            return p!=q?p<q:i>j;
        });
        for(int i:order)if(!visit(i/2))return false;
        for(int i:a.out)if(!visit(i/2))return false;
        for(int &i:a.d)i=remap(i);
        for(int &i:a.out)i=remap(i);
        a.g.swap(g);
        return true;
    }
};
void sink(Graph &a,ReadTrees &r) {
    int n=a.g.size();
    vector<int> mp(n,-1),stack,where(a.B,-1);
    vector<Node> g(a.B);g.reserve(n);where.reserve(n);
    for(int i=0;i<a.B;i++)mp[i]=i;
    auto fix=[&](int x){return mp[x/2]*2+(x&1);};
    auto visit=[&](int k){
        stack.push_back(k);
        while(!stack.empty()) {
            int j=stack.back();stack.pop_back();
            if(j<0){
                auto [x,y,s]=a.g[-j];
                mp[-j]=g.size(); g.push_back({fix(x),fix(y),s<0?s:mp[s]});where.push_back(-1);
            }else if(mp[j]<0){
                if(r.where[j]>=0){
                    mp[j]=g.size();g.push_back({0,0,A});where.push_back(r.where[j]);continue;
                }
                stack.push_back(-j);
                auto [x,y,s]=a.g[j];x>>=1;y>>=1;
                if(s>=0&&mp[s]<0)stack.push_back(s);
                if(mp[y]<0)stack.push_back(y);
                if(mp[x]<0)stack.push_back(x);
            }
        }
    };
    for(int i:a.d)visit(i/2);
    for(int i:a.out)visit(i/2);
    for(int &i:a.d)i=fix(i);
    for(int &i:a.out)i=fix(i);
    a.g.swap(g);r.where.swap(where);
}
static void shareDecoder(Graph& a, ReadTrees &r){
    vector<int> ids(a.g.size()),tab(1<<16,-1);
    for(int i=0;i<a.B;i++)ids[i]=2*i;
    auto get=[&](int x){return ids[x/2]^(x&1);};
    for(int i=a.B;i<(int)a.g.size();i++){
        auto [x,y,s]=a.g[i];
        ids[i]=i*2;
        if(r.where[i]>=0)continue;
        x=get(x);y=get(y);
        if(s>=0)s=ids[s]/2;
        if((x>>1)==(y>>1)||s==x/2||s==y/2)return;
        a.g[i]={x,y,s};
        if(s==A){
            int &pos=tab[((unsigned)x*0xc18179a3u+(unsigned)y*0x9e3779b1u)>>16];
            if(pos>=0&&a.g[pos].a==x&&a.g[pos].b==y)ids[i]=pos*2;
            else pos=i;
        }
    }
    for(int &x:a.out)x=get(x);
    for(int &x:a.d)x=get(x);
}
static void orderFF(Graph &a,int first) {
    int f=a.d.size();
    vector<int> idx(f),to(a.B);
    int b=a.B-f;
    for(int i=0;i<f;i++)idx[i]=i;
    sort(idx.begin()+first,idx.end(),[&](int i,int j){return a.d[i]<a.d[j];});
    for(int i=0;i<b;i++)to[i]=i;
    for(int i=0;i<f;i++)to[b+idx[i]]=b+i;
    auto fix=[&](int&x){if(x<2*a.B)x=2*to[x>>1]+(x&1);};
    for(int i=a.B;i<(int)a.g.size();i++) {
        auto &[x,y,s]=a.g[i];fix(x);fix(y);if(s>=0&&s<a.B)s=to[s];
    }
    vector<int> d(f);
    for(int i=0;i<f;i++){d[i]=a.d[idx[i]];fix(d[i]);}
    for(int& x:a.out)fix(x);
    a.d.swap(d);
}
}

vector<U> simulate(const Circuit& c) {

    Graph a(c);
    if(c.G<2000)return generic(c,a);
    bool arithmetic=count(c.type.begin(),c.type.end(),uint8_t(1))>70000;
    if(arithmetic){
        int zeros=count(c.in0.begin(),c.in0.end(),0)+count(c.in1.begin(),c.in1.end(),0);
        Scheduler(a).run(zeros>1200?2:zeros<300?5:3);
    }
    if(c.F>=4096)orderFF(a,count(c.type.begin(),c.type.end(),uint8_t(7))>200000?4096:0);
    ReadTrees trees;trees.find(c,a);

    if(!trees.ports.empty()){
        sink(a,trees);shareDecoder(a,trees);
    }
    Writes w;w.prepare(a,trees);
    Code z(128*(a.g.size()+c.O+c.F)+4096);
    if(z.base==MAP_FAILED)return generic(c,Graph(c));
    int size,parity;
    {
        Compiler cc(a,z);
        size=cc.generate(trees,w);parity=cc.parity;

    }
    if(!z.finish())return generic(c,Graph(c));
    vector<U> ans(c.M);
    int workers=trees.R==256?8:trees.R?6:z.p-z.base>5000000?4:a.g.size()<370000?8:arithmetic&&z.p-z.base>3270000?4:6;
    #pragma omp parallel for schedule(static) num_threads(workers)
    for(int start=0;start<c.M;start+=256){
        unique_ptr<V[]> data(new V[size+2*(c.I+c.O+1)+4]);
        V *p=data.get()+((uintptr_t(data.get())>>5)&1),*q=p+a.B+c.O,*tmp=q+a.B+c.O+parity;
        q[0].x=_mm256_setzero_si256();
        memset(p,0,a.B*sizeof(V));
        Batch batch(c.seed,start);
        for(int t=0;t<c.T;t++) {
            batch.input(p+1,c.I,t);
            trees.execute(p,tmp+a.g.size());
            z.run(tmp,p,q+c.I+1);
            if(w.P){
                if(w.W==16)w.apply<16>(tmp,p+c.I+1,q+c.I+1);
                if(w.W==32)w.apply<32>(tmp,p+c.I+1,q+c.I+1);
                if(w.W==64)w.apply<64>(tmp,p+c.I+1,q+c.I+1);
                z.run2(tmp,p,q+c.I+1);
            }
            batch.output(q+a.B,c.O,t);
            swap(p,q);
        }
        copy_n(batch.res,min(c.M-start,256),ans.begin()+start);
    }
    return ans;
}
