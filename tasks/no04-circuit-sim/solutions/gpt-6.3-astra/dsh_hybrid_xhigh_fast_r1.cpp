#include <cstdint>
#include <vector>
#include <algorithm>
#include <memory>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <omp.h>
struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};
namespace {
using std::vector;
using U=uint64_t;
using V=__m256i;
constexpr U step=0x9E3779B97F4A7C15ULL;
inline U mix(U x){
    U z=x+step;
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;
    z=(z^(z>>27))*0x94D049BB133111EBULL;
    return z^(z>>31);
}

// Inversions travel on the edges. All binary functions reduce to these four.
enum { And=0xdb, Or=0xeb, Xor=0xef, AndN=0xdf, Mux=0x100, MuxN=0x101 };
struct Gate{int a,b,c,op;};
struct Net{
    int B,N;
    vector<Gate> g;
    struct Store{int pos,link;};
    vector<Store> st;
    vector<int> head;
    vector<int> cache;
    bool narrow=false;
    // In x AND y, evaluate an immediate occurrence of x inside y at x=1.
    int restrictEdge(int x,int y){
        auto [a,b,c,t]=g[y>>1];
        if(c||!t)return y;
        int p=x>>1;
        if(a!=p&&b!=p)return y;
        int u=(a==p?b:a)*2;
        int v=(x&1)^1;
        if(t==AndN){if(p==a)v^=1;else u^=1;}
        int r=t==Xor?u^v:t==Or?(v?1:u):(v?u:0);
        return r^(y&1);
    }
    int add(int a,int b,int c,int op,int sign){
        if(!cache.empty()&&!c){
            int x=a>>1,y=b>>1;
            if(op!=AndN&&x>y)std::swap(x,y);
            unsigned key=(x*2246822519u+y*3266489917u+op*2654435761u)>>16;
            int j=cache[key];
            if(j&&g[j].op==op&&g[j].a==x&&g[j].b==y)return 2*j+sign;
            cache[key]=N;a=x*2;b=y*2;
        }
        if(N==(int)g.size()){g.resize(2*N);head.resize(g.size());}
        g[N]={a>>1,b>>1,c>>1,op};return (N++<<1)|sign;
    }
    int binary(int x,int y,int t){
        int sign=(t>=3);if(sign)t-=3;
        if(t==2){
            if(x<2)return y^x^sign;
            if(y<2)return x^y^sign;
            sign^=(x^y)&1;
            if((x>>1)==(y>>1))return sign;
            if(narrow){auto [a,b,c,t]=g[std::max(x,y)>>1];int p=std::min(x,y)>>1;if(t==Xor&&(p==a||p==b))return ((a^b^p)<<1)|sign;}
            return add(x,y,0,Xor,sign);
        }
        if(t==1){sign^=1;x^=1;y^=1;}
        if(narrow){
            for(int j=0;j<3&&x>=2&&y>=2;j++){
                if(x>y)std::swap(x,y);
                int z=restrictEdge(x,y);if(z==y)break;y=z;
            }
        }
        if(x<2)return (x?y:0)^sign;
        if(y<2)return (y?x:0)^sign;
        if(x==y)return x^sign;
        if((x^y)==1)return sign;
        if((x&y)&1)return add(x,y,0,Or,sign^1);
        if(y&1)std::swap(x,y);
        return add(x,y,0,(x&1)?AndN:And,sign);
    }
    int mux(int s,int x,int y){
        if(s<2)return s?y:x;
        if(x==y)return x;
        if((x^y)==1)return binary(x,s,2);
        if(s&1){std::swap(x,y);s^=1;}
        if((x>>1)==(s>>1))x&=1;
        if((y>>1)==(s>>1))y=(y&1)^1;
        if(x<2)return x?binary(s^1,y,1):binary(s,y,0);
        if(y<2)return y?binary(s,x,1):binary(s^1,x,0);
        return add(s,x,y,Mux+((x^y)&1),x&1);
    }
    // Collapse matched ripple carry chains into scheduling units. The gates in
    // each unit retain all their intermediate values for any other consumers.
    struct Block{
        int start,end,w;
        vector<int> inputs;
        bool complete=false;
        int offset()const{return complete?w+2:2*w;}
        int height()const{return inputs.size()-offset();}
    };
    vector<Block> blocks;
    void rows(){
        int ors=0;for(int i=B;i<N;i++)ors+=g[i].op==Or;
        if(ors<60000)return;
        vector<int> sum(N),carry(N),prev(N),succ(N),group(N),links(N),first(N);
        for(int i=B;i<N;i++)if(g[i].op==Xor)sum[g[i].a]=i;
        int cells=0;
        for(int i=B;i<N;i++){
            auto [a,b,d,t]=g[i];if(t!=Or||g[a].op!=And||g[b].op!=And)continue;
            int p=g[b].a,c=g[b].b;
            if(g[p].op!=Xor||g[p].a!=g[a].a||g[p].b!=g[a].b)continue;
            int s=sum[p];if(!s||g[s].b!=c)continue;
            carry[i]=s;cells++;
            if(carry[c]&&!succ[c])prev[i]=c,succ[c]=i;
        }
        if(cells<30000)return;
        bool bad=false;
        for(int i=B;i<N;i++)if(carry[i]&&!prev[i]){
            int v=g[g[g[i].a].b].b,count=0;
            for(int j=i;j;j=succ[j]){int y=g[g[j].a].b;if(g[y].op!=And||g[y].b!=v){count=0;break;}count++;}
            if(count<4)continue;
            int *ptr=&first[i];
            auto add1=[&](int x){if(group[x]){bad=true;return;}group[x]=i;*ptr=x;ptr=&links[x];};
            auto pp=[&](int x){if(g[x].op==And&&g[x].b==v&&!group[x])add1(x);};
            int init=g[g[i].b].b;
            if(g[init].op==And&&!group[init]){
                pp(g[init].b);add1(init);
                int z=sum[g[init].a];if(z&&g[z].b==g[init].b&&!group[z])add1(z);
            }
            for(int j=i;j;j=succ[j]){
                int a=g[j].a,b=g[j].b,p=g[b].a;
                pp(g[a].b);add1(a);add1(p);add1(b);add1(carry[j]);add1(j);
            }
        }
        if(bad)return;
        vector<int> parent(N),kid(N),width=std::move(sum);
        std::fill(width.begin(),width.end(),0);
        for(int i=B;i<N;i++)if(first[i]){
            int j=first[i],w=1;
            for(int z=i;z;z=succ[z])w++;
            if(w!=8&&w!=16&&w!=32)continue;
            if(g[j].op!=And||links[j]!=g[g[i].b].b||g[links[j]].b!=j)continue;
            int v=g[j].b;bool ok=true;
            int ha=links[links[j]];
            if(g[ha].op!=Xor||g[ha].a!=g[links[j]].a||g[ha].b!=j)continue;
            int y=links[ha];
            for(int k=i;k;k=succ[k]){
                if(!y||g[y].op!=And||g[y].b!=v||y!=g[g[k].a].b||links[y]!=g[k].a){ok=false;break;}
                y=links[k];
            }
            if(ok&&!y)width[i]=w;
        }
        for(int i=B;i<N;i++)if(int w=width[i]){
            int x0=g[links[first[i]]].a,pr=group[x0];
            if(width[pr]!=w||carry[pr]!=x0||kid[pr]||g[first[i]].a!=g[first[pr]].a)continue;
            bool ok=true;
            for(int j=i,k=pr;j;j=succ[j],k=succ[k]){
                if(!k||g[g[j].a].a!=(succ[k]?carry[succ[k]]:k)||g[g[g[j].a].b].a!=g[g[g[k].a].b].a){ok=false;break;}
            }
            if(ok){kid[pr]=i;parent[i]=pr;}
        }
        auto startProduct=[&](Block&t,int i){
            int w=t.w,pr=group[t.inputs[w]];
            if(!pr||pr==i||!first[pr]||carry[pr]!=t.inputs[w]||prev[pr]||width[pr])return;
            int pp1=first[pr],ci=links[pp1],ha=links[ci];
            if(g[pp1].op!=And||g[pp1].a!=t.inputs[0]||g[ci].op!=And||g[ci].b!=pp1||
               g[ha].op!=Xor||g[ha].a!=g[ci].a||g[ha].b!=pp1||ci!=g[g[pr].b].b)return;
            int pp0=g[ci].a,lo=g[pp0].b,hi=g[pp1].b;
            if(g[pp0].op!=And||g[pp0].a!=t.inputs[1]||group[pp0])return;
            int extra[36]={pp0},z=pr,y=links[ha],last=0;
            for(int k=1;k<w-1;k++){
                if(!z||t.inputs[w+k-1]!=carry[z])return;
                int x=g[g[z].a].a;extra[k]=x;
                if(g[x].op!=And||g[x].a!=t.inputs[k+1]||g[x].b!=lo||group[x])return;
                if(g[y].op!=And||g[y].a!=t.inputs[k]||g[y].b!=hi||y!=g[g[z].a].b||links[y]!=g[z].a)return;
                last=z;z=succ[z];y=links[last];
            }
            if(z||y)return;
            int high=t.inputs[2*w-2],fin=t.inputs[2*w-1];
            if(g[high].op!=Xor||g[fin].op!=And||g[high].a!=g[fin].a||g[high].b!=g[fin].b)return;
            int p=g[high].a==last?g[high].b:g[high].a;
            if((g[high].a!=last&&g[high].b!=last)||g[p].op!=And||g[p].a!=t.inputs[w-1]||g[p].b!=hi)return;
            extra[w-1]=p;extra[w]=high;extra[w+1]=fin;
            for(int j=0;j<w+2;j++){
                if(group[extra[j]])return;
                for(int k=0;k<j;k++)if(extra[k]==extra[j])return;
            }
            for(int j=0;j<w+2;j++)group[extra[j]]=i;
            for(int j=0;j<w-2;j++)links[extra[j]]=extra[j+1];
            links[extra[w-2]]=pp1;
            for(int j=pp1;j;j=links[j])group[j]=i;
            links[last]=p;links[p]=high;links[high]=fin;links[fin]=first[i];
            t.start=first[i]=pp0;t.complete=true;t.inputs.resize(w+2);t.inputs[w]=lo;t.inputs[w+1]=hi;
        };
        vector<Block> plans;
        for(int i=B;i<N;i++)if(kid[i]&&!parent[i]){
            Block t{first[i],0,width[i],{}};int w=t.w;t.inputs.resize(2*w);
            t.inputs[0]=g[first[i]].a;t.inputs[w]=g[links[first[i]]].a;
            int l=1;
            for(int j=i;j;j=succ[j],l++){t.inputs[l]=g[g[g[j].a].b].a;t.inputs[w+l]=g[g[j].a].a;}
            startProduct(t,i);
            int last=0;
            for(int z=i;z;z=kid[z]){
                t.inputs.push_back(g[z==i?g[g[i].a].b:first[z]].b);
                if(last)links[last]=first[z];
                for(int j=first[z];j;j=links[j]){group[j]=i;last=j;}
            }
            t.end=last;plans.push_back(std::move(t));
        }
        for(int i=B;i<N;i++)if(!group[i])group[i]=first[i]=i;
        vector<int> newid=std::move(parent),stack;
        std::fill(newid.begin(),newid.end(),0);
        vector<Gate> out(N);vector<int> h(N);
        for(int i=0;i<B;i++)newid[i]=i,h[i]=head[i];
        int pos=B;
        vector<int> resume=std::move(kid);
        std::fill(resume.begin(),resume.end(),0);
        for(int id=B;id<N;id++)if(!newid[id]){
            int i=group[id];
            while(true){
                if(newid[i]<0)return;
                int dep=0;
                for(int j=resume[i]?resume[i]:first[i];j;j=links[j]){
                    resume[i]=j;
                    auto [a,b,c,t]=g[j];
                    if(group[a]&&group[a]!=i&&newid[a]<=0){dep=group[a];break;}
                    if(group[b]&&group[b]!=i&&newid[b]<=0){dep=group[b];break;}
                    if(group[c]&&group[c]!=i&&newid[c]<=0){dep=group[c];break;}
                }
                if(dep){newid[i]=-1;stack.push_back(i);i=dep;continue;}
                for(int j=first[i];j;j=links[j]){
                    auto [a,b,c,t]=g[j];
                    if(newid[a]<=0||newid[b]<=0||(c&&newid[c]<=0))return;
                    out[pos]={newid[a],newid[b],newid[c],t};h[pos]=head[j];newid[j]=pos++;
                }
                if(stack.empty())break;
                i=stack.back();stack.pop_back();newid[i]=0;
            }
        }
        if(pos!=N)return;
        for(auto& t:plans){
            t.start=newid[t.start];t.end=newid[t.end]+1;
            if(t.end-t.start!=(6*t.w-3)*t.height()+(t.complete?7*t.w-7:0))continue;
            bool ok=true;
            for(auto& x:t.inputs){x=newid[x];if(x>=t.start)ok=false;}
            if(ok)blocks.push_back(std::move(t));
        }
        g.swap(out);head.swap(h);
    }
    // Keep a block intact but consume its products at the first available bucket.
    void retime(int chunk){
        if(blocks.empty())return;
        vector<int> time(N),id(N),mark(N);
        for(auto &t:blocks)mark[t.start]=t.end;
        for(int i=B;i<N;i++){
            if(mark[i]){
                for(int j=i;j<mark[i];j++)time[j]=mark[i];
                i=mark[i]-1;
            }else{
                auto [a,b,c,op]=g[i];time[i]=std::max({time[a],time[b],time[c]});
            }
        }
        int shift=__builtin_ctz(chunk);vector<int> counts((N>>shift)+1);
        for(int i=B;i<N;i++)counts[time[i]>>shift]++;
        int p=B;for(auto &x:counts){int s=x;x=p;p+=s;}
        for(int i=0;i<B;i++)id[i]=i;
        for(int i=B;i<N;i++)id[i]=counts[time[i]>>shift]++;
        vector<Gate> out(N);vector<int> h(N);
        for(int i=0;i<N;i++){
            auto [a,b,c,op]=g[i];out[id[i]]={id[a],id[b],id[c],op};h[id[i]]=head[i];
        }
        for(auto &t:blocks){t.start=id[t.start];t.end=id[t.end-1]+1;for(int &x:t.inputs)x=id[x];}
        g.swap(out);head.swap(h);
    }
    // Estimates only choose cuts. Ternary simulation proves each result.
    // If any lane is unknown, the entire cycle is recomputed without cuts.
    // Only the speculative pass needs extra room for the validity circuit.
    Net(const Net &base,float tol):B(base.B),N(base.N),st(base.st){
        g.reserve(N+N/8);head.reserve(N+N/8);
        g.assign(base.g.begin(),base.g.begin()+N);
        head.assign(base.head.begin(),base.head.begin()+N);
        int oldN=N,cut=N-N*9/100;
        vector<float> q(N,.5f),need(N,0);q[0]=0;
        auto probxor=[](float x,float y){return x+y-2*x*y;};
        for(int i=B;i<N;i++){
            auto [a,b,c,t]=g[i];float x=q[a],y=q[b],z=q[c];
            switch(t){
            case And:q[i]=x*y;break;case AndN:q[i]=(1-x)*y;break;
            case Or:q[i]=x+y-x*y;break;case Xor:q[i]=probxor(x,y);break;
            default:q[i]=y*(1-x)+x*(t==Mux?z:1-z);break;
            }
        }
        for(int i=N-1;i>=cut;i--){
            if(head[i])need[i]=1;
            if(need[i]<tol)continue;
            auto [a,b,c,t]=g[i];float x=q[a],y=q[b],z=q[c];
            auto edge=[&](int v,float f){if(v>=cut)need[v]=std::max(need[v],need[i]*std::max(.025f,f));};
            switch(t){
            case And:edge(a,y);edge(b,x);break;
            case AndN:edge(a,y);edge(b,1-x);break;
            case Or:edge(a,1-y);edge(b,1-x);break;
            case Xor:edge(a,1);edge(b,1);break;
            default:edge(a,probxor(y,t==Mux?z:1-z));edge(b,1-x);edge(c,x);break;
            }
        }
        vector<int> val(oldN-cut,0),unc(oldN-cut,1);
        auto value=[&](int j){return j<cut?j*2:val[j-cut];};
        auto un=[&](int j){return j<cut?0:unc[j-cut];};
        vector<Gate> tail(g.begin()+cut,g.end());vector<int> heads(head.begin()+cut,head.end());
        head.resize(cut);head.resize(cut+2*tail.size());g.resize(head.size());N=cut;
        int invalid=0;
        auto O=[&](int x,int y){return binary(x,y,1);};
        auto A=[&](int x,int y){return binary(x,y,0);};
        auto X=[&](int x,int y){return binary(x,y,2);};
        for(int j=0;j<(int)tail.size();j++)if(need[j+cut]>=tol){
            auto [a,b,c,t]=tail[j];
            int x=value(a),y=value(b),z=value(c),u=un(a),v=un(b),w=un(c);
            int r=0,d=0;
            if(t==Xor){r=X(x,y);d=O(u,v);}
            else if(!c){
                if(t==AndN)x^=1;
                int inv=t==Or;x^=inv;y^=inv;
                r=A(x,y)^inv;
                d=O(O(A(u,v),A(x,v)),A(u,y));
            }else{
                z^=t==MuxN;
                r=mux(x,y,z);
                d=mux(x,v,w);
                if(u)d=O(d,A(u,O(X(y,z),O(v,w))));
            }
            if(heads[j]){
                invalid=O(invalid,d);d=0;
                for(int h=heads[j];h;){int l=st[h].link;st[h].pos^=r&1;st[h].link=head[r>>1];head[r>>1]=h;h=l;}
            }
            val[j]=r;unc[j]=d;
        }
        st.push_back({(B+64)*2+(invalid&1),head[invalid>>1]});head[invalid>>1]=st.size()-1;
        g.resize(N);head.resize(N);
    }
    Net(const Circuit &c):B(2+c.I+c.F),N(B),g(B+c.G),st(1),head(B+c.G){
        // The sign bit distinguishes an encoded vertex from a translated literal.
        // Each input signal fits in 19 bits.
        constexpr int M=(1<<19)-1;
        if(c.G>100000){
            int same=0,mux=0;
            for(int i=0;i<10000;i++){same+=c.in0[i]==c.in1[i];mux+=c.type[i]==7;}
            narrow=same>300;
            if(narrow||mux>5000)cache.resize(65536);
        }
        std::unique_ptr<U[]> raw(new U[g.size()]);
        for(int i=0;i<B;i++)raw[i]=i==1?1:i*2;
        for(int i=0;i<c.G;i++)raw[B+i]=(U(1)<<63)|(U(c.type[i])<<57)|c.in0[i]|
            (U(std::max(0,c.in1[i]))<<19)|(U(std::max(0,c.in2[i]))<<38);
        std::unique_ptr<int[]> stack(new int[c.G+1]);
        auto output=[&](int u,int dest){
            int i=u,sp=0;
            while(true){
                U w=raw[i];
                if(w>>63){
                    int a=w&M,b=(w>>19)&M,d=(w>>38)&M,t=(w>>57)&7;
                    U x=raw[a],y=raw[b],z=raw[d];
                    if((x|y|z)>>63){stack[sp++]=i;i=x>>63?a:y>>63?b:d;continue;}
                    raw[i]=t==6?(int(x)^1):t==7?mux(x,y,z):binary(x,y,t);
                }
                if(!sp)break;
                i=stack[--sp];
            }
            int lit=raw[u];
            int &h=head[lit>>1]; st.push_back({dest*2+(lit&1),h});h=(int)st.size()-1;
        };
        for(int i=0;i<c.O;i++)output(c.out[i],B+i);
        for(int i=0;i<c.F;i++)output(c.d[i],2+c.I+i);
        g.resize(N);
    }
};

// Encode VEX.256.66.0F integer operations. The three address bases are
// current inputs/state, next state/outputs and reusable spill slots.
struct Code {
    using Func=void(*)(V*,V*,V*);
    static constexpr int In=7,Out=6,Tmp=2;
    size_t cap;uint8_t *base,*p;
    Code(size_t n):cap(n),base((uint8_t*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0)),p(base){if(base!=MAP_FAILED)madvise(base,n,MADV_HUGEPAGE); }
    ~Code(){if(base!=MAP_FAILED)munmap(base,cap);}
    Func finish(){
        if(base==MAP_FAILED)return nullptr;
        *p++=0xc5;*p++=0xf8;*p++=0x77;*p++=0xc3;
        if(mprotect(base,cap,PROT_READ|PROT_EXEC))return nullptr;
        return reinterpret_cast<Func>(base);
    }
    void mem(int op,int r,int s,int b,int off){
        *p++=0xc5;*p++=(~r&8)*16+(~s&15)*8+5;*p++=op;
        int mr=(r&7)*8+b;
        if(off==0)*p++=mr;
        else if(off>=-128&&off<128){*p++=0x40+mr;*p++=off;}
        else{*p++=0x80+mr;memcpy(p,&off,4);p+=4;}
    }
    void rr(int op,int r,int s,int t){
        if(t>=8&&s<8&&(op==And||op==Or||op==Xor))std::swap(s,t);
        if(t>=8){*p++=0xc4;*p++=(~r&8)*16+0x41;*p++=(~s&15)*8+5;}
        else{*p++=0xc5;*p++=(~r&8)*16+(~s&15)*8+5;}
        *p++=op;*p++=0xc0+(r&7)*8+(t&7);
    }
};
struct Compiler:Code{
    static constexpr int R=15;
    struct Loc {int reg=-1,slot=-1;};
    int B,slots=0,freeMask=(1<<R)-1;
    vector<int> avail;
    vector<Loc> loc;
    int owner[R],until[R];
    int hot=0,hused=0,cur=0;
    vector<int> final;
    unsigned long long freeHot[8]={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull};
    unsigned freeBanks=255;
    struct Addr {int base,sc;};
    Addr addr[64];
    void prologue(){
        *p++=0x53;*p++=0x55;
        for(int i=5;i<8;i++){*p++=0x41;*p++=0x50+i;}
        *p++=0xbb;disp(1024);
        for(auto& a:addr)a={-1,-1};
        for(int j=0;j<11;j++){
            constexpr int low[]={2,0,1,5};
            int b=j<4?low[j]:j<=7?j+4:j+5;
            int o=j<4?j:j<8?j+8:j+12;
            if(o){*p++=b<8?0x48:0x4c;*p++=0x8d;*p++=0x82+8*(b&7);disp(o*256);}
            addr[o]={b,-1};
            for(int k=0;k<4;k++)if(addr[o+(4<<k)].base<0)addr[o+(4<<k)]={b,k};
        }
    }
    void epilogue(){
        for(int i=7;i>=5;i--){*p++=0x41;*p++=0x58+i;}
        *p++=0x5d;*p++=0x5b;
    }
    void spillop(int op,int r,int s,int slot){
        if(!hot||slot>=hot){mem(op,r,s,Tmp,(slot-4)*32);return;}
        auto [b,sc]=addr[slot>>3];
        if(b<0){mem(op,r,s,Tmp,(slot-4)*32);return;}
        if(b>=8){*p++=0xc4;*p++=(~r&8)*16+0x41;*p++=(~s&15)*8+5;}
        else{*p++=0xc5;*p++=(~r&8)*16+(~s&15)*8+5;}
        *p++=op;
        int x=((slot&7)-4)*32;
        int mode=x||(b&7)==5?64:0;
        *p++=mode+8*(r&7)+(sc==-1?(b&7):4);
        if(sc!=-1)*p++=64*sc+24+(b&7);
        if(mode)*p++=x;
    }
    // Keep near consumers in registers. Spill the most distant next use.
    int take(int except=-1){
        if(freeMask){int r=__builtin_ctz(freeMask);freeMask^=1<<r;return r;}
        int r=except==0?1:0;
        for(int i=1;i<R;i++)if(i!=except&&until[i]>until[r])r=i;
        int x=owner[r];auto &l=loc[x];l.reg=-1;
        if(x>=B&&l.slot<0){
            if(hot&&final[x]-cur<2000&&freeBanks){
                int k=__builtin_ctz(freeBanks),v=__builtin_ctzll(freeHot[k]);
                l.slot=k*64+v;
                freeHot[k]&=freeHot[k]-1;if(!freeHot[k])freeBanks^=1<<k;
                hused=std::max(hused,l.slot+1);
            }else if(avail.empty())l.slot=slots++;
            else{l.slot=avail.back();avail.pop_back();}
            spillop(0x7f,r,0,l.slot);
        }
        return r;
    }
    int stride=0;
    int address(int x) const{
        if(!stride||x<66||x>=4162)return x*32;
        int i=x-66;
        return 32*(66+(i%stride)*(4096/stride)+i/stride);
    }
    void op(int t,int r,int s,int x){
        auto l=loc[x];
        if(l.reg>=0)rr(t,r,s,l.reg);
        else if(x<B)mem(t,r,s,In,address(x));
        else spillop(t,r,s,l.slot);
    }
    int load(int x,int except=-1){
        if(loc[x].reg>=0)return loc[x].reg;
        int r=take(except);op(0x6f,r,0,x);loc[x].reg=r;owner[r]=x;until[r]=0;return r;
    }
    void consume(int x,int next){
        int r=loc[x].reg;if(r<0)return;
        if(next)until[r]=next;
        else freeMask|=1<<r;
    }
    void done(int x,int next){
        if(!next&&loc[x].slot>=0){
            int xslot=loc[x].slot;
            if(xslot<hot){int k=xslot>>6;freeHot[k]|=1ull<<(xslot&63);freeBanks|=1<<k;}
            else avail.push_back(xslot);
        }
    }
    void stores(const Net& n,int i,int r){
        for(int h=n.head[i];h;){auto [pos,link]=n.st[h];h=link;
            int v=r;if(pos&1){mem(Xor,R,r,In,32);v=R;}
            mem(0x7f,v,0,Out,address(pos>>1));
        }
    }
    struct ReadTree{int root,height,stride,first,sel[9];};
    vector<ReadTree> trees;
    vector<unsigned char> removed;
    void extract(const Net& n){
        removed.resize(n.N);
        if(n.N<100000||std::count_if(n.g.begin()+B,n.g.end(),[](Gate g){return g.op==Mux;})<100000)return;
        vector<unsigned char> height(n.N);
        for(int i=B;i<n.N;i++){
            auto [a,b,c,t]=n.g[i];
            if(t!=Mux||a>=B||height[b]!=height[c])continue;
            int h=height[i]=height[b]+1;
            if(h<6||h>8)continue;
            ReadTree tr{i,h,4096>>h,0,{}};
            int x=i;
            for(int k=h;k&&x>=B;k--){tr.sel[k]=n.g[x].a;x=n.g[x].b;}
            if(x<66||x>=66+tr.stride||(stride&&stride!=tr.stride))continue;
            tr.first=x;
            auto verify=[&](auto&& self,int j,int d,int start)->bool{
                if(!d)return j==start&&j<B;
                if(j<B||removed[j])return false;
                auto [s,u,v,t]=n.g[j];
                return t==Mux&&s==tr.sel[d]&&self(self,u,d-1,start)&&self(self,v,d-1,start+(tr.stride<<(d-1)));
            };
            if(!verify(verify,i,h,x))continue;
            auto mark=[&](auto&& self,int j)->void{
                if(j>=B){removed[j]=1;self(self,n.g[j].b);self(self,n.g[j].c);}
            };
            stride=tr.stride;mark(mark,i);trees.push_back(tr);
        }
    }
    void disp(int x){memcpy(p,&x,4);p+=4;}
    void call(uint8_t *fn){*p++=0xe8;disp(fn-p-4);}
    // Reuse a mux-tree body with FFs in bit-major order. Copy only its live
    // intermediate outputs to long-lived slots.
    void kernels(const Net &n,const vector<Gate>&use){
        if(trees.empty())return;std::sort(trees.begin(),trees.end(),[](const ReadTree&a,const ReadTree&b){return a.first<b.first;});
        int h=trees.front().height;
        int tab=slots;slots+=(1<<h);
        *p++=0xe9;auto skip=p;disp(0);
        auto sub=p;
        int seq=0;
        auto read=[&](auto&& self,int d,int first)->void{
            int k=7+d;
            if(d==8)mem(0x7f,7,0,Tmp,(tab+(1<<h)-5)*32);
            if(d==1){mem(AndN,k,0,0,first*32);mem(And,7,0,0,(first+1)*32);}
            else{
                self(self,d-1,first);rr(0x6f,k,0,k-1);
                self(self,d-1,first+(1<<(d-1)));
                if(d==8)mem(0x6f,7,0,Tmp,(tab+(1<<h)-5)*32);
                rr(AndN,k,d-1,k);rr(And,7,d-1,k-1);
            }
            rr(Or,k,k,7);
            mem(0x7f,k,0,Tmp,(seq++ + tab-4)*32);
        };
        read(read,h,0);*p++=0xc3;
        int delta=p-skip-4;memcpy(skip,&delta,4);
        for(auto &tr:trees){
            for(int j=0;j<h;j++)mem(0x6f,j,0,In,address(tr.sel[j+1]));
            *p++=0x48;*p++=0x8d;*p++=0x87;disp(address(tr.first));call(sub);
            seq=0;
            auto gen=[&](auto&& self,int i)->void{
                if(i<B)return;
                self(self,n.g[i].b);self(self,n.g[i].c);
                int j=seq++;
                if(!use[i].op&&!n.head[i])return;
                int r=j%8;
                mem(0x6f,r,0,Tmp,(j+tab-4)*32);
                if(use[i].op){loc[i].slot=slots++;mem(0x7f,r,0,Tmp,(loc[i].slot-4)*32);}
                stores(n,i,r);
            };
            gen(gen,tr.root);
        }
    }
    uint8_t *muls[33]={},*initial[33]={};
    // One ripple step per call. The temporary trace preserves every tapped
    // wire in addition to the shifting accumulator.
    void mulsubs(){
        slots=320;
        *p++=0xe9;auto skip=p;disp(0);
        for(int w:{8,16,32}){
            initial[w]=p;
            int slot=64;
            auto save=[&](int r){mem(0x7f,r,0,Tmp,(slot++-4)*32);};
            for(int k=1;k<w;k++){
                mem(And,2+k%8,1,Tmp,(k-4)*32);save(2+k%8);
            }
            for(int k=0;k<w;k++){
                int d=(k&1)?8:2;
                mem(And,d,0,Tmp,(k-4)*32);
                if(k==w-1){
                    rr(Xor,9,8,7);rr(And,10,8,7);save(8);save(9);save(10);
                    mem(0x7f,9,0,Tmp,(w+26)*32);mem(0x7f,10,0,Tmp,(w+27)*32);break;
                }
                mem(0x6f,14,0,Tmp,(k+60)*32);
                rr(And,d+1,14,d);rr(Xor,d+2,14,d);
                if(!k){rr(0x6f,7,0,d+1);save(d);save(d+1);save(d+2);}
                else{
                    int c=(k&1)?7:13;
                    rr(And,d+3,d+2,c);rr(Xor,d+4,d+2,c);rr(Or,d+5,d+1,d+3);
                    for(int j=0;j<6;j++)save(d+j);
                    mem(0x7f,d+4,0,Tmp,(k+27)*32);
                }
            }
            *p++=0xc3;
            muls[w]=p;
            int base=64;
            // Keep both final adders' traces in YMM2..YMM13 across the return.
            auto store=[&](int r){
                int index=base++;
                if(index<64+3+5*(w-3))mem(0x7f,r,0,Tmp,(index-4)*32);
            };
            for(int k=0;k<w;k++){
                int d=(k&1)?8:2;
                mem(And,d,0,Tmp,(k-4)*32);mem(0x6f,14,0,Tmp,(k+28)*32);
                rr(And,d+1,14,d);rr(Xor,d+2,14,d);
                if(!k){rr(0x6f,7,0,d+1);store(d);store(d+1);store(d+2);}
                else{
                    int c=(k&1)?7:13;
                    rr(And,d+3,d+2,c);rr(Xor,d+4,d+2,c);rr(Or,d+5,d+1,d+3);
                    for(int i=0;i<4;i++)store(d+i);
                    mem(0x7f,d+4,0,Tmp,(k+27)*32);
                    store(d+5);
                }
            }
            mem(0x7f,13,0,Tmp,(w+27)*32);*p++=0xc3;
        }
        int delta=p-skip-4;memcpy(skip,&delta,4);
    }
    void block(const Net&n,const vector<Gate>&use,const Net::Block&t){
        for(int j=0;j<R;j++)if(!(freeMask&(1<<j))){
            int x=owner[j];auto& l=loc[x];l.reg=-1;
            if(x>=B&&l.slot<0){
                if(avail.empty())l.slot=slots++;else{l.slot=avail.back();avail.pop_back();}
                mem(0x7f,j,0,Tmp,(l.slot-4)*32);
            }
        }
        freeMask=(1<<R)-1;
        int w=t.w,i=t.start;
        for(int j=0;j<(t.complete?w:2*w);j++){
            op(0x6f,j%8,0,t.inputs[j]);mem(0x7f,j%8,0,Tmp,((j<w?j:j-w+32)-4)*32);
        }
        if(t.complete){
            op(0x6f,1,0,t.inputs[w]);op(0x6f,0,0,t.inputs[w+1]);call(initial[w]);
            for(int k=0;k<7*w-7;k++,i++){
                if(!use[i].op&&!n.head[i])continue;
                int r=i%8;
                mem(0x6f,r,0,Tmp,(k+60)*32);
                if(use[i].op){
                    auto &l=loc[i];
                    if(avail.empty())l.slot=slots++;else{l.slot=avail.back();avail.pop_back();}
                    mem(0x7f,r,0,Tmp,(l.slot-4)*32);
                }
                if(n.head[i])stores(n,i,r);
            }
        }
        for(int h=0;h<t.height();h++){
            op(0x6f,0,0,t.inputs[h+t.offset()]);call(muls[w]);
            int z=64;
            for(int j=0;j<w;j++)for(int k=0;k<(j?6:3);k++,i++){
                int tmp=(j&&k==4)?31+j:z++;
                if(!use[i].op&&!n.head[i])continue;
                int r=j>=w-2?(j==w-2?2:8)+k:i%2;
                if(j<w-2)mem(0x6f,r,0,Tmp,(tmp-4)*32);
                if(use[i].op){
                    auto &l=loc[i];
                    if(avail.empty())l.slot=slots++;else{l.slot=avail.back();avail.pop_back();}
                    mem(0x7f,r,0,Tmp,(l.slot-4)*32);
                }
                if(n.head[i])stores(n,i,r);
            }
        }
    }
    struct Writes{
        int ports=0,last=0;
        vector<int> node,data,sel,release;
    }wr;
    void findWrites(const Net& n){
        if(!stride||B!=8258)return;
        vector<int> end(4096);
        for(int i=B;i<n.N;i++)for(int h=n.head[i];h;h=n.st[h].link){
            int x=(n.st[h].pos>>1)-66;if(x>=0&&x<4096)end[x]=i;
        }
        int ports=0;
        for(int i=end[0];i>=B&&n.g[i].op==Mux;i=n.g[i].b)ports++;
        if(ports<4||ports>32)return;
        Writes w;w.ports=ports;w.node.resize(ports*4096);
        w.sel.resize(ports*(4096/stride));w.data.resize(ports*stride);
        auto mark=removed;
        for(int j=0;j<4096;j++){
            int x=end[j];
            for(int k=ports-1;k>=0;k--){
                if(x<B||mark[x]||n.g[x].op!=Mux)return;
                auto [a,b,c,t]=n.g[x];w.last=std::max(x,w.last);
                int &sel=w.sel[j/stride*ports+k],&dat=w.data[j%stride*ports+k];
                if((sel&&sel!=a)||(dat&&dat!=c))return;
                sel=a;dat=c;mark[x]=2;w.node[j*ports+k]=x;x=b;
            }
            if(x!=66+j)return;
        }
        for(int i=B;i<=w.last;i++){
            auto [a,b,c,t]=n.g[i];
            if(mark[a]==2||mark[c]==2||(mark[i]!=2&&mark[b]==2))return;
        }
        removed.swap(mark);wr=std::move(w);
        slots+=wr.ports*5+(int)wr.data.size();
    }
    void writeKernels(const Net&n,const vector<Gate>&use){
        int P=wr.ports;
        for(int j=0;j<R;j++)if(!(freeMask&(1<<j))){
            int x=owner[j];auto& l=loc[x];l.reg=-1;
            if(x>=B&&l.slot<0){
                if(avail.empty())l.slot=slots++;else{l.slot=avail.back();avail.pop_back();}
                mem(0x7f,j,0,Tmp,(l.slot-4)*32);
            }
        }
        freeMask=(1<<R)-1;
        *p++=0xe9;auto skip=p;disp(0);
        uint8_t* subs[64];
        for(int j=0;j<stride;j+=4){
            subs[j]=p;
            for(int k=0;k<P;k++){
                mem(0x6f,4,0,Tmp,(k-4)*32);
                for(int z=0;z<4;z++){
                    mem(And,5+z,4,Tmp,((5+j+z)*P+k-4)*32);
                    rr(AndN,z,4,z);rr(Or,z,5+z,z);
                    if(k!=P-1)mem(0x7f,z,0,Tmp,(P+k*4+z-4)*32);
                }
            }
            *p++=0xc3;
        }
        int delta=p-skip-4;memcpy(skip,&delta,4);
        for(int j=0;j<(int)wr.data.size();j++){
            op(0x6f,j%8,0,wr.data[j]);mem(0x7f,j%8,0,Tmp,(5*P+j-4)*32);
        }
        for(int i=0;i<4096;i+=stride){
            for(int k=0;k<P;k++){
                op(0x6f,k%8,0,wr.sel[i/stride*P+k]);mem(0x7f,k%8,0,Tmp,(k-4)*32);
            }
            for(int j=0;j<stride;j+=4){
                for(int z=0;z<4;z++)mem(0x6f,z,0,In,address(66+i+j+z));
                call(subs[j]);
                for(int k=0;k<P;k++)for(int z=0;z<4;z++){
                    int x=wr.node[(i+j+z)*P+k];if(!use[x].op&&!n.head[x])continue;
                    int r=z;
                    if(k!=P-1){r+=4;mem(0x6f,r,0,Tmp,(P+k*4+z-4)*32);}
                    if(use[x].op){
                        auto &l=loc[x];
                        if(avail.empty())l.slot=slots++;else{l.slot=avail.back();avail.pop_back();}
                        mem(0x7f,r,0,Tmp,(l.slot-4)*32);
                    }
                    if(n.head[x])stores(n,x,r);
                }
            }
        }
        for(int x:wr.release)done(x,0);
    }
    Compiler(const Net& n,bool compact=true):Code(((64ull*(n.N+n.st.size())+4096+2097151)/2097152)*2097152),B(n.B),loc(n.N){
        if(base==MAP_FAILED)return;
        if(n.blocks.empty()){extract(n);findWrites(n);}else removed.resize(n.N);vector<Gate> use(n.N);if(compact&&trees.empty()&&n.blocks.empty()){slots=hot=512;final.resize(n.N);prologue();}
        vector<int> at(n.N);
        vector<vector<int>> release(n.blocks.size());
        for(int j=0;j<(int)n.blocks.size();j++){
            auto &t=n.blocks[j];at[t.end-1]=at[t.start]=j+1;
        }
        for(int i=n.N-1;i>=B;i--){
            if(i==wr.last){
                for(auto &v:{&wr.sel,&wr.data})for(int x:*v){if(!use[x].op)wr.release.push_back(x);use[x].op=i;}
            }
            if(at[i]){
                int j=at[i]-1;auto &t=n.blocks[j];i=t.start;
                for(int x:t.inputs){if(!use[x].op)release[j].push_back(x);use[x].op=i;}
                continue;
            }
            auto &u=use[i];if(removed[i]||(!u.op&&!n.head[i]))continue;
            auto [a,b,c,t]=n.g[i];
            if(hot){if(!use[a].op)final[a]=i;if(!use[b].op)final[b]=i;if(c&&!use[c].op)final[c]=i;}
            u.a=use[a].op;use[a].op=i;u.b=use[b].op;use[b].op=i;
            if(c){u.c=use[c].op;use[c].op=i;}
        }
        if(!n.blocks.empty())mulsubs();kernels(n,use);
        for(int i=0;i<B;i++)if(n.head[i]){int r=load(i);stores(n,i,r);consume(i,use[i].op);}

        for(int i=B;i<n.N;i++){
            if(at[i]){
                int j=at[i]-1;auto &t=n.blocks[j];block(n,use,t);
                for(int x:release[j])done(x,0);
                i=t.end-1;continue;
            }
            if(i==wr.last)writeKernels(n,use);
            cur=i;auto [na,nb,nc,nu]=use[i];if(removed[i]||(!nu&&!n.head[i]))continue;
            auto [a,b,c,t]=n.g[i];
            int r;
            if(!c){
                if(t!=AndN&&loc[a].reg<0&&loc[b].reg>=0){std::swap(a,b);std::swap(na,nb);}
                int s=load(a);
                consume(a,na);consume(b,nb);
                r=take();op(t,r,s,b);
            }else{
                int s=load(a);
                op(AndN,R,s,b);
                int z=t==MuxN?load(c,s):-1;
                consume(a,na);consume(b,nb);consume(c,nc);
                r=take();
                if(t==Mux)op(And,r,s,c);else rr(AndN,r,z,s);
                rr(Or,r,R,r);done(c,nc);
            }
            done(a,na);done(b,nb);
            if(n.head[i])stores(n,i,r);
            if(nu){loc[i].reg=r;owner[r]=i;until[r]=nu;}
            else freeMask|=1<<r;
        }
        if(hot)epilogue();
    }
};

// Transpose 4 independent 64 x 64 bit matrices.
template<int S> inline void butterfly(V *p,U mask){
    V m=_mm256_set1_epi64x(mask);
    for(int i=0;i<64;i+=2*S)for(int j=i;j<i+S;j++){
        V a=p[j],b=p[j+S];V x=(_mm256_srli_epi64(a,S)^b)&m;
        p[j]=a^_mm256_slli_epi64(x,S);p[j+S]=b^x;
    }
}
inline void transpose(V *p){
    butterfly<1>(p,0x5555555555555555ULL);butterfly<2>(p,0x3333333333333333ULL);
    butterfly<4>(p,0x0f0f0f0f0f0f0f0fULL);butterfly<8>(p,0x00ff00ff00ff00ffULL);
    butterfly<16>(p,0x0000ffff0000ffffULL);butterfly<32>(p,0x00000000ffffffffULL);
}
vector<U> run(const Circuit &c,Code::Func fn,int slots,Code::Func full,int workers){
    int B=2+c.I+c.F;
    vector<U> hash(c.M);
    int groups=(c.M+255)/256;
    int nt=std::min(groups,workers);
    struct alignas(64) Cut { V *buf; int ready; };
    vector<Cut> cut(groups);
    #pragma omp parallel num_threads(nt)
    {
      int id=omp_get_thread_num(),n=omp_get_num_threads();
      int lo=groups*c.T*id/n,hi=groups*c.T*(id+1)/n;
      V *buf=new V[2*(B+65)+slots+4];V *tmp=buf+2*(B+65)+4;
      for(int k=lo/c.T;k*c.T<hi;k++){
        int start=hi<(k+1)*c.T?(k+1)*c.T-hi:0;
        int stop=lo>k*c.T?(k+1)*c.T-lo:c.T;
        V *a=buf,*b=a+B+65;
        alignas(32) U state[256],h[256]={};
        int nout=std::min(256,c.M-256*k);
        if(start){
            while(!__atomic_load_n(&cut[k].ready,__ATOMIC_ACQUIRE))_mm_pause();
            memcpy(a,cut[k].buf,B*sizeof(V));delete[] cut[k].buf;
            std::copy_n(hash.data()+256*k,nout,h);
        }else memset(a,0,B*sizeof(V));
        a[1]=b[1]=_mm256_set1_epi64x(-1);b[0]=_mm256_setzero_si256();
        for(int i=0;i<256;i++)state[i]=mix(c.seed^(k*256+i))+step*start;
        for(int t=start;t<stop;t++){
            for(int i=0;i<256;i+=4){
                a[2+i/4]=_mm256_set_epi64x(mix(state[i+3]),mix(state[i+2]),mix(state[i+1]),mix(state[i]));
                for(int j=0;j<4;j++)state[i+j]+=step;
            }
            transpose(a+2);
            fn(a,b,tmp);
            if(full&&!_mm256_testz_si256(b[B+64],b[B+64])){full(a,b,tmp);}
            transpose(b+B);
            alignas(32) U table[8][256];
            for(int j=0;j<8;j++){
                U *d=table[j];d[0]=0;
                for(int z=0;z<8;z++){
                    U v=mix((U)t*c.O+j*8+z);
                    for(int l=0;l<(1<<z);l++)d[l+(1<<z)]=d[l]^v;
                }
            }
            for(int i=0;i<256;i++){
                U v;memcpy(&v,(const char*)(b+B)+8*i,8);
                U x=0;for(int j=0;j<8;j++)x^=table[j][(v>>(j*8))&255];h[i]^=x;
            }
            std::swap(a,b);
        }
        std::copy_n(h,nout,hash.data()+256*k);
        if(stop<c.T){cut[k].buf=new V[B];memcpy(cut[k].buf,a,B*sizeof(V));__atomic_store_n(&cut[k].ready,1,__ATOMIC_RELEASE);}
      }
      delete[] buf;
    }
    return hash;
}

// Portable bit-parallel evaluation for small instances.
vector<U> simple(const Circuit &c,const Net &n){
    vector<U> result(c.M);
    #pragma omp parallel for if(c.M>512) num_threads(16)
    for(int m=0;m<c.M;m+=64){
        int size=std::min(c.M-m,64);U state[64];
        for(int j=0;j<size;j++)state[j]=mix(c.seed^(m+j));
        vector<U> x(n.N),y(n.B+c.O);
        for(int t=0;t<c.T;t++){
            for(int j=0;j<size;j++){
                U w=mix(state[j]);state[j]+=step;
                for(int i=0;i<c.I;i++)x[i+2]=(x[i+2]<<1)|((w>>i)&1);
            }
            for(int i=0;i<n.N;i++){
                if(i>=n.B){
                    auto [a,b,z,op]=n.g[i];U p=x[a],q=x[b];
                    switch(op){
                    case And:x[i]=p&q;break;case Or:x[i]=p|q;break;
                    case Xor:x[i]=p^q;break;case AndN:x[i]=~p&q;break;
                    default:x[i]=(~p&q)|(p&(op==Mux?x[z]:~x[z]));break;
                    }
                }
                for(int a=n.head[i];a;a=n.st[a].link){int p=n.st[a].pos;y[p>>1]=x[i]^(-U(p&1));}
            }
            for(int i=0;i<c.O;i++){
                U w=y[n.B+i],v=mix((U)t*c.O+i);
                for(int j=0;j<size;j++)if((w>>(size-1-j))&1)result[m+j]^=v;
            }
            std::copy_n(y.data()+c.I+2,c.F,x.data()+c.I+2);
        }
    }
    return result;
}
}
std::vector<uint64_t> simulate(const Circuit &c){
    Net net(c);
    if(c.I!=64||c.O!=64||c.M<=512)return simple(c,net);
    bool arithmetic=net.N>480000&&std::count(c.type.begin(),c.type.end(),0)>150000;
    if(arithmetic||net.N<380000){
        if(arithmetic){net.rows();net.retime(256);}
        Compiler gen(net);
        int nt=arithmetic&&net.blocks.size()>=200?6:8;
        if(auto fn=gen.finish())return run(c,fn,gen.slots,nullptr,nt);
        return simple(c,net);
    }
    std::unique_ptr<Compiler> ref,fast;
    #pragma omp parallel sections num_threads(2)
    {
        #pragma omp section
        {ref=std::make_unique<Compiler>(net,false);}
        #pragma omp section
        {
            Net part(net,1.f/(1u<<25));
            fast=std::make_unique<Compiler>(part);
        }
    }
    auto full=ref->finish();
    if(!full)return simple(c,net);
    if(auto fn=fast->finish();fn&&fast->stride==ref->stride)
        return run(c,fn,std::max(ref->slots,fast->slots),full,fast->p-fast->base>4700000?5:7);
    return run(c,full,ref->slots,nullptr,4);
}
