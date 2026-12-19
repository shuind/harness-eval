#include <cstdint>
#include <vector>
#include <algorithm>
#include <array>
#include <immintrin.h>
#include <omp.h>
#include <cstring>
using namespace std;
using U=uint64_t;
struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};
#include <utility>
struct Node {int a,b,c;int op;};
enum {AND, XOR, MUX};
struct Net {
    int base;
    vector<Node> g;
    vector<int> d,o;
    Net(int base):base(base),g(base){}
    int make(int a, int b,int c,int op){
        int ret=g.size()*2; g.push_back({a,b,c,op});return ret;
    }
    int land(int a,int b){
        if(a>b)swap(a,b);
        if(a<2)return a?b:0;
        if(a==b)return a;
        if((a^b)==1)return 0;
        return make(a,b,0,AND);
    }
    int lxor(int a,int b){
        if(a>b)swap(a,b);
        if(a<2)return a^b;
        if((a^b)<2)return a^b;
        return make(a&~1,b&~1,0,XOR)^((a^b)&1);
    }
    int mux(int s,int a,int b){
        if(s<2)return s?b:a;
        if(s&1)swap(a,b),s--;
        if(a==s)a=0;else if(a==s+1)a=1;
        if(b==s)b=1;else if(b==s+1)b=0;
        if(a==b)return a;
        if((a^b)==1)return lxor(s,a);
        if(a<2)return land(s,b^a)^a;
        if(b<2)return land(s^1,a^b)^b;
        return make(s,a,b,MUX);
    }
    int apply(int t,int a,int b,int c){
        switch(t){
        case 0:return land(a,b);
        case 1:return land(a^1,b^1)^1;
        case 2:return lxor(a,b);
        case 3:return land(a,b)^1;
        case 4:return land(a^1,b^1);
        case 5:return lxor(a,b)^1;
        case 6:return a^1;
        default:return mux(a,b,c);
        }
    }
    void build(const Circuit& c){
        const int start=base+1;
        struct Raw{int a,b,ct,to;};
        Raw* r=new Raw[start+c.G];
        g.reserve(base+c.G);
        r[0].to=0;r[1].to=1;
        for(int i=2;i<start;i++)r[i].to=2*(i-1);
        for(int i=0;i<c.G;i++){
            int b=c.in1[i],e=c.in2[i];
            r[start+i]={c.in0[i],max(b,0),max(e,0)*8+c.type[i],-1};
        }
        vector<int> stack;
        stack.reserve(c.G);
        auto get=[&](int root){
            stack.push_back(root);
            while(!stack.empty()){
                int x=stack.back();
                stack.pop_back();
                if(x<0){
                    auto &f=r[~x];int a=r[f.a].to,b=r[f.b].to,d=r[f.ct>>3].to;
                    f.to=apply(f.ct&7,a,b,d);
                }else{
                    auto &f=r[x];
                    if(f.to>=0)continue;
                    int a=f.a,b=f.b,e=f.ct>>3;
                    stack.push_back(~x);
                    if(e&&r[e].to<0)stack.push_back(e);
                    if(r[b].to<0)stack.push_back(b);
                    if(r[a].to<0)stack.push_back(a);
                }
            }
            return r[root].to;
        };
        for(int x:c.d)d.push_back(get(x));
        for(int x:c.out)o.push_back(get(x));
        delete[] r;
    }
};
void simplify(Net &n){
    Net m(n.base);
    m.g.reserve(n.g.size());
    vector<int> map(n.g.size()),ht(32768);
    for(int i=0;i<n.base;i++)map[i]=i*2;
    auto get=[&](int x){return map[x>>1]^(x&1);};
    auto hash=[&](int y){
        int i=y/2;
        if(i<n.base)return y;
        auto [a,b,c,t]=m.g[i];
        unsigned h=(a*431341u+b*759703u+c*71161u+t)&32767;
        int j=ht[h];
        if(j&&m.g[j].a==a&&m.g[j].b==b&&m.g[j].op==t&&m.g[j].c==c)
            return 2*j+(y&1);
        ht[h]=i;
        return y;
    };
    for(int i=n.base;i<(int)n.g.size();i++){
        auto [a,b,c,t]=n.g[i];a=get(a);b=get(b);c=get(c);
        if(t==MUX){
            map[i]=hash(m.mux(a,b,c));
            continue;
        }
        int phase=0;
        for(int k=0;k<3;k++){
            if(a>b)swap(a,b);
            if(a<2||b/2<m.base||b/2==a/2)break;
            auto [x,y,z,t2]=m.g[b/2];
            if(t2==MUX){
                if(t==AND&&a/2==x/2){b=((a&1)?y:z)^(b&1);continue;}
                break;
            }
            if((y>>1)==(a>>1))swap(x,y);
            if(x/2!=a/2)break;
            if(t==AND){
                if(t2==AND)b=(((a^x)&1)?0:y)^(b&1);
                else b=y^1^((a^b^x)&1);
                continue;
            }
            if(t2==XOR){b=y^((a^b^x)&1);a=0;break;}
            phase^=(a^b^x)&1;a=x;b=y^1;t=AND;
        }
        map[i]=hash(t==AND?m.land(a,b):m.lxor(a,b))^phase;
    }
    for(int x:n.d)m.d.push_back(get(x));
    for(int x:n.o)m.o.push_back(get(x));
    n=move(m);
}
// Fuse the two half adders in a full adder for scheduling purposes.
// Every original value keeps its polarity and is available for taps.
bool groupAdders(Net &n,int order){
    const int B=n.base,N=n.g.size();
    auto &g=n.g;
    vector<int> child(N),group(N);
    for(int i=B;i<N;i++)if(g[i].op==XOR){
        child[g[i].a>>1]=i;child[g[i].b>>1]=i;
    }
    struct FA{int x,p,q,s,carry,a,b,c;};
    vector<FA> cells(1);
    for(int i=B;i<N;i++)if(g[i].op==AND&&(g[i].a&g[i].b&1)){
        int p=g[i].a>>1,q=g[i].b>>1;
        if(p<B||q<B||g[p].op!=AND||g[q].op!=AND||group[p]||group[q])continue;
        auto add=[&](int p,int q,int x,int c){
            if(x<B||g[x].op!=XOR||group[x])return false;
            int a=g[p].a/2,b=g[p].b/2;
            if(g[x].a/2!=a||g[x].b/2!=b)return false;
            int s=child[x];
            if(!s||group[s]||g[s].a/2!=min(x,c)||g[s].b/2!=max(x,c))return false;
            group[p]=group[q]=group[s]=group[x]=group[i]=cells.size();
            cells.push_back({x,p,q,s,i,a,b,c});
            return true;
        };
        if(add(p,q,g[q].a/2,g[q].b/2)||add(p,q,g[q].b/2,g[q].a/2))continue;
        if(add(q,p,g[p].a/2,g[p].b/2))continue;
        add(q,p,g[p].b/2,g[p].a/2);
    }
    if(cells.size()<10000)return false;
    Net m(B);
    m.g.reserve(N);
    vector<int> map(N),stack;
    for(int i=0;i<B;i++)map[i]=2*i;
    auto get=[&](int x){return map[x>>1]^(x&1);};
    auto emit=[&](int x){
        auto [a,b,c,t]=g[x];
        map[x]=m.make(get(a),get(b),get(c),t);
    };
    auto visit=[&](int root){
        stack.push_back(root>>1);
        while(!stack.empty()){
            if(stack.size()>(size_t)(N-B)+1)return false;
            int x=stack.back();
            if(!x||map[x]){stack.pop_back();continue;}
            if(int h=group[x]){
                auto [y,p,q,s,i,a,b,c]=cells[h];
                if(order&1)swap(a,c);
                if(order&2)swap(b,c);
                if(order&4)swap(a,b);
                if(!map[a]){stack.push_back(a);continue;}
                if(!map[b]){stack.push_back(b);continue;}
                if(!map[c]){stack.push_back(c);continue;}
                emit(y);emit(p);emit(q);emit(s);emit(i);
            }else{
                auto [a,b,c,t]=g[x];
                if(a&&!map[a>>1]){stack.push_back(a>>1);continue;}
                if(b&&!map[b>>1]){stack.push_back(b>>1);continue;}
                if(c&&!map[c>>1]){stack.push_back(c>>1);continue;}
                emit(x);
            }
            stack.pop_back();
        }
        return true;
    };
    for(int x:n.d){if(!visit(x))return false;m.d.push_back(get(x));}
    for(int x:n.o){if(!visit(x))return false;m.o.push_back(get(x));}
    n=move(m);
    return true;
}
#include <sys/mman.h>
namespace {
using V=__m256i;
constexpr int ANDN=0xdf, BAND=0xdb, BOR=0xeb, BXOR=0xef, LOAD=0x6f, STORE=0x7f;
struct Code {
    using Func=void(*)(V*);
    unsigned char *p=nullptr,*beg=nullptr;
    size_t cap=0;
    int slots=0;
    Func func=nullptr;
    vector<int> d, o;
    ~Code(){if (beg) munmap(beg,cap);}
    static constexpr int hot=512,space=1536;
    int first=0;
    struct Short {unsigned char rm,idx,off,n;};
    Short enc[hot];
    void imm(int x){memcpy(p,&x,4);p+=4;}
    void setup(int base){
        first=base;
        *p++=0x53;*p++=0x55;
        for(int i=0;i<4;i++){
            *p++=0x48;*p++=0x8d;*p++=0x87+i*8;imm(32*(base+4+i*8));
        }
        *p++=0xbe;imm(1024);
        *p++=0xbd;imm(3072);
        for(int i=0;i<2;i++){
            *p++=0x41;*p++=0xb8+i;imm((5+2*i)*1024);
        }
        for(int i=0;i<hot;i++){
            int group=i/32,j=i%32,reg=j&3;
            int d=32*((((j>>2)+4)&7)-4);
            auto &s=enc[i];
            int idx=0;
            if(group){
                int n=(group-1)/4,k=(group-1)%4;
                int v=n==0?6:n==1?5:n+6;
                idx=(k<<6)|((v&7)<<3)|reg;
                reg=4;
            }
            s.rm=reg+(d?64:0);
            s.idx=idx;s.off=d;s.n=(d!=0)+(group!=0);
        }
    }
    inline void emit(int op,int dst,int x,int y){
        if(y>=8&&(unsigned)x<8&&op!=ANDN&&op!=LOAD&&op!=STORE)swap(x,y);
        unsigned v=0;
        int a=(~y)-first;
        if((unsigned)a<hot){
            auto s=enc[a];
            int m=s.rm+((dst&7)<<3);
            if(a<288){
                v=0xc5 | ((((dst<8)<<7) | ((x^15)<<3) | 5)<<8) | (op<<16) | (m<<24u);
                memcpy(p,&v,4);p+=4;
            }else{
                v=0xc4 | (((dst<8)<<7 | 0x21)<<8) | (((x^15)<<3|5)<<16) | (op<<24u);
                memcpy(p,&v,4);p+=4;*p++=m;
            }
            p[0]=a<32?s.off:s.idx;p[1]=s.off;p+=s.n;
        }else if(y<8){
            v=0xc5 | (((dst<8)<<7 | ((x^15)<<3) | 5)<<8) | (op<<16);
            int z=y<0?0x87:y|0xc0;
            v|=((dst&7)*8+z)<<24u;
            memcpy(p,&v,4);p+=4;
            if(y<0)imm((~y)*32);
        }else{
            v=0xc4 | (((dst<8)<<7 | 0x41)<<8) | (((x^15)<<3|5)<<16) | (op<<24u);
            memcpy(p,&v,4);p+=4;*p++=0xc0+8*(dst&7)+(y&7);
        }
    }
    int stride=0;
    void build(Net &n) {
        int N=n.g.size();
        cap=(size_t)N*64+65536;
        beg=(unsigned char*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (beg==MAP_FAILED){beg=nullptr;return;}
        p=beg;
        // endbr64
        *p++=0xf3;*p++=0x0f;*p++=0x1e;*p++=0xfa;
        setup(n.base);
        emit(0x76,15,15,15);
        struct Info {int next=0,last=0, loc=0, inv=0, slot=0;};
        vector<Info> u(N);
        vector<array<int,3>> links(N);
        for(int i=0;i<n.base;i++)u[i].loc=u[i].slot=~i;
        for(int x:n.d)u[x>>1].next=N;
        for(int x:n.o)u[x>>1].next=N;
        for(int i=N-1;i>=n.base;--i)if(u[i].next){
            auto [a,b,c,t]=n.g[i];
            auto mark=[&](int x,int j){if(!u[x>>1].next)u[x>>1].last=i;links[i][j]=exchange(u[x>>1].next,i);};
            mark(a,0);mark(b,1);if(c)mark(c,2);
        }
        const int reuse=40;
        int reg[13]={};
        slots=first+space;
        int top=first;
        vector<int> hotFree;
        hotFree.reserve(hot);
        vector<int> avail;
        avail.reserve(N);
        for(int i=n.base;i<N;i++){
            if(!u[i].next)continue;
            auto [a,b,c,t]=n.g[i];
            int x=a>>1,y=b>>1,z=c>>1;
            int r=u[x].loc,s=u[y].loc,v=u[z].loc;
            int ia=(a^u[x].inv)&1,ib=(b^u[y].inv)&1,ic=(c^u[z].inv)&1;
            // When both operands reside in memory, at least one must be
            // loaded. Keep that one if another gate will reuse it soon.
            if(t!=MUX && u[x].loc<0 && u[y].loc<0 && (ia==ib||t==XOR?true:ia||ib)){
                int a=x;
                if(ia!=ib&&t==AND){if(ib)a=y;}
                else if(links[i][1] && (!links[i][0]||links[i][0]>links[i][1]))a=y;
                int when=links[i][a==y];
                if(when&&when-i<=reuse){
                    int j=0,far=-1;
                    for(int l=0;l<13;l++){
                        int k=reg[l];
                        if(!k){j=l;far=N+1;break;}
                        if(u[k].next>far){far=u[k].next;j=l;}
                    }
                    if(far>when){
                        int k=reg[j];
                        if(k){
                            auto &e=u[k];
                            if(!e.slot){
                                if(e.last && e.last-i<1500 && (!hotFree.empty()||top<first+hot)){
                                    if(hotFree.empty())e.slot=~(top++);
                                    else {e.slot=hotFree.back();hotFree.pop_back();}
                                }
                                else if(avail.empty())e.slot=~(slots++);
                                else {e.slot=avail.back();avail.pop_back();}
                                emit(STORE,j,0,e.slot);
                            }
                            e.loc=e.slot;
                        }
                        emit(LOAD,j,0,u[a].loc);reg[j]=a;u[a].loc=j;
                        if(a==x)r=j;else s=j;
                    }
                }
            }
            int dst=-1;int released[3],nr=0;
            auto use=[&](int x,int j){
                auto &e=u[x];
                if(!(e.next=links[i][j])){
                    if(e.loc>=0){reg[e.loc]=0;dst=e.loc;}
                    if(e.slot< -n.base)released[nr++]=e.slot;
                }
            };
            use(x,0);use(y,1);if(c)use(z,2);
            if(dst<0){
                int far=-1;
                for(int j=0;j<13;j++){
                    int k=reg[j];
                    if(!k){dst=j;break;}
                    if(u[k].next>far){far=u[k].next;dst=j;}
                }
                int k=reg[dst];
                if(k){
                    auto &e=u[k];
                    if(!e.slot){
                        if(e.last && e.last-i<1500 && (!hotFree.empty()||top<first+hot)){
                            if(hotFree.empty())e.slot=~(top++);
                            else {e.slot=hotFree.back();hotFree.pop_back();}
                        }
                        else if(avail.empty())e.slot=~(slots++);
                        else {e.slot=avail.back();avail.pop_back();}
                        emit(STORE,dst,0,e.slot);
                    }
                    e.loc=e.slot;
                }
            }
            for(int j=0;j<nr;j++)if(~released[j]<first+hot)hotFree.push_back(released[j]);else avail.push_back(released[j]);
            u[i].loc=dst;
            reg[dst]=i;
            if(t!=MUX){
                int op;
                if(t==XOR)op=BXOR,u[i].inv=ia^ib;
                else if(ia==ib)op=ia?BOR:BAND,u[i].inv=ia;
                else {op=ANDN;if(ib)swap(r,s);}
                if(r<0){
                    if(s>=0&&op!=ANDN)swap(r,s);
                    else {emit(LOAD,14,0,r);r=14;}
                }
                emit(op,dst,r,s);
            }else{
                if(ia)swap(s,v),swap(ib,ic);
                if(r<0){emit(LOAD,14,0,r);r=14;}
                if(ib!=ic){emit(BXOR,13,15,s);s=13;}
                emit(ANDN,13,r,s);
                emit(BAND,dst,r,v);
                emit(BOR,dst,13,dst);
                u[i].inv=ic;
            }
        }
        for(int j=0;j<13;j++)if(int k=reg[j]){
            u[k].loc=~(slots++);
            emit(STORE,j,0,u[k].loc);
        }
        stride=(slots+1)&~1;
        *p++=0x5d;*p++=0x5b;
        *p++=0xc5;*p++=0xf8;*p++=0x77;*p++=0xc3;
        auto remap=[&](int a){return (~u[a>>1].loc)*2+((a^u[a>>1].inv)&1);};
        for(int a:n.d)d.push_back(remap(a));
        for(int a:n.o)o.push_back(remap(a));
        if(!mprotect(beg,p-beg,PROT_READ|PROT_EXEC))func=(Func)beg;
    }
};
// Recognize complete multiplexor trees whose leaves are a strided slice
// of the state. A port shares its address over all its bit positions.
struct Reads {
    struct Port{
        int addr[8]={};
        int start=0,count=0;
    };
    int width=0;
    vector<Port> ports;
    vector<uint16_t> taps;
    vector<int> ids;

    void detect(Net& n,int W){
        int N=n.g.size(),B=n.base;
        if(B<65+4096||N<260000)return;
        int rows=4096/W,levels=__builtin_ctz(rows);
        vector<int> lev(N),first(N),root,external(N);
        for(auto g:n.g){external[g.a/2]++;external[g.b/2]++;external[g.c/2]++;}
        for(int x:n.d)external[x/2]++;
        for(int x:n.o)external[x/2]++;
        for(int i=65;i<65+4096;i++)first[i]=i;
        for(int i=B;i<N;i++){
            auto [s,a,b,t]=n.g[i];
            if(t!=MUX||((s|a|b)&1)||s/2>=B)continue;
            int x=a/2,y=b/2,k=lev[x];
            if(!first[x]||lev[y]!=k||first[y]!=first[x]+(W<<k))continue;
            lev[i]=k+1;first[i]=first[x];
            if(lev[i]==levels)root.push_back(i);
        }
        if((int)root.size()!=W*64)return;
        struct R{int id;U key;};
        vector<R> roots;
        for(int i:root){
            U key=0;
            for(int x=i;x>=B;x=n.g[x].b/2)key=key*1000003+n.g[x].a;
            roots.push_back({i,key});
        }
        sort(roots.begin(),roots.end(),[&](R a,R b){
            return a.key!=b.key?a.key<b.key:first[a.id]<first[b.id];
        });
        vector<int> mapped(N),tree(4096);
        for(int i=0;i<B;i++)mapped[i]=2*i;
        vector<int> used(N);
        vector<Port> plan;
        vector<uint16_t> loc;
        int nextbase=B;
        for(int h=0;h<64;h++){
            Port p;
            int x=roots[h*W].id;
            for(int k=levels-1;k>=0;k--){p.addr[k]=n.g[x].a/2;x=n.g[x].b/2;}
            for(int i=0;i<W;i++)tree[W+i]=roots[h*W+i].id;
            for(int k=levels-1;k>=0;k--){
                int step=W<<(levels-k-1);
                for(int j=0;j<step;j++){
                    int u=tree[step+j];
                    if(u<B||used[u]++||n.g[u].a!=p.addr[k]*2||lev[u]!=k+1)return;
                    int x=n.g[u].b/2,y=n.g[u].c/2;
                    if(k>0){
                        int pos=2*step+2*(j/W)*W+j%W;
                        tree[pos]=x;tree[pos+W]=y;
                    }else if(x!=65+2*(j/W)*W+j%W||y!=x+W)return;
                }
            }
            p.start=loc.size();
            for(int j=W;j<4096;j++){
                int u=tree[j];if(external[u]>(j>=2*W?1:0)){
                    loc.push_back(j);mapped[u]=nextbase++*2;
                }
            }
            p.count=loc.size()-p.start;
            plan.push_back(p);
        }
        Net m(nextbase);
        m.g.reserve(N);
        auto remap=[&](int x){return mapped[x>>1]^(x&1);};
        for(int i=B;i<N;i++)if(!used[i]){
            auto [a,b,c,t]=n.g[i];
            mapped[i]=m.make(remap(a),remap(b),remap(c),t);
        }
        for(int x:n.d)m.d.push_back(remap(x));
        for(int x:n.o)m.o.push_back(remap(x));
        ports=move(plan);taps=move(loc);
        width=W;n=move(m);
    }
    static inline V select(V s,V a,V b){return (~s&a)|(s&b);}
    struct Chunk{int start,end;};
    vector<Chunk> chunks;
    void organize(Net &n){
        if(!width)return;
        vector<vector<pair<int,int>>> by(64*17);
        for(int i=0;i<64;i++){
            auto p=ports[i];
            for(int j=p.start;j<p.start+p.count;j++){
                int x=taps[j];
                int r=0;
                if(x>=256){
                    int step=1<<(31-__builtin_clz(x));
                    int y=x-step;
                    r=1+(y/width)/(step/256)*(width/16)+(y%width)/16;
                    x=step/16+16*((y/width)%(step/256))+y%16;
                }
                by[i*17+r].push_back({x,j});
            }
        }
        vector<int> perm(n.base);
        int base=n.base-(int)taps.size();
        fill(perm.begin(),perm.end(),0);
        auto add=[&](int u){
            auto &b=by[u];
            int start=places.size();
            for(auto [x,j]:b){
                perm[base+j]=base+places.size();
                places.push_back(x);
            }
            chunks[u]={start,(int)places.size()};
        };
        chunks.resize(by.size());
        for(int h=0;h<64;h+=8){
            for(int r=1;r<=16;r++)for(int l=h;l<h+8;l++)add(l*17+r);
            for(int l=h;l<h+8;l++)add(l*17);
        }
        auto remap=[&](int &x){if(x/2>=base&&x/2<n.base)x=2*perm[x/2]+(x&1);};
        for(auto &g:n.g){remap(g.a);remap(g.b);remap(g.c);}
        for(auto &x:n.d)remap(x);
        for(auto &x:n.o)remap(x);
    }
    struct Move {uint16_t src,out;};
    vector<uint16_t> places;
    void scatter(int g,V *result,V *tmp)const{
        for(auto j=chunks[g].start;j<chunks[g].end;j++){
            result[j]=tmp[places[j]];
        }
    }
    template<int W>
    void compute(V *__restrict v,V *__restrict result,V *__restrict buf)const{
        V *tmp=buf;
        for(int h=0;h<64;h+=8){
            for(int r=0;r<16;r++){
                int base=r/(W/16)*16*W+r%(W/16)*16;
                V *src=v+65+base;
                for(int l=0;l<8;l++){
                    int i=h+l;
                    auto &p=ports[i];
                    V s0=v[p.addr[0]],s1=v[p.addr[1]],s2=v[p.addr[2]],s3=v[p.addr[3]];
                    V *dst=buf+256+l*512;
                    V masks[8];
                    V a0=(~s0)&(~s1),a1=s0&(~s1),a2=(~s0)&s1,a3=s0&s1;
                    masks[0]=a0&(~s2);masks[1]=a1&(~s2);masks[2]=a2&(~s2);masks[3]=a3&(~s2);
                    masks[4]=a0&s2;masks[5]=a1&s2;masks[6]=a2&s2;masks[7]=a3&s2;
                    for(int k=0;k<2;k++){
                        #pragma GCC unroll 4
                        for(int j=0;j<16;j++){
                            const V *q=src+k*8*W+j;
                            V u0=(masks[0]&q[0])|(masks[1]&q[W]);
                            V u1=(masks[2]&q[2*W])|(masks[3]&q[3*W]);
                            V u2=(masks[4]&q[4*W])|(masks[5]&q[5*W]);
                            V u3=(masks[6]&q[6*W])|(masks[7]&q[7*W]);
                            tmp[32+k*16+j]=(u0|u1)|(u2|u3);
                        }
                    }
                    #pragma GCC unroll 16
                    for(int j=0;j<16;j++){
                        V x=select(s3,tmp[32+j],tmp[48+j]);tmp[16+j]=x;dst[256+r*16+j]=x;
                    }
                    int b=i*17+1+r;
                    auto [from,to]=chunks[b];
                    int u=from;
                    while(u<to&&places[u]<64){result[u]=tmp[places[u]];u++;}
                    while(u<to&&places[u]<128){
                        int j=places[u]-64;
                        V *q=src+j%16+(j/16)*(4*W);
                        result[u++]=select(s1,select(s0,q[0],q[W]),select(s0,q[2*W],q[3*W]));
                    }
                    while(u<to){
                        int j=places[u]-128;
                        V *q=src+j%16+(j/16)*(2*W);
                        result[u++]=select(s0,q[0],q[W]);
                    }
                }
            }
            for(int l=0;l<8;l++){
                V *dst=buf+256+l*512;
                int k=4;
                for(int step=128;step>=W;step>>=1,k++){
                    V s=v[ports[h+l].addr[k]];
                    for(int t=0;t<step;t+=W){
                        #pragma GCC unroll 8
                        for(int j=0;j<W;j++)dst[step+t+j]=select(s,dst[2*step+2*t+j],dst[2*step+2*t+W+j]);
                    }
                }
                scatter((h+l)*17,result,dst);
            }
        }
    }
    void eval(V *v,V *r,V *buf)const{
        switch(width){
          case 16:compute<16>(v,r,buf);break;
          case 32:compute<32>(v,r,buf);break;
          case 64:compute<64>(v,r,buf);break;
        }
    }
};
inline U mix(U x){
    x+=0x9E3779B97F4A7C15ULL;
    x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;
    x=(x^(x>>27))*0x94D049BB133111EBULL;
    return x^(x>>31);
}
inline V fetch(V *p,int a){
    return p[a>>1]^_mm256_set1_epi64x(-(U)(a&1));
}
struct Writes {
    int width=0,ports=0,base=0;
    Code front;
    vector<int> gather;
    vector<pair<int,int>> spans;
    // Cut the write chains out of the graph. Collect controls and the shared
    // data buses into a prefix. Also preserve every intermediate with a tap.
    void detect(Net &n,int W){
        int x=n.d[0],P=0,N=n.g.size(),B=n.base;
        while(x/2>=B&&n.g[x/2].op==MUX){P++;x=n.g[x/2].b;}
        if(P<2||P>32||x!=130||P*W>2048)return;
        int R=4096/W;
        vector<int> which(N),seq(4096*P),ctrl(R*P),data(W*P);
        for(int i=0;i<4096;i++){
            int x=n.d[i],r=i/W,j=i%W;
            for(int k=P-1;k>=0;k--){
                if(x/2<B||x%2||which[x/2])return;
                which[x/2]=2;
                seq[(r*P+k)*W+j]=x/2;
                auto [s,a,b,t]=n.g[x/2];
                if(t!=MUX)return;
                if(j&&ctrl[r*P+k]!=s)return;
                if(r&&data[k*W+j]!=b)return;
                ctrl[r*P+k]=s;data[k*W+j]=b;
                x=a;
            }
            if(x!=2*(65+i))return;
        }
        auto need=[&](int x){if(x/2>=B)which[x/2]|=1;};
        for(int x:ctrl)need(x);
        for(int x:data)need(x);
        for(int i=N-1;i>=B;i--){
            if(which[i]==3)return;
            if(which[i]==1){
                auto [a,b,c,t]=n.g[i];need(a);need(b);need(c);
            }
        }
        vector<int> live(N);
        for(int x:n.d)live[x/2]++;
        for(int x:n.o)live[x/2]++;
        for(int i=B;i<N;i++)if(!which[i]){
            auto [a,b,c,t]=n.g[i];live[a/2]++;live[b/2]++;live[c/2]++;
        }
        vector<int> map(N);
        for(int i=0;i<B;i++)map[i]=i*2;
        auto get=[&](int x){return map[x/2]^(x&1);};
        Net pre(B);
        for(int i=B;i<N;i++)if(which[i]==1){
            auto [a,b,c,t]=n.g[i];map[i]=pre.make(get(a),get(b),get(c),t);
        }
        for(int x:ctrl)pre.d.push_back(get(x));
        for(int x:data)pre.d.push_back(get(x));
        for(int i=B;i<N;i++)if(which[i]==1&&live[i]){
            pre.d.push_back(map[i]);
        }
        if(pre.d.size()>32768)return;
        simplify(pre);
        front.build(pre);
        if(!front.func)return;
        int j=R*P+W*P;
        for(int i=B;i<N;i++)if(which[i]==1&&live[i])map[i]=front.d[j++];
        int first=front.slots;
        for(int r=0;r<R;r++){
            int l=gather.size();
            for(int i=0;i<W*P;i++){
                int id=seq[r*W*P+i];
                if(live[id]){map[id]=2*first++;gather.push_back(i);}
            }
            spans.push_back({l,(int)gather.size()});
        }
        Net m(first);
        m.g.reserve(N);
        for(int i=B;i<N;i++)if(which[i]==0){
            auto [a,b,c,t]=n.g[i];map[i]=m.make(get(a),get(b),get(c),t);
        }
        for(int x:n.d)m.d.push_back(get(x));
        for(int x:n.o)m.o.push_back(get(x));
        n=move(m);width=W;ports=P;base=front.slots;
    }
    template<int W>
    void compute(V *v,V *tmp)const{
        front.func(v);
        int P=ports,C=P*(4096/W);
        V *row=tmp+P*W;
        for(int i=0;i<P*W;i++)tmp[i]=fetch(v,front.d[C+i]);
        V *out=v+base;
        for(int r=0;r<4096/W;r++){
            V *src=v+65+r*W;
            for(int k=0;k<P;k++){
                V s=fetch(v,front.d[r*P+k]),*dst=row+k*W,*b=tmp+k*W;
                #pragma GCC unroll 8
                for(int j=0;j<W;j++)dst[j]=(~s&src[j])|(s&b[j]);
                src=dst;
            }
            for(int i=spans[r].first;i<spans[r].second;i++)out[i]=row[gather[i]];
        }
    }
    void eval(V *v,V *tmp)const{
        switch(width){
          case 16:compute<16>(v,tmp);break;
          case 32:compute<32>(v,tmp);break;
          case 64:compute<64>(v,tmp);break;
        }
    }
};

void interp(Net &n,V *v){
    for(int i=n.base;i<(int)n.g.size();++i){
        auto [a,b,c,t]=n.g[i];
        V x=fetch(v,a),y=fetch(v,b);
        if(t==AND)v[i]=x&y;
        else if(t==XOR)v[i]=x^y;
        else v[i]=y^(x&(y^fetch(v,c)));
    }
}
void run(const Circuit& c,Net &n,Code& jit,const Reads& reads,const Writes& writes,U* result,int start,V* area,const vector<int> &direct) {
    int count=min(256,c.M-start);
    int size=jit.func?max(jit.stride,writes.front.stride):(int)n.g.size();
    auto &ds=jit.func?jit.d:n.d;
    auto &os=jit.func?jit.o:n.o;
    V *tmp=area+size;
    memset(area,0,(1+c.I+c.F)*sizeof(V));
    alignas(64) U seed[256],ans[256]={};
    for(int i=0;i<256;i++)seed[i]=mix(c.seed^(start+i));
    for(int t=0;t<c.T;t++){
        V *v=area;
        alignas(64) unsigned inp[64][8];
        for(int j=0;j<8;j++) {
            alignas(32) U rnd[32];
            for(int k=0;k<32;k++){
                auto &s=seed[j*32+k];
                rnd[(k%8)*4+k/8]=mix(s);
                s+=0x9E3779B97F4A7C15ULL;
            }
            V src[8],dst[8],w[8];
            for(int k=0;k<8;k++)src[k]=_mm256_load_si256((V*)(rnd+4*k));
            for(int k=0;k<4;k++){
                w[k*2]=_mm256_unpacklo_epi8(src[k*2],src[k*2+1]);
                w[k*2+1]=_mm256_unpackhi_epi8(src[k*2],src[k*2+1]);
            }
            for(int k=0;k<2;k++)for(int h=0;h<2;h++){
                src[k*4+h*2]=_mm256_unpacklo_epi16(w[k*4+h],w[k*4+h+2]);
                src[k*4+h*2+1]=_mm256_unpackhi_epi16(w[k*4+h],w[k*4+h+2]);
            }
            for(int h=0;h<4;h++){
                dst[h*2]=_mm256_unpacklo_epi32(src[h],src[h+4]);
                dst[h*2+1]=_mm256_unpackhi_epi32(src[h],src[h+4]);
            }
            for(int k=0;k<8;k++){
                V x=(k&1)?_mm256_unpackhi_epi64(dst[k/2],dst[k/2+4]):_mm256_unpacklo_epi64(dst[k/2],dst[k/2+4]);
                for(int i=7;i>=0;i--){
                    inp[k*8+i][j]=_mm256_movemask_epi8(x);
                    x=_mm256_add_epi8(x,x);
                }
            }
        }
        for(int i=0;i<c.I;i++)v[1+i]=_mm256_load_si256((V*)inp[i]);
        if(reads.width)reads.eval(area,area+c.F+c.I+1,tmp);
        if(writes.width)writes.eval(area,tmp);
        if(jit.func)jit.func(area);else interp(n,area);

        for(int j=0;j<c.O;j++){
            U h=mix((U)t*c.O+j);
            alignas(32) U w[4];
            _mm256_store_si256((V*)w,fetch(v,os[j]));
            for(int k=0;k<4;++k)for(U bits=w[k];bits;bits&=bits-1)
                ans[64*k+__builtin_ctzll(bits)]^=h;
        }
        // Save only state-to-state connections that would read an
        // overwritten FF. Gate results and primary inputs stay unchanged.
        V *state=v+c.I+1;
        for(int i:direct)tmp[i]=fetch(v,ds[i]);
        for(int i=0;i<c.F;i++)state[i]=fetch(v,ds[i]);
        for(int i:direct)state[i]=tmp[i];
    }
    memcpy(result+start,ans,count*sizeof(U));
}
}
vector<U> simulate(const Circuit& c){
    Net n(1+c.I+c.F);
    n.build(c);
    if(n.g.size()<size_t(c.G)*8/10)simplify(n);
    if(c.G>100000&&count(c.type.begin(),c.type.end(),0)>150000)groupAdders(n,2);
    Reads reads;
    if(c.F>=4096 && c.I==64 && count(c.type.begin(),c.type.end(),7)>250000){
        int w=1;
        for(auto g:n.g)if(g.op==MUX && g.b>=130 && g.c<8322 && g.c>g.b && g.a<2*n.base){w=(g.c-g.b)/2;break;}
        if(w==16||w==32||w==64)reads.detect(n,w);
        reads.organize(n);
    }
    Writes writes;
    if(reads.width){writes.detect(n,reads.width);simplify(n);}
    int threads=(n.g.size()<300000&&!reads.width)?8:4;
    Code jit;
    if(c.G>=256)jit.build(n);
    vector<U> result(c.M);
    int batches=(c.M+255)/256;
    const auto &ds=jit.func?jit.d:n.d;
    vector<int> direct;
    for(int i=0;i<c.F;i++)if(ds[i]/2>=1+c.I&&ds[i]/2<1+c.I+i)direct.push_back(i);
    int size=jit.func?max(jit.stride,writes.front.stride):(int)n.g.size();
    #pragma omp parallel num_threads(min(threads,batches)) if(batches>1)
    {
        V *area=new V[size+max(c.F,reads.width?4352:0)];
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<batches;i++)run(c,n,jit,reads,writes,result.data(),256*i,area,direct);
        delete[] area;
    }
    return result;
}
