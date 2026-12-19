#include <cstdint>
#include <vector>
#include <algorithm>
#include <utility>
#include <cstring>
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
using U = uint64_t;
using V = __m256i;
constexpr U golden = 0x9E3779B97F4A7C15ULL;
inline U mix(U x) {
    U z = x + golden;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Gate { int a,b,s,t; }; // t=0 AND, 1 OR, 2 XOR, 3 ANDN = ~a & b, 4 MUX
struct Net {
    const Circuit &c;
    int f,base;
    vector<Gate> g;
    vector<int> sinks; // literal indices id*2 + neg
    Net(const Circuit& c) : c(c),f(c.I+2),base(f+c.F) {}
    void create(){
        const int n=base+c.G;
        g.reserve(n); g.resize(base);
        vector<int> stack, ref(n,-1);
        int decoders=0;
        if(count(c.type.begin(),c.type.end(),7)>200000)decoders=1<<16;
        vector<int> cache(decoders);
        vector<U> packed(c.G);
        for(int i=0;i<c.G;i++){
            packed[i]=c.in0[i]+(U(c.in1[i]+1)<<20)+(U(c.in2[i]+1)<<40)+(U(c.type[i])<<60);
        }
        stack.reserve(c.G*2+64);
        for(int i=2;i<base;++i) ref[i]=i*2;
        ref[0]=0;ref[1]=1;
        for(int i=0;i<c.O+c.F;i++) {
            int root=i<c.O?c.out[i]:c.d[i-c.O];
            stack.push_back(root);
            while(!stack.empty()) {
                int x=stack.back();stack.pop_back();
                if(x>=0){
                    if(ref[x]>=0)continue;
                    U e=packed[x-base];
                    int u=e&0xfffff,v=int((e>>20)&0xfffff)-1,w=int((e>>40)&0xfffff)-1;
                    stack.push_back(~x);
                    if(w>=0)stack.push_back(w);
                    if(v>=0)stack.push_back(v);
                    stack.push_back(u);
                    continue;
                }
                x=~x;
                U e=packed[x-base];
                int u=e&0xfffff,v=int((e>>20)&0xfffff)-1,w=int((e>>40)&0xfffff)-1,t=e>>60;
                int a=ref[u],b=v<0?0:ref[v],s=0,r=-1,h=0;
                if(t==6)r=a^1;
                else if(t==7){
                    s=a; a=b; b=ref[w];
                    if(s&1){s^=1;swap(a,b);}
                    if(s==0 || a==b) r=a;
                    else if(a==(b^1)){t=2; b=s;}
                    else if(a<2 || (a>>1)==(s>>1)){a=(a&1)?s^1:s;t=(a&1);}
                    else if(b<2 || (b>>1)==(s>>1)){
                        int val=b<2?b:1-(b&1); b=val?s:s^1;t=val;
                    }else t=4;
                } else if(t>=3){ t-=3; h=1; }
                if(r<0){
                    if(t==4){h=a&1;a^=h;b^=h;}
                    else {
                        s=0;
                        if(a>b) swap(a,b);
                        if(t==2){
                            h^=(a^b)&1; a&=~1; b&=~1;
                            if(a==0 || a==b)r=(a^b)^h;
                        }else{
                            if(t==1){h^=1;a^=1;b^=1;t=0;}
                            if(a==0 || (a^b)==1)r=h;
                            else if(a==1 || a==b)r=b^h;
                            else if((a&b)&1){a^=1;b^=1;h^=1;t=1;}
                            else if((a|b)&1){if(b&1)swap(a,b);a^=1;t=3;}
                        }
                    }
                }
                if(r<0){
                    if(decoders && (t==0||t==1||t==3) && (a<2*base||b<2*base)){
                        int &id=cache[(a*0x883aabc5u+b*0x78052131u+t*0x3157ec75u)>>16];
                        if(id && g[id].a==a/2 && g[id].b==b/2 && g[id].t==t){ref[x]=id*2+h;continue;}
                        id=g.size();
                    }
                    r=2*g.size()+h;
                    g.push_back({a/2,b/2,s/2,t+((b&1)<<3)});
                }
                ref[x]=r;
            }
            sinks.push_back(ref[root]);
        }
    }
    void prune(){
        vector<unsigned char> live(g.size());
        for(int x:sinks) live[x>>1]=1;
        for(int i=(int)g.size()-1;i>=base;--i) if(live[i]) {
            auto [a,b,s,t]=g[i];
            live[a]=live[b]=live[s]=1;
        }
        vector<int> map(g.size()); int p=0;
        for(int i=0;i<base;i++) map[i]=p++;
        for(int i=base;i<(int)g.size();i++) if(live[i]) {
            auto [a,b,s,t]=g[i];
            g[p]={map[a],map[b],map[s],t};map[i]=p++;
        }
        g.resize(p);
        for(int& x:sinks)x=map[x>>1]*2+(x&1);
    }
};
vector<U> plain(const Circuit& c){
    Net q(c); q.create();
    vector<U> ans(c.M);
    for(int l=0;l<c.M;l+=64){
        int z=min(c.M-l,64);
        vector<U> v(q.g.size()),y(c.O+c.F); U a[64];
        for(int j=0;j<z;j++)a[j]=mix(c.seed^(l+j));
        for(int k=0;k<c.T;k++){
            for(int j=0;j<c.I;j++)v[2+j]=0;
            for(int j=0;j<z;j++){
                U r=mix(a[j]);a[j]+=golden;
                for(int p=0;p<c.I;p++) v[2+p]|=((r>>p)&1)<<j;
            }
            for(int j=q.base;j<(int)q.g.size();j++){
                auto [a,b,s,t]=q.g[j]; U x=v[a],y=v[b];
                switch(t){
                    case 0:v[j]=x&y;break;
                    case 1:v[j]=x|y;break;
                    case 2:v[j]=x^y;break;
                    case 3:v[j]=~x&y;break;
                    default: v[j]=x^((x^y^-(U)(t>>3))&v[s]);
                }
            }
            for(int j=0;j<c.O+c.F;j++){int x=q.sinks[j];y[j]=v[x>>1]^-(U)(x&1);}
            copy(y.begin()+c.O,y.end(),v.begin()+q.f);
            for(int j=0;j<c.O;j++){
                U w=mix(k*c.O+j);
                for(int p=0;p<z;p++) if(y[j]>>p&1) ans[l+p]^=w;
            }
        }
    }
    return ans;
}
struct Code {
    unsigned char *p,*buf;
    size_t size;
    Code(size_t n) : size(n*96+4096){
        p=buf=(unsigned char*)mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(buf!=MAP_FAILED)madvise(buf,size,MADV_HUGEPAGE);
    }
    ~Code(){munmap(buf,size);}
    inline void emit(int a){*p++=a;}
    inline void disp(int d){memcpy(p,&d,4);p+=4;}
    int hot;
    void arg(int reg,int slot,int addr){
        int b=reg&7;
        int t=slot-hot;
        if(addr==7 && (unsigned)t<32){
            emit(0x40+8*b+(t>>3));emit(((t&7)-4)*32);
        }else {if(t<0 && addr==7)addr=5;emit(0x80+b*8+addr);disp(slot*32);}
    }
    void start(int B){
        hot=B;
        // rax rcx rdx rbx: pointers to short slots
        emit(0x55);emit(0x48);emit(0x89);emit(0xd5);
        emit(0x53);
        setbase();
    }
    void setbase(){int B=hot;
        for(int j=0;j<4;j++){emit(0x48);emit(0x8d);emit(0x87+8*j);disp((B+8*j+4)*32);}
    }
    void raxop(int o,int d,int a,int off){
        emit(0xc5);emit((d<8?128:0)+0x7d-8*a);emit(o);if(off>=-128 && off<=127){emit(0x40+8*(d&7));emit(off);}else {emit(0x80+8*(d&7));disp(off);}
    }
    unsigned char *skip(){emit(0xe9);disp(0);return p;}
    void call(unsigned char *sub){emit(0xe8);disp(int(sub-p)-4);}
    void patch(unsigned char *after){int t=p-after;memcpy(after-4,&t,4);}
    bool wide=false;
    void extra(){
        wide=true;
        for(int j=4;j<8;j++){emit(0x41);emit(0x50+j);}
        for(int j=0;j<4;j++){
            emit(0x41);emit(0xbc+j);disp((64+128*j)*32);
        }
        for(int j=0;j<4;j++){
            emit(0x4c);emit(0x8d);emit(0x87+8*j);disp((hot+32+8*j+4)*32);
        }
    }
    void memory(int o,int r,int a,int slot,int addr=7){
        int t=slot-hot;
        if(wide && addr==7 && (unsigned)(t-64)<512){
            int u=t>>6,z=__builtin_ctz(u), index=4+(u>>(z+1)),base=(t>>3)&7;
            emit(0xc4);emit((r<8?128:0)+(base<4?32:0)+1);emit(0x7d-8*a);emit(o);
            emit(0x44+8*(r&7));emit(z*64+8*index+(base&3));emit(((t&7)-4)*32);
        }else if(wide && addr==7 && (unsigned)(t-32)<32){
            int base=(t-32)>>3;
            emit(0xc4);emit((r<8?128:0)+65);emit(0x7d-8*a);emit(o);
            emit(0x40+8*(r&7)+base);if(base==4)emit(0x24);emit(((t&7)-4)*32);
        }else{
            emit(0xc5);emit((r<8?128:0)+0x7d-8*a);emit(o);arg(r,slot,addr);
        }
    }
    void op(int o,int dst,int a,int b){
        if(b<0){memory(o,dst,a,-b);return;}
        if(b>=8){emit(0xc4);emit((dst>=8?0:128)+65);emit(0x7d-8*a);}
        else {emit(0xc5);emit((dst>=8?0:128)+0x7d-8*a);}
        emit(o);emit(0xc0+((dst&7)<<3)+(b&7));
    }
    void st(int r,int slot,int addr=7){memory(0x7f,r,0,slot,addr);}
    void load(int r,int slot){op(0x6f,r,0,-slot);}
    void gen(Gate x,int d,int a,int b,int s){
        int t=x.t;
        if(t<4){
            if(t==3 && a<0 && b>=0){
                op(0xdb,14,b,a);op(0xef,d,14,b);return;
            }
            static const int ops[]={0xdb,0xeb,0xef,0xdf};
            if(t!=3 && (a<0 || (a<8 && b>=8)))swap(a,b);
            if(a<0){load(14,-a); a=14;}
            op(ops[t],d,a,b);
        }else{
            if(s<0){load(14,-s);s=14;}
            if(t==4){
                op(0xdf,15,s,a);
                op(0xdb,d,s,b);
            }else {
                op(0xdf,15,s,a);
                if(b<0){if(s==14){op(0xdb,d,s,b);op(0xef,d,d,s);}else {load(14,-b);b=14;op(0xdf,d,b,s);}}else op(0xdf,d,b,s);
            }
            op(0xef,d,15,d);
        }
    }
    bool finish(){
        if(wide)for(int j=7;j>=4;j--){emit(0x41);emit(0x58+j);}
        emit(0x5b);emit(0x5d);emit(0xc5);emit(0xf8);emit(0x77);emit(0xc3);
        return mprotect(buf,p-buf,PROT_READ|PROT_EXEC)==0;
    }
};
struct RegisterFile {
    Net& q;
    vector<unsigned char> mark; // 1 read 2 write 3 ancestors
    struct Tree {int x,bit,level;};
    vector<Tree> trees;
    vector<int> chain,mask,data; // address *width bits * ports
    int width=0,ports=0,words=0;
    bool recognize(){
        int n=q.g.size(),B=q.base,F=q.f;
        if(q.c.F<4096||n<100000)return false;
        int tally[3]={};
        for(int i=B;i<n;i++){
            auto [a,b,s,t]=q.g[i];
            if(t==4 && a>=F && b<F+4096 && s<B){
                tally[0]+=b-a==16;tally[1]+=b-a==32;tally[2]+=b-a==64;
            }
        }
        int z=max_element(tally,tally+3)-tally;
        if(tally[z]<80000)return false;
        width=16<<z;words=4096/width;
        mark.resize(n);
        struct Level{int base,h;};
        vector<Level> ht(n,{-1,-1});
        for(int i=F;i<F+4096;i++)ht[i]={i,0};
        int H=__builtin_ctz(words);
        for(int i=B;i<n;i++){
            auto [a,b,s,t]=q.g[i];
            if(t!=4 || s>=B)continue;
            int h=ht[a].h;
            if(h<0 || h!=ht[b].h || h>=H || ht[a].base+(width<<h)!=ht[b].base)continue;
            int x=a,y=b;
            while(h && q.g[x].s==q.g[y].s){x=q.g[x].a;y=q.g[y].a;--h;}
            if(h)continue;
            ht[i]={ht[a].base,ht[a].h+1};
            if(ht[i].h==H)trees.push_back({i,ht[i].base-F,H});
        }
        if(trees.empty())return false;
        for(auto tr:trees){
            vector<int> todo{tr.x};
            while(!todo.empty()){
                int i=todo.back();todo.pop_back();if(i<B)continue;
                if(mark[i])return false;
                mark[i]=1;todo.push_back(q.g[i].a);todo.push_back(q.g[i].b);
            }
        }
        sort(trees.begin(),trees.end(),[](Tree a,Tree b){return a.bit<b.bit;});
        int x=q.sinks[q.c.O]>>1;
        while(x>=B && q.g[x].t==4){ports++;x=q.g[x].a;}
        if(!ports||ports>32||ports%8)return false;
        mask.resize(words*ports);data.resize(width*ports);chain.resize(4096*ports);
        for(int i=0;i<4096;i++){
            int x=q.sinks[q.c.O+i]>>1;
            for(int j=ports-1;j>=0;j--){
                if(x<B || q.g[x].t!=4 || mark[x])return false;
                mark[x]=2;
                auto [a,b,s,t]=q.g[x];
                int &u=mask[(i/width)*ports+j], &v=data[(i%width)*ports+j];
                if((u && u!=s)||(v && v!=b))return false;
                u=s;v=b;chain[i*ports+j]=x;
                x=a;
            }
            if(x!=F+i)return false;
        }
        auto require=[&](int x){
            if(mark[x]==2)return false;
            if(!mark[x] && x>=B)mark[x]=3;
            return true;
        };
        for(int x:mask)if(!require(x))return false;
        for(int x:data)if(!require(x))return false;
        for(int i=n-1;i>=B;--i)if(mark[i]==3){
            auto [a,b,s,t]=q.g[i];
            if(!require(a)||!require(b)||!require(s))return false;
        }
        return true;
    }
    template<class Vars,class Save>
    void read(Code& m,Vars& v,Save save){
        // Select among 32 leaves. Four template flags indicate which groups
        // have users of intermediate values below level 3.
        auto jump=m.skip();
        unsigned char* sub[16];
        for(int mask=0;mask<16;mask++){
            while(intptr_t(m.p)&31)m.emit(0x90);
            sub[mask]=m.p;
            for(int i=0;i<4;i++){
                for(int u=0;u<2;u++){
                    int slot=m.hot+8+6*i+3*u;
                    for(int j=0;j<2;j++){
                        int y=j==0?4:5;
                        m.raxop(0xdf,7,8,(i*8+u*4+j*2)*32-128);
                        m.raxop(0xdb,y,8,(i*8+u*4+j*2+1)*32-128);
                        m.op(0xef,y,y,7);
                        if((mask>>i)&1)m.st(y,slot+j);
                    }
                    int y=u?4:6;
                    m.op(0xdf,7,9,4);m.op(0xdb,y,9,5);m.op(0xef,y,y,7);
                    if((mask>>i)&1)m.st(y,slot+2);
                }
                m.op(0xdf,7,10,6);m.op(0xdb,i,10,4);m.op(0xef,i,i,7);
            }
            for(int j=4;j<=6;j++){
                int a=(j-4)*2,s=j==6?12:11;
                m.op(0xdf,7,s,a);m.op(0xdb,j,s,a+1);m.op(0xef,j,j,7);
            }
            m.emit(0x48);m.emit(0x05);m.disp(32*32);m.emit(0xc3);
        }
        m.patch(jump);
        auto need=[&](int x){return v[x].next||v[x].head;};
        auto walk=[&](auto&& self,int x,int h)->void {
            auto [a,b,s,t]=q.g[x];
            if(h==5){
                int p[4]={q.g[a].a,q.g[a].b,q.g[b].a,q.g[b].b};
                int mask=0;
                int picks[24];
                for(int i=0;i<4;i++){
                    int pos=i*6;
                    for(int y:{q.g[p[i]].a,q.g[p[i]].b}){
                        for(int z:{q.g[y].a,q.g[y].b,y}){
                            picks[pos++]=z;
                            if(need(z))mask|=1<<i;
                        }
                    }
                }
                m.call(sub[mask]);
                for(int i=0;i<4;i++)save(p[i],i);
                save(a,4);save(b,5);
                for(int j=0;j<24;j++)if(need(picks[j])){
                    m.load(0,m.hot+8+j);save(picks[j],0);
                }
            }else{
                self(self,a,h-1);
                int left=h+7;
                m.op(0x6f,left,0,6);
                self(self,b,h-1);
                m.op(0xef,6,6,left);
                int d=s-q.f;if((unsigned)d<4096)s=q.f+d%width*words+d/width;m.op(0xdb,6,6,-s);
                m.op(0xef,6,6,left);
            }
            save(x,6);
        };
        for(auto [x,bit,h]:trees){
            m.emit(0x48);m.emit(0x8d);m.emit(0x85);m.disp((q.f+bit*words)*32+128);
            int p=x;for(int i=h;i>5;i--)p=q.g[p].a;
            for(int i=12;i>=8;i--){int src=q.g[p].s;int d=src-q.f;if((unsigned)d<4096)src=q.f+d%width*words+d/width;m.load(i,src);p=q.g[p].a;}
            walk(walk,x,h);
        }
    }
    template<class Vars,class Save>
    void write(Code& m,Vars& v,Save save){
        auto jump=m.skip();
        vector<unsigned char*> sub(width*ports);
        // A group of eight input ports. YMM0..7 are decoded selects.
        for(int j=0;j<width;j++)for(int l=0;l<ports;l+=8){
            sub[j*ports+l]=m.p;
            for(int k=0;k<8;k++){
                int b=data[j*ports+l+k];
                if(k==0){
                    m.op(0xdf,15,0,15);m.op(0xdb,8,0,v[b].loc);m.op(0xef,8,8,15);
                }else{
                    m.op(0xdb,15,k,v[b].loc);
                    if(k==7){m.op(0xdf,7,7,14);m.op(0xef,15,15,7);}
                    else{m.op(0xdf,8+k,k,7+k);m.op(0xef,8+k,8+k,15);}
                }
            }
            m.emit(0xc3);
        }
        m.patch(jump);
        for(int i=0;i<words;i++)for(int l=0;l<ports;l+=8){
            for(int k=0;k<7;k++)m.load(k,-v[mask[i*ports+l+k]].loc);
            for(int j=0;j<width;j++){
                m.load(7,-v[mask[i*ports+l+7]].loc);
                m.load(15,l==0?q.f+j*words+i:m.hot+j);
                m.call(sub[j*ports+l]);
                if(l+8<ports)m.st(15,m.hot+j);
                for(int k=0;k<8;k++)save(chain[(i*width+j)*ports+l+k],8+k);
            }
        }
    }
};
struct Multipliers {
    Net &q;
    struct Cell {int pp,X,A,Y,P,C;};
    struct Mult {int x[32],y[32];vector<Cell> rows;};
    struct Full {int h,X,A,P;}; // lower-order carry, xor of main inputs, product, propagate
    int W=0;
    vector<Mult> blocks;
    vector<int> belong;
    bool recognize(){
        int n=q.g.size(),B=q.base;
        if(n<100000 || count(q.c.type.begin(),q.c.type.end(),0)<n/3)return false;
        auto &g=q.g;
        auto And=[&](int x){return x>=B && g[x].t==0;};
        vector<int> hx(n),nx(n),len(n);
        vector<Full> full(n);
        int hist[3]={};
        for(int i=B;i<n;i++){
            auto [x,y,s,t]=g[i];
            if(t==2){nx[i]=hx[y];hx[y]=i;continue;}
            if(t!=1||!And(x)||!And(y))continue;
            for(int k=0;k<2;k++){
                int a=g[x].a,b=g[x].b,c=g[y].a,z=g[y].b;
                auto IsX=[&](int p){return p>=B && g[p].t==2 && g[p].a==a && g[p].b==b;};
                if(IsX(c))swap(z,c);
                if(IsX(z)){
                    full[i]={c,z,x,y};len[i]=1+len[c];
                    if(len[i]==7)hist[0]++;
                    if(len[i]==15)hist[1]++;
                    if(len[i]==31)hist[2]++;
                    break;
                }
                swap(x,y);
            }
        }
        auto getxor=[&](int a,int b){
            if(a>b)swap(a,b);
            for(int t=hx[b];t;t=nx[t])if(g[t].a==a)return t;
            return 0;
        };
        if(hist[2]>400)W=32;else if(hist[1]>2000)W=16;else if(hist[0]>3000)W=8;else return false;
        belong.resize(n);
        auto extract=[&](int top, Mult& mul){
            int expect[32]={};
            for(int r=W-1;r>0;r--){
                Cell *row=mul.rows.data()+r*W;
                int u[32],v[32];
                for(int j=W-1;j>=0;j--){
                    Cell &f=row[j];
                    if(r==1 && j==W-1){
                        if(!And(top))return false;
                        int a=g[top].a,b=g[top].b;
                        if(len[a]==W-2)swap(a,b);
                        u[j]=0;v[j]=a;
                        f.C=top;f.Y=getxor(a,b);top=b;
                    }else if(j){
                        if(!len[top])return false;
                        auto [h,X,A,P]=full[top];
                        u[j]=g[X].a;v[j]=g[X].b;
                        f={0,X,A,getxor(X,h),P,top};top=h;
                    }else{
                        if(!And(top))return false;
                        u[0]=g[top].a;v[0]=g[top].b;
                        f.C=top;f.Y=getxor(u[0],v[0]);
                    }
                    if(j && expect[j-1] && f.Y!=expect[j-1])return false;
                }
                // One product in each column shares the row's multiplier bit.
                auto other=[&](int p,int bit){
                    if(!And(p))return 0;
                    return g[p].a==bit?g[p].b:(g[p].b==bit?g[p].a:0);
                };
                int y=0;
                for(int p:{v[0],u[0]})if(!y && And(p))for(int bit:{g[p].a,g[p].b}){
                    bool ok=true;
                    for(int j=0;j<W;j++){
                        int a=other(u[j],bit),b=other(v[j],bit);
                        if(!(a|b) || (a&&b) || (r!=W-1 && mul.x[j]!=(a|b))){ok=false;break;}
                    }
                    if(ok){y=bit;break;}
                }
                if(!y)return false;
                mul.y[r]=y;
                for(int j=0;j<W;j++){
                    if(other(u[j],y))swap(u[j],v[j]);
                    row[j].pp=v[j];mul.x[j]=other(v[j],y);
                    expect[j]=u[j];
                }
                top=u[W-1];
            }
            int y=0;
            for(int j=1;j<W;j++){
                int p=expect[j-1];
                if(!And(p))return false;
                int a=g[p].a,b=g[p].b;
                if(b==mul.x[j])swap(a,b);
                if(a!=mul.x[j] || (j>1 && b!=y))return false;
                y=b;mul.rows[j].pp=p;
            }
            mul.y[0]=y;
            return true;
        };
        Mult mul{};mul.rows.resize(W*W);
        for(int i=n-1;i>=B;--i){
            if(len[i]!=W-1 || belong[i])continue;
            if(!extract(i,mul))continue;
            int id=blocks.size()+1;
            for(auto [b,X,A,Y,P,C]:mul.rows)for(int x:{b,X,A,Y,P,C})if(x){
                if(belong[x])return false;
                belong[x]=id;
            }
            blocks.push_back(mul);
        }
        return !blocks.empty();
    }
    bool schedule(vector<int>& order){
        int B=q.base,n=q.g.size(),m=blocks.size();
        vector<unsigned char> mark(n+m);
        vector<pair<int,int>> stack;
        auto push=[&](int x){
            if(x<B)return true;
            int u=belong[x]?n+belong[x]-1:x;
            if(!mark[u]){stack.emplace_back(u,0);mark[u]=1;return true;}
            return mark[u]==2;
        };
        for(int x:q.sinks){
            if(!push(x/2))return false;
            while(!stack.empty()){
                auto [u,j]=stack.back();
                if(j==(u<n?3:2*W)){
                    mark[u]=2;order.push_back(u<n?u:n-u-1);stack.pop_back();continue;
                }
                stack.back().second++;
                int y;
                if(u<n){auto a=q.g[u];y=j==0?a.a:j==1?a.b:a.s;}
                else{auto &a=blocks[u-n];y=j<W?a.x[j]:a.y[j-W];}
                if(!push(y))return false;
            }
        }
        return true;
    }
    unsigned char *cell[16][16];
    void kernels(Code& m){
        auto skip=m.skip();
        for(int j=0;j<W;j+=2)for(int mask=0;mask<16;mask++){
            if(mask && (j+4>W || (j&3)||__builtin_popcount(mask)!=2))continue;
            int count=mask?4:2;
            while(intptr_t(m.p)&31)m.emit(0x90);
            cell[j/2][mask]=m.p;
            int bits=mask?mask:3;
            int first=__builtin_ctz(bits),last=31-__builtin_clz(bits);
            for(int t=0;t<count;t++){
                int x=j+t;
                if(t==first||t==last){
                    int k=t==first?0:6;
                    m.op(0xdb,k,13,-(m.hot+x));
                    m.load(12,m.hot+32+x);
                    m.op(0xef,k+1,k,12);
                    m.op(0xdb,k+2,k,12);
                    if(x){
                        int carry=(t==first+1)?5:14;
                        m.op(0xef,k+3,k+1,carry);
                        m.op(0xdb,k+4,k+1,carry);
                        m.op(0xeb,k+5,k+4,k+2);
                        m.st(k+3,m.hot+32+x-1);
                        if(t==last && t+1<count)m.op(0x6f,14,0,11);
                    }else m.op(0x6f,5,0,2);
                }else{
                    m.op(0xdb,15,13,-(m.hot+x));
                    m.op(0xef,12,15,-(m.hot+32+x));
                    m.op(0xdb,15,15,-(m.hot+32+x));
                    if(x){
                        if(t==first+1)m.op(0xef,14,12,5);
                        else m.op(0xef,14,12,14);
                        m.st(14,m.hot+32+x-1);
                        m.op(0xdf,14,14,12);
                        m.op(0xeb,14,14,15);
                    }else m.op(0x6f,14,0,15);
                }
            }
            if(last+1==count)m.op(0x6f,14,0,11);
            m.emit(0xc3);
        }
        m.patch(skip);
    }
    template<class Vars,class Save>
    void gen(Code& m,int id,Vars& v,Save save){
        auto &mul=blocks[id];
        m.load(13,-v[mul.y[0]].loc);
        for(int j=0;j<W;j++){
            m.load(12,-v[mul.x[j]].loc);m.st(12,m.hot+j);
            if(j){
                m.op(0xdb,0,13,12);m.st(0,m.hot+32+j-1);
                save(mul.rows[j].pp,0);
            }
        }
        m.op(0xef,12,12,12);m.st(12,m.hot+32+W-1);
        for(int r=1;r<W;r++){
            m.load(13,-v[mul.y[r]].loc);
            for(int j=0;j<W;){
                int mask=0;
                if(!(j&3)){
                    int bits=0;
                    for(int i=0;i<4;i++){
                        auto [b,X,A,Y,P,C]=mul.rows[r*W+j+i];
                        for(int id:{b,X,A,Y,P,C})if(id && (v[id].next||v[id].head))bits|=1<<i;
                    }
                    if(__builtin_popcount(bits)<=2){
                        while(__builtin_popcount(bits)<2)bits|=bits+1;
                        mask=bits;
                    }
                }
                m.call(cell[j/2][mask]);
                for(int t=0;t<2;t++){
                    int x=j+(mask?(t?31-__builtin_clz(mask):__builtin_ctz(mask)):t),k=t*6;
                    auto [b,X,A,Y,P,C]=mul.rows[r*W+x];
                    save(b,k);
                    if(!x){if(Y)save(Y,1);save(C,2);}
                    else {
                        if(X){save(X,k+1);save(A,k+2);save(P,k+4);}
                        if(Y)save(Y,k+3);
                        save(C,k+5);
                    }
                }
                j+=(mask?4:2);
            }
            m.st(14,m.hot+32+W-1);
        }
    }
};

struct Compiler {
    Net &q; Code &m;
    int slots;
    struct Var {int loc,next,head,end;};
    struct Use {int a,b,s;};
    void build(){
        constexpr int R=14,INF=1000000000;
        int n=q.g.size(),B=q.base;
        vector<Var> v(n);
        vector<Use> use(n);
        vector<int> link(q.sinks.size());
        for(int i=0;i<(int)link.size();i++){
            int x=q.sinks[i]/2;
            link[i]=v[x].head;v[x].head=i+1;
        }
        RegisterFile rf{q};
        bool regfile=rf.recognize();
        vector<int> order;order.reserve(n+1);
        Multipliers mul{q};
        bool mult=!regfile && mul.recognize() && mul.schedule(order);
        if(!mult)order.clear();
        if(regfile){
            for(int i=B;i<n;i++)if(rf.mark[i]==3)order.push_back(i);
            order.push_back(0);
        }
        if(!mult)for(int i=B;i<n;i++)if(!regfile||!rf.mark[i])order.push_back(i);
        auto take=[&](int x,int t){if(!v[x].next)v[x].end=t;v[x].next=t;};
        for(int t=order.size();t>0;--t){
            int i=order[t-1];
            if(i<0){
                auto& u=mul.blocks[-1-i];
                for(int j=0;j<mul.W;j++){take(u.x[j],t);take(u.y[j],t);}
                continue;
            }
            if(!i){
                for(int x:rf.mask)take(x,t);
                for(int x:rf.data)take(x,t);
                continue;
            }
            auto g=q.g[i];
            use[i]={v[g.a].next,v[g.b].next,v[g.s].next};
            take(g.a,t);take(g.b,t);take(g.s,t);
        }
        m.start(B); if(!mult&&!regfile)m.extra();
        int val[R], next[R];
        for(int j=0;j<R;j++){val[j]=-1;next[j]=INF;}
        vector<int> pool,sPool; pool.reserve(n); sPool.reserve(n);
        int first=64;
        int small=B+first,limit=regfile?4800:1024;slots=B+limit;
        int fast=B;vector<int> fastPool;


        auto address=[&](int x){
            int d=x-q.f;
            if(!regfile || (unsigned)d>=4096)return x;
            return q.f+d%rf.width*rf.words+d/rf.width;
        };
        auto write=[&](int x,int reg,int aux=15){
            for(int l=v[x].head;l;l=link[l-1]){
                int j=l-1,slot=j<q.c.O?B+j:address(q.f+j-q.c.O);
                int r=reg;
                if(r<0){m.load(14,-r);r=14;}
                if(q.sinks[j]&1){m.op(0x76,aux,0,0);m.op(0xef,aux,aux,r);r=aux;}
                m.st(r,slot,6);
            }
        };
        for(int x=0;x<B;x++) {
            v[x].loc=x==0?-1:-address(x);
            if(v[x].head)write(x,v[x].loc);
        }
        auto materialize=[&](int x,int r){
            if(v[x].next){
                int loc;
                if(pool.empty())loc=slots++;
                else {loc=pool.back();pool.pop_back();}
                v[x].loc=-loc;m.st(r,loc);
            }
            if(v[x].head)write(x,r,mult?15:7);
        };
        if(regfile){
            rf.read(m,v,materialize);m.setbase();
        }
        if(mult)mul.kernels(m);
        int clock=0;
        for(int i:order){
            ++clock;
            if(i<=0){
                for(int j=0;j<R;j++)if(next[j]!=INF){
                    m.st(j,slots);v[val[j]].loc=-slots++;next[j]=INF;
                }
                if(i==0)rf.write(m,v,materialize);
                else {
                    mul.gen(m,-1-i,v,materialize);
                    auto& a=mul.blocks[-1-i];
                    for(int j=0;j<mul.W;j++)for(int x:{a.x[j],a.y[j]}){
                        if(v[x].end==clock && -v[x].loc>=B+limit){pool.push_back(-v[x].loc);v[x].end=0;}
                    }
                }
                continue;
            }
            auto g=q.g[i];auto u=use[i];
            int a=v[g.a].loc,b=v[g.b].loc,s=v[g.s].loc;
            auto update=[&](int r,int after){
                if(r>=0)next[r]=after?after:INF;

            };
            update(a,u.a);update(b,u.b);if(g.s)update(s,u.s);
            int d=0;
            for(int j=1;j<R;j++)if(next[j]>next[d])d=j;
            if(next[d]!=INF){
                int target;
                bool sh=v[val[d]].end<clock+limit && (small<B+limit || !sPool.empty());
                auto &p=sh?sPool:pool;
                if(m.wide && v[val[d]].end<clock+385 && (!fastPool.empty()||fast<B+first)){
                    if(fastPool.empty())target=fast++;
                    else {target=fastPool.back();fastPool.pop_back();}
                }else if(!p.empty()){target=p.back();p.pop_back();}
                else if(sh)target=small++;
                else target=slots++;
                m.st(d,target);
                v[val[d]].loc=-target;
            }
            auto release=[&](int r,int after){
                if(-r>=B && !after){if(-r<B+first)fastPool.push_back(-r);else if(-r<B+limit)sPool.push_back(-r);else pool.push_back(-r);}
            };
            release(a,u.a);release(b,u.b);if(g.s)release(s,u.s);
            val[d]=i;next[d]=v[i].next?v[i].next:INF;
            v[i].loc=d;
            m.gen(g,d,a,b,s);
            if(v[i].head)write(i,d);
        }
    }
};
template<int K> inline void stage(V* x){
    constexpr U M=~U(0)/((U(1)<<K)+1);
    const V mask=_mm256_set1_epi64x(M);
    for(int i=0;i<64;i+=2*K)for(int j=i;j<i+K;j++){
        V a=x[j],b=x[j+K];
        V t=(_mm256_srli_epi64(a,K)^b)&mask;
        x[j]=a^_mm256_slli_epi64(t,K);
        x[j+K]=b^t;
    }
}
inline void flip(V* x){stage<1>(x);stage<2>(x);stage<4>(x);stage<8>(x);stage<16>(x);stage<32>(x);}
void batch(const Circuit &c,int l, Code &m, int start, int end,U* out,V *mem,V* state){
    int qf=c.I+2,B=qf+c.F;
    int len=min(c.M-l,256);
    using Fn=void(*)(V*,V*,V*);
    auto fn=reinterpret_cast<Fn>(m.buf);
    int stride=(B+c.O+1)&~1;

    V *r=mem,*w=mem+stride, *v=mem+2*stride-B;
    if(start==0)memset(r,0,B*32);else memcpy(r,state,B*32);w[1]=_mm256_setzero_si256();
    alignas(32) U st[256], hash[256]={};
    if(start)copy(out+l,out+l+len,hash);
    for(int j=0;j<256;j++)st[j]=mix(c.seed^(l+j))+golden*start;
    for(int k=start;k<end;k++){
        for(int j=0;j<64;j++){
            int p=j*4;
            r[j+2]=_mm256_set_epi64x(mix(st[p+3]),mix(st[p+2]),mix(st[p+1]),mix(st[p]));
            for(int i=p;i<p+4;i++)st[i]+=golden;
        }
        flip(r+2);
        fn(v,w,r);
        for(int i=0;i<c.O;i++){
            V x=w[B+i];V y=_mm256_set1_epi64x(mix(k*c.O+i));
            for(int j=0;j<64;j++){
                V t=_mm256_cmpgt_epi64(_mm256_setzero_si256(),x);
                x=_mm256_add_epi64(x,x);
                ((V*)hash)[63-j]^=t&y;
            }
        }
        swap(r,w);
    }
    copy(hash,hash+len,out+l);
    if(end<c.T)memcpy(state,r,B*32);

}
}
std::vector<uint64_t> simulate(const Circuit& c){
    if(c.G<1000 || c.I!=64) return plain(c);
    Net q(c);q.create();q.prune();
    Code m(q.g.size()+q.sinks.size());
    if(m.buf==MAP_FAILED)return plain(c);
    Compiler cmp{q,m};cmp.build();
    if(!m.finish())return plain(c);
    std::vector<uint64_t> ans(c.M);
    int threads=cmp.slots<29000?8:((m.p-m.buf)>4800000?4:5);
    int stride=(cmp.slots+q.base+2*c.O+31)&~15;
    size_t bytes=size_t(stride)*threads*32;
    V* arena=(V*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(arena==MAP_FAILED)return plain(c);
    madvise(arena,bytes,MADV_HUGEPAGE);
    const int groups=(c.M+255)/256;
    V *states=new V[q.base*groups];
    vector<int> progress(groups);
    #pragma omp parallel num_threads(threads)
    {
        auto mem=arena+omp_get_thread_num()*stride;
        for(;;){
            int task=-1,begin=c.T;
            #pragma omp critical
            {
                for(int j=0;j<groups;j++)if(progress[j]<begin){begin=progress[j];task=j;}
                if(task>=0)progress[task]=c.T;
            }
            if(task<0)break;
            int end=min(c.T,begin+(begin*4>=c.T*3?32:96));
            batch(c,task*256,m,begin,end,ans.data(),mem,states+task*q.base);
            if(end<c.T){
                #pragma omp critical
                progress[task]=end;
            }
        }
    }
    delete[] states;
    munmap(arena,bytes);
    return ans;
}
