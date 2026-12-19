#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <cstring>
#include <memory>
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
using U = uint64_t;
constexpr U STEP = 0x9E3779B97F4A7C15ULL;
inline U scramble(U x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline U mix(U x) {return scramble(x+STEP);}

enum Op { AND=0xdb, ANDN=0xdf, OR=0xeb, XOR=0xef, MX=256, MXN };
struct Node { int a,b,c,op; };
struct Net {
    int B;
    vector<Node> v;
    vector<int> out;
    int emit(int op,int a,int b,int c=0) {
        int i=v.size(); v.push_back({a>>1,b>>1,c>>1,op}); return 2*i;
    }
    int land(int a,int b) {
        if (!a || !b || a==(b^1)) return 0;
        if (a==1 || a==b) return b;
        if (b==1) return a;
        if (a&1) return (b&1)?emit(OR,a,b)^1:emit(ANDN,a,b);
        return (b&1)?emit(ANDN,b,a):emit(AND,a,b);
    }
    int parity(int a,int b) {
        if (a<2) return a^b;
        if (b<2) return a^b;
        if ((a>>1)==(b>>1)) return (a^b)&1;
        return emit(XOR,a,b)^((a^b)&1);
    }
    int select(int s,int a,int b) {
        if (s&1) {s^=1;std::swap(a,b);}
        if (!s || a==b) return a;
        if (a==(b^1)) return parity(s,a);
        if (!a || a==s) return land(s,b);
        if (a==1 || a==(s^1)) return land(s,b^1)^1;
        if (!b || b==(s^1)) return land(s^1,a);
        if (b==1 || b==s) return land(s^1,a^1)^1;
        return emit(((a^b)&1)?MXN:MX,s,a,b) ^ (a&1);
    }
    static constexpr int HT=4096;
    int ht[HT]{};
    int emitSimple(int op,int a,int b,int c=0) {
        if (op>=MX)return emit(op,a,b,c);
        int u=a>>1,z=b>>1;
        if (op!=ANDN && u<z)std::swap(u,z);
        int &id=ht[(unsigned(u*317+z*103+op*43))&(HT-1)];
        if(id && v[id].a==u && v[id].b==z && v[id].op==op)return id*2;
        id=v.size();v.push_back({u,z,0,op});return id*2;
    }
    // Return the literal for y on the cofactor where x is true, when this
    // eliminates the top gate of y without adding a new operation.
    int restrictOn(int y,int x) {
        int j=y>>1,k=x>>1;
        if(j<k || j<B)return y;
        if(j==k)return y==x;
        auto [a,b,c,t]=v[j];
        int flip=y&1,h=(x&1)^1;
        if(t>=MX) {
            if(a==k)return flip^(h?(2*c+(t==MXN)):2*b);
            return y;
        }
        if(a!=k && b!=k)return y;
        int other=2*(k^a^b);
        if(t==XOR)return flip^other^h;
        if(t==ANDN){if(a==k)h^=1;else other^=1;}
        if(t==OR)return flip^(h?1:other);
        return flip^(h?other:0);
    }
    int bitAnd(int a,int b) {
        if(a>b)std::swap(a,b);
        if(a<2)return a?b:0;
        int r=restrictOn(b,a);
        if(r!=b) b=r;
        if(!b || a==(b^1))return 0;
        if(b==1 || a==b)return a;
        if(a&1)return (b&1)?emitSimple(OR,a,b)^1:emitSimple(ANDN,a,b);
        return (b&1)?emitSimple(ANDN,b,a):emitSimple(AND,a,b);
    }
    int bitXor(int a,int b) {
        if(a>b)std::swap(a,b);
        int bit=(a^b)&1;
        if(a<2)return a^b;
        int k=a>>1,j=b>>1;
        if(k==j)return bit;
        auto q=v[j];
        if((q.a==k || q.b==k) && q.op<MX) {
            int t=2*(q.a^q.b^k);
            switch(q.op) {
            case XOR:return bit^t;
            case AND:return bit^bitAnd(2*k,t^1);
            case OR:return bit^bitAnd(2*k+1,t);
            case ANDN:return bit^(q.a==k?(bitAnd(2*k+1,t^1)^1):bitAnd(2*k,t));
            }
        }
        return bit^emitSimple(XOR,a,b);
    }
    int bitMux(int s,int a,int b) {
        if(s&1){s^=1;std::swap(a,b);}
        if(!s || a==b)return a;
        a=restrictOn(a,s^1);b=restrictOn(b,s);
        if(a==b)return a;
        if(a==(b^1))return bitXor(a,s);
        if(!a || a==s)return bitAnd(s,b);
        if(a==1 || a==(s^1))return bitAnd(s,b^1)^1;
        if(!b || b==(s^1))return bitAnd(s^1,a);
        if(b==1 || b==s)return bitAnd(s^1,a^1)^1;
        return emit(((a^b)&1)?MXN:MX,s,a,b)^(a&1);
    }

    // Pack each original gate in one cache-line fragment and use an
    // iterative postorder. The resolved literal replaces the gate type.
    Net(const Circuit& ci) : B(2+ci.I+ci.F), out(ci.F+ci.O) {
        int mux=0,neg=0,same=0;
        for(int i=0;i<ci.G;i++){mux+=ci.type[i]==7;neg+=ci.type[i]==6;same+=ci.in0[i]==ci.in1[i];}
        const bool rewrite=neg>ci.G/20 && mux<ci.G/5 && same>ci.G/150;
        v.reserve(B+ci.G);v.resize(B);
        std::unique_ptr<Node[]> p(new Node[B+ci.G]);
        for(int i=0;i<B;i++)p[i]={0,0,0,~(i<2?i:i*2)};
        for(int i=0;i<ci.G;i++)p[i+B]={ci.in0[i],std::max(ci.in1[i],0),std::max(ci.in2[i],0),ci.type[i]};
        std::unique_ptr<int[]> pending(new int[ci.G+1]);
        for(int k=0;k<ci.F+ci.O;k++) {
            int z=k<ci.O?ci.F+k:k-ci.O;
            int x=k<ci.O?ci.out[k]:ci.d[z];
            int root=x,num=0;
            for(;;) {
                Node r=p[x];
                if(r.op>=0) {
                    int a=~p[r.a].op, b=~p[r.b].op, c=~p[r.c].op;
                    if((a|b|c)<0){
                        pending[num++]=x;
                        x=a<0?r.a:b<0?r.b:r.c;
                        continue;
                    }
                    int d;
                    if(r.op>=6)d=(r.op==6)?a^1:(rewrite?bitMux(a,b,c):select(a,b,c));
                    else if(r.op==2||r.op==5)d=(rewrite?bitXor(a,b):parity(a,b))^(r.op==5);
                    else {
                        int flip=(r.op==1||r.op==4);
                        d=(rewrite?bitAnd(a^flip,b^flip):land(a^flip,b^flip))^(flip^(r.op>=3));
                    }
                    p[x].op=~d;
                }
                if(!num)break;
                x=pending[--num];
            }
            out[z]=~p[root].op;
        }
    }

};

// Word-parallel evaluator for small inputs. Gates are in postorder.
vector<U> simple(const Circuit& c,const Net& n) {
    vector<U> ans(c.M);
    #pragma omp parallel for if(c.M>128) num_threads(16) schedule(static)
    for (int m=0;m<c.M;m+=64) {
        vector<U> w(n.v.size()),d(n.out.size()); U s[64];
        int size=std::min(64,c.M-m);
        for (int i=0;i<size;i++) s[i]=mix(c.seed^(m+i));
        for (int t=0;t<c.T;t++) {
            std::fill(w.begin()+2,w.begin()+2+c.I,U(0));
            for (int k=0;k<size;k++) {
                U x=scramble(s[k]+=STEP);
                for (int j=0;j<c.I;j++) w[2+j]|=((x>>j)&1)<<k;
            }
            for (int j=n.B;j<(int)n.v.size();j++) {
                auto [a,b,f,op]=n.v[j]; U x=w[a],y=w[b];
                switch(op) {
                case AND:w[j]=x&y;break;
                case ANDN:w[j]=~x&y;break;
                case OR:w[j]=x|y;break;
                case XOR:w[j]=x^y;break;
                case MX:w[j]=(~x&y)|(x&w[f]);break;
                case MXN:w[j]=(~x&y)|(x&~w[f]);break;
                }
            }
            for (int i=0;i<(int)d.size();i++) d[i]=w[n.out[i]>>1]^(-U(n.out[i]&1));
            for (int i=0;i<c.O;i++) {
                U h=mix(U(t)*c.O+i), a=d[c.F+i];
                for (int k=0;k<size;k++) if ((a>>k)&1) ans[m+k]^=h;
            }
            std::copy_n(d.data(),c.F,w.data()+2+c.I);
        }
    }
    return ans;
}

// Auxiliary nodes in the schedule are bundles of elementary gates. All
// intermediate results can still be tapped by the rest of the circuit.
struct Group {
    int kind=0,w=0,base=0;
    vector<int> in,out,after;
};
struct Groups {
    Net &n;
    vector<Group> groups;
    vector<int> owner,order;
    int width=0,rows=0,ports=0;
    bool commit(Group& g) {
        for (int x:g.out) if (owner[x]) return false;
        int num=int(groups.size())+1;
        for (int x:g.out) {
            if (owner[x]) {
                for (int y:g.out) owner[y]=0;
                return false;
            }
            owner[x]=num;
        }
        groups.emplace_back(std::move(g));return true;
    }
    void multipliers() {
        auto &v=n.v; int N=v.size(),B=n.B;
        // Find XOR/AND pairs, half adders, and full adders indexed by carry-in.
        vector<int> byA(N),next(N),xsum(N),full(N),half(N),last(N);
        for (int i=B;i<N;i++) if (v[i].op==AND) {
            int a=v[i].a;
            next[i]=byA[a];byA[a]=i;
        }
        for (int i=B;i<N;i++) if (v[i].op==XOR) {
            int a=v[i].a,b=v[i].b;
            int tries=8;
            for(int j=byA[a];j && tries--;j=next[j]) if(v[j].b==b) {
                xsum[j]=i;half[a]=j;last[b]=j;break;
            }
        }
        for(int i=B;i<N;i++) if(v[i].op==OR) {
            int g=v[i].a,h=v[i].b;
            if (xsum[g] && xsum[h] && v[h].a==xsum[g]) full[v[h].b]=i;
        }
        owner.assign(N,0);
        // First carry = (x1*y0) & (x0*y1); then a row of full adders,
        // with a half adder at the MSB of the first row only.
        for(int i=B;i<N;i++) if(xsum[i] && !owner[i] && full[i]) {
            int s=v[i].a,t=v[i].b;
            if(v[s].op!=AND||v[t].op!=AND) continue;
            int x[33]={v[t].a,v[s].a}, y[33]={v[s].b,v[t].b};
            int col[34]={},w=1,cin=i;
            while (w<32 && full[cin]) {
                int p=v[full[cin]].a,a=v[p].a,b=v[p].b;
                if (v[a].op!=AND || v[b].op!=AND || v[a].b!=y[0] || v[b].b!=y[1] || v[b].a!=x[w]) break;
                cin=full[cin];x[++w]=v[a].a;
            }
            ++w;
            if ((w!=8 && w!=16 && w!=32) || (width && w!=width)) continue;
            Group g;g.kind=1;g.w=w;
            g.out.reserve(w*w*6);
            col[1]=s;cin=i;
            for (int j=2;j<w;j++) {cin=full[cin];col[j]=v[v[cin].a].a;}
            for (int j=1;j<w;j++) g.out.push_back(col[j]);
            bool match=true;
            for (int r=1;r<w && match;r++) {
                cin=(r==1)?i:half[col[1]];
                int pp=v[cin].b;
                if (!cin || v[pp].op!=AND || v[pp].a!=x[0]) {match=false;break;}
                y[r]=v[pp].b;
                g.out.insert(g.out.end(),{pp,xsum[cin],cin});
                int lim=w-(r==1);
                for (int j=1;j<lim;j++) {
                    int cout=full[cin];
                    if (!cout) {match=false;break;}
                    int a=v[cout].a,b=v[cout].b,pp=v[a].b;
                    if (v[a].a!=col[j+1] || v[pp].op!=AND || v[pp].a!=x[j] || v[pp].b!=y[r]) {match=false;break;}
                    int sum=xsum[b];
                    g.out.insert(g.out.end(),{pp,xsum[a],a,sum,b,cout});
                    col[j]=sum;cin=cout;
                }
                if (!match) break;
                if (r==1) {
                    int cout=last[cin],pp=v[cout].a;
                    if (!cout || v[pp].op!=AND || v[pp].a!=x[w-1] || v[pp].b!=y[1]) {match=false;break;}
                    g.out.insert(g.out.end(),{pp,xsum[cout],cout});
                    col[w-1]=xsum[cout];cin=cout;
                }
                col[w]=cin;
            }
            if (!match) continue;
            g.in.insert(g.in.end(),x,x+w);g.in.insert(g.in.end(),y,y+w);
            if(commit(g)) width=w;
        }
    }
    void reads(int start) {
        auto &v=n.v;
        owner.assign(v.size(),0);
        for(int root=int(v.size())-1;root>=n.B;--root) {
            if(v[root].op!=MX || owner[root])continue;
            int j=root,h=0,sel[8];
            while(v[j].op==MX && v[j].a<n.B && h<8) {
                sel[h++]=v[j].a;j=v[j].b;
            }
            int m=1<<h;
            if(h<6 || (rows && m!=rows) || j<start || j>=start+4096/m)continue;
            int nodes[512];nodes[1]=root;
            bool ok=true;
            for(int l=0;l<h && ok;l++) for(int i=1<<l;i<2<<l;i++) {
                auto q=v[nodes[i]];
                if(q.op!=MX || q.a!=sel[l]) {ok=false;break;}
                nodes[2*i]=q.b;nodes[2*i+1]=q.c;
            }
            if(!ok) continue;
            for(int i=0;i<m;i++)if(nodes[m+i]!=j+i*(4096/m)){ok=false;break;}
            if(!ok)continue;
            Group g;g.kind=2;g.w=m;g.base=j;
            for(int l=h;l--;)g.in.push_back(sel[l]);
            g.out.assign(nodes+1,nodes+m);
            if(commit(g))rows=m;
        }
    }
    void writes(int start) {
        if(!rows)return;
        int bits=4096/rows;
        auto &v=n.v;
        int p=0,x=n.out[0]/2;
        while(v[x].op==MX && p<=24) {++p;x=v[x].b;}
        if(!p || p>24 || p%4 || x!=start)return;
        Group g;g.kind=3;g.w=bits;g.base=start;
        g.in.resize((bits+rows)*p);
        g.out.resize(4096*p);
        for(int r=0;r<rows;r++) for(int b=0;b<bits;b++) {
            int f=r*bits+b,x=n.out[f]/2;
            for(int k=p;k--;) {
                auto q=v[x];if(q.op!=MX)return;
                int &data=g.in[k*bits+b],&mask=g.in[p*bits+r*p+k];
                if((data&&data!=q.c)||(mask&&mask!=q.a))return;
                data=q.c;mask=q.a;
                g.out[r*bits*p+(k/4)*bits*4+b*4+(k&3)]=x;
                x=q.b;
            }
            if(x!=start+f)return;
        }
        if(commit(g))ports=p;
    }
    // Merge shared decoder prefixes. Hash collisions only miss opportunities.
    void merge() {
        int N=n.v.size();vector<int> copy(N),cache(32768);
        for(int j=0;j<n.B;j++)copy[j]=j;
        for(int j=n.B;j<N;j++) {
            copy[j]=j;
            if(owner[j])continue;
            Node &r=n.v[j];r.a=copy[r.a];r.b=copy[r.b];r.c=copy[r.c];
            if(r.c)continue;
            unsigned hash=(unsigned(r.a)*2654435761u+unsigned(r.b)*489179u+unsigned(r.op)*65539u);
            int &k=cache[hash>>17];
            if(k && n.v[k].a==r.a && n.v[k].b==r.b && n.v[k].op==r.op)copy[j]=k;
            else k=j;
        }
        for(auto& group:groups)for(int& x:group.in)x=copy[x];
        for(int& x:n.out)x=2*copy[x/2]+(x&1);
    }
    bool schedule() {
        // Collapse only if the resulting graph is acyclic too.
        int N=n.v.size();
        vector<uint8_t> seen(N+groups.size());
        vector<int> stack;
        auto push=[&](int j){if(j>=n.B) stack.push_back(owner[j]?N+owner[j]-1:j);};
        order.reserve(N-n.B);
        for(int pass=0;pass<2;pass++) {
            int cut=n.out.size()-64;
            for(int j=pass?0:cut;j<(pass?cut:int(n.out.size()));j++) {
                push(n.out[j]>>1);
                while(!stack.empty()) {
                    int x=stack.back();stack.pop_back();
                    if(x<0) {
                        x=~x;seen[x]=2;order.push_back(x>=N?~(x-N):x);continue;
                    }
                    if(seen[x]==2) continue;
                    if(seen[x]) return false;
                    seen[x]=1;stack.push_back(~x);
                    if (x>=N) {
                        for(int k:groups[x-N].in) push(k);
                    } else {
                        auto q=n.v[x];push(q.c);push(q.b);push(q.a);
                    }
                }
            }
        }
        return true;
    }
    Groups(Net& net,const Circuit& c):n(net) {
        if (c.G>=50000 && c.O==64) {
            int mux=0,other=0;
            for(int i=0;i<c.G;i++){mux+=c.type[i]==7;other+=c.type[i]>2;}
            if (other<c.G/8) multipliers();
            if (mux>c.G/2 && c.F>=4096) {
                reads(c.I+2);writes(c.I+2);if(ports)merge();
            }
        }
        if (!groups.empty() && schedule()) return;
        groups.clear();order.clear();width=rows=ports=0;
        order.reserve(n.v.size()-n.B);
        for (int i=n.B;i<(int)n.v.size();i++)order.push_back(i);
    }
};


// Emit straight line AVX2 code for 256 independent input sequences.
// SysV: rdi = current state; rsi = next state + outputs; rdx = spills.
struct Asm {

    bool compact=false;
    struct Encoding { uint64_t bits; int size,left; };
    Encoding enc[320];int bound=0;
    void prelude(){
        if(!compact)return;
        byte(0x53);byte(0x55);
        for(int i=4;i<8;i++){byte(0x41);byte(0x50+i);}
        int bases[]={0,1,3,8,9,10,2},ix[]={5,11,12,13,14,15};
        int baseAddr[]={4,12,20,28,36,44,0}, indexAddr[]={63,70,127,42,93,49};
        for(int j=0;j<6;j++) {
            int reg=bases[j];byte(reg>=8?0x4c:0x48);byte(0x8d);byte(0x82+8*(reg&7));word(baseAddr[j]*32);
            if(ix[j]>=8)byte(0x41);
            byte(0xb8+(ix[j]&7));word(32*indexAddr[j]);
        }
        // Assign the least expensive addressing form to the most frequently
        // used logical slots. Distinct slots must have distinct addresses.
        Encoding best[640]{};
        for(int j=0;j<=6;j++)for(int k=-1;k<6;k++)for(int s=0;s<(k<0?1:4);s++)for(int d=-4;d<4;d++){
            int m=baseAddr[j]+d+(k<0?0:indexAddr[k]<<s);
            if(unsigned(m)>=640)continue;
            int b=bases[j],i=k<0?-1:ix[k];
            bool ext=b>=8||i>=8;
            uint8_t *save=p;
            if(!ext){byte(0xc5);byte(0xfd);}else{byte(0xc4);byte(0xe1^((b&8)<<2)^(i>=8?64:0));byte(0x7d);}
            byte(0);byte((d?0x40:0)+(i<0?b&7:4));
            if(i>=0)byte((s<<6)+((i&7)<<3)+(b&7));
            if(d)byte(32*d);
            int sz=p-save;word(0);p=save;
            Encoding &e=best[m];
            if(e.size==0 || e.size>sz){e.size=sz;e.left=ext?8:0;std::memcpy(&e.bits,save,8);}
        }
        for(int size=4;size<=7;size++)for(auto& e:best)if(e.size==size && bound<320)enc[bound++]=e;
    }
    void restore(){
        if(!compact)return;
        for(int i=7;i>=4;i--){byte(0x41);byte(0x58+i);}
        byte(0x5d);byte(0x5b);
    }
    inline void nearby(int op,int d,int x,int off){
        const auto& e=enc[off];
        uint64_t add=(uint64_t(x<<11)|(uint64_t(op)<<16)|(uint64_t(d&7)<<27))<<e.left;
        uint64_t u=e.bits^add^((d&8)<<12);
        std::memcpy(p,&u,8);p+=e.size;
    }

    uint8_t *code,*p;
    size_t cap;
    Asm(size_t count) : cap((1<<20)+count*80) {
        code=p=(uint8_t*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (code!=MAP_FAILED) madvise(code,cap,MADV_HUGEPAGE);
    }
    ~Asm(){if(code!=MAP_FAILED)munmap(code,cap);}
    bool seal() {return mprotect(code,p-code,PROT_READ|PROT_EXEC)==0;}
    void byte(int b){ *p++=b; }
    void word(int b){ std::memcpy(p,&b,4);p+=4; }
    void reg(int op,int dst,int x,int y) {
        int h=0x7d ^ (x<<3);
        if (y<8) {byte(0xc5);byte(h|((~dst&8)<<4));}
        else {byte(0xc4);byte(0x41|((~dst&8)<<4));byte(h);}
        byte(op);byte(0xc0+((dst&7)<<3)+(y&7));
    }
    void mem(int op,int dst,int x,int base,int off) {
        if(compact && base==2 && off<bound){nearby(op,dst,x,off);return;}
        if(compact && base==2)off+=640;
        word(0x8000fdc5u ^ ((dst&8)<<12) ^ (x<<11) ^ (op<<16) ^ ((dst&7)<<27) ^ (base<<24));word(off*32);
    }
    // One multiplication row is emitted as a sequence of short reusable
    // routines. Save sums for the next row, and expose each gate either in
    // a register or in the small scratch area, for arbitrary external taps.
    struct Row { uint8_t *ptr; int cnt,loc[192]; };
    Row mul[3][4]{};
    int chunk=8;
    void buildMul(int w) {
        for(int j=1;j<w;j+=8) {
            Row &t=mul[0][j/8];t.ptr=p;
            for(int i=j;i<w && i<j+8;i++) {
                mem(AND,i-j,13,2,i);mem(0x7f,i-j,0,2,32+i);
                t.loc[t.cnt++]=i-j;
            }
            byte(0xc3);
        }
        for(int kind=1;kind<=2;kind++)for(int start=0;start<w;start+=chunk) {
            Row &t=mul[kind][start/chunk];t.ptr=p;
            int end=std::min(w,start+chunk);
            int kept=0,cin=12;
            auto pick=[&](int fallback) {return kept<8?kept++:fallback;};
            auto keep=[&](int r,int sumSlot=0){
                int slot=0;
                if(sumSlot) {
                    mem(0x7f,r,0,2,sumSlot);slot=sumSlot;
                } else if(r>=8 && r!=12) {
                    slot=80+t.cnt;mem(0x7f,r,0,2,slot);
                }
                t.loc[t.cnt++]=slot?-slot:r;
            };
            for(int i=start;i<end;i++) {
                int pp=pick(8);mem(AND,pp,13,2,i);keep(pp);
                if(i==0) {
                    int sum=pick(11);mem(XOR,sum,pp,2,33);keep(sum);
                    cin=pick(10);mem(AND,cin,pp,2,33);keep(cin);
                } else if(kind==1 && i==w-1) {
                    reg(XOR,11,cin,pp);keep(11,32+i);
                    reg(AND,12,cin,pp);keep(12,32+w);
                } else {
                    int x=pick(9);mem(XOR,x,pp,2,33+i);keep(x);
                    int g=pick(10);mem(AND,g,pp,2,33+i);keep(g);
                    reg(XOR,11,cin,x);keep(11,32+i);
                    int h=pick(9);reg(AND,h,cin,x);keep(h);
                    cin=i==end-1?12:pick(12);
                    reg(OR,cin,g,h);keep(cin,cin==12 && i!=end-1?80+t.cnt:0);
                    if(i==w-1) mem(0x7f,cin,0,2,32+w);
                }
            }
            byte(0xc3);
        }
    }
    int rows=0,ports=0;
    int physical(int id) const {
        unsigned f=unsigned(id-66);
        if(rows && f<4096) {
            int w=4096/rows;
            return 66+int(f%w)*rows+int(f/w);
        }
        return id;
    }
    void point(int id) {byte(0x48);byte(0x8d);byte(0x8f);word(32*physical(id));}
    struct TreeCall {
        uint8_t *ptr;
        int regs[64];
    };
    TreeCall tree[3][32]{};
    int batch=32;
    void buildRead() {
        int level=0;
        // levels count from the bottom, selectors 0..log(step)-1 live above scratch registers
        for(int size=rows;size>1;level++) {
            int step=std::min(batch,size),depth=__builtin_ctz(step),s0=14-depth;
            for(int j=0;j<size;j+=step) {
                TreeCall &k=tree[level][j/step];k.ptr=p;
                int base=level?2:1,off=level==1?128:level==2?160:0;
                int saved=0,avail=(1<<s0)-1;
                int keep=std::min(step-1,s0-1);
                auto calc=[&](auto&& calc,int col,int span)->int {
                    int l=__builtin_ctz(span)-1;
                    int node=(step+col)/span;
                    int s=s0+l;
                    int a=-1,b=-1;
                    if(span!=2){
                        a=calc(calc,col,span/2);b=calc(calc,col+span/2,span/2);
                        if(k.regs[2*node]<0) avail|=1<<a;
                        if(k.regs[2*node+1]<0) avail|=1<<b;
                    }
                    int r=__builtin_ctz(avail);avail^=1<<r;
                    if(span==2){
                        mem(ANDN,r,s,base,off+j+col);
                        mem(AND,14,s,base,off+j+col+1);
                    } else {
                        reg(AND,14,s,b);reg(ANDN,r,s,a);
                    }
                    reg(OR,r,r,14);
                    if(node<=keep){k.regs[node]=r;}
                    else {k.regs[node]=-(saved+1);mem(0x7f,r,0,2,++saved);}
                    return r;
                };
                int r=calc(calc,0,step);
                if(size>step)mem(0x7f,r,0,2,(level?160:128)+j/step);
                byte(0xc3);
            }
            size/=step;
        }
    }
    struct Update { uint8_t *ptr; int reg[8][8]; };
    Update update[6][32]{};
    int block=8,lanes=4;
    void buildWrite(){
        int bits=4096/rows;
        for(int j=0;j<ports;j+=block)for(int b=0;b<bits;b+=lanes) {
            Update &k=update[j/block][b/lanes];k.ptr=p;
            int p=std::min(ports-j,block);
            int left=14-block;
            for(int i=0;i<p;i++)for(int h=0;h<lanes;h++) {
                int mask=14-block+i;
                // The last few stages stay in registers.
                int r=h,save=0;
                if((p-i)*lanes<=left)r=h+(p-1-i)*lanes;
                else save=i*lanes+h+1;
                if(!i)mem(ANDN,r,mask,j?2:1,j?64+b+h:(b+h)*rows);
                else {
                    int prev=k.reg[h][i-1];if(prev<0)prev=h;
                    reg(ANDN,r,mask,prev);
                }
                mem(AND,14,mask,2,256+(j+i)*bits+b+h);
                reg(OR,r,r,14);
                if(save)mem(0x7f,r,0,2,save);
                k.reg[h][i]=save?-save:r;
                if(i+1==p && j+p<ports)mem(0x7f,r,0,2,64+b+h);
            }
            byte(0xc3);
        }
    }    void entries(const Groups& g) {
        rows=g.rows;ports=g.ports;
        byte(0xe9);uint8_t *fix=p;word(0);
        if(g.width) buildMul(g.width);
        if(rows) buildRead();
        if(ports) buildWrite();
        int len=int(p-fix-4);std::memcpy(fix,&len,4);
    }

    void start() {
        word(0xfa1e0ff3); // endbr64
        reg(0x76,15,15,15); // all ones
    }
    void finish(){word(0xc377f8c5);} // vzeroupper; ret
};

constexpr int NEVER=1<<29;
struct Value { int last=-1,first=NEVER,r=-1,mem=-1,head=-1; };
struct Uses {int a,b,c;};
struct Builder {
    static constexpr int NR=14;
    Net& n; Asm& a;
    vector<Value> val;
    vector<int> link;
    vector<int> free;
    int pos=0,cold=640;vector<int> coldFree;
    static constexpr int HOT=640;
    int home[NR]{},slots=0;
    alignas(32) int when[16]{};
    unsigned unused=(1u<<NR)-1;
    void spill(int r) {
        Value &v=val[home[r]];
        if (when[r]!=NEVER && v.mem<0) {
            v.mem=alloc(v.last);a.mem(0x7f,r,0,2,v.mem);
        }
        v.r=-1;
    }
    int partition=NEVER,splitLo=0,splitHi=0;
    vector<int> ends;
    static constexpr int BITS=10;
    int alloc(int last) {
        if(last>=partition && pos<partition)return ends[(last-partition)>>BITS]++;
        if(a.compact && ((last-pos>1500) || (slots==HOT && free.empty()))){
            if(coldFree.empty())return cold++;
            int t=coldFree.back();coldFree.pop_back();return t;
        }
        if(free.empty())return slots++;
        int s=free.back();free.pop_back();return s;
    }
    int take() {
        if(unused){int r=__builtin_ctz(unused);unused&=unused-1;return r;}
        __m256i a=_mm256_load_si256((__m256i*)when);
        __m256i b=_mm256_load_si256((__m256i*)(when+8));
        __m256i t=_mm256_max_epi32(a,b);
        auto m=_mm_max_epi32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
        m=_mm_max_epi32(m,_mm_shuffle_epi32(m,0x4e));
        m=_mm_max_epi32(m,_mm_shuffle_epi32(m,0xb1));
        __m256i key=_mm256_broadcastsi128_si256(m);
        unsigned mask=_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a,key)))
                   | (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(b,key)))<<8);
        int r=__builtin_ctz(mask);
        spill(r);
        return r;
    }
    int load(int id,int pos) {
        Value &v=val[id];
        if (v.r>=0) return v.r;
        int r=take(); home[r]=id;when[r]=pos;v.r=r;
        a.mem(0x6f,r,0,id<n.B?7:2,v.mem);
        return r;
    }
    void consumed(int id,int pos) {
        auto &v=val[id]; if (v.r>=0) {when[v.r]=pos;if(pos==NEVER)unused|=1u<<v.r;}
    }
    void release(int id,int pos) {
        if (pos==NEVER && id>=n.B && val[id].mem>=0) {
            if(val[id].mem>=splitLo && val[id].mem<splitHi)return;
            if(a.compact && val[id].mem>=HOT)coldFree.push_back(val[id].mem);
            else free.push_back(val[id].mem);
        }
    }
    void write(int id,int r) {
        if(r==14){
            for(int j=val[id].head;j>=0;j=link[j]) if(!(n.out[j]&1))a.mem(0x7f,r,0,6,a.physical(j+2+cI));
            bool neg=false;
            for(int j=val[id].head;j>=0;j=link[j]) if(n.out[j]&1){if(!neg)a.reg(XOR,14,r,15);neg=true;a.mem(0x7f,r,0,6,a.physical(j+2+cI));}
            return;
        }
        bool inv=false;
        for (int j=val[id].head;j>=0;j=link[j]) {
            int neg=n.out[j]&1;
            if (neg && !inv) {a.reg(XOR,14,r,15); inv=true;}
            a.mem(0x7f,neg?14:r,0,6,a.physical(j+2+cI));
        }
    }
    void save(int id,int r) {
        Value &v=val[id];
        if(v.first<NEVER) {v.mem=alloc(v.last);a.mem(0x7f,r,0,2,v.mem);}
        if(v.head>=0)write(id,r);
    }
    void read(int id,int r) {a.mem(0x6f,r,0,id<n.B?7:2,val[id].mem);}
    void group(Group& g) {
        for(int k=0;k<NR;k++) {spill(k);when[k]=NEVER;home[k]=0;}
        unused=(1u<<NR)-1;
        int idx=0;
        if(g.kind==1){
            int w=g.w;
            for(int j=0;j<w;j++) {read(g.in[j],0);a.mem(0x7f,0,0,2,j);}
            read(g.in[w],13);
            auto row=[&](const Asm::Row& k){
                a.byte(0xe8);a.word(int(k.ptr-a.p-4));
                for(int j=0;j<k.cnt;j++){
                    int id=g.out[idx++];
                    if(val[id].first==NEVER && val[id].head<0)continue;
                    int r=k.loc[j];
                    if(r<0){a.mem(0x6f,8,0,2,-r);r=8;}
                    save(id,r);
                }
            };
            for(int j=0;j<w/8;j++) row(a.mul[0][j]);
            for(int i=1;i<w;i++) {
                read(g.in[w+i],13);
                for(int j=0;j<w;j+=a.chunk) row(a.mul[1+(i>1)][j/a.chunk]);
            }
        } else if(g.kind==2) {
            a.point(g.base);
            int level=0,shift=0;
            for(int size=g.w;size>1;level++) {
                int step=std::min(a.batch,size),depth=__builtin_ctz(step);
                for(int j=0;j<depth;j++)read(g.in[shift+j],14-depth+j);
                for(int j=0;j<size/step;j++){
                    auto &k=a.tree[level][j];
                    a.byte(0xe8);a.word(int(k.ptr-a.p-4));
                    for(int m=1;m<step;m*=2)for(int q=0;q<m;q++) {
                        int id=g.out[(size/step+j)*m+q-1];
                        if(val[id].first==NEVER && val[id].head<0) continue;
                        int r=k.regs[m+q];
                        if(r<0){a.mem(0x6f,14,0,2,-r);r=14;}
                        save(id,r);
                    }
                }
                size/=step;shift+=depth;
            }
        } else if(g.kind==3) {
            int p=a.ports;
            for(int i=0;i<p*g.w;i++){read(g.in[i],0);a.mem(0x7f,0,0,2,256+i);}
            for(int row=0;row<a.rows;row++) {
                a.point(g.base+row*g.w);
                for(int j=0;j<p;j+=a.block) {
                    int cnt=std::min(p-j,a.block);
                    for(int i=0;i<cnt;i++)read(g.in[g.w*p+row*p+j+i],14-a.block+i);
                    for(int b=0;b<g.w;b+=a.lanes) {
                        auto &k=a.update[j/a.block][b/a.lanes];
                        a.byte(0xe8);a.word(int(k.ptr-a.p-4));
                        for(int h=0;h<a.lanes;h++)for(int z=0;z<cnt;z++) {
                            int id=g.out[row*g.w*p+((j+z)/4)*g.w*4+(b+h)*4+(z&3)];
                            if(val[id].first==NEVER && val[id].head<0)continue;
                            int r=k.reg[h][z];
                            if(r<0){a.mem(0x6f,14,0,2,-r);r=14;}
                            save(id,r);
                        }
                    }
                }
            }
        }
        for(int j=0;j<(int)g.in.size();j++)release(g.in[j],g.after[j]);
    }
    int cI;
    Builder(Net& net,Asm& code,int I,Groups& gr) : n(net),a(code),val(n.v.size()),link(n.out.size()),cI(I) {
        int count=n.v.size();a.compact=gr.groups.empty();slots=a.compact?0:256+(gr.ports?gr.ports*4096/gr.rows:0);
        a.start();a.entries(gr);a.prelude();
        for (int i=0;i<n.B;i++) val[i].mem=a.physical(i);
        for (int j=0;j<(int)n.out.size();j++) {
            Value& t=val[n.out[j]>>1]; link[j]=t.head;t.head=j;
        }
        std::unique_ptr<Uses[]> nxt(new Uses[count]);
        // Work backwards to remove unreachable operations and compute next uses.
        for (int pos=int(gr.order.size())-1;pos>=0;pos--) {
            int i=gr.order[pos];
            if(i<0){
                auto &g=gr.groups[~i];g.after.resize(g.in.size());
                for(int j=int(g.in.size())-1;j>=0;j--) {
                    auto &s=val[g.in[j]];if(s.last<0)s.last=pos;g.after[j]=s.first;s.first=pos;
                }
                continue;
            }
            auto &q=n.v[i];
            if (val[i].first==NEVER && val[i].head<0) {q.op=0;continue;}
            nxt[i]={val[q.a].first,val[q.b].first,val[q.c].first};
            if(val[q.a].last<0)val[q.a].last=pos;
            if(val[q.b].last<0)val[q.b].last=pos;
            if(q.c && val[q.c].last<0)val[q.c].last=pos;
            val[q.a].first=val[q.b].first=pos;
            if (q.c) val[q.c].first=pos;
        }
        // For long connections across a cut, order memory by both producer
        // and consumer: coarse buckets at the read end, sequential writes
        // within each bucket. Keep short-lived values in a recycling pool.
        if(!a.compact && gr.order.size()>42000){
            partition=int(gr.order.size())-(gr.width?39000:35500);
            ends.resize(((gr.order.size()-partition)>>BITS)+1);
            auto mark=[&](int i){int last=val[i].last;if(last>=partition)++ends[(last-partition)>>BITS];};
            for(int p=0;p<partition;p++){
               int i=gr.order[p];
               if(i>=0)mark(i);else for(int q:gr.groups[~i].out)mark(q);
            }
            splitLo=slots;
            for(int &offset:ends){int n=offset;offset=slots;slots+=n;}
            splitHi=slots;
        }
        std::fill_n(when,NR,NEVER);
        for (int i=0;i<n.B;i++) if (val[i].head>=0) {
            a.mem(0x6f,0,0,7,val[i].mem);write(i,0);
        }
        for (pos=0;pos<(int)gr.order.size();pos++) {
            int i=gr.order[pos];
            if(i<0) {group(gr.groups[~i]);continue;}
            auto [x,y,z,op]=n.v[i]; if (!op) continue;
            auto [nx,ny,nz]=nxt[i];
            if (op<MX && op!=ANDN && val[x].r<0 && val[y].r>=0) {
                std::swap(x,y);std::swap(nx,ny);
            }
            int rx=load(x,pos);
            int ry=val[y].r;
            int rz=(op==MXN)?load(z,pos):val[z].r;
            consumed(x,nx);consumed(y,ny);if (z) consumed(z,nz);
            int r=take();
            auto bin=[&](int op,int dst,int left,int right,int id) {
                if (right>=0) a.reg(op,dst,left,right);
                else a.mem(op,dst,left,id<n.B?7:2,val[id].mem);
            };
            if (op<MX) bin(op,r,rx,ry,y);
            else {
                bin(ANDN,14,rx,ry,y);
                if (op==MXN) a.reg(ANDN,r,rz,rx);
                else bin(AND,r,rx,rz,z);
                a.reg(OR,r,14,r);
            }
            release(x,nx);release(y,ny);if (z) release(z,nz);
            home[r]=i; when[r]=val[i].first; val[i].r=r;
            if(when[r]==NEVER)unused|=1u<<r;
            if (val[i].head>=0) write(i,r);
        }
        if(a.compact)slots=cold+640;
        a.restore();
        a.finish();
    }
};


struct alignas(32) Vec { __m256i x; };
template<int K=1> inline void transpose(Vec *v) {
    __m256i mask=_mm256_set1_epi64x(~U(0)/((U(1)<<K)+1));
    for (int i=0;i<64;i+=2*K) for (int j=i;j<i+K;j++) {
        __m256i a=v[j].x,b=v[j+K].x;
        __m256i q=_mm256_and_si256(mask,_mm256_xor_si256(_mm256_srli_epi64(a,K),b));
        v[j].x=_mm256_xor_si256(a,_mm256_slli_epi64(q,K));
        v[j+K].x=_mm256_xor_si256(b,q);
    }
    if constexpr(K<32) transpose<K*2>(v);
}
using Eval=void(*)(Vec*,Vec*,Vec*);
void simulateAll(const Circuit& c, Eval eval,int slots,U *dest,int nth) {
    int stride=2+c.I+c.F+c.O;
    #pragma omp parallel num_threads(nth)
    {
        std::unique_ptr<Vec[]> mem(new Vec[2*stride+slots+64]);
        #pragma omp for schedule(dynamic,1)
        for(int m=0;m<c.M;m+=256) {
            Vec *state=mem.get(),*next=state+stride,*temp=next+stride;
            state[0].x=next[0].x=_mm256_setzero_si256();
            alignas(32) U seed[256]; Vec hash[64]{};
            for(int j=0;j<256;j++)seed[j]=mix(c.seed^(m+j));
            std::memset(state+2+c.I,0,c.F*sizeof(Vec));
            for (int t=0;t<c.T;t++) {
                for (int i=0;i<64;i++) {
                    int j=4*i;
                    state[2+i].x=_mm256_set_epi64x(scramble(seed[j+3]+=STEP),scramble(seed[j+2]+=STEP),
                        scramble(seed[j+1]+=STEP),scramble(seed[j]+=STEP));
                }
                transpose(state+2);
                eval(state,next,temp);
                for (int j=0;j<c.O;j++) {
                    __m256i h=_mm256_set1_epi64x(mix(U(t)*c.O+j));
                    __m256i b=next[stride-c.O+j].x;
                    for (int k=0;k<64;k++) {
                        __m256i mask=_mm256_cmpgt_epi64(_mm256_setzero_si256(),b);
                        hash[63-k].x=_mm256_xor_si256(hash[63-k].x,_mm256_and_si256(h,mask));
                        b=_mm256_add_epi64(b,b);
                    }
                }
                std::swap(state,next);
            }
            std::memcpy(dest+m,hash,std::min(256,c.M-m)*sizeof(U));
        }
    }
}

} // namespace

std::vector<uint64_t> simulate(const Circuit& c) {
    Net n(c);
    if (c.G<1024 || c.I!=64) return simple(c,n);
    Asm a(n.v.size()+n.out.size());
    if (a.code==MAP_FAILED) return simple(c,n);
    Groups gr(n,c);
    int slots=Builder(n,a,c.I,gr).slots;
    if (!a.seal()) return simple(c,n);
    vector<U> ans(c.M);
    int threads=gr.width?(gr.width==8?5:6):gr.rows?(gr.rows==64?4:6):(a.p-a.code<2400000?8:4);
    simulateAll(c,(Eval)a.code,slots,ans.data(),threads);
    return ans;
}