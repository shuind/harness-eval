#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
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
using namespace std;
using U=uint64_t;
constexpr U inc=0x9E3779B97F4A7C15ULL;
inline U mix(U z){
    z+=inc;
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;
    z=(z^(z>>27))*0x94D049BB133111EBULL;
    return z^(z>>31);
}
// Nodes in evaluation order. Negations travel along the edges, so most
// operations cost just one vector instruction. The mux may negate its b arm.
enum Op : int {And=0xdb, Andn=0xdf, Or=0xeb, Xor=0xef, Mux=1, MuxN=2};
struct Gate { int x,y,z,op; };
struct Graph {
    int base;
    vector<Gate> g;
    vector<int> roots;
    vector<int> last;
    vector<int> column;
    int make(int x,int y,int z,int type){
        int inv=0,op;
        if(type==6) return x^1;
        if(type==7){
            if(x&1) swap(y,z);
            x&=~1;
            if(x==0||y==z) return y;
            if((y^z)==1) return binary(x,y,2);
            if(y<2) return binary(x^y,z, y);
            if(z<2) return binary(x^z^1,y,z);
            if((x^y)<2) return binary(x^(y&1),z,y&1);
            if((x^z)<2) return binary(x^(z&1),y,1-(z&1));
            inv=y&1;
            op=Mux+((y^z)&1);
        }else return binary(x,y,type);
        g.push_back({x>>1,y>>1,z>>1,op});
        return 2*(int(g.size())-1)+inv;
    }
    int binary(int x,int y,int type){
        int inv=(type>=3);type-=3*inv;
        int op;
        if(type==2){
            if(x<2) return y^x^inv;
            if(y<2) return x^y^inv;
            if((x^y)<2) return (x^y)^inv;
            op=Xor; inv^=(x^y)&1;
        }else{
            x^=type; y^=type; inv^=type;
            if(!x||!y||(x^y)==1)return inv;
            if(x==y||y==1)return x^inv;
            if(x==1)return y^inv;
            if((x&y)&1) {op=Or;inv^=1;}
            else if((x^y)&1){op=Andn;if(y&1)swap(x,y);}
            else op=And;
        }
        g.push_back({x>>1,y>>1,0,op});
        return 2*(int(g.size())-1)+inv;
    }
    // A half-adder produces two outputs with identical inputs. Schedule
    // these outputs together even if DFS discovers one much later.
    void pairUp(vector<int>& mate){
        vector<int> table(g.size());
        for(int i=base;i<int(g.size());i++){
            auto [x,y,z,op]=g[i];
            if(op!=And&&op!=Xor)continue;
            int& u=table[max(x,y)];
            if(u && g[u].x==x&&g[u].y==y&&g[u].op!=op&&!mate[u])mate[u]=i,mate[i]=u;
            u=i;
        }
    }
    // Contract ripple carry chains, then order the contracted DAG by DFS.
    // This keeps a whole chain together; each sum is computed at the
    // same time as the corresponding carry, regardless of other taps.
    bool orderRows(const vector<int> &mate) {
        int n=g.size();
        vector<int> f(n),group(n),next(n);
        for(int i=base;i<n;i++){
            auto [x,y,z,t]=g[i];
            if(t==Or && g[x].op==And && g[y].op==And && mate[x] && mate[y] && g[y].x==mate[x]){
                if(f[x]||f[y])return false;
                f[x]=f[y]=f[i]=f[mate[x]]=f[mate[y]]=i;
            }
        }
        vector<int> tails(n),head(n),fan(n),col(n);
        for(int i=base;i<n-50000;i++){auto [x,y,z,t]=g[i];fan[x]++;fan[y]++;fan[z]++;}
        for(int i=base;i<n;i++)if(f[i]==i){
            int x=g[i].x,y=g[i].y,c=g[y].y,v=g[x].y;
            int row=(f[c]==c?group[c]:0);
            if(!row)row=i;
            col[i]=row==i?1:col[c]+1;
            auto add=[&](int j){
                group[j]=row;
                if(tails[row]) next[tails[row]]=j;
                else head[row]=j;
                tails[row]=j;
            };
            if(g[v].op==And&&!f[v]&&!group[v]&&!mate[v]&&fan[v]==2)add(v);
            add(x);add(mate[x]);add(y);add(mate[y]);add(i);
        }
        for(int i=base;i<n;i++)if(!group[i])group[i]=head[i]=i;
        vector<Gate> nw(base);nw.reserve(n);
        vector<int> id(n);
        for(int i=0;i<base;i++)id[i]=i;
        vector<int> stack;
        vector<char> state(n);
        for(int start:roots){
            if((start>>1)<base)continue;
            stack.push_back(group[start>>1]);
            while(!stack.empty()){
                int u=stack.back();stack.pop_back();
                if(u<0){
                    u=~u;state[u]=2;
                    for(int i=head[u];i;i=next[i]){
                        auto [x,y,z,t]=g[i];
                        if(!id[x]||!id[y]||(z&&!id[z]))return false;
                        id[i]=nw.size();nw.push_back({id[x],id[y],id[z],t});
                    }
                    continue;
                }
                if(state[u]==2)continue;
                if(state[u])return false;
                state[u]=1;stack.push_back(~u);
                for(int i=head[u];i;i=next[i]){
                    auto [x,y,z,t]=g[i];
                    auto want=[&](int j){if(j>=base&&group[j]!=u&&state[group[j]]!=2)stack.push_back(group[j]);};
                    want(z);want(y);want(x);
                }
            }
        }
        for(int &x:roots)x=2*id[x>>1]+(x&1);
        column.resize(nw.size());
        for(int i=base;i<n;i++)if(id[i]&&col[i])column[id[i]]=col[i];
        g.swap(nw);return true;
    }
    void optimize(){
        int n=g.size();
        vector<int> mate(n),id(n);
        bool adder=count_if(g.begin()+base,g.end(),[](Gate p){return p.op==And;})*3>n;
        if(adder){pairUp(mate);
            if(orderRows(mate))return;
        }
        for(int x:roots)id[x>>1]=1;
        for(int i=n-1;i>=base;i--)if(id[i]){
            auto [x,y,z,t]=g[i];id[x]=id[y]=id[z]=1;
        }
        for(int i=0;i<base;i++)id[i]=i;
        int j=base;
        auto put=[&](int i){
            auto [x,y,z,t]=g[i];
            g[j]={id[x],id[y],id[z],t};id[i]=j++;
        };
        // Allocate separate storage for this pass: the two sums of a
        // matched pair may advance beyond the read position.
        if(adder){
            vector<Gate> nw(base);nw.reserve(n);
            auto emit=[&](int i){auto [x,y,z,t]=g[i];nw.push_back({id[x],id[y],id[z],t});id[i]=j++;};
            for(int i=base;i<n;i++)if(id[i]==1){
                emit(i);if(mate[i]>i&&id[mate[i]])emit(mate[i]);
            }
            g.swap(nw);
        }else {
            for(int i=base;i<n;i++)if(id[i]) put(i);
            g.resize(j);
        }
        for(int &x:roots)x=2*id[x>>1]+(x&1);
    }
    explicit Graph(const Circuit &c):base(2+c.I+c.F){
        g.reserve(base+c.G);g.resize(base);
        // One compact record per unsorted node. The high bit marks
        // records already replaced by their signed signal number.
        constexpr int mask=(1<<19)-1;
        constexpr U done=1ULL<<63;
        vector<U> orig(base+c.G);
        for(int i=0;i<base;i++)orig[i]=done+(i==1?1:2*i);
        for(int i=0;i<c.G;i++)orig[base+i]=c.in0[i]|(U(max(0,c.in1[i]))<<19)|(U(max(0,c.in2[i]))<<38)|(U(c.type[i])<<57);
        vector<int> stack;stack.reserve(2*c.G+1);
        auto get=[&](int k){
            stack.push_back(k);
            while(!stack.empty()){
                int u=stack.back();
                U r=orig[u];
                if(r&done){stack.pop_back();continue;}
                int x=r&mask,y=(r>>19)&mask,z=(r>>38)&mask,t=r>>57;
                U a=orig[x],b=orig[y],d=orig[z];
                if((a&b&d&done)!=0){
                    orig[u]=done+make(int(a),int(b),int(d),t);
                    stack.pop_back();
                }else if((a|b)<done&&(t==1||b>>57==1))stack.push_back(y);
                else if(a<done)stack.push_back(x);
                else if(b<done)stack.push_back(y);
                else stack.push_back(z);
            }
            return int(orig[k]);
        };
        for(int x:c.d) roots.push_back(get(x));
        for(int x:c.out) roots.push_back(get(x));
        optimize();
        last.resize(g.size());
        for(int i=base;i<int(g.size());i++){
            auto [x,y,z,t]=g[i];last[x]=last[y]=last[z]=i;
        }
    }
};

vector<U> portable(const Circuit& c,const Graph& gr){
    vector<U> ans(c.M);
    #pragma omp parallel for if(c.G>2000) num_threads(16)
    for(int m=0;m<c.M;m+=64){
        int n=min(c.M-m,64);
        vector<U> s(gr.g.size()),o(gr.roots.size());
        U states[64];
        for(int i=0;i<n;i++)states[i]=mix(c.seed^(m+i));
        for(int t=0;t<c.T;t++){
            fill(s.begin()+2,s.begin()+2+c.I,0);
            for(int i=0;i<n;i++){
                U r=mix(states[i]);states[i]+=inc;
                for(int j=0;j<c.I;j++)s[j+2]|=((r>>j)&1)<<i;
            }
            for(int i=gr.base;i<int(s.size());i++){
                auto [x,y,z,op]=gr.g[i];U a=s[x],b=s[y];
                if(op==And)s[i]=a&b;
                else if(op==Andn)s[i]=~a&b;
                else if(op==Or)s[i]=a|b;
                else if(op==Xor)s[i]=a^b;
                else s[i]=(~a&b)|(a&(s[z]^U(-(op==MuxN))));
            }
            for(int j=0;j<int(o.size());j++){
                int x=gr.roots[j]; o[j]=s[x>>1]^U(-(x&1));
            }
            copy_n(o.data(),c.F,s.data()+2+c.I);
            for(int j=0;j<c.O;j++){
                U h=mix(U(t)*c.O+j);
                for(int i=0;i<n;i++)ans[m+i]^=h&-((o[c.F+j]>>i)&1);
            }
        }
    }
    return ans;
}

// Small AVX2 assembler for straight line evaluation, System V x86-64.
// Pointers in RDI, RSI, RDX are respectively current state, next state,
// and temporary storage. YMM15 holds all ones.
struct Code {
    uint8_t *p=nullptr, *start=nullptr;
    size_t cap;
    int cells=0;
    bool shortAddr=false;
    bool table=false;
    explicit Code(size_t bytes):cap((bytes+4095)&~size_t(4095)){
        p=start=(uint8_t*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(start!=MAP_FAILED) madvise(start,cap,MADV_HUGEPAGE);
    }
    ~Code(){if(start!=MAP_FAILED)munmap(start,cap);}
    inline void byte(int b){*p++=uint8_t(b);}
    inline void word(int v){memcpy(p,&v,4);p+=4;}
    inline void ins(int op,int r,int a,int b){
        // Operand b is a YMM register or a memory reference (offset | base).
        int prefix=0xFD^(a<<3)^((r&8)<<4);
        if(shortAddr&&b>=32&&b<32*(1+264)&&(b&7)==2){
            int u=(b>>5)-1;
            int piece=u/88;u-=piece*88;
            constexpr uint8_t gp[11]={3,5,0,8,9,10,11,13,14,15,12};
            int base=gp[u/8];
            if(table&&base==0){
                byte(0xc5);byte(prefix);byte(op);byte(0x82+((r&7)<<3));word(b&~31);return;
            }
            if(base>=8){byte(0xc4);byte(0xc1^((r&8)<<4));byte(prefix&127);}
            else{byte(0xc5);byte(prefix);}
            byte(op);
            int off=32*((u&7)-4);
            bool zero=!off&&(base&7)!=5;
            byte((zero?0:0x40)+((r&7)<<3)+(piece?4:(base&7)));
            if(piece)byte(((piece-1)<<6)+8+(base&7)); // base + rcx * scale
            else if(base==12)byte(0x24);
            if(!zero)byte(off);
            return;
        }
        if(b>=8&&b<16){byte(0xc4);byte(0xc1^((r&8)<<4));byte(prefix&127);}
        else {byte(0xc5);byte(prefix);}
        byte(op);
        if(b<16) byte(0xc0+((r&7)<<3)+(b&7));
        else{
            byte(0x80+((r&7)<<3)+(b&7));word(b&~31);
        }
    }
    void load(int r,int b){if(r!=b)ins(0x6f,r,0,b);}
    void store(int r,int b){ins(0x7f,r,0,b);}
    void binary(int op,int r,int a,int b){
        if(a<8&&b>=8&&b<16&&op!=Andn)swap(a,b);
        if(a>=16){
            if(b<16&&op!=Andn) swap(a,b);
            else {int tmp=b==r?13:r;load(tmp,a);a=tmp;}
        }
        ins(op,r,a,b);
    }
    void logic(int op,int r,int x,int y,int z){
        if(op>=And) binary(op,r,x,y);
        else {
            if(x>=16){load(13,x);x=13;}
            ins(Andn,14,x,y);
            if(op==Mux)ins(And,r,x,z);else if(z>=16&&r==x){load(13,z);ins(Andn,r,13,x);}else binary(Andn,r,z,x);
            ins(Or,r,r,14);
        }
    }
    bool compile(const Graph &gr){
        if(start==MAP_FAILED)return false;
        const int n=gr.g.size(),base=gr.base;
        vector<int> mem(n),first(n,-1),next(gr.roots.size());
        vector<int> slots[2];
        int cursor[2]={};
        int full[2]={512,0};cells=512;
        auto isFar=[&](int i){return gr.last[i]-i>4000;};
        // Bin long-lived outputs by last consumer. Keep the write side
        // append-only, while restricting a consumer block to a small range.
        int dst[66]={},lim[66]={};
        auto save=[&](int i,int r){
            if(mem[i])return;
            int k=isFar(i);
            if(k&&n>370000&&n-gr.last[i]<49152){
                int key=(n-gr.last[i])>>10;
                if(dst[key]==lim[key]){
                    dst[key]=cells;cells+=32;lim[key]=cells;
                }
                int slot=32*(++dst[key])+10;
                mem[i]=slot;store(r,slot);return;
            }
            auto&free=slots[k];
            int slot;
            if(free.empty()){
                if(cursor[k]==full[k]){
                    cursor[k]=cells;cells+=512;full[k]=cells;
                }
                slot=32*(++cursor[k])+2;
            }else {slot=free.back();free.pop_back();}
            mem[i]=slot;store(r,slot);
        };
        // Store a register array bit-major; reads of consecutive words
        // then use consecutive addresses.
        int width=0,reads=0;
        for(int i=base;i<n;i++){
            auto [x,y,z,op]=gr.g[i];
            if(op==Mux&&y>=66&&z<base&&z>y){width=z-y;if(++reads==100)break;}
        }
        if(reads<100||base<4162||4096%width!=0)width=1;
        // Look for runs of eight priority muxes. Give the eight masks of
        // a run consecutive locations, and likewise for the data ports.
        vector<int> packed;
        vector<uint8_t*> writes;
        int nWrite=0;
        auto priority=[&](int i){
            if(i+8>n)return false;
            for(int j=0;j<8;j++){
                auto [s,v,d,op]=gr.g[i+j];
                if(op!=Mux||s<base||d<base||s>=i||d>=i||(j&&v!=i+j-1))return false;
            }
            return true;
        };
        if(reads==100){
            packed.resize(n);
            writes.resize(n);
            for(int i=base;i<n;i++)if(priority(i)){
                for(int j=0;j<8;j++){
                    int v=gr.g[i+j].x;
                    if(!packed[v])packed[v]=32*(++cells)+10;
                }
                for(int j=0;j<8;j++){
                    int v=gr.g[i+j].z;
                    if(!packed[v])packed[v]=32*(++cells)+10;
                }
                i+=7;
            }
        }
        auto index=[&](int j){
            if(j>=66&&j<4162){int u=j-66;return 66+(u%width)*(4096/width)+u/width;}
            return j;
        };
        for(int i=0;i<base;i++)mem[i]=32*(index(i)+1)+7;
        for(int i=0;i<int(next.size());i++){
            int x=gr.roots[i]>>1;next[i]=first[x];first[x]=i;
        }
        shortAddr=true;table=reads==100;byte(0xb9);word(32*88);
        byte(0x53);byte(0x55);
        for(int j=4;j<8;j++){byte(0x41);byte(0x50+j);}
        constexpr uint8_t gp[11]={3,5,0,8,9,10,11,13,14,15,12};
        for(int i=0;i<11;i++){
            byte(gp[i]>=8?0x4c:0x48);byte(0x8d);byte(0x82+8*(gp[i]&7));word(32*(5+i*8));
        }
        ins(0x76,15,15,15);
        auto finish=[&](int i,int r,int tmp=14){
            for(int u=first[i];u!=-1;u=next[u]){
                int dst=32*(index(66+u)+1)+6;
                if(gr.roots[u]&1){ins(Xor,tmp,15,r);store(tmp,dst);}
                else {store(r,dst);if(i>=base)mem[i]=dst;}
            }
        };
        for(int i=0;i<base;i++) if(first[i]!=-1){load(0,mem[i]);finish(i,0);}
        vector<array<int,3>> later(n);
        vector<int> nextuse(n,n+1000);
        for(int i=n-1;i>=base;i--){
            auto [x,y,z,op]=gr.g[i];
            later[i]={nextuse[x],nextuse[y],nextuse[z]};
            nextuse[x]=nextuse[y]=nextuse[z]=i;
        }
        // Code shared by all regular 8:1 mux subtrees. The call returns
        // *all seven* intermediate answers, so even arbitrary additional
        // taps of the read tree can be evaluated without redoing work.
        byte(0xe9);uint8_t *bypass=p;word(0);
        uint8_t *mux8=p;
        for(int j=0;j<4;j++){
            int r=j+j/2;
            ins(Andn,r,8,32*(2*j+1));ins(And,7,8,32*(2*j+2));ins(Or,r,7,r);
            if(j&1){
                ins(Andn,r+1,9,r-1);ins(And,7,9,r);ins(Or,r+1,7,r+1);
            }
        }
        ins(Andn,6,10,2);ins(And,7,10,5);ins(Or,6,7,6);
        byte(0x48);byte(0x05);word(256); // next eight words
        byte(0xc3);
        uint8_t *fa2=p;
        for(int j=0;j<=6;j+=6){
            int carry=j?5:11;
            ins(And,j,12,j);        // partial product
            ins(Xor,j+2,j,j+1);
            ins(And,j+1,j,j+1);
            ins(And,j+3,carry,j+2);
            ins(Xor,j+4,carry,j+2);
            ins(Or,j+5,j+1,j+3);
        }
        byte(0xc3);
        int jump=int(p-bypass-4);memcpy(bypass,&jump,4);
        auto matchFA=[&](int i,int k){
            auto q=gr.g.data()+k;
            return q[0].op==And && q[0].x<i && q[0].y<i && q[0].y==gr.g[i].y
                && q[1].op==And && q[1].x<i && q[1].y==k
                && q[2].op==Xor && q[2].x==q[1].x && q[2].y==k
                && q[3].op==And && q[3].x==k+2 && (k==i?q[3].y<i:q[3].y==k-1)
                && q[4].op==Xor && q[4].x==k+2 && q[4].y==q[3].y
                && q[5].op==Or && q[5].x==k+1 && q[5].y==k+3;
        };
        bool tiled=!gr.column.empty()&&reads<100;
        // Temporary columns hold A bits and the sum from the preceding
        // row. Calls are specialized by the column and two cache hits.
        int ax=cells+1,sm=ax+65;
        auto xa=[&](int k){return 32*(ax+k)+10;};
        auto sy=[&](int k){return 32*(sm+k)+10;};
        int aval[65]={},sval[65]={},endcol[65]={};
        uint8_t *add[65][4]={};
        vector<int> cols,expires;
        if(tiled){
            cells+=132;cols.resize(n);expires.resize(n);
            for(int i=base;i+12<=n;i++)if(gr.g[i].op==And&&matchFA(i,i)&&matchFA(i,i+6)){
                int j=gr.column[i+5];
                if(j>0&&j<62&&gr.column[i+11]==j+1)cols[i]=j;
                i+=11;
            }
            fill(endcol,endcol+65,n);
            for(int i=n-1;i>=base;i--){
                int j=cols[i];if(!j)continue;
                expires[i+4]=endcol[j];expires[i+10]=endcol[j+1];
                endcol[j]=endcol[j+1]=i;
            }
        }
        int hit=0,used=0;
        auto match=[&](int i){
            auto q=gr.g.data()+i;
            if(q[0].op!=Mux||q[0].x>=base||q[0].y>=base||i+7>n)return false;
            int a=q[0].y,s=q[0].x;
            if(a<66||a+7*width>=4162||a+7*width>=base)return false;
            for(int k=0;k<4;k++){
                Gate v=q[k+k/2];
                if(v.op!=Mux||v.x!=s||v.y!=a+2*k*width||v.z!=v.y+width)return false;
            }
            if(q[2].x>=base||q[2].x!=q[5].x||q[6].x>=base)return false;
            return q[2].op==Mux&&q[2].y==i&&q[2].z==i+1
                &&q[5].op==Mux&&q[5].y==i+3&&q[5].z==i+4
                &&q[6].op==Mux&&q[6].y==i+2&&q[6].z==i+5;
        };
        vector<signed char> reg(n,-1);
        int owner[12]={},sels[4]={},groups=0;
        struct Tree{uint8_t* fn=nullptr;int r[15]{};};
        Tree variants[128];
        int bigCount=0;
        auto build16=[&](unsigned mask)->Tree*{
            Tree& w=variants[mask];
            if(w.fn)return &w;
            byte(0xe9);uint8_t *skip=p;word(0);w.fn=p;
            unsigned free=127;
            auto mux=[&](int i,int s,int a,int b){
                ins(Andn,7,s,a);int r=w.r[i]=__builtin_ctz(free);free&=free-1;
                ins(And,r,s,b);ins(Or,r,7,r);
            };
            auto take=[&](int i){
                if(!(mask&(1u<<(i/2))))free|=1u<<w.r[i];
                return w.r[i];
            };
            for(int j=0;j<8;j++){
                int k=(j/4)*7+(j%4)+(j%4)/2;
                if(!free){p=skip-1;w.fn=nullptr;return nullptr;}
                mux(k,8,32*(2*j+1),32*(2*j+2));
                if(j&1)mux(k+1,9,take(k-1),take(k));
                if((j&3)==3)mux(k+2,10,take(k-2),take(k+1));
            }
            mux(14,11,take(6),take(13));byte(0x48);byte(0x05);word(512);byte(0xc3);
            int sz=int(p-skip)-4;memcpy(skip,&sz,4);
            return &w;
        };

        int faGroups=0,prevFA=-100,prevWr=-100;
        unsigned avail=4095;
        auto allocate=[&](int v){int r=__builtin_ctz(avail);avail&=avail-1;owner[r]=v;return r;};
        for(int i=base;i<n;i++){
            auto [x,y,z,op]=gr.g[i];
            if(reads<100&&op==And&&i+12<=n&&matchFA(i,i)&&matchFA(i,i+6)){
                faGroups++;
                int c=gr.g[i+3].y;
                bool reused=prevFA+12==i&&c==i-1;
                if(avail!=4095){
                    for(int j=0;j<12;j++)if((avail&(1u<<j))==0){
                        int u=owner[j];reg[u]=-1;
                        if(!reused||j!=11||gr.last[u]>=i+12||nextuse[u]!=i+3||later[i+4][1]<i+12)save(u,j);
                    }
                    avail=4095;
                }
                if(!reused)load(11,mem[c]);
                if(prevFA+12!=i||gr.g[prevFA].y!=y)load(12,mem[y]);
                prevFA=i;
                int col=tiled?cols[i]:0;
                int x2=gr.g[i+6].x,v1=gr.g[i+1].x,v2=gr.g[i+7].x;
                if(col){
                    auto cvt=[&](int k,int u){
                        if(aval[k]!=u){load(0,mem[u]);store(0,xa(k));aval[k]=u;}
                    };
                    cvt(col,x);cvt(col+1,x2);
                    bool a=sval[col+1]==v1,b=sval[col+2]==v2;
                    used++;hit+=a&&b;
                    if(!a)load(1,mem[v1]);if(!b)load(7,mem[v2]);
                    auto& sub=add[col][int(a)+2*int(b)];
                    if(!sub){
                        byte(0xe9);uint8_t *skip=p;word(0);sub=p;
                        for(int j=0;j<=6;j+=6){
                            int k=col+j/6;
                            int carry=j?5:11;
                            if(j?b:a)load(j+1,sy(k+1));
                            ins(And,j,12,xa(k));
                            ins(Xor,j+2,j,j+1);
                            ins(And,j+1,j,j+1);
                            ins(And,j+3,carry,j+2);
                            ins(Xor,j+4,carry,j+2);
                            ins(Or,j+5,j+1,j+3);
                            store(j+4,sy(k));
                        }
                        byte(0xc3);int sz=int(p-skip)-4;memcpy(skip,&sz,4);
                    }
                    byte(0xe8);word(int(sub-p)-4);
                    sval[col]=i+4;sval[col+1]=i+10;
                    if(gr.last[i+4]<expires[i+4])mem[i+4]=sy(col);
                    if(gr.last[i+10]<expires[i+10])mem[i+10]=sy(col+1);
                }else {
                    load(0,mem[x]);load(1,mem[v1]);load(6,mem[x2]);load(7,mem[v2]);
                    byte(0xe8);word(int(fa2-p)-4);
                }
                auto drop=[&](int v,int t){if(gr.last[v]==i+t&&(mem[v]&15)==2)slots[isFar(v)].push_back(mem[v]);};
                drop(x,0);drop(y,6);drop(gr.g[i+1].x,2);drop(gr.g[i+6].x,6);drop(gr.g[i+7].x,8);drop(c,4);
                for(int j=0;j<12;j++){
                    if(first[i+j]!=-1)finish(i+j,j);
                    if(gr.last[i+j]>=i+12){
                        if(j==11&&nextuse[i+j]<i+24){owner[11]=i+j;reg[i+j]=11;avail^=1<<11;}
                        else save(i+j,j);
                    }
                }
                i+=11;
                continue;
            }
            auto putPacked=[&](int j,int r){
                if(!packed.empty()&&packed[j]){mem[j]=packed[j];store(r,mem[j]);}
            };
            if(reads==100&&op==Mux&&priority(i)){
                bool regular=packed[x]&&packed[z];
                for(int j=0;j<8;j++){
                    auto t=gr.g[i+j];
                    if(mem[t.x]!=packed[x]+32*j||mem[t.z]!=packed[z]+32*j)regular=false;
                }
                if(regular){
                    nWrite++;
                    if(avail!=4095){
                        for(int j=0;j<12;j++)if((avail&(1u<<j))==0){int u=owner[j];reg[u]=-1;save(u,j);}
                        avail=4095;
                    }
                    if(prevWr+8!=i||y!=i-1)load(7,mem[y]);
                    prevWr=i;
                    if((mem[y]&15)==2&&gr.last[y]==i)slots[isFar(y)].push_back(mem[y]);
                    byte(0x48);byte(0x8d);byte(0x82);word((packed[x]&~31)-32);
                    if(!writes[z]){
                        byte(0xe9);uint8_t* skip=p;word(0);
                        writes[z]=p;
                        for(int k=0;k<8;k++){
                            load(8,32*(k+1));
                            ins(Andn,9,8,(k+7)&7);ins(And,k,8,packed[z]+32*k);
                            ins(Or,k,9,k);
                        }
                        byte(0xc3);int sz=int(p-skip)-4;memcpy(skip,&sz,4);
                    }
                    byte(0xe8);word(int(writes[z]-p)-4);
                    for(int k=0;k<8;k++){
                        if(first[i+k]!=-1)finish(i+k,k);
                        putPacked(i+k,k);
                        if(gr.last[i+k]>=i+8)save(i+k,k);
                    }
                    i+=7;continue;
                }
            }
            if(reads==100&&match(i)){
                if(avail!=4095){
                    for(int j=0;j<12;j++)if((avail&(1u<<j))==0){int u=owner[j];reg[u]=-1;save(u,j);}
                    avail=4095;
                }
                // The read forest is in postfix order. YMM6 is the top
                // of the stack and YMM11..14 hold up to four other roots.
                int top[5],depth=0,addr=0;sels[3]=-1;
                sels[0]=sels[1]=sels[2]=-1;
                while(i<n){
                    auto [s,v,d,t]=gr.g[i];
                    if(depth>=2&&t==Mux&&s<base&&v==top[depth-2]&&d==top[depth-1]){
                        int regA=10+depth;
                        if(gr.last[v]>i)save(v,regA);
                        if(gr.last[d]>i)save(d,6);
                        load(7,mem[s]);
                        ins(Andn,0,7,regA);ins(And,6,7,6);ins(Or,6,0,6);
                        if(first[i]!=-1)finish(i,6,7);
                        putPacked(i,6);
                        --depth;top[depth-1]=i++;
                    }else if(depth<4&&match(i)){
                        groups++;
                        if(depth)load(11+depth,6);
                        int sel[]={s,gr.g[i+2].x,gr.g[i+6].x};
                        for(int j=0;j<3;j++){
                            if(sels[j]!=sel[j])load(8+j,mem[sel[j]]);
                            sels[j]=sel[j];
                        }
                        if(addr!=mem[v]){
                            byte(0x48);byte(0x8d);byte(0x87);word((mem[v]&~31)-32);
                        }
                        if(i+15<=n&&match(i+7)){
                            auto q=gr.g.data()+i;
                            if(mem[q[7].y]==mem[v]+256&&q[7].x==s&&q[9].x==sel[1]&&q[13].x==sel[2]
                                &&q[14].op==Mux&&q[14].x<base&&q[14].y==i+6&&q[14].z==i+13){
                                unsigned mask=0;
                                for(int j=0;j<14;j++)if(first[i+j]!=-1||packed[i+j]||gr.last[i+j]>=i+15)mask|=1u<<(j/2);
                                if(__builtin_popcount(mask)<=2){
                                    Tree *w=build16(mask);
                                    if(w){
                                        if(sels[3]!=q[14].x){sels[3]=q[14].x;load(11,mem[sels[3]]);}
                                        byte(0xe8);word(int(w->fn-p)-4);
                                        for(int j=0;j<15;j++){
                                            if(first[i+j]!=-1)finish(i+j,w->r[j],7);
                                            putPacked(i+j,w->r[j]);
                                            if(j<14&&gr.last[i+j]>=i+15)save(i+j,w->r[j]);
                                        }
                                        load(6,w->r[14]);addr=mem[v]+512;
                                        top[depth++]=i+14;i+=15;bigCount++;continue;
                                    }
                                }
                            }
                        }
                        addr=mem[v]+256;
                        byte(0xe8);word(int(mux8-p)-4);
                        for(int j=0;j<7;j++){
                            if(first[i+j]!=-1)finish(i+j,j,7);
                            putPacked(i+j,j);
                            if(j<6&&gr.last[i+j]>=i+7)save(i+j,j);
                        }
                        top[depth++]=i+6;i+=7;
                    }else break;
                }
                for(int j=0;j<depth;j++)if(gr.last[top[j]]>=i)save(top[j],j==depth-1?6:12+j);
                --i;continue;
            }
            auto use=[&](int j,int nt){
                int r=reg[j];
                if(r<0&&nt<=i+8&&avail){r=reg[j]=allocate(j);load(r,mem[j]);}
                return r<0?mem[j]:r;
            };
            auto [a,b,d]=later[i];
            int X=use(x,a),Y=use(y,b),Z=z?use(z,d):0;
            auto release=[&](int j,int nt){
                if(reg[j]>=0&&nt>i+16){
                    if(nt<n)save(j,reg[j]);
                    avail|=1u<<reg[j];reg[j]=-1;
                }

            };
            release(x,a);release(y,b);if(z)release(z,d);
            int r=12;
            if(nextuse[i]<=i+16&&avail)r=reg[i]=allocate(i);
            // Mux needs both s and z to be live up to the second arm.
            logic(op,r,X,Y,Z);
            auto done=[&](int j,int nt){if((mem[j]&15)==2&&nt>=n)slots[isFar(j)].push_back(mem[j]);};
            done(x,a);done(y,b);if(z)done(z,d);
            if(first[i]!=-1)finish(i,r);
            putPacked(i,r);
            if(r==12&&nextuse[i]<n)save(i,r);
        }
        for(int j=7;j>=4;j--){byte(0x41);byte(0x58+j);}
        byte(0x5d);byte(0x5b);
        byte(0xc5);byte(0xf8);byte(0x77); // vzeroupper
        byte(0xc3);
        return mprotect(start,cap,PROT_READ|PROT_EXEC)==0;
    }
};

struct alignas(32) Block {__m256i v;};
void runGroup(const Circuit& c,int m,const Code& code,U *out){
    using V=__m256i;
    using Fn=void(*)(Block*,Block*,Block*);
    Fn eval=reinterpret_cast<Fn>(code.start);
    int states=(4+c.I+c.F+c.O)&~1;
    vector<Block> area(states*2+code.cells+1);
    Block *cur=area.data(),*nxt=cur+states,*tmp=nxt+states;
    alignas(32) U seed[256];
    for(int i=0;i<256;i++)seed[i]=mix(c.seed^(m+i));
    alignas(32) V hashes[64]={};
    for(int t=0;t<c.T;t++){
        V planes[64];
        for(int i=0;i<64;i++){
            U buf[4];
            for(int u=0;u<4;u++){
                auto &s=seed[i*4+u];buf[u]=mix(s);s+=inc;
            }
            planes[i]=_mm256_loadu_si256((V*)buf);
        }
        // Transpose four 64 by 64 binary matrices simultaneously.
        for(int shift=1;shift<64;shift*=2){
            V mask=_mm256_set1_epi64x(~U(0)/((U(1)<<shift)+1));
            for(int i=0;i<64;i+=2*shift)for(int j=i;j<i+shift;j++){
                V &a=planes[j],&b=planes[j+shift];
                V tmp=(_mm256_srli_epi64(a,shift)^b)&mask;
                a^=_mm256_slli_epi64(tmp,shift);b^=tmp;
            }
        }
        for(int j=0;j<64;j++)cur[3+j].v=planes[j];
        eval(cur,nxt,tmp);
        for(int j=0;j<c.O;j++){
            V h=_mm256_set1_epi64x(mix(U(t)*c.O+j));
            V x=nxt[67+c.F+j].v;
            for(int k=63;k>=0;k--){
                hashes[k]^=h&_mm256_cmpgt_epi64(_mm256_setzero_si256(),x);
                x=_mm256_add_epi64(x,x);
            }
        }
        swap(cur,nxt);
    }
    memcpy(out+m,hashes,min(256,c.M-m)*sizeof(U));
}
}
vector<uint64_t> simulate(const Circuit& c){
    Graph gr(c);
    if(c.G<2000||c.I!=64)return portable(c,gr);
    Code code(96*gr.g.size()+32*gr.roots.size()+4096);
    if(!code.compile(gr))return portable(c,gr);
    vector<U> ans(c.M);
    int threads=4;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int m=0;m<c.M;m+=256)runGroup(c,m,code,ans.data());
    return ans;
}
