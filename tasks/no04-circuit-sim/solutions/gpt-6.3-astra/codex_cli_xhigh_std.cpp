#include <cstdint>
#include <vector>

#include <sys/mman.h>
#include <cstring>
#include <immintrin.h>
#include <algorithm>
#include <numeric>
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
struct Gate{int op,x,y,z;};
struct Net{
    int base;
    vector<Gate> g;
    vector<int> d;
    // Recognize rows of a multiplier. Each row adds partial products
    // into an accumulator using one half adder then a chain of full adders.
    struct Row {
        int w, b, a[32], initial[32], wires[32][6];
        int previous=-1, following=-1;
    };
    bool rows=false;
    void packRows(){
        const int n=g.size(), B=base;
        vector<int> first(n),sibling(n);
        for(int i=B;i<n;i++)if(g[i].op==2){
            sibling[i]=first[g[i].x];first[g[i].x]=i;
        }
        auto findXor=[&](int a,int b){
            for(int j=first[a];j;j=sibling[j])if(g[j].y==b)return j;
            return 0;
        };
        // Full adder carry is (a & b) | ((a ^ b) & cin).
        vector<int> length(n),succ(n),sum(n);
        for(int i=B;i<n;i++){
            auto [t,x,y,z]=g[i];
            if(t!=1||x<B||y<B)continue;
            auto [u,a,b,_]=g[x];auto [v,m,k,q]=g[y];
            if(u||v||m<B||g[m].op!=2||g[m].x!=a||g[m].y!=b)continue;
            if(int j=findXor(m,k)){
                length[i]=length[k]+1;succ[k]=i;sum[i]=j;
            }
        }
        vector<int> tag(n,-1);
        vector<Row> rs;
        rs.reserve(10000);
        for(int i=B;i<n;i++)if(!succ[i]&&(length[i]==7||length[i]==15||length[i]==31)){
            Row r{};
            r.w=length[i]+1;
            int c=i;
            bool ok=true;
            for(int j=r.w-1;j>=0;j--){
                if(c<B || (j==0 && g[c].op!=0)){ok=false;break;}
                int gen=j?g[c].x:c;
                int cp=j?g[c].y:0;
                int a=g[gen].x,p=g[gen].y;
                int s=j?sum[c]:findXor(a,p);
                if(!s||p<B||g[p].op!=0){ok=false;break;}
                if(j==r.w-1)r.b=g[p].y;
                if(g[p].y!=r.b){ok=false;break;}
                r.a[j]=g[p].x;
                r.initial[j]=a;
                int *wires=r.wires[j];
                wires[0]=p;wires[1]=j?g[cp].x:0;wires[2]=j?gen:0;
                wires[3]=cp;wires[4]=c;wires[5]=s;
                c=g[cp].y;
            }
            if(!ok)continue;
            for(int k=0;k<r.w;k++)for(int x:r.wires[k])if(x){
                if(tag[x]!=-1)ok=false;
                else tag[x]=rs.size();
            }
            if(!ok){
                for(int k=0;k<r.w;k++)for(int x:r.wires[k])if(x&&tag[x]==(int)rs.size())tag[x]=-1;
                continue;
            }
            rs.push_back(r);
        }
        if(rs.size()<64)return;
        const int nr=rs.size();
        for(int j=0;j<nr;j++){
            auto &r=rs[j];
            int k=tag[r.initial[0]];
            if(k<0||k==j)continue;
            auto &prev=rs[k];
            if(prev.w!=r.w||prev.following!=-1)continue;
            bool ok=true;
            for(int i=0;i<r.w;i++)if(r.a[i]!=prev.a[i]||
                r.initial[i]!=(i+1==r.w?prev.wires[i][4]:prev.wires[i+1][5]))ok=false;
            if(ok){prev.following=j;r.previous=k;}
        }
        // A block may have arbitrary internal taps. Keep every value
        // referenced outside the matched pattern.
        vector<uint8_t> keep(n);
        for(int i=B;i<n;i++)if(tag[i]<0){
            auto [op,a,b,c]=g[i];keep[a]=keep[b]=keep[c]=1;
        }
        for(int x:d)keep[x/2]=1;
        vector<int> root(nr);
        for(int j=0;j<nr;j++)if(rs[j].previous<0){
            auto &r=rs[j];
            for(int i=0;i<r.w;i++)keep[r.a[i]]=keep[r.initial[i]]=1;
            for(int k=j;k!=-1;k=rs[k].following){root[k]=j;keep[rs[k].b]=1;}
        }
        vector<int> id(n);
        for(int i=0;i<B;i++)id[i]=i;
        vector<Gate> out(B);
        out.reserve(n);
        vector<int> stack;
        vector<int> pending(nr);
        auto visit=[&](int x)->bool{
            if(!id[x])stack.push_back(x);
            while(!stack.empty()){
                int i=stack.back();
                if(i<0){
                    int j=~i;
                    auto &r=rs[j];
                    for(int k=0;k<r.w;k++){
                        out.push_back({6,id[r.a[k]],k,0});
                        out.push_back({6,id[r.initial[k]],32+k,0});
                    }
                    for(int k=j;k!=-1;k=rs[k].following){
                        auto &u=rs[k];
                        out.push_back({7,id[u.b],u.w,0});
                        for(int a=0;a<u.w;a++)for(int h=0;h<6;h++){
                            int v=u.wires[a][h];
                            if(v&&keep[v]){
                                int offset=(h==5&&a>0)?32+a-1:(h==4&&a==u.w-1)?32+a:64+a*6+h;
                                id[v]=out.size();out.push_back({8,0,offset,0});
                            }
                        }
                    }
                    stack.pop_back();continue;
                }
                if(id[i]){stack.pop_back();continue;}
                if(tag[i]>=0){
                    int j=root[tag[i]];
                    if(pending[j])return false;
                    pending[j]=1;
                    stack.back()=~j;
                    auto &r=rs[j];
                    for(int k=j;k!=-1;k=rs[k].following)if(!id[rs[k].b])stack.push_back(rs[k].b);
                    for(int k=r.w-1;k>=0;k--){
                        if(!id[r.a[k]])stack.push_back(r.a[k]);
                        if(!id[r.initial[k]])stack.push_back(r.initial[k]);
                    }
                }else{
                    auto [t,a,b,h]=g[i];
                    if(!id[a]){stack.push_back(a);continue;}
                    if(!id[b]){stack.push_back(b);continue;}
                    if(h&&!id[h]){stack.push_back(h);continue;}
                    id[i]=out.size();
                    out.push_back({t,id[a],id[b],id[h]});stack.pop_back();
                }
            }
            return true;
        };
        for(int x:d)if(x/2>=B&&!visit(x/2))return;
        for(int &x:d)x=2*id[x/2]+(x&1);
        g.swap(out);rows=true;
    }
    Net(const Circuit &c){
        const int b=c.I+c.F+2;
        base=b-1;

        // DFS, deposit gate in postorder
        g.reserve(base+c.G); g.resize(base);
        // Each slot holds a packed gate until traversal replaces it with a literal.
        constexpr unsigned mask=(1<<20)-1;
        vector<uint64_t> v(b+c.G);
        v[0]=0;v[1]=1;
        for(int i=2;i<b;i++)v[i]=2*(i-1);
        for(int i=0;i<c.G;i++)
            v[b+i]=uint64_t(c.type[i]+1)<<60 | uint64_t(max(0,c.in2[i]))<<40 |
                  uint64_t(max(0,c.in1[i]))<<20 | c.in0[i];
        vector<int> stk;
        stk.reserve(c.G+1);
        auto put=[&](int op,int x,int y,int z,int neg){
            int a=g.size()*2;
            g.push_back({op,x,y,z});
            return a^neg;
        };
        auto binary=[&](int type,int a,int b){
            int t=type%3, inv=type/3;
            if (t==2){
                if (a<2)return b^a^inv;
                if (b<2)return a^b^inv;
                if ((a>>1)==(b>>1))return a^b^inv;
                return put(2,a>>1,b>>1,0,(a^b^inv)&1);
            }
            a^=t;b^=t;inv^=t;
            if(a==0||b==0||(a^b)==1)return inv;
            if(a==1||a==b)return b^inv;
            if(b==1)return a^inv;
            if((a&b)&1)return put(1,a>>1,b>>1,0,inv^1);
            if((a|b)&1){
                if(b&1)swap(a,b);
                return put(3,a>>1,b>>1,0,inv);
            }
            return put(0,a>>1,b>>1,0,inv);
        };
        auto mux=[&](int s,int a,int b){
            if(s<2)return s?b:a;
            if(a==b)return a;
            if((a^b)==1)return binary(2,s,a);
            if(a<2||(a>>1)==(s>>1))return (a==1||(a^s)==1)?binary(1,s^1,b):binary(0,s,b);
            if(b<2||(b>>1)==(s>>1))return (b==1||b==s)?binary(1,s,a):binary(0,s^1,a);
            if(s&1)swap(a,b);
            return put(4+((a^b)&1),s>>1,a>>1,b>>1,a&1);
        };
        auto visit=[&](int root){
            int i=root;
            uint64_t e=v[i];
            while(e>>60){
                int a=e&mask,h=(e>>20)&mask,j=(e>>40)&mask;
                auto x=v[a],y=v[h],z=v[j];
                if((x|y|z)>>60){
                    stk.push_back(i);
                    if(x>>60){i=a;e=x;}
                    else if(y>>60){i=h;e=y;}
                    else {i=j;e=z;}
                    continue;
                }
                int t=(e>>60)-1;
                v[i]=t==6?int(x)^1:t==7?mux(x,y,z):binary(t,x,y);
                if(stk.empty())break;
                i=stk.back();stk.pop_back();e=v[i];
            }
            d.push_back(v[root]);
        };
        for(int i:c.d)visit(i);
        for(int i:c.out)visit(i);
    }
};

constexpr uint64_t gamma64=0x9E3779B97F4A7C15ULL;
inline uint64_t mix(uint64_t z){
    z+=gamma64;
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;
    z=(z^(z>>27))*0x94D049BB133111EBULL;
    return z^(z>>31);
}

vector<uint64_t> portable(const Circuit& c, const Net& net){
    vector<uint64_t> res(c.M);
    #pragma omp parallel for if(c.M>64) num_threads(16)
    for(int m=0;m<c.M;m+=64){
        int n=min(c.M-m,64);
        vector<uint64_t> v(net.g.size()),vals(c.F+c.O);
        uint64_t s[64];
        for(int k=0;k<n;k++)s[k]=mix(c.seed^(m+k));
        for(int t=0;t<c.T;t++){
            fill_n(v.begin()+1,c.I,0);
            for(int k=0;k<n;k++){
                auto r=mix(s[k]);s[k]+=gamma64;
                for(int i=0;i<c.I;i++)v[i+1]|=((r>>i)&1)<<k;
            }
            for(int i=net.base;i<(int)net.g.size();i++){
                auto [op,x,y,z]=net.g[i];auto a=v[x],b=v[y],h=v[z];
                v[i]=op==0?a&b:op==1?a|b:op==2?a^b:op==3?~a&b:b^(a&(b^h^-uint64_t(op-4)));
            }
            for(int j=0;j<(int)vals.size();j++){
                int i=net.d[j];vals[j]=v[i/2]^-uint64_t(i&1);
            }
            for(int j=0;j<c.O;j++){
                uint64_t h=mix(t*c.O+j);
                for(int k=0;k<n;k++)res[m+k]^=h&-((vals[c.F+j]>>k)&1);
            }
            copy_n(vals.begin(),c.F,v.begin()+1+c.I);
        }
    }
    return res;
}

using V=uint64_t __attribute__((vector_size(32)));
struct Program{
    uint8_t *code,*p;
    size_t limit;
    int slots;
    Program(int n){
        limit=(size_t(n+1)*80+1024+2097151)&~size_t(2097151);
        code=p=(uint8_t*)mmap(nullptr,limit,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
        madvise(code,limit,MADV_HUGEPAGE);
    }
    ~Program(){if(code!=MAP_FAILED)munmap(code,limit);}
    void emit(uint8_t b){*p++=b;}
    // y=~slot for a source in memory, otherwise it is a YMM register index.
    static constexpr int regs[]={0,1,2,6,3,5,8,9,10,11,13,14,15};
    static constexpr int hot=sizeof(regs)/sizeof(int)*8;
    int area;
    void enter(int s){
        area=s;
        for(int i:{3,5,13,14,15}){if(i>=8)emit(0x41);emit(0x50+(i&7));}
        int j=4;
        for(int i:regs){
            emit(i>=8?0x4c:0x48);emit(0x8d);emit(0x87+((i&7)<<3));
            int dis=(s+j)*32;
            memcpy(p,&dis,4);p+=4;j+=8;
        }
    }
    void leave(){
        for(int i:{15,14,13,5,3}){if(i>=8)emit(0x41);emit(0x58+(i&7));}
    }
    void vex(int op,int dst,int x,int y){
        int rm=y;
        int dis=0,mod=192;
        if(y<0){
            unsigned k=~y-area;
            if(k<hot){
                rm=regs[k/8];dis=(int(k&7)-4)*32;
                mod=(dis||(rm&7)==5)?64:0;
            }else{rm=7;dis=~y*32;mod=128;}
        }
        if(rm<8){
            emit(0xc5);emit(0xfd^(dst>>3<<7)^(x<<3));
        }else{
            emit(0xc4);emit(0xc1^(dst>>3<<7));emit(0x7d^(x<<3));
        }
        emit(op);
        emit(mod|((dst&7)<<3)|(rm&7));
        if(mod==128){memcpy(p,&dis,4);p+=4;}
        else if(mod==64)emit(dis);
    }
    static constexpr int AND=0xdb,OR=0xeb,XOR=0xef,ANDN=0xdf,LD=0x6f,ST=0x7f;
    int load(int x,int tmp){
        if(x>=0)return x;
        vex(LD,tmp,0,x);return tmp;
    }
    void calc(int op,int dst,int x,int y,int z){
        if(op<4){
            if(op!=3&&(x<0||(x<8&&y>=8)))swap(x,y);
            int opcode[]={AND,OR,XOR,ANDN};
            vex(opcode[op],dst,load(x,14),y);
        }else{
            if(op==4 && x>=0 && y<0 && (dst!=x && dst!=z)){
                vex(ANDN,dst,x,y);
                vex(AND,15,x,z);
                vex(OR,dst,dst,15);
            }else{
                int a=load(y,15);
                vex(XOR,15,a,z);
                if(op==4)vex(AND,15,15,x);
                else vex(ANDN,15,15,x);
                vex(XOR,dst,15,y);
            }
        }
    }
    // A complete selection tree with uniform stride and one common
    // primary/FF selector per level can use a shared sequence of instructions.
    struct Read {
        int root, height, stride, start, selector[9];
    };
    vector<Read> ports;
    int rowWidth=0;
    int ffSlot(int s)const{
        if(!rowWidth||s<65||s>=65+4096)return s;
        return 65+(s-65)/rowWidth+((s-65)%rowWidth)*(4096/rowWidth);
    }
    vector<uint8_t> special;
    void detect(const Circuit& c,const Net& net){
        int B=net.base,n=net.g.size();
        special.resize(n);
        if(net.rows||c.F<4096||count(c.type.begin(),c.type.end(),7)<100000)return;
        auto &g=net.g;
        for(int i=B;i<n;i++)if(g[i].op==4 && g[i].x<B){
            Read rd{};
            rd.root=i;
            int j=i;
            while(j>=B&&g[j].op==4&&rd.height<9) {
                rd.selector[rd.height++]=g[j].x;j=g[j].y;
            }
            int h=rd.height;
            if(h<6||h>8||j<65)continue;
            rd.start=j;rd.stride=4096>>h;
            if(j>=65+rd.stride)continue;
            auto check=[&](auto &&self,int a,int level,int leaf)->bool{
                if(level==h)return a==leaf;
                auto [op,s,l,r]=g[a];
                return op==4 && s<B && s==rd.selector[level] && !special[a] &&
                    self(self,l,level+1,leaf) &&
                    self(self,r,level+1,leaf+(2048>>level));
            };
            if(!check(check,i,0,j))continue;
            auto mark=[&](auto &&self,int x)->void{
                if(x>=B){special[x]=1;self(self,g[x].y);self(self,g[x].z);}
            };
            if(rowWidth&&rd.stride!=rowWidth)continue;
            rowWidth=rd.stride;
            mark(mark,i);ports.push_back(rd);
        }
    }
    void val(int v){memcpy(p,&v,4);p+=4;}
    void readPorts(const Net& net,vector<int>&loc,vector<int>&next){
        if(ports.empty())return;
        area=100000000; // no short addressing in the shared subroutine
        sort(ports.begin(),ports.end(),[](auto &a,auto &b){return a.start<b.start;});
        auto start=p;
        emit(0xe9);val(0);
        uint8_t *func[10]={};
        int temp=slots;
        slots+=256;
        for(auto &rd:ports)if(!func[rd.height]){
            while((p-code)%64)emit(0x90);
            func[rd.height]=p;
            // rsi points to the first leaf, ymm0..7 hold the selectors
            int w=1,h=rd.height;
            for(int i=0;i<(1<<h);i+=2){
                // MUX(s, a, b) = (~s & a) | (s & b)
                auto leaf=[&](int op,int dst,int disp){
                    emit(0xc5);emit(0x7d);
                    emit(op);emit(0x86+((dst&7)<<3));val(disp);
                };
                leaf(ANDN,15,i*w*32);leaf(AND,8,(i+1)*w*32);
                vex(OR,8,8,15);
                int z=((1<<h)+i)>>1;
                vex(ST,8,0,~(temp+z));
                int l=1;
                while(z>1&&(z&1)){
                    int a=8+l;if(l==7)vex(LD,15,0,~(temp+z-1));
                    // If this is a right subtree, its left sibling is live.
                    vex(XOR,8,8,a);
                    vex(AND,8,8,l);
                    vex(XOR,8,8,a);
                    z>>=1;
                    vex(ST,8,0,~(temp+z));
                    l++;
                }
                if(z>1&&l<7)vex(OR,8+l,8,8);
            }
            emit(0xc3);
        }
        int len=p-start-5;memcpy(start+1,&len,4);
        for(auto &rd:ports){
            int h=rd.height;
            for(int l=0;l<h;l++)vex(LD,l,0,~ffSlot(rd.selector[h-1-l]));
            emit(0x48);emit(0x8d);emit(0xb7);val(32*ffSlot(rd.start));
            emit(0xe8);val(func[h]-p-4);
            auto store=[&](auto &&self,int x,int idx)->void{
                if(x<net.base)return;
                if(next[x]){
                    vex(LD,8,0,~(temp+idx));
                    loc[x]=~slots++;
                    vex(ST,8,0,loc[x]);
                }
                self(self,net.g[x].y,2*idx);
                self(self,net.g[x].z,2*idx+1);
            };
            store(store,rd.root,1);
        }
    }
    int scratchBase=0;
    struct Cluster{
        uint64_t mask=0;
        int reg[48]={};
        vector<uint8_t*> calls;
    };
    static constexpr int group=4;
    vector<Cluster> variants[32/group];
    void inlineRow(int w,int *taps){
        for(int k=0;k<w;k+=group){
            uint64_t set=0;
            int slot[6*group];
            for(int j=0;j<group;j++)for(int h=0;h<6;h++){
                int i=k+j;
                int off=(h==5&&i>0)?31+i:(h==4&&i==w-1)?32+i:64+6*i+h;
                slot[j*6+h]=taps[off];
                if(taps[off])set|=1ULL<<(j*6+h);
            }
            auto &bucket=variants[k/group];
            int best=-1,loss=99;
            for(int j=0;j<(int)bucket.size();j++){
                auto seen=bucket[j].mask;
                int added=__builtin_popcountll(set&~seen);
                if(added<loss && __builtin_popcountll(seen)+added<=10){
                    best=j;loss=added;if(!loss)break;
                }
            }
            if(best<0){best=bucket.size();bucket.emplace_back();}
            auto &f=bucket[best];
            int reg=2+__builtin_popcountll(f.mask);
            emit(0xe8);
            f.calls.push_back(p);val(0);
            for(int j=0;j<group*6;j++)if(slot[j]){
                if(!f.reg[j])f.reg[j]=reg++;
                if(f.reg[j]<=11)vex(ST,f.reg[j],0,slot[j]);
                else{
                    vex(LD,15,0,~(scratchBase+64+j));vex(ST,15,0,slot[j]);
                }
            }
            f.mask|=set;
        }
        vex(ST,1,0,~(scratchBase+31+w));
    }
    void finishGroups(){
        for(int k=0;k<32;k+=group)for(auto &f:variants[k/group]){
            for(auto q:f.calls){int d=p-q-4;memcpy(q,&d,4);}
            for(int j=0;j<group;j++){
                int i=k+j;
                auto reg=f.reg+j*6;
                auto use=[&](int h,int fallback){int r=reg[h];return r&&r<12?r:fallback;};
                auto save=[&](int h,int v){
                    if(reg[h]>=12)vex(ST,v,0,~(scratchBase+64+j*6+h));
                };
                int a=12,b=use(0,13),u=use(1,14),v=use(2,15),h=use(3,12),s=use(5,i?13:14);
                vex(LD,a,0,~(scratchBase+32+i));
                vex(AND,b,0,~(scratchBase+i));
                vex(XOR,i?u:s,a,b);
                vex(AND,i?v:1,a,b);
                save(0,b);
                if(i){
                    vex(AND,h,u,1);vex(XOR,s,u,1);
                    vex(OR,1,v,h);
                    vex(ST,s,0,~(scratchBase+31+i));
                    save(1,u);save(2,v);save(3,h);
                }
                if(reg[4]&&reg[4]<12)vex(OR,reg[4],1,1);
                save(4,1);save(5,s);
            }
            emit(0xc3);
        }
    }
    // A write port forms the same ordered cascade at each bit position.
    // Check the shared data wires and that all of the controls have
    // already been evaluated before contracting a cascade.
    struct Cascade{
        int stage[24];
    };
    vector<Cascade> wr;
    vector<int> column;
    int nwrite=0,writeBase=0;
    void detectWrite(const Net& net){
        if(!rowWidth)return;
        int n=net.g.size();
        auto &g=net.g;
        wr.resize(4096);
        auto chain=[&](int f){
            int x=net.d[f]/2,k=0;
            while(k<24&&x>=net.base&&g[x].op==4&&!special[x]){
                wr[f].stage[k++]=x;x=g[x].y;
            }
            reverse(wr[f].stage,wr[f].stage+k);
            return x==65+f?k:0;
        };
        nwrite=chain(0);
        if(nwrite<4)return;
        column.resize(n,-1);
        for(int f=1;f<4096;f++){
            if(chain(f)!=nwrite){
                if(f<rowWidth)return;
                continue;
            }
            if(f<rowWidth)continue;
            int start=wr[f].stage[0];
            bool ok=true;
            for(int i=0;i<nwrite;i++){
                int x=wr[f].stage[i],b=wr[f%rowWidth].stage[i];
                auto &u=g[x];
                if(u.x>=start||u.z>=start||u.z!=g[b].z||special[x])ok=false;
            }
            if(!ok)continue;
            for(int i=0;i<nwrite;i++)special[wr[f].stage[i]]=2;
            column[start]=f;
            special[start]=3;
        }
    }
    uint8_t *writefn[64][2]={};
    int prevSel[24]={};
    void cascade(int i,const Net& net,vector<int>&loc,vector<int>&next){
        int f=column[i],col=f%rowWidth;
        auto &ids=wr[f].stage;
        for(int k=0;k<nwrite;k++){
            int s=net.g[ids[k]].x;
            if(prevSel[k]!=s){
                vex(LD,14,0,loc[s]);vex(ST,14,0,~(writeBase+k));
                prevSel[k]=s;
            }
        }
        vex(LD,0,0,loc[65+f]);
        for(int pos=0;pos<nwrite;pos+=12){
            int cnt=min(nwrite-pos,12);
            auto &fn=writefn[col][pos/12];
            if(!fn){
                emit(0xe9);auto jmp=p;val(0);
                fn=p;
                for(int j=0;j<cnt;j++){
                    int k=pos+j;
                    vex(XOR,15,j,loc[net.g[ids[k]].z]);
                    vex(AND,15,15,~(writeBase+k));
                    vex(XOR,j+1,j,15);
                }
                emit(0xc3);
                int len=p-jmp-4;memcpy(jmp,&len,4);
            }
            emit(0xe8);val(fn-p-4);
            for(int j=0;j<cnt;j++){
                int x=ids[pos+j];
                if(next[x]){
                    loc[x]=~slots++;
                    vex(ST,j+1,0,loc[x]);
                }
            }
            if(pos+cnt<nwrite)vex(OR,0,cnt,cnt);
        }
    }
    bool build(const Circuit& c,const Net& net){
        if(code==MAP_FAILED)return false;
        const int N=net.g.size(),B=net.base;
        detect(c,net);detectWrite(net);
        vector<int> next(N),loc(N),last(N);
        struct Succ{int x,y,z;};
        vector<Succ> succ(N);
        for(int i:net.d)last[i/2]=next[i/2]=N;
        if(nwrite)for(int i=B;i<N;i++)if(special[i]>=2){
            auto [op,a,b,z]=net.g[i];
            last[a]=next[a]=N;
            last[z]=next[z]=N;
        }
        for(int i=N-1;i>=B;--i){
            if(special[i])continue;
            if(net.g[i].op>=6){
                auto [op,x,y,z]=net.g[i];
                if(op!=8){
                    next[i]=N;
                    succ[i]={next[x],0,0};
                    if(!next[x])last[x]=i;
                    next[x]=i;
                }
                continue;
            }
            if(!next[i])continue;
            auto [op,x,y,z]=net.g[i];
            succ[i]={next[x],next[y],next[z]};
            if(!next[x])last[x]=i;
            if(!next[y])last[y]=i;
            if(z&&!next[z])last[z]=i;
            next[x]=next[y]=i;
            if(z)next[z]=i;
        }
        slots=B+c.O+hot;
        if(net.rows){scratchBase=B+c.O;}
        if(nwrite){writeBase=slots;slots+=24;}
        readPorts(net,loc,next);
        enter(B+c.O);
        unsigned long long mask[2]={~0ULL,(1ULL<<(hot-64))-1};
        if(net.rows){mask[0]=0;mask[1]&=~((1ULL<<(6*group))-1);}
        for(int i=0;i<B;i++)loc[i]=~ffSlot(i);
        vector<int> free;
        free.reserve(N);
        constexpr int NR=14;
        int owner[NR]={},future[NR]={};
        unsigned avail=(1u<<NR)-1;
        auto retire=[&](int r,int n){
            if(r>=0){
                future[r]=n;
                if(!n)avail|=1u<<r;
            }
        };
        auto getSlot=[&](int d){
            if(d<=128&&mask[0]){
                int off=__builtin_ctzll(mask[0]); mask[0]&=mask[0]-1;
                return area+off;
            }
            if(d<=900&&mask[1]){
                int off=__builtin_ctzll(mask[1]); mask[1]&=mask[1]-1;
                return area+64+off;
            }
            if(free.empty())return slots++;
            int s=free.back();free.pop_back();return s;
        };
        auto release=[&](int m){
            int k=~m-area;
            if((unsigned)k<hot)mask[k/64]|=1ull<<(k%64);
            else if(k>=hot)free.push_back(~m);
        };
        for(int i=B;i<N;i++){
            if(special[i]==3){
                for(int j=0;j<NR;j++)if(!(avail>>j&1)){
                    int s=getSlot(last[owner[j]]-i);
                    loc[owner[j]]=~s;vex(ST,j,0,~s);
                }
                avail=(1u<<NR)-1;
                cascade(i,net,loc,next);
                continue;
            }
            if(!next[i]||special[i])continue;
            auto [op,a,b,h]=net.g[i];
            if(op==8){
                int s=getSlot(last[i]-i);
                loc[i]=~s;
                vex(LD,14,0,~(scratchBase+b));vex(ST,14,0,~s);
                continue;
            }
            if(op==6||op==7){
                int x=loc[a];
                int n=succ[i].x;
                retire(x,n);
                if(op==6)vex(ST,load(x,14),0,~(scratchBase+b));
                else{
                    for(int j=0;j<NR;j++)if(!(avail>>j&1)){
                        int s=getSlot(last[owner[j]]-i);
                        loc[owner[j]]=~s;vex(ST,j,0,~s);
                    }
                    avail=(1u<<NR)-1;
                    if(x<0)vex(LD,0,0,x);
                    else if(x!=0)vex(OR,0,x,x);
                    int taps[256]={};
                    while(i+1<N&&net.g[i+1].op==8){
                        i++;
                        if(next[i]){
                            loc[i]=~getSlot(last[i]-i);
                            taps[net.g[i].y]=loc[i];
                        }
                    }
                    inlineRow(b,taps);
                }
                if(!n)release(x);
                continue;
            }
            int x=loc[a],y=loc[b],z=loc[h];
            auto step=succ[i];
            retire(x,step.x);retire(y,step.y);if(h)retire(z,step.z);
            int r;
            if(avail){
                r=__builtin_ctz(avail);
                avail^=1u<<r;
            }else{
                r=0;
                for(int j=1;j<NR;j++)if(future[j]>future[r])r=j;
                if(future[r]<next[i])r=NR;
                else{
                    int s=getSlot(last[owner[r]]-i);
                    vex(ST,r,0,~s);
                    loc[owner[r]]=~s;
                }
            }
            if(!step.x)release(x);
            if(!step.y)release(y);
            if(h&&!step.z)release(z);
            calc(op,r,x,y,z);
            if(r==NR){
                int s=getSlot(last[i]-i);
                vex(ST,r,0,~s);
                loc[i]=~s;
            }else{
                owner[r]=i;future[r]=next[i];loc[i]=r;
            }
        }
        vex(0x76,15,15,15);
        // Snapshot primary/FF sources before updating the state vector.
        for(int w:net.d)if(w/2<B && ~loc[w/2]<B){
            vex(LD,14,0,loc[w/2]);
            loc[w/2]=~slots++;
            vex(ST,14,0,loc[w/2]);
        }
        for(int i=0;i<(int)net.d.size();i++){
            int a=net.d[i],r=loc[a/2];
            if(a&1){vex(XOR,14,15,r);r=14;}
            r=load(r,14);
            vex(ST,r,0,~ffSlot(1+c.I+i));
        }
        leave();
        emit(0xc5);emit(0xf8);emit(0x77);emit(0xc3);
        finishGroups();
        return mprotect(code,limit,PROT_READ|PROT_EXEC)==0;
    }
    using Kernel=void(*)(V*);
    Kernel kernel()const{return reinterpret_cast<Kernel>(code);}
};

template<int P>
inline void transpose(V *x) {
    constexpr uint64_t mask=~uint64_t(0)/((1ULL<<P)+1);
    for(int i=0;i<64;i+=P*2)for(int j=i;j<i+P;j++){
        V a=x[j],b=x[j+P],v=((a>>P)^b)&mask;
        x[j]=a^(v<<P);x[j+P]=b^v;
    }
    if constexpr(P>1)transpose<P/2>(x);
}
vector<uint64_t> run(const Circuit &c,const Program& program){
    vector<uint64_t> res(c.M);
    const size_t len=program.p-program.code;
    int times=c.T;
    int nb=c.M/256;
    auto parked=new V[nb*c.F];
    vector<int> progress(nb);
    constexpr int stride=32;
    vector<int> queue;
    queue.reserve(nb*((times+stride-1)/stride));
    for(int k=0;k<nb;k++)queue.push_back(k);
    int head=0;
    int bytes=(program.slots+65535)/65536*2097152;
    int high=len>5500000?4:len<2400000?(program.scratchBase?6:7):5;
    high=min(high,nb);
    auto arena=(V*)mmap(nullptr,size_t(bytes)*high,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    madvise(arena,size_t(bytes)*high,MADV_HUGEPAGE);
    auto stage=[&](int threads,int maxJobs){
        double t0=omp_get_wtime();
        int prev=head;
        #pragma omp parallel num_threads(threads)
        {
        auto x=arena+size_t(omp_get_thread_num())*(bytes/32);
        auto kernel=program.kernel();
        for(int jobs=0;jobs<maxJobs;jobs++){
            int job=-1;
            #pragma omp critical(simqueue)
            {
                if(head<(int)queue.size())job=queue[head++];
            }
            if(job<0)break;
            int m=job*256;
            uint64_t s[256];
            int start=progress[job],end=min(times,start+stride);
            for(int k=0;k<256;k++)s[k]=mix(c.seed^(m+k))+uint64_t(start)*gamma64;
            if(start)memcpy(x+65,parked+job*c.F,c.F*32);
            else memset(x+65,0,c.F*32);
            for(int t=start;t<end;t++){
            for(int k=0;k<64;k++)for(int w=0;w<4;w++){
                int j=k+64*w;
                x[k+1][w]=mix(s[j]);s[j]+=gamma64;
            }
            transpose<32>(x+1);
            kernel(x);
            auto *out=x+1+c.I+c.F;
            for(int j=0;j<c.O;j++){
                uint64_t h=mix(t*c.O+j);
                V v=out[j];
                for(int w=0;w<4;w++){
                    __m256i saved=_mm256_set1_epi64x(v[w]);
                    __m256i mask=_mm256_set_epi64x(8,4,2,1);
                    __m256i value=_mm256_set1_epi64x(h);
                    for(int k=0;k<64;k+=4){
                        auto ptr=(__m256i*)&res[m+64*w+k];
                        auto bits=_mm256_cmpeq_epi64(_mm256_and_si256(saved,mask),mask);
                        _mm256_storeu_si256(ptr,_mm256_xor_si256(_mm256_loadu_si256(ptr),_mm256_and_si256(bits,value)));
                        mask=_mm256_slli_epi64(mask,4);
                    }
                }
            }
            }
            if(end<times){
                memcpy(parked+job*c.F,x+65,c.F*32);
                progress[job]=end;
                #pragma omp critical(simqueue)
                queue.push_back(job);
            }
        }
        }
        return 1e6*(omp_get_wtime()-t0)/max(1,head-prev);
    };
    if(times>=256&&nb>=8){
        int lo=high-2,best=high;
        double score[10]={};
        for(int j=lo;j<=high;j++)score[j]=stage(j,1);
        for(int j=high;j>=lo;j--){
            auto other=stage(j,1);
            score[j]=min(score[j],other)*0.8+max(score[j],other)*0.2;
            if(score[j]<score[best])best=j;
        }
        stage(best,nb*times);
    }else stage(high,nb*times);
    munmap(arena,size_t(bytes)*high);
    delete[] parked;
    return res;
}
}
vector<uint64_t> simulate(const Circuit& c){

    Net net(c);
    if(c.M%256||c.I!=64||c.G<1024)return portable(c,net);

    if(count(c.type.begin(),c.type.end(),0)>c.G/3)net.packRows();
    Program program(c.G+c.F+c.O);
    if(!program.build(c,net))return portable(c,Net(c));

    return run(c,program);
}
