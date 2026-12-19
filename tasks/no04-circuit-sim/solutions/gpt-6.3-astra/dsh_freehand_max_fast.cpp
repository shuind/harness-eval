#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <sys/mman.h>
#include <immintrin.h>
#include <omp.h>

#include <cstdlib>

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
using VI=vector<int>;
struct Node {int a,b,d,t;};
// Lower the reachable DAG to AND, XOR and MUX. Each edge uses its low bit
// for complementation. The iterative postorder also gives locality on chains.
struct Net{
 int base,kind; VI ht;
 vector<Node> v; VI ff,out;
 int add(int a,int b,int d,int t){v.push_back({a,b,d,t});return v.size()*2-2;}
 int land(int a,int b){if(a==0||b==0||a==(b^1))return 0; if(a==1||a==b)return b; if(b==1)return a;if(!ht.empty()){
  int &where=ht[(a*43983u+b*877u)&(ht.size()-1)];
  if(where&&v[where].a==a&&v[where].b==b)return where*2;
  where=v.size();
 }return add(a,b,0,0);}
 int lxor(int a,int b){if((a^b)<2||a<2||b<2)return a^b;return add(a,b,0,2);}
 int mux(int s,int a,int b){if(s<=1||a==b)return s==1?b:a; if(a==(b^1))return lxor(s,a); if(a==s||a==0)return land(s,b);if(a==(s^1)||a==1)return land(s,b^1)^1;if(b==s||b==1)return land(s^1,a^1)^1;if(b==(s^1)||b==0)return land(s^1,a);return add(s,a,b,7);}
 int conjunction(int a,int b){
   if(a<2||b<2||a/2==b/2)return land(a,b);
   if(a>b)swap(a,b);
   if(b/2>=base){
     auto [x,y,z,t]=v[b/2];
     // Evaluate the later operand under the condition that a is true.
     if(t==7){
        if(a/2==x/2)b=((a^x)&1?y:z)^(b&1);
     }else{
        if(y/2==a/2)swap(x,y);
        if(x/2==a/2){
           if(t==0)b=(((a^x)&1)?0:y)^(b&1);
           else b=y^((a^x^b^1)&1);
        }
     }
   }
   return land(a,b);
 }
 int exclusive(int a,int b){
   if(max(a,b)/2>=base){
      int lo=min(a,b),hi=max(a,b);
      auto [x,y,z,t]=v[hi/2];
      if(t==2){
        if(lo/2==x/2)return y^((lo^x^hi)&1);
        if(lo/2==y/2)return x^((lo^y^hi)&1);
      }else if(t==0){
        if(lo/2==x/2)return land(x,y^1)^((lo^x^hi)&1);
        if(lo/2==y/2)return land(y,x^1)^((lo^y^hi)&1);
      }
   }
   return lxor(a,b);
 }
 Net(const Circuit& c){
 base=1+c.I+c.F; v.reserve(c.G+base);v.resize(base);
 struct G {int a,b,d,code;};
 vector<G> g(c.G+base+1);g[1].code=1;for(int i=2;i<=base;i++)g[i].code=2*i-2;
 int nmux=0,nand=0;
 for(int k=0;k<c.G;k++){
   int t=c.type[k];nmux+=t==7;nand+=t==0;
   g[k+base+1]={c.in0[k],max(0,c.in1[k]),max(0,c.in2[k]),~t};
 }
 kind=c.G<2048?0:nmux>c.G/3?2:nand>c.G/3?1:0;
 if(kind==2)ht.resize(65536);
 bool local=false;
 if(kind==0&&c.G>10000){
    int pairs=0;for(int i=0;i<c.G;i++)pairs+=c.in0[i]==c.in1[i];
    local=pairs>c.G/150;
 }
 VI stk;stk.reserve(c.G);
 auto get=[&](int i){if(g[i].code>=0)return g[i].code;stk.push_back(i);while(!stk.empty()){
 auto &u=g[stk.back()];int a=g[u.a].code,b=g[u.b].code,d=g[u.d].code;
 if((a|b|d)<0)stk.push_back(a<0?u.a:b<0?u.b:u.d);else{int t=~u.code,z;switch(t){case 0:case 3:z=(local?conjunction(a,b):land(a,b))^(t==3);break;case 1:case 4:z=(local?conjunction(a^1,b^1):land(a^1,b^1))^(t==1);break;case 2:case 5:z=(local?exclusive(a,b):lxor(a,b))^(t==5);break;case 6:z=a^1;break;default:z=mux(a,b,d);}u.code=z;stk.pop_back();}}
 return g[i].code;};
 for(int x:c.d)ff.push_back(get(x));for(int x:c.out)out.push_back(get(x));
 }
 // Fuse half- and full-adders for scheduling only. Preserve every internal
 // node, since register inputs can tap any of them.
 void mult(){
  const int n=v.size();
  int mask=1;while(mask<n)mask*=2;mask--;
  VI ht(mask+1),link(n),mate(n);
  auto hash=[&](int x,int y){return ((x>>1)*1000000007u+(y>>1)*31415927u)&mask;};
  for(int i=n-1;i>=base;i--)if(v[i].t==2){int &r=ht[hash(v[i].a,v[i].b)];link[i]=r;r=i;}
  
  for(int i=base;i<n;i++)if(!v[i].t){int x=v[i].a,y=v[i].b;
   for(int j=ht[hash(x,y)],k=0;j&&k<12;j=link[j],++k)if(v[j].a==x&&v[j].b==y&&!mate[j]){mate[j]=i;mate[i]=j;break;}}
  vector<uint8_t> mode(n);
  VI root(n);for(int i=0;i<n;i++)root[i]=i;
  VI nx(n),row(n);
  for(int i=base;i<n;i++)if(!v[i].t&&!mate[i]){
    int x=v[i].a/2,y=v[i].b/2;
    if(mate[x]&&mate[y]&&root[x]==x&&root[y]==y&&!v[x].t&&!v[y].t&&v[y].a/2==mate[x]&&root[mate[x]]==mate[x]&&root[mate[y]]==mate[y]){
       root[x]=root[y]=root[mate[x]]=root[mate[y]]=i;
       mode[i]=8;
       int z=v[y].b/2;if(mode[z]==8)nx[z]=i;
    }
  }
  for(int i=base;i<n;i++)if(!v[i].t&&mate[i]&&root[i]==i){root[mate[i]]=i;mode[i]=9;}
  for(int i=n-1;i>=0;i--)row[i]=nx[i]?row[nx[i]]:i;
  vector<Node> w;w.reserve(n);w.resize(base);
  VI pos(n);for(int i=0;i<base;i++)pos[i]=i;
  auto cv=[&](int x){return pos[x/2]*2+(x&1);};
  int err=0;
  auto emit=[&](int i){auto [a,b,d,t]=v[i];if((a/2&&pos[a/2]<=0)||(b/2&&pos[b/2]<=0)||(d/2&&pos[d/2]<=0))err=1;
    pos[i]=w.size();w.push_back({cv(a),cv(b),cv(d),t});};
  VI stk;
  
  auto visit=[&](int k){if(pos[k])return;
    stk.push_back(row[root[k]]);
    while(!stk.empty()){
      int i=stk.back();auto [a,b,d,gate]=v[i];int t=mode[i];
      if(t==8){int x=a/2;a=v[b/2].b;b=v[x].a;d=v[x].b;}
      pos[i]=-1;
      int j=a/2&&!pos[a/2]?a/2:b/2&&!pos[b/2]?b/2:d/2&&!pos[d/2]?d/2:0;
      if(j){int r=root[j];if(row[r]!=r&&!pos[row[r]])r=row[r];if(pos[r]){err=1;return;}stk.push_back(r);continue;}
      if(t==8){int x=v[i].a/2,y=v[i].b/2;
         emit(mate[x]);emit(x);emit(mate[y]);emit(y);emit(i);
      }else{if(t==9)emit(mate[i]);emit(i);}
      stk.pop_back();
    }
  };
  for(int x:ff){if(x/2)visit(x/2);if(err)return;}
  for(int x:out){if(x/2)visit(x/2);if(err)return;}
  for(int &x:ff)x=cv(x);for(int &x:out)x=cv(x);
  v.swap(w);
 }
};
// Straight-line AVX2 code emitter. Negative operands are complemented
// slot indices. Use base registers for short disp8 encodings in hot slots.
// rdi is the workspace, rsi and rdx point at the two alternating FF
// banks. Only SIMD data and these private arrays are used by the blocks.
struct Code {
 uint8_t *start,*p; size_t cap;
 Code(size_t n){cap=(n*128+8191)&~size_t(4095);p=start=(uint8_t*)mmap(nullptr,cap,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);madvise(start,cap,MADV_HUGEPAGE);}
 ~Code(){munmap(start,cap);}
 void put(int a){*p++=a;}
 void word(int x){memcpy(p,&x,4);p+=4;}
 enum {XOR=0xef, AND=0xdb, ANDN=0xdf, OR=0xeb, LD=0x6f,ST=0x7f};
 static constexpr int bases[11]={0,1,3,5,8,9,10,11,13,14,15};
 static constexpr int hot=88;int fs,fo,fn;
 void begin(){put(0x53);put(0x55);for(int i=13;i<=15;i++)put(0x41),put(0x50+i-8);
    for(int i=0;i<11;i++){int r=bases[i];put(0x48+(r>=8)*4);put(0x8d);put(0x87+8*(r&7));word((4+8*i)*32);}
    op(0x76,15,15,15);
 }
 void op(int opc,int z,int x,int y){
    int h=(z&8)?0:128;
    int idx=~y;
    int r=y>=0?y:idx<hot?bases[idx/8]:idx>=10000000?0:idx>=fs&&idx<fn?(idx<fo?6:2):7;
    if(r>=8){put(0xc4);put(0x41+h);put(0x7d-8*x);}else{put(0xc5);put(h+0x7d-8*x);}
    put(opc);
    int rm=(r&7)+8*(z&7);
    if(y>=0)put(0xc0+rm);
    else if(idx<hot){int k=((idx&7)-4)*32;if(!k&&(r&7)!=5)put(rm);else{put(0x40+rm);put(k);}}
    else {put(0x80+rm);word((idx>=10000000?idx-10000000:r==6?idx-fs:r==2?idx-fo:idx)*32);}
 }
 void ld(int z,int x){op(LD,z,0,x);}
 void st(int y,int z){op(ST,z,0,~y);}
 void end(){for(int i=15;i>=13;i--)put(0x41),put(0x58+i-8);put(0x5d);put(0x5b);put(0xc5);put(0xf8);put(0x77);put(0xc3);mprotect(start,cap,PROT_READ|PROT_EXEC);}
};
struct Jit: Code{
 int size,pi;VI out;
 struct Var{int last=0,keep=0,slot=-1; int16_t ff=-1; int8_t reg=-1,inv=0;};
 struct Tree {int h,first,step,sel[9];};
 vector<Tree> trees;
 // Detect complete postorder mux trees with equally spaced leaves.
 void findTrees(Net& net){
   auto &v=net.v;int base=net.base;
   for(int i=base;i+62<v.size();i++){
     Node f=v[i];
     if(f.t!=7||f.a/2>=base||f.b/2<base-net.ff.size()||f.b/2>=base||f.d/2>=base||f.b>=f.d||((f.a|f.b|f.d)&1))continue;
     Tree tree{0,f.b/2,(f.d-f.b)/2,{}};
     int j=i,leaf=f.b;
     auto check=[&](auto&& self,int h)->bool{
       if(h==0){leaf+=tree.step*2;return true;}
       int a=leaf;
       if(!self(self,h-1))return false;
       if(h>1)a=(j-1)*2;
       int b=leaf;
       if(!self(self,h-1))return false;
       if(h>1)b=(j-1)*2;
       if(j>=v.size())return false;
       auto [s,x,y,t]=v[j++];
       if(t!=7||x!=a||y!=b||(s&1)||s>=base*2||(h==1&&y>=base*2))return false;
       if(!tree.sel[h])tree.sel[h]=s/2;
       return s&&tree.sel[h]==s/2;
     };
     for(int h=8;h>=6;h--){
        if(i+(1<<h)-1>v.size())continue;
        tree.h=h;j=i;leaf=f.b;
        if(check(check,h)){
           trees.push_back(tree);
           for(int k=i;k<j;k++)v[k].t=99;
           v[i].t=100;i=j-1;break;
        }
     }
   }
   
 }
 struct Helper{int h,step;uint8_t* code;};
 vector<Helper> helpers;
 bool fast4=false;
 void callTree(const Tree& t,int scratch,int offset){
    uint8_t* entry=nullptr;
    for(auto h:helpers)if(h.h==t.h&&h.step==t.step)entry=h.code;
    if(!entry){
       put(0xe9);word(0);entry=p;
       helpers.push_back({t.h,t.step,entry});
       int pos=0,leaf=0;
       auto mux=[&](auto&& self,int h,int z)->void{
         int sel=7+h;
         if(fast4&&h==2){
           // 4:1 select with two-level decoding
           op(AND,z,8,~(10000000+leaf++*t.step));
           op(AND,15,9,~(10000000+leaf++*t.step));op(OR,z,z,15);
           op(AND,z+1,10,~(10000000+leaf++*t.step));
           op(AND,15,11,~(10000000+leaf++*t.step));op(OR,z+1,z+1,15);
           op(OR,z,z,z+1);pos+=2;st(scratch+pos++,z);return;
         }
         int a=z,b=z+1;
         if(h>1){self(self,h-1,z);self(self,h-1,z+1);}
         else {a=~(10000000+leaf++*t.step);b=~(10000000+leaf++*t.step);}
         if(fast4&&h<=4){op(XOR,15,a,b);op(AND,15,15,~(scratch-8+h));op(XOR,z,15,a);st(scratch+pos++,z);return;}
         op(ANDN,15,sel,a);op(AND,z,sel,b);op(OR,z,z,15);
         st(scratch+pos++,z);
       };
       if(t.h<8)mux(mux,t.h,0);
       else{
          mux(mux,7,0);mux(mux,7,0);
          ld(8,~(scratch-1));op(ANDN,15,8,~(scratch+126));op(AND,0,8,0);op(OR,0,0,15);st(scratch+pos++,0);
       }
       put(0xc3);int sz=p-entry;memcpy(entry-4,&sz,4);
    }
    for(int i=1;i<=t.h;i++){
       if(i==8){ld(15,~(offset+t.sel[i]));st(scratch-1,15);}
       else ld(7+i,~(offset+t.sel[i]));
    }
    if(fast4){
       st(scratch-5,10);st(scratch-4,11);
       op(ANDN,10,8,9);op(AND,11,8,9);op(ANDN,9,9,8);op(OR,8,8,11);op(OR,8,8,10);op(0x76,15,15,15);op(XOR,8,8,15);
    }
    put(0x48);put(0x8d);put(0x86);word((offset+t.first-fs)*32);
    put(0xe8);word(entry-p-4);
    op(0x76,15,15,15);
    put(0x48);put(0x8d);put(0x87);word(4*32);
 }
 struct Chain{ int n;int start; uint8_t* code;uint64_t flip; };
 vector<Chain> chains;
 // Find runs of write-port muxes; emit shared code per data vector.
 void findChains(Net& net){
   auto &v=net.v;
   for(int i=net.base;i<v.size();i++)if(v[i].t==7&&v[i].b/2<net.base){
      int j=i;
      while(j<v.size()&&j<i+32&&v[j].t==7&&v[j].a<2*i&&v[j].d<2*i&&(j==i||v[j].b==(j-1)*2))j++;
      if(j-i>=6){v[i].t=50+j-i;for(int k=i+1;k<j;k++)v[k].t=49;i=j-1;}
   }
 }
 // Ripple adders: three adjacent cells per helper, returning every
 // intermediate wire in a register and updating the running sums in place.
 struct RowSub{uint8_t *entry=nullptr;};
 RowSub subs[4];
 uint8_t* adder(int len){
    if(subs[len].entry)return subs[len].entry;
    put(0xe9);word(0);
    auto entry=subs[len].entry=p;
    int c=1;
    for(int j=0;j<len;j++){

       int pp=2+5*j,g=pp+2,pr=pp+1,cp=pp+3;
       int co=j+1==len?1:pp+4;
       op(AND,pp,0,~(10000000+j+64));
       ld(g,~(10000000+j+1));
       op(XOR,pr,pp,g);op(AND,g,pp,g);
       op(XOR,cp,pr,c);st(10000000+j,cp);
       op(AND,cp,pr,c);op(OR,co,g,cp);
       c=co;
    }
    put(0x48);put(0x83);put(0xc0);put(len*32);
    put(0xc3);int sz=p-entry;memcpy(entry-4,&sz,4);
    return entry;
 }
 void detectRows(Net& net,vector<Var>& state,VI& rows,VI& reuse,int lim){
    auto& v=net.v;int n=v.size();
    auto cell=[&](int i){
      if(i+5>=n)return false;
      if(v[i].t||v[i+1].t!=2||v[i+2].t||v[i+3].t!=2||v[i+4].t||v[i+5].t)return false;
      return v[i+1].b==i*2&&v[i+2].b==i*2&&v[i+1].a==v[i+2].a&&
             v[i+3].a==(i+1)*2&&v[i+4].a==(i+1)*2&&v[i+3].b==v[i+4].b&&
             v[i+5].a==(i+2)*2+1&&v[i+5].b==(i+4)*2+1;
    };
    int prev=0;
    for(int i=net.base;i<n;i++){
      if(!cell(i)||v[i+1].a/2>=i||v[i+3].b/2>=i)continue;
      int j=i;
      while(j<i+6*32&&cell(j)&&v[j].a/2<i&&v[j].b==v[i].b&&v[j+1].a/2<i&&(i==j||v[j+3].b==(j-1)*2+1))j+=6;
      int len=(j-i)/6;
      bool live=len>=4;
      for(int k=i;k<j;k++)if(!state[k].last)live=false;
      if(!live){i=j-1;continue;}
      rows[i]=len;
      for(int k=max(net.base,i-lim);k<i;k++)if(state[k].keep>=i)state[k].keep=0;
      if(rows[prev]==len){
        bool ok=true;
        for(int l=0;l<len;l++){
           int wanted=l+1<len?(prev+6*(l+1)+3)*2:(prev+6*len-1)*2+1;
           if(v[i+6*l+1].a!=wanted)ok=false;
        }
        if(ok){reuse[i]=-1;reuse[prev]=i;}
      }
      prev=i;i=j-1;
    }
 }
 Jit(Net& net):Code(net.v.size()+net.ff.size()){
 int n=net.v.size(),base=net.base;
 vector<Var> state(n);

 if(net.kind==2){findTrees(net);findChains(net);}
 fast4=trees.size()&&trees[0].h>=7;
 int which=0;
 int strip=trees.size()&&net.ff.size()>=4096?trees[0].step:0;
 if(strip&&4096%strip!=0)strip=0;
 int bits=base-net.ff.size();
 int cols=strip?4096/strip:0;
 auto perm=[&](int x){int j=x-bits;return (unsigned)j<4096&&strip?bits+(j%strip)*cols+j/strip:x;};
 if(strip){for(auto &t:trees)if(t.step!=strip||t.first<bits||t.first+((1<<t.h)-1)*strip>=bits+4096||perm(t.first)+((1<<t.h)-1)!=perm(t.first+((1<<t.h)-1)*strip)){strip=0;break;}}
 if(strip){
   auto cp=net.ff;for(int i=0;i<4096;i++)net.ff[perm(bits+i)-bits]=cp[i];
   for(auto &t:trees){t.first=perm(t.first);t.step=1;for(int j=1;j<=t.h;j++)t.sel[j]=perm(t.sel[j]);}
 }
 
 for(int x:net.out)state[x/2].last=n;
 int lim=net.kind==0?68:net.kind==1?58:59;
 int hor=1000;
 int temps=hor+hot+4;int first=temps+256;pi=first;
 fo=first+base;fs=fo-net.ff.size();fn=fo+net.ff.size();
 for(int i=0;i<base;i++)state[i].slot=first+perm(i);
 for(int j=0;j<net.ff.size();j++){
   int x=net.ff[j]; auto &u=state[x/2];u.last=n;
   if(x/2>=base&&u.ff<0)u.ff=j;
 }

 for(int i=n-1;i>=base;i--){auto [a,b,d,t]=net.v[i];
    if(t==99)continue;
    if(t==100){continue;}
    if(t>50){
       int len=t-50;
       for(int j=len-1;j>=0;j--){auto&g=net.v[i+j];
          for(int x:{g.a/2,g.d/2})if(!state[x].last)state[x].last=i+j;
       }
       continue;
    }
    if(!state[i].last||t==49)continue;
    for(int x:{a/2,b/2,d/2}){auto&u=state[x];if(!u.last)u.last=i;if(i-x<=lim&&!u.keep)u.keep=i;}
 }
 if(net.kind==2)for(int i=base;i<n;i++){
   if(net.v[i].t>50&&net.v[i].t<99){for(int k=max(base,i-lim);k<i;k++)if(state[k].keep>=i)state[k].keep=0;}
 }
 // Linear-scan allocation. Prefer retaining near uses in registers,
 // recycle short and long lived spill slots separately.
 int nshort=0,lo=fo+net.ff.size(),nlong=lo;VI free,big;

 U avail=0;
 auto getSlot=[&](){
    if(avail){int q=__builtin_ctzll(avail);avail&=avail-1;return q;}
    if(free.empty())return nshort++;
    int q=free.back();free.pop_back();return q;
 };
 auto releaseSlot=[&](int i){if(i<64)avail|=U(1)<<i;else free.push_back(i);};
 const int saveR=12;
 VI rows,reuse;int prior=0;int bank[32]={};
 // Small arrays usually fit well in the register allocator without helpers.
 if(net.kind==1){
    int count=0;
    for(int i=base+70;i<min(n,base+10000);i++)
       count+=net.v[i].t==2&&i-net.v[i].a/2>65&&i-net.v[i].a/2<230;
    if(count>=450){rows.resize(n);reuse.resize(n);detectRows(net,state,rows,reuse,lim);nshort=8;}
 }
 int prevchain=-1,plen=0;int cache=-1,prev=-1;int regs[16]={};unsigned mask=4095;
 begin();
 if(!rows.empty())st(temps+132,15);
 for(int i=base;i<n;i++){
   if(!rows.empty()&&rows[i]){
      int len=rows[i],j=i+6*len;
      int next=reuse[i]>0?reuse[i]:0;
      bool shared=reuse[i]<0||(prior&&reuse[prior]==i);
      auto &v=net.v;

      auto load=[&](int z,int k){auto &f=state[k/2];if(f.inv^(k&1))op(XOR,z,15,~f.slot);else ld(z,~f.slot);};
      for(int l=0;l<len;l++){
        int x=v[i+l*6].a;
        if(bank[l]!=x){load(2,x);st(temps+64+l,2);bank[l]=x;}
        if(!shared){load(2,v[i+l*6+1].a);st(temps+l+1,2);}
      }
      load(0,v[i].b);load(1,v[i+3].b);
      for(int k=i;k<j;k++){
        auto &g=v[k];for(int arg:{g.a/2,g.b/2})if(arg<i&&state[arg].last==k){int sl=state[arg].slot;
          if(sl<temps)releaseSlot(sl);else if(sl>=lo)big.push_back(sl);
        }
      }
      put(0x48);put(0x8d);put(0x87);word(temps*32);

      auto tap=[&](int k,int z,int inv){
        auto &f=state[k];f.inv=inv;
        if(f.ff>=0){f.slot=fo+f.ff;if(inv^(net.ff[f.ff]&1)){op(XOR,z,z,~(temps+132));f.inv^=1;}}
        else if(f.last==n||f.last-k>hor){if(big.empty())f.slot=nlong++;else f.slot=big.back(),big.pop_back();}
        else f.slot=getSlot();
        st(f.slot,z);
      };
      for(int cur=i;cur<j;){
         int width=min(3,(j-cur)/6);
         auto sub=adder(width);
         put(0xe8);word(sub-p-4);
         int end=cur+width*6;
         for(int l=cur;l<end;l+=6)for(int b=0;b<5;b++){
            int k=l+b+(b>=3);if(state[k].last<j)continue;
            if(k==j-1&&next&&state[k].last<next+6*len){state[k].slot=temps+len;state[k].inv=1;continue;}
            int z=k==end-1?1:2+(l-cur)/6*5+b;
            tap(k,z,b==4);
            if(z==1&&state[k].inv!=1)op(XOR,1,1,~(temps+132));
         }
         cur=end;
      }
      op(0x76,15,15,15);
      if(next)st(temps+len,1);
      put(0x48);put(0x8d);put(0x87);word(4*32);
      for(int l=0;l<len;l++){
        int k=i+l*6+3;
        if(state[k].last<j)continue;
        if(next&&state[k].last<next+6*len){state[k].slot=temps+l;continue;}
        int z=l%6;ld(z,~(temps+l));tap(k,z,0);
      }
      cache=prev=-1;prior=i;i=j-1;continue;
   }

   if(net.v[i].t==100){
     auto &tree=trees[which++];
     prevchain=-1;cache=prev=-1;callTree(tree,temps,first);
     for(int j=0;j<(1<<tree.h)-1;j++){
        auto &f=state[i+j];if(!f.last)continue;
        if(f.ff>=0){f.slot=fo+f.ff;f.inv=net.ff[f.ff]&1;}
        else if(big.empty())f.slot=nlong++;
        else f.slot=big.back(),big.pop_back();
        int z=j%10;auto nd=net.v[i+j];
        if(fast4&&nd.b/2<base){
           ld(10,~state[nd.a/2].slot);
           op(ANDN,11,10,~state[nd.b/2].slot);op(AND,z,10,~state[nd.d/2].slot);op(OR,z,z,11);
        } else ld(z,~(temps+j));
        if(f.inv)op(XOR,z,15,z);st(f.slot,z);
     }
     i+=(1<<tree.h)-2;continue;
   }
   if(net.v[i].t>50){
     int len=net.v[i].t-50;
     bool reuse=prevchain>=0&&len==plen;
     uint64_t flip=0;
     for(int j=0;j<len;j++){
        auto &g=net.v[i+j];int x=g.a;
        if(reuse&&net.v[prevchain+j].a!=x)reuse=false;
        flip|=uint64_t(state[x/2].inv^(x&1))<<j;
     }
     uint8_t* entry=nullptr;
     for(int k=(int)chains.size()-1;k>=0&&k>=(int)chains.size()-400;k--){auto &h=chains[k];if(h.n!=len||h.flip!=flip)continue;
        int j=0;while(j<len&&net.v[h.start+j].d==net.v[i+j].d)j++;
        if(j==len){entry=h.code;break;}
     }
     if(!entry){
        put(0xe9);word(0);entry=p;chains.push_back({len,i,entry,flip});
        int old=0;
        for(int j=0;j<len;j++){
           ld(12,~(temps+50+j));
           int w=net.v[i+j].d;
           int z=~state[w/2].slot;
           if((state[w/2].inv^(w&1)))op(XOR,14,15,z),z=14;
           op((flip>>j)&1?AND:ANDN,13,12,old);
           op((flip>>j)&1?ANDN:AND,14,12,z);
           int dest=max(0,j+saveR-len);
           op(OR,dest,13,14);
           if(j+saveR<len)st(temps+90+j,dest);
           old=dest;
        }
        put(0xc3);int sz=p-entry;memcpy(entry-4,&sz,4);
     }
     if(!reuse)for(int j=0;j<len;j++){
        auto &f=state[net.v[i+j].a/2];ld(j%12,~f.slot);st(temps+50+j,j%12);
     }
     int b=net.v[i].b;
     if(state[b/2].inv^(b&1))op(XOR,0,15,~state[b/2].slot);else ld(0,~state[b/2].slot);
     put(0xe8);word(entry-p-4);
     for(int j=0;j<len;j++){
        auto &node=net.v[i+j];
        for(int k:{node.a/2,node.d/2}){
          auto &x=state[k];if(x.last==i+j){if(x.slot<temps)releaseSlot(x.slot);else if(x.slot>=lo)big.push_back(x.slot);}
        }
        auto &f=state[i+j];if(!f.last)continue;
        if(f.ff>=0){f.slot=fo+f.ff;f.inv=net.ff[f.ff]&1;}
        else if(big.empty())f.slot=nlong++;
        else f.slot=big.back(),big.pop_back();
        int z=j+saveR-len;
        if(z<0){z=12;ld(z,~(temps+90+j));}
        if(f.inv)op(XOR,z,15,z);st(f.slot,z);
     }
     prevchain=i;plen=len;i+=len-1;cache=prev=-1;continue;
   }
   auto &f=state[i];if(!f.last)continue;
   auto [a,b,d,t]=net.v[i];
   auto arg=[&](int k){auto &x=state[k/2];
    
    if(x.reg>=0&&x.keep>=i){if(x.keep==i)mask|=1u<<x.reg;return int(x.reg);}
    return ~x.slot;};
   int x=arg(a),y=arg(b),w=t==7?arg(d):0;int s=state[a/2].inv^(a&1),u=state[b/2].inv^(b&1);
   int z=12;
   if(f.keep){
     if(!mask){int m=0;for(int j=1;j<12;j++)if(state[regs[m]].keep<state[regs[j]].keep)m=j;
        auto &old=state[regs[m]];if(old.keep>f.keep){if(old.slot<0){old.slot=getSlot();st(old.slot,m);}old.reg=-1;mask|=1<<m;}
     }
     if(mask){z=f.reg=__builtin_ctz(mask);mask&=mask-1;regs[z]=i;}
   }
   if(t!=7){
      int opc=t==2?XOR:s==u?(s?OR:AND):ANDN;
      f.inv=t==2?s^u:s&u;
      int va=a/2,vb=b/2;
      if(opc==ANDN&&u){swap(x,y);swap(va,vb);}
      if(va==cache)x=13;
      if(vb==cache)y=13;
      if(va==prev)x=14;
      if(vb==prev)y=14;
      if(opc!=ANDN&&x<0&&(y>=0||vb<va)){swap(x,y);swap(va,vb);}
      if(x<0){int dest=y!=13&&(y==14||va<base||cache>=base)?13:14;ld(dest,x);x=dest;if(dest==13)cache=va;else prev=va;}
      if(y>=8&&x<8&&opc!=ANDN)swap(x,y);
      op(opc,z,x,y);
   }
   else{
      cache=prev=-1;int r=state[d/2].inv^(d&1);
      if(s){swap(y,w);swap(u,r);}
      if(x<0)ld(12,x),x=12;
      op(ANDN,13,x,y);
      if(u!=r)op(XOR,14,15,w),w=14;
      op(AND,14,x,w);op(OR,z,13,14);
      f.inv=u;
   }
   auto done=[&](int k){auto &x=state[k/2];if(x.last==i&&x.slot>=0){if(x.slot<temps)releaseSlot(x.slot);else if(x.slot>=lo)big.push_back(x.slot);}};
   done(a);done(b);if(d)done(d);
   if(f.last!=f.keep||f.reg<0){
      if(f.ff>=0){f.slot=fo+f.ff;if(f.inv^(net.ff[f.ff]&1)){f.inv^=1;op(XOR,z,15,z);}}
      else if(f.last==n||f.last-i>hor){if(big.empty())f.slot=nlong++;else f.slot=big.back(),big.pop_back();}
      else f.slot=getSlot();
      st(f.slot,z);
   }
 }
 size=nlong;
 int j=0;
 for(int x:net.ff){auto &f=state[x/2];if(f.ff!=j){int z=j%12;if(f.inv^(x&1))op(XOR,z,15,~f.slot);else ld(z,~f.slot);st(fo+j,z);}j++;}
 for(int x:net.out){auto &f=state[x/2];out.push_back(2*f.slot+(f.inv^(x&1)));}
 end();
 }
};
constexpr U W=0x9E3779B97F4A7C15ULL;
inline U mix(U z){z+=W;z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
using V=__m256i;
void run(const Circuit& c,const Jit& code,int m0,U *res,V* buf, V* dig,int t0,int t1){

 if(!t0)memset(buf+code.pi,0,32*(c.I+c.F+1));
 U seed[256];for(int i=0;i<256;i++)seed[i]=mix(c.seed^(m0+i));
 for(int t=t0;t<t1;t++){
    // Pack a 64 x 256 bit matrix with four parallel 64 x 64 transposes.
    V rows[64];
    for(int i=0;i<64;i++)rows[i]=_mm256_set_epi64x(mix(seed[i+192]+t*W),mix(seed[i+128]+t*W),mix(seed[i+64]+t*W),mix(seed[i]+t*W));
    auto xpose=[&]<int S>() __attribute__((always_inline)) {
      V mask=_mm256_set1_epi64x(~U(0)/((1ULL<<S)+1));
      for(int i=0;i<64;i+=S*2)for(int j=i;j<i+S;j++){
         V sw=(_mm256_srli_epi64(rows[j],S)^rows[j+S])&mask;
         rows[j]^=_mm256_slli_epi64(sw,S); rows[j+S]^=sw;
      }
    };
    xpose.template operator()<32>();xpose.template operator()<16>();xpose.template operator()<8>();
    xpose.template operator()<4>();xpose.template operator()<2>();xpose.template operator()<1>();
    memcpy(buf+code.pi+1,rows,c.I*32);
    ((void(*)(V*,V*,V*))code.start)(buf,buf+(t&1?code.fo:code.fs),buf+(t&1?code.fs:code.fo));
    for(int j=0;j<c.O;j++){
       int x=code.out[j];int idx=x>>1;if((t&1)&&idx>=code.fs&&idx<code.fn)idx+=idx<code.fo?c.F:-c.F;V bits=buf[idx]^_mm256_set1_epi64x(-(x&1));
       U mask=mix(U(t)*c.O+j);
       while(mask){int k=__builtin_ctzll(mask);dig[k]^=bits;mask&=mask-1;}
    }
    
 }
 if(t1!=c.T)return;
 for(int i=0;i<min(256,c.M-m0);i++){
   U ans=0;for(int j=0;j<64;j++)ans|=((U(dig[j][i>>6])>>(i&63))&1)<<j;
   res[m0+i]=ans;
 }

}
}
vector<U> simulate(const Circuit& c){
 Net net(c);if(net.kind==1)net.mult();

 Jit code(net);
 vector<U> res(c.M);int nb=(c.M+255)/256;
 // A full independent batch consumes a private register file and spill
 // space. Limit concurrent batches to keep these and the code in LLC.
 int bytes=code.p-code.start;
 int stride=(code.size+64+3)&~3;
 V* buf=(V*)_mm_malloc(size_t(nb)*stride*32,64);
 VI pos(nb);
 for(int i=0;i<nb;i++)memset(buf+i*stride+code.size,0,64*sizeof(V));
 auto work=[&](int i,int to){
   V *p=buf+i*stride;
   run(c,code,i*256,res.data(),p,p+code.size,pos[i],to);
   pos[i]=to;
 };
 int nt=min(nb,4);
 // Use early cycles to choose batch-level parallelism. A larger team can
 // be slower when too many simultaneous spills exceed the shared cache.
 if(nb>=8 && c.T>=256 && bytes>1500000){
   int upper=bytes>5000000?4:(net.kind==2||bytes<2700000?6:5);
   int lower=bytes>4400000?2:3;
   double best=1e9;
   for(int count=lower;count<=upper;count++){
     double rates[8]{};
     #pragma omp parallel for num_threads(count)
     for(int i=0;i<count;i++){
        work(i,pos[i]+5);
        double start=omp_get_wtime();
        work(i,pos[i]+22);
        rates[i]=1.0/max(1.e-9,omp_get_wtime()-start);
     }
     // Independent batches are assigned dynamically, hence aggregate
     // throughput predicts the makespan better than the slowest batch.
     double rate=0;
     for(int i=0;i<count;i++)rate+=rates[i];
     double unit=1.0/rate;
     if(count==4)unit*=0.93;
     if(count==5||count==6)unit*=1.04;
     if(unit<best){best=unit;nt=count;}
     if(unit>1.4*best)break;
   }
 }
 #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
 for(int i=0;i<nb;i++)work(i,c.T);
 _mm_free(buf);
 return res;
}
