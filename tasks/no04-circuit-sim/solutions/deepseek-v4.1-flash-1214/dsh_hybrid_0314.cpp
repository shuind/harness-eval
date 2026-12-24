#include <cstdint>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <sys/mman.h>
#include <immintrin.h>
#include <omp.h>
#include <cstdio>
#include <chrono>

struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};
static inline uint64_t splitmix64_next(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t mix64(uint64_t x) { return splitmix64_next(x); }
static inline uint64_t rev64(uint64_t x){
    x = ((x & 0x5555555555555555ULL) << 1) | ((x >> 1) & 0x5555555555555555ULL);
    x = ((x & 0x3333333333333333ULL) << 2) | ((x >> 2) & 0x3333333333333333ULL);
    x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    return __builtin_bswap64(x);
}
static inline void transpose64(uint64_t A[64]) {
    int j,k; uint64_t m,t;
    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j = j >> 1, m = m ^ (m << j)) {
        for (k = 0; k < 64; k = (k + j + 1) & ~j) {
            t = (A[k] ^ (A[k+j] >> j)) & m;
            A[k] = A[k] ^ t;
            A[k+j] = A[k+j] ^ (t << j);
        }
    }
}

struct Ref { int32_t kind; int32_t id; int32_t pol; }; // kind 0 scratch src, 1 FF, 2 node
struct Node {
    uint8_t op; // 0 AND,1 OR,2 XOR,3 ANDN,4 MUX
    uint8_t mixed;
    int32_t r0,r1,r2; // packed refs? store Ref indices
};
struct Program {
    int I,F,G,O,M,T;
    int numSlots; // scratch slots: const + PI + node slots
    int Ln;
    std::vector<Node> nodes;
    std::vector<Ref> nref0, nref1, nref2; // per node inputs: for binary refs0,1; MUX s(ref0),A0(ref1),B0(ref2)
    std::vector<int> slotOf;
    std::vector<uint8_t> needStore;
    std::vector<Ref> dRef, outRef;
    bool inplaceFF;
};

struct Emitter {
    uint8_t* p;
    inline void u8(uint8_t x){ *p++=x; }
    inline void u32(uint32_t x){ memcpy(p,&x,4); p+=4; }
    // VEX2 with 66 prefix, L=1, mm=0F, W=0
    inline void vex2(int regField, int vvvv, uint8_t opcode, uint8_t modrm){
        // regField 0..15 using R bit; modrm uses reg low3
        u8(0xC5);
        u8((uint8_t)((((regField>>3)&1)==0 ? 0x80:0) | (((~vvvv)&0xF)<<3) | 0x05));
        u8(opcode); u8(modrm);
    }
    // memory operand: base 6=rsi or 7=rdi, disp32
    inline void vexMem(int regField, int vvvv, uint8_t opcode, int base, int32_t disp){
        uint8_t modrm=(uint8_t)(0x80 | ((regField&7)<<3) | (base&7));
        vex2(regField, vvvv, opcode, modrm); u32((uint32_t)disp);
    }
    // reg-reg: dest, src1(vvvv), src2(rm)
    inline void vexRegReg(int regField, int vvvv, uint8_t opcode, int rm){
        if(rm<8){
            uint8_t modrm=(uint8_t)(0xC0 | ((regField&7)<<3) | rm);
            vex2(regField, vvvv, opcode, modrm);
        } else {
            // VEX3: C4, byte1 R X B mmmmm, byte2 ~vvvv L pp
            u8(0xC4);
            uint8_t b1=(uint8_t)(((((regField>>3)&1)==0)?0x80:0) | 0x40 | (((rm>>3)&1)==0?0x20:0) | 0x01);
            u8(b1);
            u8((uint8_t)((((~vvvv)&0xF)<<3) | 0x05));
            u8(opcode);
            u8((uint8_t)(0xC0 | ((regField&7)<<3) | (rm&7)));
        }
    }
    inline void loadMem(int dst, int base, int32_t disp){ vexMem(dst,0,0x6F,base,disp); }
    inline void storeMem(int src, int base, int32_t disp){ vexMem(src,0,0x7F,base,disp); }
    inline void opReg(int opcode, int dst, int src1, int src2){ vexRegReg(dst,src1,(uint8_t)opcode,src2); }
    inline void opMem(int opcode, int dst, int src1, int base, int32_t disp){ vexMem(dst,src1,(uint8_t)opcode,base,disp); }
    inline void allones0(){ u8(0xC5); u8(0xFD); u8(0x76); u8(0xC0); }
    inline void epilogue(){ u8(0xC5); u8(0xF8); u8(0x77); u8(0xC3); }
};

struct RefLess { };

static void buildProgram(const Circuit& cir, Program& pr) {
    int I=cir.I,F=cir.F,G=cir.G,O=cir.O;
    int baseGate=2+I+F;
    pr.I=I; pr.F=F; pr.G=G; pr.O=O; pr.M=cir.M; pr.T=cir.T;
    // live backward
    std::vector<uint8_t> live(G,0);
    std::vector<int> stack; stack.reserve(G);
    auto mark=[&](int s){ if(s>=baseGate){ int g=s-baseGate; if(g>=0&&g<G&&!live[g]){live[g]=1; stack.push_back(g);} } };
    for(int x: cir.d) mark(x);
    for(int x: cir.out) mark(x);
    while(!stack.empty()){ int g=stack.back(); stack.pop_back(); mark(cir.in0[g]); mark(cir.in1[g]); mark(cir.in2[g]); }
    // DFS postorder from sinks
    std::vector<int> order; order.reserve(G);
    {
        std::vector<uint8_t> state(G,0);
        std::vector<int> sinks; sinks.reserve(cir.d.size()+cir.out.size());
        for(int x: cir.d) if(x>=baseGate){int g=x-baseGate; if(g>=0&&g<G&&live[g]) sinks.push_back(g);}
        for(int x: cir.out) if(x>=baseGate){int g=x-baseGate; if(g>=0&&g<G&&live[g]) sinks.push_back(g);}
        std::vector<int> stNode, stIdx;
        stNode.reserve(G); stIdx.reserve(G);
        auto pushnode=[&](int s){
            if(state[s]) return;
            state[s]=1; stNode.push_back(s); stIdx.push_back(0);
            while(!stNode.empty()){
                int u=stNode.back(); int &ii=stIdx.back();
                if(ii<3){
                    int inx=(ii==0?cir.in0[u]:(ii==1?cir.in1[u]:cir.in2[u])); ii++;
                    if(inx>=baseGate){ int v=inx-baseGate; if(v>=0&&v<G&&live[v]&&!state[v]){ state[v]=1; stNode.push_back(v); stIdx.push_back(0);} }
                } else { stNode.pop_back(); stIdx.pop_back(); order.push_back(u); }
            }
        };
        for(int s: sinks) if(live[s]) pushnode(s);
        for(int g=0;g<G;g++) if(live[g]&&!state[g]) pushnode(g);
    }
    // Process gates in topo order -> nodes
    {
        int Lc=0; for(int g=0;g<G;g++) if(live[g]) Lc++;
        pr.nodes.reserve(Lc); pr.nref0.reserve(Lc); pr.nref1.reserve(Lc); pr.nref2.reserve(Lc);
    }
    std::vector<Ref> gref(G);
    auto getRef=[&](int sig)->Ref{
        if(sig<2+I) return {0,sig,0};
        if(sig<2+I+F) return {1,sig-(2+I),0};
        int g=sig-baseGate;
        return gref[g];
    };
    auto newNode=[&](uint8_t op,uint8_t mixed,Ref r0,Ref r1,Ref r2)->int{
        int id=(int)pr.nodes.size();
        pr.nodes.push_back({op,mixed,0,0,0});
        pr.nref0.push_back(r0); pr.nref1.push_back(r1); pr.nref2.push_back(r2);
        return id;
    };
    for(int g: order){
        int t=cir.type[g];
        if(t==6){
            Ref a=getRef(cir.in0[g]); a.pol^=1; gref[g]=a; continue;
        }
        if(t==7){
            Ref s=getRef(cir.in0[g]);
            Ref a=getRef(cir.in1[g]);
            Ref b=getRef(cir.in2[g]);
            Ref A0 = s.pol ? b : a;
            Ref B0 = s.pol ? a : b;
            int px=A0.pol, py=B0.pol;
            int id=newNode(4,(uint8_t)(px!=py),s,A0,B0);
            gref[g]={2,id,px};
            continue;
        }
        Ref a=getRef(cir.in0[g]), b=getRef(cir.in1[g]);
        int pa=a.pol, pb=b.pol;
        uint8_t op; Ref oa=a, ob=b; int p;
        switch(t){
            case 0: // AND
            case 3: // NAND
                if(pa==0&&pb==0){ op=0; oa=a; ob=b; p=0; }
                else if(pa==1&&pb==0){ op=3; oa=a; ob=b; p=0; }
                else if(pa==0&&pb==1){ op=3; oa=b; ob=a; p=0; }
                else { op=1; oa=a; ob=b; p=1; }
                if(t==3) p^=1;
                break;
            case 1: // OR
            case 4: // NOR
                if(pa==0&&pb==0){ op=1; oa=a; ob=b; p=0; }
                else if(pa==1&&pb==0){ op=3; oa=b; ob=a; p=1; }
                else if(pa==0&&pb==1){ op=3; oa=a; ob=b; p=1; }
                else { op=0; oa=a; ob=b; p=1; }
                if(t==4) p^=1;
                break;
            case 2: // XOR
            case 5: // XNOR
                op=2; oa=a; ob=b; p=pa^pb;
                if(t==5) p^=1;
                break;
            default: op=0; break;
        }
        int id=newNode(op,0,oa,ob,Ref{0,0,0});
        gref[g]={2,id,p};
    }
    int Ln=(int)pr.nodes.size();
    pr.Ln=Ln;
    pr.slotOf.assign(Ln,-1);
    // resolve sinks
    pr.dRef.resize(F); pr.outRef.resize(O);
    for(int f=0;f<F;f++) pr.dRef[f]=getRef(cir.d[f]);
    for(int j=0;j<O;j++) pr.outRef[j]=getRef(cir.out[j]);
    {
        bool ok=true;
        for(int f=0;f<F;f++) if(pr.dRef[f].kind==1) ok=false;
        for(int j=0;j<O;j++) if(pr.outRef[j].kind==1) ok=false;
        pr.inplaceFF=ok;
    }
    // allocate slots for all nodes using liveness
    std::vector<int> last(Ln,-1);
    for(int i=0;i<Ln;i++){
        const Ref* rs[3]={&pr.nref0[i],&pr.nref1[i],&pr.nref2[i]};
        int nr=(pr.nodes[i].op==4)?3:2;
        for(int k=0;k<nr;k++) if(rs[k]->kind==2){ int v=rs[k]->id; if(i>last[v]) last[v]=i; }
    }
    for(auto& r: pr.dRef) if(r.kind==2){ int v=r.id; if(Ln>last[v]) last[v]=Ln; }
    for(auto& r: pr.outRef) if(r.kind==2){ int v=r.id; if(Ln>last[v]) last[v]=Ln; }
    std::vector<int> head(Ln+1,-1), nextEv(Ln,-1);
    for(int i=0;i<Ln;i++){ int l=last[i]; if(l<0) l=0; nextEv[i]=head[l]; head[l]=i; }
    std::vector<int> slotStack; slotStack.reserve(Ln);
    int nextNew=2+I;
    for(int p=0;p<Ln;p++){
        for(int j=head[p]; j!=-1; j=nextEv[j]) slotStack.push_back(pr.slotOf[j]);
        int sl;
        if(!slotStack.empty()){ sl=slotStack.back(); slotStack.pop_back(); }
        else sl=nextNew++;
        pr.slotOf[p]=sl;
    }
    pr.numSlots=nextNew;
}

struct Operand { bool isReg; int reg; int base; int32_t off; };

static inline Operand getOp(const Program& pr, Ref r, int p, int K) {
    if(r.kind==2){
        int n=r.id;
        if(n > p-K && n < p) return {true, 2 + (n % K), 0, 0};
        return {false, 0, 6, pr.slotOf[n]*32};
    }
    if(r.kind==0) return {false,0,6,r.id*32};
    return {false,0,7,r.id*32};
}

// opcodes: AND DB, OR EB, XOR EF, ANDN DF
static void compileJIT(const Program& pr, const Circuit& cir, std::vector<uint8_t>& code) {
    int Ln=pr.Ln;
    size_t maxBytes=(size_t)Ln*48+(size_t)cir.F*24+256;
    code.reserve(maxBytes);
    code.resize(maxBytes);
    Emitter e{code.data()};
    const int NG=14;
    const int INF=1000000000;
    // consumer lists
    std::vector<int> cnt(Ln,0);
    for(int i=0;i<Ln;i++){
        const Ref* rs[3]={&pr.nref0[i],&pr.nref1[i],&pr.nref2[i]};
        int nr=(pr.nodes[i].op==4)?3:2;
        for(int k=0;k<nr;k++) if(rs[k]->kind==2){
            int v=rs[k]->id;
            bool dup=false;
            for(int q=0;q<k;q++) if(rs[q]->kind==2 && rs[q]->id==v){dup=true;break;}
            if(!dup) cnt[v]++;
        }
    }
    std::vector<int> cstart(Ln+1,0);
    for(int i=0;i<Ln;i++) cstart[i+1]=cstart[i]+cnt[i];
    std::vector<int> clist(cstart[Ln]);
    std::vector<int> ccur(cstart.begin(),cstart.end()-1);
    for(int i=0;i<Ln;i++){
        const Ref* rs[3]={&pr.nref0[i],&pr.nref1[i],&pr.nref2[i]};
        int nr=(pr.nodes[i].op==4)?3:2;
        for(int k=0;k<nr;k++) if(rs[k]->kind==2){
            int v=rs[k]->id;
            bool dup=false;
            for(int q=0;q<k;q++) if(rs[q]->kind==2 && rs[q]->id==v){dup=true;break;}
            if(!dup) clist[ccur[v]++]=i;
        }
    }
    std::vector<int> nptr(Ln), nextUse(Ln,INF);
    for(int i=0;i<Ln;i++){ nptr[i]=cstart[i]; if(cstart[i]<cstart[i+1]) nextUse[i]=clist[cstart[i]]; }
    std::vector<uint8_t> isSink(Ln,0), stored(Ln,0);
    for(auto& r: pr.dRef) if(r.kind==2) isSink[r.id]=1;
    for(auto& r: pr.outRef) if(r.kind==2) isSink[r.id]=1;
    std::vector<int8_t> regOf(Ln,-1);
    int regVal[16]; int regNU[16];
    for(int r=0;r<16;r++){ regVal[r]=-1; regNU[r]=INF; }
    auto memForRef=[&](Ref r, int &base, int32_t &off){
        if(r.kind==2){ base=6; off=pr.slotOf[r.id]*32; }
        else if(r.kind==0){ base=6; off=r.id*32; }
        else { base=7; off=r.id*32; }
    };
    struct Opnd { bool isReg; int reg; int base; int32_t off; };
    auto getOpd=[&](Ref r)->Opnd{
        if(r.kind==2){
            int v=r.id;
            int rg=regOf[v];
            if(rg>=0) return {true,rg,0,0};
            return {false,0,6,pr.slotOf[v]*32};
        }
        if(r.kind==0) return {false,0,6,r.id*32};
        return {false,0,7,r.id*32};
    };
    auto freeValue=[&](int v){
        int rg=regOf[v];
        if(rg>=0){ regVal[rg]=-1; regNU[rg]=INF; regOf[v]=-1; }
    };
    for(int p=0;p<Ln;p++){
        const Node& nd=pr.nodes[p];
        // input operands location BEFORE allocations/evictions
        Opnd A,B,C;
        Ref ra=pr.nref0[p], rb=pr.nref1[p], rc=pr.nref2[p];
        if(nd.op!=4){ A=getOpd(ra); B=getOpd(rb); }
        else { A=getOpd(ra); B=getOpd(rb); C=getOpd(rc); }
        // choose destination register
        int nu = nextUse[p]; // first gate consumer of output
        int dst=-1;
        // find free reg
        for(int r=2;r<16;r++) if(regVal[r]<0){ dst=r; break; }
        if(dst<0){
            // evict farthest next use among 2..15, excluding input regs being used now
            int best=-1; int bestNU=-1;
            for(int r=2;r<16;r++){
                int v=regVal[r];
                bool isInput=false;
                if(nd.op!=4){ if(A.isReg&&A.reg==r) isInput=true; if(B.isReg&&B.reg==r) isInput=true; }
                else { if(A.isReg&&A.reg==r) isInput=true; if(B.isReg&&B.reg==r) isInput=true; if(C.isReg&&C.reg==r) isInput=true; }
                if(isInput) continue;
                int val=regNU[r];
                if(val>bestNU){ bestNU=val; best=r; }
            }
            if(best<0){ // fallback shouldn't happen
                best=2;
            }
            dst=best;
            int victim=regVal[best];
            if(victim>=0){
                if(!stored[victim]){ e.storeMem(best,6,pr.slotOf[victim]*32); stored[victim]=1; }
                regOf[victim]=-1; regVal[best]=-1; regNU[best]=INF;
            }
        }
        // ensure input that was in victim? excluded; but could input location changed? no
        // emit gate compute into dst
        if(nd.op!=4){
            uint8_t opc = nd.op==0?0xDB : nd.op==1?0xEB : nd.op==2?0xEF : 0xDF;
            bool sym=(nd.op!=3);
            if(A.isReg){
                if(B.isReg) e.opReg(opc,dst,A.reg,B.reg);
                else e.opMem(opc,dst,A.reg,B.base,B.off);
            } else if(sym && B.isReg){
                e.opMem(opc,dst,B.reg,A.base,A.off);
            } else {
                e.loadMem(0,A.base,A.off);
                if(B.isReg) e.opReg(opc,dst,0,B.reg);
                else e.opMem(opc,dst,0,B.base,B.off);
            }
        } else {
            bool mixed=nd.mixed;
            int temp2;
            if(!mixed){
                int Sreg;
                if(A.isReg){ Sreg=A.reg; temp2=0; }
                else { e.loadMem(0,A.base,A.off); Sreg=0; temp2=1; }
                if(C.isReg) e.opReg(0xDB,temp2,Sreg,C.reg);
                else e.opMem(0xDB,temp2,Sreg,C.base,C.off);
                if(B.isReg) e.opReg(0xDF,dst,Sreg,B.reg);
                else e.opMem(0xDF,dst,Sreg,B.base,B.off);
            } else {
                int Breg;
                if(C.isReg){ Breg=C.reg; temp2=0; }
                else { e.loadMem(0,C.base,C.off); Breg=0; temp2=1; }
                if(A.isReg) e.opReg(0xDF,temp2,Breg,A.reg);
                else e.opMem(0xDF,temp2,Breg,A.base,A.off);
                int Sreg;
                if(A.isReg) Sreg=A.reg;
                else { int tmpS=(temp2==0)?1:0; e.loadMem(tmpS,A.base,A.off); Sreg=tmpS; }
                if(B.isReg) e.opReg(0xDF,dst,Sreg,B.reg);
                else e.opMem(0xDF,dst,Sreg,B.base,B.off);
            }
            e.opReg(0xEB,dst,dst,temp2);
        }
        // store if sink
        if(isSink[p]){ e.storeMem(dst,6,pr.slotOf[p]*32); stored[p]=1; }
        // allocate dst register to p
        regOf[p]=dst; regVal[dst]=p; regNU[dst]=nu;
        // advance next-use for input node values and free those exhausted
        // collect unique input node ids
        int ids[3]; int ni=0;
        if(nd.op!=4){
            if(ra.kind==2) ids[ni++]=ra.id;
            if(rb.kind==2){ bool d=false; for(int q=0;q<ni;q++) if(ids[q]==rb.id)d=true; if(!d) ids[ni++]=rb.id; }
        } else {
            if(ra.kind==2) ids[ni++]=ra.id;
            if(rb.kind==2){ bool d=false; for(int q=0;q<ni;q++) if(ids[q]==rb.id)d=true; if(!d) ids[ni++]=rb.id; }
            if(rc.kind==2){ bool d=false; for(int q=0;q<ni;q++) if(ids[q]==rc.id)d=true; if(!d) ids[ni++]=rc.id; }
        }
        for(int q=0;q<ni;q++){
            int v=ids[q];
            // advance pointer past this consumer
            while(nptr[v]<cstart[v+1] && clist[nptr[v]]<=p) nptr[v]++;
            int nu2=(nptr[v]<cstart[v+1])?clist[nptr[v]]:INF;
            nextUse[v]=nu2;
            int rg=regOf[v];
            if(rg>=0){
                regNU[rg]=nu2;
                if(nu2==INF) freeValue(v);
            }
        }
        // if output not used by any gate consumer and not sink, free immediately
        if(nu==INF && !isSink[p]) freeValue(p);
        else if(nu==INF && isSink[p]){
            // already stored; free reg (no future gate consumers)
            freeValue(p);
        }
    }
    // FF updates
    if(cir.F>0){
        e.allones0();
        int ffb = pr.inplaceFF ? 7 : 2;
        for(int f=0;f<cir.F;f++){
            Ref r=pr.dRef[f];
            if(r.kind==2){ e.loadMem(1,6,pr.slotOf[r.id]*32); }
            else { int base,off; memForRef(r,base,off); e.loadMem(1,base,off); }
            if(r.pol) e.opReg(0xEF,1,1,0);
            e.storeMem(1,ffb,f*32);
        }
    }
    e.epilogue();
    code.resize((size_t)(e.p - code.data())+16);
}

static inline void run_block(const Program& pr, const Circuit& cir, void* fn,
                             int blockStart, int nvalid, uint64_t* H,
                             uint8_t* scratch, uint8_t* ffA, uint8_t* ffB) {
    int I=pr.I,F=pr.F,O=pr.O,T=pr.T;
    typedef void (*Fn)(const void*, void*, void*);
    Fn f=(Fn)fn;
    memset(scratch,0,(size_t)(2+I)*32);
    memset(scratch+32,0xFF,32);
    alignas(64) uint64_t st[256];
    for(int i=0;i<256;i++){ uint64_t m=(uint64_t)(blockStart+i); uint64_t t=cir.seed^m; st[i]=mix64(t); }
    if(F>0){ memset(ffA,0,(size_t)F*32); if(!pr.inplaceFF) memset(ffB,0,(size_t)F*32); }
    uint8_t* curFF=ffA; uint8_t* nextFF=pr.inplaceFF?ffA:ffB;
    alignas(64) uint64_t hlocal[256];
    for(int i=0;i<256;i++) hlocal[i]=0;
    int nv=std::min(256,nvalid);
    alignas(64) uint64_t wpi[64][4];
    alignas(64) uint64_t outv[64][4];
    for(int t=0;t<T;t++){
        for(int i=0;i<I;i++){ wpi[i][0]=wpi[i][1]=wpi[i][2]=wpi[i][3]=0; }
        for(int k=0;k<4;k++){
            uint64_t A[64];
            for(int b=0;b<64;b++) A[b]=splitmix64_next(st[k*64+b]);
            if(I<=64){
                transpose64(A);
                for(int i=0;i<I;i++) wpi[i][k]=rev64(A[63-i]);
            } else {
                for(int i=0;i<I;i++) wpi[i][k]=0;
                for(int b=0;b<64;b++){ uint64_t bit=1ULL<<b; for(int i=0;i<I;i++) if((A[b]>>i)&1ULL) wpi[i][k]|=bit; }
            }
        }
        memcpy(scratch+64, wpi, (size_t)I*32); // slot 2 -> byte 64
        f(curFF,scratch,nextFF);
        // outputs
        for(int j=0;j<O;j++){
            const Ref& r=pr.outRef[j];
            uint64_t vals[4];
            if(r.kind==2){
                memcpy(vals, scratch + (size_t)pr.slotOf[r.id]*32, 32);
            } else if(r.kind==0){
                memcpy(vals, scratch + (size_t)r.id*32, 32);
            } else {
                memcpy(vals, curFF + (size_t)r.id*32, 32);
            }
            if(r.pol){ vals[0]=~vals[0]; vals[1]=~vals[1]; vals[2]=~vals[2]; vals[3]=~vals[3]; }
            uint64_t C=mix64((uint64_t)t*(uint64_t)O+(uint64_t)j);
            for(int k=0;k<4;k++){
                uint64_t mm=vals[k];
                if(mm){
                    int base=k*64;
                    int lim=(base<nv)?std::min(64,nv-base):0;
                    if(lim<=0) continue;
                    if(lim<64) mm &= (1ULL<<lim)-1;
                    while(mm){ int bit=__builtin_ctzll(mm); hlocal[base+bit]^=C; mm&=mm-1; }
                }
            }
        }
        uint8_t* tmp=curFF; curFF=nextFF; nextFF=tmp;
    }
    for(int i=0;i<nv;i++) H[blockStart+i]=hlocal[i];
}

std::vector<uint64_t> simulate(const Circuit& c) {
    Program pr;
    buildProgram(c,pr);
    std::vector<uint8_t> code;
    compileJIT(pr,c,code);
    size_t codeLen=code.size();
    uint8_t* fn=(uint8_t*)mmap(nullptr,codeLen,PROT_READ|PROT_WRITE|PROT_EXEC,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(fn!=MAP_FAILED) memcpy(fn,code.data(),codeLen);
    std::vector<uint64_t> H(c.M,0);
    if(c.M<=0){ if(fn!=MAP_FAILED) munmap(fn,codeLen); return H; }
    int B=(c.M+255)/256;
    int slotBytes=pr.numSlots*32;
    int ffBytes=c.F*32;
    int muxCnt=0;
    for(uint8_t t: c.type) if(t==7) muxCnt++;
    int cap = ((long long)muxCnt*3 > (long long)c.G) ? 8 : 6;
    int nthreads=std::min(cap, std::min(omp_get_max_threads(), B));
    if(nthreads<1)nthreads=1;
    #pragma omp parallel num_threads(nthreads)
    {
        int tid=omp_get_thread_num();
        uint8_t* scratch=(uint8_t*)aligned_alloc(64,((size_t)slotBytes+63)&~63ULL);
        uint8_t* ffA=(uint8_t*)aligned_alloc(64,((size_t)ffBytes+63)&~63ULL);
        uint8_t* ffB=pr.inplaceFF ? ffA : (uint8_t*)aligned_alloc(64,((size_t)ffBytes+63)&~63ULL);
        memset(scratch,0,slotBytes); if(c.F>0){memset(ffA,0,ffBytes);memset(ffB,0,ffBytes);}
        for(int b=tid;b<B;b+=nthreads){
            int start=b*256; int nvalid=c.M-start;
            run_block(pr,c,fn,start,nvalid,H.data(),scratch,ffA,ffB);
        }
        free(scratch); free(ffA); if(ffB!=ffA) free(ffB);
    }
    if(fn!=MAP_FAILED) munmap(fn,codeLen);
    return H;
}
