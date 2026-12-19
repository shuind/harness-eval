#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cmath>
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

static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t splitmix_next(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Asm {
    std::vector<uint8_t> c;
    void reserve(size_t n){ c.reserve(n); }
    inline void u8(uint32_t x){ c.push_back((uint8_t)x); }
    inline void u32(int32_t x){ for(int i=0;i<4;i++) c.push_back((uint8_t)((uint32_t)x>>(8*i))); }
    // baseKind: 0=rdi(vals), 1=rsi(curFF), 2=rdx(nextFF)
    inline void vex(int opcode,int reg,int vvvv,int rm,bool mem,int baseKind,int32_t disp,int pp) {
        int R = (reg>=8)?0:1;
        int B; int baseRm=7;
        if(mem){ B=1; static const int br[3]={7,6,2}; baseRm=br[baseKind]; }
        else { B=(rm>=8)?0:1; }
        int X=1;
        u8(0xC4);
        u8((R<<7)|(X<<6)|(B<<5)|1);
        u8((uint8_t)(((~vvvv)&15)<<3 | (1<<2) | pp));
        u8((uint8_t)opcode);
        if(mem){
            u8((uint8_t)((2<<6)|((reg&7)<<3)|baseRm));
            u32(disp);
        } else {
            u8((uint8_t)((3<<6)|((reg&7)<<3)|(rm&7)));
        }
    }
    inline void load(int dst,int baseKind,int32_t disp){ vex(0x6F,dst,0,0,true,baseKind,disp,1); }
    inline void store(int src,int baseKind,int32_t disp){ vex(0x7F,src,0,0,true,baseKind,disp,1); }
    inline void opRR(int opcode,int dst,int s1,int s2){ vex(opcode,dst,s1,s2,false,0,0,1); }
    inline void opRM(int opcode,int dst,int s1,int baseKind,int32_t disp){ vex(opcode,dst,s1,0,true,baseKind,disp,1); }
    inline void allones(int r){ vex(0x76,r,r,r,false,0,0,1); }
    inline void finish(){ u8(0xC5); u8(0xF8); u8(0x77); u8(0xC3); }
};

struct Loc { bool isReg; int reg; int base; int32_t disp; };

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I=c.I, F=c.F, G=c.G, O=c.O, M=c.M, T=c.T;
    const int off_ff = 2 + I;
    const int off_g  = 2 + I + F;
    const int B = off_g;

    // Keep all gates (avoid liveness pass); all perf circuits are fully live.
    int n = G;

    // ---------- build compact DAG ----------
    std::vector<int> indeg(n,0), outcnt(n,0);
    std::vector<int> raw0(n), raw1(n), raw2(n); // source descriptors: base signal (<B) or B+compId
    std::vector<uint8_t> tcomp(n);
    for(int k=0;k<n;k++){
        int a=c.in0[k], b=c.in1[k], e=c.in2[k];
        uint8_t t=c.type[k]; tcomp[k]=t;
        auto mapSig=[&](int x)->int{ if(x<off_g) return x; return B + (x-off_g); };
        raw0[k]=mapSig(a);
        raw1[k]=(t==6)? -1 : mapSig(b);
        raw2[k]=(t==7)? mapSig(e) : -1;
        auto depAdd=[&](int x){ if(x>=off_g){ int p=x-off_g; indeg[k]++; outcnt[p]++; } };
        depAdd(a);
        if(t!=6) depAdd(b);
        if(t==7) depAdd(e);
    }
    std::vector<int> offs(n+1,0);
    for(int k=0;k<n;k++) offs[k+1]=offs[k]+outcnt[k];
    std::vector<int> cons(offs[n]);
    std::vector<int> cur(n);
    for(int k=0;k<n;k++) cur[k]=offs[k];
    for(int k=0;k<n;k++){
        uint8_t t=c.type[k];
        auto addC=[&](int x){ if(x>=off_g){ int p=x-off_g; cons[cur[p]++]=k; } };
        addC(c.in0[k]); if(t!=6) addC(c.in1[k]); if(t==7) addC(c.in2[k]);
    }
    // DFS postorder topological order (keeps producer-consumer locality)
    std::vector<int> order; order.reserve(n);
    {
        std::vector<uint8_t> vis(n,0);
        std::vector<int> sn, si;
        auto depAt=[&](int k,int qq)->int{
            int sig = qq==0?raw0[k] : (qq==1?raw1[k]:raw2[k]);
            if(sig < 0) return -1;
            if(sig >= B) return sig - B;
            return -1;
        };
        auto push=[&](int k){ if(k>=0 && !vis[k]){ vis[k]=1; sn.push_back(k); si.push_back(0);} };
        auto drain=[&](){ while(!sn.empty()){ int u=sn.back(); int &ix=si.back();
            if(ix<3){ int d=depAt(u,ix++); if(d>=0) push(d); }
            else { order.push_back(u); sn.pop_back(); si.pop_back(); } } };
        for(int x:c.out) if(x>=off_g){ push(x-off_g); drain(); }
        for(int f=0;f<F;f++) if(c.d[f]>=off_g){ push(c.d[f]-off_g); drain(); }
        for(int k=0;k<n;k++){ push(k); drain(); }
    }
    n=(int)order.size();
    std::vector<int> pos(n);
    for(int i=0;i<n;i++) pos[order[i]]=i;

    // ---- rewrite source descriptors to producer positions ----
    std::vector<int> s0(n), s1(n), s2(n);
    std::vector<uint8_t> typ(n);
    // For consumer CSR, need unique gate deps per pos
    std::vector<int> d0(n), d1(n), d2(n);
    for(int i=0;i<n;i++){
        int k=order[i]; uint8_t t=tcomp[k]; typ[i]=t;
        auto conv=[&](int v)->int{ if(v>=B) return B + pos[v-B]; return v; };
        s0[i]=conv(raw0[k]);
        s1[i]=(t==6)? -1 : conv(raw1[k]);
        s2[i]=(t==7)? conv(raw2[k]) : -1;
        // unique gate deps
        int arr[3]; int na=0;
        for(int q2=0;q2<3;q2++){
            int v = q2==0?s0[i] : (q2==1?s1[i]:s2[i]);
            if(v>=B){
                int pp=v-B; bool found=false;
                for(int z=0;z<na;z++) if(arr[z]==pp){found=true;break;}
                if(!found) arr[na++]=pp;
            }
        }
        d0[i]=na>0?arr[0]:-1; d1[i]=na>1?arr[1]:-1; d2[i]=na>2?arr[2]:-1;
    }
    // consumer CSR sorted by position
    std::vector<int> ccount(n,0);
    for(int i=0;i<n;i++){
        if(d0[i]>=0) ccount[d0[i]]++;
        if(d1[i]>=0) ccount[d1[i]]++;
        if(d2[i]>=0) ccount[d2[i]]++;
    }
    std::vector<int> cstart(n+1,0);
    for(int i=0;i<n;i++) cstart[i+1]=cstart[i]+ccount[i];
    std::vector<int> cpos(cstart[n]);
    std::vector<int> cfill(n);
    for(int i=0;i<n;i++) cfill[i]=cstart[i];
    for(int i=0;i<n;i++){
        if(d0[i]>=0) cpos[cfill[d0[i]]++]=i;
        if(d1[i]>=0) cpos[cfill[d1[i]]++]=i;
        if(d2[i]>=0) cpos[cfill[d2[i]]++]=i;
    }

    // external uses (out and d)
    std::vector<uint8_t> outExt(n,0);
    std::vector<int> outSrcPos(O,-1); // >=0 gate pos, or signal id in outBase? encode later
    std::vector<int> outKind(O,0); // 0 base vals,1 curFF,2 gate
    for(int j=0;j<O;j++){
        int x=c.out[j];
        if(x>=off_g){ int p=pos[x-off_g]; outKind[j]=2; outSrcPos[j]=p; outExt[p]=1; }
        else if(x>=off_ff){ outKind[j]=1; outSrcPos[j]=x; }
        else { outKind[j]=0; outSrcPos[j]=x; }
    }
    // d refs for live FFs only
    std::vector<int> headD(n,-1);
    std::vector<int> nextD(F,-1);
    struct DirectD { int f; int kind; int idx; }; // kind0 vals base idx, kind1 curFF idx
    std::vector<DirectD> directD;
    for(int f=0; f<F; f++){
        int x=c.d[f];
        if(x>=off_g){
            int p=pos[x-off_g];
            nextD[f]=headD[p]; headD[p]=f;
        } else if(x>=off_ff){ directD.push_back({f,1,x-off_ff}); }
        else directD.push_back({f,0,x});
    }

    // ---------- static slot allocation ----------
    std::vector<int> lastUse(n,-1);
    for(int i=0;i<n;i++){
        if(d0[i]>=0) lastUse[d0[i]]=std::max(lastUse[d0[i]],i);
        if(d1[i]>=0) lastUse[d1[i]]=std::max(lastUse[d1[i]],i);
        if(d2[i]>=0) lastUse[d2[i]]=std::max(lastUse[d2[i]],i);
    }
    std::vector<int> slotPos(n,-1);
    std::vector<int> headEnd(n,-1), nextEv(n,-1), freeSlots;
    freeSlots.reserve(n);
    int nextSlot=0;
    for(int i=0;i<n;i++){
        if(i>0){ int s=headEnd[i-1]; while(s>=0){ freeSlots.push_back(s); s=nextEv[s]; } }
        int s;
        if(!freeSlots.empty()){ s=freeSlots.back(); freeSlots.pop_back(); }
        else s=nextSlot++;
        slotPos[i]=s;
        int e = outExt[i]? (n-1) : std::max(i,lastUse[i]);
        nextEv[s]=headEnd[e]; headEnd[e]=s;
    }
    int numSlots=nextSlot;

    // ---------- JIT code generation ----------
    Asm as;
    as.reserve((size_t)n*14 + 64);
    as.allones(15);
    // allocator state
    std::vector<int> regOfPos(n,-1);
    std::vector<uint8_t> memIn(n,0);
    int regHolds[13]; for(int r=0;r<13;r++) regHolds[r]=-1;
    std::vector<int> curUse(n,0);
    std::vector<int> remU(n);
    for(int i=0;i<n;i++) remU[i]=ccount[i];

    auto nextUseVal = [&](int p)->int {
        if(remU[p]<=0) return 1000000000;
        int idx = curUse[p];
        if(idx >= ccount[p]) return 1000000000;
        return cpos[cstart[p] + idx];
    };
    auto slotOff = [&](int p)->int32_t { return (int32_t)((size_t)(B + slotPos[p]) * 32); };
    auto getLoc = [&](int sid)->Loc {
        if(sid < B){
            if(sid >= off_ff) return {false,0,1,(int32_t)((sid - off_ff)*32)};
            return {false,0,0,(int32_t)(sid*32)};
        }
        int p = sid - B;
        if(regOfPos[p] >= 0) return {true, regOfPos[p],0,0};
        return {false,0,0,slotOff(p)};
    };
    // helper emit binary opcode into dst given two Locs (commutative)
    auto emitBin = [&](int opcode,int dst,const Loc&a,const Loc&b){
        if(a.isReg && b.isReg) as.opRR(opcode,dst,a.reg,b.reg);
        else if(a.isReg && !b.isReg) as.opRM(opcode,dst,a.reg,b.base,b.disp);
        else if(!a.isReg && b.isReg) as.opRM(opcode,dst,b.reg,a.base,a.disp);
        else { // both mem
            as.load(13,a.base,a.disp);
            as.opRM(opcode,dst,13,b.base,b.disp);
        }
    };

    for(int i=0;i<n;i++){
        uint8_t t=typ[i];
        Loc A = getLoc(s0[i]);
        Loc Bb; Loc S;
        if(t!=6) Bb = getLoc(s1[i]);
        if(t==7) S = getLoc(s2[i]);

        // choose dst register, with Belady-style bypass storing output directly
        int dst=-1;
        bool useTemp=false;
        for(int r=0;r<13;r++) if(regHolds[r]<0){ dst=r; break; }
        if(dst<0){
            int arr[3]={d0[i],d1[i],d2[i]};
            for(int z=0;z<3;z++){
                int p=arr[z]; if(p>=0 && remU[p]==1 && regOfPos[p]>=0){ dst=regOfPos[p]; break; }
            }
        }
        if(dst<0){
            int best=-1, bestNu=-1;
            for(int r=0;r<13;r++){
                int p=regHolds[r];
                if(p<0) continue;
                int nu=nextUseVal(p);
                if(nu>bestNu){ bestNu=nu; best=r; }
            }
            int onu = (ccount[i]>0)? cpos[cstart[i]] : 2000000000;
            if(ccount[i]==0 || onu >= bestNu){
                useTemp=true;
            } else {
                dst=best;
                int vp=regHolds[dst];
                if(vp>=0){
                    if(!memIn[vp]){ as.store(dst,0,slotOff(vp)); memIn[vp]=1; }
                    regOfPos[vp]=-1; regHolds[dst]=-1;
                }
            }
        }

        int resReg = dst;
        if(useTemp){
            if(t==0||t==1||t==2){
                int opc = (t==0)?0xDB:(t==1?0xEB:0xEF);
                emitBin(opc,13,A,Bb);
                resReg=13;
            } else if(t==6){
                if(A.isReg) as.opRR(0xEF,13,15,A.reg);
                else as.opRM(0xEF,13,15,A.base,A.disp);
                resReg=13;
            } else if(t==3||t==4||t==5){
                int opc = (t==3)?0xDB:(t==4?0xEB:0xEF);
                if(A.isReg && Bb.isReg) as.opRR(opc,14,A.reg,Bb.reg);
                else if(A.isReg) as.opRM(opc,14,A.reg,Bb.base,Bb.disp);
                else if(Bb.isReg) as.opRM(opc,14,Bb.reg,A.base,A.disp);
                else { as.load(13,A.base,A.disp); as.opRM(opc,14,13,Bb.base,Bb.disp); }
                as.opRR(0xEF,13,14,15);
                resReg=13;
            } else {
                Loc &s=A; Loc &a=Bb; Loc &b=S;
                if(a.isReg){
                    int ra=a.reg;
                    if(b.isReg) as.opRR(0xEF,14,ra,b.reg);
                    else as.opRM(0xEF,14,ra,b.base,b.disp);
                    if(s.isReg) as.opRR(0xDB,14,14,s.reg);
                    else as.opRM(0xDB,14,14,s.base,s.disp);
                    as.opRR(0xEF,14,14,ra);
                } else {
                    if(b.isReg) as.opRM(0xEF,14,b.reg,a.base,a.disp);
                    else { as.load(14,a.base,a.disp); as.opRM(0xEF,14,14,b.base,b.disp); }
                    if(s.isReg) as.opRR(0xDB,14,14,s.reg);
                    else as.opRM(0xDB,14,14,s.base,s.disp);
                    as.opRM(0xEF,14,14,a.base,a.disp);
                }
                resReg=14;
            }
        } else {
            if(t==0){ emitBin(0xDB,dst,A,Bb); }
            else if(t==1){ emitBin(0xEB,dst,A,Bb); }
            else if(t==2){ emitBin(0xEF,dst,A,Bb); }
            else if(t==3){
                if(A.isReg && Bb.isReg) as.opRR(0xDB,14,A.reg,Bb.reg);
                else if(A.isReg) as.opRM(0xDB,14,A.reg,Bb.base,Bb.disp);
                else if(Bb.isReg) as.opRM(0xDB,14,Bb.reg,A.base,A.disp);
                else { as.load(13,A.base,A.disp); as.opRM(0xDB,14,13,Bb.base,Bb.disp); }
                as.opRR(0xEF,dst,14,15);
            }
            else if(t==4){
                if(A.isReg && Bb.isReg) as.opRR(0xEB,14,A.reg,Bb.reg);
                else if(A.isReg) as.opRM(0xEB,14,A.reg,Bb.base,Bb.disp);
                else if(Bb.isReg) as.opRM(0xEB,14,Bb.reg,A.base,A.disp);
                else { as.load(13,A.base,A.disp); as.opRM(0xEB,14,13,Bb.base,Bb.disp); }
                as.opRR(0xEF,dst,14,15);
            }
            else if(t==5){
                if(A.isReg && Bb.isReg) as.opRR(0xEF,14,A.reg,Bb.reg);
                else if(A.isReg) as.opRM(0xEF,14,A.reg,Bb.base,Bb.disp);
                else if(Bb.isReg) as.opRM(0xEF,14,Bb.reg,A.base,A.disp);
                else { as.load(13,A.base,A.disp); as.opRM(0xEF,14,13,Bb.base,Bb.disp); }
                as.opRR(0xEF,dst,14,15);
            }
            else if(t==6){
                if(A.isReg) as.opRR(0xEF,dst,15,A.reg);
                else as.opRM(0xEF,dst,15,A.base,A.disp);
            }
            else {
                Loc &s=A; Loc &a=Bb; Loc &b=S;
                int ra;
                if(a.isReg) ra=a.reg;
                else { as.load(13,a.base,a.disp); ra=13; }
                if(b.isReg) as.opRR(0xEF,14,ra,b.reg);
                else as.opRM(0xEF,14,ra,b.base,b.disp);
                if(s.isReg) as.opRR(0xDB,14,14,s.reg);
                else as.opRM(0xDB,14,14,s.base,s.disp);
                as.opRR(0xEF,dst,ra,14);
            }
        }

        // update consumption of unique inputs
        int arr[3]={d0[i],d1[i],d2[i]};
        for(int z=0;z<3;z++){
            int p=arr[z]; if(p<0) continue;
            remU[p]--; curUse[p]++;
            if(remU[p]==0){
                int r=regOfPos[p];
                if(r>=0){ regHolds[r]=-1; regOfPos[p]=-1; }
            }
        }
        // external output store / keep in memory if needed later
        if(outExt[i] || (useTemp && ccount[i]>0)){
            as.store(resReg,0,slotOff(i));
            memIn[i]=1;
        }
        // FF next-state stores
        for(int f=headD[i]; f>=0; f=nextD[f]){
            as.store(resReg,2,(int32_t)((size_t)f*32));
        }
        if(!useTemp){
            if(remU[i]>0 && ccount[i]>0){
                regOfPos[i]=dst; regHolds[dst]=i;
            } else {
                regHolds[dst]=-1; regOfPos[i]=-1;
            }
        } else {
            regOfPos[i]=-1;
        }
    }
    as.finish();
    size_t codeSize = as.c.size();
    void* codeMem = mmap(nullptr, (codeSize+4095)&~4095ULL, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if(codeMem==MAP_FAILED) return {};
    memcpy(codeMem, as.c.data(), codeSize);
    if(mprotect(codeMem, (codeSize+4095)&~4095ULL, PROT_READ|PROT_EXEC)!=0) { munmap(codeMem,(codeSize+4095)&~4095ULL); return {}; }
    typedef void (*JitFn)(const void*, const void*, void*);
    JitFn jit = (JitFn)codeMem;

    // mix table
    std::vector<uint64_t> mixTab((size_t)T*O);
    for(int t=0;t<T;t++) for(int j=0;j<O;j++) mixTab[(size_t)t*O+j]=mix64((uint64_t)t*(uint64_t)O+(uint64_t)j);

    int totalWords=(M+63)/64;
    int numGroups=(totalWords+3)/4;
    int valsLen = B + numSlots;
    std::vector<uint64_t> H(M,0);

    int nth = std::min(8, numGroups);
    #pragma omp parallel num_threads(nth)
    {
        int tid=omp_get_thread_num(), nt=omp_get_num_threads();
        __m256i* vals=(__m256i*)aligned_alloc(32,(size_t)valsLen*32);
        __m256i* curFF=(__m256i*)aligned_alloc(32,(size_t)std::max(F,1)*32);
        __m256i* nextFF=(__m256i*)aligned_alloc(32,(size_t)std::max(F,1)*32);
        uint64_t states[256];
        uint64_t digest[256];

        for(int grp=tid; grp<numGroups; grp+=nt){
            int baseM=grp*256;
            int cntM=std::min(256,M-baseM); if(cntM<0) cntM=0;
            for(int r=0;r<256;r++){
                int m=baseM+r;
                states[r]=(m<M)? mix64(c.seed ^ (uint64_t)m):0;
                digest[r]=0;
            }
            for(int idx=0;idx<valsLen;idx++) vals[idx]=_mm256_setzero_si256();
            vals[1]=_mm256_set1_epi64x(-1);
            for(int f=0;f<std::max(F,1);f++) curFF[f]=_mm256_setzero_si256();

            for(int t=0;t<T;t++){
                // generate PI bits
                uint64_t rv[4][64];
                for(int w=0;w<4;w++){
                    int rbase=w*64;
                    for(int b=0;b<64;b++){
                        int r=rbase+b;
                        if(baseM+r<M) rv[w][b]=splitmix_next(states[r]);
                        else rv[w][b]=0;
                    }
                }
                for(int i=0;i<I;i++){
                    uint64_t w0=0,w1=0,w2=0,w3=0;
                    for(int b=0;b<64;b++){
                        if((rv[0][b]>>i)&1) w0|=1ULL<<b;
                        if((rv[1][b]>>i)&1) w1|=1ULL<<b;
                        if((rv[2][b]>>i)&1) w2|=1ULL<<b;
                        if((rv[3][b]>>i)&1) w3|=1ULL<<b;
                    }
                    vals[2+i]=_mm256_set_epi64x((long long)w3,(long long)w2,(long long)w1,(long long)w0);
                }
                // run JIT gates
                jit(vals, curFF, nextFF);
                // direct d entries
                for(auto &dd: directD){
                    if(dd.kind==0) nextFF[dd.f]=vals[dd.idx];
                    else nextFF[dd.f]=curFF[dd.idx];
                }
                // outputs digest using curFF (current state) and vals
                const uint64_t* mixrow=&mixTab[(size_t)t*O];
                for(int j=0;j<O;j++){
                    __m256i ov;
                    if(outKind[j]==2) ov=vals[B+slotPos[outSrcPos[j]]];
                    else if(outKind[j]==1) ov=curFF[outSrcPos[j]-off_ff];
                    else ov=vals[outSrcPos[j]];
                    uint64_t w[4];
                    _mm256_storeu_si256((__m256i*)w,ov);
                    uint64_t mj=mixrow[j];
                    for(int ww=0;ww<4;ww++){
                        uint64_t x=w[ww]; int rbase=ww*64;
                        while(x){ int b=__builtin_ctzll(x); digest[rbase+b]^=mj; x&=x-1; }
                    }
                }
                // swap FF state
                std::swap(curFF,nextFF);
            }
            for(int r=0;r<cntM;r++) H[baseM+r]=digest[r];
        }
        free(vals); free(curFF); free(nextFF);
    }
    munmap(codeMem,(codeSize+4095)&~4095ULL);
    return H;
}
