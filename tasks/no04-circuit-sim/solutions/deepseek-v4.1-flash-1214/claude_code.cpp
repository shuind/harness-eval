#include <cstdint>
#include <vector>
#include <thread>
#include <immintrin.h>
#include <cstring>
#include <algorithm>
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

static inline uint64_t splitmix64_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

using Y = __m256i;

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I=c.I,F=c.F,G=c.G,O=c.O,M=c.M,T=c.T;
    const int base = I + F + 2;

    // ---- Build unique gate-pred CSR and succ CSR ----
    vector<int> predOff(G+1,0);
    {
        vector<int> cnt(G,0);
        for(int k=0;k<G;k++){
            int arr[3]={c.in0[k],c.in1[k],c.in2[k]};
            int u[3]; int nu=0;
            for(int t=0;t<3;t++){ int x=arr[t]; if(x>=base){ int j=x-base; bool fnd=false; for(int z=0;z<nu;z++) if(u[z]==j) fnd=true; if(!fnd) u[nu++]=j; } }
            cnt[k]=nu;
        }
        for(int k=0;k<G;k++) predOff[k+1]=predOff[k]+cnt[k];
    }
    vector<int> predList(predOff[G]);
    {
        for(int k=0;k<G;k++){
            int arr[3]={c.in0[k],c.in1[k],c.in2[k]};
            int u[3]; int nu=0;
            for(int t=0;t<3;t++){ int x=arr[t]; if(x>=base){ int j=x-base; bool fnd=false; for(int z=0;z<nu;z++) if(u[z]==j) fnd=true; if(!fnd) u[nu++]=j; } }
            for(int z=0;z<nu;z++) predList[predOff[k]+z]=u[z];
        }
    }
    vector<int> succOff(G+1,0);
    {
        vector<int> sc(G,0);
        for(int z=0;z<predOff[G];z++) sc[predList[z]]++;
        for(int k=0;k<G;k++) succOff[k+1]=succOff[k]+sc[k];
    }
    vector<int> succList(succOff[G]);
    {
        vector<int> cur(succOff.begin(), succOff.end()-1);
        for(int k=0;k<G;k++) for(int p=predOff[k];p<predOff[k+1];p++) succList[cur[predList[p]]++]=k;
    }

    // ---- DFS postorder from sinks ----
    vector<char> isSink(G,0);
    for(int x: c.d) if(x>=base) isSink[x-base]=1;
    for(int x: c.out) if(x>=base) isSink[x-base]=1;
    vector<int> ord; ord.reserve(G);
    {
        vector<uint8_t> vis(G,0);
        vector<int> stNode, stIdx;
        auto doDfs=[&](int s){
            stNode.clear(); stIdx.clear();
            stNode.push_back(s); stIdx.push_back(0); vis[s]=1;
            while(!stNode.empty()){
                int u=stNode.back(); int &idx=stIdx.back();
                if(predOff[u]+idx < predOff[u+1]){
                    int j=predList[predOff[u]+idx]; idx++;
                    if(!vis[j]){ vis[j]=1; stNode.push_back(j); stIdx.push_back(0); }
                } else { ord.push_back(u); stNode.pop_back(); stIdx.pop_back(); }
            }
        };
        for(int k=0;k<G;k++) if(isSink[k] && !vis[k]) doDfs(k);
        for(int k=0;k<G;k++) if(!vis[k]) doDfs(k);
    }
    vector<int> pos(G);
    for(int i=0;i<G;i++) pos[ord[i]]=i;
    vector<int> last(G,-1);
    for(int j=0;j<G;j++) for(int s=succOff[j];s<succOff[j+1];s++){ int k=succList[s]; last[j]=max(last[j], pos[k]); }

    // ---- Slot allocation and op arrays ----
    vector<int> slot(G,-1);
    vector<int> freeStack; freeStack.reserve(G);
    int nextSlot=0;
    vector<int> raw0(G),raw1(G),raw2(G);
    vector<uint16_t> opI0(G),opI1(G),opI2(G),opOut(G);
    vector<uint8_t> opType(G);
    for(int i=0;i<G;i++){
        int k=ord[i];
        for(int p=predOff[k];p<predOff[k+1];p++){ int j=predList[p]; if(last[j]==i) freeStack.push_back(slot[j]); }
        int outSlot;
        if(freeStack.empty()) outSlot=nextSlot++;
        else { outSlot=freeStack.back(); freeStack.pop_back(); }
        slot[k]=outSlot;
        raw0[i]=c.in0[k]; raw1[i]=(c.type[k]==6?0:c.in1[k]); raw2[i]=c.in2[k];
        opOut[i]=outSlot;
        { int tt=c.type[k];
          if(tt==7) opType[i]=8;
          else {
            int u=(tt==0||tt==1||tt==3||tt==4);
            int v=(tt==1||tt==2||tt==4||tt==5||tt==6);
            int cc=(tt>=3);
            opType[i]=u|(v<<1)|(cc<<2);
          }
        }
        if(last[k]<0) freeStack.push_back(outSlot); // sink no gate consumers
    }
    int Sslot=nextSlot;
    int PIbase=Sslot;
    int FFcur=PIbase+I;
    int FFnext=FFcur+F;
    int C0=FFnext+F;
    int C1=C0+1;
    int totalVals=C1+1;
    auto encodeSig=[&](int x)->int {
        if(x<=0) return C0;
        if(x==1) return C1;
        if(x<2+I) return PIbase+(x-2);
        if(x<base) return FFcur+(x-2-I);
        return slot[x-base];
    };
    for(int i=0;i<G;i++){ opI0[i]=(uint16_t)encodeSig(raw0[i]); opI1[i]=(uint16_t)encodeSig(raw1[i]); opI2[i]=(uint16_t)encodeSig(raw2[i]); }

    vector<int> gateStep(G,-1);
    for(int i=0;i<G;i++) gateStep[ord[i]]=i;
    vector<int> nonGateFF, nonGateOut;
    vector<pair<int,int>> ffPairs, outPairs;
    for(int f=0;f<F;f++){ int x=c.d[f]; if(x>=base) ffPairs.push_back({gateStep[x-base], f}); else nonGateFF.push_back(f); }
    for(int j=0;j<O;j++){ int x=c.out[j]; if(x>=base) outPairs.push_back({gateStep[x-base], j}); else nonGateOut.push_back(j); }
    sort(ffPairs.begin(), ffPairs.end()); sort(outPairs.begin(), outPairs.end());
    vector<int> ffStepArr(ffPairs.size()), ffWhoArr(ffPairs.size());
    for(size_t z=0;z<ffPairs.size();z++){ ffStepArr[z]=ffPairs[z].first; ffWhoArr[z]=ffPairs[z].second; }
    vector<int> outStepArr(outPairs.size()), outWhoArr(outPairs.size());
    for(size_t z=0;z<outPairs.size();z++){ outStepArr[z]=outPairs[z].first; outWhoArr[z]=outPairs[z].second; }
    vector<int> ngOutIdx(nonGateOut.size());
    for(size_t z=0;z<nonGateOut.size();z++) ngOutIdx[z]=encodeSig(c.out[nonGateOut[z]]);
    vector<int> ngFFIdx(nonGateFF.size()), ngFFsrc(nonGateFF.size());
    for(size_t z=0;z<nonGateFF.size();z++){ ngFFIdx[z]=nonGateFF[z]; ngFFsrc[z]=encodeSig(c.d[nonGateFF[z]]); }

    // merged event list sorted by step: type 0=ff write, 1=out write
    vector<int> evStepArr, evTypeArr, evWhoArr;
    {
      size_t a=0,b=0;
      while(a<ffPairs.size() || b<outPairs.size()){
        int sa = (a<ffPairs.size())?ffPairs[a].first:INT32_MAX;
        int sb = (b<outPairs.size())?outPairs[b].first:INT32_MAX;
        int st=min(sa,sb);
        // emit all ff at st, then all out at st (keep stepping)
        while(a<ffPairs.size() && ffPairs[a].first==st){ evStepArr.push_back(st); evTypeArr.push_back(0); evWhoArr.push_back(ffPairs[a].second); a++; }
        while(b<outPairs.size() && outPairs[b].first==st){ evStepArr.push_back(st); evTypeArr.push_back(1); evWhoArr.push_back(outPairs[b].second); b++; }
      }
    }
    // precompute digest constants for (t,j)
    vector<uint64_t> digestC((size_t)T*O);
    for(int t=0;t<T;t++) for(int j=0;j<O;j++){ uint64_t x=(uint64_t)t*(uint64_t)O + (uint64_t)j; digestC[(size_t)t*O+j]=splitmix64_next(&x); }

    int nblocks=(M+255)/256;
    int nthreads=min(16,max(1,nblocks));
    vector<uint64_t> H(M,0);

    opI0.resize(G+64); opI1.resize(G+64); opI2.resize(G+64); opOut.resize(G+64); opType.resize(G+64);
    const uint16_t* __restrict pI0 = opI0.data();
    const uint16_t* __restrict pI1 = opI1.data();
    const uint16_t* __restrict pI2 = opI2.data();
    const uint16_t* __restrict pOut = opOut.data();
    const uint8_t* __restrict pType = opType.data();
    const int* __restrict pFfStep = ffStepArr.data();
    const int* __restrict pFfWho = ffWhoArr.data();
    const int* __restrict pOutStep = outStepArr.data();
    const int* __restrict pOutWho = outWhoArr.data();
    const int ffN=(int)ffStepArr.size(), outN=(int)outStepArr.size();
    auto worker=[&](int tid){
        const uint16_t* __restrict I0=pI0; const uint16_t* __restrict I1=pI1; const uint16_t* __restrict I2=pI2; const uint16_t* __restrict OO=pOut; const uint8_t* __restrict TT=pType;
        const int* __restrict ES=evStepArr.data(); const int* __restrict ET=evTypeArr.data(); const int* __restrict EW=evWhoArr.data();
        const int EVN=(int)evStepArr.size();
        for(int blk=tid; blk<nblocks; blk+=nthreads){
            int mBase=blk*256;
            size_t bytes=(size_t)totalVals*sizeof(Y)+64;
            void* rawp=nullptr;
            if(posix_memalign(&rawp,64,bytes)!=0) abort();
            Y* vals=(Y*)rawp;
            memset(vals,0,bytes);
            vals[C1]=_mm256_set1_epi64x(-1);
            uint64_t st[256];
            for(int k=0;k<256;k++){ uint64_t x=c.seed ^ (uint64_t)(mBase+k); st[k]=splitmix64_next(&x); }
            Y Hb[64];
            for(int q=0;q<64;q++) Hb[q]=_mm256_setzero_si256();
            vector<Y> outVec(O);
            uint64_t rv[256];
            uint64_t* piv=(uint64_t*)(vals+PIbase);
            const Y all1=_mm256_set1_epi64x(-1);
            for(int t=0;t<T;t++){
                for(int k=0;k<256;k++) rv[k]=splitmix64_next(&st[k]);
                for(int i=0;i<I*4;i++) piv[i]=0;
                for(int g=0;g<4;g++){
                    for(int b=0;b<64;b++){
                        uint64_t r=rv[g*64+b];
                        uint64_t bit=1ULL<<b;
                        while(r){ int i=__builtin_ctzll(r); if(i<I) piv[i*4+g]|=bit; r&=r-1; }
                    }
                }
                Y* __restrict vv = vals;
                int ei=0, pos2=0;
                while(pos2<G){
                    int end = (ei<EVN)? ES[ei] : G-1;
                    Y last = _mm256_setzero_si256();
                    for(int i=pos2;i<=end;i++){
                        _mm_prefetch((const char*)(vv+I0[i+48]), _MM_HINT_T0);
                        _mm_prefetch((const char*)(vv+I1[i+48]), _MM_HINT_T0);
                        uint8_t tp=TT[i];
                        Y a=vv[I0[i]];
                        Y b=vv[I1[i]];
                        Y r;
                        if(tp==8){
                            Y q=vv[I2[i]];
                            r=_mm256_xor_si256(b,_mm256_and_si256(_mm256_xor_si256(b,q),a));
                        } else {
                            Y p=_mm256_and_si256(a,b);
                            Y q=_mm256_xor_si256(a,b);
                            Y mu=_mm256_set1_epi64x(-(long long)(tp&1));
                            Y mv=_mm256_set1_epi64x(-(long long)((tp>>1)&1));
                            Y mc=_mm256_set1_epi64x(-(long long)((tp>>2)&1));
                            r=_mm256_xor_si256(_mm256_and_si256(mu,p),_mm256_and_si256(mv,q));
                            r=_mm256_xor_si256(r,mc);
                        }
                        vv[OO[i]]=r;
                        last=r;
                    }
                    while(ei<EVN && ES[ei]==end){
                        if(ET[ei]==0) vv[FFnext+EW[ei]]=last; else outVec[EW[ei]]=last;
                        ei++;
                    }
                    pos2=end+1;
                }
                for(size_t z=0;z<ngFFIdx.size();z++) vals[FFnext+ngFFIdx[z]]=vals[ngFFsrc[z]];
                for(size_t z=0;z<ngOutIdx.size();z++) outVec[nonGateOut[z]]=vals[ngOutIdx[z]];
                for(int j=0;j<O;j++){
                    uint64_t cv=digestC[(size_t)t*O+j];
                    Y v=outVec[j];
                    while(cv){ int b=__builtin_ctzll(cv); Hb[b]=_mm256_xor_si256(Hb[b],v); cv&=cv-1; }
                }
                for(int f=0;f<F;f++) vals[FFcur+f]=vals[FFnext+f];
            }
            for(int g=0;g<4;g++){
                uint64_t hv[64];
                for(int b=0;b<64;b++){ int m=mBase+g*64+b; if(m>=M) continue; uint64_t res=0;
                    for(int q=0;q<64;q++){ uint64_t w=((uint64_t*)&Hb[q])[g]; res |= ((w>>b)&1ULL)<<q; }
                    H[m]=res; }
            }
            free(rawp);
        }
    };
    if(nthreads==1) worker(0);
    else { vector<thread> ths; for(int t=0;t<nthreads;t++) ths.emplace_back(worker,t); for(auto&th:ths) th.join(); }
    return H;
}
