#pragma GCC optimize("O3")
#include <cstdint>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>
#include <cstring>
#include <cstdlib>
#include <queue>

struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};

static inline uint64_t splitmix_next(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t mix64(uint64_t x) {
    return splitmix_next(x);
}

using V = __m256i;
static inline V vload(const V* p) { return _mm256_load_si256((const __m256i*)p); }
static inline void vstore(V* p, V v) { _mm256_store_si256((__m256i*)p, v); }

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I=c.I, F=c.F, G=c.G, O=c.O, M=c.M, T=c.T;
    // signal ids: 0,1 const; 2..I+1 PI; I+2..I+F+1 FF; I+F+2.. gates
    const int base = I + 2 + F; // gate signal = base + k
    // Build topo order with DCE over needed gates
    std::vector<uint8_t> needed(G, 0);
    std::vector<int> stk;
    auto mark_sig = [&](int s) {
        if (s >= base) { int k=s-base; if (!needed[k]) { needed[k]=1; stk.push_back(k); } }
    };
    for (int f=0; f<F; f++) mark_sig(c.d[f]);
    for (int j=0; j<O; j++) mark_sig(c.out[j]);
    while (!stk.empty()) {
        int k = stk.back(); stk.pop_back();
        mark_sig(c.in0[k]);
        if (c.type[k] == 6) {
        } else {
            mark_sig(c.in1[k]);
            if (c.type[k] == 7) mark_sig(c.in2[k]);
        }
    }
    std::vector<int> indeg(G, 0);
    // count needed gate count, build CSR adjacency
    int NG = 0;
    for (int k=0;k<G;k++) if (needed[k]) NG++;
    std::vector<int> cnt(G+1, 0);
    for (int k=0;k<G;k++) if (needed[k]) {
        auto addin = [&](int s) { if (s>=base) { int j=s-base; if (needed[j]) { indeg[k]++; cnt[j+1]++; } } };
        addin(c.in0[k]);
        if (c.type[k] != 6) { addin(c.in1[k]); if (c.type[k]==7) addin(c.in2[k]); }
    }
    for (int k=0;k<G;k++) cnt[k+1] += cnt[k];
    std::vector<int> adj(cnt[G]);
    std::vector<int> cur(cnt.begin(), cnt.end()-1);
    for (int k=0;k<G;k++) if (needed[k]) {
        auto addin = [&](int s) { if (s>=base) { int j=s-base; if (needed[j]) adj[cur[j]++] = k; } };
        addin(c.in0[k]);
        if (c.type[k] != 6) { addin(c.in1[k]); if (c.type[k]==7) addin(c.in2[k]); }
    }
    std::vector<int> order; order.reserve(NG);
    {
        // DFS postorder from sinks, then remaining
        std::vector<uint8_t> vis(G, 0);
        std::vector<std::pair<int,int>> st;
        st.reserve(1024);
        auto visit = [&](int s) {
            if (!needed[s] || vis[s]) return;
            vis[s]=1;
            st.push_back({s,0});
            while (!st.empty()) {
                auto &top = st.back();
                int k = top.first;
                int &ci = top.second;
                int t = c.type[k];
                int arr[3] = {c.in0[k], (t==6)?-1:c.in1[k], (t==7)?c.in2[k]:-1};
                int lim = (t==6)?1:(t==7?3:2);
                bool pushed=false;
                while (ci < lim) {
                    int x = arr[ci++];
                    if (x >= base) {
                        int j = x-base;
                        if (j>=0 && j<G && needed[j] && !vis[j]) {
                            vis[j]=1; st.push_back({j,0}); pushed=true; break;
                        }
                    }
                }
                if (!pushed && ci >= lim) {
                    order.push_back(k);
                    st.pop_back();
                }
            }
        };
        for (int k=0;k<G;k++) if (needed[k] && cnt[k]==cnt[k+1]) visit(k);
        for (int k=0;k<G;k++) if (needed[k] && !vis[k]) visit(k);
    }
    // last use in terms of order position. end = NG means used by d/out (consumed at cycle end)
    int N = (int)order.size();
    std::vector<int> pos(N == 0 ? 0 : G, -1);
    for (int p=0;p<N;p++) pos[order[p]] = p;
    std::vector<int> last(N, -1); // indexed by order position
    for (int p=0;p<N;p++) {
        int k = order[p];
        auto use = [&](int s) { if (s>=base) { int j=s-base; if (needed[j]) { int q=pos[j]; if (p>last[q]) last[q]=p; } } };
        use(c.in0[k]);
        if (c.type[k] != 6) { use(c.in1[k]); if (c.type[k]==7) use(c.in2[k]); }
    }
    for (int f=0; f<F; f++) {
        int s=c.d[f];
        if (s>=base) { int j=s-base; if (needed[j]) { int q=pos[j]; if (NG>last[q]) last[q]=NG; } }
    }
    for (int j=0;j<O;j++) {
        int s=c.out[j];
        if (s>=base) { int k=s-base; if (needed[k]) { int q=pos[k]; if (NG>last[q]) last[q]=NG; } }
    }
    // slot allocation with hot ring + cold pool
    const int fixed = 2 + I + F;
    int R = 1024;
    if (N < R) { int rr=2; while(rr < N+1 && rr < R) rr<<=1; R=rr; }
    // round R power of two (already)
    const int RING = R;
    const int coldBase = fixed + RING;
    std::vector<int> gslot(N, -1);
    std::vector<int> freeSlots; freeSlots.reserve(4096);
    int nextSlot = coldBase;
    {
        auto cmp = [](const std::pair<int,int>&a, const std::pair<int,int>&b){ return a.first > b.first; };
        std::priority_queue<std::pair<int,int>, std::vector<std::pair<int,int>>, decltype(cmp)> pq(cmp);
        for (int p=0;p<N;p++) {
            while (!pq.empty() && pq.top().first < p) {
                freeSlots.push_back(pq.top().second); pq.pop();
            }
            int endp = last[p] >= p ? last[p] : p;
            if (endp - p < RING) {
                gslot[p] = fixed + (p & (RING - 1));
            } else {
                int slot;
                if (!freeSlots.empty()) { slot = freeSlots.back(); freeSlots.pop_back(); }
                else slot = nextSlot++;
                gslot[p] = slot;
                pq.push({endp, slot});
            }
        }
    }
    const int slots = nextSlot;
    // map any signal id to slot
    auto sigslot = [&](int s) -> int {
        if (s < 2+I+F) {
            // 0,1 const; 2.. PI; I+2.. FF -> same indices! because layout 0,1,2..I+1,I+2..
            return s;
        }
        int k = s - base;
        return gslot[pos[k]];
    };
    std::vector<int> gs0(N), gs1(N), gs2(N);
    std::vector<uint8_t> gt(N);
    std::vector<int> outslot(O), dslot(F);
    // For gate operands mapping, order p maps original k
    for (int p=0;p<N;p++) {
        int k = order[p];
        gt[p] = c.type[k];
        gs0[p] = sigslot(c.in0[k]);
        gs1[p] = (c.type[k]==6) ? 0 : sigslot(c.in1[k]);
        gs2[p] = (c.type[k]==7) ? sigslot(c.in2[k]) : 0;
    }
    for (int j=0;j<O;j++) outslot[j] = sigslot(c.out[j]);
    for (int f=0;f<F;f++) dslot[f] = sigslot(c.d[f]);
    // check ff-to-ff d
    bool ff_dep = false;
    for (int f=0;f<F;f++) { int s=c.d[f]; if (s>=2+I && s<2+I+F) ff_dep=true; }

    V TB[8][4];
    for(int t=0;t<8;t++) for(int q=0;q<4;q++) TB[t][q]=_mm256_setzero_si256();
    V ALL = _mm256_set1_epi64x(-1);
    // A,B,C,D per type: AND,OR,XOR,NAND,NOR,XNOR,NOT
    auto setm=[&](int t,int A,int B,int C,int D){ if(A)TB[t][0]=ALL; if(B)TB[t][1]=ALL; if(C)TB[t][2]=ALL; if(D)TB[t][3]=ALL; };
    setm(0, 0,0,1,0); // AND
    setm(1, 1,0,1,1); // OR
    setm(2, 1,0,0,1); // XOR
    setm(3, 0,1,1,0); // NAND
    setm(4, 1,1,1,1); // NOR
    setm(5, 1,1,0,1); // XNOR
    setm(6, 1,1,0,0); // NOT
    // Block-level cold prefetch buckets
    const int PBLK = 64, PLOG = 6, PDIST = 1;
    int nblk = (N + PBLK - 1) / PBLK;
    std::vector<std::vector<uint32_t>> pfb(nblk);
    for (int p=0;p<N;p++) {
        int trigblk = (p >> PLOG) - PDIST; if (trigblk < 0) trigblk = 0;
        int t = gt[p];
        int arr[3] = {gs0[p], gs1[p], gs2[p]};
        int lim = (t==6)?1:(t==7?3:2);
        for (int q=0;q<lim;q++) {
            int sl = arr[q];
            if (sl >= coldBase) pfb[trigblk].push_back((uint32_t)sl);
        }
        int sl = gslot[p];
        if (sl >= coldBase) pfb[trigblk].push_back((uint32_t)sl);
    }
    std::vector<uint64_t> H(M, 0);
    int W = (M + 63) / 64;
    int C = (W + 3) / 4; // chunks of 4 words (256 bits)
    int nthreads = std::min(8, std::max(1, C));
    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        // each thread handles chunks tid, tid+nt, ...
        // allocate per-thread signal array
        size_t sigBytes = (size_t)slots * sizeof(V);
        V* sig = (V*)aligned_alloc(32, (sigBytes + 31) & ~size_t(31));
        V* nextFF = ff_dep ? (V*)aligned_alloc(32, (size_t)F * sizeof(V)) : nullptr;
        uint64_t* hs = (uint64_t*)malloc((size_t)256 * sizeof(uint64_t));
        uint64_t sstate[256];
        for (int chunk = tid; chunk < C; chunk += nt) {
            int w0 = chunk * 4;
            int mbase = w0 * 64;
            int mcount = std::min(256, M - mbase);
            if (mcount <= 0) continue;
            // init consts
            V zero = _mm256_setzero_si256();
            V ones = _mm256_set1_epi64x(-1);
            vstore(&sig[0], zero);
            vstore(&sig[1], ones);
            // init PIs zero, FFs zero
            for (int i=0;i<I;i++) vstore(&sig[2+i], zero);
            for (int f=0;f<F;f++) vstore(&sig[2+I+f], zero);
            for (int m=0;m<mcount;m++) {
                uint64_t mm = (uint64_t)(mbase + m);
                uint64_t x = c.seed ^ mm;
                sstate[m] = mix64(x);
                hs[m] = 0;
            }
            for (int m=mcount;m<256;m++) sstate[m]=0;
            uint64_t mixvals[64];
            for (int t=0;t<T;t++) {
                // generate inputs: r[m] for each m
                uint64_t rbuf[256];
                for (int m=0;m<mcount;m++) rbuf[m] = splitmix_next(sstate[m]);
                for (int m=mcount;m<256;m++) rbuf[m]=0;
                // transpose blocks of 64
                for (int b=0;b<4;b++) {
                    uint64_t x[64];
                    for (int m=0;m<64;m++) x[m] = rbuf[b*64+m];
                    // transpose 64x64: y[i] bit m = bit i of x[m]
                    for (int sh=32, maskv=0x00000000FFFFFFFFULL; sh; sh>>=1) {
                        // iterative algorithm below tested separately; use simple direct for safety first? 
                        // placeholder direct loop done after
                        break;
                    }
                    // direct construction per PI word for correctness; optimize later
                    uint64_t y[64];
                    for (int i=0;i<64;i++) {
                        uint64_t w=0;
                        for (int m=0;m<64;m++) w |= ((x[m]>>i)&1ULL) << m;
                        y[i]=w;
                    }
                    // store y i into PI slot i's word b, only if i<I
                    int lim = std::min(I,64);
                    for (int i=0;i<lim;i++) {
                        ((uint64_t*)&sig[2+i])[b] = y[i];
                    }
                    for (int i=I;i<64;i++) ((uint64_t*)&sig[2+i])[b]=0;
                }
                // evaluate gates with block prefetch
                int p = 0;
                for (int blk=0; blk<nblk; blk++) {
                    for (uint32_t sl : pfb[blk]) _mm_prefetch((const char*)&sig[sl], _MM_HINT_T0);
                    int pend = (blk+1)*PBLK; if (pend > N) pend = N;
                    for (; p<pend; p++) {
                        if (gt[p] == 7) {
                            V x = vload(&sig[gs0[p]]);
                            V y = vload(&sig[gs1[p]]);
                            V z = vload(&sig[gs2[p]]);
                            V r = _mm256_xor_si256(y, _mm256_and_si256(x, _mm256_xor_si256(y,z)));
                            vstore(&sig[gslot[p]], r);
                        } else {
                            int t = gt[p];
                            V x = vload(&sig[gs0[p]]);
                            V y = vload(&sig[gs1[p]]);
                            V r = _mm256_xor_si256(_mm256_and_si256(x, TB[t][0]), TB[t][1]);
                            V g = _mm256_xor_si256(_mm256_and_si256(x, TB[t][2]), TB[t][3]);
                            r = _mm256_xor_si256(r, _mm256_and_si256(y, g));
                            vstore(&sig[gslot[p]], r);
                        }
                    }
                }
                // outputs
                for (int j=0;j<O;j++) {
                    uint64_t mv = mix64((uint64_t)t * (uint64_t)O + (uint64_t)j);
                    alignas(32) uint64_t w[4];
                    vstore((V*)w, vload(&sig[outslot[j]]));
                    for (int q=0;q<4;q++) {
                        uint64_t mask = w[q];
                        int qbase = q*64;
                        if (qbase >= mcount) continue;
                        if (qbase + 64 > mcount) mask &= ((1ULL << (mcount - qbase)) - 1);
                        while (mask) {
                            int bit = __builtin_ctzll(mask);
                            mask &= mask-1;
                            hs[qbase + bit] ^= mv;
                        }
                    }
                }
                // FF update
                if (!ff_dep) {
                    for (int f=0;f<F;f++) vstore(&sig[2+I+f], vload(&sig[dslot[f]]));
                } else {
                    for (int f=0;f<F;f++) vstore(&nextFF[f], vload(&sig[dslot[f]]));
                    for (int f=0;f<F;f++) vstore(&sig[2+I+f], vload(&nextFF[f]));
                }
            }
            for (int m=0;m<mcount;m++) H[mbase+m] = hs[m];
        }
        free(sig);
        if (nextFF) free(nextFF);
        free(hs);
    }
    return H;
}
