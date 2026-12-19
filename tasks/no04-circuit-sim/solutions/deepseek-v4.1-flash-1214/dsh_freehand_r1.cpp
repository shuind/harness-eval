#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <cstdlib>
#include <sys/mman.h>
#include <cstdio>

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
static inline uint64_t mix64(uint64_t x) { return splitmix64_next(&x); }
static inline uint64_t bitrev64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return __builtin_bswap64(x);
}
static void transpose64(uint64_t A[64]) {
    int j, k; uint64_t m, t;
    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j >>= 1, m ^= m << j)
        for (k = 0; k < 64; k = (k + j + 1) & ~j) {
            t = (A[k] ^ (A[k + j] >> j)) & m;
            A[k] ^= t; A[k + j] ^= (t << j);
        }
}

template<class Idx>
struct __attribute__((packed)) DescT { Idx a, b, c, o; uint8_t op; };

struct PreBase {
    int V = 0;
    int PIbase = 0, FFbase = 0, FFNbase = 0, OUTbase = 0, TRbase = 0, SPbase = 0;
    int ntrans = 0, nspill = 0;
    std::vector<int> outSlot;
    std::vector<int> actGate, actFF;
    std::vector<std::pair<int,int>> ffDirect;
    int G = 0;
};

static PreBase preprocessBase(const Circuit& c, std::vector<int>& gateStore, std::vector<int>& order,
                              std::vector<int>& posOut) {
    PreBase P;
    const int I = c.I, F = c.F, G = c.G, O = c.O;
    const int PI0 = 2, FF0 = 2 + I, G0 = 2 + I + F;
    P.PIbase = PI0; P.FFbase = FF0;
    P.FFNbase = FF0 + F;
    P.OUTbase = P.FFNbase + F;
    P.TRbase = P.OUTbase + O;
    auto nin = [&](int k) { return c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2); };
    order.clear(); order.reserve(G);
    std::vector<uint8_t> state(G, 0);
    std::vector<int> st; st.reserve(G);
    for (int s = 0; s < G; s++) {
        if (state[s]) continue;
        st.push_back(s); state[s] = 1;
        while (!st.empty()) {
            int k = st.back();
            int a[3] = {c.in0[k], c.in1[k], c.in2[k]};
            int n = nin(k);
            bool pushed = false;
            for (int j = 0; j < n; j++) {
                int x = a[j];
                if (x >= G0) {
                    int g = x - G0;
                    if (g >= 0 && g < G && state[g] == 0) { state[g] = 1; st.push_back(g); pushed = true; break; }
                }
            }
            if (!pushed) { state[k] = 2; order.push_back(k); st.pop_back(); }
        }
    }
    std::vector<int> pos(G);
    for (int i = 0; i < G; i++) pos[order[i]] = i;
    posOut = pos;
    std::vector<int> last(G);
    for (int i = 0; i < G; i++) last[order[i]] = i;
    for (int i = 0; i < G; i++) {
        int k = order[i];
        int a[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = nin(k);
        for (int j = 0; j < n; j++) {
            int x = a[j];
            if (x >= G0) { int g = x - G0; if (g >= 0 && g < G) last[g] = std::max(last[g], i); }
        }
    }
    for (int j = 0; j < O; j++) {
        int s = c.out[j];
        if (s >= G0) { int g = s - G0; if (g >= 0 && g < G) last[g] = G; }
    }
    P.ntrans = 0; P.nspill = 0; P.SPbase = P.TRbase; P.V = P.TRbase; P.G = G;
    gateStore.assign(G, 0);
    std::vector<std::pair<int,int>> acts;
    for (int f = 0; f < F; f++) {
        int s = c.d[f];
        if (s >= G0) acts.push_back({pos[s - G0], f});
        else P.ffDirect.push_back({f, s});
    }
    std::sort(acts.begin(), acts.end());
    P.actGate.resize(acts.size()); P.actFF.resize(acts.size());
    for (size_t i = 0; i < acts.size(); i++) { P.actGate[i] = acts[i].first; P.actFF[i] = acts[i].second; }
    return P;
}

template<class Idx>
static std::vector<uint64_t> runSim(const Circuit& c, const PreBase& P,
                                    std::vector<int>& gateStore,
                                    const std::vector<int>& order) {
    const int I = c.I, F = c.F, G = c.G, O = c.O, M = c.M, T = c.T;
    std::vector<uint64_t> result(M, 0);
    if (M == 0) return result;
    const int G0 = 2 + I + F;
    const int nact = (int)P.actGate.size();
    std::vector<uint32_t> ffStart(G + 1, 0);
    for (int q = 0; q < nact; q++) ffStart[P.actGate[q] + 1]++;
    for (int i = 0; i < G; i++) ffStart[i+1] += ffStart[i];
    std::vector<int> ffList(nact);
    for (int q = 0; q < nact; q++) ffList[q] = P.actFF[q];
    std::vector<int> lastPos(G), lastOfGate(G);
    {
        auto& last = lastOfGate;
        for (int i = 0; i < G; i++) last[order[i]] = i;
        auto nin2 = [&](int k){ return c.type[k]==6?1:(c.type[k]==7?3:2); };
        for (int i = 0; i < G; i++) {
            int k = order[i];
            int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
            int n = nin2(k);
            for (int j = 0; j < n; j++) { int x = ins[j]; if (x >= G0) last[x - G0] = std::max(last[x - G0], i); }
        }
        std::vector<char> isout(G, 0);
        for (int j = 0; j < O; j++) { int x = c.out[j]; if (x >= G0) isout[x - G0] = 1; }
        for (int i = 0; i < G; i++) { int k = order[i]; if (isout[k]) last[k] = G + 1; lastPos[i] = last[k]; }
    }
    const int TREGS = 14;
    const int TMP1 = 14, TMP2 = 14, ALLR = 15;
    const int INF_POS = G + 5;
    std::vector<int> allocReg(G, -1), evictPos(G, INF_POS);
    std::vector<char> storeFlag(G, 0), deadGate(G, 0), outSrcGate(G, 0);
    std::vector<int> isFFGate(G, 0);
    for (int i = 0; i < G; i++) if (ffStart[i] != ffStart[i+1]) isFFGate[order[i]] = 1;
    {
        std::vector<int> actGateOfReg(TREGS, -1);
        std::vector<int> freeRegs;
        for (int r = TREGS - 1; r >= 0; r--) freeRegs.push_back(r);
        auto nin2 = [&](int k){ return c.type[k]==6?1:(c.type[k]==7?3:2); };
        for (int i = 0; i < G; i++) {
            int k = order[i];
            int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
            int n = nin2(k);
            int gin[3]; int gn = 0;
            for (int j = 0; j < n; j++) { int x = ins[j]; if (x >= G0) { int g = x - G0; bool dup=false; for(int q=0;q<gn;q++) if(gin[q]==g) dup=true; if(!dup) gin[gn++]=g; } }
            bool hasFF = ffStart[i] != ffStart[i+1];
            bool isOut = lastPos[i] > G;
            outSrcGate[k] = isOut ? 1 : 0;
            bool dead = (lastPos[i] == i) && !hasFF && !isOut;
            deadGate[k] = dead ? 1 : 0;
            if (dead) continue;
            int life = lastPos[i] - i;
            bool wantReg = !isOut && life >= 1;
            int chosen = -1;
            if (wantReg) {
                if (!freeRegs.empty()) { chosen = freeRegs.back(); freeRegs.pop_back(); }
                else {
                    int best = -1, bestLast = -1;
                    for (int r = 0; r < TREGS; r++) {
                        int g = actGateOfReg[r];
                        if (g < 0) continue;
                        bool isInput = false;
                        for (int q = 0; q < gn; q++) if (gin[q] == g) isInput = true;
                        if (isInput) continue;
                        int L = lastOfGate[g];
                        if (L > bestLast) { bestLast = L; best = r; }
                    }
                    if (best >= 0 && bestLast > lastPos[i]) {
                        int eg = actGateOfReg[best];
                        evictPos[eg] = i;
                        storeFlag[eg] = 1;
                        chosen = best;
                    }
                }
            }
            if (chosen >= 0) {
                allocReg[k] = chosen;
                actGateOfReg[chosen] = k;
            } else {
                storeFlag[k] = 1;
            }
            // free input regs whose last use is i
            for (int q = 0; q < gn; q++) {
                int g = gin[q];
                if (allocReg[g] >= 0 && lastOfGate[g] == i && evictPos[g] == INF_POS) {
                    int r = allocReg[g];
                    if (actGateOfReg[r] == g) {
                        actGateOfReg[r] = -1;
                        freeRegs.push_back(r);
                    }
                }
            }
        }
    }
    // --- allocate value slots only for gates that need memory ---
    int V = P.TRbase;
    std::vector<uint16_t> outSlot(O);
    {
        int nslots = 0;
        std::vector<int> expHead(G + 2, -1), expNext(G, -1);
        for (int k = 0; k < G; k++) if (storeFlag[k]) { int p = std::min(lastOfGate[k], G); expNext[k] = expHead[p]; expHead[p] = k; }
        std::vector<int> slot(G, 0), freeStack;
        freeStack.reserve(1024);
        for (int i = 0; i < G; i++) {
            if (i > 0) for (int k = expHead[i-1]; k != -1; k = expNext[k]) freeStack.push_back(slot[k]);
            int k = order[i];
            if (!storeFlag[k]) continue;
            int sl;
            if (!freeStack.empty()) { sl = freeStack.back(); freeStack.pop_back(); }
            else sl = nslots++;
            slot[k] = sl;
        }
        for (int k = 0; k < G; k++) gateStore[k] = storeFlag[k] ? (P.TRbase + slot[k]) : P.TRbase;
        V = P.TRbase + nslots;
        for (int j = 0; j < O; j++) {
            int sx = c.out[j];
            outSlot[j] = (uint16_t)((sx >= G0) ? gateStore[sx - G0] : sx);
        }
    }
    struct Jit {
        uint8_t* p; uint8_t* base;
        void byte(uint8_t b){ *p++ = b; }
        void u32(uint32_t x){ std::memcpy(p,&x,4); p+=4; }
        void vex(uint8_t src1, int reg, int rm, uint8_t opc, uint8_t pp){
            bool need3 = (reg >= 8) || (rm >= 8) || (src1 >= 8);
            if (!need3) {
                byte(0xC5);
                byte((uint8_t)(0x80 | ((~src1 & 15) << 3) | 0x04 | pp));
                byte(opc);
            } else {
                byte(0xC4);
                byte((uint8_t)(((reg < 8 ? 1 : 0) << 7) | (1 << 6) | ((rm < 8 ? 1 : 0) << 5) | 0x01));
                byte((uint8_t)(((~src1 & 15) << 3) | 0x04 | pp));
                byte(opc);
            }
        }
        void load(int dst, uint32_t off){ vex(0, dst, 7, 0x6F, 1); byte((uint8_t)(0x80 | ((dst&7)<<3) | 7)); u32(off); }
        void store(uint32_t off, int src){ vex(0, src, 7, 0x7F, 1); byte((uint8_t)(0x80 | ((src&7)<<3) | 7)); u32(off); }
        void alu_mem(uint8_t opc, int dst, int src1, uint32_t off){ vex((uint8_t)src1, dst, 7, opc, 1); byte((uint8_t)(0x80 | ((dst&7)<<3) | 7)); u32(off); }
        void alu_rr(uint8_t opc, int dst, int src1, int src2){ vex((uint8_t)src1, dst, src2, opc, 1); byte((uint8_t)(0xC0 | ((dst&7)<<3) | (src2&7))); }
        void allones(int r){ vex((uint8_t)r, r, r, 0x76, 1); byte((uint8_t)(0xC0 | ((r&7)<<3) | (r&7))); }
        void ret(){ byte(0xC3); }
    };
    size_t codeCap = (size_t)G * 40 + 4096;
    uint8_t* code = (uint8_t*)mmap(nullptr, codeCap, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (code != MAP_FAILED) madvise(code, codeCap, MADV_HUGEPAGE);
    if (code == MAP_FAILED) { abort(); }
    Jit jt; jt.base = code; jt.p = code;
    jt.allones(ALLR);
    auto nin3 = [&](int k){ return c.type[k]==6?1:(c.type[k]==7?3:2); };
    long long nRegAlloc = 0;
    for (int i = 0; i < G; i++) {
        int k = order[i];
        if (deadGate[k]) continue;
        int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = nin3(k);
        uint32_t off[3]; int rg[3];
        for (int j = 0; j < n; j++) {
            int x = ins[j];
            if (x >= G0) { int g = x - G0; off[j] = (uint32_t)gateStore[g] * 32u;
                bool aktiv = (allocReg[g] >= 0) && (i < evictPos[g]);
                rg[j] = aktiv ? allocReg[g] : -1;
            } else { off[j] = (uint32_t)x * 32u; rg[j] = -1; }
        }
        int outReg = allocReg[k];
        int dest = (outReg >= 0) ? outReg : TMP2;
        if (outReg >= 0) nRegAlloc++;
        int op = c.type[k];
        if (op == 6) {
            if (rg[0] >= 0) jt.alu_rr(0xEF, dest, rg[0], ALLR);
            else jt.alu_mem(0xEF, dest, ALLR, off[0]);
        } else if (op == 7) {
            int rs = rg[0], rA = rg[1], rB = rg[2];
            if (outReg >= 0) {
                int sav;
                if (rA >= 0) sav = rA;
                else { jt.load(outReg, off[1]); sav = outReg; }
                if (rB >= 0) jt.alu_rr(0xEF, TMP1, sav, rB);
                else jt.alu_mem(0xEF, TMP1, sav, off[2]);
                if (rs >= 0) jt.alu_rr(0xDB, TMP1, rs, TMP1);
                else jt.alu_mem(0xDB, TMP1, TMP1, off[0]);
                jt.alu_rr(0xEF, dest, sav, TMP1);
            } else {
                if (rA >= 0) { if (rB >= 0) jt.alu_rr(0xEF, TMP1, rA, rB); else jt.alu_mem(0xEF, TMP1, rA, off[2]); }
                else if (rB >= 0) jt.alu_mem(0xEF, TMP1, rB, off[1]);
                else { jt.load(TMP1, off[1]); jt.alu_mem(0xEF, TMP1, TMP1, off[2]); }
                if (rs >= 0) jt.alu_rr(0xDB, TMP1, rs, TMP1);
                else jt.alu_mem(0xDB, TMP1, TMP1, off[0]);
                if (rA >= 0) jt.alu_rr(0xEF, dest, rA, TMP1);
                else jt.alu_mem(0xEF, dest, TMP1, off[1]);
            }
        } else {
            uint8_t opc; bool inv = false;
            switch (op) {
                case 0: opc=0xDB; break;
                case 1: opc=0xEB; break;
                case 2: opc=0xEF; break;
                case 3: opc=0xDB; inv=true; break;
                case 4: opc=0xEB; inv=true; break;
                default: opc=0xEF; inv=true; break;
            }
            if (rg[0] >= 0) {
                if (rg[1] >= 0) jt.alu_rr(opc, dest, rg[0], rg[1]);
                else jt.alu_mem(opc, dest, rg[0], off[1]);
            } else if (rg[1] >= 0) {
                jt.alu_mem(opc, dest, rg[1], off[0]);
            } else {
                jt.load(TMP1, off[0]);
                jt.alu_mem(opc, dest, TMP1, off[1]);
            }
            if (inv) jt.alu_rr(0xEF, dest, dest, ALLR);
        }
        if (storeFlag[k]) jt.store((uint32_t)gateStore[k] * 32u, dest);
        for (uint32_t q = ffStart[i]; q < ffStart[i+1]; q++)
            jt.store((uint32_t)(P.FFNbase + ffList[q]) * 32u, dest);
    }
    jt.ret();
    mprotect(code, codeCap, PROT_READ|PROT_EXEC);
    typedef void (*EvalFn)(void*);
    EvalFn evalFn = (EvalFn)code;

    const int ngroups = (M + 255) / 256;
    size_t codeBytes = (size_t)(jt.p - code);
    int wantThreads = (codeBytes > 10u * 1024u * 1024u) ? 8 : 4;
    int nt = std::min(ngroups, wantThreads);
    if (nt < 1) nt = 1;
    if (nt < 1) nt = 1;
    static __m256i MASK[8][3];
    static bool minit = false;
    if (!minit) {
        __m256i Z = _mm256_setzero_si256(), O = _mm256_set1_epi64x(-1);
        __m256i tab[8][3] = {
          {Z,O,Z}, {O,O,Z}, {O,Z,Z}, {Z,O,O}, {O,O,O}, {O,Z,O}, {O,Z,O}, {Z,Z,Z}
        };
        for (int i=0;i<8;i++) for(int j=0;j<3;j++) MASK[i][j]=tab[i][j];
        minit = true;
    }
    const uint16_t* outSlotP = outSlot.data();
    const int* actGate = P.actGate.data();
    const int* actFF = P.actFF.data();
    const int ffdn = (int)P.ffDirect.size();
    const auto* ffDirect = P.ffDirect.data();

    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        int nThreads = omp_get_num_threads();
        __m256i* vals = (__m256i*)_mm_malloc((size_t)V * 32 + 64, 32);
        uint64_t* H = (uint64_t*)_mm_malloc(256 * 8, 32);
        uint64_t states[256];
        const __m256i ALL = _mm256_set1_epi64x(-1);
        const __m256i ZERO = _mm256_setzero_si256();
        for (int g = tid; g < ngroups; g += nThreads) {
            int m0 = g * 256;
            int nvalid = std::min(256, M - m0);
            vals[0] = ZERO; vals[1] = ALL;
            for (int j = 0; j < I; j++) vals[P.PIbase + j] = ZERO;
            for (int f = 0; f < F; f++) vals[P.FFbase + f] = ZERO;
            for (int lm = 0; lm < 256; lm++) {
                states[lm] = mix64(c.seed ^ (uint64_t)(m0 + lm));
                H[lm] = 0;
            }
            for (int t = 0; t < T; t++) {
                uint64_t A[64] __attribute__((aligned(32)));
                int nin = std::min(I, 64);
                for (int w = 0; w < 4; w++) {
                    int base = w * 64;
                    for (int k = 0; k < 64; k++) A[k] = splitmix64_next(&states[base + k]);
                    transpose64(A);
                    for (int j = 0; j < nin; j++)
                        ((uint64_t*)&vals[P.PIbase + j])[w] = bitrev64(A[63 - j]);
                }
                for (int q = 0; q < ffdn; q++)
                    vals[P.FFNbase + ffDirect[q].first] = vals[ffDirect[q].second];
                evalFn((void*)vals);
                for (int j = 0; j < O; j++) {
                    uint64_t mixv = mix64((uint64_t)t * (uint64_t)O + (uint64_t)j);
                    const uint64_t* vw = (const uint64_t*)&vals[outSlotP[j]];
                    for (int w = 0; w < 4; w++) {
                        uint64_t bits = vw[w];
                        while (bits) {
                            int lm = w * 64 + __builtin_ctzll(bits);
                            H[lm] ^= mixv;
                            bits &= bits - 1;
                        }
                    }
                }
                if (F > 0) std::memcpy((void*)&vals[P.FFbase], (const void*)&vals[P.FFNbase], (size_t)F * 32);
            }
            for (int lm = 0; lm < nvalid; lm++) result[m0 + lm] = H[lm];
        }
        _mm_free(vals); _mm_free(H);
    }
    munmap(code, codeCap);
    return result;
}

std::vector<uint64_t> simulate(const Circuit& c) {
    if (c.M == 0) return std::vector<uint64_t>(0);
    std::vector<int> gateStore, order, pos;
    PreBase P = preprocessBase(c, gateStore, order, pos);
    if (P.V <= 65535 && c.G > 0) return runSim<uint16_t>(c, P, gateStore, order);
    return runSim<uint32_t>(c, P, gateStore, order);
}
