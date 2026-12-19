#include <cstdint>
#include <vector>
#include <cstring>
#include <algorithm>
#include <climits>
#include <sys/mman.h>
#include <immintrin.h>
#include <omp.h>

struct Circuit {
    int I, F, G, O, M, T;
    uint64_t seed;
    std::vector<int> d;
    std::vector<uint8_t> type;
    std::vector<int> in0, in1, in2;
    std::vector<int> out;
};

static inline uint64_t splitmix_next(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t mix64(uint64_t x) { return splitmix_next(x); }

static inline void transpose64(uint64_t A[64]) {
    int j, k;
    uint64_t m, t;
    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (k = 0; k < 64; k = (k + j + 1) & ~j) {
            t = (A[k] ^ (A[k + j] >> j)) & m;
            A[k] ^= t;
            A[k + j] ^= (t << j);
        }
    }
}

struct Emitter {
    uint8_t* p;
    inline void vex3(int map, int pp, int Wp, int opcode, int reg, int vvvv, int rm, bool mem, int32_t disp, int imm = -1) {
        int R = (reg >> 3) & 1;
        int B = mem ? 0 : ((rm >> 3) & 1);
        if (map == 1 && B == 0) {
            *p++ = 0xC5;
            *p++ = (uint8_t)(((R ^ 1) << 7) | (((~vvvv) & 15) << 3) | (1 << 2) | (pp & 3));
        } else {
            *p++ = 0xC4;
            *p++ = (uint8_t)(((R ^ 1) << 7) | (1 << 6) | ((B ^ 1) << 5) | (map & 31));
            *p++ = (uint8_t)(((Wp & 1) << 7) | (((~vvvv) & 15) << 3) | (1 << 2) | (pp & 3));
        }
        *p++ = (uint8_t)opcode;
        if (mem) {
            *p++ = (uint8_t)(0x80 | ((reg & 7) << 3) | 5);
            std::memcpy(p, &disp, 4);
            p += 4;
        } else {
            *p++ = (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7));
        }
        if (imm >= 0) *p++ = (uint8_t)imm;
    }
    inline void movdqu_load(int dst, int32_t disp) { vex3(1, 2, 0, 0x6F, dst, 0, 0, true, disp); }
    inline void movdqu_store(int32_t disp, int src) { vex3(1, 2, 0, 0x7F, src, 0, 0, true, disp); }
};

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I = c.I, F = c.F, G = c.G, O = c.O, M = c.M, T = c.T;
    const int base = 2 + I + F;

    // ---- 1. DFS topological order over cone of (out, d) ----
    std::vector<int> order;
    order.reserve(G);
    std::vector<int> posOf(G, -1);
    std::vector<uint8_t> vis(G, 0);
    std::vector<int> stNode, stIt;
    stNode.reserve(4096); stIt.reserve(4096);

    auto dfsFrom = [&](int start) {
        if (vis[start]) return;
        vis[start] = 1;
        stNode.push_back(start); stIt.push_back(0);
        while (!stNode.empty()) {
            int k = stNode.back();
            int& j = stIt.back();
            int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
            bool pushed = false;
            while (j < 3) {
                int x = ids[j++];
                if (x >= base) {
                    int u = x - base;
                    if (!vis[u]) { vis[u] = 1; stNode.push_back(u); stIt.push_back(0); pushed = true; break; }
                }
            }
            if (!pushed) {
                posOf[k] = (int)order.size();
                order.push_back(k);
                stNode.pop_back(); stIt.pop_back();
            }
        }
    };
    for (int x : c.out) if (x >= base) dfsFrom(x - base);
    for (int x : c.d) if (x >= base) dfsFrom(x - base);
    const int N = (int)order.size();

    // ---- 2. use lists (CSR, dedup per gate) ----
    std::vector<int> useCnt(N, 0);
    auto nopsOf = [&](int k) { return c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2); };
    for (int i = 0; i < N; i++) {
        int k = order[i];
        int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int nops = nopsOf(k);
        for (int j = 0; j < nops; j++) {
            int x = ids[j];
            if (x >= base) {
                int u = posOf[x - base];
                bool dup = false;
                for (int jj = 0; jj < j; jj++) if (ids[jj] == x) dup = true;
                if (!dup) useCnt[u]++;
            }
        }
    }
    std::vector<int> useOff(N + 1, 0);
    for (int i = 0; i < N; i++) useOff[i + 1] = useOff[i] + useCnt[i];
    std::vector<int> useList(useOff[N]);
    {
        std::vector<int> cur = useOff;
        for (int i = 0; i < N; i++) {
            int k = order[i];
            int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
            int nops = nopsOf(k);
            for (int j = 0; j < nops; j++) {
                int x = ids[j];
                if (x >= base) {
                    int u = posOf[x - base];
                    bool dup = false;
                    for (int jj = 0; jj < j; jj++) if (ids[jj] == x) dup = true;
                    if (!dup) useList[cur[u]++] = i;
                }
            }
        }
    }

    // ---- sink lists ----
    const int offFF = 2 + I;
    const int offFFnext = offFF + F;
    const int offOut = offFFnext + F;
    const int offTemp = offOut + O;
    std::vector<int> sinkHead(N, -1), sinkNext, sinkDisp;
    sinkNext.reserve(F + O); sinkDisp.reserve(F + O);
    auto addSink = [&](int pos, int32_t disp) {
        sinkNext.push_back(sinkHead[pos]);
        sinkDisp.push_back(disp);
        sinkHead[pos] = (int)sinkDisp.size() - 1;
    };
    for (int f = 0; f < F; f++) { int x = c.d[f]; if (x >= base) addSink(posOf[x - base], (offFFnext + f) * 32); }
    for (int j = 0; j < O; j++) { int x = c.out[j]; if (x >= base) addSink(posOf[x - base], (offOut + j) * 32); }

    // ---- 3. register allocation planning (Belady) ----
    const int NREG = 12;    // value registers ymm0..ymm11
    const int S1 = 12;      // scratch 1
    const int S2 = 13;      // scratch 2
    const int MUXTMP = 14;  // mux temp
    std::vector<int8_t> dstReg(N, -1);
    std::vector<int8_t> opReg(N * 3, -1);
    std::vector<int32_t> evictVal(N, -1);
    std::vector<uint8_t> keep(N, 0);
    std::vector<uint8_t> needDefStore(N, 0);
    std::vector<int32_t> storePos(N, -1);
    std::vector<int32_t> lastUse(N, -1);
    std::vector<int> regVal(NREG, -1), regNext(NREG, INT_MAX);
    std::vector<int> useIdx(N);
    for (int i = 0; i < N; i++) useIdx[i] = useOff[i];
    std::vector<uint8_t> dirty(N, 0);
    for (int i = 0; i < N; i++) if (useOff[i] < useOff[i + 1]) lastUse[i] = useList[useOff[i + 1] - 1];
    auto nextUseOf = [&](int v) -> int {
        return (useIdx[v] < useOff[v + 1]) ? useList[useIdx[v]] : INT_MAX;
    };

    for (int i = 0; i < N; i++) {
        int k = order[i];
        int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int nops = nopsOf(k);
        uint32_t operRegMask = 0;
        int seenVal[3], seenReg[3], nseen = 0;
        for (int j = 0; j < nops; j++) {
            int x = ids[j];
            if (x < base) { opReg[i * 3 + j] = -1; continue; }
            int u = posOf[x - base];
            bool already = false;
            for (int t = 0; t < nseen; t++) if (seenVal[t] == u) {
                opReg[i * 3 + j] = (int8_t)seenReg[t];
                already = true;
            }
            if (already) continue;
            int r = -1;
            for (int rr = 0; rr < NREG; rr++) if (regVal[rr] == u) { r = rr; break; }
            opReg[i * 3 + j] = (int8_t)r; // -1 if in memory
            if (r >= 0) {
                operRegMask |= (1u << r);
                if (useIdx[u] < useOff[u + 1] && useList[useIdx[u]] == i) useIdx[u]++;
                int nx = nextUseOf(u);
                regNext[r] = nx;
                if (nx == INT_MAX) { regVal[r] = -1; regNext[r] = INT_MAX; dirty[u] = 0; }
            } else {
                if (useIdx[u] < useOff[u + 1] && useList[useIdx[u]] == i) useIdx[u]++;
            }
            seenVal[nseen] = u; seenReg[nseen] = r; nseen++;
        }
        bool hasUse = (useIdx[i] < useOff[i + 1]);
        int myNext = hasUse ? nextUseOf(i) : INT_MAX;
        // find a free register
        int r = -1;
        for (int rr = 0; rr < NREG; rr++) if (regVal[rr] < 0) { r = rr; break; }
        if (hasUse) {
            if (r < 0) {
                int best = -1, bestNext = -1;
                for (int rr = 0; rr < NREG; rr++) {
                    if (operRegMask & (1u << rr)) continue;
                    if (regNext[rr] > bestNext) { bestNext = regNext[rr]; best = rr; }
                }
                if (best >= 0 && bestNext > myNext) {
                    r = best;
                    int v = regVal[r];
                    if (dirty[v]) { storePos[v] = i; evictVal[i] = v; }
                    regVal[r] = -1; regNext[r] = INT_MAX; dirty[v] = 0;
                }
            }
            if (r >= 0) {
                dstReg[i] = (int8_t)r; keep[i] = 1;
                regVal[r] = i; regNext[r] = myNext; dirty[i] = 1;
            } else {
                dstReg[i] = (int8_t)S1; keep[i] = 0;
                needDefStore[i] = 1; storePos[i] = i;
            }
        } else {
            dstReg[i] = (int8_t)S1; keep[i] = 0;
        }
    }

    // temp slot allocation: slots for values stored and used later from memory
    std::vector<int32_t> slotOf(N, -1);
    int nTempSlots = 0;
    {
        std::vector<int> head(N + 1, -1), nxt(N, -1), freeSlots;
        std::vector<int> cnt2(N + 1, 0);
        for (int v = 0; v < N; v++) if (storePos[v] >= 0 && lastUse[v] > storePos[v]) cnt2[storePos[v]]++;
        std::vector<int> off2(N + 1, 0);
        for (int i = 0; i < N; i++) off2[i + 1] = off2[i] + cnt2[i];
        std::vector<int> lst(off2[N]);
        {
            std::vector<int> cur = off2;
            for (int v = 0; v < N; v++) if (storePos[v] >= 0 && lastUse[v] > storePos[v]) lst[cur[storePos[v]]++] = v;
        }
        for (int i = 0; i < N; i++) {
            for (int u = head[i]; u != -1; u = nxt[u]) freeSlots.push_back(slotOf[u]);
            for (int e = off2[i]; e < off2[i + 1]; e++) {
                int v = lst[e];
                int s;
                if (!freeSlots.empty()) { s = freeSlots.back(); freeSlots.pop_back(); }
                else s = nTempSlots++;
                slotOf[v] = s;
                nxt[v] = head[lastUse[v] + 1];
                head[lastUse[v] + 1] = v;
            }
        }
    }
    const int nSlots = offTemp + nTempSlots;

    // ---- 3.5 polarity-aware op selection ----
    // pol[i]: stored value = actual value ^ pol[i]
    // opkind: 0 AND, 1 OR, 2 XOR, 3 ANDN_AB (~a&b), 4 ANDN_BA (~b&a), 5 INVERT,
    //         6 MUX_AND, 7 MUX_ANDN_SD, 8 MUX_ANDN_DS, 9 MUX_OR
    std::vector<int8_t> pol(N, 0), opkind(N, 0);
    {
        auto inPol = [&](int x) -> int {
            if (x >= base) { int u = posOf[x - base]; if (u >= 0) return pol[u]; }
            return 0;
        };
        for (int i = 0; i < N; i++) {
            int k = order[i];
            int t = c.type[k];
            if (t == 6) { opkind[i] = 5; pol[i] = (int8_t)inPol(c.in0[k]); continue; }
            if (t == 7) {
                int ps = inPol(c.in0[k]), pa = inPol(c.in1[k]), pb = inPol(c.in2[k]);
                int cc = pa ^ pb;
                if (ps == 0 && cc == 0) { opkind[i] = 6; pol[i] = pa; }
                else if (ps == 1 && cc == 0) { opkind[i] = 7; pol[i] = pa; }
                else if (ps == 0 && cc == 1) { opkind[i] = 8; pol[i] = pa; }
                else { opkind[i] = 9; pol[i] = pa ^ 1; }
                continue;
            }
            int pa = inPol(c.in0[k]), pb = inPol(c.in1[k]);
            int baseop = (t == 0 || t == 3) ? 0 : (t == 1 || t == 4) ? 1 : 2;
            int neg = (t == 3 || t == 4 || t == 5) ? 1 : 0;
            int op, pk;
            if (pa == 0 && pb == 0) { op = baseop; pk = neg; }
            else if (pa == 1 && pb == 1) {
                if (baseop == 0) { op = 1; pk = neg ? 0 : 1; }
                else if (baseop == 1) { op = 0; pk = neg ? 0 : 1; }
                else { op = 2; pk = neg ? 1 : 0; }
            } else if (pa == 1 && pb == 0) {
                if (baseop == 0) { op = 3; pk = 0; }
                else if (baseop == 1) { op = 4; pk = 1; }
                else { op = 2; pk = 1; }
                if (neg && baseop == 0) { op = 3; pk = 1; }
                if (neg && baseop == 1) { op = 4; pk = 0; }
                if (neg && baseop == 2) { op = 2; pk = 0; }
            } else { // pa == 0, pb == 1
                if (baseop == 0) { op = 4; pk = 0; }
                else if (baseop == 1) { op = 3; pk = 1; }
                else { op = 2; pk = 1; }
                if (neg && baseop == 0) { op = 4; pk = 1; }
                if (neg && baseop == 1) { op = 3; pk = 0; }
                if (neg && baseop == 2) { op = 2; pk = 0; }
            }
            opkind[i] = (int8_t)op; pol[i] = (int8_t)pk;
        }
    }

    // ---- 4. JIT codegen ----
    size_t codeCap = (size_t)N * 64 + 8192;
    uint8_t* code = (uint8_t*)mmap(nullptr, codeCap, PROT_READ | PROT_WRITE | PROT_EXEC,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (code == MAP_FAILED) return {};
    Emitter E; E.p = code;
    *E.p++ = 0x55;
    *E.p++ = 0x48; *E.p++ = 0x89; *E.p++ = 0xFD; // mov rbp, rdi
    E.movdqu_load(15, 32);

    for (int i = 0; i < N; i++) {
        int k = order[i];
        int t = c.type[k];
        int dst = dstReg[i];
        int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
        // eviction store (from dst register, before it is overwritten)
        if (evictVal[i] >= 0) {
            int v = evictVal[i];
            E.movdqu_store((offTemp + slotOf[v]) * 32, dst);
        }
        // operand locations
        bool isreg[3] = {false, false, false};
        int rreg[3] = {-1, -1, -1};
        int32_t mdisp[3] = {0, 0, 0};
        for (int j = 0; j < 3; j++) {
            int x = ids[j];
            if (x < 0) continue;
            if (x >= base) {
                int u = posOf[x - base];
                int8_t r = opReg[i * 3 + j];
                if (r >= 0) { isreg[j] = true; rreg[j] = r; }
                else mdisp[j] = (offTemp + slotOf[u]) * 32;
            } else {
                mdisp[j] = x * 32;
            }
        }
        int ok = opkind[i];
        if (ok == 5) { // INVERT (NOT)
            if (isreg[0]) E.vex3(1, 1, 0, 0xEF, dst, rreg[0], 15, false, 0);
            else E.vex3(1, 1, 0, 0xEF, dst, 15, 0, true, mdisp[0]);
        } else if (ok >= 6) { // MUX variants: D = A ^ B; U = combine(S, D); dst = A ^ U
            const int tmp = MUXTMP;
            int areg;
            if (isreg[1]) areg = rreg[1];
            else { E.movdqu_load(S1, mdisp[1]); areg = S1; }
            if (isreg[2]) E.vex3(1, 1, 0, 0xEF, tmp, areg, rreg[2], false, 0);
            else          E.vex3(1, 1, 0, 0xEF, tmp, areg, 0, true, mdisp[2]);
            if (ok == 6) {          // T = S & D
                if (isreg[0]) E.vex3(1, 1, 0, 0xDB, tmp, tmp, rreg[0], false, 0);
                else          E.vex3(1, 1, 0, 0xDB, tmp, tmp, 0, true, mdisp[0]);
            } else if (ok == 7) {   // T = ~S & D  (vpandn S, D)
                if (isreg[0]) E.vex3(1, 1, 0, 0xDF, tmp, rreg[0], tmp, false, 0);
                else {
                    E.movdqu_load(S2, mdisp[0]);
                    E.vex3(1, 1, 0, 0xDF, tmp, S2, tmp, false, 0);
                }
            } else if (ok == 8) {   // T = ~D & S  (vpandn D, S)
                if (isreg[0]) E.vex3(1, 1, 0, 0xDF, tmp, tmp, rreg[0], false, 0);
                else          E.vex3(1, 1, 0, 0xDF, tmp, tmp, 0, true, mdisp[0]);
            } else {                // U = S | D
                if (isreg[0]) E.vex3(1, 1, 0, 0xEB, tmp, tmp, rreg[0], false, 0);
                else          E.vex3(1, 1, 0, 0xEB, tmp, tmp, 0, true, mdisp[0]);
            }
            E.vex3(1, 1, 0, 0xEF, dst, areg, tmp, false, 0);
        } else if (ok >= 3 && ok <= 4) { // ANDN variants
            int ia = (ok == 3) ? 0 : 1;   // inverted operand index
            int ib = 1 - ia;
            // vpandn: ~src1 & src2; src1 must be a register, src2 reg/mem
            if (isreg[ia]) {
                if (isreg[ib]) E.vex3(1, 1, 0, 0xDF, dst, rreg[ia], rreg[ib], false, 0);
                else           E.vex3(1, 1, 0, 0xDF, dst, rreg[ia], 0, true, mdisp[ib]);
            } else {
                E.movdqu_load(S1, mdisp[ia]);
                if (isreg[ib]) E.vex3(1, 1, 0, 0xDF, dst, S1, rreg[ib], false, 0);
                else           E.vex3(1, 1, 0, 0xDF, dst, S1, 0, true, mdisp[ib]);
            }
        } else {
            int opc = (ok == 0) ? 0xDB : (ok == 1) ? 0xEB : 0xEF;
            if (isreg[0] && isreg[1]) E.vex3(1, 1, 0, opc, dst, rreg[0], rreg[1], false, 0);
            else if (isreg[0])        E.vex3(1, 1, 0, opc, dst, rreg[0], 0, true, mdisp[1]);
            else if (isreg[1])        E.vex3(1, 1, 0, opc, dst, rreg[1], 0, true, mdisp[0]);
            else {
                E.movdqu_load(dst, mdisp[0]);
                E.vex3(1, 1, 0, opc, dst, dst, 0, true, mdisp[1]);
            }
        }
        if (needDefStore[i]) E.movdqu_store((offTemp + slotOf[i]) * 32, dst);
        if (sinkHead[i] != -1) {
            if (pol[i] == 0) {
                for (int e = sinkHead[i]; e != -1; e = sinkNext[e]) E.movdqu_store(sinkDisp[e], dst);
            } else {
                E.vex3(1, 1, 0, 0xEF, S1, dst, 15, false, 0);
                for (int e = sinkHead[i]; e != -1; e = sinkNext[e]) E.movdqu_store(sinkDisp[e], S1);
            }
        }
    }
    *E.p++ = 0xC5; *E.p++ = 0xF8; *E.p++ = 0x77; // vzeroupper
    *E.p++ = 0x5D;
    *E.p++ = 0xC3;
    size_t codeLen = (size_t)(E.p - code);
    (void)codeLen;

    // ---- 5. run ----
    std::vector<uint64_t> htab((size_t)T * O);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < O; j++)
            htab[(size_t)t * O + j] = mix64((uint64_t)((size_t)t * O + j));

    const int totalWords = (M + 63) / 64;
    int ngroups = (totalWords + 3) / 4;
    if (ngroups < 1) ngroups = 1;
    // count FF operand reads to pick thread count (FF-heavy circuits thrash less with more threads)
    long long nFFrefs = 0, nTotRefs = 0;
    for (int i = 0; i < N; i++) {
        int k = order[i];
        int ids[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int nops = nopsOf(k);
        for (int j = 0; j < nops; j++) {
            int x = ids[j];
            if (x < 0) continue;
            nTotRefs++;
            if (x >= offFF && x < offFF + F) nFFrefs++;
        }
    }
    int maxThreads = (nFFrefs * 5 > nTotRefs) ? 8 : 4;
    int nthreads = ngroups;
    if (nthreads > maxThreads) nthreads = maxThreads;
    std::vector<uint64_t> result(M, 0);
    typedef void (*Fn)(uint8_t*);
    Fn fn = (Fn)code;

    std::vector<uint8_t> dIsGate(F, 0), dIsFF(F, 0);
    for (int f = 0; f < F; f++) {
        int x = c.d[f];
        if (x >= base) dIsGate[f] = 1;
        else if (x >= offFF && x < offFF + F) dIsFF[f] = 1;
    }
    const size_t arenaBytes = (size_t)nSlots * 32;

#pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        for (int grp = tid; grp < ngroups; grp += nthreads) {
            int w0 = grp * 4;
            int nw = totalWords - w0; if (nw > 4) nw = 4; if (nw < 0) nw = 0;
            if (nw > 0) {
                uint8_t* arena = (uint8_t*)aligned_alloc(64, arenaBytes);
                if (!arena) continue;
                std::memset(arena, 0, arenaBytes);
                std::memset(arena + 1 * 32, 0xFF, 32);

                uint64_t sstate[256];
                int nstim = nw * 64;
                for (int j = 0; j < nstim; j++) {
                    uint64_t m = (uint64_t)(w0 * 64 + j);
                    sstate[j] = mix64(c.seed ^ m);
                }
                uint64_t H[256];
                for (int j = 0; j < nstim; j++) H[j] = 0;

                for (int t = 0; t < T; t++) {
                    uint64_t blk[4][64];
                    for (int w = 0; w < nw; w++) {
                        for (int j = 0; j < 64; j++) blk[w][j] = splitmix_next(sstate[w * 64 + j]);
                        transpose64(blk[w]);
                    }
                    for (int i = 0; i < I; i++) {
                        uint64_t tmp[4];
                        for (int w = 0; w < 4; w++) tmp[w] = (w < nw) ? blk[w][63 - i] : 0;
                        std::memcpy(arena + (2 + i) * 32, tmp, 32);
                    }
                    fn(arena);
                    for (int w = 0; w < nw; w++) {
                        for (int j = 0; j < O; j++) {
                            int src = c.out[j];
                            uint64_t mask;
                            if (src >= base) mask = ((uint64_t*)(arena + (offOut + j) * 32))[w];
                            else mask = ((uint64_t*)(arena + src * 32))[w];
                            if (!mask) continue;
                            uint64_t cc = htab[(size_t)t * O + j];
                            while (mask) {
                                int b = __builtin_ctzll(mask);
                                H[w * 64 + (63 - b)] ^= cc;
                                mask &= mask - 1;
                            }
                        }
                    }
                    uint64_t* ffnext = (uint64_t*)(arena + offFFnext * 32);
                    for (int f = 0; f < F; f++) {
                        int x = c.d[f];
                        if (x >= base) {
                            // already stored by sink store
                        } else {
                            std::memcpy((uint8_t*)ffnext + f * 32, arena + x * 32, 32);
                        }
                    }
                    std::memcpy(arena + offFF * 32, arena + offFFnext * 32, (size_t)F * 32);
                }
                for (int w = 0; w < nw; w++) {
                    int wbase = (w0 + w) * 64;
                    for (int b = 0; b < 64; b++) {
                        int m = wbase + b;
                        if (m < M) result[m] = H[w * 64 + b];
                    }
                }
                free(arena);
            }
        }
    }
    munmap(code, codeCap);
    return result;
}
