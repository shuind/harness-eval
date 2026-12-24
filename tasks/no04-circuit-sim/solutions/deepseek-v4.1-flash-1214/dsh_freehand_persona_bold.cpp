#include <cstdint>
#include <vector>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>
#include <cstdlib>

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
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline uint64_t sm_next(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t bitrev64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return __builtin_bswap64(x);
}
// in place: A[pi] bit i = orig A[i] bit pi
static inline void transpose64(uint64_t* A) {
    uint64_t m = 0x00000000FFFFFFFFULL;
    for (int j = 32; j != 0; j = j >> 1, m = m ^ (m << j)) {
        for (int k = 0; k < 64; k = (k + j + 1) & ~j) {
            uint64_t t = (A[k] ^ (A[k + j] >> j)) & m;
            A[k] = A[k] ^ t;
            A[k + j] = A[k + j] ^ (t << j);
        }
    }
    uint64_t B[64];
    for (int pi = 0; pi < 64; pi++) B[pi] = bitrev64(A[63 - pi]);
    for (int pi = 0; pi < 64; pi++) A[pi] = B[pi];
}

struct Plan {
    int G = 0, base = 0, nslots = 0, hotCount = 0;
    std::vector<uint8_t> ops;      // per gate
    std::vector<uint16_t> args;    // 3 per gate: a,b,dst
    std::vector<uint32_t> args32;
    std::vector<uint16_t> muxc;    // extra src for MUX gates, in order
    std::vector<uint32_t> muxc32;
    struct Run { uint8_t op; uint32_t start; uint32_t count; };
    std::vector<Run> runs;
    double avgRun = 1.0;
    std::vector<int> slotOf;       // size base+G
};

static const int HOT_THRESH = 128;

static Plan buildPlan(const Circuit& c) {
    const int I = c.I, F = c.F, G = c.G;
    const int base = I + F + 2, N = base + G;
    Plan P;
    P.G = G; P.base = base;
    std::vector<int> cnt(G, 0);
    for (int k = 0; k < G; k++) {
        if (c.in0[k] >= base) cnt[c.in0[k] - base]++;
        if (c.in1[k] >= base) cnt[c.in1[k] - base]++;
        if (c.in2[k] >= base) cnt[c.in2[k] - base]++;
    }
    std::vector<int> ustart(G + 1);
    ustart[0] = 0;
    for (int k = 0; k < G; k++) ustart[k + 1] = ustart[k] + cnt[k];
    std::vector<int> ufill(ustart.begin(), ustart.end() - 1), users(ustart[G]);
    std::vector<int> indeg(G, 0);
    for (int k = 0; k < G; k++) {
        int srcs[3] = {c.in0[k], c.in1[k], c.in2[k]};
        for (int t = 0; t < 3; t++) {
            int s = srcs[t];
            if (s >= 0 && s >= base) { users[ufill[s - base]++] = k; indeg[k]++; }
        }
    }
    std::vector<int> order; order.reserve(G);
    int muxCount = 0;
    for (int k = 0; k < G; k++) if (c.type[k] == 7) muxCount++;
    bool useDfs = (muxCount * 2 > G) && G > 1000;
    if (useDfs) {
        std::vector<uint8_t> state(G, 0);
        std::vector<int> stk; stk.reserve(1024);
        auto visit = [&](int root) {
            if (state[root]) return;
            stk.push_back(root);
            while (!stk.empty()) {
                int k = stk.back();
                if (state[k] == 0) {
                    state[k] = 1;
                    int s0 = c.in0[k], s1 = c.in1[k], s2 = c.in2[k];
                    if (s2 >= base && state[s2 - base] == 0) stk.push_back(s2 - base);
                    if (s1 >= base && state[s1 - base] == 0) stk.push_back(s1 - base);
                    if (s0 >= base && state[s0 - base] == 0) stk.push_back(s0 - base);
                } else {
                    stk.pop_back();
                    if (state[k] == 1) { state[k] = 2; order.push_back(k); }
                }
            }
        };
        for (int f = 0; f < F; f++) if (c.d[f] >= base) visit(c.d[f] - base);
        for (int j = 0; j < c.O; j++) if (c.out[j] >= base) visit(c.out[j] - base);
        for (int k = G - 1; k >= 0; k--) visit(k);
    } else {
        std::vector<std::vector<int>> buckets(8);
        for (int k = 0; k < G; k++) if (indeg[k] == 0) buckets[c.type[k]].push_back(k);
        int lastOp = 0;
        for (int i = 0; i < G; i++) {
            int k = -1;
            if (!buckets[lastOp].empty()) { k = buckets[lastOp].back(); buckets[lastOp].pop_back(); }
            else {
                for (int t = 0; t < 8; t++) { int bb = (lastOp + 1 + t) & 7; if (!buckets[bb].empty()) { k = buckets[bb].back(); buckets[bb].pop_back(); lastOp = bb; break; } }
                if (k < 0) for (int t = 0; t < 8; t++) if (!buckets[t].empty()) { k = buckets[t].back(); buckets[t].pop_back(); lastOp = t; break; }
            }
            lastOp = c.type[k];
            order.push_back(k);
            for (int e = ustart[k]; e < ustart[k + 1]; e++) {
                int u = users[e];
                if (--indeg[u] == 0) buckets[c.type[u]].push_back(u);
            }
        }
    }
    std::vector<int> lastuse(N, -1), posof(G);
    for (int i = 0; i < G; i++) {
        int k = order[i]; posof[k] = i;
        if (c.in0[k] >= 0) lastuse[c.in0[k]] = i;
        if (c.in1[k] >= 0) lastuse[c.in1[k]] = i;
        if (c.in2[k] >= 0) lastuse[c.in2[k]] = i;
    }
    for (int f = 0; f < F; f++) if (c.d[f] >= base) lastuse[c.d[f]] = G;
    for (int j = 0; j < c.O; j++) if (c.out[j] >= base) lastuse[c.out[j]] = G;

    // hot/cold classification of gate signals
    std::vector<uint8_t> isHot(G, 0);
    std::vector<int> head(G + 2, -1), nxt(G, -1);
    for (int k = 0; k < G; k++) {
        int l = lastuse[base + k];
        int ex = (l < 0) ? posof[k] + 1 : l + 1;
        int span = (l < 0) ? 0 : l - posof[k];
        isHot[k] = (span <= HOT_THRESH) ? 1 : 0;
        if (ex < G) { nxt[k] = head[ex]; head[ex] = k; }
    }
    // allocate: hot indices 0.., cold indices 0..
    std::vector<int> hotFree, coldFree;
    int nextHot = 0, nextCold = 0;
    std::vector<int> gateIdx(G, -1);
    for (int i = 0; i < G; i++) {
        for (int g = head[i]; g >= 0; g = nxt[g]) {
            if (isHot[g]) hotFree.push_back(gateIdx[g]); else coldFree.push_back(gateIdx[g]);
        }
        int k = order[i];
        if (isHot[k]) {
            if (!hotFree.empty()) { gateIdx[k] = hotFree.back(); hotFree.pop_back(); }
            else gateIdx[k] = nextHot++;
        } else {
            if (!coldFree.empty()) { gateIdx[k] = coldFree.back(); coldFree.pop_back(); }
            else gateIdx[k] = nextCold++;
        }
    }
    int K = nextHot;
    P.hotCount = K;
    P.nslots = K + 2 + I + F + nextCold;
    P.slotOf.assign(N, 0);
    // fixed signals -> cold region after K
    for (int s = 0; s < base; s++) P.slotOf[s] = K + s;
    for (int k = 0; k < G; k++) {
        P.slotOf[base + k] = isHot[k] ? gateIdx[k] : (K + base + gateIdx[k]);
    }
    // build program
    P.ops.resize(G);
    if (P.nslots <= 65535) P.args.resize(3 * (size_t)G); else P.args32.resize(3 * (size_t)G);
    P.muxc.reserve(G / 4 + 16);
    for (int i = 0; i < G; i++) {
        int k = order[i];
        P.ops[i] = c.type[k];
        uint16_t* p = P.args.empty() ? nullptr : &P.args[3 * (size_t)i];
        uint32_t* q32 = P.args32.empty() ? nullptr : &P.args32[3 * (size_t)i];
        auto put = [&](int k2, uint32_t v) { if (p) p[k2] = (uint16_t)v; else q32[k2] = v; };
        if (c.type[k] == 7) {
            // operands for formula: u = in1(a), v = in2(b), w = in0(s)
            put(0, P.slotOf[c.in1[k] >= 0 ? c.in1[k] : 0]);
            put(1, P.slotOf[c.in2[k] >= 0 ? c.in2[k] : 0]);
            if (P.nslots <= 65535) P.muxc.push_back((uint16_t)P.slotOf[c.in0[k] >= 0 ? c.in0[k] : 0]);
            else P.muxc32.push_back((uint32_t)P.slotOf[c.in0[k] >= 0 ? c.in0[k] : 0]);
        } else {
            put(0, P.slotOf[c.in0[k] >= 0 ? c.in0[k] : 0]);
            put(1, P.slotOf[c.in1[k] >= 0 ? c.in1[k] : 0]);
        }
        put(2, P.slotOf[base + k]);
    }
    for (int z = 0; z < 8; z++) { P.muxc.push_back(0); P.muxc32.push_back(0); }
    // build runs
    for (int i = 0; i < G; ) {
        int j = i + 1;
        while (j < G && P.ops[j] == P.ops[i]) j++;
        P.runs.push_back({P.ops[i], (uint32_t)i, (uint32_t)(j - i)});
        i = j;
    }
    P.avgRun = (double)G / (double)P.runs.size();
    return P;
}

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I = c.I, F = c.F, G = c.G, O = c.O, M = c.M, T = c.T;
    const int base = I + F + 2;
    Plan P = buildPlan(c);
    const int nslots = P.nslots;
    int nchunks = (M + 255) / 256;
    int nthreads = std::min(8, nchunks);
    std::vector<uint64_t> res((size_t)M, 0);
    const uint8_t* ops = P.ops.data();
    const uint16_t* args = P.args.empty() ? nullptr : P.args.data();
    const uint32_t* args32 = P.args32.empty() ? nullptr : P.args32.data();
    const uint16_t* muxc = P.muxc.empty() ? nullptr : P.muxc.data();
    const uint32_t* muxc32 = P.muxc32.empty() ? nullptr : P.muxc32.data();
    const int* slotOf = P.slotOf.data();
    bool anyFfD = false;
    for (int f = 0; f < F; f++) { int x = c.d[f]; if (x >= I + 2 && x < base) anyFfD = true; }
    std::vector<int> dslot(F), oslot(O);
    for (int f = 0; f < F; f++) dslot[f] = slotOf[c.d[f]];
    for (int j = 0; j < O; j++) oslot[j] = slotOf[c.out[j]];
    const int constSlot = P.hotCount + 1;
    const bool bigIdx = (nslots > 65535);
    const bool useRuns = P.avgRun >= 6.0;

    auto run = [&](auto tag) {
        using Idx = decltype(tag);
        // 4 mask vectors per op, 32B each, indexed by op
        alignas(64) __m256i MK[8][4];
        {
            static const int8_t tab[8][4] = {
                {1,0,0,0},  // AND
                {1,1,0,0},  // OR
                {0,1,0,0},  // XOR
                {1,0,1,0},  // NAND   (m1,m2,n)
                {1,1,1,0},  // NOR
                {0,1,1,0},  // XNOR
                {0,1,1,0},  // NOT (v=const0)
                {0,0,0,0},  // MUX (branch)
            };
            for (int o = 0; o < 8; o++)
                for (int k = 0; k < 4; k++)
                    MK[o][k] = _mm256_set1_epi64x(tab[o][k] ? -1 : 0);
        }
        const Idx* ar = nullptr;
        if constexpr (sizeof(Idx) == 2) { ar = args; } else { ar = args32; }
        const size_t mc32s = P.muxc32.size();
        std::vector<Idx> mcpad;
        const Idx* mcp = nullptr;
        if constexpr (sizeof(Idx) == 2) mcp = muxc;
        else {
            mcpad.assign(muxc32, muxc32 + P.muxc32.size());
            mcpad.resize(mc32s + 8, 0);
            mcp = mcpad.data();
        }
#pragma omp parallel num_threads(nthreads)
        {
            __m256i* B = (__m256i*)aligned_alloc(32, (size_t)nslots * 32);
            const __m256i ones = _mm256_set1_epi64x(-1);
#pragma omp for schedule(dynamic, 1)
            for (int ch = 0; ch < nchunks; ch++) {
                int m0 = ch * 256;
                memset(B, 0, (size_t)nslots * 32);
                B[constSlot] = ones;
                uint64_t state[256], H[256];
                for (int j = 0; j < 256; j++) { state[j] = mix64(c.seed ^ (uint64_t)(m0 + j)); H[j] = 0; }
                for (int t = 0; t < T; t++) {
                    uint64_t r[256];
                    for (int j = 0; j < 256; j++) r[j] = sm_next(&state[j]);
                    alignas(32) uint64_t tr[4][64];
                    for (int g = 0; g < 4; g++) {
                        for (int j = 0; j < 64; j++) tr[g][j] = r[g * 64 + j];
                        transpose64(&tr[g][0]);
                    }
                    for (int pi = 0; pi < I; pi++) {
                        B[P.hotCount + 2 + pi] = _mm256_set_epi64x((long long)tr[3][pi], (long long)tr[2][pi], (long long)tr[1][pi], (long long)tr[0][pi]);
                    }
                    const Idx* p = ar;
                    const Idx* cp = mcp;
                    if (useRuns) {
                        const typename Plan::Run* rr = P.runs.data();
                        size_t nr = P.runs.size();
                        for (size_t ri = 0; ri < nr; ri++) {
                            const Idx* q = ar + 3 * (size_t)rr[ri].start;
                            uint32_t n = rr[ri].count;
                            switch (rr[ri].op) {
                                case 0:
#define LOOP2(EXPR) _Pragma("GCC unroll 4") for (uint32_t u = 0; u < n; u++, q += 3) { __m256i A0 = B[q[0]], B0 = B[q[1]]; B[q[2]] = (EXPR); }
                                    LOOP2(_mm256_and_si256(A0, B0))
                                    break;
                                case 1:
                                    LOOP2(_mm256_or_si256(A0, B0))
                                    break;
                                case 2:
                                    LOOP2(_mm256_xor_si256(A0, B0))
                                    break;
                                case 3:
                                    LOOP2(_mm256_xor_si256(_mm256_and_si256(A0, B0), ones))
                                    break;
                                case 4:
                                    LOOP2(_mm256_xor_si256(_mm256_or_si256(A0, B0), ones))
                                    break;
                                case 5:
                                    LOOP2(_mm256_xor_si256(_mm256_xor_si256(A0, B0), ones))
                                    break;
                                case 6:
                                    for (uint32_t u = 0; u < n; u++, q += 3) { __m256i A0 = B[q[0]]; B[q[2]] = _mm256_xor_si256(A0, ones); }
                                    break;
                                default:
                                    for (uint32_t u = 0; u < n; u++, q += 3) { __m256i A0 = B[q[0]], B0 = B[q[1]], C0 = B[*cp++]; B[q[2]] = _mm256_or_si256(_mm256_and_si256(C0, B0), _mm256_andnot_si256(C0, A0)); }
                                    break;
                            }
                        }
#undef LOOP2
                    } else
                    _Pragma("GCC unroll 4") for (int i = 0; i < G; i++) {
                        uint8_t op = ops[i];
                        Idx a = p[0], b = p[1], dst = p[2];
                        p += 3;
                        __m256i u = B[a], v = B[b];
                        if (__builtin_expect(op == 7, 0)) {
                            __m256i sv = B[*cp++];
                            B[dst] = _mm256_xor_si256(u, _mm256_and_si256(_mm256_xor_si256(u, v), sv));
                        } else {
                            const __m256i* mk = MK[op];
                            __m256i t1 = _mm256_and_si256(_mm256_and_si256(u, v), mk[0]);
                            __m256i t2 = _mm256_and_si256(_mm256_xor_si256(u, v), mk[1]);
                            B[dst] = _mm256_xor_si256(_mm256_xor_si256(t1, t2), mk[2]);
                        }
                    }
                    for (int j = 0; j < O; j++) {
                        uint64_t val = mix64((uint64_t)t * O + j);
                        alignas(32) uint64_t w2[4];
                        _mm256_store_si256((__m256i*)w2, B[oslot[j]]);
                        for (int q = 0; q < 4; q++) {
                            uint64_t bits = w2[q];
                            while (bits) { int b = __builtin_ctzll(bits); H[q * 64 + b] ^= val; bits &= bits - 1; }
                        }
                    }
                    if (!anyFfD) {
                        for (int f = 0; f < F; f++) B[P.hotCount + I + 2 + f] = B[dslot[f]];
                    } else {
                        std::vector<__m256i> tmp(F);
                        for (int f = 0; f < F; f++) tmp[f] = B[P.hotCount + I + 2 + f];
                        for (int f = 0; f < F; f++) {
                            int x = c.d[f];
                            B[P.hotCount + I + 2 + f] = (x >= I + 2 && x < base) ? tmp[x - (I + 2)] : B[dslot[f]];
                        }
                    }
                }
                for (int j = 0; j < 256; j++) if (m0 + j < M) res[m0 + j] = H[j];
            }
            free(B);
        }
    };
    if (bigIdx) run(uint32_t(0)); else run(uint16_t(0));
    return res;
}
