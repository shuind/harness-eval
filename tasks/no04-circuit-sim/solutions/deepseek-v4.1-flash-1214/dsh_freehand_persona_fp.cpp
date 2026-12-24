#include <cstdint>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <algorithm>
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

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Pre {
    int Gr;
    int I, F, O, G, M, T;
    uint64_t seed;
    int ringBase, W, ringMask, totalSlots;
    std::vector<uint64_t> desc;   // op0:18, op1:18, out:18, type:3, masks...
    std::vector<uint32_t> op2;
    std::vector<uint32_t> ffSrc;
    std::vector<uint32_t> outSlots;
    const Circuit* c;
};

static Pre buildPre(const Circuit& c) {
    Pre p;
    p.I = c.I; p.F = c.F; p.G = c.G; p.O = c.O; p.M = c.M; p.T = c.T; p.seed = c.seed;
    p.c = &c;
    int I = c.I, F = c.F, G = c.G, O = c.O;
    int base = 2 + I + F;
    const int* in0 = c.in0.data();
    const int* in1 = c.in1.data();
    const int* in2 = c.in2.data();
    const uint8_t* type = c.type.data();

    // iterative DFS postorder from roots (gates feeding FF d or outputs)
    std::vector<uint8_t> state(G, 0);
    std::vector<int> topo;
    topo.reserve(G);
    std::vector<int> stack;
    stack.reserve(1024);
    std::vector<std::pair<int,uint8_t>> stk;
    auto pushRoot = [&](int sig) {
        if (sig < base) return;
        int r = sig - base;
        if (state[r]) return;
        state[r] = 1;
        stk.push_back({r, 0});
        while (!stk.empty()) {
            int k = stk.back().first;
            uint8_t& ph = stk.back().second;
            if (ph < 3) {
                int x = (ph == 0) ? in0[k] : (ph == 1 ? in1[k] : in2[k]);
                ph++;
                if (x >= base) {
                    int g = x - base;
                    if (!state[g]) { state[g] = 1; stk.push_back({g, 0}); }
                }
            } else {
                stk.pop_back();
                state[k] = 2;
                topo.push_back(k);
            }
        }
    };
    for (int f = 0; f < F; f++) pushRoot(c.d[f]);
    for (int j = 0; j < O; j++) pushRoot(c.out[j]);

    int Gr = (int)topo.size();
    p.Gr = Gr;
    std::vector<int> pos(G, -1);
    for (int i = 0; i < Gr; i++) pos[topo[i]] = i;

    // max consumer position
    std::vector<int> maxpos(G, -1);
    for (int i = 0; i < Gr; i++) {
        int k = topo[i];
        int ins[3] = {in0[k], in1[k], in2[k]};
        for (int j = 0; j < 3; j++) {
            int x = ins[j];
            if (x >= base) {
                int g = x - base;
                if (i > maxpos[g]) maxpos[g] = i;
            }
        }
    }

    // gates feeding FF d or primary outputs must remain valid until end of cycle
    for (int f = 0; f < F; f++) {
        int x = c.d[f];
        if (x >= base) { int g = x - base; if (Gr > maxpos[g]) maxpos[g] = Gr; }
    }
    for (int j = 0; j < O; j++) {
        int x = c.out[j];
        if (x >= base) { int g = x - base; if (Gr > maxpos[g]) maxpos[g] = Gr; }
    }
    // adaptive second-tier ring: helps array multipliers (low MUX, many AND/XOR)
    long muxCnt=0, axCnt=0;
    for (int k = 0; k < G; k++) {
        uint8_t t = type[k];
        if (t == 7) muxCnt++;
        else if (t == 0 || t == 2) axCnt++;
    }
    (void)muxCnt; (void)axCnt;
    int W = 256;
    int W2 = 4096;
    int ringBase = base;
    int ring2Base = ringBase + W;
    int longBase = ring2Base + W2;
    int L = 0;
    std::vector<uint32_t> slotGate(G, 0);
    for (int i = 0; i < Gr; i++) {
        int k = topo[i];
        int dist = maxpos[k] - i;
        if (!W2) {
            if (dist >= W) slotGate[k] = (uint32_t)(longBase + L++);
            else slotGate[k] = (uint32_t)(ringBase + (i & (W - 1)));
        } else {
            if (dist >= W2) slotGate[k] = (uint32_t)(longBase + L++);
            else if (dist >= W) slotGate[k] = (uint32_t)(ring2Base + (i & (W2 - 1)));
            else slotGate[k] = (uint32_t)(ringBase + (i & (W - 1)));
        }
    }
    p.ringBase = ringBase; p.W = W; p.ringMask = W - 1; p.totalSlots = longBase + L;

    auto slotOf = [&](int sig) -> uint32_t {
        if (sig < base) return (uint32_t)sig;
        return slotGate[sig - base];
    };

    p.desc.resize(Gr); p.op2.assign(Gr, 0);
    for (int i = 0; i < Gr; i++) {
        int k = topo[i];
        uint8_t t = type[k];
        uint32_t a = slotOf(in0[k]);
        uint32_t b = (t == 6) ? 0u : slotOf(in1[k]);
        uint32_t o = slotGate[k];
        uint64_t d = (uint64_t)a | ((uint64_t)b << 20) | ((uint64_t)o << 40) | ((uint64_t)t << 60);
        p.desc[i] = d;
        if (t == 7) p.op2[i] = slotOf(in2[k]);
    }
    p.ffSrc.resize(F);
    for (int f = 0; f < F; f++) p.ffSrc[f] = slotOf(c.d[f]);
    p.outSlots.resize(O);
    for (int j = 0; j < O; j++) p.outSlots[j] = slotOf(c.out[j]);
    return p;
}

static inline void evalScalarGate(const Pre& p, uint64_t* vals, int i) {
    uint64_t d = p.desc[i];
    uint32_t a = (uint32_t)(d & 0xFFFFFu), b = (uint32_t)((d >> 20) & 0xFFFFFu), o = (uint32_t)((d >> 40) & 0xFFFFFu);
    uint32_t t = (uint32_t)((d >> 60) & 7u);
    uint64_t A = vals[a], B = vals[b], r;
    if (t == 7) { uint64_t C = vals[p.op2[i]]; r = (A & C) | (~A & B); }
    else switch (t) {
        case 0: r = A & B; break;
        case 1: r = A | B; break;
        case 2: r = A ^ B; break;
        case 3: r = ~(A & B); break;
        case 4: r = ~(A | B); break;
        case 5: r = ~(A ^ B); break;
        default: r = ~A; break;
    }
    vals[o] = r;
}

static void runScalar(const Pre& p, const Circuit& c, std::vector<uint64_t>& H,
                      const std::vector<uint64_t>& mixConst) {
    int M = p.M, T = p.T, O = p.O, I = p.I, F = p.F, Gr = p.Gr;
    int NW = (M + 63) / 64;
    int totalSlots = p.totalSlots;
    #pragma omp parallel
    {
        std::vector<uint64_t> vals(totalSlots);
        std::vector<uint64_t> tmpFF(F);
        #pragma omp for schedule(static)
        for (int w = 0; w < NW; w++) {
            uint64_t st[64];
            int m0 = w * 64;
            int valid = std::min(64, M - m0);
            for (int s = 0; s < 64; s++) {
                if (s < valid) st[s] = mix64(p.seed ^ (uint64_t)(m0 + s));
                else st[s] = 0;
            }
            std::memset(vals.data(), 0, sizeof(uint64_t) * (size_t)totalSlots);
            vals[1] = ~0ULL;
            uint64_t rbuf[64];
            uint64_t acc[64];
            for (int s = 0; s < valid; s++) acc[s] = 0;
            for (int t = 0; t < T; t++) {
                for (int s = 0; s < valid; s++) {
                    uint64_t z = (st[s] += 0x9E3779B97F4A7C15ULL);
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    rbuf[s] = z ^ (z >> 31);
                }
                for (int i = 0; i < I; i++) {
                    uint64_t wv = 0;
                    for (int s = 0; s < valid; s++) {
                        wv |= ((rbuf[s] >> i) & 1ULL) << s;
                    }
                    vals[2 + i] = wv;
                }
                for (int i = 0; i < Gr; i++) evalScalarGate(p, vals.data(), i);
                for (int j = 0; j < O; j++) {
                    uint64_t bits = vals[p.outSlots[j]];
                    if (!bits) continue;
                    uint64_t cst = mixConst[(size_t)t * O + j];
                    while (bits) {
                        int b = __builtin_ctzll(bits);
                        acc[b] ^= cst;
                        bits &= bits - 1;
                    }
                }
                for (int f = 0; f < F; f++) tmpFF[f] = vals[p.ffSrc[f]];
                for (int f = 0; f < F; f++) vals[2 + I + f] = tmpFF[f];
            }
            for (int s = 0; s < valid; s++) H[m0 + s] = acc[s];
        }
    }
}

template<int NV>
static void runAvx2(const Pre& p, std::vector<uint64_t>& H, const std::vector<uint64_t>& mixConst, int NT) {
    int M = p.M, T = p.T, O = p.O, I = p.I, F = p.F, Gr = p.Gr;
    int totalSlots = p.totalSlots;
    const uint64_t* desc = p.desc.data();
    const uint32_t* op2 = p.op2.data();
    const uint32_t* ffSrc = p.ffSrc.data();
    const uint32_t* outSlots = p.outSlots.data();

    int NW = (M + 63) / 64; // total 64-bit words
    // each vector = 4 words; we assign contiguous chunks of words per thread
    // require NW % (NT*4*NV) == 0 OR handle leftovers; for M=4096, NW=64.
    int wordsPerThread = NW / NT; // assume divisible
    int stimPerThread = wordsPerThread * 64;

    #pragma omp parallel num_threads(NT)
    {
        int tid = omp_get_thread_num();
        int wordStart = tid * wordsPerThread;
        int stimStart = wordStart * 64;
        int nvWords = wordsPerThread; // == NV*4 per chunk? process in blocks of 4*NV
        // Allocate aligned vals: NV * __m256i per slot
        size_t bytes = (size_t)totalSlots * NV * 32;
        void* mem = nullptr;
        if (posix_memalign(&mem, 64, bytes)) abort();
        __m256i* vals = (__m256i*)mem;
        std::memset(vals, 0, bytes);
        // const
        __m256i ones = _mm256_set1_epi64x(-1);
        __m256i mtab[8][3];
        {
            static const uint8_t m1t[8]={0,1,1,0,1,1,1,0};
            static const uint8_t m3t[8]={1,1,0,1,1,0,0,0};
            static const uint8_t m0t[8]={0,0,0,1,1,1,1,0};
            for(int t=0;t<8;t++){
                mtab[t][0]=_mm256_set1_epi64x(-(int64_t)m1t[t]);
                mtab[t][1]=_mm256_set1_epi64x(-(int64_t)m3t[t]);
                mtab[t][2]=_mm256_set1_epi64x(-(int64_t)m0t[t]);
            }
        }
        for (int v = 0; v < NV; v++) vals[0 * NV + v] = _mm256_setzero_si256();
        for (int v = 0; v < NV; v++) vals[1 * NV + v] = ones;

        // thread's stimuli count
        int chunkStim = stimPerThread;
        std::vector<uint64_t> st(chunkStim);
        for (int s = 0; s < chunkStim; s++) {
            int m = stimStart + s;
            st[s] = (m < M) ? mix64(p.seed ^ (uint64_t)m) : 0;
        }
        std::vector<uint64_t> acc(chunkStim, 0);
        // scratch for r
        std::vector<uint64_t> rbuf(chunkStim);
        // tmpFF as vector of NV __m256i
        __m256i* tmpFF = (__m256i*)_mm_malloc((size_t)F * NV * 32, 64);

        // local pointers to descriptors for speed
        for (int t = 0; t < T; t++) {
            // 1. generate r and transpose PI
            for (int s = 0; s < chunkStim; s++) {
                uint64_t z = (st[s] += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                rbuf[s] = z ^ (z >> 31);
            }
            // transpose into PI slots: each PI signal i has nvWords words
            // word q covers stimuli [q*64, q*64+64)
            for (int q = 0; q < nvWords; q++) {
                const uint64_t* rq = &rbuf[q * 64];
                for (int i = 0; i < I; i++) {
                    uint64_t wv = 0;
                    for (int s = 0; s < 64; s++) {
                        wv |= ((rq[s] >> i) & 1ULL) << s;
                    }
                    uint64_t* dst = (uint64_t*)&vals[(size_t)(2 + i) * NV];
                    dst[q] = wv;
                }
            }
            // 2. evaluate gates
            const uint64_t MASK20 = (1u << 20) - 1;
            for (int i = 0; i < Gr; i++) {
                uint64_t d = desc[i];
                uint32_t a = (uint32_t)(d & MASK20);
                uint32_t b = (uint32_t)((d >> 20) & MASK20);
                uint32_t o = (uint32_t)((d >> 40) & MASK20);
                uint32_t ty = (uint32_t)((d >> 60) & 7u);
                const __m256i* pa = &vals[(size_t)a * NV];
                const __m256i* pb = &vals[(size_t)b * NV];
                __m256i* po = &vals[(size_t)o * NV];
                if (ty == 7) {
                    const __m256i* pc = &vals[(size_t)op2[i] * NV];
                    for (int v = 0; v < NV; v++) {
                        __m256i S = _mm256_load_si256(pa + v);
                        __m256i A = _mm256_load_si256(pb + v);
                        __m256i B = _mm256_load_si256(pc + v);
                        __m256i r = _mm256_xor_si256(A, _mm256_and_si256(S, _mm256_xor_si256(A, B)));
                        _mm256_store_si256(po + v, r);
                    }
                } else {
                    __m256i mm1 = mtab[ty][0];
                    __m256i mm3 = mtab[ty][1];
                    __m256i mm0 = mtab[ty][2];
                    for (int v = 0; v < NV; v++) {
                        __m256i A = _mm256_load_si256(pa + v);
                        __m256i B = _mm256_load_si256(pb + v);
                        __m256i u = _mm256_xor_si256(A, B);
                        __m256i t = _mm256_and_si256(A, B);
                        __m256i r = _mm256_xor_si256(_mm256_and_si256(u, mm1), _mm256_and_si256(t, mm3));
                        r = _mm256_xor_si256(r, mm0);
                        _mm256_store_si256(po + v, r);
                    }
                }
            }
            // 3. digest outputs
            for (int j = 0; j < O; j++) {
                const __m256i* pv = &vals[(size_t)outSlots[j] * NV];
                uint64_t cst = mixConst[(size_t)t * O + j];
                const uint64_t* pv64 = (const uint64_t*)pv;
                for (int q = 0; q < nvWords; q++) {
                    uint64_t bits = pv64[q];
                    if (!bits) continue;
                    int base = q * 64;
                    while (bits) {
                        int b = __builtin_ctzll(bits);
                        acc[base + b] ^= cst;
                        bits &= bits - 1;
                    }
                }
            }
            // 4. FF update
            for (int f = 0; f < F; f++) {
                const __m256i* ps = &vals[(size_t)ffSrc[f] * NV];
                __m256i* pd = &tmpFF[(size_t)f * NV];
                for (int v = 0; v < NV; v++) pd[v] = _mm256_load_si256(ps + v);
            }
            for (int f = 0; f < F; f++) {
                __m256i* pd = &vals[(size_t)(2 + I + f) * NV];
                const __m256i* ps = &tmpFF[(size_t)f * NV];
                for (int v = 0; v < NV; v++) pd[v] = _mm256_load_si256(ps + v);
            }
        }
        // write H
        int lim = std::min(chunkStim, M - stimStart);
        for (int s = 0; s < lim; s++) H[stimStart + s] = acc[s];
        _mm_free(tmpFF);
        free(mem);
    }
}

std::vector<uint64_t> simulate(const Circuit& c) {
    std::vector<uint64_t> H(c.M, 0);
    // precompute mix constants
    std::vector<uint64_t> mixConst((size_t)c.T * c.O);
    for (int t = 0; t < c.T; t++)
        for (int j = 0; j < c.O; j++)
            mixConst[(size_t)t * c.O + j] = mix64((uint64_t)t * (uint64_t)c.O + (uint64_t)j);

    Pre p = buildPre(c);
    int NW = (c.M + 63) / 64;
    if (NW == 64) {
        runAvx2<2>(p, H, mixConst, 8);
    } else {
        runScalar(p, c, H, mixConst);
    }
    return H;
}
