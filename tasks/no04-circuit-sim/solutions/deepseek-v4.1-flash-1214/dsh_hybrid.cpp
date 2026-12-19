#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include <immintrin.h>
#ifndef RING_SIZE
#define RING_SIZE 128
#endif
#ifndef MAX_RUN
#define MAX_RUN 128
#endif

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
static inline uint64_t mix64(uint64_t x) {
    return splitmix64_next(&x);
}

static inline void transpose64(uint64_t A[64]) {
    for (int j = 32; j; j >>= 1) {
        uint64_t m = 0;
        uint64_t lo = (j == 32) ? 0xFFFFFFFFULL : ((1ULL << j) - 1);
        for (int b = 0; b < 64; b += 2 * j) m |= lo << b;
        for (int k = 0; k < 64; k = (k + j + 1) & ~j) {
            uint64_t t = ((A[k] >> j) ^ A[k + j]) & m;
            A[k] ^= t << j;
            A[k + j] ^= t;
        }
    }
}

struct alignas(32) MaskSet {
    __m256i cx, c3, c0;
};
struct Inst16 {
    uint16_t a, b, c, dst;
    uint8_t op;
};
struct RunInfo { uint32_t start, len; uint8_t op; };
struct Inst32 {
    uint32_t a, b, c, dst;
    uint8_t op;
};

template <class InstT>
static inline void eval_gates(const InstT *__restrict inst, size_t n,
                              __m256i *__restrict mem,
                              const MaskSet *__restrict masks) {
    for (size_t i = 0; i < n; ++i) {
        const InstT &g = inst[i];
        __m256i a = mem[g.a];
        __m256i b = mem[g.b];
        unsigned op = g.op;
        __m256i r;
        if (__builtin_expect(op == 7, 0)) {
            __m256i s = mem[g.c];
            __m256i d = _mm256_xor_si256(a, b);
            d = _mm256_and_si256(s, d);
            r = _mm256_xor_si256(a, d);
        } else {
            const MaskSet &m = masks[op];
            __m256i ab = _mm256_and_si256(a, b);
            __m256i ax = _mm256_xor_si256(a, b);
            __m256i u = _mm256_and_si256(ax, m.cx);
            __m256i v = _mm256_and_si256(ab, m.c3);
            r = _mm256_xor_si256(u, v);
            r = _mm256_xor_si256(r, m.c0);
        }
        mem[g.dst] = r;
    }
}
template <class InstT>
static inline void eval_runs(const InstT *__restrict inst,
                             const RunInfo *__restrict runs, size_t nruns,
                             __m256i *__restrict mem) {
    const __m256i ALL = _mm256_set1_epi32(-1);
    for (size_t r = 0; r < nruns; ++r) {
        const InstT *p = inst + runs[r].start;
        size_t n = runs[r].len;
        unsigned op = runs[r].op;
        switch (op) {
          case 0:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_and_si256(mem[g.a], mem[g.b]);
            }
            break;
          case 1:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_or_si256(mem[g.a], mem[g.b]);
            }
            break;
          case 2:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_xor_si256(mem[g.a], mem[g.b]);
            }
            break;
          case 3:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_xor_si256(_mm256_and_si256(mem[g.a], mem[g.b]), ALL);
            }
            break;
          case 4:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_xor_si256(_mm256_or_si256(mem[g.a], mem[g.b]), ALL);
            }
            break;
          case 5:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_xor_si256(_mm256_xor_si256(mem[g.a], mem[g.b]), ALL);
            }
            break;
          case 6:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                mem[g.dst] = _mm256_xor_si256(mem[g.a], ALL);
            }
            break;
          default:
            for (size_t i = 0; i < n; ++i) {
                const InstT &g = p[i];
                __m256i a = mem[g.a], b = mem[g.b], s = mem[g.c];
                mem[g.dst] = _mm256_xor_si256(a, _mm256_and_si256(s, _mm256_xor_si256(a, b)));
            }
            break;
        }
    }
}

// Build a type-grouped topological order, then locality-aware ring/spill slots.
static const int RING_SLOTS = RING_SIZE;
static const int MAX_RUN_LEN = MAX_RUN;
static void prepare(const Circuit &c, std::vector<int> &order,
                    std::vector<int> &slotOfGate, int &slotsUsed,
                    bool &needSnap, bool &useRuns,
                    std::vector<uint8_t> &needFFOut) {
    const int I = c.I, F = c.F, G = c.G;
    const int base = I + F + 2;
    const int B = F + I + 2;
    order.clear();
    std::vector<uint8_t> reach(G, 0);
    std::vector<uint8_t> needFF(F, 0);
    {
        std::vector<int> work;
        work.reserve(G);
        auto addSig = [&](auto &&self, int sig) -> void {
            if (sig >= base) {
                int k = sig - base;
                if (!reach[k]) { reach[k] = 1; work.push_back(k); }
            } else if (sig >= 2 + I && sig < base) {
                int f = sig - (2 + I);
                if (!needFF[f]) { needFF[f] = 1; self(self, c.d[f]); }
            }
        };
        for (int x : c.out) addSig(addSig, x);
        while (!work.empty()) {
            int k = work.back();
            work.pop_back();
            int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
            int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
            for (int j = 0; j < n; ++j) addSig(addSig, xs[j]);
        }
    }
    int reachCount = 0;
    for (int k = 0; k < G; ++k) reachCount += reach[k];
    long long simpleCnt = 0;
    for (unsigned char t : c.type) simpleCnt += (t <= 2);
    bool earlyDFS = (G >= 10000 && simpleCnt * 100 < (long long)G * 80);
    if (!earlyDFS) {
    // Distinct reachable gate dependencies and consumer CSR.
    std::vector<uint8_t> depc(G, 0);
    std::vector<std::array<int, 3>> deps(G);
    std::vector<int> outdeg(G, 0);
    for (int k = 0; k < G; ++k) {
        if (!reach[k]) continue;
        int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
        int dc = 0;
        for (int j = 0; j < n; ++j) {
            int x = xs[j];
            if (x >= base) {
                int u = x - base;
                bool seen = false;
                for (int z = 0; z < dc; ++z) if (deps[k][z] == u) seen = true;
                if (!seen) { deps[k][dc++] = u; outdeg[u]++; }
            }
        }
        depc[k] = (uint8_t)dc;
    }
    std::vector<int> head(G + 1, 0);
    for (int k = 0; k < G; ++k) head[k + 1] = head[k] + outdeg[k];
    std::vector<int> cur = head, cons(head[G]);
    for (int k = 0; k < G; ++k) {
        if (!reach[k]) continue;
        for (int z = 0; z < depc[k]; ++z) cons[cur[deps[k][z]]++] = k;
    }

    // Type-grouped Kahn topological sort with bounded run length.
    std::vector<int> bucket[2][8];
    std::vector<int> rem(G, 0);
    long long normalReady = 0;
    for (int k = 0; k < G; ++k) {
        if (!reach[k]) continue;
        rem[k] = depc[k];
        if (rem[k] == 0) {
            int ph = (outdeg[k] == 0) ? 1 : 0;
            bucket[ph][c.type[k]].push_back(k);
            if (ph == 0) normalReady++;
        }
    }
    order.reserve(reachCount);
    int curType = -1, runLeft = 0, curPhase = 0;
    while ((int)order.size() < reachCount) {
        int wantPhase = normalReady > 0 ? 0 : 1;
        if (curType < 0 || wantPhase != curPhase || bucket[curPhase][curType].empty() || runLeft == 0) {
            int best = -1, bs = -1;
            for (int t = 0; t < 8; ++t) {
                int sz = (int)bucket[wantPhase][t].size();
                if (sz > bs) { bs = sz; best = t; }
            }
            if (best < 0) {
                wantPhase ^= 1;
                for (int t = 0; t < 8; ++t) {
                    int sz = (int)bucket[wantPhase][t].size();
                    if (sz > bs) { bs = sz; best = t; }
                }
                if (best < 0) break;
            }
            curPhase = wantPhase;
            curType = best;
            runLeft = MAX_RUN_LEN;
        }
        int k = bucket[curPhase][curType].back();
        bucket[curPhase][curType].pop_back();
        if (curPhase == 0) normalReady--;
        order.push_back(k);
        --runLeft;
        for (int e = head[k]; e < head[k + 1]; ++e) {
            int v = cons[e];
            if (--rem[v] == 0) {
                int ph = (outdeg[v] == 0) ? 1 : 0;
                bucket[ph][c.type[v]].push_back(v);
                if (ph == 0) normalReady++;
            }
        }
    }

    }
    int reachTotal = (int)order.size();
    int runs = 0;
    for (int i = 0; i < reachTotal; ++i)
        if (i == 0 || c.type[order[i]] != c.type[order[i - 1]]) ++runs;
    double avgRun = reachTotal ? (double)reachTotal / std::max(1, runs) : 0.0;
    long long muxCnt = 0;
    for (int k : order) muxCnt += (c.type[k] == 7);
    bool preferDFS = (reachTotal == 0) || (avgRun < 6.0 || (double)muxCnt / std::max(1, reachTotal) > 0.40);
    if (preferDFS) {
        order.clear();
        std::vector<uint8_t> st(G, 0);
        struct Frame { int k; uint8_t idx; };
        std::vector<Frame> stack;
        stack.reserve(1024);
        auto pushnode = [&](int root) {
            if (st[root] || !reach[root]) return;
            st[root] = 1;
            stack.push_back({root, 0});
            while (!stack.empty()) {
                Frame &fr = stack.back();
                int k = fr.k;
                int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
                int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
                int pushed = 0;
                while (fr.idx < n) {
                    int x = xs[fr.idx++];
                    if (x >= base) {
                        int u = x - base;
                        if (!st[u] && reach[u]) {
                            st[u] = 1;
                            stack.push_back({u, 0});
                            pushed = 1;
                            break;
                        }
                    }
                }
                if (!pushed) {
                    st[k] = 2;
                    order.push_back(k);
                    stack.pop_back();
                }
            }
        };
        for (int x : c.out) if (x >= base) pushnode(x - base);
        for (int x : c.d) if (x >= base) pushnode(x - base);
        reachTotal = (int)order.size();
    }
    useRuns = (!preferDFS && reachTotal > 0 && avgRun >= 6.0);

    std::vector<int> pos(G, -1);
    for (int i = 0; i < reachTotal; ++i) pos[order[i]] = i;
    std::vector<int> last(G, -1);
    for (int i = 0; i < reachTotal; ++i) {
        int k = order[i];
        int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
        for (int j = 0; j < n; ++j)
            if (xs[j] >= base) last[xs[j] - base] = i;
    }
    for (int x : c.d) if (x >= base) last[x - base] = reachTotal + 1;
    for (int x : c.out) if (x >= base) last[x - base] = reachTotal + 1;

    slotOfGate.assign(G, -1);
    const int R = useRuns ? 512 : RING_SLOTS;
    for (int i = 0; i < reachTotal; ++i) {
        int k = order[i];
        if (last[k] - i < R) slotOfGate[k] = B + (i % R);
    }

    std::vector<int> ref(G, 0);
    for (int k : order) {
        int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
        for (int j = 0; j < n; ++j)
            if (xs[j] >= base) ref[xs[j] - base]++;
    }
    for (int x : c.d) if (x >= base) ref[x - base]++;
    for (int x : c.out) if (x >= base) ref[x - base]++;

    std::vector<int> freeSpill;
    int spillUsed = 0;
    for (int i = 0; i < reachTotal; ++i) {
        int k = order[i];
        int xs[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2);
        for (int j = 0; j < n; ++j) {
            if (xs[j] >= base) {
                int u = xs[j] - base;
                if (--ref[u] == 0 && slotOfGate[u] >= B + R)
                    freeSpill.push_back(slotOfGate[u] - (B + R));
            }
        }
        if (slotOfGate[k] < 0) {
            int sl;
            if (!freeSpill.empty()) { sl = freeSpill.back(); freeSpill.pop_back(); }
            else sl = spillUsed++;
            slotOfGate[k] = B + R + sl;
        }
    }
    slotsUsed = R + spillUsed;
    needSnap = false;
    for (int f = 0; f < F; ++f)
        if (needFF[f] && c.d[f] >= 2 + I && c.d[f] < base) { needSnap = true; break; }
    needFFOut = std::move(needFF);
}

template <class InstT>
static void build_inst(const Circuit &c, const std::vector<int> &order,
                       const std::vector<int> &slotOfGate,
                       const std::vector<uint8_t> &needFF, bool useRuns,
                       int &PIOff, int &Const0Off, int &Const1Off,
                       int &StateOff, int &B,
                       std::vector<InstT> &inst,
                       std::vector<uint32_t> &dOff, std::vector<uint32_t> &outOff) {
    const int I = c.I, F = c.F;
    const int base = I + F + 2;
    StateOff = 0;
    PIOff = F;
    Const0Off = F + I;
    Const1Off = F + I + 1;
    B = F + I + 2; // slot 0 is at B

    auto offsetOf = [&](int sig) -> uint32_t {
        if (sig == 0) return (uint32_t)Const0Off;
        if (sig == 1) return (uint32_t)Const1Off;
        if (sig < 2 + I) return (uint32_t)(PIOff + (sig - 2));
        if (sig < base) return (uint32_t)(StateOff + (sig - (2 + I)));
        return (uint32_t)slotOfGate[sig - base];
    };

    inst.clear();
    inst.reserve(order.size());
    for (int k : order) {
        InstT g{};
        int t = c.type[k];
        if (t == 7) {
            g.a = offsetOf(c.in1[k]);
            g.b = offsetOf(c.in2[k]);
            g.c = offsetOf(c.in0[k]);
            g.op = 7;
        } else if (t == 6) {
            g.a = offsetOf(c.in0[k]);
            g.b = (uint16_t)Const0Off;
            g.c = (uint16_t)Const0Off;
            g.op = useRuns ? 6 : 5; // specialized NOT, or branchless XNOR(a,0)
        } else {
            g.a = offsetOf(c.in0[k]);
            g.b = offsetOf(c.in1[k]);
            g.c = (uint16_t)Const0Off;
            g.op = (uint8_t)t;
        }
        g.dst = (uint32_t)slotOfGate[k];
        inst.push_back(g);
    }
    dOff.resize(F);
    for (int f = 0; f < F; ++f)
        dOff[f] = needFF[f] ? offsetOf(c.d[f]) : 0;
    outOff.resize(c.O);
    for (int j = 0; j < c.O; ++j) outOff[j] = offsetOf(c.out[j]);
}

template <class InstT>
static void run_simulation(const Circuit &c, const std::vector<InstT> &inst,
                           const std::vector<uint32_t> &dOff,
                           const std::vector<uint32_t> &outOff,
                           int PIOff, int Const0Off, int Const1Off,
                           int memLen, bool needSnap,
                           const MaskSet *masks,
                           const std::vector<RunInfo> &runs, bool useRuns,
                           const std::vector<uint64_t> &hashes,
                           std::vector<uint64_t> &result) {
    const int I = c.I, F = c.F, O = c.O, M = c.M, T = c.T;
    const int chunks = (M + 255) / 256;
    result.assign(M, 0);
    int nthreads = omp_get_max_threads();
    if (nthreads > 8) nthreads = 8;
    if (nthreads > chunks) nthreads = chunks;
    if (nthreads < 1) nthreads = 1;

    #pragma omp parallel num_threads(nthreads)
    {
        const size_t bytes = (size_t)memLen * 32;
        __m256i *mem = (__m256i*)std::aligned_alloc(32, (bytes + 31) & ~(size_t)31);
        std::memset(mem, 0, bytes);
        // constants
        {
            uint64_t one[4] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
            std::memcpy(&mem[Const1Off], one, 32);
            uint64_t zero[4] = {0, 0, 0, 0};
            std::memcpy(&mem[Const0Off], zero, 32);
        }
        __m256i *snap = nullptr;
        if (needSnap) {
            snap = (__m256i*)std::aligned_alloc(32, (size_t)F * 32);
        }
        uint64_t *rng = (uint64_t*)std::aligned_alloc(32, 256 * sizeof(uint64_t));
        alignas(32) uint64_t prow[4][64];
        alignas(32) __m256i dig[64];
        std::memset(dig, 0, sizeof(dig));

        #pragma omp for schedule(static)
        for (int ch = 0; ch < chunks; ++ch) {
            std::memset(mem, 0, (size_t)F * 32);
            int m0 = ch * 256;
            for (int i = 0; i < 256; ++i)
                rng[i] = mix64(c.seed ^ (uint64_t)(m0 + i));
            std::memset(dig, 0, sizeof(dig));
            if (needSnap) {
                for (int f = 0; f < F; ++f) snap[f] = mem[f];
            }

            for (int t = 0; t < T; ++t) {
                // Generate PIs into bit-sliced form.
                for (int b = 0; b < 4; ++b) {
                    uint64_t *row = prow[b];
                    uint64_t *rs = rng + b * 64;
                    for (int j = 0; j < 64; ++j) row[j] = splitmix64_next(&rs[j]);
                    transpose64(row);
                }
                for (int i = 0; i < I; ++i) {
                    uint64_t cols[4];
                    cols[0] = prow[0][i];
                    cols[1] = prow[1][i];
                    cols[2] = prow[2][i];
                    cols[3] = prow[3][i];
                    __m256i v = _mm256_set_epi64x((long long)cols[3], (long long)cols[2],
                                                  (long long)cols[1], (long long)cols[0]);
                    mem[PIOff + i] = v;
                }

                if (useRuns) eval_runs(inst.data(), runs.data(), runs.size(), mem);
                else eval_gates(inst.data(), inst.size(), mem, masks);

                // Accumulate output digests.
                for (int j = 0; j < O; ++j) {
                    uint64_t h = hashes[(size_t)t * O + j];
                    if (!h) continue;
                    __m256i ov = mem[outOff[j]];
                    uint64_t x = h;
                    while (x) {
                        int bit = __builtin_ctzll(x);
                        dig[bit] = _mm256_xor_si256(dig[bit], ov);
                        x &= x - 1;
                    }
                }

                // Update flip-flop states.
                if (needSnap) {
                    for (int f = 0; f < F; ++f) {
                        uint32_t s = dOff[f];
                        mem[f] = (s < (uint32_t)F) ? snap[s] : mem[s];
                    }
                    for (int f = 0; f < F; ++f) snap[f] = mem[f];
                } else {
                    for (int f = 0; f < F; ++f) mem[f] = mem[dOff[f]];
                }
            }

            // Convert transposed digest vectors back to per-stimulus hashes.
            const uint64_t (*dw)[4] = reinterpret_cast<const uint64_t (*)[4]>(dig);
            for (int w = 0; w < 4; ++w) {
                uint64_t A[64];
                for (int b = 0; b < 64; ++b) A[b] = dw[b][w];
                transpose64(A);
                int base_m = m0 + w * 64;
                int lim = M - base_m;
                if (lim > 64) lim = 64;
                for (int m = 0; m < lim; ++m) result[base_m + m] = A[m];
            }
        }

        std::free(rng);
        if (snap) std::free(snap);
        std::free(mem);
    }
}

std::vector<uint64_t> simulate(const Circuit &c) {
    // Prepare static masks for the 6 two-input operations.
    static MaskSet masks[6];
    static bool masks_init = false;
    if (!masks_init) {
        static const int cx_tab[6] = {0, 1, 1, 0, 1, 1};
        static const int c3_tab[6] = {1, 1, 0, 1, 1, 0};
        static const int c0_tab[6] = {0, 0, 0, 1, 1, 1};
        for (int op = 0; op < 6; ++op) {
            uint64_t vx[4], v3[4], v0[4];
            uint64_t mx = cx_tab[op] ? ~0ULL : 0ULL;
            uint64_t m3 = c3_tab[op] ? ~0ULL : 0ULL;
            uint64_t m0 = c0_tab[op] ? ~0ULL : 0ULL;
            for (int i = 0; i < 4; ++i) { vx[i] = mx; v3[i] = m3; v0[i] = m0; }
            masks[op].cx = _mm256_loadu_si256((const __m256i*)vx);
            masks[op].c3 = _mm256_loadu_si256((const __m256i*)v3);
            masks[op].c0 = _mm256_loadu_si256((const __m256i*)v0);
        }
        masks_init = true;
    }

    std::vector<int> order, slotOfGate;
    int slotsUsed = 0;
    bool needSnap = false, useRuns = false;
    std::vector<uint8_t> needFF;
    prepare(c, order, slotOfGate, slotsUsed, needSnap, useRuns, needFF);

    int PIOff, Const0Off, Const1Off, StateOff, B;
    const int memLen = (c.F + c.I + 2) + slotsUsed;
    const bool fits16 = memLen <= 65535;

    std::vector<uint64_t> hashes((size_t)c.T * c.O);
    for (int t = 0; t < c.T; ++t)
        for (int j = 0; j < c.O; ++j)
            hashes[(size_t)t * c.O + j] = mix64((uint64_t)t * (uint64_t)c.O + (uint64_t)j);

    std::vector<uint64_t> result;
    if (fits16) {
        std::vector<Inst16> inst;
        std::vector<uint32_t> dOff, outOff;
        build_inst(c, order, slotOfGate, needFF, useRuns, PIOff, Const0Off, Const1Off, StateOff, B, inst, dOff, outOff);
        std::vector<RunInfo> runs;
        if (useRuns) {
            for (size_t i = 0; i < inst.size(); ) {
                size_t j = i + 1;
                while (j < inst.size() && inst[j].op == inst[i].op) ++j;
                runs.push_back({(uint32_t)i, (uint32_t)(j - i), inst[i].op});
                i = j;
            }
        }
        run_simulation(c, inst, dOff, outOff, PIOff, Const0Off, Const1Off,
                       memLen, needSnap, masks, runs, useRuns, hashes, result);
    } else {
        std::vector<Inst32> inst;
        std::vector<uint32_t> dOff, outOff;
        build_inst(c, order, slotOfGate, needFF, useRuns, PIOff, Const0Off, Const1Off, StateOff, B, inst, dOff, outOff);
        std::vector<RunInfo> runs;
        if (useRuns) {
            for (size_t i = 0; i < inst.size(); ) {
                size_t j = i + 1;
                while (j < inst.size() && inst[j].op == inst[i].op) ++j;
                runs.push_back({(uint32_t)i, (uint32_t)(j - i), inst[i].op});
                i = j;
            }
        }
        run_simulation(c, inst, dOff, outOff, PIOff, Const0Off, Const1Off,
                       memLen, needSnap, masks, runs, useRuns, hashes, result);
    }
    return result;
}
