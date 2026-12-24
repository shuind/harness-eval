#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <queue>
#include <climits>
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
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t sm_next(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline void transpose64(uint64_t* A) {
    int j, k;
    uint64_t m, t;
    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (k = 0; k < 64; k = (k + j + 1) & ~j) {
            t = (A[k] ^ (A[k + j] >> j)) & m;
            A[k] ^= t;
            A[k + j] ^= t << j;
        }
    }
}

enum { K_LEAF = 0, K_AND = 1, K_OR = 2, K_XOR = 3, K_ANDN = 4, K_ANDN2 = 5, K_MUX = 6, K_MUXA = 7, K_MUXB = 8 };
enum { T_AND = 0, T_OR = 1, T_XOR = 2, T_NAND = 3, T_NOR = 4, T_XNOR = 5, T_NOT = 6, T_MUX = 7 };

struct VRef { int node; uint8_t pol; };

struct Builder {
    int I, F, G;
    int baseFF, baseGate;
    std::vector<int> sigNode;
    std::vector<uint8_t> sigPol;
    std::vector<uint8_t> kind;
    std::vector<int> na, nb, nc;
    int baseNode;
    bool expandMux;

    inline VRef getRef(int sig) { return { sigNode[sig], sigPol[sig] }; }
    inline int addNode(int k, int a, int b, int c) {
        int id = (int)kind.size();
        kind.push_back((uint8_t)k); na.push_back(a); nb.push_back(b); nc.push_back(c);
        return id;
    }
    VRef makeBinary(int t, VRef a, VRef b) {
        if (a.node == 0) {
            int c = a.pol;
            switch (t) {
                case T_AND:  return c ? b : VRef{0, 0};
                case T_OR:   return c ? VRef{0, 1} : b;
                case T_XOR:  return c ? VRef{b.node, (uint8_t)(b.pol ^ 1)} : b;
                case T_NAND: return c ? VRef{b.node, (uint8_t)(b.pol ^ 1)} : VRef{0, 1};
                case T_NOR:  return c ? VRef{0, 0} : VRef{b.node, (uint8_t)(b.pol ^ 1)};
                default:     return c ? b : VRef{b.node, (uint8_t)(b.pol ^ 1)};
            }
        }
        if (b.node == 0) {
            int c = b.pol;
            switch (t) {
                case T_AND:  return c ? a : VRef{0, 0};
                case T_OR:   return c ? VRef{0, 1} : a;
                case T_XOR:  return c ? VRef{a.node, (uint8_t)(a.pol ^ 1)} : a;
                case T_NAND: return c ? VRef{a.node, (uint8_t)(a.pol ^ 1)} : VRef{0, 1};
                case T_NOR:  return c ? VRef{0, 0} : VRef{a.node, (uint8_t)(a.pol ^ 1)};
                default:     return c ? a : VRef{a.node, (uint8_t)(a.pol ^ 1)};
            }
        }
        if (a.node == b.node) {
            if (a.pol == b.pol) {
                switch (t) {
                    case T_AND: case T_OR: return a;
                    case T_XOR: return VRef{0, 0};
                    case T_NAND: case T_NOR: return VRef{a.node, (uint8_t)(a.pol ^ 1)};
                    default: return VRef{0, 1};
                }
            } else {
                switch (t) {
                    case T_AND: case T_NOR: return VRef{0, 0};
                    case T_NAND: return VRef{0, 1};
                    case T_OR: case T_XOR: return VRef{0, 1};
                    default: return VRef{0, 0};
                }
            }
        }
        if (t == T_XOR || t == T_XNOR) {
            int id = addNode(K_XOR, a.node, b.node, 0);
            return VRef{id, (uint8_t)(a.pol ^ b.pol ^ (t == T_XNOR ? 1 : 0))};
        }
        bool isAnd = (t == T_AND || t == T_NAND);
        bool inv = (t == T_NAND || t == T_NOR);
        int pa = a.pol, pb = b.pol;
        int k, po;
        if (isAnd) {
            if (pa == 0 && pb == 0) { k = K_AND; po = 0; }
            else if (pa == 1 && pb == 0) { k = K_ANDN; po = 0; }
            else if (pa == 0 && pb == 1) { k = K_ANDN2; po = 0; }
            else { k = K_OR; po = 1; }
        } else {
            if (pa == 0 && pb == 0) { k = K_OR; po = 0; }
            else if (pa == 1 && pb == 0) { k = K_ANDN2; po = 1; }
            else if (pa == 0 && pb == 1) { k = K_ANDN; po = 1; }
            else { k = K_AND; po = 1; }
        }
        po ^= (inv ? 1 : 0);
        int id = addNode(k, a.node, b.node, 0);
        return VRef{id, (uint8_t)po};
    }
    VRef makeMux(VRef s, VRef a, VRef b) {
        if (s.node == 0) return s.pol ? b : a;
        if (a.node == b.node && a.pol == b.pol) return a;
        if (s.pol) { std::swap(a, b); s.pol = 0; }
        if (a.node == b.node && a.pol != b.pol) {
            int id = addNode(K_XOR, a.node, s.node, 0);
            return VRef{id, a.pol};
        }
        if (expandMux) {
            VRef t = makeBinary(T_XOR, a, b);
            VRef u = makeBinary(T_AND, s, t);
            return makeBinary(T_XOR, a, u);
        }
        if (a.pol == b.pol) {
            int id = addNode(K_MUX, a.node, b.node, s.node);
            return VRef{id, a.pol};
        } else if (a.pol == 1) {
            int id = addNode(K_MUXA, a.node, b.node, s.node);
            return VRef{id, 0};
        } else {
            int id = addNode(K_MUXB, a.node, b.node, s.node);
            return VRef{id, 0};
        }
    }
};

struct Run { uint8_t kind; uint32_t start, len; };
struct Ref { int slot; uint8_t inv; };
struct BG2 { uint32_t a, b, d; };
struct BG3 { uint32_t s, a, b, d; };
struct BLG { uint32_t a, b, d; uint8_t m, n, pad0, pad1; };

struct Engine {
    int I = 0, F = 0, O = 0, T = 0, M = 0;
    uint64_t seed = 0;
    int baseNode = 0;
    std::vector<uint8_t> kind;
    std::vector<int> na, nb, nc;
    std::vector<int> execOrder;
    std::vector<int> nodeSlot;
    std::vector<int> depth;
    std::vector<Run> runs;
    int slotBase = 0;
    int nSlots = 0;
    bool branchless = false;
    std::vector<Ref> ffRef, outRef;
    std::vector<int> ffNode, outNode;
    std::vector<int> dbgSigNode; std::vector<uint8_t> dbgSigPol;
    std::vector<uint8_t> ffPol, outPol;
    std::vector<BG2> binProg;
    std::vector<BG3> muxProg;
    std::vector<BLG> blProg;
};

static void buildEngine(const Circuit& c, Engine& E, bool expandMux, bool forceBranchless) {
    int I = c.I, F = c.F, G = c.G, O = c.O;
    int baseFF = 2 + I;
    int baseGate = baseFF + F;
    Builder B;
    B.I = I; B.F = F; B.G = G;
    B.baseFF = baseFF; B.baseGate = baseGate;
    B.expandMux = expandMux;
    B.sigNode.assign(baseGate + G, 0);
    B.sigPol.assign(baseGate + G, 0);
    for (int i = 0; i < 1 + I + F; i++) { B.kind.push_back(K_LEAF); B.na.push_back(-1); B.nb.push_back(-1); B.nc.push_back(-1); }
    B.baseNode = (int)B.kind.size();
    B.sigNode[0] = 0; B.sigPol[0] = 0;
    B.sigNode[1] = 0; B.sigPol[1] = 1;
    for (int i = 0; i < I; i++) { B.sigNode[2 + i] = 1 + i; B.sigPol[2 + i] = 0; }
    for (int f = 0; f < F; f++) { B.sigNode[baseFF + f] = 1 + I + f; B.sigPol[baseFF + f] = 0; }

    std::vector<uint8_t> state(G, 0);
    std::vector<int> order; order.reserve(G);
    std::vector<int> stack; stack.reserve(G);
    auto pushRoot = [&](int sig) {
        if (sig < baseGate) return;
        int r = sig - baseGate;
        if (state[r] == 2) return;
        stack.push_back(r);
        while (!stack.empty()) {
            int k = stack.back();
            if (state[k] == 0) {
                state[k] = 1;
                int n = (c.type[k] == T_NOT) ? 1 : (c.type[k] == T_MUX ? 3 : 2);
                int ks[3] = { c.in0[k], c.in1[k], c.in2[k] };
                for (int j = 0; j < n; j++) {
                    int s = ks[j];
                    if (s >= baseGate) {
                        int u = s - baseGate;
                        if (state[u] == 0) { stack.push_back(u); }
                    }
                }
            } else if (state[k] == 1) {
                state[k] = 2;
                order.push_back(k);
                stack.pop_back();
            } else stack.pop_back();
        }
    };
    for (int f = 0; f < F; f++) pushRoot(c.d[f]);
    for (int j = 0; j < O; j++) pushRoot(c.out[j]);

    for (int k : order) {
        int t = c.type[k];
        VRef r;
        if (t == T_NOT) {
            VRef a = B.getRef(c.in0[k]);
            r = VRef{a.node, (uint8_t)(a.pol ^ 1)};
        } else if (t == T_MUX) {
            VRef s = B.getRef(c.in0[k]), a = B.getRef(c.in1[k]), b = B.getRef(c.in2[k]);
            r = B.makeMux(s, a, b);
        } else {
            VRef a = B.getRef(c.in0[k]), b = B.getRef(c.in1[k]);
            r = B.makeBinary(t, a, b);
        }
        B.sigNode[baseGate + k] = r.node;
        B.sigPol[baseGate + k] = r.pol;
    }

    int totalNodes = (int)B.kind.size();
    int nGateNodes = totalNodes - B.baseNode;
    std::vector<uint8_t> needed(totalNodes, 0);
    std::vector<int> stk;
    for (int f = 0; f < F; f++) {
        int nd = B.sigNode[c.d[f]];
        if (nd >= B.baseNode && !needed[nd]) { needed[nd] = 1; stk.push_back(nd); }
    }
    for (int j = 0; j < O; j++) {
        int nd = B.sigNode[c.out[j]];
        if (nd >= B.baseNode && !needed[nd]) { needed[nd] = 1; stk.push_back(nd); }
    }
    auto isMuxKind = [](int k) { return k == K_MUX || k == K_MUXA || k == K_MUXB; };
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        int cnt = isMuxKind(B.kind[u]) ? 3 : 2;
        int ops[3] = { B.na[u], B.nb[u], B.nc[u] };
        for (int j = 0; j < cnt; j++) {
            int v = ops[j];
            if (v >= B.baseNode && !needed[v]) { needed[v] = 1; stk.push_back(v); }
        }
    }
    std::vector<int> rem(totalNodes, 0);
    std::vector<std::vector<int>> cons(totalNodes);
    for (int u = B.baseNode; u < totalNodes; u++) {
        if (!needed[u]) continue;
        int cnt = isMuxKind(B.kind[u]) ? 3 : 2;
        int ops[3] = { B.na[u], B.nb[u], B.nc[u] };
        for (int j = 0; j < cnt; j++) {
            int v = ops[j];
            if (v >= B.baseNode) { rem[u]++; cons[v].push_back(u); }
        }
    }
    const int NK = 9;
    std::vector<int> rcmRank(totalNodes, 0);
    // cheap priority: node id (DFS/topological creation order) for batch mode
    for (int u = B.baseNode; u < totalNodes; u++) rcmRank[u] = u;
    if (forceBranchless) {
        std::vector<float> av(totalNodes, 0.f);
        for (int u = B.baseNode; u < totalNodes; u++) {
            if (!needed[u]) continue;
            int cnt = (B.kind[u] == K_MUX || B.kind[u] == K_MUXA || B.kind[u] == K_MUXB) ? 3 : 2;
            int ops[3] = { B.na[u], B.nb[u], B.nc[u] };
            float s = 0; int c = 0;
            for (int j = 0; j < cnt; j++) { int v = ops[j]; if (v >= B.baseNode) { s += av[v]; c++; } }
            av[u] = c ? s / c + 1.0f : 0.f;
        }
        std::vector<int> idx;
        idx.reserve(nGateNodes);
        for (int u = B.baseNode; u < totalNodes; u++) if (needed[u]) idx.push_back(u);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return av[a] != av[b] ? av[a] < av[b] : a < b; });
        for (int i = 0; i < (int)idx.size(); i++) rcmRank[idx[i]] = i;
    }
    E.kind = std::move(B.kind);
    E.na = std::move(B.na); E.nb = std::move(B.nb); E.nc = std::move(B.nc);
    E.baseNode = B.baseNode;
    E.execOrder.clear();
    E.runs.clear();
    if (forceBranchless) {
        // pure locality order: single heap by RCM rank
        E.branchless = true;
        typedef std::pair<int,int> PK;
        std::priority_queue<PK, std::vector<PK>, std::greater<PK>> pq;
        for (int u = B.baseNode; u < totalNodes; u++)
            if (needed[u] && rem[u] == 0) pq.push({rcmRank[u], u});
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop();
            E.execOrder.push_back(u);
            for (int v : cons[u]) if (--rem[v] == 0) pq.push({rcmRank[v], v});
        }
        E.runs.clear();
    } else {
        // batch scheduler: within RCM locality window, group by kind
        typedef std::pair<int,int> PK;
        std::priority_queue<PK, std::vector<PK>, std::greater<PK>> pq[NK];
        for (int u = B.baseNode; u < totalNodes; u++)
            if (needed[u] && rem[u] == 0) pq[E.kind[u]].push({rcmRank[u], u});
        while (true) {
            int best = -1, bestp = INT_MAX;
            for (int k = 1; k < NK; k++) if (!pq[k].empty() && pq[k].top().first < bestp) { best = k; bestp = pq[k].top().first; }
            if (best < 0) break;
            uint32_t rstart = (uint32_t)E.execOrder.size();
            while (!pq[best].empty() && pq[best].top().first <= bestp + 1000000000) {
                int u = pq[best].top().second; pq[best].pop();
                E.execOrder.push_back(u);
                for (int v : cons[u]) if (--rem[v] == 0) pq[E.kind[v]].push({rcmRank[v], v});
            }
            Run r; r.kind = (uint8_t)best; r.start = rstart; r.len = (uint32_t)E.execOrder.size() - rstart;
            E.runs.push_back(r);
        }
        double avgRun = E.runs.empty() ? 1e9 : (double)E.execOrder.size() / (double)E.runs.size();
        E.branchless = (avgRun < 8.0);
    }
    int nExec = (int)E.execOrder.size();
    std::vector<int> nodeSlot(totalNodes, 0);
    for (int u = 0; u <= I + F; u++) nodeSlot[u] = u;
    int slotBase = I + F + 1;
    std::vector<int> lastUse(totalNodes, -1);
    for (int i = 0; i < nExec; i++) {
        int u = E.execOrder[i];
        int cnt = isMuxKind(E.kind[u]) ? 3 : 2;
        int ops[3] = { E.na[u], E.nb[u], E.nc[u] };
        for (int j = 0; j < cnt; j++) {
            int v = ops[j];
            if (v >= E.baseNode) lastUse[v] = std::max(lastUse[v], i);
        }
    }
    for (int f = 0; f < F; f++) {
        int nd = B.sigNode[c.d[f]];
        if (nd >= E.baseNode) lastUse[nd] = std::max(lastUse[nd], nExec);
    }
    for (int j = 0; j < O; j++) {
        int nd = B.sigNode[c.out[j]];
        if (nd >= E.baseNode) lastUse[nd] = std::max(lastUse[nd], nExec);
    }
    std::vector<std::vector<int>> releaseAt(nExec + 2);
    std::vector<int> freeSlots;
    int maxSlot = slotBase - 1;
    for (int i = 0; i < nExec; i++) {
        for (int s : releaseAt[i]) freeSlots.push_back(s);
        int u = E.execOrder[i];
        int s;
        if (!freeSlots.empty()) { s = freeSlots.back(); freeSlots.pop_back(); }
        else s = ++maxSlot;
        nodeSlot[u] = s;
        int L = lastUse[u];
        if (L < 0) L = i;
        if (L + 1 <= nExec) releaseAt[L + 1].push_back(s);
    }
    E.slotBase = slotBase;
    E.nSlots = maxSlot + 1;
    E.I = I; E.F = F; E.O = O; E.T = c.T; E.M = c.M; E.seed = c.seed;
    E.nodeSlot = nodeSlot;
    E.dbgSigNode = B.sigNode; E.dbgSigPol = B.sigPol;
    E.ffRef.resize(F); E.ffNode.resize(F); E.ffPol.resize(F);
    for (int f = 0; f < F; f++) {
        E.ffRef[f].slot = nodeSlot[B.sigNode[c.d[f]]] * 32;
        E.ffRef[f].inv = B.sigPol[c.d[f]];
        E.ffNode[f] = B.sigNode[c.d[f]]; E.ffPol[f] = B.sigPol[c.d[f]];
    }
    E.outRef.resize(O); E.outNode.resize(O); E.outPol.resize(O);
    for (int j = 0; j < O; j++) {
        E.outRef[j].slot = nodeSlot[B.sigNode[c.out[j]]] * 32;
        E.outRef[j].inv = B.sigPol[c.out[j]];
        E.outNode[j] = B.sigNode[c.out[j]]; E.outPol[j] = B.sigPol[c.out[j]];
    }
}

static void runChunk(const Engine& E, int chunk, int M, uint64_t* Hout, const uint64_t* K) {
    const int I = E.I, F = E.F, O = E.O, T = E.T;
    size_t bufsz = (size_t)E.nSlots * 32;
    uint8_t* buf = (uint8_t*)aligned_alloc(64, (bufsz + 63) & ~(size_t)63);
    memset(buf, 0, bufsz);
    int baseSim = chunk * 256;
    uint64_t st[4][64];
    for (int w = 0; w < 4; w++)
        for (int i = 0; i < 64; i++)
            st[w][i] = mix64(E.seed ^ (uint64_t)(baseSim + w * 64 + (63 - i)));
    uint64_t Hloc[256];
    memset(Hloc, 0, sizeof(Hloc));
    // last word mask for partial chunk
    int rem = M - baseSim;
    if (rem > 256) rem = 256;
    uint64_t lastmask[4];
    for (int w = 0; w < 4; w++) {
        int bits = rem - w * 64;
        if (bits <= 0) lastmask[w] = 0;
        else if (bits >= 64) lastmask[w] = ~0ULL;
        else lastmask[w] = (1ULL << bits) - 1;
    }
    // FF temp
    uint64_t* tmp = (uint64_t*)aligned_alloc(64, (size_t)F * 32 + 64);
    const __m256i ones = _mm256_set1_epi64x(-1);
    const uint64_t* Kt = K;
    if (I > 64) { /* not expected */ }
    for (int t = 0; t < T; t++) {
        // generate PIs
        for (int w = 0; w < 4; w++) {
            uint64_t r[64];
            for (int i = 0; i < 64; i++) r[i] = sm_next(&st[w][i]);
            transpose64(r);
            for (int i = 0; i < I; i++) {
                ((uint64_t*)(buf + (size_t)(1 + i) * 32))[w] = r[63 - i];
            }
        }
        // run gates
        if (!E.branchless) {
            for (const Run& rn : E.runs) {
                int kind = rn.kind;
                if (kind == K_MUX || kind == K_MUXA || kind == K_MUXB) {
                    const BG3* __restrict__ p = E.muxProg.data() + rn.start;
                    uint8_t* __restrict__ bb = buf;
                    uint32_t n = rn.len;
                    if (kind == K_MUX) {
                        for (uint32_t i = 0; i < n; i++) {
                            if (i + 24 < n) { _mm_prefetch((const char*)(bb + p[i+24].a), _MM_HINT_T0); _mm_prefetch((const char*)(bb + p[i+24].b), _MM_HINT_T0); }
                            __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                            __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                            __m256i S = _mm256_load_si256((const __m256i*)(bb + p[i].s));
                            __m256i R = _mm256_or_si256(_mm256_andnot_si256(S, A), _mm256_and_si256(B, S));
                            _mm256_store_si256((__m256i*)(bb + p[i].d), R);
                        }
                    } else if (kind == K_MUXB) {
                        for (uint32_t i = 0; i < n; i++) {
                            if (i + 24 < n) { _mm_prefetch((const char*)(bb + p[i+24].a), _MM_HINT_T0); _mm_prefetch((const char*)(bb + p[i+24].b), _MM_HINT_T0); }
                            __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                            __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                            __m256i S = _mm256_load_si256((const __m256i*)(bb + p[i].s));
                            __m256i R = _mm256_or_si256(_mm256_andnot_si256(S, A), _mm256_andnot_si256(B, S));
                            _mm256_store_si256((__m256i*)(bb + p[i].d), R);
                        }
                    } else {
                        for (uint32_t i = 0; i < n; i++) {
                            if (i + 24 < n) { _mm_prefetch((const char*)(bb + p[i+24].a), _MM_HINT_T0); _mm_prefetch((const char*)(bb + p[i+24].b), _MM_HINT_T0); }
                            __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                            __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                            __m256i S = _mm256_load_si256((const __m256i*)(bb + p[i].s));
                            __m256i T0 = _mm256_or_si256(A, S);
                            __m256i T1 = _mm256_xor_si256(T0, ones);
                            __m256i R = _mm256_or_si256(T1, _mm256_and_si256(B, S));
                            _mm256_store_si256((__m256i*)(bb + p[i].d), R);
                        }
                    }
                } else {
                    const BG2* __restrict__ p = E.binProg.data() + rn.start;
                    uint8_t* __restrict__ bb = buf;
                    uint32_t n = rn.len;
                    switch (kind) {
                        case K_AND:
                            for (uint32_t i = 0; i < n; i++) {
                                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                                _mm256_store_si256((__m256i*)(bb + p[i].d), _mm256_and_si256(A, B));
                            }
                            break;
                        case K_OR:
                            for (uint32_t i = 0; i < n; i++) {
                                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                                _mm256_store_si256((__m256i*)(bb + p[i].d), _mm256_or_si256(A, B));
                            }
                            break;
                        case K_XOR:
                            for (uint32_t i = 0; i < n; i++) {
                                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                                _mm256_store_si256((__m256i*)(bb + p[i].d), _mm256_xor_si256(A, B));
                            }
                            break;
                        case K_ANDN:
                            for (uint32_t i = 0; i < n; i++) {
                                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                                _mm256_store_si256((__m256i*)(bb + p[i].d), _mm256_andnot_si256(A, B));
                            }
                            break;
                        case K_ANDN2:
                            for (uint32_t i = 0; i < n; i++) {
                                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                                _mm256_store_si256((__m256i*)(bb + p[i].d), _mm256_and_si256(A, _mm256_xor_si256(B, ones)));
                            }
                            break;
                    }
                }
            }
        } else {
            const BLG* __restrict__ p = E.blProg.data();
            uint8_t* __restrict__ bb = buf;
            uint32_t n = (uint32_t)E.blProg.size();
            for (uint32_t i = 0; i < n; i++) {
                if (i + 24 < n) {
                    _mm_prefetch((const char*)(bb + p[i + 24].a), _MM_HINT_T0);
                    _mm_prefetch((const char*)(bb + p[i + 24].b), _MM_HINT_T0);
                }
                __m256i A = _mm256_load_si256((const __m256i*)(bb + p[i].a));
                __m256i B = _mm256_load_si256((const __m256i*)(bb + p[i].b));
                __m256i Mv = _mm256_set1_epi8((char)p[i].m);
                __m256i Nv = _mm256_set1_epi8((char)p[i].n);
                __m256i T1 = _mm256_xor_si256(A, B);
                __m256i T2 = _mm256_and_si256(T1, Nv);
                __m256i T3 = _mm256_xor_si256(B, Mv);
                __m256i T4 = _mm256_and_si256(T3, A);
                __m256i R = _mm256_or_si256(T2, T4);
                _mm256_store_si256((__m256i*)(bb + p[i].d), R);
            }
        }
        // outputs
        const uint64_t* Krow = Kt + (size_t)t * O;
        if (O > 0) {
            for (int j = 0; j < O; j++) {
                uint64_t k = Krow[j];
                const uint64_t* src = (const uint64_t*)(buf + E.outRef[j].slot);
                uint64_t x = E.outRef[j].inv ? ~0ULL : 0ULL;
                for (int w = 0; w < 4; w++) {
                    uint64_t v = src[w] ^ x;
                    if (rem < 256) v &= lastmask[w];
                    while (v) {
                        int b = __builtin_ctzll(v);
                        Hloc[w * 64 + b] ^= k;
                        v &= v - 1;
                    }
                }
            }
        }
        // FF update
        if (F > 0) {
            for (int f = 0; f < F; f++) {
                __m256i V = _mm256_load_si256((const __m256i*)(buf + E.ffRef[f].slot));
                if (E.ffRef[f].inv) V = _mm256_xor_si256(V, ones);
                _mm256_store_si256((__m256i*)(tmp + (size_t)f * 4), V);
            }
            memcpy(buf + (size_t)(1 + I) * 32, tmp, (size_t)F * 32);
        }
    }
    int nout = rem > 0 ? rem : 0;
    for (int i = 0; i < nout; i++) Hout[baseSim + i] = Hloc[i];
    free(buf); free(tmp);
}

std::vector<uint64_t> simulate(const Circuit& c) {
    Engine E;
    buildEngine(c, E, false, false);
    if (E.branchless) {
        buildEngine(c, E, true, true);
    }
    int nExec = (int)E.execOrder.size();
    E.binProg.clear(); E.muxProg.clear(); E.blProg.clear();
    if (!E.branchless) {
        E.binProg.reserve(nExec); E.muxProg.reserve(nExec);
        for (auto& rn : E.runs) {
            bool isMux = (rn.kind == K_MUX || rn.kind == K_MUXA || rn.kind == K_MUXB);
            uint32_t startIdx = (uint32_t)(isMux ? E.muxProg.size() : E.binProg.size());
            for (uint32_t i = 0; i < rn.len; i++) {
                int u = E.execOrder[rn.start + i];
                uint32_t sa = (uint32_t)E.nodeSlot[E.na[u]] * 32;
                uint32_t sb = (uint32_t)E.nodeSlot[E.nb[u]] * 32;
                uint32_t sd = (uint32_t)E.nodeSlot[u] * 32;
                if (isMux) E.muxProg.push_back({(uint32_t)E.nodeSlot[E.nc[u]] * 32, sa, sb, sd});
                else E.binProg.push_back({sa, sb, sd});
            }
            rn.start = startIdx;
        }
    } else {
        E.blProg.reserve(nExec);
        for (int u : E.execOrder) {
            uint32_t sa = (uint32_t)E.nodeSlot[E.na[u]] * 32;
            uint32_t sb = (uint32_t)E.nodeSlot[E.nb[u]] * 32;
            uint32_t sd = (uint32_t)E.nodeSlot[u] * 32;
            uint32_t m = 0, n = 0;
            switch (E.kind[u]) {
                case K_AND: m = 0; n = 0; break;
                case K_OR:  m = 0; n = ~0u; break;
                case K_XOR: m = ~0u; n = ~0u; break;
                case K_ANDN: { uint32_t t = sa; sa = sb; sb = t; m = ~0u; n = 0; break; }
                case K_ANDN2: m = ~0u; n = 0; break;
                default: break;
            }
            E.blProg.push_back({sa, sb, sd, (uint8_t)m, (uint8_t)n, 0, 0});
        }
    }
    int T = c.T, O = c.O;
    std::vector<uint64_t> Kv((size_t)T * O);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < O; j++)
            Kv[(size_t)t * O + j] = mix64((uint64_t)((size_t)t * O + j));
    std::vector<uint64_t> H(c.M, 0);
    int nchunks = (c.M + 255) / 256;
    int nth = nchunks < 8 ? nchunks : 8;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
    for (int ch = 0; ch < nchunks; ch++) {
        runChunk(E, ch, c.M, H.data(), Kv.data());
    }
    return H;
}
