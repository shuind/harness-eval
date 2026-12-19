#pragma GCC optimize("O3,unroll-loops")
#include <cstdint>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <queue>
#include <omp.h>
#include <immintrin.h>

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
static inline uint64_t sm_next(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline void transpose64(uint64_t a[64]) {
    int j, k; uint64_t m, t;
    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j = j >> 1, m = m ^ (m << j)) {
        for (k = 0; k < 64; k = (k + j + 1) & ~j) {
            t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
    }
}

alignas(64) static const uint64_t MX32[8][4] = {
 {0,0,0,0},{~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},
 {0,0,0,0},{~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},{0,0,0,0},{0,0,0,0}};
alignas(64) static const uint64_t MA32[8][4] = {
 {~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},{0,0,0,0},
 {~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
alignas(64) static const uint64_t MN32[8][4] = {
 {0,0,0,0},{0,0,0,0},{0,0,0,0},
 {~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},{~0ULL,~0ULL,~0ULL,~0ULL},{0,0,0,0},{0,0,0,0}};

struct Inst { uint32_t w0, w1, w2, w3; }; // w0: type<<24 | a_off; w1=b_off; w2=c_off; w3=out_off

// Build an order. mode 0: kahn fifo. mode 1: height desc. mode 2: reverse kahn fifo reversed.
static std::vector<int> build_order(const Circuit& c, int mode) {
    int G = c.G, gsig0 = c.I + c.F + 2;
    auto isgate = [&](int s) { return s >= gsig0; };
    std::vector<int> indeg(G, 0), outdeg(G, 0), cnt(G + 1, 0);
    for (int k = 0; k < G; k++) {
        int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = (c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2));
        for (int i = 0; i < n; i++) if (isgate(ins[i])) { indeg[k]++; outdeg[ins[i]-gsig0]++; cnt[ins[i]-gsig0+1]++; }
    }
    for (int i = 0; i < G; i++) cnt[i + 1] += cnt[i];
    std::vector<int> adj(cnt[G]);
    { std::vector<int> cur(cnt.begin(), cnt.end() - 1);
      for (int k = 0; k < G; k++) {
        int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = (c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2));
        for (int i = 0; i < n; i++) if (isgate(ins[i])) { int u = ins[i]-gsig0; adj[cur[u]++] = k; }
      }
    }
    std::vector<int> order; order.reserve(G);
    if (mode == 0) {
        std::vector<int> q; for (int k=0;k<G;k++) if(!indeg[k]) q.push_back(k);
        size_t qh=0; while(qh<q.size()){int u=q[qh++];order.push_back(u);for(int e=cnt[u];e<cnt[u+1];e++){int v=adj[e];if(--indeg[v]==0)q.push_back(v);}}
    } else if (mode == 1) {
        // DFS topological postorder from sinks (inputs before consumers)
        std::vector<char> state(G, 0);
        order.reserve(G);
        for (int s0 = 0; s0 < G; s0++) {
            if (outdeg[s0] != 0 || state[s0]) continue;
            std::vector<std::pair<int,int>> stk;
            stk.push_back({s0, 0}); state[s0] = 1;
            while (!stk.empty()) {
                int u = stk.back().first;
                int idx = stk.back().second;
                int ins[3] = {c.in0[u], c.in1[u], c.in2[u]};
                int n = (c.type[u] == 6 ? 1 : (c.type[u] == 7 ? 3 : 2));
                if (idx < n) {
                    stk.back().second = idx + 1;
                    int sig = ins[idx];
                    if (isgate(sig)) {
                        int v = sig - gsig0;
                        if (!state[v]) { state[v] = 1; stk.push_back({v, 0}); }
                    }
                } else {
                    order.push_back(u);
                    stk.pop_back();
                }
            }
        }
        for (int k = 0; k < G; k++) if (!state[k]) order.push_back(k);
    } else {
        // reverse kahn fifo, then reverse
        std::vector<int> rem = outdeg; std::queue<int> q;
        for(int k=0;k<G;k++) if(!rem[k]) q.push(k);
        while(!q.empty()){int u=q.front();q.pop();order.push_back(u);
            // need reverse adjacency
            break;
        }
        // fallback mode0
        order.clear();
        std::vector<int> indeg2(G,0); for(int k=0;k<G;k++){int ins[3]={c.in0[k],c.in1[k],c.in2[k]};int n=(c.type[k]==6?1:(c.type[k]==7?3:2));for(int i=0;i<n;i++)if(isgate(ins[i]))indeg2[k]++;}
        std::vector<int> q3; for(int k=0;k<G;k++) if(!indeg2[k])q3.push_back(k); size_t qh=0;
        while(qh<q3.size()){int u=q3[qh++];order.push_back(u);for(int e=cnt[u];e<cnt[u+1];e++){int v=adj[e];if(--indeg2[v]==0)q3.push_back(v);}}
    }
    return order;
}

std::vector<uint64_t> simulate(const Circuit& c) {
    const int I = c.I, F = c.F, G = c.G, O = c.O, M = c.M, T = c.T;
    const int gsig0 = I + F + 2;
    std::vector<int> order = build_order(c, 1);
    std::vector<int> pos(G);
    for (int i = 0; i < G; i++) pos[order[i]] = i;
    auto isgate = [&](int s) { return s >= gsig0; };

    // last_use[i] for gate at topo position i
    std::vector<int> last_use(G, -1);
    // consumers of each gate from gate edges
    for (int i = 0; i < G; i++) {
        int k = order[i];
        int ins[3] = {c.in0[k], c.in1[k], c.in2[k]};
        int n = (c.type[k] == 6 ? 1 : (c.type[k] == 7 ? 3 : 2));
        for (int t = 0; t < n; t++) if (isgate(ins[t])) {
            int u = pos[ins[t] - gsig0];
            if (last_use[u] < i) last_use[u] = i;
        }
    }
    // consumers at end: out and d
    for (int j = 0; j < O; j++) if (isgate(c.out[j])) { int u = pos[c.out[j] - gsig0]; if (last_use[u] < G) last_use[u] = G; }
    for (int f = 0; f < F; f++) if (isgate(c.d[f])) { int u = pos[c.d[f] - gsig0]; if (last_use[u] < G) last_use[u] = G; }

    // compute max live & slots
    int maxlive = 0;
    {
        std::priority_queue<int, std::vector<int>, std::greater<int>> pq;
        for (int i = 0; i < G; i++) {
            while (!pq.empty() && pq.top() < i) pq.pop();
            if (last_use[i] >= i) pq.push(last_use[i]);
            if ((int)pq.size() > maxlive) maxlive = (int)pq.size();
        }
    }
    int C = maxlive;
    int dummy = C; // slot index for dead gates
    std::vector<int> slot(G, dummy);
    {
        // release buckets: vector of (end)->list of slots; use linked lists via vector<vector<int>> may be heavy but fine 500k
        std::vector<int> relHead(G + 2, -1), relNext(C, -1); // slots 0..C-1 each released once
        std::vector<int> freeSlots; freeSlots.reserve(C);
        for (int s = 0; s < C; s++) freeSlots.push_back(s);
        for (int i = 0; i < G; i++) {
            for (int s = relHead[i]; s >= 0; s = relNext[s]) freeSlots.push_back(s);
            if (last_use[i] >= i) {
                int s = freeSlots.back(); freeSlots.pop_back();
                slot[i] = s;
                int r = last_use[i] + 1;
                if (r <= G) { relNext[s] = relHead[r]; relHead[r] = s; }
            }
        }
    }
    const int NVAL = gsig0 + C + 1; // unified compact signals
    const int gbase_bytes = gsig0 * 32;
    std::vector<Inst> inst(G);
    auto map_sig = [&](int s) -> uint32_t {
        if (isgate(s)) { int p = pos[s - gsig0]; return (uint32_t)((gsig0 + slot[p]) * 32); }
        return (uint32_t)(s * 32);
    };
    for (int i = 0; i < G; i++) {
        int k = order[i];
        uint8_t tp = c.type[k];
        uint32_t a_off = map_sig(c.in0[k]);
        uint32_t b_off = (tp == 6 ? 32u : map_sig(c.in1[k]));
        uint32_t c_off = (tp == 7 ? map_sig(c.in2[k]) : 0u);
        uint8_t etp = (tp == 6 ? 2 : tp);
        uint32_t out_off = (uint32_t)((gsig0 + slot[i]) * 32);
        inst[i].w0 = ((uint32_t)etp << 24) | (a_off & 0x00FFFFFFu);
        inst[i].w1 = b_off;
        inst[i].w2 = c_off;
        inst[i].w3 = out_off;
    }
    std::vector<uint32_t> doff(F), ooff(O);
    for (int f = 0; f < F; f++) doff[f] = map_sig(c.d[f]);
    for (int j = 0; j < O; j++) ooff[j] = map_sig(c.out[j]);

    std::vector<uint64_t> mixv((size_t)T * O);
    for (int t = 0; t < T; t++) for (int j = 0; j < O; j++) mixv[(size_t)t * O + j] = mix64((uint64_t)t * O + j);

    std::vector<uint64_t> res(M, 0);
    const int GROUP = 256;
    int ngroups = (M + GROUP - 1) / GROUP;
    const int SIGB = NVAL * 32;

    int nth = omp_get_max_threads(); if (nth > 8) nth = 8;
    #pragma omp parallel num_threads(nth)
    {
        char* sigb = (char*)_mm_malloc((size_t)SIGB, 32);
        __m256i* tmpF = (__m256i*)_mm_malloc((size_t)F * 32, 32);
        std::vector<uint64_t> R((size_t)T * GROUP);
        std::vector<uint64_t> H(GROUP);
        #pragma omp for schedule(static)
        for (int g = 0; g < ngroups; g++) {
            int m0 = g * GROUP;
            int nvalid = std::min(GROUP, M - m0);
            uint64_t s[GROUP];
            for (int i = 0; i < GROUP; i++) {
                int m = m0 + i;
                s[i] = (m < M) ? mix64(c.seed ^ (uint64_t)m) : 0;
            }
            for (int t = 0; t < T; t++) {
                uint64_t* dst = &R[(size_t)t * GROUP];
                for (int i = 0; i < GROUP; i++) dst[i] = sm_next(s[i]);
            }
            std::fill(H.begin(), H.end(), 0);
            memset(sigb + 0 * 32, 0, 32);
            for (int w = 0; w < 4; w++) ((uint64_t*)(sigb + 32))[w] = ~0ULL;
            memset(sigb + (size_t)(I + 2) * 32, 0, (size_t)F * 32);
            uint64_t tr[64];
            for (int t = 0; t < T; t++) {
                const uint64_t* rp = &R[(size_t)t * GROUP];
                for (int lane = 0; lane < 4; lane++) {
                    memcpy(tr, rp + lane * 64, 64 * 8);
                    transpose64(tr);
                    for (int i = 0; i < I; i++) ((uint64_t*)(sigb + (size_t)(2 + i) * 32))[lane] = tr[i];
                }
                for (int i = I; i < 64; i++) {
                    uint64_t* p = (uint64_t*)(sigb + (size_t)(2 + i) * 32);
                    p[0]=p[1]=p[2]=p[3]=0;
                }
                for (int i = 0; i < G; i++) {
                    if (i + 24 < G) {
                        const Inst& nf = inst[i + 24];
                        _mm_prefetch(sigb + (nf.w0 & 0x00FFFFFFu), _MM_HINT_T0);
                        _mm_prefetch(sigb + nf.w1, _MM_HINT_T0);
                        _mm_prefetch(sigb + nf.w3, _MM_HINT_T0);
                    }
                    uint32_t w0 = inst[i].w0, w1 = inst[i].w1, w2 = inst[i].w2, w3 = inst[i].w3;
                    uint32_t tp = w0 >> 24;
                    __m256i a = *(const __m256i*)(sigb + (w0 & 0x00FFFFFFu));
                    __m256i b = *(const __m256i*)(sigb + w1);
                    __m256i r;
                    if (tp == 7) {
                        __m256i bb = *(const __m256i*)(sigb + w2);
                        r = _mm256_xor_si256(b, _mm256_and_si256(a, _mm256_xor_si256(b, bb)));
                    } else {
                        __m256i X = _mm256_xor_si256(a, b);
                        __m256i A = _mm256_and_si256(a, b);
                        __m256i mx = _mm256_load_si256((const __m256i*)MX32[tp]);
                        __m256i ma = _mm256_load_si256((const __m256i*)MA32[tp]);
                        __m256i mn = _mm256_load_si256((const __m256i*)MN32[tp]);
                        r = _mm256_xor_si256(_mm256_and_si256(X, mx), _mm256_and_si256(A, ma));
                        r = _mm256_xor_si256(r, mn);
                    }
                    *( __m256i*)(sigb + w3) = r;
                }
                for (int j = 0; j < O; j++) {
                    uint64_t hv = mixv[(size_t)t * O + j];
                    uint64_t v[4];
                    _mm256_storeu_si256((__m256i*)v, *(const __m256i*)(sigb + ooff[j]));
                    for (int lane = 0; lane < 4; lane++) {
                        uint64_t m = v[lane];
                        while (m) { int b = __builtin_ctzll(m); H[lane * 64 + b] ^= hv; m &= m - 1; }
                    }
                }
                for (int f = 0; f < F; f++) tmpF[f] = *(const __m256i*)(sigb + doff[f]);
                memcpy(sigb + (size_t)(I + 2) * 32, tmpF, (size_t)F * 32);
            }
            for (int i = 0; i < nvalid; i++) res[m0 + i] = H[i];
        }
        _mm_free(sigb);
        _mm_free(tmpF);
    }
    return res;
}
