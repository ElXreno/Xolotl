// EXL3 mul1 codebook and trellis decode adapted from src/dsv41/vendor/exl3.cu (MIT).
#include "strata/kernels/exl3_grouped.hpp"
#include "strata/kernels/exl3_layout.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = 8;
constexpr int kCols = 128;
constexpr int kTok = 8;
constexpr float kHad = 0.088388347648f;

__device__ __forceinline__ uint32_t bytesum_plus(uint32_t x, uint32_t acc) {
    return __dp4a(x, 0x01010101u, acc);
}

__device__ __forceinline__ __half2 decode2h_mul1(uint32_t s0, uint32_t s1) {
    const uint32_t a = bytesum_plus(s0 * 0x83DCD12Du, 0x6400u);
    const uint32_t b = bytesum_plus(s1 * 0x83DCD12Du, 0x6400u);
    const uint32_t pk = __byte_perm(a, b, 0x5410u);
    const __half2 h = *reinterpret_cast<const __half2*>(&pk);
    return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float h2f(uint16_t b) { return __half2float(__ushort_as_half(b)); }

__device__ __forceinline__ uint32_t fsh(uint32_t lo, uint32_t hi, int s) {
    return (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> s);
}

__device__ __forceinline__ void decode_states_mul1(const uint32_t (&s)[8], uint32_t (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = h2u(decode2h_mul1(s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu));
}

__device__ __forceinline__ void states4(uint32_t a, uint32_t b, uint32_t (&s)[8]) {
    const uint32_t x = fsh(b, a, 20);
    s[0] = x >> 8;
    s[1] = x >> 4;
    s[2] = x;
    s[3] = b >> 16;
    s[4] = b >> 12;
    s[5] = b >> 8;
    s[6] = b >> 4;
    s[7] = b;
}

template <int K2, int G>
__device__ __forceinline__ void states_group(const uint32_t* w, int p, uint32_t* s) {
    constexpr int K = K2 / 2, NW = 4 * K2;
    const int b0 = (p + 257) * K - 16, b2 = b0 + (G - 1) * K + 16;
    const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
    const uint32_t a = w[i0 % NW], b = w[i2 % NW];
#pragma unroll
    for (int j = 0; j < G; ++j) s[G - 1 - j] = fsh(b, a, s2 + j * K);
}

template <int K2>
__device__ __forceinline__ void frag8(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    const int p = lane * 8;
    uint32_t s[8];
    if constexpr (K2 == 8) {
        states4(w[(lane + 31) & 31], w[lane], s);
    } else if constexpr (K2 == 2 || K2 == 4) {
        constexpr int K = K2 / 2, NW = 4 * K2, per = 32 / (4 * K2);
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t b = fsh(w[i1], w[i0], (per - 1 - lane % per) * 4 * K2);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
    } else if constexpr (K2 == 5) {
        constexpr int NW = 20;
        const int b0 = 626 + 20 * lane, b2 = 660 + 20 * lane;
        const int i0 = (b0 >> 5) % NW, i2 = ((b2 - 1) >> 5) % NW;
        const int s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
        const uint32_t a = w[i0], b = w[i2];
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 10);
        s[7] = hi;
        s[6] = hi >> 3;
        s[5] = hi >> 5;
        s[4] = hi >> 8;
        s[3] = lo;
        s[2] = lo >> 3;
        s[1] = lo >> 5;
        s[0] = lo >> 8;
    } else if constexpr (K2 == 6) {
        constexpr int NW = 24;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = w[i0 % NW], b = w[i2 % NW];
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 12);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
    } else if constexpr (K2 == 14) {
#pragma unroll
        for (int g = 0; g < 4; ++g) states_group<K2, 2>(w, p + 2 * g, s + 2 * g);
    } else {
        states_group<K2, 4>(w, p, s);
        states_group<K2, 4>(w, p + 4, s + 4);
    }
    decode_states_mul1(s, f);
}

__device__ __forceinline__ void had128(float* v, int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad;
}

__device__ __forceinline__ void chunk_load_f32(const float* __restrict__ xf, const uint16_t* __restrict__ suh,
                                               int k0, int lane, float (&v)[4], float (&s)[4]) {
    const int base = k0 + lane * 4;
    const float4 fv = *reinterpret_cast<const float4*>(xf + base);
    v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + base);
    const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    s[0] = s0.x; s[1] = s0.y; s[2] = s1.x; s[3] = s1.y;
}

__device__ __forceinline__ void chunk_store(float (&v)[4], const float (&s)[4], int lane, __half* dst) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= s[i];
    had128(v, lane);
    __half2* d = reinterpret_cast<__half2*>(dst + lane * 4);
    d[0] = __floats2half2_rn(v[0], v[1]);
    d[1] = __floats2half2_rn(v[2], v[3]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXL3G_TC 1
__device__ __forceinline__ void mma_f32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ float dot4_acc(float a, const float* v, float x0, float x1, float x2, float x3) {
    return __fadd_rn(a, __fmaf_rn(v[3], x3, __fmaf_rn(v[2], x2, __fmaf_rn(v[1], x1, __fmul_rn(v[0], x0)))));
}
#endif

template <int K2>
struct Words {
    static constexpr int W = 4 * K2;
    static constexpr int R = (W + 31) / 32;
};

template <int K2>
__device__ __forceinline__ void load_tiles(const uint32_t* __restrict__ tile0, size_t sstride, int lane,
                                           uint32_t (&w)[8][Words<K2>::R]) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
            w[s][r] = (W % 32 == 0 || i < W) ? __ldg(tile0 + (size_t) s * sstride + i) : 0u;
        }
}

template <int K2>
__device__ __forceinline__ void slice_frags(const uint32_t (&w)[Words<K2>::R], uint32_t* st, int lane,
                                            uint32_t (&f)[4]) {
    if constexpr (K2 == 8) {
        uint32_t s[8];
        states4(__shfl_sync(0xffffffffu, w[0], (lane + 31) & 31), w[0], s);
        decode_states_mul1(s, f);
    } else if constexpr (K2 == 2 || K2 == 4) {
        constexpr int K = K2 / 2, NW = 4 * K2, per = 32 / (4 * K2);
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t hi = __shfl_sync(0xffffffffu, w[0], i0);
        const uint32_t lo = __shfl_sync(0xffffffffu, w[0], i1);
        const uint32_t b = fsh(lo, hi, (per - 1 - lane % per) * 4 * K2);
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
        decode_states_mul1(s, f);
    } else if constexpr (K2 == 5) {
        constexpr int NW = 20;
        const int b0 = 626 + 20 * lane, b2 = 660 + 20 * lane;
        const int i0 = (b0 >> 5) % NW, i2 = ((b2 - 1) >> 5) % NW;
        const int s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
        const uint32_t a = __shfl_sync(0xffffffffu, w[0], i0);
        const uint32_t b = __shfl_sync(0xffffffffu, w[0], i2);
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 10);
        uint32_t s[8];
        s[7] = hi;
        s[6] = hi >> 3;
        s[5] = hi >> 5;
        s[4] = hi >> 8;
        s[3] = lo;
        s[2] = lo >> 3;
        s[1] = lo >> 5;
        s[0] = lo >> 8;
        decode_states_mul1(s, f);
    } else if constexpr (K2 == 6) {
        constexpr int NW = 24;
        const int p = lane * 8;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = (b0 >> 5) % NW, i2 = ((b2 - 1) >> 5) % NW;
        const int s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
        const uint32_t a = __shfl_sync(0xffffffffu, w[0], i0);
        const uint32_t b = __shfl_sync(0xffffffffu, w[0], i2);
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 12);
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
        decode_states_mul1(s, f);
    } else {
        constexpr int W = Words<K2>::W, R = Words<K2>::R;
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (W % 32 == 0 || lane + 32 * r < W) st[lane + 32 * r] = w[r];
        __syncwarp();
        frag8<K2>(st, lane, f);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int K2>
constexpr int kMinBlocksX = K2 <= 8 ? 4 : 2;
#else
template <int K2>
constexpr int kMinBlocksX = 2;
#endif

template <int K2>
struct BlockSmem {
    alignas(16) __half xb[2 * kTok * kCols];
    alignas(16) float out[kTok * kCols];
    alignas(16) uint32_t stage[K2 <= 8 ? 1 : (kWarps * 4 * K2)];
};

template <int K>
__device__ void block_gemv(const uint32_t* __restrict__ tr, int ld, int tc0, int k_len, const float* __restrict__ xf,
                           const uint16_t* __restrict__ suh, int nc, BlockSmem<K>& sm) {
    constexpr int W = Words<K>::W, R = Words<K>::R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + (size_t) (tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    const bool rot = warp < nc;
    const int nq = k_len / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[4], xs4[4];
    load_tiles<K>(tile, sstride, lane, wc);
    if (rot) chunk_load_f32(xf, suh, 0, lane, xv, xs4);
#if defined(EXL3G_TC)
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc[kTok][2];
#pragma unroll
    for (int cc = 0; cc < kTok; ++cc) acc[cc][0] = acc[cc][1] = 0.0f;
#endif
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (kTok * kCols);
        if (rot) chunk_store(xv, xs4, lane, xq + warp * kCols);
        __syncthreads();
        if (q + 1 < nq) {
            load_tiles<K>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
            if (rot) chunk_load_f32(xf, suh, (q + 1) * kCols, lane, xv, xs4);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K>(wc[s], st, lane, f);
#if defined(EXL3G_TC)
            uint32_t b0 = 0u, b1 = 0u;
            if (g < nc) {
                const __half* xr = xq + g * kCols + s * 16 + 2 * t;
                b0 = *reinterpret_cast<const uint32_t*>(xr);
                b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
            }
            mma_f32(c, f[0], f[2], f[1], f[3], b0, b1);
#else
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 d = __half22float2(u2h(f[i]));
                v[2 * i] = d.x;
                v[2 * i + 1] = d.y;
            }
#pragma unroll
            for (int cc = 0; cc < kTok; ++cc)
                if (cc < nc) {
                    const __half* xr = xq + cc * kCols + s * 16 + 2 * t;
                    const float x0 = __half2float(xr[0]), x1 = __half2float(xr[1]);
                    const float x2 = __half2float(xr[8]), x3 = __half2float(xr[9]);
                    acc[cc][0] = dot4_acc(acc[cc][0], v, x0, x1, x2, x3);
                    acc[cc][1] = dot4_acc(acc[cc][1], v + 4, x0, x1, x2, x3);
                }
#endif
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    const int o = warp * 16 + g;
#if defined(EXL3G_TC)
    if (2 * t < nc) {
        sm.out[(2 * t) * kCols + o] = c[0];
        sm.out[(2 * t) * kCols + o + 8] = c[2];
    }
    if (2 * t + 1 < nc) {
        sm.out[(2 * t + 1) * kCols + o] = c[1];
        sm.out[(2 * t + 1) * kCols + o + 8] = c[3];
    }
#else
#pragma unroll
    for (int cc = 0; cc < kTok; ++cc)
        if (cc < nc) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[cc][h] += __shfl_xor_sync(0xffffffffu, acc[cc][h], 1);
                acc[cc][h] += __shfl_xor_sync(0xffffffffu, acc[cc][h], 2);
            }
            if (t == 0) {
                sm.out[cc * kCols + o] = acc[cc][0];
                sm.out[cc * kCols + o + 8] = acc[cc][1];
            }
        }
#endif
    __syncthreads();
}

__device__ __forceinline__ void block_out_reg(const float* red, const uint16_t* svh, float (&v)[4]) {
    const int lane = threadIdx.x & 31;
    const float4 rv = *reinterpret_cast<const float4*>(red + lane * 4);
    v[0] = rv.x; v[1] = rv.y; v[2] = rv.z; v[3] = rv.w;
    had128(v, lane);
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + lane * 4);
    const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    v[0] = __fmul_rn(v[0], s0.x);
    v[1] = __fmul_rn(v[1], s0.y);
    v[2] = __fmul_rn(v[2], s1.x);
    v[3] = __fmul_rn(v[3], s1.y);
}

__device__ __forceinline__ void block_out(const float* red, const uint16_t* svh, float* dst) {
    const int lane = threadIdx.x & 31;
    float v[4];
    block_out_reg(red, svh, v);
    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float act_val(float g, float u, float lim, int act, float beta, float beta_l) {
    if (act != 0) {
        const float a = beta * tanhf(g / beta);
        const float b = beta_l > 0.0f ? beta_l * tanhf(u / beta_l) : u;
        return (a / (1.0f + expf(-g))) * b;
    }
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}

struct KGrouped {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_tok;
    const float* x;
    float* gate;
    float* up;
    float* h;
    float* out;
    size_t tr[3], suh[3], svh[3];
    int n_embd, n_ff;
    float lim;
    int act;
    float beta, beta_l;
};

template <int K>
__global__ void __launch_bounds__(kThreads, kMinBlocksX<K>) grouped_gu_kernel(const KGrouped a) {
    __shared__ __align__(16) BlockSmem<K> sm;
    const int ng = *a.n_groups;
    const int g = blockIdx.x, r = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    float* dst_base = (r == 0) ? a.gate : a.up;
    for (int grp = blockIdx.y; grp < ng; grp += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
        const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
        for (int mm = m0; mm < m1; mm += kTok) {
            const int nc = min(kTok, m1 - mm);
            const float* xf = warp < nc ? (a.x + (size_t) a.ent_tok[mm + warp] * a.n_embd) : nullptr;
            block_gemv<K>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, a.n_embd, xf,
                          (const uint16_t*) (blob + a.suh[r]), nc, sm);
            if (warp < nc)
                block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[r]) + g * kCols,
                          dst_base + (size_t) (mm + warp) * a.n_ff + g * kCols);
            __syncthreads();
        }
    }
}

template <int K>
__global__ void __launch_bounds__(kThreads, kMinBlocksX<K>) grouped_gu_one_kernel(const KGrouped a, int r) {
    __shared__ __align__(16) BlockSmem<K> sm;
    const int ng = *a.n_groups;
    const int g = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    float* dst_base = (r == 0) ? a.gate : a.up;
    for (int grp = blockIdx.y; grp < ng; grp += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
        const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
        for (int mm = m0; mm < m1; mm += kTok) {
            const int nc = min(kTok, m1 - mm);
            const float* xf = warp < nc ? (a.x + (size_t) a.ent_tok[mm + warp] * a.n_embd) : nullptr;
            block_gemv<K>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, a.n_embd, xf,
                          (const uint16_t*) (blob + a.suh[r]), nc, sm);
            if (warp < nc)
                block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[r]) + g * kCols,
                          dst_base + (size_t) (mm + warp) * a.n_ff + g * kCols);
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) grouped_swiglu_kernel(const float* __restrict__ gate,
                                                             const float* __restrict__ up,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             int n_ff, float* __restrict__ h,
                                                             float lim, int act, float beta, float beta_l) {
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int64_t lo = (int64_t) grp_start[0] * (int64_t) n_ff;
    const int64_t hi = (int64_t) grp_start[ng] * (int64_t) n_ff;
    for (int64_t i = lo + (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (int64_t) gridDim.x * blockDim.x) {
        h[i] = act_val(gate[i], up[i], lim, act, beta, beta_l);
    }
}

template <int K>
__global__ void __launch_bounds__(kThreads, kMinBlocksX<K>) grouped_down_kernel(const KGrouped a) {
    __shared__ __align__(16) BlockSmem<K> sm;
    const int ng = *a.n_groups;
    const int g = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    for (int grp = blockIdx.y; grp < ng; grp += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
        const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
        for (int mm = m0; mm < m1; mm += kTok) {
            const int nc = min(kTok, m1 - mm);
            const float* hf = warp < nc ? (a.h + (size_t) (mm + warp) * a.n_ff) : nullptr;
            block_gemv<K>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, a.n_ff, hf,
                          (const uint16_t*) (blob + a.suh[2]), nc, sm);
            if (warp < nc)
                block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[2]) + g * kCols,
                          a.out + (size_t) a.ent_dst[mm + warp] * a.n_embd + g * kCols);
            __syncthreads();
        }
    }
}

namespace tc {

constexpr int BM = 32;
constexpr int MT = BM / 16;
constexpr int AP = 136;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void load_a(const float* __restrict__ xf, const int32_t* __restrict__ idx,
                                       const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                       const uint16_t* __restrict__ suh, __half* A) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int rr = warp; rr < BM; rr += kWarps) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            const int c = k0 + lane * 4;
            if (xf != nullptr) {
                const float* src = xf + (size_t) idx[r] * ldx + c;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = src[i];
            } else {
                const __half* src = xh + (size_t) r * ldx + c;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __half2float(src[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= h2f(suh[c + i]);
            had128(v, lane);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) A[rr * AP + lane * 4 + i] = __float2half_rn(v[i]);
    }
}

__device__ __forceinline__ void a_frags(const __half* A, int mt, int s, int lane, uint32_t* a) {
    const int g = lane >> 2, t = lane & 3;
    const __half* p = A + (mt * 16 + g) * AP + s * 16 + 2 * t;
    a[0] = *reinterpret_cast<const uint32_t*>(p);
    a[1] = *reinterpret_cast<const uint32_t*>(p + 8 * AP);
    a[2] = *reinterpret_cast<const uint32_t*>(p + 8);
    a[3] = *reinterpret_cast<const uint32_t*>(p + 8 * AP + 8);
}

__device__ __forceinline__ void store_acc(const float (&acc)[MT][2][4], float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 + g;
            T[r * 128 + c] = acc[mt][ns][0];
            T[r * 128 + c + 1] = acc[mt][ns][1];
            T[(r + 8) * 128 + c] = acc[mt][ns][2];
            T[(r + 8) * 128 + c + 1] = acc[mt][ns][3];
        }
}

template <int K2>
__global__ void __launch_bounds__(kThreads) grouped_tc_gu_kernel(const KGrouped a, __half* __restrict__ h16) {
    constexpr int W = 4 * K2;
    __shared__ __align__(16) unsigned char sm[2 * BM * 128 * 4];
    __shared__ uint32_t stage[K2 <= 8 ? 1 : kWarps][K2 <= 8 ? 1 : 64];
    __half* A[2] = {reinterpret_cast<__half*>(sm), reinterpret_cast<__half*>(sm) + BM * AP};
    float* T[2] = {reinterpret_cast<float*>(sm), reinterpret_cast<float*>(sm) + BM * 128};
    const int ng = *a.n_groups;
    const int grp = blockIdx.z, g = blockIdx.y;
    if (grp >= ng) return;
    const int e0 = a.grp_start[grp], ne = a.grp_start[grp + 1] - e0;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ld = a.n_ff / 16;
    const uint16_t* svg = (const uint16_t*) (blob + a.svh[0]) + g * 128;
    const uint16_t* svu = (const uint16_t*) (blob + a.svh[1]) + g * 128;
    for (int rb = blockIdx.x; rb * BM < ne; rb += gridDim.x) {
        const int r0 = e0 + rb * BM;
        const int nrows = min(BM, ne - rb * BM);
        float acc[2][MT][2][4] = {};
        for (int k0 = 0; k0 < a.n_embd; k0 += 128) {
            __syncthreads();
            for (int m = 0; m < 2; ++m)
                load_a(a.x, a.ent_tok, nullptr, a.n_embd, r0, nrows, k0,
                       (const uint16_t*) (blob + a.suh[m]), A[m]);
            __syncthreads();
            if constexpr (K2 <= 8) {
                uint32_t wg[8], wu[8];
                const size_t sstride = (size_t) ld * W;
                const uint32_t* trg = (const uint32_t*) (blob + a.tr[0]) + ((size_t) (k0 / 16) * ld + g * 8 + warp) * W;
                const uint32_t* tru = (const uint32_t*) (blob + a.tr[1]) + ((size_t) (k0 / 16) * ld + g * 8 + warp) * W;
                const bool ok = (W == 32 || lane < W);
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    wg[s] = ok ? __ldg(trg + (size_t) s * sstride + lane) : 0u;
                    wu[s] = ok ? __ldg(tru + (size_t) s * sstride + lane) : 0u;
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    uint32_t bg[4], bu[4];
                    uint32_t w0g[1] = {wg[s]}, w0u[1] = {wu[s]};
                    slice_frags<K2>(w0g, nullptr, lane, bg);
                    slice_frags<K2>(w0u, nullptr, lane, bu);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        uint32_t afg[4], afu[4];
                        a_frags(A[0], mt, s, lane, afg);
                        a_frags(A[1], mt, s, lane, afu);
                        mma16816(acc[0][mt][0], afg, bg[0], bg[1]);
                        mma16816(acc[0][mt][1], afg, bg[2], bg[3]);
                        mma16816(acc[1][mt][0], afu, bu[0], bu[1]);
                        mma16816(acc[1][mt][1], afu, bu[2], bu[3]);
                    }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int ks = k0 / 16 + s;
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const uint32_t* src = (const uint32_t*) (blob + a.tr[m]) + ((size_t) ks * ld + g * 8 + warp) * W;
                        __syncwarp();
                        for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                        __syncwarp();
                        uint32_t b[4];
                        frag8<K2>(stage[warp], lane, b);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            uint32_t af[4];
                            a_frags(A[m], mt, s, lane, af);
                            mma16816(acc[m][mt][0], af, b[0], b[1]);
                            mma16816(acc[m][mt][1], af, b[2], b[3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        store_acc(acc[0], T[0]);
        store_acc(acc[1], T[1]);
        __syncthreads();
        for (int rr = warp; rr < nrows; rr += kWarps) {
            float vg[4], vu[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vg[i] = T[0][rr * 128 + lane * 4 + i];
                vu[i] = T[1][rr * 128 + lane * 4 + i];
            }
            had128(vg, lane);
            had128(vu, lane);
            __half* hr = h16 + (size_t) (r0 + rr) * a.n_ff + g * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = vg[i] * h2f(svg[lane * 4 + i]);
                const float uv = vu[i] * h2f(svu[lane * 4 + i]);
                hr[i] = __float2half_rn(act_val(gv, uv, a.lim, a.act, a.beta, a.beta_l));
            }
        }
    }
}

template <int K2>
__global__ void __launch_bounds__(kThreads) grouped_tc_down_kernel(const KGrouped a, const __half* __restrict__ h16) {
    constexpr int W = 4 * K2;
    __shared__ __align__(16) unsigned char sm[BM * 128 * 4];
    __shared__ uint32_t stage[K2 <= 8 ? 1 : kWarps][K2 <= 8 ? 1 : 64];
    __half* A = reinterpret_cast<__half*>(sm);
    float* T = reinterpret_cast<float*>(sm);
    const int ng = *a.n_groups;
    const int grp = blockIdx.z, g = blockIdx.y;
    if (grp >= ng) return;
    const int e0 = a.grp_start[grp], ne = a.grp_start[grp + 1] - e0;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const uint32_t* tr = (const uint32_t*) (blob + a.tr[2]);
    const uint16_t* suh = (const uint16_t*) (blob + a.suh[2]);
    const uint16_t* svh = (const uint16_t*) (blob + a.svh[2]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ld = a.n_embd / 16;
    for (int rb = blockIdx.x; rb * BM < ne; rb += gridDim.x) {
        const int r0 = e0 + rb * BM;
        const int nrows = min(BM, ne - rb * BM);
        float acc[MT][2][4] = {};
        for (int k0 = 0; k0 < a.n_ff; k0 += 128) {
            __syncthreads();
            load_a(nullptr, nullptr, h16, a.n_ff, r0, nrows, k0, suh, A);
            __syncthreads();
            if constexpr (K2 <= 8) {
                uint32_t wd[8];
                const size_t sstride = (size_t) ld * W;
                const uint32_t* trd = tr + ((size_t) (k0 / 16) * ld + g * 8 + warp) * W;
                const bool ok = (W == 32 || lane < W);
#pragma unroll
                for (int s = 0; s < 8; ++s)
                    wd[s] = ok ? __ldg(trd + (size_t) s * sstride + lane) : 0u;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    uint32_t b[4];
                    uint32_t w0[1] = {wd[s]};
                    slice_frags<K2>(w0, nullptr, lane, b);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        uint32_t af[4];
                        a_frags(A, mt, s, lane, af);
                        mma16816(acc[mt][0], af, b[0], b[1]);
                        mma16816(acc[mt][1], af, b[2], b[3]);
                    }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int ks = k0 / 16 + s;
                    const uint32_t* src = tr + ((size_t) ks * ld + g * 8 + warp) * W;
                    __syncwarp();
                    for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                    __syncwarp();
                    uint32_t b[4];
                    frag8<K2>(stage[warp], lane, b);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        uint32_t af[4];
                        a_frags(A, mt, s, lane, af);
                        mma16816(acc[mt][0], af, b[0], b[1]);
                        mma16816(acc[mt][1], af, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        store_acc(acc, T);
        __syncthreads();
        for (int rr = warp; rr < nrows; rr += kWarps) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = T[rr * 128 + lane * 4 + i];
            had128(v, lane);
            float* yr = a.out + (size_t) a.ent_dst[r0 + rr] * a.n_embd + g * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) yr[i] = v[i] * h2f(svh[g * 128 + lane * 4 + i]);
        }
    }
}

}  // namespace tc

template <template <int> class F, typename... Args>
bool dispatch_k2(int K2, Args&&... args) {
    switch (K2) {
        case 2: F<2>::run(std::forward<Args>(args)...); return true;
        case 4: F<4>::run(std::forward<Args>(args)...); return true;
        case 5: F<5>::run(std::forward<Args>(args)...); return true;
        case 6: F<6>::run(std::forward<Args>(args)...); return true;
        case 8: F<8>::run(std::forward<Args>(args)...); return true;
        case 10: F<10>::run(std::forward<Args>(args)...); return true;
        case 12: F<12>::run(std::forward<Args>(args)...); return true;
        case 14: F<14>::run(std::forward<Args>(args)...); return true;
        case 16: F<16>::run(std::forward<Args>(args)...); return true;
        default: return false;
    }
}

template <int K>
struct RunGu {
    static void run(const KGrouped& a, int64_t gy, cudaStream_t s) {
        grouped_gu_kernel<K><<<dim3((unsigned) (a.n_ff / kCols), (unsigned) gy, 2u), kThreads, 0, s>>>(a);
    }
};

template <int K>
struct RunGuOne {
    static void run(const KGrouped& a, int64_t gy, int r, cudaStream_t s) {
        grouped_gu_one_kernel<K><<<dim3((unsigned) (a.n_ff / kCols), (unsigned) gy), kThreads, 0, s>>>(a, r);
    }
};

template <int K>
struct RunDown {
    static void run(const KGrouped& a, int64_t gy, cudaStream_t s) {
        grouped_down_kernel<K><<<dim3((unsigned) (a.n_embd / kCols), (unsigned) gy), kThreads, 0, s>>>(a);
    }
};

template <int K>
struct RunTcGu {
    static void run(const KGrouped& a, dim3 grid, __half* h16, cudaStream_t s) {
        tc::grouped_tc_gu_kernel<K><<<grid, kThreads, 0, s>>>(a, h16);
    }
};

template <int K>
struct RunTcDown {
    static void run(const KGrouped& a, dim3 grid, const __half* h16, cudaStream_t s) {
        tc::grouped_tc_down_kernel<K><<<grid, kThreads, 0, s>>>(a, h16);
    }
};

bool tc_allowed() {
    static const bool ok = [] {
        if (const char* v = std::getenv("STRATA_EXL3_NO_TC"); v && v[0] == '1') return false;
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 8;
    }();
    return ok;
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3_expert_grouped (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, bool keep_h) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const Exl3ExpertLayout el = exl3_expert_layout(L.gu_type, L.up_type, L.d_type, L.n_embd, L.n_ff);
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    KGrouped a{};
    a.grp_ptr = grp_ptr;
    a.grp_start = grp_start;
    a.n_groups = n_groups;
    a.ent_dst = ent_dst;
    a.ent_tok = ent_tok;
    a.x = x;
    a.gate = (float*) scratch;
    a.up = (float*) ((uint8_t*) scratch + fa);
    a.h = (float*) ((uint8_t*) scratch + 2 * fa);
    a.out = out;
    for (int r = 0; r < 3; ++r) {
        a.tr[r] = el.trellis[r];
        a.suh[r] = el.suh[r];
        a.svh[r] = el.svh[r];
    }
    a.n_embd = (int) L.n_embd;
    a.n_ff = (int) L.n_ff;
    a.lim = L.swiglu_limit;
    a.act = L.act;
    a.beta = L.situ_beta;
    a.beta_l = L.situ_beta_l;

    const int64_t gy = (grid_groups > 0 && grid_groups <= cap_groups) ? grid_groups : cap_groups;
    const bool use_tc = !keep_h && tc_allowed() && el.K2[0] == el.K2[1] &&
                        cap_groups >= 1 && cap_entries >= 2048 && gy == cap_groups && cap_groups <= 65535;
    if (use_tc) {
        const unsigned gx = (unsigned) std::min<int64_t>(std::max<int64_t>((cap_entries / cap_groups + tc::BM - 1) / tc::BM, 4), 16);
        __half* h16 = (__half*) scratch;
        const dim3 ggu(gx, (unsigned) (L.n_ff / kCols), (unsigned) cap_groups);
        const dim3 gd(gx, (unsigned) (L.n_embd / kCols), (unsigned) cap_groups);
        if (!dispatch_k2<RunTcGu>(el.K2[0], a, ggu, h16, s) ||
            !dispatch_k2<RunTcDown>(el.K2[2], a, gd, h16, s)) {
            std::fprintf(stderr, "exl3_expert_grouped: unsupported K2 %d/%d/%d\n", el.K2[0], el.K2[1], el.K2[2]);
            std::exit(1);
        }
        check_cuda("tc");
        return;
    }

    if (el.K2[0] == el.K2[1]) {
        if (!dispatch_k2<RunGu>(el.K2[0], a, gy, s)) {
            std::fprintf(stderr, "exl3_expert_grouped: unsupported gate/up K2 %d\n", el.K2[0]);
            std::exit(1);
        }
    } else {
        if (!dispatch_k2<RunGuOne>(el.K2[0], a, gy, 0, s) || !dispatch_k2<RunGuOne>(el.K2[1], a, gy, 1, s)) {
            std::fprintf(stderr, "exl3_expert_grouped: unsupported gate/up K2 %d/%d\n", el.K2[0], el.K2[1]);
            std::exit(1);
        }
    }
    const int64_t nh = cap_entries * L.n_ff;
    const unsigned sw_grid = (unsigned) std::min<int64_t>((nh + 255) / 256, 65535);
    grouped_swiglu_kernel<<<sw_grid, 256, 0, s>>>(a.gate, a.up, grp_start, n_groups, a.n_ff, a.h,
                                                  a.lim, a.act, a.beta, a.beta_l);
    if (!dispatch_k2<RunDown>(el.K2[2], a, gy, s)) {
        std::fprintf(stderr, "exl3_expert_grouped: unsupported down K2 %d\n", el.K2[2]);
        std::exit(1);
    }
    check_cuda("gemv");
}

}  // namespace strata::kernels
