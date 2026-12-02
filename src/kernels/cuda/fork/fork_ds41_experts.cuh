#pragma once

inline bool ds41_expkern_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DS41_EXPKERN");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return false;
#else
    return true;
#endif
}

template<int TY, int NC, bool STAGE_GRID>
__device__ __forceinline__ void row_dot_72_sub8(const uint8_t* __restrict__ row,
                                                const block_q8_1* __restrict__ s_hq,
                                                int t, float (&s)[NC],
                                                const uint32_t* __restrict__ s_grid) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    static_assert(F::ipb == 8, "72-dot sub8 assumes 8 items per block");
    constexpr int B = F::qk / 32;
    const int iqs = F::step * t;
    float p0[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) p0[c] = 0.0f;
#pragma unroll 1
    for (int kbx = 0; kbx < 9; kbx += 4) {
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) p0[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
    float p2[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) p2[c] = 0.0f;
#pragma unroll 1
    for (int kbx = 2; kbx < 9; kbx += 4) {
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) p2[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) p0[c] = __fadd_rn(p0[c], p2[c]);

    float p1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) p1[c] = 0.0f;
#pragma unroll 1
    for (int kbx = 1; kbx < 9; kbx += 4) {
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) p1[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) p2[c] = 0.0f;
#pragma unroll 1
    for (int kbx = 3; kbx < 9; kbx += 4) {
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) p2[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = __fadd_rn(p0[c], __fadd_rn(p1[c], p2[c]));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        s[c] = v;
    }
}

template<int TD, bool STAGE_GRID>
__global__ void __launch_bounds__(256) native_down_72_sub8_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                  const int32_t* __restrict__ grp_start,
                                                                  const int32_t* __restrict__ n_groups,
                                                                  const int32_t* __restrict__ ent_dst,
                                                                  const block_q8_1* __restrict__ hq,
                                                                  NativeExpertLayout L,
                                                                  float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    __shared__ uint32_t s_hq_buf[GRP_NC * 72 * 9];
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int t = threadIdx.x & 7;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 72);
            const int words = n * (72 * 9);
            __syncthreads();
            for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
            __syncthreads();
            if (valid_r) {
                if (n == 1) {
                    float s1[1];
                    row_dot_72_sub8<TD, 1, STAGE_GRID>(wr, s_hq, t, s1, s_grid);
                    if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                } else if (n == 2) {
                    float s2[2];
                    row_dot_72_sub8<TD, 2, STAGE_GRID>(wr, s_hq, t, s2, s_grid);
                    if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s2[0] : s2[1]) * sd;
                } else if (n == 3) {
                    float s3[3];
                    row_dot_72_sub8<TD, 3, STAGE_GRID>(wr, s_hq, t, s3, s_grid);
                    if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s3[0] : t == 1 ? s3[1] : s3[2]) * sd;
                } else {
                    float s4[4];
                    row_dot_72_sub8<TD, 4, STAGE_GRID>(wr, s_hq, t, s4, s_grid);
                    if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3]) * sd;
                }
            }
        }
    }
}

template<int TD, int NC>
__device__ __forceinline__ void row_dot_144_sub16(const uint8_t* __restrict__ row,
                                                  const block_q8_1* __restrict__ s_hq,
                                                  int t, float (&s)[NC]) {
    using F = Fmt<TD>;
    using S = Split<TD>;
    constexpr int B = F::qk / 32;
    float p0[NC], p1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { p0[c] = 0.0f; p1[c] = 0.0f; }
#pragma unroll 1
    for (int k = t; k < 144; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<false>(row, kbx, iqs, nullptr);
#pragma unroll
        for (int c = 0; c < NC; ++c) p0[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
#pragma unroll 1
    for (int k = t + 16; k < 128; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<false>(row, kbx, iqs, nullptr);
#pragma unroll
        for (int c = 0; c < NC; ++c) p1[c] += S::apply(w, s_hq + c * 72 + kbx * B, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = __fadd_rn(p0[c], p1[c]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        s[c] = v;
    }
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_144_sub16_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_dst,
                                                                    const block_q8_1* __restrict__ hq,
                                                                    NativeExpertLayout L,
                                                                    float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint32_t s_hq_buf[GRP_NC * 72 * 9];
    const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int t = threadIdx.x & 15;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 72);
            const int words = n * (72 * 9);
            __syncthreads();
            for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
            __syncthreads();
            if (valid_r) {
                if (n == 1) {
                    float s1[1];
                    row_dot_144_sub16<TD, 1>(wr, s_hq, t, s1);
                    if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                } else if (n == 2) {
                    float s2[2];
                    row_dot_144_sub16<TD, 2>(wr, s_hq, t, s2);
                    if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s2[0] : s2[1]) * sd;
                } else if (n == 3) {
                    float s3[3];
                    row_dot_144_sub16<TD, 3>(wr, s_hq, t, s3);
                    if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s3[0] : t == 1 ? s3[1] : s3[2]) * sd;
                } else {
                    float s4[4];
                    row_dot_144_sub16<TD, 4>(wr, s_hq, t, s4);
                    if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = (t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3]) * sd;
                }
            }
        }
    }
}

template<int TG, bool STAGE_GRID>
__global__ void __launch_bounds__(256) native_gu_swiglu_160_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                   const int32_t* __restrict__ grp_start,
                                                                   const int32_t* __restrict__ n_groups,
                                                                   const int32_t* __restrict__ ent_tok,
                                                                   const block_q8_1* __restrict__ xq,
                                                                   NativeExpertLayout L,
                                                                   block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    using F = Fmt<TG>;
    using S = Split<TG>;
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    __shared__ float res[GRP_NC][32];
    extern __shared__ uint32_t sx_raw[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float sg = L.tail_off ? ((const float*) (blob + L.tail_off))[0] : 1.0f;
        const float su = L.tail_off ? ((const float*) (blob + L.tail_off))[1] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            __syncthreads();
            for (int c = 0; c < n; ++c) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + c] * xb);
                for (int i = tid; i < xb * 9; i += 256) sx_raw[c * (xb * 9) + i] = src[i];
            }
            __syncthreads();
            for (int p = 0; p < 4; ++p) {
                const int col = p * 8 + warp;
                const uint8_t* wg_row = blob + (size_t) (r0 + col) * L.gu_row;
                const uint8_t* wu_row = blob + L.up_off + (size_t) (r0 + col) * L.gu_row;
                auto run_pair = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float ag[NTC], au[NTC];
#pragma unroll
                    for (int c = 0; c < NTC; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }
#pragma unroll 1
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const typename S::W wg = S::template load<STAGE_GRID>(wg_row, kbx, iqs, s_grid);
                        const typename S::W wu = S::template load<STAGE_GRID>(wu_row, kbx, iqs, s_grid);
#pragma unroll
                        for (int c = 0; c < NTC; ++c) {
                            const block_q8_1* xk = sx + (size_t) c * xb + kbx * (F::qk / 32);
                            const int q_idx = iqs / 2;
                            int u[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) u[j] = get_int_b4(xk[q_idx].qs, j);
                            const float d8 = __low2float(xk[q_idx].ds);
                            ag[c] += S::apply_u(wg, u, d8);
                            au[c] += S::apply_u(wu, u, d8);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NTC; ++c) {
                        const float gv = warp_sum(ag[c]);
                        const float uv = warp_sum(au[c]);
                        if (lane == c) {
                            res[c][col] = expert_act(L.act, gv * sg, uv * su, L.swiglu_limit, L.situ_beta, L.situ_beta_l);
                        }
                    }
                };
                if (n == 1) run_pair(std::integral_constant<int, 1>{});
                else if (n == 2) run_pair(std::integral_constant<int, 2>{});
                else if (n == 3) run_pair(std::integral_constant<int, 3>{});
                else run_pair(std::integral_constant<int, 4>{});
            }
            __syncthreads();
            if (warp < n) {
                q8_1_store(res[warp][lane], hq, (long long) (e + warp) * L.n_ff + (long long) r0 + lane);
            }
        }
    }
}

template<int TG>
inline bool launch_ds41_gu_swiglu(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                                  const unsigned long long* grp_ptr, const int32_t* grp_start,
                                  const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                                  block_q8_1* hq) {
    if (g_old_kernels || split_off<TG>() || L.n_embd != 5120 || L.n_ff <= 0 || L.n_ff % 32 != 0 || L.had_block > 0) return false;
    if ((L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb != 160) return false;
    const dim3 grid((unsigned) (L.n_ff / 32), (unsigned) gy);
    const size_t sh = (size_t) GRP_NC * 160 * sizeof(block_q8_1);
    constexpr bool st = kStageIqGrid<TG> && TG != 18;
    native_gu_swiglu_160_kernel<TG, st><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
    return true;
}

inline bool launch_ds41_gu_dispatch(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                                    const unsigned long long* grp_ptr, const int32_t* grp_start,
                                    const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                                    block_q8_1* hq) {
    switch (L.gu_type) {
        case 16: return launch_ds41_gu_swiglu<16>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        case 17: return launch_ds41_gu_swiglu<17>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        case 18: return launch_ds41_gu_swiglu<18>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        case 21: return launch_ds41_gu_swiglu<21>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        case 22: return launch_ds41_gu_swiglu<22>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        default: return false;
    }
}

template<int TD>
inline bool launch_ds41_down_72(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                                float* out) {
    if (g_old_kernels || split_off<TD>() || L.n_ff != 2304 || (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb != 72) return false;
    const dim3 grid((unsigned) ((L.n_embd + 31) / 32), (unsigned) gy);
    native_down_72_sub8_kernel<TD, kStageIqGrid<TD>><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

inline bool launch_ds41_down_dispatch(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                                      const unsigned long long* grp_ptr, const int32_t* grp_start,
                                      const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                                      float* out) {
    if (g_old_kernels || L.n_ff != 2304) return false;
    switch (L.d_type) {
        case 16: return launch_ds41_down_72<16>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        case 17: return launch_ds41_down_72<17>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        case 18: return launch_ds41_down_72<18>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        case 21: return launch_ds41_down_72<21>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        case 22: return launch_ds41_down_72<22>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        case 39: {
            if (split_off<39>()) return false;
            const dim3 grid((unsigned) ((L.n_embd + 15) / 16), (unsigned) gy);
            native_down_144_sub16_kernel<39><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return true;
        }
        default: return false;
    }
}
