#include "ds41_dfly2_cuda.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kWin = 128;
constexpr int kTop = 512;
constexpr int kNctx = kTop + kWin;
constexpr int kMp = 768;
constexpr int kBs = 6;

__global__ void dfly2_prep_state_and_masks_kernel(
    int anchor, int prev, int a_pos, int raw_cap,
    const float * __restrict__ d_x, const float * __restrict__ d_pre, int x_elems, int hc,
    const int32_t * __restrict__ sel0, const float * __restrict__ selm0, int k0,
    const int32_t * __restrict__ sel1, const float * __restrict__ selm1, int k1,
    const int32_t * __restrict__ sel2, const float * __restrict__ selm2, int k2,
    int32_t * __restrict__ tok_scratch,
    float * __restrict__ out_xs, float * __restrict__ out_pre1,
    int32_t * __restrict__ out_bpos, int32_t * __restrict__ out_widx,
    int32_t * __restrict__ out_cidx0, int32_t * __restrict__ out_cidx1, int32_t * __restrict__ out_cidx2,
    float * __restrict__ out_mask0, float * __restrict__ out_mask1, float * __restrict__ out_mask2,
    float * __restrict__ out_cmask) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float ninf = -INFINITY;

    for (int i = tid; i < x_elems; i += stride) {
        out_xs[i] = d_x[i];
    }
    if (tid < hc) {
        out_pre1[tid] = d_pre[tid];
    }
    if (tid == 0) {
        tok_scratch[0] = anchor;
        tok_scratch[1] = prev;
    }
    if (tid < kBs) {
        out_bpos[tid] = a_pos + tid;
    }
    if (tid < kWin) {
        const int p = a_pos - kWin + tid;
        out_widx[tid] = p >= 0 ? (p % raw_cap) : 0;
    }

    const int32_t * sels[3] = { sel0, sel1, sel2 };
    const float * selms[3] = { selm0, selm1, selm2 };
    const int ks[3] = { k0, k1, k2 };
    int32_t * cidxs[3] = { out_cidx0, out_cidx1, out_cidx2 };
    float * masks[3] = { out_mask0, out_mask1, out_mask2 };

    for (int b = 0; b < 3; ++b) {
        for (int k = tid; k < kMp; k += stride) {
            float mv = ninf;
            if (k < kTop) {
                const bool ok = k < ks[b] && selms[b][k] == 0.0f && sels[b][k] >= 0;
                cidxs[b][k] = ok ? sels[b][k] : 0;
                mv = ok ? 0.0f : ninf;
            } else if (k < kNctx) {
                const int p = a_pos - kWin + (k - kTop);
                mv = p >= 0 ? 0.0f : ninf;
            } else if (k < kNctx + kBs) {
                mv = 0.0f;
            }
            float * mb = masks[b];
            for (int t = 0; t < kBs; ++t) {
                mb[t * kMp + k] = mv;
            }
            if (b == 2) {
                out_cmask[k] = (k < kNctx) ? mv : ninf;
            }
        }
    }
}

}

void ds41_dfly2_prep_cuda(
    int embd_type, const void * d_embd_table, size_t embd_row_bytes, int d_model,
    int anchor, int prev, int a_pos, int raw_cap,
    const float * d_x, const float * d_pre, int hc,
    const int32_t * d_sel0, const float * d_selm0, int k0,
    const int32_t * d_sel1, const float * d_selm1, int k1,
    const int32_t * d_sel2, const float * d_selm2, int k2,
    int32_t * d_tok_scratch,
    float * out_emb0, float * out_eprev0,
    float * out_xs, float * out_pre1,
    int32_t * out_bpos, int32_t * out_widx,
    int32_t * out_cidx0, int32_t * out_cidx1, int32_t * out_cidx2,
    float * out_mask0, float * out_mask1, float * out_mask2,
    float * out_cmask,
    void * cuda_stream) {
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int x_elems = hc * d_model;
    dfly2_prep_state_and_masks_kernel<<<80, 256, 0, st>>>(
        anchor, prev, a_pos, raw_cap,
        d_x, d_pre, x_elems, hc,
        d_sel0, d_selm0, k0,
        d_sel1, d_selm1, k1,
        d_sel2, d_selm2, k2,
        d_tok_scratch,
        out_xs, out_pre1,
        out_bpos, out_widx,
        out_cidx0, out_cidx1, out_cidx2,
        out_mask0, out_mask1, out_mask2,
        out_cmask);
    strata::kernels::iq_embed_rows(embd_type, d_embd_table, embd_row_bytes, d_tok_scratch, 1, d_model, out_emb0, st);
    strata::kernels::iq_embed_rows(embd_type, d_embd_table, embd_row_bytes, d_tok_scratch + 1, 1, d_model, out_eprev0, st);
}
