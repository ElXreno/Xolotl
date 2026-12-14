#pragma once

#include <cstddef>
#include <cstdint>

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
    void * cuda_stream);
