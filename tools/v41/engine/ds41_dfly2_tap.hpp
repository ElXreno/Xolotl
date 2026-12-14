#pragma once

#include "ds41_dense.hpp"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::v41 {

struct Df2TapHeader {
    char     magic[8];
    uint32_t prompt_len;
    uint32_t emitted_len;
    uint32_t n_steps;
    uint32_t n_uniq_comp;
    uint32_t topk;
    uint32_t d_model;
    uint32_t d_head;
    uint32_t win_len;
    uint32_t idx_topk;
    uint32_t reserved[5];
};
static_assert(sizeof(Df2TapHeader) == 64, "Df2TapHeader size");

struct Df2TapCollector {
    static constexpr int kTopK = 64;
    static constexpr int kWin = 128;
    static constexpr int kIdxTop = 512;
    static constexpr int kTl[3] = { 28, 32, 36 };

    bool active = false;
    int prompt_len = 0;
    int n_steps = 0;
    int64_t D = 0, HC = 0, DH = 0;
    float rms_eps = 1e-20f;

    std::vector<float> onorm;
    ggml_tensor * raw_t[3] = {};
    ggml_tensor * comp_t = nullptr;

    std::vector<int32_t> emitted;
    std::vector<uint16_t> raw_win[3];
    std::vector<int32_t> sel_steps;
    std::vector<float> hfin_steps;
    std::vector<int32_t> tk_id;
    std::vector<float> tk_val;
    std::vector<float> tk_lse;

    std::vector<int32_t> sel_tmp;
    std::vector<float> mask_tmp, x_tmp, pre_tmp, row_f32;
    std::vector<uint8_t> row_bytes;

    void reset() {
        active = false;
        prompt_len = 0;
        n_steps = 0;
        emitted.clear();
        for (int b = 0; b < 3; ++b) raw_win[b].clear();
        sel_steps.clear();
        hfin_steps.clear();
        tk_id.clear();
        tk_val.clear();
        tk_lse.clear();
    }

    void read_raw_row_bf16(ggml_tensor * rt, int pos, uint16_t * dst) {
        if (pos < 0) {
            std::memset(dst, 0, (size_t) DH * sizeof(uint16_t));
            return;
        }
        const int64_t RAW = rt->ne[1];
        const size_t rbytes = rt->nb[1];
        row_bytes.resize(rbytes);
        ggml_backend_tensor_get(rt, row_bytes.data(), (size_t) (pos % RAW) * rbytes, rbytes);
        if (rt->type == GGML_TYPE_BF16) {
            std::memcpy(dst, row_bytes.data(), (size_t) DH * sizeof(uint16_t));
        } else {
            row_f32.resize((size_t) DH);
            const auto * tr = ggml_get_type_traits(rt->type);
            if (rt->type == GGML_TYPE_F32) {
                std::memcpy(row_f32.data(), row_bytes.data(), (size_t) DH * sizeof(float));
            } else {
                tr->to_float(row_bytes.data(), row_f32.data(), DH);
            }
            for (int64_t d = 0; d < DH; ++d) {
                ggml_bf16_t bf = ggml_fp32_to_bf16(row_f32[(size_t) d]);
                std::memcpy(&dst[d], &bf, sizeof(uint16_t));
            }
        }
    }

    bool begin(Ds41Dense & dense, int plen, int reserve_steps = 1024) {
        reset();
        const auto & G = dense.geom();
        D = G.n_embd;
        HC = G.hc;
        DH = G.d_head;
        rms_eps = (float) G.rms_eps;
        if (onorm.empty()) {
            ggml_tensor * on = dense.weight("output_norm.weight");
            if (!on || on->type != GGML_TYPE_F32 || on->ne[0] != D) {
                std::fprintf(stderr, "df2tap: missing F32 output_norm.weight\n");
                return false;
            }
            onorm.resize((size_t) D);
            ggml_backend_tensor_get(on, onorm.data(), 0, (size_t) D * sizeof(float));
        }
        for (int b = 0; b < 3; ++b) {
            int K = 0;
            if (!dense.dfly2_tap(kTl[b], 0, &raw_t[b], &comp_t, sel_tmp, mask_tmp, &K)) {
                std::fprintf(stderr, "df2tap: dfly2_tap init failed: %s\n", dense.last_error().c_str());
                return false;
            }
            raw_win[b].reserve((size_t) (kWin + reserve_steps) * (size_t) DH);
            raw_win[b].resize((size_t) (kWin - 1) * (size_t) DH);
            for (int s = 0; s < kWin - 1; ++s) {
                const int p = plen - kWin + s;
                read_raw_row_bf16(raw_t[b], p, raw_win[b].data() + (size_t) s * (size_t) DH);
            }
        }
        prompt_len = plen;
        sel_steps.reserve((size_t) reserve_steps * 3 * kIdxTop);
        hfin_steps.reserve((size_t) reserve_steps * (size_t) D);
        tk_id.reserve((size_t) reserve_steps * kTopK);
        tk_val.reserve((size_t) reserve_steps * kTopK);
        tk_lse.reserve((size_t) reserve_steps);
        emitted.reserve((size_t) reserve_steps);
        active = true;
        return true;
    }

    bool tap_col(Ds41Dense & dense, const float * logits_row, int nv, int col, int pos) {
        if (!active) return true;
        const int expected = prompt_len - 1 + n_steps;
        if (pos != expected) {
            std::fprintf(stderr, "df2tap: position mismatch got %d expected %d (aborting tap)\n", pos, expected);
            reset();
            return false;
        }
        for (int b = 0; b < 3; ++b) {
            int K = 0;
            ggml_tensor * rt = nullptr;
            ggml_tensor * ct = nullptr;
            if (!dense.dfly2_tap(kTl[b], col, &rt, &ct, sel_tmp, mask_tmp, &K)) {
                std::fprintf(stderr, "df2tap: dfly2_tap col %d failed: %s\n", col, dense.last_error().c_str());
                reset();
                return false;
            }
            raw_t[b] = rt;
            comp_t = ct;
            const size_t old_sz = raw_win[b].size();
            raw_win[b].resize(old_sz + (size_t) DH);
            read_raw_row_bf16(rt, pos, raw_win[b].data() + old_sz);
            for (int s = 0; s < kIdxTop; ++s) {
                const bool ok = s < K && mask_tmp[(size_t) s] == 0.0f && sel_tmp[(size_t) s] >= 0;
                sel_steps.push_back(ok ? sel_tmp[(size_t) s] : -1);
            }
        }
        if (!dense.read_state_cols(col, 1, x_tmp) || !dense.read_pre_col(col, pre_tmp)) {
            std::fprintf(stderr, "df2tap: state read col %d failed: %s\n", col, dense.last_error().c_str());
            reset();
            return false;
        }
        const size_t h0 = hfin_steps.size();
        hfin_steps.resize(h0 + (size_t) D);
        float * hf = hfin_steps.data() + h0;
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int64_t c = 0; c < HC; ++c) {
                acc += pre_tmp[(size_t) c] * x_tmp[(size_t) (c * D + d)];
            }
            hf[d] = acc;
            ss += (double) acc * (double) acc;
        }
        const float rscale = 1.0f / std::sqrt((float) (ss / (double) D) + rms_eps);
        for (int64_t d = 0; d < D; ++d) {
            hf[d] = hf[d] * rscale * onorm[(size_t) d];
        }

        double mx = -INFINITY;
        for (int i = 0; i < nv; ++i) {
            if ((double) logits_row[i] > mx) mx = (double) logits_row[i];
        }
        double se = 0.0;
        int32_t top_i[kTopK];
        float top_v[kTopK];
        int filled = 0;
        int min_pos = 0;
        for (int i = 0; i < nv; ++i) {
            const float lv = logits_row[i];
            se += std::exp((double) lv - mx);
            if (filled < kTopK) {
                top_i[filled] = i;
                top_v[filled] = lv;
                ++filled;
                if (filled == kTopK) {
                    min_pos = 0;
                    for (int j = 1; j < kTopK; ++j) {
                        if (top_v[j] < top_v[min_pos] || (top_v[j] == top_v[min_pos] && top_i[j] > top_i[min_pos])) {
                            min_pos = j;
                        }
                    }
                }
            } else if (lv > top_v[min_pos] || (lv == top_v[min_pos] && i < top_i[min_pos])) {
                top_i[min_pos] = i;
                top_v[min_pos] = lv;
                min_pos = 0;
                for (int j = 1; j < kTopK; ++j) {
                    if (top_v[j] < top_v[min_pos] || (top_v[j] == top_v[min_pos] && top_i[j] > top_i[min_pos])) {
                        min_pos = j;
                    }
                }
            }
        }
        int order[kTopK];
        for (int j = 0; j < filled; ++j) order[j] = j;
        std::sort(order, order + filled, [&](int a, int b) {
            return top_v[a] > top_v[b] || (top_v[a] == top_v[b] && top_i[a] < top_i[b]);
        });
        for (int j = 0; j < kTopK; ++j) {
            if (j < filled) {
                tk_id.push_back(top_i[order[j]]);
                tk_val.push_back(top_v[order[j]]);
            } else {
                tk_id.push_back(0);
                tk_val.push_back(-INFINITY);
            }
        }
        tk_lse.push_back((float) (mx + std::log(se)));
        ++n_steps;
        return true;
    }

    void note_emit(int tok) {
        if (active) emitted.push_back((int32_t) tok);
    }

    bool finish_and_write(const std::string & path, const std::vector<int> & prompt_ids) {
        if (!active) return false;
        if (n_steps < 1 || emitted.empty() || !comp_t) {
            reset();
            return false;
        }
        const int max_valid_row = (int) prompt_ids.size() + (int) emitted.size();
        std::vector<int32_t> uniq;
        uniq.reserve(4096);
        for (int32_t idx : sel_steps) {
            if (idx >= 0 && idx < max_valid_row) uniq.push_back(idx);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        std::vector<int32_t> remap((size_t) std::max(1, max_valid_row), -1);
        for (size_t u = 0; u < uniq.size(); ++u) {
            remap[(size_t) uniq[u]] = (int32_t) u;
        }
        std::vector<int32_t> sel_remap(sel_steps.size(), -1);
        for (size_t i = 0; i < sel_steps.size(); ++i) {
            const int32_t idx = sel_steps[i];
            if (idx >= 0 && idx < max_valid_row) sel_remap[i] = remap[(size_t) idx];
        }

        std::vector<uint16_t> comp_fp16(uniq.size() * (size_t) DH, 0);
        if (!uniq.empty()) {
            const int32_t max_u = uniq.back();
            const size_t crow = comp_t->nb[1];
            std::vector<uint8_t> comp_raw((size_t) (max_u + 1) * crow);
            ggml_backend_tensor_get(comp_t, comp_raw.data(), 0, comp_raw.size());
            const auto * tr = ggml_get_type_traits(comp_t->type);
            row_f32.resize((size_t) DH);
            for (size_t u = 0; u < uniq.size(); ++u) {
                const uint8_t * src = comp_raw.data() + (size_t) uniq[u] * crow;
                if (comp_t->type == GGML_TYPE_F32) {
                    std::memcpy(row_f32.data(), src, (size_t) DH * sizeof(float));
                } else {
                    tr->to_float(src, row_f32.data(), DH);
                }
                uint16_t * dst = comp_fp16.data() + u * (size_t) DH;
                for (int64_t d = 0; d < DH; ++d) {
                    dst[d] = ggml_fp32_to_fp16(row_f32[(size_t) d]);
                }
            }
        }

        std::vector<int32_t> all_toks;
        all_toks.reserve(prompt_ids.size() + emitted.size());
        for (int t : prompt_ids) all_toks.push_back((int32_t) t);
        all_toks.insert(all_toks.end(), emitted.begin(), emitted.end());

        Df2TapHeader hdr {};
        std::memcpy(hdr.magic, "DF2TAP01", 8);
        hdr.prompt_len = (uint32_t) prompt_ids.size();
        hdr.emitted_len = (uint32_t) emitted.size();
        hdr.n_steps = (uint32_t) n_steps;
        hdr.n_uniq_comp = (uint32_t) uniq.size();
        hdr.topk = kTopK;
        hdr.d_model = (uint32_t) D;
        hdr.d_head = (uint32_t) DH;
        hdr.win_len = kWin;
        hdr.idx_topk = kIdxTop;

        const std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            std::fprintf(stderr, "df2tap: cannot open %s\n", tmp.c_str());
            reset();
            return false;
        }
        f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char *>(all_toks.data()), (std::streamsize) (all_toks.size() * sizeof(int32_t)));
        f.write(reinterpret_cast<const char *>(sel_remap.data()), (std::streamsize) (sel_remap.size() * sizeof(int32_t)));
        f.write(reinterpret_cast<const char *>(hfin_steps.data()), (std::streamsize) (hfin_steps.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(tk_id.data()), (std::streamsize) (tk_id.size() * sizeof(int32_t)));
        f.write(reinterpret_cast<const char *>(tk_val.data()), (std::streamsize) (tk_val.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(tk_lse.data()), (std::streamsize) (tk_lse.size() * sizeof(float)));
        for (int b = 0; b < 3; ++b) {
            f.write(reinterpret_cast<const char *>(raw_win[b].data()), (std::streamsize) (raw_win[b].size() * sizeof(uint16_t)));
        }
        if (!comp_fp16.empty()) {
            f.write(reinterpret_cast<const char *>(comp_fp16.data()), (std::streamsize) (comp_fp16.size() * sizeof(uint16_t)));
        }
        f.close();
        if (!f || std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::fprintf(stderr, "df2tap: failed finalizing %s\n", path.c_str());
            reset();
            return false;
        }
        std::fprintf(stderr, "df2tap: wrote %s (prompt=%u emitted=%u steps=%u uniq_comp=%u)\n",
                     path.c_str(), hdr.prompt_len, hdr.emitted_len, hdr.n_steps, hdr.n_uniq_comp);
        reset();
        return true;
    }
};

}
