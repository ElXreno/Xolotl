#include "engine/ds41_dspark_exl3.hpp"
#include "strata/core/exl3_ref.hpp"
#include "strata/kernels/exl3.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <vector>

namespace {

constexpr int kCtas = 408;
constexpr int kThreads = 256;
constexpr int kStateBits = 11;
constexpr int kNumStates = 1 << kStateBits;
constexpr int kPerThread = kNumStates / kThreads;
constexpr int kWarmup = 32;

__host__ __device__ __forceinline__ int step_bits_k2(int pos, int k2) {
    const int ka = k2 >> 1;
    if ((k2 & 1) == 0) return ka;
    return ka + (int) ((0xAAAAu >> (pos & 15)) & 1u);
}

__device__ __forceinline__ float decode_mul1_f32(uint32_t w16) {
    const uint32_t a = __dp4a(w16 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const __half h = __hfma(__ushort_as_half((uint16_t) a), __ushort_as_half(0x1EEEu), __ushort_as_half(0xC931u));
    return __half2float(h);
}

__device__ __forceinline__ uint32_t read_k4_window(const uint16_t * packed64, int step) {
    const int end = 4 * (step + 1);
    int b = (end - 16) & 1023;
    uint32_t code = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int wi = b >> 5;
        const uint32_t w = (uint32_t) packed64[2 * wi] | ((uint32_t) packed64[2 * wi + 1] << 16);
        code = (code << 1) | ((w >> (31 - (b & 31))) & 1u);
        b = (b + 1) & 1023;
    }
    return code;
}

__device__ void pack_tile_u16(const uint8_t * u_steps, int k2, uint16_t * out_u16) {
    uint32_t words[32] = {};
    int end = 0;
    for (int i = 0; i < 256; ++i) {
        const int d = step_bits_k2(i, k2);
        const int b0 = end;
        end += d;
        const uint32_t u = u_steps[i];
        for (int m = 0; m < d; ++m) {
            const uint32_t bit = (u >> (d - 1 - m)) & 1u;
            const int rb = b0 + m;
            words[rb >> 5] |= bit << (31 - (rb & 31));
        }
    }
    const int nw = 4 * k2;
    for (int j = 0; j < nw; ++j) {
        out_u16[2 * j] = (uint16_t) (words[j] & 0xFFFFu);
        out_u16[2 * j + 1] = (uint16_t) (words[j] >> 16);
    }
}

__global__ __launch_bounds__(kThreads, 4)
void viterbi_ddfse_kernel(const uint16_t * __restrict__ in_tr,
                          uint16_t * __restrict__ out_tr,
                          uint8_t * __restrict__ bp_all,
                          int n_tiles, int k2) {
    __shared__ float dp[kNumStates];
    __shared__ uint16_t reg16[kNumStates];
    __shared__ float target[256];
    __shared__ uint16_t bit_off[256];
    __shared__ float red_v[kThreads];
    __shared__ int red_i[kThreads];
    __shared__ uint8_t u_sh[256];

    const int tid = threadIdx.x;
    if (tid == 0) {
        uint16_t cur = 0;
        for (int i = 0; i < 256; ++i) {
            bit_off[i] = cur;
            cur = (uint16_t) (cur + step_bits_k2(i, k2));
        }
    }
    __syncthreads();

    const int total_bits = 128 * k2;
    const int out_tw = 8 * k2;
    uint8_t * bp = bp_all + (size_t) blockIdx.x * 256 * kNumStates;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint16_t * src = in_tr + (size_t) tile * 64;
        target[tid] = decode_mul1_f32(read_k4_window(src, tid));
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int s = tid + j * kThreads;
            dp[s] = 0.0f;
            reg16[s] = (uint16_t) s;
        }
        __syncthreads();

        for (int step = 256 - kWarmup; step < 256; ++step) {
            const int d = step_bits_k2(step, k2);
            const int np = 1 << d;
            const int shift_p = kStateBits - d;
            const float y = target[step];
            float next_v[kPerThread];
            uint16_t next_r[kPerThread];
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int sn = tid + j * kThreads;
                const uint32_t u = (uint32_t) (sn & (np - 1));
                const int base = sn >> d;
                float best_c = 1e30f;
                uint16_t best_r = 0u;
                for (int p = 0; p < np; ++p) {
                    const int sp = base | (p << shift_p);
                    const uint32_t w16 = (((uint32_t) reg16[sp] << d) | u) & 0xFFFFu;
                    const float df = decode_mul1_f32(w16) - y;
                    const float c = dp[sp] + df * df;
                    if (c < best_c) { best_c = c; best_r = (uint16_t) w16; }
                }
                next_v[j] = best_c;
                next_r[j] = best_r;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int sn = tid + j * kThreads;
                dp[sn] = next_v[j];
                reg16[sn] = next_r[j];
            }
            __syncthreads();
        }

        float loc_v = 1e30f;
        int loc_i = 0;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int s = tid + j * kThreads;
            if (dp[s] < loc_v) { loc_v = dp[s]; loc_i = s; }
        }
        red_v[tid] = loc_v;
        red_i[tid] = loc_i;
        __syncthreads();
        for (int m = kThreads >> 1; m > 0; m >>= 1) {
            if (tid < m && red_v[tid + m] < red_v[tid]) {
                red_v[tid] = red_v[tid + m];
                red_i[tid] = red_i[tid + m];
            }
            __syncthreads();
        }
        const uint16_t s0_16 = reg16[red_i[0]];
        const int s0_low = (int) (s0_16 & (kNumStates - 1));
        __syncthreads();

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int s = tid + j * kThreads;
            dp[s] = (s == s0_low) ? 0.0f : 1e20f;
            reg16[s] = s0_16;
        }
        __syncthreads();

        for (int step = 0; step < 256; ++step) {
            const int d = step_bits_k2(step, k2);
            const int np = 1 << d;
            const int shift_p = kStateBits - d;
            const int b0 = (int) bit_off[step];
            const float y = target[step];

            uint32_t req_mask = 0u;
            uint32_t req_val = 0u;
            if (b0 + d > total_bits - 16) {
                for (int m = 0; m < d; ++m) {
                    const int rb = b0 + m;
                    if (rb >= total_bits - 16) {
                        const uint32_t bit = ((uint32_t) s0_16 >> (total_bits - 1 - rb)) & 1u;
                        const int sh = d - 1 - m;
                        req_mask |= (1u << sh);
                        req_val |= (bit << sh);
                    }
                }
            }

            float next_v[kPerThread];
            uint16_t next_r[kPerThread];
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int sn = tid + j * kThreads;
                const uint32_t u = (uint32_t) (sn & (np - 1));
                if ((u & req_mask) != req_val) {
                    next_v[j] = 1e20f;
                    next_r[j] = 0u;
                    bp[(size_t) step * kNumStates + sn] = 0u;
                    continue;
                }
                const int base = sn >> d;
                float best_c = 1e20f;
                uint16_t best_r = 0u;
                uint8_t best_p = 0u;
                for (int p = 0; p < np; ++p) {
                    const int sp = base | (p << shift_p);
                    const float parent = dp[sp];
                    if (parent >= 1e19f) continue;
                    const uint32_t w16 = (((uint32_t) reg16[sp] << d) | u) & 0xFFFFu;
                    const float df = decode_mul1_f32(w16) - y;
                    const float c = parent + df * df;
                    if (c < best_c) {
                        best_c = c;
                        best_r = (uint16_t) w16;
                        best_p = (uint8_t) p;
                    }
                }
                next_v[j] = best_c;
                next_r[j] = best_r;
                bp[(size_t) step * kNumStates + sn] = best_p;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int sn = tid + j * kThreads;
                dp[sn] = next_v[j];
                reg16[sn] = next_r[j];
            }
            __syncthreads();
        }

        if (tid == 0) {
            int s = s0_low;
            for (int step = 255; step >= 0; --step) {
                const int d = step_bits_k2(step, k2);
                u_sh[step] = (uint8_t) (s & ((1 << d) - 1));
                const int p = (int) bp[(size_t) step * kNumStates + s];
                s = (s >> d) | (p << (kStateBits - d));
            }
            pack_tile_u16(u_sh, k2, out_tr + (size_t) tile * out_tw);
        }
        __syncthreads();
    }
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

size_t expert_bytes_for_k2(int n_embd, int n_ff, int k2) {
    return 2 * strata::kernels::exl3::record_bytes(n_embd, n_ff, k2) +
           strata::kernels::exl3::record_bytes(n_ff, n_embd, k2);
}

void check_cuda(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

}

int main(int argc, char ** argv) {
    std::string in_path, out_path, counts_path;
    double budget_gib = 2.22;
    double count_exp = 0.70;
    int min_k2 = 2;
    int max_k2 = 8;
    int active_min_k2 = 3;
    bool int_k = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--in") in_path = nx();
        else if (a == "--out") out_path = nx();
        else if (a == "--counts") counts_path = nx();
        else if (a == "--budget-gib") budget_gib = std::atof(nx().c_str());
        else if (a == "--count-exp") count_exp = std::atof(nx().c_str());
        else if (a == "--min-k2") min_k2 = std::atoi(nx().c_str());
        else if (a == "--max-k2") max_k2 = std::atoi(nx().c_str());
        else if (a == "--active-min-k2") active_min_k2 = std::atoi(nx().c_str());
        else if (a == "--int-k") int_k = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: requant_dspark_exl3 --in dspark-k4.exl3 --out dspark.exl3 [--counts counts.txt] [--budget-gib 2.22]\n");
        return 2;
    }

    FILE * fin = std::fopen(in_path.c_str(), "rb");
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", in_path.c_str()); return 1; }
    Ds41DSparkExl3Header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fin) != 1 || std::memcmp(hdr.magic, "XOL3DSP1", 8) != 0) {
        std::fprintf(stderr, "invalid XOL3DSP1 header\n");
        return 1;
    }
    const int nb = (int) hdr.n_blocks;
    const int ne = (int) hdr.n_experts;
    const int d = (int) hdr.n_embd;
    const int ff = (int) hdr.n_ff;
    const int total_exp = nb * ne;

    std::vector<uint16_t> gate_w((size_t) total_exp * d);
    std::vector<float> gate_b((size_t) total_exp);
    std::vector<Ds41DSparkExl3Entry> in_ent((size_t) total_exp);
    std::fseek(fin, (long) hdr.gate_w_off, SEEK_SET);
    if (std::fread(gate_w.data(), 2, gate_w.size(), fin) != gate_w.size()) return 1;
    std::fseek(fin, (long) hdr.gate_b_off, SEEK_SET);
    if (std::fread(gate_b.data(), 4, gate_b.size(), fin) != gate_b.size()) return 1;
    std::fseek(fin, (long) hdr.table_off, SEEK_SET);
    if (std::fread(in_ent.data(), sizeof(Ds41DSparkExl3Entry), in_ent.size(), fin) != in_ent.size()) return 1;

    std::vector<double> weights((size_t) total_exp, 1.0);
    std::vector<bool> is_active((size_t) total_exp, false);
    if (!counts_path.empty()) {
        std::ifstream cf(counts_path);
        for (int b = 0; b < nb; ++b) {
            double blk_sum = 0.0;
            std::vector<double> c((size_t) ne, 0.0);
            for (int e = 0; e < ne; ++e) {
                long long v = 0;
                if (cf >> v) c[(size_t) e] = (double) v;
                blk_sum += c[(size_t) e];
            }
            const double blk_prio = (b == 0) ? 2.5 : (b == 1) ? 1.35 : 1.0;
            const double eps = std::max(1.0, blk_sum * 0.0001);
            for (int e = 0; e < ne; ++e) {
                if (c[(size_t) e] >= blk_sum * 0.001) is_active[(size_t) (b * ne + e)] = true;
                const double frac = (c[(size_t) e] + eps) / (blk_sum + ne * eps);
                weights[(size_t) (b * ne + e)] = blk_prio * std::pow(frac, count_exp);
            }
        }
    }

    const int step_k2 = int_k ? 2 : 1;
    if (int_k) {
        if (min_k2 & 1) ++min_k2;
        if (max_k2 & 1) --max_k2;
        if (active_min_k2 & 1) ++active_min_k2;
    }
    max_k2 = std::clamp(max_k2, 2, 8);
    min_k2 = std::clamp(min_k2, 2, max_k2);
    const uint64_t budget_bytes = (uint64_t) (budget_gib * 1073741824.0);
    std::vector<int> k2_plan((size_t) total_exp, min_k2);
    for (int i = 0; i < total_exp; ++i) {
        if (is_active[(size_t) i]) k2_plan[(size_t) i] = std::clamp(std::max(min_k2, active_min_k2), 2, max_k2);
    }
    uint64_t cur_bytes = 0;
    for (int i = 0; i < total_exp; ++i) cur_bytes += expert_bytes_for_k2(d, ff, k2_plan[(size_t) i]);
    if (cur_bytes > budget_bytes) {
        std::fill(k2_plan.begin(), k2_plan.end(), min_k2);
        cur_bytes = 0;
        for (int i = 0; i < total_exp; ++i) cur_bytes += expert_bytes_for_k2(d, ff, k2_plan[(size_t) i]);
    }

    struct Item {
        double gain_per_byte;
        int idx;
        int from_k2;
        bool operator<(const Item & o) const { return gain_per_byte < o.gain_per_byte; }
    };
    auto make_item = [&](int idx, int k2) -> Item {
        const double k = 0.5 * k2;
        const double nk = 0.5 * (k2 + step_k2);
        const double dist_drop = weights[(size_t) idx] * (std::pow(4.0, -k) - std::pow(4.0, -nk));
        const size_t db = expert_bytes_for_k2(d, ff, k2 + step_k2) - expert_bytes_for_k2(d, ff, k2);
        return {dist_drop / (double) db, idx, k2};
    };
    std::priority_queue<Item> pq;
    for (int i = 0; i < total_exp; ++i) {
        if (k2_plan[(size_t) i] + step_k2 <= max_k2) pq.push(make_item(i, k2_plan[(size_t) i]));
    }
    while (!pq.empty()) {
        Item top = pq.top();
        pq.pop();
        if (k2_plan[(size_t) top.idx] != top.from_k2) continue;
        const int nk2 = top.from_k2 + step_k2;
        const uint64_t add = expert_bytes_for_k2(d, ff, nk2) - expert_bytes_for_k2(d, ff, top.from_k2);
        if (cur_bytes + add > budget_bytes) continue;
        cur_bytes += add;
        k2_plan[(size_t) top.idx] = nk2;
        if (nk2 + step_k2 <= max_k2) pq.push(make_item(top.idx, nk2));
    }

    int hist[9] = {};
    for (int k2 : k2_plan) ++hist[k2];
    std::fprintf(stderr, "EAQ plan: total %.3f GiB (budget %.3f GiB) | K=1.0:%d K=1.5:%d K=2.0:%d K=2.5:%d K=3.0:%d K=3.5:%d K=4.0:%d\n",
                 (double) cur_bytes / 1073741824.0, budget_gib,
                 hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8]);

    const int n_tiles = (d / 16) * (ff / 16);
    uint16_t * d_in_tr = nullptr;
    uint16_t * d_out_tr = nullptr;
    uint8_t * d_bp = nullptr;
    check_cuda(cudaMalloc((void **) &d_in_tr, (size_t) n_tiles * 64 * sizeof(uint16_t)), "in_tr");
    check_cuda(cudaMalloc((void **) &d_out_tr, (size_t) n_tiles * 64 * sizeof(uint16_t)), "out_tr");
    check_cuda(cudaMalloc((void **) &d_bp, (size_t) kCtas * 256 * kNumStates * sizeof(uint8_t)), "bp");

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) { std::fprintf(stderr, "cannot create %s\n", out_path.c_str()); return 1; }

    Ds41DSparkExl3Header ohdr = hdr;
    ohdr.gate_w_off = align256(sizeof(Ds41DSparkExl3Header));
    ohdr.gate_b_off = align256(ohdr.gate_w_off + gate_w.size() * sizeof(uint16_t));
    ohdr.table_off = align256(ohdr.gate_b_off + gate_b.size() * sizeof(float));
    ohdr.data_off = align256(ohdr.table_off + (size_t) total_exp * sizeof(Ds41DSparkExl3Entry));

    std::vector<uint8_t> zpad(ohdr.data_off, 0);
    std::fwrite(zpad.data(), 1, zpad.size(), fout);
    std::fseek(fout, (long) ohdr.gate_w_off, SEEK_SET);
    std::fwrite(gate_w.data(), sizeof(uint16_t), gate_w.size(), fout);
    std::fseek(fout, (long) ohdr.gate_b_off, SEEK_SET);
    std::fwrite(gate_b.data(), sizeof(float), gate_b.size(), fout);
    std::fseek(fout, (long) ohdr.data_off, SEEK_SET);

    std::vector<Ds41DSparkExl3Entry> out_ent((size_t) total_exp);
    double snr_num[9] = {}, snr_den[9] = {};
    int checked[9] = {};
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t out_rel = 0;

    for (int idx = 0; idx < total_exp; ++idx) {
        const int target_k2 = k2_plan[(size_t) idx];
        const auto & ie = in_ent[(size_t) idx];
        std::vector<uint8_t> in_blob(ie.bytes);
        std::fseek(fin, (long) (hdr.data_off + ie.rel_off), SEEK_SET);
        if (std::fread(in_blob.data(), 1, ie.bytes, fin) != ie.bytes) return 1;

        if (target_k2 == 8) {
            std::fwrite(in_blob.data(), 1, in_blob.size(), fout);
            out_ent[(size_t) idx] = {out_rel, (uint32_t) in_blob.size(), 8, 8, 8, 0, 0};
            out_rel += in_blob.size();
            continue;
        }

        std::vector<uint8_t> out_blob;
        out_blob.reserve(expert_bytes_for_k2(d, ff, target_k2));
        const uint8_t * p = in_blob.data();
        for (int role = 0; role < 3; ++role) {
            const uint16_t in_k2 = *(const uint16_t *) (p + 4);
            const uint16_t cb = *(const uint16_t *) (p + 6);
            const int rk = (int) *(const uint32_t *) (p + 8);
            const int rn = (int) *(const uint32_t *) (p + 12);
            const uint8_t * suh = p + 16;
            const uint8_t * svh = suh + 2 * (size_t) rk;
            const uint16_t * tr_in = (const uint16_t *) (svh + 2 * (size_t) rn);
            p += strata::kernels::exl3::record_bytes(rk, rn, in_k2);

            check_cuda(cudaMemcpy(d_in_tr, tr_in, (size_t) n_tiles * 64 * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D tr");
            viterbi_ddfse_kernel<<<kCtas, kThreads>>>(d_in_tr, d_out_tr, d_bp, n_tiles, target_k2);
            check_cuda(cudaGetLastError(), "viterbi launch");

            const size_t out_tr_u16 = (size_t) n_tiles * 8 * target_k2;
            const size_t rec_sz = strata::kernels::exl3::record_bytes(rk, rn, target_k2);
            const size_t base_off = out_blob.size();
            out_blob.resize(base_off + rec_sz, 0);
            uint8_t * dst = out_blob.data() + base_off;
            std::memcpy(dst, "EXL3", 4);
            *(uint16_t *) (dst + 4) = (uint16_t) target_k2;
            *(uint16_t *) (dst + 6) = cb;
            *(uint32_t *) (dst + 8) = (uint32_t) rk;
            *(uint32_t *) (dst + 12) = (uint32_t) rn;
            std::memcpy(dst + 16, suh, 2 * (size_t) rk);
            std::memcpy(dst + 16 + 2 * (size_t) rk, svh, 2 * (size_t) rn);
            uint16_t * tr_out = (uint16_t *) (dst + 16 + 2 * (size_t) rk + 2 * (size_t) rn);
            check_cuda(cudaMemcpy(tr_out, d_out_tr, out_tr_u16 * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H tr");

            if (checked[target_k2] < 32) {
                uint16_t ref16[256], got16[256];
                strata::core::exl3::decode_tile(tr_in, 4.0, strata::core::exl3::Codebook::Mul1, ref16);
                strata::core::exl3::decode_tile(tr_out, 0.5 * target_k2, strata::core::exl3::Codebook::Mul1, got16);
                for (int q = 0; q < 256; ++q) {
                    const double rv = strata::core::exl3::f16_to_double(ref16[q]);
                    const double gv = strata::core::exl3::f16_to_double(got16[q]);
                    snr_num[target_k2] += rv * rv;
                    snr_den[target_k2] += (rv - gv) * (rv - gv);
                }
                ++checked[target_k2];
            }
        }
        std::fwrite(out_blob.data(), 1, out_blob.size(), fout);
        out_ent[(size_t) idx] = {
            out_rel, (uint32_t) out_blob.size(),
            (uint16_t) target_k2, (uint16_t) target_k2, (uint16_t) target_k2, 0, 0
        };
        out_rel += out_blob.size();

        if ((idx + 1) % 32 == 0 || idx + 1 == total_exp) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "quantized %d / %d experts (%.1f s, %.2f GiB)\n",
                         idx + 1, total_exp, sec, (double) out_rel / 1073741824.0);
        }
    }

    ohdr.data_bytes = out_rel;
    std::fseek(fout, (long) ohdr.table_off, SEEK_SET);
    std::fwrite(out_ent.data(), sizeof(Ds41DSparkExl3Entry), out_ent.size(), fout);
    std::fseek(fout, 0, SEEK_SET);
    std::fwrite(&ohdr, sizeof(ohdr), 1, fout);
    std::fclose(fout);
    std::fclose(fin);

    for (int k2 = 2; k2 <= 7; ++k2) {
        if (checked[k2] > 0 && snr_den[k2] > 0.0) {
            const double db = 10.0 * std::log10(snr_num[k2] / snr_den[k2]);
            std::fprintf(stderr, "verify K=%.1f: SNR = %.2f dB (%d tiles checked against exl3_ref)\n",
                         0.5 * k2, db, checked[k2]);
        }
    }
    return 0;
}
