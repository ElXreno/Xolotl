#include "engine/ds41_dspark_exl3.hpp"
#include "strata/core/exl3_ref.hpp"
#include "strata/kernels/exl3.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <queue>
#include <sstream>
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
void viterbi_f32_kernel(const float * __restrict__ in_ring,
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
        target[tid] = in_ring[(size_t) tile * 256 + tid];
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

__global__ void hadamard_prep_kernel(float * __restrict__ w,
                                     const float * __restrict__ inv_suh,
                                     const float * __restrict__ inv_svh,
                                     int rk, int rn) {
    const int idx = blockIdx.x;
    if (idx < rk) {
        float * row = w + (size_t) idx * rn;
        const float su = inv_suh[idx];
        for (int nb = threadIdx.x * 128; nb < rn; nb += blockDim.x * 128) {
            float v[128];
            for (int i = 0; i < 128; ++i) v[i] = row[nb + i] * su * inv_svh[nb + i];
            for (int step = 1; step < 128; step <<= 1) {
                for (int i = 0; i < 128; i += 2 * step) {
                    for (int j = 0; j < step; ++j) {
                        const float a = v[i + j], b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                }
            }
            const float r = 0.08838834764831845f;
            for (int i = 0; i < 128; ++i) row[nb + i] = v[i] * r;
        }
    }
}

__global__ void hadamard_col_kernel(float * __restrict__ w, int rk, int rn) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= rn) return;
    for (int kb = 0; kb < rk; kb += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = w[(size_t) (kb + i) * rn + c];
        for (int step = 1; step < 128; step <<= 1) {
            for (int i = 0; i < 128; i += 2 * step) {
                for (int j = 0; j < step; ++j) {
                    const float a = v[i + j], b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
            }
        }
        const float r = 0.08838834764831845f;
        for (int i = 0; i < 128; ++i) w[(size_t) (kb + i) * rn + c] = v[i] * r;
    }
}

__global__ void pack_ring_kernel(const float * __restrict__ what, float * __restrict__ out_ring, int rn) {
    const int tile = blockIdx.x;
    const int tns = rn / 16;
    const int tk = tile / tns;
    const int tn = tile % tns;
    const int i = threadIdx.x;
    const int t = i >> 3, j = i & 7;
    const int r = 2 * (t & 3) + (j & 1) + ((j & 2) ? 8 : 0);
    const int c = (t >> 2) + ((j & 4) ? 8 : 0);
    out_ring[(size_t) tile * 256 + i] = what[(size_t) (tk * 16 + r) * rn + (tn * 16 + c)];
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

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct TensorLoc {
    int fd = -1;
    std::string dtype;
    int64_t r = 0, c = 0;
    uint64_t off = 0, bytes = 0;
};

class ShardDir {
public:
    std::map<std::string, TensorLoc> map;
    std::vector<int> fds;

    ~ShardDir() {
        for (int fd : fds) if (fd >= 0) ::close(fd);
    }

    bool open_shard(const std::string & path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        fds.push_back(fd);
        uint64_t hlen = 0;
        if (::pread(fd, &hlen, 8, 0) != 8) return false;
        std::string hdr((size_t) hlen, '\0');
        size_t got = 0;
        while (got < hlen) {
            ssize_t n = ::pread(fd, hdr.data() + got, hlen - got, 8 + got);
            if (n <= 0) return false;
            got += (size_t) n;
        }
        const uint64_t base = 8 + hlen;
        size_t pos = 0;
        while (pos < hdr.size()) {
            size_t k1 = hdr.find('"', pos);
            if (k1 == std::string::npos) break;
            size_t k2 = hdr.find('"', k1 + 1);
            if (k2 == std::string::npos) break;
            std::string key = hdr.substr(k1 + 1, k2 - k1 - 1);
            size_t brace = hdr.find('{', k2);
            if (brace == std::string::npos) break;
            int depth = 1;
            size_t end = brace + 1;
            for (; end < hdr.size() && depth > 0; ++end) {
                if (hdr[end] == '{') ++depth;
                else if (hdr[end] == '}') --depth;
            }
            std::string body = hdr.substr(brace, end - brace);
            pos = end;
            if (key == "__metadata__") continue;

            auto find_str = [&](const char * field) -> std::string {
                size_t p = body.find(field);
                if (p == std::string::npos) return "";
                size_t q1 = body.find('"', p + std::strlen(field));
                size_t q2 = body.find('"', q1 + 1);
                return body.substr(q1 + 1, q2 - q1 - 1);
            };
            auto find_arr = [&](const char * field) -> std::vector<int64_t> {
                std::vector<int64_t> res;
                size_t p = body.find(field);
                if (p == std::string::npos) return res;
                size_t b1 = body.find('[', p);
                size_t b2 = body.find(']', b1);
                std::string s = body.substr(b1 + 1, b2 - b1 - 1);
                const char * cur = s.c_str();
                while (*cur) {
                    while (*cur == ' ' || *cur == ',') ++cur;
                    if (!*cur) break;
                    char * nxt = nullptr;
                    long long v = std::strtoll(cur, &nxt, 10);
                    if (nxt == cur) break;
                    res.push_back((int64_t) v);
                    cur = nxt;
                }
                return res;
            };
            TensorLoc loc;
            loc.fd = fd;
            loc.dtype = find_str("\"dtype\"");
            auto sh = find_arr("\"shape\"");
            auto offs = find_arr("\"data_offsets\"");
            if (offs.size() != 2) continue;
            loc.r = sh.size() >= 1 ? sh[0] : 1;
            loc.c = sh.size() >= 2 ? sh[1] : 1;
            loc.off = base + (uint64_t) offs[0];
            loc.bytes = (uint64_t) (offs[1] - offs[0]);
            map[key] = loc;
        }
        return true;
    }

    void read_raw(const std::string & key, void * dst, size_t expect) const {
        auto it = map.find(key);
        if (it == map.end()) {
            std::fprintf(stderr, "missing tensor: %s\n", key.c_str());
            std::exit(1);
        }
        if (it->second.bytes != expect) {
            std::fprintf(stderr, "tensor %s size mismatch: got %llu expected %zu\n",
                         key.c_str(), (unsigned long long) it->second.bytes, expect);
            std::exit(1);
        }
        uint8_t * p = (uint8_t *) dst;
        size_t done = 0;
        while (done < expect) {
            ssize_t n = ::pread(it->second.fd, p + done, expect - done, (off_t) (it->second.off + done));
            if (n <= 0) { std::fprintf(stderr, "short pread on %s\n", key.c_str()); std::exit(1); }
            done += (size_t) n;
        }
    }

    void read_f32_1d_or_2d(const std::string & key, float * out, size_t n_elem) const {
        auto it = map.find(key);
        if (it == map.end()) { std::fprintf(stderr, "missing %s\n", key.c_str()); std::exit(1); }
        const std::string & dt = it->second.dtype;
        if (dt == "F32") {
            read_raw(key, out, n_elem * 4);
        } else if (dt == "BF16") {
            std::vector<uint16_t> tmp(n_elem);
            read_raw(key, tmp.data(), n_elem * 2);
            for (size_t i = 0; i < n_elem; ++i) {
                uint32_t bits = (uint32_t) tmp[i] << 16;
                float v;
                std::memcpy(&v, &bits, 4);
                out[i] = v;
            }
        } else if (dt == "F16") {
            std::vector<uint16_t> tmp(n_elem);
            read_raw(key, tmp.data(), n_elem * 2);
            for (size_t i = 0; i < n_elem; ++i) out[i] = (float) strata::core::exl3::f16_to_double(tmp[i]);
        } else {
            std::fprintf(stderr, "unsupported dense dtype %s for %s\n", dt.c_str(), key.c_str());
            std::exit(1);
        }
    }

    void read_fp4_transposed(const std::string & prefix, int rk, int rn, float * w_exl3) const {
        static constexpr float kLut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const size_t packed_cols = (size_t) rk / 2;
        const size_t scale_cols = (size_t) rk / 32;
        std::vector<uint8_t> codes((size_t) rn * packed_cols);
        std::vector<uint8_t> scales((size_t) rn * scale_cols);
        read_raw(prefix + ".weight", codes.data(), codes.size());
        read_raw(prefix + ".scale", scales.data(), scales.size());

        for (int out_c = 0; out_c < rn; ++out_c) {
            const uint8_t * crow = codes.data() + (size_t) out_c * packed_cols;
            const uint8_t * srow = scales.data() + (size_t) out_c * scale_cols;
            for (int sb = 0; sb < rk / 32; ++sb) {
                const float sc = std::ldexp(1.0f, (int) srow[sb] - 127);
                const uint8_t * cb = crow + sb * 16;
                const int r_base = sb * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = cb[j];
                    w_exl3[(size_t) (r_base + 2 * j) * rn + out_c] = kLut[byte & 15] * sc;
                    w_exl3[(size_t) (r_base + 2 * j + 1) * rn + out_c] = kLut[byte >> 4] * sc;
                }
            }
        }
    }
};

}

int main(int argc, char ** argv) {
    std::string src_dir, out_path, counts_path;
    double budget_gib = 3.10;
    double count_exp = 1.00;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--src-dir") src_dir = nx();
        else if (a == "--out") out_path = nx();
        else if (a == "--counts") counts_path = nx();
        else if (a == "--budget-gib") budget_gib = std::atof(nx().c_str());
        else if (a == "--count-exp") count_exp = std::atof(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (src_dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: quant_dfly2_exl3 --src-dir DIR --out dfly2.exl3 [--counts counts.txt] [--budget-gib 3.10]\n");
        return 2;
    }

    ShardDir sd;
    if (!sd.open_shard(src_dir + "/model.safetensors")) {
        for (const char * sh : {
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors"
        }) {
            if (!sd.open_shard(src_dir + "/" + sh)) {
                std::fprintf(stderr, "failed opening shard %s/%s\n", src_dir.c_str(), sh);
                return 1;
            }
        }
    }
    std::fprintf(stderr, "indexed %zu safetensors entries across %zu shards\n", sd.map.size(), sd.fds.size());

    constexpr int nb = 3, ne = 128, d = 5120, ff = 2304;
    constexpr int total_exp = nb * ne;

    std::vector<uint16_t> gate_w((size_t) total_exp * d);
    std::vector<float> gate_b((size_t) total_exp);
    std::vector<float> tmp_gw((size_t) ne * d);
    for (int b = 0; b < nb; ++b) {
        sd.read_f32_1d_or_2d("model.layers." + std::to_string(b) + ".ffn.gate.weight", tmp_gw.data(), tmp_gw.size());
        for (size_t i = 0; i < tmp_gw.size(); ++i) {
            gate_w[(size_t) b * ne * d + i] = strata::core::exl3::double_to_f16(tmp_gw[i]);
        }
        sd.read_f32_1d_or_2d("model.layers." + std::to_string(b) + ".ffn.gate.bias", gate_b.data() + (size_t) b * ne, ne);
    }

    std::vector<double> weights((size_t) total_exp, 1.0);
    std::vector<bool> is_active((size_t) total_exp, false);
    if (!counts_path.empty()) {
        std::ifstream cf(counts_path);
        if (!cf) {
            std::fprintf(stderr, "cannot open counts file %s\n", counts_path.c_str());
            return 1;
        }
        std::vector<std::vector<double>> raw_c((size_t) nb, std::vector<double>((size_t) ne, 0.0));
        bool have_counts = false;
        int row_idx = 0;
        for (std::string line; std::getline(cf, line);) {
            std::istringstream ls(line);
            std::vector<long long> vals;
            long long v = 0;
            while (ls >> v) vals.push_back(v);
            if (vals.empty()) continue;
            if (vals.size() == 3 && vals[0] >= 0 && vals[0] < nb && vals[1] >= 0 && vals[1] < ne) {
                raw_c[(size_t) vals[0]][(size_t) vals[1]] = (double) vals[2];
                have_counts = true;
            } else if (vals.size() == (size_t) ne && row_idx < nb) {
                for (int e = 0; e < ne; ++e) raw_c[(size_t) row_idx][(size_t) e] = (double) vals[(size_t) e];
                ++row_idx;
                have_counts = true;
            }
        }
        if (have_counts) {
            for (int b = 0; b < nb; ++b) {
                double blk_sum = 0.0;
                for (int e = 0; e < ne; ++e) blk_sum += raw_c[(size_t) b][(size_t) e];
                const double blk_prio = (b == 0) ? 1.25 : (b == 1) ? 1.10 : 1.0;
                const double eps = std::max(1.0, blk_sum * 0.0001);
                for (int e = 0; e < ne; ++e) {
                    if (raw_c[(size_t) b][(size_t) e] >= blk_sum * 0.001) is_active[(size_t) (b * ne + e)] = true;
                    const double frac = (raw_c[(size_t) b][(size_t) e] + eps) / (blk_sum + ne * eps);
                    weights[(size_t) (b * ne + e)] = blk_prio * std::pow(frac, count_exp);
                }
            }
        }
    }

    int min_k2 = 2, max_k2 = 8, active_min_k2 = 4;
    const int step_k2 = 2;
    const uint64_t budget_bytes = (uint64_t) (budget_gib * 1073741824.0);
    std::vector<int> k2_plan((size_t) total_exp, min_k2);
    for (int i = 0; i < total_exp; ++i) {
        if (is_active[(size_t) i]) k2_plan[(size_t) i] = active_min_k2;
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
    std::fprintf(stderr, "DFly2 EXL3 plan: %.3f GiB | K=1:%d K=2:%d K=3:%d K=4:%d\n",
                 (double) cur_bytes / 1073741824.0, hist[2], hist[4], hist[6], hist[8]);

    const int n_tiles = (d / 16) * (ff / 16);
    float * d_w = nullptr;
    float * d_inv_suh = nullptr;
    float * d_inv_svh = nullptr;
    float * d_ring = nullptr;
    uint16_t * d_out_tr = nullptr;
    uint8_t * d_bp = nullptr;
    check_cuda(cudaMalloc((void **) &d_w, (size_t) d * ff * sizeof(float)), "d_w");
    check_cuda(cudaMalloc((void **) &d_inv_suh, (size_t) std::max(d, ff) * sizeof(float)), "d_inv_suh");
    check_cuda(cudaMalloc((void **) &d_inv_svh, (size_t) std::max(d, ff) * sizeof(float)), "d_inv_svh");
    check_cuda(cudaMalloc((void **) &d_ring, (size_t) n_tiles * 256 * sizeof(float)), "d_ring");
    check_cuda(cudaMalloc((void **) &d_out_tr, (size_t) n_tiles * 64 * sizeof(uint16_t)), "d_out_tr");
    check_cuda(cudaMalloc((void **) &d_bp, (size_t) kCtas * 256 * kNumStates * sizeof(uint8_t)), "d_bp");

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) { std::fprintf(stderr, "cannot create %s\n", out_path.c_str()); return 1; }

    Ds41DSparkExl3Header ohdr{};
    std::memcpy(ohdr.magic, "XOL3DSP1", 8);
    ohdr.version = 1;
    ohdr.n_blocks = nb;
    ohdr.n_experts = ne;
    ohdr.n_embd = d;
    ohdr.n_ff = ff;
    ohdr.swiglu_limit = 10.0f;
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

    struct RoleSpec { const char * sfx; int rk; int rn; };
    const RoleSpec roles[3] = {{"w1", d, ff}, {"w3", d, ff}, {"w2", ff, d}};

    std::vector<Ds41DSparkExl3Entry> out_ent((size_t) total_exp);
    std::vector<float> h_w((size_t) d * ff);
    double snr_num[9] = {}, snr_den[9] = {};
    int checked[9] = {};
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t out_rel = 0;

    for (int idx = 0; idx < total_exp; ++idx) {
        const int b = idx / ne;
        const int e = idx % ne;
        const int target_k2 = k2_plan[(size_t) idx];
        std::vector<uint8_t> out_blob;
        out_blob.reserve(expert_bytes_for_k2(d, ff, target_k2));

        for (int role = 0; role < 3; ++role) {
            const int rk = roles[role].rk;
            const int rn = roles[role].rn;
            const std::string pfx = "model.layers." + std::to_string(b) + ".ffn.experts." + std::to_string(e) + "." + roles[role].sfx;
            sd.read_fp4_transposed(pfx, rk, rn, h_w.data());

            std::vector<double> u((size_t) rk, 1.0), v((size_t) rn, 1.0);
            for (int it = 0; it < 4; ++it) {
                for (int c = 0; c < rn; ++c) v[(size_t) c] = 0.0;
                for (int r = 0; r < rk; ++r) {
                    const double inv_u2 = 1.0 / (u[(size_t) r] * u[(size_t) r]);
                    const float * row = h_w.data() + (size_t) r * rn;
                    for (int c = 0; c < rn; ++c) {
                        const double x = row[c];
                        v[(size_t) c] += x * x * inv_u2;
                    }
                }
                for (int c = 0; c < rn; ++c) {
                    v[(size_t) c] = std::max(1e-7, std::sqrt(v[(size_t) c] / (double) rk));
                }
                std::vector<double> inv_v2((size_t) rn);
                for (int c = 0; c < rn; ++c) inv_v2[(size_t) c] = 1.0 / (v[(size_t) c] * v[(size_t) c]);
                for (int r = 0; r < rk; ++r) {
                    double s = 0.0;
                    const float * row = h_w.data() + (size_t) r * rn;
                    for (int c = 0; c < rn; ++c) {
                        const double x = row[c];
                        s += x * x * inv_v2[(size_t) c];
                    }
                    u[(size_t) r] = std::max(1e-7, std::sqrt(s / (double) rn));
                }
            }

            std::vector<uint16_t> suh16((size_t) rk), svh16((size_t) rn);
            std::vector<float> inv_suh((size_t) rk), inv_svh((size_t) rn);
            for (int r = 0; r < rk; ++r) {
                const double sgn = (splitmix64(((uint64_t) idx << 32) | ((uint64_t) role << 24) | (uint64_t) r) & 1ull) ? -1.0 : 1.0;
                uint16_t h = strata::core::exl3::double_to_f16(sgn * u[(size_t) r]);
                double qv = strata::core::exl3::f16_to_double(h);
                if (std::fabs(qv) < 1e-7) {
                    h = strata::core::exl3::double_to_f16(sgn * 1e-4);
                    qv = strata::core::exl3::f16_to_double(h);
                }
                suh16[(size_t) r] = h;
                inv_suh[(size_t) r] = (float) (1.0 / qv);
            }
            for (int c = 0; c < rn; ++c) {
                const double sgn = (splitmix64(((uint64_t) idx << 32) | ((uint64_t) (role + 8) << 24) | (uint64_t) c) & 1ull) ? -1.0 : 1.0;
                uint16_t h = strata::core::exl3::double_to_f16(sgn * v[(size_t) c]);
                double qv = strata::core::exl3::f16_to_double(h);
                if (std::fabs(qv) < 1e-7) {
                    h = strata::core::exl3::double_to_f16(sgn * 1e-4);
                    qv = strata::core::exl3::f16_to_double(h);
                }
                svh16[(size_t) c] = h;
                inv_svh[(size_t) c] = (float) (1.0 / qv);
            }

            check_cuda(cudaMemcpy(d_w, h_w.data(), (size_t) rk * rn * sizeof(float), cudaMemcpyHostToDevice), "H2D w");
            check_cuda(cudaMemcpy(d_inv_suh, inv_suh.data(), (size_t) rk * sizeof(float), cudaMemcpyHostToDevice), "H2D suh");
            check_cuda(cudaMemcpy(d_inv_svh, inv_svh.data(), (size_t) rn * sizeof(float), cudaMemcpyHostToDevice), "H2D svh");

            hadamard_prep_kernel<<<rk, 32>>>(d_w, d_inv_suh, d_inv_svh, rk, rn);
            hadamard_col_kernel<<<(rn + 127) / 128, 128>>>(d_w, rk, rn);
            pack_ring_kernel<<<n_tiles, 256>>>(d_w, d_ring, rn);
            viterbi_f32_kernel<<<kCtas, kThreads>>>(d_ring, d_out_tr, d_bp, n_tiles, target_k2);
            check_cuda(cudaGetLastError(), "viterbi pipeline");

            const size_t out_tr_u16 = (size_t) n_tiles * 8 * target_k2;
            const size_t rec_sz = strata::kernels::exl3::record_bytes(rk, rn, target_k2);
            const size_t base_off = out_blob.size();
            out_blob.resize(base_off + rec_sz, 0);
            uint8_t * dst = out_blob.data() + base_off;
            std::memcpy(dst, "EXL3", 4);
            *(uint16_t *) (dst + 4) = (uint16_t) target_k2;
            *(uint16_t *) (dst + 6) = 2;
            *(uint32_t *) (dst + 8) = (uint32_t) rk;
            *(uint32_t *) (dst + 12) = (uint32_t) rn;
            std::memcpy(dst + 16, suh16.data(), 2 * (size_t) rk);
            std::memcpy(dst + 16 + 2 * (size_t) rk, svh16.data(), 2 * (size_t) rn);
            uint16_t * tr_out = (uint16_t *) (dst + 16 + 2 * (size_t) rk + 2 * (size_t) rn);
            check_cuda(cudaMemcpy(tr_out, d_out_tr, out_tr_u16 * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H tr");

            if (checked[target_k2] < 3) {
                std::vector<uint16_t> full16((size_t) rk * rn);
                strata::core::exl3::reconstruct_full(tr_out, suh16.data(), svh16.data(), rk, rn, 0.5 * target_k2,
                                                     strata::core::exl3::Codebook::Mul1, full16.data());
                for (size_t q = 0; q < full16.size(); ++q) {
                    const double rv = h_w[q];
                    const double gv = strata::core::exl3::f16_to_double(full16[q]);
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

    cudaFree(d_bp);
    cudaFree(d_out_tr);
    cudaFree(d_ring);
    cudaFree(d_inv_svh);
    cudaFree(d_inv_suh);
    cudaFree(d_w);

    for (int k2 : {2, 4, 6, 8}) {
        if (checked[k2] > 0 && snr_den[k2] > 0.0) {
            const double db = 10.0 * std::log10(snr_num[k2] / snr_den[k2]);
            std::fprintf(stderr, "END-TO-END reconstruct_full verify K=%d: SNR = %.2f dB (%d full matrices)\n",
                         k2 / 2, db, checked[k2]);
        }
    }
    return 0;
}
