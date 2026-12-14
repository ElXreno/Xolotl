#include "ds41_moe.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/exl3_layout.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;
namespace kcpu = strata::kernels::cpu;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void had128_ref(double* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

double decode_mul1_ref(uint32_t state) {
    const uint32_t p = (state & 0xffffu) * 0x83DCD12Du;
    const uint32_t bs = (p & 0xffu) + ((p >> 8) & 0xffu) + ((p >> 16) & 0xffu) + (p >> 24);
    const double inv = (double) f32_from_f16(0x1eee);
    const double bias = (double) f32_from_f16(0xc931);
    return (1024.0 + (double) bs) * inv + bias;
}

uint32_t read_state_ref_k2(const uint32_t* w, int K2, int p) {
    const int ka = K2 / 2;
    int acc = 0, b1 = 0;
    for (int q = 0; q < 256; ++q) {
        acc += (K2 & 1) ? ka + (int) ((0xAAAAu >> (q & 15)) & 1u) : ka;
        if (q == p) b1 = acc;
    }
    const int nbits = acc;
    uint32_t state = 0;
    for (int i = 0; i < 16; ++i) {
        int bit_pos = (b1 - 16 + i) % nbits;
        if (bit_pos < 0) bit_pos += nbits;
        const int word_idx = bit_pos >> 5;
        const int bit_in_word = 31 - (bit_pos & 31);
        state = (state << 1) | ((w[word_idx] >> bit_in_word) & 1u);
    }
    return state;
}

void matvec_exl3_ref(const uint8_t* blob, size_t tr_off, size_t suh_off, size_t svh_off,
                     int k, int n, int K2, const float* x, double* y) {
    const uint32_t* tr = (const uint32_t*) (blob + tr_off);
    const uint16_t* suh = (const uint16_t*) (blob + suh_off);
    const uint16_t* svh = (const uint16_t*) (blob + svh_off);
    std::vector<double> xh((size_t) k);
    for (int i = 0; i < k; ++i) xh[(size_t) i] = (double) x[i] * (double) f32_from_f16(suh[i]);
    for (int b = 0; b < k; b += 128) had128_ref(xh.data() + b);
    std::vector<double> yh((size_t) n, 0.0);
    const int ld = n / 16;
    const int nw = 4 * K2;
    for (int kr = 0; kr < k / 16; ++kr) {
        for (int nc = 0; nc < ld; ++nc) {
            const uint32_t* tile = tr + ((size_t) kr * (size_t) ld + (size_t) nc) * (size_t) nw;
            for (int p = 0; p < 256; ++p) {
                const int lane = p >> 3, j = p & 7;
                const int r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
                const int c = (lane >> 2) + 8 * (j >> 2);
                const double w = decode_mul1_ref(read_state_ref_k2(tile, K2, p));
                yh[(size_t) (nc * 16 + c)] += xh[(size_t) (kr * 16 + r)] * w;
            }
        }
    }
    for (int b = 0; b < n; b += 128) had128_ref(yh.data() + b);
    for (int j = 0; j < n; ++j) y[j] = yh[(size_t) j] * (double) f32_from_f16(svh[j]);
}

void expert_ref(const Exl3ExpertLayout& el, const uint8_t* blob, int n_embd, int n_ff,
                float lim, const float* x, std::vector<float>& out) {
    std::vector<double> g((size_t) n_ff), u((size_t) n_ff), y((size_t) n_embd);
    matvec_exl3_ref(blob, el.trellis[0], el.suh[0], el.svh[0], n_embd, n_ff, el.K2[0], x, g.data());
    matvec_exl3_ref(blob, el.trellis[1], el.suh[1], el.svh[1], n_embd, n_ff, el.K2[1], x, u.data());
    std::vector<float> h((size_t) n_ff);
    for (int i = 0; i < n_ff; ++i) {
        double gv = std::min(g[(size_t) i], (double) lim);
        double uv = std::min(std::max(u[(size_t) i], -(double) lim), (double) lim);
        h[(size_t) i] = (float) ((gv / (1.0 + std::exp(-gv))) * uv);
    }
    matvec_exl3_ref(blob, el.trellis[2], el.suh[2], el.svh[2], n_ff, n_embd, el.K2[2], h.data(), y.data());
    out.resize((size_t) n_embd);
    for (int i = 0; i < n_embd; ++i) out[(size_t) i] = (float) y[(size_t) i];
}

std::vector<uint8_t> make_random_blob_k2(int k2_g, int k2_u, int k2_d, int n_embd, int n_ff, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const auto el = exl3_expert_layout(exl3_type_for_k2(k2_g), exl3_type_for_k2(k2_u),
                                       exl3_type_for_k2(k2_d), n_embd, n_ff);
    std::vector<uint8_t> blob(el.bytes, 0);
    const int ks[3] = {n_embd, n_embd, n_ff};
    const int ns[3] = {n_ff, n_ff, n_embd};
    for (int r = 0; r < 3; ++r) {
        const size_t tb = exl3_trellis_bytes_k2(ks[r], ns[r], el.K2[r]);
        uint32_t* tr = (uint32_t*) (blob.data() + el.trellis[r]);
        for (size_t i = 0; i < tb / 4; ++i) tr[i] = rng();
        uint16_t* suh = (uint16_t*) (blob.data() + el.suh[r]);
        uint16_t* svh = (uint16_t*) (blob.data() + el.svh[r]);
        for (int i = 0; i < ks[r]; ++i) suh[i] = f16_from_f32(dist(rng));
        for (int i = 0; i < ns[r]; ++i) svh[i] = f16_from_f32(dist(rng));
    }
    return blob;
}

std::vector<uint8_t> make_random_blob(int K_g, int K_u, int K_d, int n_embd, int n_ff, uint32_t seed) {
    return make_random_blob_k2(2 * K_g, 2 * K_u, 2 * K_d, n_embd, n_ff, seed);
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void run_parity_case_k2(int k2_g, int k2_u, int k2_d, int n_embd, int n_ff, float lim, int n_tok,
                        bool test_ref, bool test_tc, bool test_graph) {
    const int tg = exl3_type_for_k2(k2_g), tu = exl3_type_for_k2(k2_u), td = exl3_type_for_k2(k2_d);
    if (!native_expert_supported3(tg, tu, td, n_embd, n_ff)) {
        std::fprintf(stderr, "FAIL: native_expert_supported3(%d,%d,%d) false\n", tg, tu, td);
        std::exit(1);
    }
    NativeExpertLayout L = native_expert_layout3(tg, tu, td, n_embd, n_ff);
    L.swiglu_limit = lim;
    kcpu::NativeFmt f;
    std::string err;
    if (!kcpu::native_fmt3(tg, tu, td, n_embd, n_ff, f, err)) {
        std::fprintf(stderr, "FAIL: native_fmt3: %s\n", err.c_str());
        std::exit(1);
    }
    f.swiglu_limit = lim;
    if (f.bytes != L.bytes || f.up_off != L.up_off || f.down_off != L.down_off) {
        std::fprintf(stderr, "FAIL: CPU/GPU layout mismatch (%zu vs %zu)\n", f.bytes, L.bytes);
        std::exit(1);
    }

    const int n_exp = 2;
    std::vector<std::vector<uint8_t>> blobs(n_exp);
    for (int e = 0; e < n_exp; ++e) blobs[e] = make_random_blob_k2(k2_g, k2_u, k2_d, n_embd, n_ff, 1000u + e * 37u + k2_g);

    std::mt19937 rng(42u + k2_g);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) n_tok * (size_t) n_embd);
    for (float& v : x) v = xdist(rng);

    std::vector<std::vector<uint8_t>> act(n_tok, std::vector<uint8_t>(kcpu::kNativeActBytes));
    std::vector<const void*> ap(n_tok);
    for (int t = 0; t < n_tok; ++t) {
        kcpu::native_quant_act(f, x.data() + (size_t) t * n_embd, act[t].data());
        ap[t] = act[t].data();
    }

    const auto el = exl3_expert_layout(tg, tu, td, n_embd, n_ff);
    std::vector<std::vector<float>> cpu_out((size_t) n_exp * n_tok, std::vector<float>((size_t) n_embd));
    for (int e = 0; e < n_exp; ++e) {
        std::vector<std::vector<float>> ff(n_tok, std::vector<float>((size_t) n_ff));
        std::vector<float*> ffp(n_tok);
        for (int t = 0; t < n_tok; ++t) ffp[t] = ff[t].data();
        const int mid_ff = n_ff / 2 + 13;
        kcpu::native_gu_rows(f, blobs[e].data(), ap.data(), n_tok, ffp.data(), 0, mid_ff);
        kcpu::native_gu_rows(f, blobs[e].data(), ap.data(), n_tok, ffp.data(), mid_ff, n_ff);

        std::vector<std::vector<uint8_t>> hq(n_tok, std::vector<uint8_t>(kcpu::kNativeHBytes));
        std::vector<const void*> hp(n_tok);
        std::vector<float*> op(n_tok);
        for (int t = 0; t < n_tok; ++t) {
            kcpu::native_quant_h(f, ff[t].data(), hq[t].data());
            hp[t] = hq[t].data();
            op[t] = cpu_out[(size_t) (e * n_tok + t)].data();
        }
        const int mid_h = n_embd / 2 + 29;
        kcpu::native_down_rows(f, blobs[e].data(), hp.data(), n_tok, op.data(), 0, mid_h);
        kcpu::native_down_rows(f, blobs[e].data(), hp.data(), n_tok, op.data(), mid_h, n_embd);

        if (test_ref) {
            for (int t = 0; t < std::min(n_tok, 2); ++t) {
                std::vector<float> ref;
                expert_ref(el, blobs[e].data(), n_embd, n_ff, lim, x.data() + (size_t) t * n_embd, ref);
                const double re = rel_err(cpu_out[(size_t) (e * n_tok + t)], ref);
                if (re > 5e-4) {
                    std::fprintf(stderr, "FAIL: CPU vs FP64 ref k2=%d/%d/%d e=%d t=%d rel=%.3e\n",
                                 k2_g, k2_u, k2_d, e, t, re);
                    std::exit(1);
                }
            }
        }
    }

    {
        kcpu::ExpertPool pool(4);
        std::vector<std::vector<float>> pout((size_t) n_exp * n_tok, std::vector<float>((size_t) n_embd, 0.0f));
        std::vector<kcpu::ExpertJobMulti> jobs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            jobs[e].blob = blobs[e].data();
            jobs[e].nt = std::min(n_tok, kcpu::MAXT);
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].out[t] = pout[(size_t) (e * n_tok + t)].data();
            }
        }
        pool.run_split_multi_native(f, jobs.data(), n_exp);
        for (int e = 0; e < n_exp; ++e) {
            for (int t = 0; t < std::min(n_tok, kcpu::MAXT); ++t) {
                const double re = rel_err(pout[(size_t) (e * n_tok + t)], cpu_out[(size_t) (e * n_tok + t)]);
                if (re > 1e-6) {
                    std::fprintf(stderr, "FAIL: ExpertPool vs CPU k2=%d/%d/%d rel=%.3e\n", k2_g, k2_u, k2_d, re);
                    std::exit(1);
                }
            }
        }
    }

    const int64_t pad_ent = 3;
    const int64_t repeat = test_tc ? (2048 / (n_exp * n_tok) + 1) : 1;
    const int64_t total_ent = pad_ent + repeat * n_exp * n_tok;
    const int64_t cap_groups = n_exp;
    std::vector<unsigned long long> h_ptr(cap_groups);
    std::vector<void*> d_blobs(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        ck(cudaMalloc(&d_blobs[e], L.bytes), "d_blob");
        ck(cudaMemcpy(d_blobs[e], blobs[e].data(), L.bytes, cudaMemcpyHostToDevice), "blob h2d");
        h_ptr[e] = (unsigned long long) d_blobs[e];
    }
    std::vector<int32_t> h_start(cap_groups + 1), h_dst(total_ent, 0), h_tok(total_ent, 0);
    int32_t at = (int32_t) pad_ent;
    for (int e = 0; e < n_exp; ++e) {
        h_start[e] = at;
        for (int64_t rep = 0; rep < repeat; ++rep) {
            for (int t = 0; t < n_tok; ++t) {
                h_dst[at] = (int32_t) (e * n_tok + t);
                h_tok[at] = t;
                ++at;
            }
        }
    }
    h_start[cap_groups] = at;
    const int32_t h_ng = (int32_t) cap_groups;

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scratch = nullptr;
    ck(cudaMalloc(&d_ptr, sizeof(unsigned long long) * cap_groups), "d_ptr");
    ck(cudaMalloc(&d_start, sizeof(int32_t) * (cap_groups + 1)), "d_start");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
    ck(cudaMalloc(&d_dst, sizeof(int32_t) * total_ent), "d_dst");
    ck(cudaMalloc(&d_tok, sizeof(int32_t) * total_ent), "d_tok");
    ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_out, (size_t) (n_exp * n_tok) * n_embd * sizeof(float)), "d_out");
    ck(cudaMalloc(&d_scratch, native_expert_scratch_bytes(total_ent, n_ff)), "d_scratch");

    ck(cudaMemcpy(d_ptr, h_ptr.data(), sizeof(unsigned long long) * cap_groups, cudaMemcpyHostToDevice), "ptr");
    ck(cudaMemcpy(d_start, h_start.data(), sizeof(int32_t) * (cap_groups + 1), cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice), "ng");
    ck(cudaMemcpy(d_dst, h_dst.data(), sizeof(int32_t) * total_ent, cudaMemcpyHostToDevice), "dst");
    ck(cudaMemcpy(d_tok, h_tok.data(), sizeof(int32_t) * total_ent, cudaMemcpyHostToDevice), "tok");
    ck(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    auto verify_gpu = [&](int64_t grid_groups, bool use_graph, const char* tag) {
        ck(cudaMemsetAsync(d_out, 0, (size_t) (n_exp * n_tok) * n_embd * sizeof(float), st), "zero out");
        if (use_graph) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cap");
            native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, total_ent,
                                  d_x, d_scratch, d_out, st, grid_groups);
            ck(cudaStreamEndCapture(st, &g), "end cap");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
            ck(cudaGraphLaunch(ge, st), "launch");
            ck(cudaStreamSynchronize(st), "sync");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        } else {
            native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, total_ent,
                                  d_x, d_scratch, d_out, st, grid_groups);
            ck(cudaStreamSynchronize(st), "sync");
        }
        std::vector<float> gout((size_t) (n_exp * n_tok) * n_embd);
        ck(cudaMemcpy(gout.data(), d_out, gout.size() * sizeof(float), cudaMemcpyDeviceToHost), "out d2h");
        double max_re = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            for (int t = 0; t < n_tok; ++t) {
                std::vector<float> got(gout.begin() + (ptrdiff_t) ((e * n_tok + t) * n_embd),
                                       gout.begin() + (ptrdiff_t) ((e * n_tok + t + 1) * n_embd));
                const double re = rel_err(got, cpu_out[(size_t) (e * n_tok + t)]);
                max_re = std::max(max_re, re);
            }
        }
        const double tol = test_tc ? 2e-3 : 1e-3;
        std::printf("  PASS %-16s k2=%d/%d/%d %dx%d T=%d lim=%.1f max_rel_vs_cpu=%.3e\n",
                    tag, k2_g, k2_u, k2_d, n_embd, n_ff, n_tok, lim, max_re);
        if (max_re > tol) {
            std::fprintf(stderr, "FAIL: %s max_rel=%.3e > %.3e\n", tag, max_re, tol);
            std::exit(1);
        }
    };

    verify_gpu(cap_groups, false, test_tc ? "gpu-tc" : "gpu-direct");
    if (!test_tc) verify_gpu(1, false, "gpu-stride1");
    if (test_graph) verify_gpu(1, true, "gpu-graph");

    cudaStreamDestroy(st);
    for (void* p : d_blobs) cudaFree(p);
    for (void* p : {(void*) d_ptr, (void*) d_start, (void*) d_ng, (void*) d_dst, (void*) d_tok,
                    (void*) d_x, (void*) d_out, d_scratch}) cudaFree(p);
}

void run_parity_case(int K_g, int K_u, int K_d, int n_embd, int n_ff, float lim, int n_tok,
                     bool test_ref, bool test_tc, bool test_graph) {
    run_parity_case_k2(2 * K_g, 2 * K_u, 2 * K_d, n_embd, n_ff, lim, n_tok, test_ref, test_tc, test_graph);
}

void test_pack_roundtrip() {
    const std::string path = "/mnt/scratch/claude-code/nixos-config/2026-12-14-dsv41-1214-dspark-3663/test_roundtrip.exl3e";
    const int64_t NL = 3, NE = 2, D = 256, FF = 256;
    const int k2s[3] = {6, 5, 4};
    std::vector<std::vector<uint8_t>> blobs(NL * NE);
    std::vector<Exl3PackEntry> tab(NL * NE);
    Exl3PackHeader hdr{};
    std::memcpy(hdr.magic, kExl3PackMagic, 8);
    hdr.version = kExl3PackVersion;
    hdr.codebook = kExl3CodebookMul1;
    hdr.n_layers = NL;
    hdr.n_experts = NE;
    hdr.n_embd = D;
    hdr.n_ff = FF;
    hdr.top_k = 2;
    hdr.swiglu_limit = 10.0f;
    hdr.table_off = 4096;
    const uint64_t tab_bytes = tab.size() * sizeof(Exl3PackEntry);
    hdr.data_off = (hdr.table_off + tab_bytes + 4095u) & ~4095ull;
    uint64_t cur = hdr.data_off;
    for (int64_t l = 0; l < NL; ++l) {
        for (int64_t e = 0; e < NE; ++e) {
            const size_t i = (size_t) (l * NE + e);
            blobs[i] = make_random_blob_k2(k2s[l], k2s[l], k2s[l], (int) D, (int) FF, 700u + (uint32_t) i);
            tab[i].off = cur;
            tab[i].bytes = (uint32_t) blobs[i].size();
            if (k2s[l] & 1) {
                tab[i].flags = kExl3PackFlagK2;
                tab[i].k_gate = tab[i].k_up = tab[i].k_down = (uint8_t) k2s[l];
            } else {
                tab[i].k_gate = tab[i].k_up = tab[i].k_down = (uint8_t) (k2s[l] / 2);
            }
            cur += (blobs[i].size() + 4095u) & ~4095ull;
        }
    }
    std::vector<uint8_t> file_buf(cur, 0);
    std::memcpy(file_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(file_buf.data() + hdr.table_off, tab.data(), tab_bytes);
    for (size_t i = 0; i < blobs.size(); ++i)
        std::memcpy(file_buf.data() + tab[i].off, blobs[i].data(), blobs[i].size());
    {
        std::ofstream out(path, std::ios::binary);
        out.write((const char*) file_buf.data(), (std::streamsize) file_buf.size());
    }
    strata::v41::Ds41Exl3Blobs src(path);
    std::string err;
    if (!src.open(err)) {
        std::fprintf(stderr, "FAIL: Ds41Exl3Blobs::open: %s\n", err.c_str());
        std::exit(1);
    }
    void* aligned_buf = nullptr;
    void* scratch = nullptr;
    const size_t cap = ((src.blob_bytes() + 4095u) & ~4095u) + 4096u;
    if (posix_memalign(&aligned_buf, 4096, cap) != 0 ||
        posix_memalign(&scratch, 4096, src.read_staged_scratch()) != 0) std::exit(1);
    std::vector<uint8_t> unaligned(src.blob_bytes() + 17);
    for (int64_t l = 0; l < NL; ++l) {
        for (int64_t e = 0; e < NE; ++e) {
            const size_t i = (size_t) (l * NE + e);
            const size_t n = blobs[i].size();
            std::memset(aligned_buf, 0, cap);
            src.read(l, e, (uint8_t*) aligned_buf);
            if (std::memcmp(aligned_buf, blobs[i].data(), n) != 0) std::exit(2);
            std::memset(aligned_buf, 0, cap);
            src.read_staged(l, e, (uint8_t*) aligned_buf, (uint8_t*) scratch, src.read_staged_scratch());
            if (std::memcmp(aligned_buf, blobs[i].data(), n) != 0) std::exit(3);
            std::memset(aligned_buf, 0, cap);
            for (int p = 0; p < 4; ++p) src.read_part_cap(l, e, p, 4, (uint8_t*) aligned_buf, cap);
            if (std::memcmp(aligned_buf, blobs[i].data(), n) != 0) std::exit(4);
            std::memset(unaligned.data(), 0, unaligned.size());
            for (int p = 0; p < 3; ++p) src.read_part_cap(l, e, p, 3, unaligned.data() + 13, 0);
            if (std::memcmp(unaligned.data() + 13, blobs[i].data(), n) != 0) std::exit(5);
        }
    }
    free(aligned_buf);
    free(scratch);
    std::remove(path.c_str());
    std::printf("  PASS Ds41Exl3Blobs round-trip (read/staged/part_cap/bounce)\n");
}

void bench_ds41(int K) {
    const int n_embd = 5120, n_ff = 2304;
    const int t = exl3_type_for_bits(K);
    NativeExpertLayout L = native_expert_layout(t, t, n_embd, n_ff);
    L.swiglu_limit = 10.0f;
    auto blob = make_random_blob(K, K, K, n_embd, n_ff, 99u + K);
    const int max_ng = 64;
    std::vector<void*> d_blobs(max_ng);
    std::vector<unsigned long long> h_ptr(max_ng);
    for (int i = 0; i < max_ng; ++i) {
        ck(cudaMalloc(&d_blobs[i], L.bytes), "bench blob");
        ck(cudaMemcpy(d_blobs[i], blob.data(), L.bytes, cudaMemcpyHostToDevice), "bench h2d");
        h_ptr[i] = (unsigned long long) d_blobs[i];
    }
    struct Case { int ng; int ntok; };
    for (Case c : {Case{6, 1}, Case{6, 4}, Case{6, 6}, Case{64, 32}}) {
        const int ng = c.ng, ntok = c.ntok, ne = ng * ntok;
        std::vector<int32_t> st(ng + 1), dst(ne), tok(ne);
        for (int g = 0; g < ng; ++g) {
            st[g] = g * ntok;
            for (int k = 0; k < ntok; ++k) {
                dst[g * ntok + k] = g * ntok + k;
                tok[g * ntok + k] = k;
            }
        }
        st[ng] = ne;
        unsigned long long* d_ptr;
        int32_t *d_st, *d_ng, *d_dst, *d_tok;
        float *d_x, *d_out;
        void* d_scr;
        ck(cudaMalloc(&d_ptr, 8 * ng), "p");
        ck(cudaMalloc(&d_st, 4 * (ng + 1)), "s");
        ck(cudaMalloc(&d_ng, 4), "n");
        ck(cudaMalloc(&d_dst, 4 * ne), "d");
        ck(cudaMalloc(&d_tok, 4 * ne), "t");
        ck(cudaMalloc(&d_x, (size_t) ntok * n_embd * 4), "x");
        ck(cudaMalloc(&d_out, (size_t) ne * n_embd * 4), "o");
        ck(cudaMalloc(&d_scr, native_expert_scratch_bytes(ne, n_ff)), "sc");
        ck(cudaMemcpy(d_ptr, h_ptr.data(), 8 * ng, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_st, st.data(), 4 * (ng + 1), cudaMemcpyHostToDevice), "cs");
        ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "cn");
        ck(cudaMemcpy(d_dst, dst.data(), 4 * ne, cudaMemcpyHostToDevice), "cd");
        ck(cudaMemcpy(d_tok, tok.data(), 4 * ne, cudaMemcpyHostToDevice), "ct");
        ck(cudaMemset(d_x, 0, (size_t) ntok * n_embd * 4), "cx");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "st");
        for (int it = 0; it < 10; ++it)
            native_expert_grouped(L, d_ptr, d_st, d_ng, d_dst, d_tok, ng, ne, d_x, d_scr, d_out, s, ng);
        ck(cudaStreamSynchronize(s), "warm");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        const int iters = ng >= 32 ? 20 : 100;
        ck(cudaEventRecord(e0, s), "r0");
        for (int it = 0; it < iters; ++it)
            native_expert_grouped(L, d_ptr, d_st, d_ng, d_dst, d_tok, ng, ne, d_x, d_scr, d_out, s, ng);
        ck(cudaEventRecord(e1, s), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        const double us = (double) ms * 1000.0 / iters;
        const double gbps = ((double) ng * (double) L.bytes / 1e9) / (us / 1e6);
        std::printf("  BENCH GPU K=%d %2dexp T=%2d: %7.1f us/layer (%5.1f GB/s effective)\n", K, ng, ntok, us, gbps);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(s);
        for (void* p : {(void*) d_ptr, (void*) d_st, (void*) d_ng, (void*) d_dst, (void*) d_tok,
                        (void*) d_x, (void*) d_out, d_scr}) cudaFree(p);
    }
    for (void* p : d_blobs) cudaFree(p);

    kcpu::NativeFmt f;
    std::string err;
    kcpu::native_fmt(t, t, n_embd, n_ff, f, err);
    f.swiglu_limit = 10.0f;
    kcpu::ExpertPool pool(15);
    std::vector<float> x((size_t) 6 * n_embd, 0.1f);
    std::vector<std::vector<uint8_t>> act(6, std::vector<uint8_t>(kcpu::kNativeActBytes));
    for (int i = 0; i < 6; ++i) kcpu::native_quant_act(f, x.data() + (size_t) i * n_embd, act[i].data());
    std::vector<std::vector<float>> out(12, std::vector<float>((size_t) n_embd, 0.0f));
    for (int ntok : {1, 4, 6}) {
        kcpu::ExpertJobMulti jobs[2];
        for (int e = 0; e < 2; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = ntok;
            for (int i = 0; i < ntok; ++i) {
                jobs[e].nact[i] = act[i].data();
                jobs[e].out[i] = out[(size_t) (e * 6 + i)].data();
            }
        }
        for (int w = 0; w < 5; ++w) pool.run_split_multi_native(f, jobs, 2);
        const auto t0 = std::chrono::steady_clock::now();
        const int iters = 30;
        for (int it = 0; it < iters; ++it) pool.run_split_multi_native(f, jobs, 2);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbps = (2.0 * (double) L.bytes / 1e9) / (us / 1e6);
        std::printf("  BENCH CPU(15t) K=%d 2exp T=%d: %.1f us (%.1f GB/s effective)\n", K, ntok, us, gbps);
    }
}

}  // namespace

int main() {
    std::printf("=== EXL3 Grouped Parity & Bench ===\n");
    run_parity_case(2, 2, 2, 256, 256, 1.0f, 1, true, false, true);
    run_parity_case_k2(5, 5, 5, 256, 256, 1.0f, 1, true, false, true);
    run_parity_case_k2(5, 5, 5, 256, 256, 1.0f, 6, true, false, true);
    run_parity_case_k2(5, 5, 5, 256, 256, 1.0f, 16, true, true, false);
    run_parity_case(3, 3, 3, 256, 256, 1.0f, 6, true, false, true);
    run_parity_case(2, 3, 2, 256, 256, 10.0f, 10, true, false, false);
    run_parity_case(3, 3, 3, 256, 256, 1.0f, 16, true, true, false);
    run_parity_case(2, 2, 2, 5120, 2304, 10.0f, 1, false, false, true);
    run_parity_case_k2(5, 5, 5, 5120, 2304, 10.0f, 6, false, false, true);
    run_parity_case_k2(5, 5, 5, 5120, 2304, 10.0f, 12, false, true, false);
    run_parity_case(3, 3, 3, 5120, 2304, 10.0f, 6, false, false, true);
    run_parity_case(3, 3, 3, 5120, 2304, 10.0f, 12, false, true, false);
    test_pack_roundtrip();
    bench_ds41(2);
    bench_ds41(3);
    std::printf("ALL EXL3 TESTS PASSED\n");
    return 0;
}
