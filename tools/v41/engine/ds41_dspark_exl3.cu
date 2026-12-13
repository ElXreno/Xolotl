#include "ds41_dspark_exl3.hpp"

#include "ggml.h"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/exl3_grouped.hpp"
#include "strata/kernels/exl3_layout.hpp"

#ifdef STRATA_ENABLE_CUDA
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr char kMagic[8] = {'X', 'O', 'L', '3', 'D', 'S', 'P', '1'};
constexpr int kIntClasses = 4;

#ifdef STRATA_ENABLE_CUDA

struct BlockCtx {
    const unsigned long long * d_table = nullptr;
    const uint8_t * d_kclass = nullptr;
    unsigned long long * d_grp_ptr = nullptr;
    int32_t * d_grp_start = nullptr;
    int32_t * d_n_groups = nullptr;
    int32_t * d_ent_tok = nullptr;
    int32_t * d_ent_dst = nullptr;
    int32_t * d_inv_idx = nullptr;
    float * d_scratch = nullptr;
    float * d_entry_out = nullptr;
    int n_experts = 128;
    int n_embd = 5120;
    int n_ff = 2304;
    int max_entries = 16;
    float swiglu_limit = 7.0f;
    bool fast_int_k = false;
    uint8_t present_mask = 0;
    int class_count[kIntClasses] = {};
    strata::kernels::NativeExpertLayout layouts[kIntClasses];
};

__global__ void prep_dspark_groups_kernel(const int32_t * __restrict__ ids,
                                          const unsigned long long * __restrict__ table,
                                          int bs, int nu, int n_experts,
                                          unsigned long long * __restrict__ grp_ptr,
                                          int32_t * __restrict__ grp_start,
                                          int32_t * __restrict__ n_groups,
                                          int32_t * __restrict__ ent_tok,
                                          int32_t * __restrict__ ent_dst,
                                          int32_t * __restrict__ inv_idx) {
    if (threadIdx.x != 0) return;
    const int total = bs * nu;
    int uq[64];
    int ng = 0;
    for (int i = 0; i < total; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_experts) e = 0;
        bool seen = false;
        for (int g = 0; g < ng; ++g) {
            if (uq[g] == e) {
                seen = true;
                break;
            }
        }
        if (!seen) uq[ng++] = e;
    }
    int pos = 0;
    for (int g = 0; g < ng; ++g) {
        const int e = uq[g];
        grp_ptr[g] = table[e];
        grp_start[g] = pos;
        for (int t = 0; t < bs; ++t) {
            for (int u = 0; u < nu; ++u) {
                const int idx = t * nu + u;
                int raw = ids[idx];
                if (raw < 0 || raw >= n_experts) raw = 0;
                if (raw == e) {
                    ent_tok[pos] = t;
                    ent_dst[pos] = pos;
                    inv_idx[idx] = pos;
                    ++pos;
                }
            }
        }
    }
    grp_start[ng] = pos;
    *n_groups = ng;
}

__global__ void prep_dspark_intk_kernel(const int32_t * __restrict__ ids,
                                        const unsigned long long * __restrict__ table,
                                        const uint8_t * __restrict__ kclass,
                                        int bs, int nu, int n_experts, int max_ent,
                                        unsigned long long * __restrict__ grp_ptr,
                                        int32_t * __restrict__ grp_start,
                                        int32_t * __restrict__ n_groups,
                                        int32_t * __restrict__ ent_tok,
                                        int32_t * __restrict__ ent_dst,
                                        int32_t * __restrict__ inv_idx) {
    if (threadIdx.x != 0) return;
    const int total = bs * nu;
    int uq[64];
    int uq_c[64];
    int nuq = 0;
    for (int i = 0; i < total; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_experts) e = 0;
        bool seen = false;
        for (int g = 0; g < nuq; ++g) {
            if (uq[g] == e) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            uq[nuq] = e;
            uq_c[nuq] = (int) kclass[e];
            ++nuq;
        }
    }
    int pos = 0;
    for (int c = 0; c < kIntClasses; ++c) {
        unsigned long long * c_ptr = grp_ptr + (size_t) c * max_ent;
        int32_t * c_st = grp_start + (size_t) c * (max_ent + 1);
        int ng = 0;
        c_st[0] = pos;
        for (int g = 0; g < nuq; ++g) {
            if (uq_c[g] != c) continue;
            const int e = uq[g];
            c_ptr[ng] = table[e];
            c_st[ng] = pos;
            for (int t = 0; t < bs; ++t) {
                for (int u = 0; u < nu; ++u) {
                    const int idx = t * nu + u;
                    int raw = ids[idx];
                    if (raw < 0 || raw >= n_experts) raw = 0;
                    if (raw == e) {
                        ent_tok[pos] = t;
                        ent_dst[pos] = pos;
                        inv_idx[idx] = pos;
                        ++pos;
                    }
                }
            }
            ++ng;
        }
        c_st[ng] = pos;
        n_groups[c] = ng;
    }
}

__global__ void combine_dspark_entries_kernel(const float * __restrict__ entry_out,
                                              const float * __restrict__ wts,
                                              const int32_t * __restrict__ inv_idx,
                                              float * __restrict__ dst,
                                              int d, int nu) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float sum = 0.0f;
    const int base = t * nu;
    for (int u = 0; u < nu; ++u) {
        const float w = wts[base + u];
        const int pos = inv_idx[base + u];
        sum += w * entry_out[(size_t) pos * d + i];
    }
    dst[(size_t) t * d + i] = sum;
}

void moe_cpu_stub(ggml_tensor *, int, int, void *) {
    std::fprintf(stderr, "Ds41DSparkExl3: CPU execution unsupported\n");
    std::abort();
}

void moe_cuda_op(ggml_tensor * dst, void * stream, void * ud) {
    auto * bc = static_cast<BlockCtx *>(ud);
    const ggml_tensor * fn = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * wts = dst->src[2];
    const int d = (int) fn->ne[0];
    const int bs = (int) fn->ne[1];
    const int nu = (int) ids->ne[0];
    const int total = bs * nu;
    if (total <= 0 || total > bc->max_entries) {
        std::fprintf(stderr, "Ds41DSparkExl3: invalid entry count %d (max %d)\n", total, bc->max_entries);
        std::abort();
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (bc->fast_int_k) {
        prep_dspark_intk_kernel<<<1, 32, 0, s>>>(
            static_cast<const int32_t *>(ids->data), bc->d_table, bc->d_kclass,
            bs, nu, bc->n_experts, bc->max_entries,
            bc->d_grp_ptr, bc->d_grp_start, bc->d_n_groups, bc->d_ent_tok, bc->d_ent_dst, bc->d_inv_idx);
        for (int c = 0; c < kIntClasses; ++c) {
            if (!(bc->present_mask & (1u << c))) continue;
            const int cap_g = std::min(total, bc->class_count[c]);
            if (cap_g <= 0) continue;
            strata::kernels::exl3_expert_grouped(
                bc->layouts[c],
                bc->d_grp_ptr + (size_t) c * bc->max_entries,
                bc->d_grp_start + (size_t) c * (bc->max_entries + 1),
                bc->d_n_groups + c,
                bc->d_ent_dst, bc->d_ent_tok,
                cap_g, total,
                static_cast<const float *>(fn->data),
                bc->d_scratch, bc->d_entry_out, s, cap_g, false);
        }
    } else {
        prep_dspark_groups_kernel<<<1, 32, 0, s>>>(
            static_cast<const int32_t *>(ids->data), bc->d_table, bs, nu, bc->n_experts,
            bc->d_grp_ptr, bc->d_grp_start, bc->d_n_groups, bc->d_ent_tok, bc->d_ent_dst, bc->d_inv_idx);
        strata::kernels::exl3::expert_grouped(
            bc->d_grp_ptr, bc->d_grp_start, bc->d_n_groups, bc->d_ent_dst, bc->d_ent_tok,
            total, total, static_cast<const float *>(fn->data), d, d, bc->n_ff,
            bc->d_scratch, bc->d_entry_out, s, bc->swiglu_limit, 1);
    }
    combine_dspark_entries_kernel<<<dim3((unsigned) ((d + 255) / 256), (unsigned) bs), 256, 0, s>>>(
        bc->d_entry_out, static_cast<const float *>(wts->data), bc->d_inv_idx,
        static_cast<float *>(dst->data), d, nu);
}

struct HostStash {
    std::mutex mu;
    std::string path;
    Ds41DSparkExl3Header hdr{};
    std::vector<uint16_t> gate_w;
    std::vector<float> gate_b;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> kclass;
    bool fast_int_k = false;
    std::vector<uint8_t> blobs;
};

HostStash & global_stash() {
    static HostStash st;
    return st;
}

#endif

}

struct Ds41DSparkExl3::Impl {
    Ds41DSparkExl3Header hdr{};
    std::vector<uint16_t> gate_w;
    std::vector<float> gate_b;
    std::vector<Ds41DSparkExl3Entry> entries;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> kclass;
    bool fast_int_k = false;
    int cuda_dev = 0;
    size_t dev_bytes = 0;
#ifdef STRATA_ENABLE_CUDA
    uint8_t * d_blobs = nullptr;
    unsigned long long * d_tables = nullptr;
    uint8_t * d_kclass = nullptr;
    uint8_t * d_work = nullptr;
    BlockCtx bctx[3];
    ggml_cuda_custom_op cop[3];
#endif

    ~Impl() {
#ifdef STRATA_ENABLE_CUDA
        if (d_blobs || d_tables || d_kclass || d_work) {
            int prev = -1;
            cudaGetDevice(&prev);
            if (cuda_dev >= 0) cudaSetDevice(cuda_dev);
            if (d_work) cudaFree(d_work);
            if (d_kclass) cudaFree(d_kclass);
            if (d_tables) cudaFree(d_tables);
            if (d_blobs) cudaFree(d_blobs);
            if (prev >= 0 && cuda_dev >= 0) cudaSetDevice(prev);
        }
#endif
    }
};

Ds41DSparkExl3::Ds41DSparkExl3() : p_(new Impl) {}
Ds41DSparkExl3::~Ds41DSparkExl3() = default;
size_t Ds41DSparkExl3::device_bytes() const { return p_->dev_bytes; }
int Ds41DSparkExl3::n_experts() const { return (int) p_->hdr.n_experts; }

const uint16_t * Ds41DSparkExl3::gate_weight_f16(int b) const {
    return p_->gate_w.data() + (size_t) b * p_->hdr.n_experts * p_->hdr.n_embd;
}

const float * Ds41DSparkExl3::gate_bias_f32(int b) const {
    return p_->gate_b.data() + (size_t) b * p_->hdr.n_experts;
}

bool Ds41DSparkExl3::load(const std::string & path, int cuda_device, int max_bs, int nu, float swiglu_limit, std::string & err) {
#ifndef STRATA_ENABLE_CUDA
    (void) path; (void) cuda_device; (void) max_bs; (void) nu; (void) swiglu_limit;
    err = "Ds41DSparkExl3 requires STRATA_ENABLE_CUDA";
    return false;
#else
    Impl & im = *p_;
    int prev = -1;
    cudaGetDevice(&prev);
    im.cuda_dev = cuda_device >= 0 ? cuda_device : (prev >= 0 ? prev : 0);
    cudaSetDevice(im.cuda_dev);
    struct Restore { int d; ~Restore() { if (d >= 0) cudaSetDevice(d); } } restore{prev};

    const bool use_stash = std::getenv("STRATA_DSPARK_STASH") && std::getenv("STRATA_DSPARK_STASH")[0] == '1';
    HostStash & st = global_stash();
    bool from_stash = false;
    size_t blob_bytes = 0;
    if (use_stash) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.path == path && !st.blobs.empty()) {
            im.hdr = st.hdr;
            im.gate_w = st.gate_w;
            im.gate_b = st.gate_b;
            im.offsets = st.offsets;
            im.kclass = st.kclass;
            im.fast_int_k = st.fast_int_k;
            blob_bytes = st.blobs.size();
            if (cudaMalloc((void **) &im.d_blobs, blob_bytes) != cudaSuccess ||
                cudaMemcpy(im.d_blobs, st.blobs.data(), blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "Ds41DSparkExl3: cudaMemcpy stash failed";
                return false;
            }
            from_stash = true;
        }
    }

    if (!from_stash) {
        FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "Ds41DSparkExl3: cannot open " + path; return false; }
        struct CloseF { FILE * f; ~CloseF() { if (f) std::fclose(f); } } cf{f};
        if (std::fread(&im.hdr, sizeof(im.hdr), 1, f) != 1 || std::memcmp(im.hdr.magic, kMagic, 8) != 0 || im.hdr.version != 1) {
            err = "Ds41DSparkExl3: bad header in " + path;
            return false;
        }
        if (im.hdr.n_blocks != 3 || im.hdr.n_experts <= 0 || im.hdr.n_experts > 256) {
            err = "Ds41DSparkExl3: unexpected block/expert geometry";
            return false;
        }
        const size_t n_gw = (size_t) 3 * im.hdr.n_experts * im.hdr.n_embd;
        const size_t n_gb = (size_t) 3 * im.hdr.n_experts;
        const size_t n_ent = (size_t) 3 * im.hdr.n_experts;
        im.gate_w.resize(n_gw);
        im.gate_b.resize(n_gb);
        im.entries.resize(n_ent);
        if (std::fseek(f, (long) im.hdr.gate_w_off, SEEK_SET) != 0 ||
            std::fread(im.gate_w.data(), sizeof(uint16_t), n_gw, f) != n_gw ||
            std::fseek(f, (long) im.hdr.gate_b_off, SEEK_SET) != 0 ||
            std::fread(im.gate_b.data(), sizeof(float), n_gb, f) != n_gb ||
            std::fseek(f, (long) im.hdr.table_off, SEEK_SET) != 0 ||
            std::fread(im.entries.data(), sizeof(Ds41DSparkExl3Entry), n_ent, f) != n_ent) {
            err = "Ds41DSparkExl3: failed reading metadata tables";
            return false;
        }

        im.fast_int_k = true;
        for (const auto & e : im.entries) {
            if (e.k2_gate != e.k2_up || e.k2_up != e.k2_down || (e.k2_gate & 1) != 0 || e.k2_gate < 2 || e.k2_gate > 8) {
                im.fast_int_k = false;
                break;
            }
        }

        im.offsets.resize(n_ent, 0);
        im.kclass.resize(n_ent, 0);
        if (im.fast_int_k) {
            uint64_t cur = 0;
            for (size_t i = 0; i < n_ent; ++i) {
                const int k = im.entries[i].k2_gate / 2;
                const int t = strata::kernels::exl3_type_for_bits(k);
                const auto el = strata::kernels::exl3_expert_layout(t, t, t, im.hdr.n_embd, im.hdr.n_ff);
                im.offsets[i] = cur;
                im.kclass[i] = (uint8_t) (k - 1);
                cur += el.bytes;
            }
            blob_bytes = (size_t) cur;
            if (cudaMalloc((void **) &im.d_blobs, blob_bytes) != cudaSuccess) {
                err = "Ds41DSparkExl3: cudaMalloc blobs failed";
                return false;
            }
            std::vector<uint8_t> host_copy;
            if (use_stash) host_copy.resize(blob_bytes);
            std::vector<uint8_t> raw_in, conv_out;
            for (size_t i = 0; i < n_ent; ++i) {
                const auto & ie = im.entries[i];
                raw_in.resize(ie.bytes);
                if (std::fseek(f, (long) (im.hdr.data_off + ie.rel_off), SEEK_SET) != 0 ||
                    std::fread(raw_in.data(), 1, ie.bytes, f) != ie.bytes) {
                    err = "Ds41DSparkExl3: failed reading expert blob";
                    return false;
                }
                const int k = ie.k2_gate / 2;
                const int t = strata::kernels::exl3_type_for_bits(k);
                const auto el = strata::kernels::exl3_expert_layout(t, t, t, im.hdr.n_embd, im.hdr.n_ff);
                conv_out.assign(el.bytes, 0);
                const uint8_t * p = raw_in.data();
                for (int r = 0; r < 3; ++r) {
                    const uint16_t rk2 = *(const uint16_t *) (p + 4);
                    const int rk = (int) *(const uint32_t *) (p + 8);
                    const int rn = (int) *(const uint32_t *) (p + 12);
                    const uint8_t * suh = p + 16;
                    const uint8_t * svh = suh + 2 * (size_t) rk;
                    const uint8_t * tr = svh + 2 * (size_t) rn;
                    const size_t tr_bytes = strata::kernels::exl3_trellis_bytes(rk, rn, k);
                    std::memcpy(conv_out.data() + el.trellis[r], tr, tr_bytes);
                    std::memcpy(conv_out.data() + el.suh[r], suh, 2 * (size_t) rk);
                    std::memcpy(conv_out.data() + el.svh[r], svh, 2 * (size_t) rn);
                    p += strata::kernels::exl3::record_bytes(rk, rn, rk2);
                }
                if (use_stash) std::memcpy(host_copy.data() + im.offsets[i], conv_out.data(), el.bytes);
                if (cudaMemcpy(im.d_blobs + im.offsets[i], conv_out.data(), el.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "Ds41DSparkExl3: H2D upload failed";
                    return false;
                }
            }
            if (use_stash) {
                std::lock_guard<std::mutex> lk(st.mu);
                st.path = path;
                st.hdr = im.hdr;
                st.gate_w = im.gate_w;
                st.gate_b = im.gate_b;
                st.offsets = im.offsets;
                st.kclass = im.kclass;
                st.fast_int_k = true;
                st.blobs = std::move(host_copy);
            }
        } else {
            blob_bytes = (size_t) im.hdr.data_bytes;
            for (size_t i = 0; i < n_ent; ++i) im.offsets[i] = im.entries[i].rel_off;
            if (cudaMalloc((void **) &im.d_blobs, blob_bytes) != cudaSuccess ||
                std::fseek(f, (long) im.hdr.data_off, SEEK_SET) != 0) {
                err = "Ds41DSparkExl3: cudaMalloc/fseek blobs failed";
                return false;
            }
            std::vector<uint8_t> host_copy;
            if (use_stash) host_copy.resize(blob_bytes);
            constexpr size_t kChunk = 32ull << 20;
            uint8_t * pin = nullptr;
            const bool got_pin = cudaHostAlloc((void **) &pin, kChunk, cudaHostAllocDefault) == cudaSuccess;
            std::vector<uint8_t> fallback(got_pin ? 0 : kChunk);
            uint8_t * buf = got_pin ? pin : fallback.data();
            size_t done = 0;
            bool ok = true;
            while (done < blob_bytes) {
                const size_t cur = std::min<size_t>(kChunk, blob_bytes - done);
                if (std::fread(buf, 1, cur, f) != cur) { ok = false; err = "Ds41DSparkExl3: truncated pack data"; break; }
                if (use_stash) std::memcpy(host_copy.data() + done, buf, cur);
                if (cudaMemcpy(im.d_blobs + done, buf, cur, cudaMemcpyHostToDevice) != cudaSuccess) {
                    ok = false; err = "Ds41DSparkExl3: H2D upload failed"; break;
                }
                done += cur;
            }
            if (got_pin) cudaFreeHost(pin);
            if (!ok) return false;
            if (use_stash) {
                std::lock_guard<std::mutex> lk(st.mu);
                st.path = path;
                st.hdr = im.hdr;
                st.gate_w = im.gate_w;
                st.gate_b = im.gate_b;
                st.offsets = im.offsets;
                st.kclass = im.kclass;
                st.fast_int_k = false;
                st.blobs = std::move(host_copy);
            }
        }
    }

    const int ne = (int) im.hdr.n_experts;
    std::vector<unsigned long long> h_ptrs((size_t) 3 * ne);
    for (size_t i = 0; i < h_ptrs.size(); ++i) {
        h_ptrs[i] = (unsigned long long) (uintptr_t) (im.d_blobs + im.offsets[i]);
    }
    if (cudaMalloc((void **) &im.d_tables, h_ptrs.size() * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMemcpy(im.d_tables, h_ptrs.data(), h_ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "Ds41DSparkExl3: device pointer table allocation failed";
        return false;
    }
    if (im.fast_int_k) {
        if (cudaMalloc((void **) &im.d_kclass, im.kclass.size()) != cudaSuccess ||
            cudaMemcpy(im.d_kclass, im.kclass.data(), im.kclass.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "Ds41DSparkExl3: kclass allocation failed";
            return false;
        }
    }

    const int max_ent = std::max(16, max_bs * nu);
    if (max_ent > 64) { err = "Ds41DSparkExl3: max_entries > 64 unsupported"; return false; }
    auto align256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    const size_t s_grp_ptr = align256((size_t) kIntClasses * max_ent * sizeof(unsigned long long));
    const size_t s_grp_st = align256((size_t) kIntClasses * (max_ent + 1) * sizeof(int32_t));
    const size_t s_ng = align256((size_t) kIntClasses * sizeof(int32_t));
    const size_t s_tok = align256((size_t) max_ent * sizeof(int32_t));
    const size_t s_dst = align256((size_t) max_ent * sizeof(int32_t));
    const size_t s_inv = align256((size_t) max_ent * sizeof(int32_t));
    const size_t s_scr_gemv = strata::kernels::exl3::expert_scratch_floats(max_ent, (int) im.hdr.n_embd, (int) im.hdr.n_ff) * sizeof(float);
    const size_t s_scr_grp = 3 * align256((size_t) max_ent * (size_t) im.hdr.n_ff * sizeof(float));
    const size_t s_scr = align256(std::max(s_scr_gemv, s_scr_grp));
    const size_t s_out = align256((size_t) max_ent * im.hdr.n_embd * sizeof(float));
    const size_t per_blk = s_grp_ptr + s_grp_st + s_ng + s_tok + s_dst + s_inv + s_scr + s_out;

    if (cudaMalloc((void **) &im.d_work, 3 * per_blk) != cudaSuccess) {
        err = "Ds41DSparkExl3: workspace allocation failed";
        return false;
    }
    const float lim = swiglu_limit > 0.0f ? swiglu_limit : (im.hdr.swiglu_limit > 0.0f ? im.hdr.swiglu_limit : __builtin_huge_valf());
    for (int b = 0; b < 3; ++b) {
        uint8_t * p = im.d_work + (size_t) b * per_blk;
        BlockCtx & bc = im.bctx[b];
        bc.d_table = im.d_tables + (size_t) b * ne;
        bc.d_kclass = im.fast_int_k ? (im.d_kclass + (size_t) b * ne) : nullptr;
        bc.d_grp_ptr = (unsigned long long *) p; p += s_grp_ptr;
        bc.d_grp_start = (int32_t *) p; p += s_grp_st;
        bc.d_n_groups = (int32_t *) p; p += s_ng;
        bc.d_ent_tok = (int32_t *) p; p += s_tok;
        bc.d_ent_dst = (int32_t *) p; p += s_dst;
        bc.d_inv_idx = (int32_t *) p; p += s_inv;
        bc.d_scratch = (float *) p; p += s_scr;
        bc.d_entry_out = (float *) p; p += s_out;
        bc.n_experts = ne;
        bc.n_embd = (int) im.hdr.n_embd;
        bc.n_ff = (int) im.hdr.n_ff;
        bc.max_entries = max_ent;
        bc.swiglu_limit = lim;
        bc.fast_int_k = im.fast_int_k;
        bc.present_mask = 0;
        for (int c = 0; c < kIntClasses; ++c) {
            bc.class_count[c] = 0;
            const int t = strata::kernels::exl3_type_for_bits(c + 1);
            const auto el = strata::kernels::exl3_expert_layout(t, t, t, im.hdr.n_embd, im.hdr.n_ff);
            strata::kernels::NativeExpertLayout L{};
            L.gu_type = t;
            L.up_type = t;
            L.d_type = t;
            L.n_embd = im.hdr.n_embd;
            L.n_ff = im.hdr.n_ff;
            L.up_off = el.up_off;
            L.down_off = el.down_off;
            L.bytes = el.bytes;
            L.swiglu_limit = lim;
            L.act = 0;
            bc.layouts[c] = L;
        }
        if (im.fast_int_k) {
            for (int e = 0; e < ne; ++e) {
                const int c = (int) im.kclass[(size_t) b * ne + e];
                bc.present_mask |= (uint8_t) (1u << c);
                ++bc.class_count[c];
            }
        }
        im.cop[b] = {GGML_CUDA_CUSTOM_MAGIC, &moe_cuda_op, &im.bctx[b]};
    }
    im.dev_bytes = blob_bytes + h_ptrs.size() * sizeof(unsigned long long) + (im.fast_int_k ? im.kclass.size() : 0) + 3 * per_blk;
    return true;
#endif
}

ggml_tensor * Ds41DSparkExl3::build_moe(ggml_context * c, int b, ggml_tensor * fn, ggml_tensor * ids, ggml_tensor * wts) {
#ifndef STRATA_ENABLE_CUDA
    (void) c; (void) b; (void) fn; (void) ids; (void) wts;
    return nullptr;
#else
    ggml_tensor * args[3] = {fn, ids, wts};
    return ggml_custom_4d(c, GGML_TYPE_F32, fn->ne[0], fn->ne[1], 1, 1, args, 3, &moe_cpu_stub, 1, &p_->cop[b]);
#endif
}
