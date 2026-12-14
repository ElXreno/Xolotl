#include "ds41_embd.hpp"
#include "ds41_dfly2.hpp"
#include "ds41_dspark_exl3.hpp"

#include "ds41_geometry.hpp"
#include "ds41_ops.hpp"

#include "ggml-alloc.h"
#include "ggml-impl.h"

#ifdef STRATA_ENABLE_CUDA
#include <cuda_runtime.h>
#include "ggml-cuda.h"
#include "strata/kernels/iq_kernels.hpp"
#include "ds41_dfly2_cuda.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

using namespace strata;
using namespace strata::v41;

namespace {
constexpr float NEG_INF = -INFINITY;
constexpr int64_t WIN = 128;
constexpr int64_t TOP = 512;
constexpr int64_t NCTX = TOP + WIN;
constexpr int64_t MP = 768;
constexpr int64_t MC = 768;
constexpr int64_t NSLOT = 16;

#ifdef STRATA_ENABLE_CUDA
struct EmbdOpCtx {
    int type = 0;
    const void * dev_table = nullptr;
    size_t row_bytes = 0;
    int64_t n_embd = 0;
};

void embd_cpu_stub(ggml_tensor *, int, int, void *) {
    std::fprintf(stderr, "Ds41DFly2: GPU embd custom op called on CPU\n");
    std::abort();
}

void embd_cuda_op(ggml_tensor * dst, void * stream, void * ud) {
    const auto * ec = static_cast<const EmbdOpCtx *>(ud);
    const ggml_tensor * tok = dst->src[0];
    const int64_t n_tok = dst->ne[1];
    const int32_t * d_tok = static_cast<const int32_t *>(tok->data);
    strata::kernels::iq_embed_rows(ec->type, ec->dev_table, ec->row_bytes, d_tok, n_tok, ec->n_embd,
                                   static_cast<float *>(dst->data), stream);
}

struct EmbdStash {
    std::mutex mu;
    std::string key;
    void * host = nullptr;
    const void * dev = nullptr;
    size_t row_bytes = 0;
    size_t total_bytes = 0;
};

EmbdStash & global_embd_stash() {
    static EmbdStash st;
    return st;
}
#endif
}

struct Ds41DFly2::Impl {
    Ds41DFly2Config cfg;
    std::string err;
    std::unique_ptr<GgufModel> side, main;
    std::unique_ptr<Ds41DSparkExl3> exl3;
    Ds41Geometry g;
    ggml_backend_t be = nullptr;
    bool is_gpu = false;
    int64_t D = 0, HC = 0, DH = 0, NH = 0, OG = 0, OL = 0, OGD = 0, NE = 0, NU = 3, V = 0, BS = 6;
    int mask_id = 128799;
    std::vector<int> tl { 28, 32, 36 };
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, ggml_tensor *> w;
    const uint8_t * embd = nullptr;
    int embd_type = GGML_TYPE_F16;
    size_t wbytes = 0;
    std::vector<float> rel_bias, gate_bias, block_sink;
    ggml_context * sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    ggml_tensor * i_emb = nullptr, * i_xs = nullptr, * i_pre1 = nullptr, * i_bpos = nullptr, * i_pre = nullptr;
    ggml_tensor * i_cidx[3] = {}, * i_mask[3] = {}, * i_widx = nullptr, * i_cmask = nullptr;
    ggml_tensor * i_eprev = nullptr;
    ggml_tensor * s_rb[6] = {}, * s_gb[6] = {};
    ggml_tensor * s_dh = nullptr, * s_bk = nullptr;
    ggml_tensor * s_k36 = nullptr, * s_last_id = nullptr, * s_prev_q = nullptr;
    ggml_tensor * i_gum = nullptr, * i_invt = nullptr;
    ggml_tensor * r_zero = nullptr, * r_wts[3] = {};
    ggml_tensor * i_tok2 = nullptr;
    float samp_t = 0.0f;
    float last_sent_t = -1.0f;
    std::mt19937_64 srng;
    std::vector<float> gpool;
#ifdef STRATA_ENABLE_CUDA
    float * d_gpool = nullptr;
    size_t d_gpool_n = 0;
#endif
    bool gpu_embd_ok = false;
#ifdef STRATA_ENABLE_CUDA
    EmbdOpCtx embd_ctx;
    ggml_cuda_custom_op embd_cop{};
#endif
    struct G {
        ggml_context * c = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_gallocr_t ga = nullptr;
        ggml_tensor * id = nullptr;
        ggml_tensor * p = nullptr;
        std::vector<ggml_tensor *> q;
        bool alloced = false;
    };
    std::map<std::pair<int, int>, G> fused_graphs;
    std::map<std::pair<int, int>, G> seq_graphs;
    ggml_tensor * last_q[5] = {};
    int last_q_n = 0;
    bool h_q_ready = false;
    const void * bound[12] = {};
    uint8_t * hbuf = nullptr;
    bool hpinned = false;
    float * h_emb = nullptr, * h_eprev = nullptr, * h_xs = nullptr, * h_pre1 = nullptr;
    int32_t * h_bpos = nullptr, * h_widx = nullptr, * h_cidx = nullptr;
    float * h_mask = nullptr, * h_cmask = nullptr;
    int32_t * h_ids = nullptr;
    float * h_p = nullptr;
    float * h_q = nullptr;
    std::thread stash_th;
    double ms = 0, main_ms = 0;

    ~Impl() {
        if (stash_th.joinable()) stash_th.join();
        drop_graphs();
#ifdef STRATA_ENABLE_CUDA
        if (d_gpool) {
            if (cfg.cuda_device >= 0) cudaSetDevice(cfg.cuda_device);
            cudaFree(d_gpool);
            d_gpool = nullptr;
        }
#endif
        if (sbuf) ggml_backend_buffer_free(sbuf);
        if (sctx) ggml_free(sctx);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
        if (hbuf) {
#ifdef STRATA_ENABLE_CUDA
            if (hpinned) cudaFreeHost(hbuf);
            else delete[] hbuf;
#else
            delete[] hbuf;
#endif
        }
    }
    ggml_tensor * W(const std::string & n) const {
        auto it = w.find(n);
        if (it == w.end()) { std::fprintf(stderr, "[ds41_dfly2] missing weight %s\n", n.c_str()); std::abort(); }
        return it->second;
    }
    ggml_tensor * LW(int b, const std::string & n) const { return W("layers." + std::to_string(b) + "." + n); }
    ggml_tensor * CW(const std::string & n) const { return W("hidden_correction." + n); }
    bool load(std::string & e);
    void check_bound(const Ds41DFly2Ctx & cx) {
        const void * b[12] = {
            cx.raw[0], cx.raw[1], cx.raw[2], cx.comp[0], cx.comp[1], cx.comp[2],
            cx.raw[0] ? cx.raw[0]->data : nullptr,
            cx.raw[1] ? cx.raw[1]->data : nullptr,
            cx.raw[2] ? cx.raw[2]->data : nullptr,
            cx.comp[0] ? cx.comp[0]->data : nullptr,
            cx.comp[1] ? cx.comp[1]->data : nullptr,
            cx.comp[2] ? cx.comp[2]->data : nullptr
        };
        if (std::memcmp(b, bound, sizeof b) != 0) {
            drop_graphs();
            std::memcpy(bound, b, sizeof b);
        }
    }
    G & build_fused_graph(int depth, int mode, const Ds41DFly2Ctx & c);
    G & build_seq_graph(int j, int mode, const Ds41DFly2Ctx & c);
    void drop_graphs() {
        for (auto & kv : fused_graphs) { if (kv.second.ga) ggml_gallocr_free(kv.second.ga); if (kv.second.c) ggml_free(kv.second.c); }
        for (auto & kv : seq_graphs) { if (kv.second.ga) ggml_gallocr_free(kv.second.ga); if (kv.second.c) ggml_free(kv.second.c); }
        fused_graphs.clear();
        seq_graphs.clear();
        last_q_n = 0;
        for (int i = 0; i < 5; ++i) last_q[i] = nullptr;
    }
};

Ds41DFly2::Ds41DFly2() : p_(new Impl) {}
Ds41DFly2::~Ds41DFly2() = default;
const std::vector<int> & Ds41DFly2::target_layers() const { return p_->tl; }
int Ds41DFly2::n_draft() const { return (int) p_->BS - 1; }
int64_t Ds41DFly2::vocab() const { return p_->V; }
double Ds41DFly2::last_ms() const { return p_->ms; }
double Ds41DFly2::last_main_ms() const { return p_->main_ms; }
size_t Ds41DFly2::weight_bytes() const { return p_->wbytes; }
const std::string & Ds41DFly2::last_error() const { return p_->err; }

void Ds41DFly2::set_sampling(float temp, uint64_t seed) {
    Impl & im = *p_;
    im.samp_t = temp > 0.0f ? temp : 0.0f;
    if (im.samp_t <= 0.0f) return;
    im.srng.seed(seed ^ 0x9e3779b97f4a7c15ull);
    if (im.gpool.empty()) {
        im.gpool.resize((size_t) 4 << 20);
        std::mt19937_64 g(0x5eed5eedull ^ seed);
        std::uniform_real_distribution<double> u(std::nextafter(0.0, 1.0), 1.0);
        for (float & x : im.gpool) x = (float) -std::log(-std::log(u(g)));
    }
#ifdef STRATA_ENABLE_CUDA
    if (im.is_gpu && !im.d_gpool) {
        if (im.cfg.cuda_device >= 0) cudaSetDevice(im.cfg.cuda_device);
        if (cudaMalloc((void **) &im.d_gpool, im.gpool.size() * sizeof(float)) == cudaSuccess) {
            if (cudaMemcpy(im.d_gpool, im.gpool.data(), im.gpool.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
                im.d_gpool_n = im.gpool.size();
            } else {
                cudaFree(im.d_gpool);
                im.d_gpool = nullptr;
            }
        }
    }
#endif
}

bool Ds41DFly2::draft_q(int i, std::vector<float> & q) const {
    const Impl & im = *p_;
    if (i < 0 || i >= im.last_q_n) return false;
    q.resize((size_t) im.V);
    if (im.h_q_ready && im.h_q) {
        std::memcpy(q.data(), im.h_q + (size_t) i * (size_t) im.V, q.size() * 4);
        return true;
    }
    if (!im.last_q[i]) return false;
    ggml_backend_tensor_get(im.last_q[i], q.data(), 0, q.size() * 4);
    return true;
}

bool Ds41DFly2::Impl::load(std::string & e) {
    struct Src { const GgufModel * m; const TensorInfo * ti; std::string name; };
    std::vector<Src> src;
    for (size_t sh = 0; sh < side->size(); ++sh)
        for (const auto & ti : side->shard(sh).tensors()) src.push_back({ side.get(), &ti, ti.name });
    const TensorInfo * out = main->find("output.weight");
    const TensorInfo * onorm = main->find("output_norm.weight");
    size_t se = 0;
    const TensorInfo * te = main->find("token_embd.weight", &se);
    if (!out || !onorm || !te) { e = "the trunk GGUF lacks output.weight / output_norm.weight / token_embd.weight"; return false; }
    if (!ds41_embd_type_ok((int) te->type)) { e = "token_embd type has no row reader"; return false; }
    embd_type = (int) te->type;
    ggml_type ht = GGML_TYPE_COUNT;
    const char * h_env = std::getenv("STRATA_DFLY2_HEAD_TYPE");
    if (h_env && *h_env) {
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && std::strcmp(nm, h_env) == 0) ht = (ggml_type) i;
        }
        if (ht == GGML_TYPE_COUNT) { e = std::string("STRATA_DFLY2_HEAD_TYPE: unknown type ") + h_env; return false; }
        if (ggml_quantize_requires_imatrix(ht)) { e = std::string("STRATA_DFLY2_HEAD_TYPE ") + h_env + " needs an imatrix"; return false; }
        ggml_quantize_init(ht);
    }
    const bool own_head = ht != GGML_TYPE_COUNT;
    if (!cfg.shared_head || own_head) src.push_back({ main.get(), out, "output.weight" });
    if (!cfg.shared_out_norm) src.push_back({ main.get(), onorm, "output_norm.weight" });

    ggml_type xt = GGML_TYPE_COUNT;
    if (const char * x = std::getenv("STRATA_DFLY2_EXP_TYPE")) {
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && std::strcmp(nm, x) == 0) xt = (ggml_type) i;
        }
        if (xt == GGML_TYPE_COUNT) { e = std::string("STRATA_DFLY2_EXP_TYPE: unknown type ") + x; return false; }
        if (ggml_quantize_requires_imatrix(xt)) { e = std::string("STRATA_DFLY2_EXP_TYPE ") + x + " needs an imatrix"; return false; }
        ggml_quantize_init(xt);
    }

    ggml_type dt = GGML_TYPE_COUNT;
    const char * d_env = std::getenv("STRATA_DFLY2_DENSE_TYPE");
    if (!d_env || !*d_env) d_env = std::getenv("STRATA_DSPARK_DENSE_TYPE");
    if (d_env && *d_env) {
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && std::strcmp(nm, d_env) == 0) dt = (ggml_type) i;
        }
        if (dt == GGML_TYPE_COUNT) { e = std::string("STRATA_DFLY2_DENSE_TYPE: unknown type ") + d_env; return false; }
        if (ggml_quantize_requires_imatrix(dt)) { e = std::string("STRATA_DFLY2_DENSE_TYPE ") + d_env + " needs an imatrix"; return false; }
        ggml_quantize_init(dt);
    }

    auto is_exp = [](const std::string & n) { return n.find(".ffn.experts.") != std::string::npos; };
    auto is_gate_wb = [](const std::string & n) {
        auto ends = [&](const char * x) { const size_t l = std::strlen(x); return n.size() > l && n.compare(n.size() - l, l, x) == 0; };
        return ends(".ffn.gate.weight") || ends(".ffn.gate.bias");
    };

    const std::string exl3_path = !cfg.exl3_pack.empty() ? cfg.exl3_pack
        : (std::getenv("STRATA_EXL3_DFLY2") ? std::string(std::getenv("STRATA_EXL3_DFLY2")) : std::string());
    if (!exl3_path.empty()) {
        if (!is_gpu) { e = "STRATA_EXL3_DFLY2 requires a CUDA backend"; return false; }
        exl3 = std::make_unique<Ds41DSparkExl3>();
        if (!exl3->load(exl3_path, cfg.cuda_device, (int) BS, (int) NU, (float) g.swiglu_limit, e)) return false;
        std::vector<Src> filtered;
        filtered.reserve(src.size());
        for (auto & s : src) {
            if (!is_exp(s.name) && !is_gate_wb(s.name)) filtered.push_back(std::move(s));
        }
        src = std::move(filtered);
    }

    ggml_init_params ip = { (src.size() + 16) * ggml_tensor_overhead(), nullptr, true };
    wctx = ggml_init(ip);
    for (auto & s : src) {
        int64_t ne[GGML_MAX_DIMS] = { 1, 1, 1, 1 };
        for (size_t d = 0; d < s.ti->shape.size() && d < GGML_MAX_DIMS; ++d) ne[d] = (int64_t) s.ti->shape[d];
        const bool dense_rq = dt != GGML_TYPE_COUNT && !is_exp(s.name) && s.name != "output.weight" &&
                              (ggml_type) s.ti->type == GGML_TYPE_Q8_0 && s.ti->shape.size() >= 2 &&
                              ne[0] % ggml_blck_size(dt) == 0;
        const ggml_type ty = (own_head && s.name == "output.weight") ? ht :
                             (xt != GGML_TYPE_COUNT && is_exp(s.name)) ? xt :
                             dense_rq ? dt : (ggml_type) s.ti->type;
        if (ty != (ggml_type) s.ti->type && ne[0] % ggml_blck_size(ty)) { e = s.name + ": row not a multiple of the block"; return false; }
        ggml_tensor * t = ggml_new_tensor(wctx, ty, (int) s.ti->shape.size(), ne);
        ggml_set_name(t, s.name.c_str());
        w[s.name] = t;
    }
    if (exl3) {
        for (int b = 0; b < 3; ++b) {
            const std::string wn = "layers." + std::to_string(b) + ".ffn.gate.weight";
            const std::string bn = "layers." + std::to_string(b) + ".ffn.gate.bias";
            ggml_tensor * tw = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, D, exl3->n_experts());
            ggml_set_name(tw, wn.c_str());
            w[wn] = tw;
            ggml_tensor * tb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, exl3->n_experts());
            ggml_set_name(tb, bn.c_str());
            w[bn] = tb;
        }
    }
    wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_get_default_buffer_type(be));
    if (!wbuf) { e = "cannot allocate the DFly2 weights on the backend"; return false; }

    struct Stash { std::string key; std::vector<uint8_t> bytes; };
    static Stash stash;
    const bool use_stash = (std::getenv("STRATA_DSPARK_STASH") && std::getenv("STRATA_DSPARK_STASH")[0] == '1') ||
                           (std::getenv("STRATA_DFLY2_STASH") && std::getenv("STRATA_DFLY2_STASH")[0] == '1');
    const uint8_t * wbase = (const uint8_t *) ggml_backend_buffer_get_base(wbuf);
    const size_t wsize = ggml_backend_buffer_get_size(wbuf);
    std::string skey;
    if (use_stash) {
        skey = side->shard(0).path() + "|" + main->shard(0).path() + "|" + exl3_path + "|" + std::to_string(wsize) + "|" +
               (d_env ? d_env : "") + "|" + (h_env ? h_env : "") + "|" +
               (std::getenv("STRATA_DFLY2_EXP_TYPE") ? std::getenv("STRATA_DFLY2_EXP_TYPE") : "");
    }
    bool restored = false;
    if (use_stash && stash.key == skey && stash.bytes.size() == wsize) {
        for (auto & s : src) {
            ggml_tensor * t = w[s.name];
            const size_t off = (size_t) ((const uint8_t *) t->data - wbase);
            ggml_backend_tensor_set(t, stash.bytes.data() + off, 0, ggml_nbytes(t));
            wbytes += ggml_nbytes(t);
        }
        restored = true;
    }

    for (auto & s : (restored ? decltype(src) {} : src)) {
        size_t sh = 0;
        s.m->find(s.ti->name, &sh);
        ggml_tensor * t = w[s.name];
        const void * data = s.m->shard(sh).tensor_data(*s.ti);
        if (t->type == (ggml_type) s.ti->type) {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        } else {
            const ggml_type st = (ggml_type) s.ti->type;
            const auto * tr = ggml_get_type_traits(st);
            if (!tr->to_float) { e = s.name + ": no dequantizer for " + ggml_type_name(st); return false; }
            const int64_t n0 = t->ne[0], rows = ggml_nrows(t);
            const size_t srow = ggml_row_size(st, n0), drow = ggml_row_size(t->type, n0);
            std::vector<uint8_t> o((size_t) rows * drow);
            const int nth = std::max(1u, std::thread::hardware_concurrency());
            const int64_t per = (rows + nth - 1) / nth;
            std::vector<std::thread> th;
            for (int i = 0; i < nth; ++i)
                th.emplace_back([&, i]() {
                    const int64_t r0 = i * per, r1 = std::min(rows, r0 + per);
                    std::vector<float> f((size_t) 256 * n0);
                    for (int64_t r = r0; r < r1; r += 256) {
                        const int64_t nr = std::min<int64_t>(256, r1 - r);
                        for (int64_t k = 0; k < nr; ++k)
                            tr->to_float((const uint8_t *) data + (size_t) (r + k) * srow, f.data() + (size_t) k * n0, n0);
                        ggml_quantize_chunk(t->type, f.data(), o.data() + (size_t) r * drow, 0, nr, n0, nullptr);
                    }
                });
            for (auto & x : th) x.join();
            ggml_backend_tensor_set(t, o.data(), 0, o.size());
        }
        wbytes += ggml_nbytes(t);
    }

    if (exl3) {
        for (int b = 0; b < 3; ++b) {
            ggml_tensor * tw = LW(b, "ffn.gate.weight");
            ggml_tensor * tb = LW(b, "ffn.gate.bias");
            ggml_backend_tensor_set(tw, exl3->gate_weight_f16(b), 0, ggml_nbytes(tw));
            ggml_backend_tensor_set(tb, exl3->gate_bias_f32(b), 0, ggml_nbytes(tb));
            wbytes += ggml_nbytes(tw) + ggml_nbytes(tb);
        }
        wbytes += exl3->device_bytes();
    }

    if (use_stash && !restored) {
        std::vector<std::pair<ggml_tensor *, size_t>> ts;
        for (auto & s : src) {
            ggml_tensor * t = w[s.name];
            ts.emplace_back(t, (size_t) ((const uint8_t *) t->data - wbase));
        }
        stash.key.clear();
        stash_th = std::thread([ts = std::move(ts), skey, wsize]() {
            std::vector<uint8_t> b(wsize);
            for (const auto & x : ts) ggml_backend_tensor_get(x.first, b.data() + x.second, 0, ggml_nbytes(x.first));
            stash.bytes = std::move(b);
            stash.key = skey;
        });
    }

    auto share = [&](ggml_tensor * h, const TensorInfo * ti, const char * nm) -> bool {
        if (h->ne[0] != (int64_t) ti->shape[0] || (ti->shape.size() > 1 && h->ne[1] != (int64_t) ti->shape[1])) {
            e = std::string(nm) + ": shared tensor shape differs"; return false;
        }
        if (!h->buffer || ggml_backend_buffer_get_type(h->buffer) != ggml_backend_get_default_buffer_type(be)) {
            e = std::string(nm) + ": shared tensor is not on the DFly2 backend"; return false;
        }
        w[nm] = h;
        return true;
    };
    if (cfg.shared_head && !own_head && !share(cfg.shared_head, out, "output.weight")) return false;
    if (cfg.shared_out_norm && !share(cfg.shared_out_norm, onorm, "output_norm.weight")) return false;
    embd = main->shard(se).tensor_data(*te);

#ifdef STRATA_ENABLE_CUDA
    const bool allow_gpu_embd = !(std::getenv("STRATA_DFLY2_CPU_EMBD") && std::getenv("STRATA_DFLY2_CPU_EMBD")[0] == '1');
    if (is_gpu && allow_gpu_embd && (D % 256 == 0) && strata::kernels::embed_type_supported(embd_type) && main->in_bounds(*te, se)) {
        const size_t rb = strata::kernels::iq_row_bytes(embd_type, D);
        const size_t tb = rb * (size_t) V;
        if (rb > 0 && strata::tensor_payload_bytes(*te) == tb) {
            EmbdStash & est = global_embd_stash();
            std::lock_guard<std::mutex> lk(est.mu);
            const std::string ekey = main->shard(se).path() + "|" + std::to_string(tb) + "|" + std::to_string(embd_type);
            if (est.key != ekey || !est.dev) {
                if (est.host) { cudaFreeHost(est.host); est.host = nullptr; est.dev = nullptr; }
                int prev_d = -1;
                cudaGetDevice(&prev_d);
                if (cfg.cuda_device >= 0) cudaSetDevice(cfg.cuda_device);
                void * hptr = nullptr;
                void * dptr = nullptr;
                if (cudaHostAlloc(&hptr, tb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess && dptr != nullptr) {
                    const size_t nt = 8;
                    const size_t chunk = (tb / nt + 4095) & ~(size_t) 4095;
                    std::vector<std::thread> cth;
                    for (size_t o = 0; o < tb; o += chunk) {
                        cth.emplace_back([hptr, o, chunk, tb, this] {
                            std::memcpy((uint8_t *) hptr + o, embd + o, std::min(chunk, tb - o));
                        });
                    }
                    for (auto & th : cth) th.join();
                    est.host = hptr;
                    est.dev = dptr;
                    est.row_bytes = rb;
                    est.total_bytes = tb;
                    est.key = ekey;
                } else {
                    if (hptr) cudaFreeHost(hptr);
                    (void) cudaGetLastError();
                }
                if (prev_d >= 0 && cfg.cuda_device >= 0) cudaSetDevice(prev_d);
            }
            if (est.dev) {
                embd = (const uint8_t *) est.host;
                embd_ctx.type = embd_type;
                embd_ctx.dev_table = est.dev;
                embd_ctx.row_bytes = est.row_bytes;
                embd_ctx.n_embd = D;
                embd_cop = { GGML_CUDA_CUSTOM_MAGIC, &embd_cuda_op, &embd_ctx };
                gpu_embd_ok = true;
            }
        }
    }
#endif

    auto host_f32 = [&](const char * nm, std::vector<float> & v, size_t n) -> bool {
        size_t sh = 0;
        const TensorInfo * ti = side->find(nm, &sh);
        if (!ti || ti->type != GGML_TYPE_F32) { e = std::string("DFly2 sidecar: missing F32 ") + nm; return false; }
        int64_t el = 1;
        for (auto x : ti->shape) el *= (int64_t) x;
        if ((size_t) el != n) { e = std::string("DFly2 sidecar: bad size of ") + nm; return false; }
        const float * d = (const float *) side->shard(sh).tensor_data(*ti);
        v.assign(d, d + n);
        return true;
    };
    if (!host_f32("hidden_correction.attention.block_rel_bias", rel_bias, (size_t) (NH * NSLOT))) return false;
    if (!host_f32("hidden_correction.attention.block_gate_bias", gate_bias, (size_t) (NH * NSLOT))) return false;
    if (!host_f32("hidden_correction.attention.block_sink", block_sink, (size_t) NH)) return false;
    return true;
}

bool Ds41DFly2::init(const Ds41DFly2Config & cfg, std::string & err) {
    Impl & im = *p_;
    im.cfg = cfg;
    im.be = cfg.backend;
    if (!im.be) { err = "Ds41DFly2: a backend is required"; return false; }
    try {
        im.side = std::make_unique<GgufModel>(GgufModel::open(cfg.sidecar));
        im.main = std::make_unique<GgufModel>(GgufModel::open(cfg.main_gguf));
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    if (!(err = ds41_read_geometry(*im.main, im.g)).empty()) return false;
    const Ds41Geometry & G = im.g;
    im.D = G.n_embd; im.HC = G.hc; im.DH = G.d_head; im.NH = G.n_head; im.OG = G.o_groups; im.OL = G.o_lora;
    im.OGD = G.n_head * G.d_head / G.o_groups; im.V = G.vocab;
    im.is_gpu = ggml_backend_dev_type(ggml_backend_get_device(im.be)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    if (const MetaValue * v = im.side->meta().get("dfly2.block_size")) im.BS = (int64_t) v->u;
    if (const MetaValue * v = im.side->meta().get("dfly2.mask_token_id")) im.mask_id = (int) v->u;
    if (const MetaValue * v = im.side->meta().get("dfly2.n_expert_used")) im.NU = (int64_t) v->u;
    if (im.BS != 6) { err = "DFly2: block size " + std::to_string(im.BS) + " (this port is built for 6)"; return false; }
    if (!im.load(err)) return false;
    im.NE = im.exl3 ? im.exl3->n_experts() : im.LW(0, "ffn.experts.w1.weight")->ne[2];
    if (im.W("mtp_fusion.eh_proj.weight")->ne[0] != 2 * im.D) { err = "DFly2: mtp_fusion.eh_proj is not [2*n_embd, n_embd]"; return false; }
    ggml_init_params sp = { 64 * ggml_tensor_overhead(), nullptr, true };
    im.sctx = ggml_init(sp);
    auto T1 = [&](ggml_type t, int64_t a) { return ggml_new_tensor_1d(im.sctx, t, a); };
    auto T2 = [&](ggml_type t, int64_t a, int64_t b) { return ggml_new_tensor_2d(im.sctx, t, a, b); };
    im.i_emb = T2(GGML_TYPE_F32, im.D, im.BS);
    im.i_xs = ggml_new_tensor_3d(im.sctx, GGML_TYPE_F32, im.D, im.HC, 1);
    im.i_pre1 = T2(GGML_TYPE_F32, im.HC, 1);
    im.i_bpos = T1(GGML_TYPE_I32, im.BS);
    im.i_pre = T2(GGML_TYPE_F32, im.HC, im.BS);
    for (int i = 0; i < 3; ++i) { im.i_cidx[i] = T1(GGML_TYPE_I32, TOP); im.i_mask[i] = T2(GGML_TYPE_F32, MP, im.BS); }
    im.i_widx = T1(GGML_TYPE_I32, WIN);
    im.i_cmask = T2(GGML_TYPE_F32, MC, 1);
    im.i_eprev = T2(GGML_TYPE_F32, im.D, 2);
    for (int j = 1; j < (int) im.BS; ++j) {
        im.s_rb[j] = T2(GGML_TYPE_F32, im.BS + 1, im.NH);
        im.s_gb[j] = T2(GGML_TYPE_F32, 1, im.NH);
    }
    im.s_dh = T2(GGML_TYPE_F32, im.D, im.BS);
    im.s_bk = T2(GGML_TYPE_F32, im.DH, im.BS);
    im.s_k36 = T2(GGML_TYPE_F16, im.DH, MC);
    im.s_last_id = T1(GGML_TYPE_I32, 1);
    im.s_prev_q = T1(GGML_TYPE_F32, 1);
    im.i_gum = T2(GGML_TYPE_F32, im.V, im.BS - 1);
    im.i_invt = T1(GGML_TYPE_F32, 1);
    im.r_zero = T1(GGML_TYPE_F32, im.NE);
    for (int b = 0; b < 3; ++b) im.r_wts[b] = T2(GGML_TYPE_F32, im.NU, im.BS);
    im.i_tok2 = T1(GGML_TYPE_I32, 2);
    im.sbuf = ggml_backend_alloc_ctx_tensors_from_buft(im.sctx, ggml_backend_get_default_buffer_type(im.be));
    if (!im.sbuf) { err = "cannot allocate the DFly2 state"; return false; }
    ggml_backend_buffer_clear(im.sbuf, 0);

    std::vector<float> pre((size_t) (im.HC * im.BS), 0.0f);
    for (int64_t t = 0; t < im.BS; ++t) pre[(size_t) (t * im.HC)] = 1.0f;
    ggml_backend_tensor_set(im.i_pre, pre.data(), 0, pre.size() * 4);

    std::vector<float> emb0((size_t) (im.D * im.BS));
    ds41_embd_row(im.embd, im.embd_type, im.D, im.mask_id, emb0.data());
    for (int64_t t = 1; t < im.BS; ++t) std::memcpy(emb0.data() + (size_t) (t * im.D), emb0.data(), (size_t) im.D * 4);
    ggml_backend_tensor_set(im.i_emb, emb0.data(), 0, emb0.size() * 4);

    for (int j = 1; j < (int) im.BS; ++j) {
        std::vector<float> rb((size_t) ((im.BS + 1) * im.NH), NEG_INF);
        std::vector<float> gb((size_t) im.NH);
        for (int64_t h = 0; h < im.NH; ++h) {
            for (int s = 0; s <= j; ++s) rb[(size_t) (h * (im.BS + 1) + s)] = im.rel_bias[(size_t) (h * NSLOT + (j - s))];
            rb[(size_t) (h * (im.BS + 1) + im.BS)] = im.block_sink[(size_t) h];
            gb[(size_t) h] = im.gate_bias[(size_t) (h * NSLOT + j)];
        }
        ggml_backend_tensor_set(im.s_rb[j], rb.data(), 0, rb.size() * 4);
        ggml_backend_tensor_set(im.s_gb[j], gb.data(), 0, gb.size() * 4);
    }

    auto a64 = [](size_t n) { return (n + 63) & ~(size_t) 63; };
    size_t off = 0;
    const size_t o_emb = off; off += a64((size_t) im.D * 4);
    const size_t o_eprev = off; off += a64((size_t) im.D * 4);
    const size_t o_xs = off; off += a64((size_t) (im.HC * im.D) * 4);
    const size_t o_pre1 = off; off += a64((size_t) im.HC * 4);
    const size_t o_bpos = off; off += a64((size_t) im.BS * 4);
    const size_t o_widx = off; off += a64((size_t) WIN * 4);
    const size_t o_cidx = off; off += a64((size_t) (3 * TOP) * 4);
    const size_t o_mask = off; off += a64((size_t) (3 * MP * im.BS) * 4);
    const size_t o_cmask = off; off += a64((size_t) MC * 4);
    const size_t o_ids = off; off += a64((size_t) im.BS * 4);
    const size_t o_p = off; off += a64((size_t) im.BS * 4);
    const size_t o_q = off; off += a64((size_t) (im.BS - 1) * (size_t) im.V * 4);
#ifdef STRATA_ENABLE_CUDA
    if (im.is_gpu && cudaHostAlloc((void **) &im.hbuf, off, cudaHostAllocDefault) == cudaSuccess) {
        im.hpinned = true;
    } else
#endif
    {
        im.hbuf = new uint8_t[off];
    }
    im.h_emb = (float *) (im.hbuf + o_emb);
    im.h_eprev = (float *) (im.hbuf + o_eprev);
    im.h_xs = (float *) (im.hbuf + o_xs);
    im.h_pre1 = (float *) (im.hbuf + o_pre1);
    im.h_bpos = (int32_t *) (im.hbuf + o_bpos);
    im.h_widx = (int32_t *) (im.hbuf + o_widx);
    im.h_cidx = (int32_t *) (im.hbuf + o_cidx);
    im.h_mask = (float *) (im.hbuf + o_mask);
    im.h_cmask = (float *) (im.hbuf + o_cmask);
    im.h_ids = (int32_t *) (im.hbuf + o_ids);
    im.h_p = (float *) (im.hbuf + o_p);
    im.h_q = (float *) (im.hbuf + o_q);
    return true;
}

Ds41DFly2::Impl::G & Ds41DFly2::Impl::build_fused_graph(int depth, int mode, const Ds41DFly2Ctx & cx) {
    check_bound(cx);
    G & gr = fused_graphs[{ depth, mode }];
    if (gr.gf) return gr;
    const bool sampled = mode == 2;
    ggml_init_params ip = { 16384 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true };
    ggml_context * c = gr.c = ggml_init(ip);
    ggml_cgraph * gf = gr.gf = ggml_new_graph_custom(c, 16384, false);
    const Ds41Geometry & Gm = g;
    const float eps = (float) Gm.rms_eps;
    auto rms_w = [&](ggml_tensor * x, ggml_tensor * wt) { return ggml_mul(c, ggml_rms_norm(c, x, eps), wt); };
    auto rope = [&](ggml_tensor * a, ggml_tensor * pos, bool back) {
        const float base = (float) Gm.compress_rope_base, fscale = (float) (1.0 / Gm.rope_factor);
        const float attn = 1.0f / (1.0f + 0.1f * std::log(1.0f / fscale));
        const int n_ctx = (int) Gm.orig_ctx, nd = (int) Gm.d_rope;
        ggml_tensor * r = back ? ggml_rope_ext_back(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, n_ctx, base, fscale, 1.0f, attn, (float) Gm.beta_fast, (float) Gm.beta_slow)
                               : ggml_rope_ext(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, n_ctx, base, fscale, 1.0f, attn, (float) Gm.beta_fast, (float) Gm.beta_slow);
        return ggml_rope_set_offset(r, (int) (a->ne[0] - nd));
    };
    auto hc_mixes = [&](ggml_tensor * x, ggml_tensor * fn, ggml_tensor * sc, ggml_tensor * bs,
                        ggml_tensor ** pre, ggml_tensor ** post, ggml_tensor ** comb) {
        const int64_t nt = x->ne[2];
        ggml_tensor * flat = ggml_rms_norm(c, ggml_reshape_2d(c, x, HC * D, nt), eps);
        ggml_tensor * mixes = ggml_mul_mat(c, fn, flat);
        ggml_mul_mat_set_prec(mixes, GGML_PREC_F32);
        ggml_tensor * m_pre = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], 0);
        ggml_tensor * m_post = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], (size_t) HC * mixes->nb[0]);
        *pre = ggml_add(c, ggml_mul(c, m_pre, ggml_view_1d(c, sc, 1, 0)), ggml_view_1d(c, bs, HC, 0));
        *pre = ggml_scale_bias(c, ggml_sigmoid(c, *pre), 1.0f, (float) Gm.hc_eps);
        *post = ggml_add(c, ggml_mul(c, m_post, ggml_view_1d(c, sc, 1, sizeof(float))), ggml_view_1d(c, bs, HC, (size_t) HC * sizeof(float)));
        *post = ggml_scale(c, ggml_sigmoid(c, *post), 2.0f);
        *comb = ggml_dsv4_hc_comb(c, mixes, sc, bs, (float) Gm.hc_eps, (int32_t) Gm.hc_iters);
    };
    auto ctx_keys = [&](int i) {
        ggml_tensor * kc = ggml_get_rows(c, cx.comp[i], i_cidx[i]);
        ggml_tensor * kw = ggml_get_rows(c, cx.raw[i], i_widx);
        if (kc->type != GGML_TYPE_F32) kc = ggml_cast(c, kc, GGML_TYPE_F32);
        if (kw->type != GGML_TYPE_F32) kw = ggml_cast(c, kw, GGML_TYPE_F32);
        return ggml_concat(c, kc, kw, 1);
    };
    auto grouped = [&](ggml_tensor * o, ggml_tensor * pos, ggml_tensor * wo_a_w, ggml_tensor * wo_b_w, int64_t n) {
        o = rope(o, pos, true);
        o = ggml_permute(c, ggml_reshape_3d(c, o, OGD, OG, n), 0, 2, 1, 3);
        ggml_tensor * wo_a = ggml_reshape_3d(c, wo_a_w, OGD, OL, OG);
        ggml_tensor * oa = ggml_permute(c, ggml_mul_mat(c, wo_a, o), 0, 2, 1, 3);
        return ggml_mul_mat(c, wo_b_w, ggml_cont_2d(c, oa, OL * OG, n));
    };
    const float scale = 1.0f / std::sqrt((float) DH);

    ggml_tensor * bpos = i_bpos;
    ggml_tensor * e0 = ggml_view_2d(c, i_emb, D, 1, i_emb->nb[1], 0);
    ggml_tensor * hfin = rms_w(ggml_dsv4_hc_pre(c, i_xs, i_pre1), W("output_norm.weight"));
    ggml_tensor * fu = ggml_mul_mat(c, W("mtp_fusion.eh_proj.weight"),
                                    ggml_concat(c, rms_w(e0, W("mtp_fusion.enorm.weight")), rms_w(hfin, W("mtp_fusion.hnorm.weight")), 0));
    ggml_tensor * x0 = ggml_add(c, e0, ggml_mul(c, fu, W("mtp_fusion.gate")));
    ggml_tensor * xin = ggml_concat(c, x0, ggml_view_2d(c, i_emb, D, BS - 1, i_emb->nb[1], i_emb->nb[1]), 1);
    ggml_tensor * x = ggml_repeat(c, ggml_reshape_3d(c, xin, D, 1, BS), ggml_new_tensor_3d(c, GGML_TYPE_F32, D, HC, BS));
    ggml_tensor * pre = i_pre;
    const float lim = (float) Gm.swiglu_limit;
    ggml_tensor * ctx36 = nullptr;
    for (int b = 0; b < 3; ++b) {
        ggml_tensor * a_pre, * a_post, * a_comb;
        hc_mixes(x, LW(b, "hc_attn_fn"), LW(b, "hc_attn_scale"), LW(b, "hc_attn_base"), &a_pre, &a_post, &a_comb);
        ggml_tensor * xn = rms_w(ggml_dsv4_hc_pre(c, x, pre), LW(b, "attn_norm.weight"));
        ggml_tensor * qr = rms_w(ggml_mul_mat(c, LW(b, "attn.wq_a.weight"), xn), LW(b, "attn.q_norm.weight"));
        ggml_tensor * q = rope(ggml_reshape_3d(c, ggml_mul_mat(c, LW(b, "attn.wq_b.weight"), qr), DH, NH, BS), bpos, false);
        ggml_tensor * kvb = rms_w(ggml_mul_mat(c, LW(b, "attn.wkv.weight"), xn), LW(b, "attn.kv_norm.weight"));
        kvb = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, kvb, DH, 1, BS), bpos, false), DH, BS);
        ggml_tensor * ck = ctx_keys(b);
        if (b == 2) ctx36 = ck;
        ggml_tensor * K = ggml_pad(c, ggml_concat(c, ck, kvb, 1), 0, (int) (MP - NCTX - BS), 0, 0);
        ggml_tensor * k4 = ggml_cast(c, ggml_reshape_4d(c, K, DH, MP, 1, 1), GGML_TYPE_F16);
        ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, BS, 1), 0, 2, 1, 3);
        ggml_tensor * m4 = ggml_cast(c, ggml_reshape_4d(c, i_mask[b], MP, BS, 1, 1), GGML_TYPE_F16);
        ggml_tensor * o = ggml_flash_attn_ext(c, q4, k4, k4, m4, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, LW(b, "attn.attn_sink"));
        ggml_tensor * attn = grouped(ggml_reshape_3d(c, o, DH, NH, BS), bpos, LW(b, "attn.wo_a.weight"), LW(b, "attn.wo_b.weight"), BS);
        ggml_tensor * h = ggml_dsv4_hc_post(c, attn, x, a_post, a_comb);
        ggml_tensor * f_pre, * f_post, * f_comb;
        hc_mixes(h, LW(b, "hc_ffn_fn"), LW(b, "hc_ffn_scale"), LW(b, "hc_ffn_base"), &f_pre, &f_post, &f_comb);
        ggml_tensor * fn = rms_w(ggml_dsv4_hc_pre(c, h, a_pre), LW(b, "ffn_norm.weight"));
        ggml_tensor * rl = ggml_mul_mat(c, LW(b, "ffn.gate.weight"), fn);
        ggml_mul_mat_set_prec(rl, GGML_PREC_F32);
        ggml_tensor * ids = nullptr, * wts = nullptr;
        if (is_gpu) {
            ids = ggml_dsv41_route(c, rl, LW(b, "ffn.gate.bias"), ggml_view_1d(c, r_zero, rl->ne[0], 0), nullptr,
                                   r_wts[b], (int) NU, Gm.norm_topk && NU > 1, (float) Gm.weights_scale);
            wts = r_wts[b];
        } else {
            ggml_tensor * sc = ggml_sqrt(c, ggml_softplus(c, rl));
            ids = ggml_argsort_top_k(c, ggml_add(c, sc, LW(b, "ffn.gate.bias")), (int) NU);
            wts = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, sc, 1, sc->ne[0], BS), ids), NU, BS);
            if (Gm.norm_topk && NU > 1) wts = ggml_div(c, wts, ggml_scale_bias(c, ggml_sum_rows(c, wts), 1.0f, 1e-20f));
            wts = ggml_scale(c, wts, (float) Gm.weights_scale);
        }
        ggml_tensor * routed = nullptr;
        if (exl3) {
            routed = exl3->build_moe(c, b, fn, ids, wts);
        } else {
            ggml_tensor * x3 = ggml_reshape_3d(c, fn, D, 1, BS);
            ggml_tensor * ge = ggml_mul_mat_id(c, LW(b, "ffn.experts.w1.weight"), x3, ids);
            ggml_tensor * ue = ggml_mul_mat_id(c, LW(b, "ffn.experts.w3.weight"), x3, ids);
            ggml_tensor * sw = lim > 0 ? ggml_swiglu_clamp(c, ge, ue, lim) : ggml_swiglu_split(c, ge, ue);
            ggml_tensor * act = ggml_mul(c, sw, ggml_reshape_3d(c, wts, 1, NU, BS));
            ggml_tensor * de = ggml_mul_mat_id(c, LW(b, "ffn.experts.w2.weight"), act, ids);
            routed = ggml_view_2d(c, de, D, BS, de->nb[2], 0);
            for (int64_t u = 1; u < NU; ++u) routed = ggml_add(c, routed, ggml_view_2d(c, de, D, BS, de->nb[2], (size_t) u * de->nb[1]));
        }
        ggml_tensor * gt = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w1.weight"), fn);
        ggml_tensor * up = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w3.weight"), fn);
        ggml_tensor * se = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w2.weight"),
                                        lim > 0 ? ggml_swiglu_clamp(c, gt, up, lim) : ggml_swiglu_split(c, gt, up));
        x = ggml_dsv4_hc_post(c, ggml_add(c, routed, se), h, f_post, f_comb);
        pre = f_pre;
    }

    ggml_tensor * dh = rms_w(ggml_dsv4_hc_pre(c, x, pre), W("final_norm.weight"));
    ggml_tensor * dh0 = ggml_view_2d(c, dh, D, 1, dh->nb[1], 0);
    ggml_tensor * ep0 = ggml_view_2d(c, i_eprev, D, 1, i_eprev->nb[1], 0);
    ggml_tensor * cat0 = ggml_concat(c, rms_w(dh0, CW("hidden_norm.weight")), rms_w(ep0, CW("embed_norm.weight")), 0);
    ggml_tensor * bk0 = rms_w(ggml_mul_mat(c, CW("attention.kv_in.weight"), cat0), CW("attention.kv_norm.weight"));
    bk0 = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, bk0, DH, 1, 1), ggml_view_1d(c, i_bpos, 1, 0), false), DH, 1);

    ggml_tensor * K36 = ggml_pad(c, ctx36, 0, (int) (MC - NCTX), 0, 0);
    ggml_tensor * k4_36 = ggml_cast(c, ggml_reshape_4d(c, K36, DH, MC, 1, 1), GGML_TYPE_F16);
    ggml_tensor * m4_36 = ggml_cast(c, ggml_reshape_4d(c, i_cmask, MC, 1, 1, 1), GGML_TYPE_F16);

    ggml_tensor * bk_prev = bk0;
    ggml_tensor * e_prev = e0;
    ggml_tensor * out_ids = nullptr, * out_p = nullptr;
    ggml_tensor * prev_q_sampled = nullptr;
    static const int conf_mode = std::getenv("STRATA_DFLY2_CONF_MODE") ? std::atoi(std::getenv("STRATA_DFLY2_CONF_MODE")) : 0;

    for (int jj = 1; jj <= depth; ++jj) {
        ggml_tensor * dhj = ggml_view_2d(c, dh, D, 1, dh->nb[1], (size_t) jj * dh->nb[1]);
        ggml_tensor * pos = ggml_view_1d(c, i_bpos, 1, (size_t) jj * 4);
        ggml_tensor * cat = ggml_concat(c, rms_w(dhj, CW("hidden_norm.weight")), rms_w(e_prev, CW("embed_norm.weight")), 0);
        ggml_tensor * delta = ggml_mul_mat(c, CW("down_proj.weight"),
                                           ggml_swiglu_split(c, ggml_mul_mat(c, CW("gate_proj.weight"), cat),
                                                             ggml_mul_mat(c, CW("up_proj.weight"), cat)));
        ggml_tensor * q = rms_w(ggml_mul_mat(c, CW("attention.q_in.weight"), cat), CW("attention.q_norm.weight"));
        q = rope(ggml_reshape_3d(c, ggml_mul_mat(c, CW("attention.wq_b.weight"), q), DH, NH, 1), pos, false);
        ggml_tensor * bk = rms_w(ggml_mul_mat(c, CW("attention.kv_in.weight"), cat), CW("attention.kv_norm.weight"));
        bk = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, bk, DH, 1, 1), pos, false), DH, 1);

        ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, 1, 1), 0, 2, 1, 3);
        ggml_tensor * o = ggml_flash_attn_ext(c, q4, k4_36, k4_36, m4_36, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, CW("attention.attn_sink"));
        ggml_tensor * read = ggml_reshape_2d(c, o, DH, NH);

        ggml_tensor * keys = ggml_concat(c, bk_prev, bk, 1);
        const int64_t nk = keys->ne[1];
        ggml_tensor * lg = ggml_mul_mat(c, keys, ggml_reshape_2d(c, q, DH, NH));
        ggml_mul_mat_set_prec(lg, GGML_PREC_F32);
        lg = ggml_scale(c, lg, scale);
        ggml_tensor * rb = ggml_view_2d(c, s_rb[jj], nk, NH, s_rb[jj]->nb[1], 0);
        ggml_tensor * sk = ggml_view_2d(c, s_rb[jj], 1, NH, s_rb[jj]->nb[1], (size_t) BS * 4);
        ggml_tensor * wsm = ggml_soft_max(c, ggml_concat(c, ggml_add(c, lg, rb), sk, 0));
        wsm = ggml_view_2d(c, wsm, nk, NH, wsm->nb[1], 0);
        ggml_tensor * bread = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, keys)), ggml_cont(c, wsm));
        ggml_tensor * gate = ggml_tanh(c, ggml_add(c, ggml_reshape_2d(c, ggml_mul_mat(c, CW("attention.block_gate.weight"), cat), 1, NH), s_gb[jj]));
        read = ggml_add(c, read, ggml_mul(c, bread, gate));
        ggml_tensor * out = grouped(ggml_reshape_3d(c, read, DH, NH, 1), pos, CW("attention.wo_a.weight"), CW("attention.wo_b.weight"), 1);
        ggml_tensor * hj = ggml_add(c, dhj, ggml_add(c, delta, out));
        ggml_tensor * logits = ggml_mul_mat(c, W("output.weight"), hj);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);

        ggml_tensor * tok_j = nullptr;
        ggml_tensor * pj = nullptr;
        if (sampled) {
            ggml_tensor * ls = ggml_mul(c, logits, i_invt);
            ggml_tensor * qj = ggml_soft_max(c, ls);
            ggml_set_output(qj);
            gr.q.push_back(qj);
            ggml_build_forward_expand(gf, qj);
            ggml_tensor * gum_j = ggml_view_2d(c, i_gum, V, 1, i_gum->nb[1], (size_t) (jj - 1) * i_gum->nb[1]);
            tok_j = ggml_argmax(c, ggml_add(c, ls, gum_j));
            if (conf_mode >= 1) {
                pj = ggml_reshape_1d(c, ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, qj))), 1);
                if (conf_mode == 1 && prev_q_sampled) {
                    pj = ggml_sqrt(c, ggml_mul(c, pj, prev_q_sampled));
                }
            } else {
                ggml_tensor * top_j = ggml_argmax(c, ls);
                pj = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, qj, 1, V), top_j), 1);
            }
            if (jj < depth && conf_mode == 1) {
                prev_q_sampled = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, qj, 1, V), tok_j), 1);
            }
        } else {
            tok_j = ggml_argmax(c, logits);
            ggml_tensor * qj = ggml_soft_max(c, logits);
            pj = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, qj, 1, V), tok_j), 1);
        }

        out_ids = out_ids ? ggml_concat(c, out_ids, tok_j, 0) : tok_j;
        out_p = out_p ? ggml_concat(c, out_p, pj, 0) : pj;

        if (jj < depth) {
            bk_prev = keys;
#ifdef STRATA_ENABLE_CUDA
            ggml_tensor * args[1] = { tok_j };
            e_prev = ggml_custom_4d(c, GGML_TYPE_F32, D, 1, 1, 1, args, 1, &embd_cpu_stub, 1, &embd_cop);
#endif
        }
    }

    ggml_set_output(out_ids);
    ggml_set_output(out_p);
    ggml_build_forward_expand(gf, out_ids);
    ggml_build_forward_expand(gf, out_p);
    gr.id = out_ids;
    gr.p = out_p;
    gr.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    return gr;
}

Ds41DFly2::Impl::G & Ds41DFly2::Impl::build_seq_graph(int j, int mode, const Ds41DFly2Ctx & cx) {
    check_bound(cx);
    G & gr = seq_graphs[{ j, mode }];
    if (gr.gf) return gr;
    const bool sampled = mode == 2;
    ggml_init_params ip = { 8192 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8192, false), nullptr, true };
    ggml_context * c = gr.c = ggml_init(ip);
    ggml_cgraph * gf = gr.gf = ggml_new_graph_custom(c, 8192, false);
    const Ds41Geometry & Gm = g;
    const float eps = (float) Gm.rms_eps;
    auto rms_w = [&](ggml_tensor * x, ggml_tensor * wt) { return ggml_mul(c, ggml_rms_norm(c, x, eps), wt); };
    auto rope = [&](ggml_tensor * a, ggml_tensor * pos, bool back) {
        const float base = (float) Gm.compress_rope_base, fscale = (float) (1.0 / Gm.rope_factor);
        const float attn = 1.0f / (1.0f + 0.1f * std::log(1.0f / fscale));
        const int n_ctx = (int) Gm.orig_ctx, nd = (int) Gm.d_rope;
        ggml_tensor * r = back ? ggml_rope_ext_back(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, n_ctx, base, fscale, 1.0f, attn, (float) Gm.beta_fast, (float) Gm.beta_slow)
                               : ggml_rope_ext(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, n_ctx, base, fscale, 1.0f, attn, (float) Gm.beta_fast, (float) Gm.beta_slow);
        return ggml_rope_set_offset(r, (int) (a->ne[0] - nd));
    };
    auto hc_mixes = [&](ggml_tensor * x, ggml_tensor * fn, ggml_tensor * sc, ggml_tensor * bs,
                        ggml_tensor ** pre, ggml_tensor ** post, ggml_tensor ** comb) {
        const int64_t nt = x->ne[2];
        ggml_tensor * flat = ggml_rms_norm(c, ggml_reshape_2d(c, x, HC * D, nt), eps);
        ggml_tensor * mixes = ggml_mul_mat(c, fn, flat);
        ggml_mul_mat_set_prec(mixes, GGML_PREC_F32);
        ggml_tensor * m_pre = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], 0);
        ggml_tensor * m_post = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], (size_t) HC * mixes->nb[0]);
        *pre = ggml_add(c, ggml_mul(c, m_pre, ggml_view_1d(c, sc, 1, 0)), ggml_view_1d(c, bs, HC, 0));
        *pre = ggml_scale_bias(c, ggml_sigmoid(c, *pre), 1.0f, (float) Gm.hc_eps);
        *post = ggml_add(c, ggml_mul(c, m_post, ggml_view_1d(c, sc, 1, sizeof(float))), ggml_view_1d(c, bs, HC, (size_t) HC * sizeof(float)));
        *post = ggml_scale(c, ggml_sigmoid(c, *post), 2.0f);
        *comb = ggml_dsv4_hc_comb(c, mixes, sc, bs, (float) Gm.hc_eps, (int32_t) Gm.hc_iters);
    };
    auto ctx_keys = [&](int i) {
        ggml_tensor * kc = ggml_get_rows(c, cx.comp[i], i_cidx[i]);
        ggml_tensor * kw = ggml_get_rows(c, cx.raw[i], i_widx);
        if (kc->type != GGML_TYPE_F32) kc = ggml_cast(c, kc, GGML_TYPE_F32);
        if (kw->type != GGML_TYPE_F32) kw = ggml_cast(c, kw, GGML_TYPE_F32);
        return ggml_concat(c, kc, kw, 1);
    };
    auto grouped = [&](ggml_tensor * o, ggml_tensor * pos, ggml_tensor * wo_a_w, ggml_tensor * wo_b_w, int64_t n) {
        o = rope(o, pos, true);
        o = ggml_permute(c, ggml_reshape_3d(c, o, OGD, OG, n), 0, 2, 1, 3);
        ggml_tensor * wo_a = ggml_reshape_3d(c, wo_a_w, OGD, OL, OG);
        ggml_tensor * oa = ggml_permute(c, ggml_mul_mat(c, wo_a, o), 0, 2, 1, 3);
        return ggml_mul_mat(c, wo_b_w, ggml_cont_2d(c, oa, OL * OG, n));
    };
    const float scale = 1.0f / std::sqrt((float) DH);
    static const int seq_conf_mode = std::getenv("STRATA_DFLY2_CONF_MODE") ? std::atoi(std::getenv("STRATA_DFLY2_CONF_MODE")) : 0;
    auto correct = [&](int jj, ggml_tensor * dh, ggml_tensor * e, ggml_tensor * bk_prev, ggml_tensor * k4,
                       ggml_tensor * prev_q_in, ggml_tensor ** bk_out, ggml_tensor ** p_out) -> ggml_tensor * {
        ggml_tensor * pos = ggml_view_1d(c, i_bpos, 1, (size_t) jj * 4);
        ggml_tensor * cat = ggml_concat(c, rms_w(dh, CW("hidden_norm.weight")), rms_w(e, CW("embed_norm.weight")), 0);
        ggml_tensor * delta = ggml_mul_mat(c, CW("down_proj.weight"),
                                           ggml_swiglu_split(c, ggml_mul_mat(c, CW("gate_proj.weight"), cat),
                                                             ggml_mul_mat(c, CW("up_proj.weight"), cat)));
        ggml_tensor * q = rms_w(ggml_mul_mat(c, CW("attention.q_in.weight"), cat), CW("attention.q_norm.weight"));
        q = rope(ggml_reshape_3d(c, ggml_mul_mat(c, CW("attention.wq_b.weight"), q), DH, NH, 1), pos, false);
        ggml_tensor * bk = rms_w(ggml_mul_mat(c, CW("attention.kv_in.weight"), cat), CW("attention.kv_norm.weight"));
        bk = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, bk, DH, 1, 1), pos, false), DH, 1);
        *bk_out = bk;
        ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, 1, 1), 0, 2, 1, 3);
        ggml_tensor * m4 = ggml_cast(c, ggml_reshape_4d(c, i_cmask, MC, 1, 1, 1), GGML_TYPE_F16);
        ggml_tensor * o = ggml_flash_attn_ext(c, q4, k4, k4, m4, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, CW("attention.attn_sink"));
        ggml_tensor * read = ggml_reshape_2d(c, o, DH, NH);
        ggml_tensor * keys = bk_prev ? ggml_concat(c, bk_prev, bk, 1) : bk;
        const int64_t nk = keys->ne[1];
        ggml_tensor * lg = ggml_mul_mat(c, keys, ggml_reshape_2d(c, q, DH, NH));
        ggml_mul_mat_set_prec(lg, GGML_PREC_F32);
        lg = ggml_scale(c, lg, scale);
        ggml_tensor * rb = ggml_view_2d(c, s_rb[jj], nk, NH, s_rb[jj]->nb[1], 0);
        ggml_tensor * sk = ggml_view_2d(c, s_rb[jj], 1, NH, s_rb[jj]->nb[1], (size_t) BS * 4);
        ggml_tensor * wsm = ggml_soft_max(c, ggml_concat(c, ggml_add(c, lg, rb), sk, 0));
        wsm = ggml_view_2d(c, wsm, nk, NH, wsm->nb[1], 0);
        ggml_tensor * bread = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, keys)), ggml_cont(c, wsm));
        ggml_tensor * gate = ggml_tanh(c, ggml_add(c, ggml_reshape_2d(c, ggml_mul_mat(c, CW("attention.block_gate.weight"), cat), 1, NH), s_gb[jj]));
        read = ggml_add(c, read, ggml_mul(c, bread, gate));
        ggml_tensor * out = grouped(ggml_reshape_3d(c, read, DH, NH, 1), pos, CW("attention.wo_a.weight"), CW("attention.wo_b.weight"), 1);
        ggml_tensor * h = ggml_add(c, dh, ggml_add(c, delta, out));
        ggml_tensor * logits = ggml_mul_mat(c, W("output.weight"), h);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        if (sampled) {
            ggml_tensor * ls = ggml_mul(c, logits, i_invt);
            ggml_tensor * qj = ggml_soft_max(c, ls);
            ggml_set_output(qj);
            gr.q.push_back(qj);
            ggml_build_forward_expand(gf, qj);
            ggml_tensor * gum_j = ggml_view_2d(c, i_gum, V, 1, i_gum->nb[1], (size_t) (jj - 1) * i_gum->nb[1]);
            ggml_tensor * am = ggml_argmax(c, ggml_add(c, ls, gum_j));
            if (seq_conf_mode >= 1) {
                ggml_tensor * pj = ggml_reshape_1d(c, ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, qj))), 1);
                if (seq_conf_mode == 1 && prev_q_in) {
                    pj = ggml_sqrt(c, ggml_mul(c, pj, prev_q_in));
                }
                *p_out = pj;
            } else {
                ggml_tensor * top_j = ggml_argmax(c, ls);
                *p_out = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, qj, 1, V), top_j), 1);
            }
            if (jj < (int) BS - 1) {
                ggml_build_forward_expand(gf, ggml_cpy(c, am, s_last_id));
                if (seq_conf_mode == 1) {
                    ggml_tensor * qs = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, qj, 1, V), am), 1);
                    ggml_build_forward_expand(gf, ggml_cpy(c, qs, s_prev_q));
                }
            }
            return am;
        }
        ggml_tensor * am = ggml_argmax(c, logits);
        if (jj < (int) BS - 1) {
            ggml_build_forward_expand(gf, ggml_cpy(c, am, s_last_id));
        }
        *p_out = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, ggml_soft_max(c, logits), 1, V), am), 1);
        return am;
    };

    if (j >= 2) {
        ggml_tensor * dh = ggml_view_2d(c, s_dh, D, 1, s_dh->nb[1], (size_t) j * s_dh->nb[1]);
        ggml_tensor * e = nullptr;
#ifdef STRATA_ENABLE_CUDA
        if (is_gpu && gpu_embd_ok) {
            ggml_tensor * args[1] = { s_last_id };
            e = ggml_custom_4d(c, GGML_TYPE_F32, D, 1, 1, 1, args, 1, &embd_cpu_stub, 1, &embd_cop);
        } else
#endif
        {
            e = ggml_view_2d(c, i_eprev, D, 1, i_eprev->nb[1], i_eprev->nb[1]);
        }
        ggml_tensor * bkp = ggml_view_2d(c, s_bk, DH, j, s_bk->nb[1], 0);
        ggml_tensor * bk = nullptr;
        ggml_tensor * pp = nullptr;
        ggml_tensor * k4 = ggml_reshape_4d(c, s_k36, DH, MC, 1, 1);
        ggml_tensor * id = correct(j, dh, e, bkp, k4, s_prev_q, &bk, &pp);
        ggml_build_forward_expand(gf, ggml_cpy(c, bk, ggml_view_2d(c, s_bk, DH, 1, s_bk->nb[1], (size_t) j * s_bk->nb[1])));
        ggml_set_output(id);
        ggml_set_output(pp);
        ggml_build_forward_expand(gf, id);
        ggml_build_forward_expand(gf, pp);
        gr.id = id;
        gr.p = pp;
        gr.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        return gr;
    }

    ggml_tensor * bpos = i_bpos;
    ggml_tensor * e0 = ggml_view_2d(c, i_emb, D, 1, i_emb->nb[1], 0);
    ggml_tensor * hfin = rms_w(ggml_dsv4_hc_pre(c, i_xs, i_pre1), W("output_norm.weight"));
    ggml_tensor * fu = ggml_mul_mat(c, W("mtp_fusion.eh_proj.weight"),
                                    ggml_concat(c, rms_w(e0, W("mtp_fusion.enorm.weight")), rms_w(hfin, W("mtp_fusion.hnorm.weight")), 0));
    ggml_tensor * x0 = ggml_add(c, e0, ggml_mul(c, fu, W("mtp_fusion.gate")));
    ggml_tensor * xin = ggml_concat(c, x0, ggml_view_2d(c, i_emb, D, BS - 1, i_emb->nb[1], i_emb->nb[1]), 1);
    ggml_tensor * x = ggml_repeat(c, ggml_reshape_3d(c, xin, D, 1, BS), ggml_new_tensor_3d(c, GGML_TYPE_F32, D, HC, BS));
    ggml_tensor * pre = i_pre;
    const float lim = (float) Gm.swiglu_limit;
    ggml_tensor * ctx36 = nullptr;
    for (int b = 0; b < 3; ++b) {
        ggml_tensor * a_pre, * a_post, * a_comb;
        hc_mixes(x, LW(b, "hc_attn_fn"), LW(b, "hc_attn_scale"), LW(b, "hc_attn_base"), &a_pre, &a_post, &a_comb);
        ggml_tensor * xn = rms_w(ggml_dsv4_hc_pre(c, x, pre), LW(b, "attn_norm.weight"));
        ggml_tensor * qr = rms_w(ggml_mul_mat(c, LW(b, "attn.wq_a.weight"), xn), LW(b, "attn.q_norm.weight"));
        ggml_tensor * q = rope(ggml_reshape_3d(c, ggml_mul_mat(c, LW(b, "attn.wq_b.weight"), qr), DH, NH, BS), bpos, false);
        ggml_tensor * kvb = rms_w(ggml_mul_mat(c, LW(b, "attn.wkv.weight"), xn), LW(b, "attn.kv_norm.weight"));
        kvb = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, kvb, DH, 1, BS), bpos, false), DH, BS);
        ggml_tensor * ck = ctx_keys(b);
        if (b == 2) ctx36 = ck;
        ggml_tensor * K = ggml_pad(c, ggml_concat(c, ck, kvb, 1), 0, (int) (MP - NCTX - BS), 0, 0);
        ggml_tensor * k4 = ggml_cast(c, ggml_reshape_4d(c, K, DH, MP, 1, 1), GGML_TYPE_F16);
        ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, BS, 1), 0, 2, 1, 3);
        ggml_tensor * m4 = ggml_cast(c, ggml_reshape_4d(c, i_mask[b], MP, BS, 1, 1), GGML_TYPE_F16);
        ggml_tensor * o = ggml_flash_attn_ext(c, q4, k4, k4, m4, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, LW(b, "attn.attn_sink"));
        ggml_tensor * attn = grouped(ggml_reshape_3d(c, o, DH, NH, BS), bpos, LW(b, "attn.wo_a.weight"), LW(b, "attn.wo_b.weight"), BS);
        ggml_tensor * h = ggml_dsv4_hc_post(c, attn, x, a_post, a_comb);
        ggml_tensor * f_pre, * f_post, * f_comb;
        hc_mixes(h, LW(b, "hc_ffn_fn"), LW(b, "hc_ffn_scale"), LW(b, "hc_ffn_base"), &f_pre, &f_post, &f_comb);
        ggml_tensor * fn = rms_w(ggml_dsv4_hc_pre(c, h, a_pre), LW(b, "ffn_norm.weight"));
        ggml_tensor * rl = ggml_mul_mat(c, LW(b, "ffn.gate.weight"), fn);
        ggml_mul_mat_set_prec(rl, GGML_PREC_F32);
        ggml_tensor * ids = nullptr, * wts = nullptr;
        if (is_gpu) {
            ids = ggml_dsv41_route(c, rl, LW(b, "ffn.gate.bias"), ggml_view_1d(c, r_zero, rl->ne[0], 0), nullptr,
                                   r_wts[b], (int) NU, Gm.norm_topk && NU > 1, (float) Gm.weights_scale);
            wts = r_wts[b];
        } else {
            ggml_tensor * sc = ggml_sqrt(c, ggml_softplus(c, rl));
            ids = ggml_argsort_top_k(c, ggml_add(c, sc, LW(b, "ffn.gate.bias")), (int) NU);
            wts = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, sc, 1, sc->ne[0], BS), ids), NU, BS);
            if (Gm.norm_topk && NU > 1) wts = ggml_div(c, wts, ggml_scale_bias(c, ggml_sum_rows(c, wts), 1.0f, 1e-20f));
            wts = ggml_scale(c, wts, (float) Gm.weights_scale);
        }
        ggml_tensor * routed = nullptr;
        if (exl3) {
            routed = exl3->build_moe(c, b, fn, ids, wts);
        } else {
            ggml_tensor * x3 = ggml_reshape_3d(c, fn, D, 1, BS);
            ggml_tensor * ge = ggml_mul_mat_id(c, LW(b, "ffn.experts.w1.weight"), x3, ids);
            ggml_tensor * ue = ggml_mul_mat_id(c, LW(b, "ffn.experts.w3.weight"), x3, ids);
            ggml_tensor * sw = lim > 0 ? ggml_swiglu_clamp(c, ge, ue, lim) : ggml_swiglu_split(c, ge, ue);
            ggml_tensor * act = ggml_mul(c, sw, ggml_reshape_3d(c, wts, 1, NU, BS));
            ggml_tensor * de = ggml_mul_mat_id(c, LW(b, "ffn.experts.w2.weight"), act, ids);
            routed = ggml_view_2d(c, de, D, BS, de->nb[2], 0);
            for (int64_t u = 1; u < NU; ++u) routed = ggml_add(c, routed, ggml_view_2d(c, de, D, BS, de->nb[2], (size_t) u * de->nb[1]));
        }
        ggml_tensor * gt = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w1.weight"), fn);
        ggml_tensor * up = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w3.weight"), fn);
        ggml_tensor * se = ggml_mul_mat(c, LW(b, "ffn.shared_experts.w2.weight"),
                                        lim > 0 ? ggml_swiglu_clamp(c, gt, up, lim) : ggml_swiglu_split(c, gt, up));
        x = ggml_dsv4_hc_post(c, ggml_add(c, routed, se), h, f_post, f_comb);
        pre = f_pre;
    }
    ggml_tensor * dh = rms_w(ggml_dsv4_hc_pre(c, x, pre), W("final_norm.weight"));
    ggml_build_forward_expand(gf, ggml_cpy(c, dh, s_dh));
    ggml_tensor * dh0 = ggml_view_2d(c, dh, D, 1, dh->nb[1], 0);
    ggml_tensor * dh1 = ggml_view_2d(c, dh, D, 1, dh->nb[1], dh->nb[1]);
    ggml_tensor * ep0 = ggml_view_2d(c, i_eprev, D, 1, i_eprev->nb[1], 0);
    ggml_tensor * cat0 = ggml_concat(c, rms_w(dh0, CW("hidden_norm.weight")), rms_w(ep0, CW("embed_norm.weight")), 0);
    ggml_tensor * bk0 = rms_w(ggml_mul_mat(c, CW("attention.kv_in.weight"), cat0), CW("attention.kv_norm.weight"));
    bk0 = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, bk0, DH, 1, 1), ggml_view_1d(c, i_bpos, 1, 0), false), DH, 1);
    ggml_tensor * bk1 = nullptr;
    ggml_tensor * pp = nullptr;
    ggml_tensor * K36 = ggml_pad(c, ctx36, 0, (int) (MC - NCTX), 0, 0);
    ggml_tensor * k4_36 = ggml_cast(c, ggml_reshape_4d(c, K36, DH, MC, 1, 1), GGML_TYPE_F16);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, k4_36, DH, MC), s_k36));
    ggml_tensor * id = correct(1, dh1, e0, bk0, k4_36, nullptr, &bk1, &pp);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_concat(c, bk0, bk1, 1), ggml_view_2d(c, s_bk, DH, 2, s_bk->nb[1], 0)));
    ggml_set_output(id);
    ggml_set_output(pp);
    ggml_build_forward_expand(gf, id);
    ggml_build_forward_expand(gf, pp);
    gr.id = id;
    gr.p = pp;
    gr.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    return gr;
}

bool Ds41DFly2::draft(const Ds41DFly2Ctx & cx, int a, int anchor, int prev, int depth, int * ids, float * prob) {
    Impl & im = *p_;
    const bool have_dev_taps = cx.d_x && cx.d_pre && cx.d_sel[0] && cx.d_sel[1] && cx.d_sel[2] && cx.d_selm[0] && cx.d_selm[1] && cx.d_selm[2];
    for (int i = 0; i < 3; ++i) {
        if (!cx.raw[i] || !cx.comp[i] || (!have_dev_taps && (!cx.sel[i] || !cx.selm[i])) || cx.K[i] < 0 || cx.K[i] > TOP) {
            im.err = "DFly2: incomplete taps";
            return false;
        }
    }
    if (!have_dev_taps && (!cx.x || !cx.pre)) { im.err = "DFly2: no trunk state"; return false; }
    depth = std::max(1, std::min<int>(depth, (int) im.BS - 1));
#ifdef STRATA_ENABLE_CUDA
    if (im.cfg.cuda_device >= 0) cudaSetDevice(im.cfg.cuda_device);
#endif
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t D = im.D, BS = im.BS;
    im.last_q_n = 0;
    im.h_q_ready = false;

    static const float stop_p = std::getenv("STRATA_DFLY2_STOP") ? (float) std::atof(std::getenv("STRATA_DFLY2_STOP")) : -1.0f;
    const int mode = im.samp_t > 0.0f ? 2 : 1;

    if (im.is_gpu && im.gpu_embd_ok && stop_p <= 0.0f) {
#ifdef STRATA_ENABLE_CUDA
        cudaStream_t st = (cudaStream_t) ggml_backend_cuda_get_stream(im.be);
        if (im.samp_t > 0.0f) {
            const size_t n = (size_t) (im.V * (BS - 1));
            if (im.d_gpool && im.d_gpool_n >= n) {
                const size_t off = std::uniform_int_distribution<size_t>(0, im.d_gpool_n - n)(im.srng);
                cudaMemcpyAsync(im.i_gum->data, im.d_gpool + off, n * sizeof(float), cudaMemcpyDeviceToDevice, st);
            } else {
                const size_t off = std::uniform_int_distribution<size_t>(0, im.gpool.size() - n)(im.srng);
                ggml_backend_tensor_set_async(im.be, im.i_gum, im.gpool.data() + off, 0, n * 4);
            }
            if (im.last_sent_t != im.samp_t) {
                const float it = 1.0f / im.samp_t;
                ggml_backend_tensor_set_async(im.be, im.i_invt, &it, 0, 4);
                im.last_sent_t = im.samp_t;
            }
        }
        if (have_dev_taps) {
            ds41_dfly2_prep_cuda(
                im.embd_type, im.embd_ctx.dev_table, im.embd_ctx.row_bytes, (int) D,
                anchor, prev, a, (int) cx.raw[0]->ne[1],
                cx.d_x, cx.d_pre, (int) im.HC,
                cx.d_sel[0], cx.d_selm[0], cx.K[0],
                cx.d_sel[1], cx.d_selm[1], cx.K[1],
                cx.d_sel[2], cx.d_selm[2], cx.K[2],
                (int32_t *) im.i_tok2->data,
                (float *) im.i_emb->data, (float *) im.i_eprev->data,
                (float *) im.i_xs->data, (float *) im.i_pre1->data,
                (int32_t *) im.i_bpos->data, (int32_t *) im.i_widx->data,
                (int32_t *) im.i_cidx[0]->data, (int32_t *) im.i_cidx[1]->data, (int32_t *) im.i_cidx[2]->data,
                (float *) im.i_mask[0]->data, (float *) im.i_mask[1]->data, (float *) im.i_mask[2]->data,
                (float *) im.i_cmask->data,
                st);
        } else
#endif
        {
            ds41_embd_row(im.embd, im.embd_type, D, anchor, im.h_emb);
            ds41_embd_row(im.embd, im.embd_type, D, prev, im.h_eprev);
            std::memcpy(im.h_xs, cx.x, (size_t) (im.HC * D) * 4);
            std::memcpy(im.h_pre1, cx.pre, (size_t) im.HC * 4);
            for (int64_t t = 0; t < BS; ++t) im.h_bpos[t] = a + (int) t;
            const int64_t RAW = cx.raw[0]->ne[1];
            float wm[WIN];
            for (int64_t s = 0; s < WIN; ++s) {
                const int64_t p = a - WIN + s;
                im.h_widx[s] = p >= 0 ? (int32_t) (p % RAW) : 0;
                wm[s] = p >= 0 ? 0.0f : NEG_INF;
            }
            float cm[TOP];
            for (int i = 0; i < 3; ++i) {
                int32_t * ci = im.h_cidx + (size_t) (i * TOP);
                for (int64_t s = 0; s < TOP; ++s) {
                    const bool ok = s < cx.K[i] && cx.selm[i][s] == 0.0f && cx.sel[i][s] >= 0;
                    ci[s] = ok ? cx.sel[i][s] : 0;
                    cm[s] = ok ? 0.0f : NEG_INF;
                }
                float * m0 = im.h_mask + (size_t) (i * MP * BS);
                std::copy(cm, cm + TOP, m0);
                std::copy(wm, wm + WIN, m0 + TOP);
                for (int64_t k = NCTX; k < MP; ++k) m0[k] = k < NCTX + BS ? 0.0f : NEG_INF;
                for (int64_t t = 1; t < BS; ++t) std::memcpy(m0 + (size_t) (t * MP), m0, (size_t) MP * 4);
                if (i == 2) {
                    std::fill(im.h_cmask, im.h_cmask + MC, NEG_INF);
                    std::copy(cm, cm + TOP, im.h_cmask);
                    std::copy(wm, wm + WIN, im.h_cmask + TOP);
                }
            }
            ggml_backend_tensor_set_async(im.be, im.i_emb, im.h_emb, 0, (size_t) D * 4);
            ggml_backend_tensor_set_async(im.be, im.i_eprev, im.h_eprev, 0, (size_t) D * 4);
            ggml_backend_tensor_set_async(im.be, im.i_xs, im.h_xs, 0, (size_t) (im.HC * D) * 4);
            ggml_backend_tensor_set_async(im.be, im.i_pre1, im.h_pre1, 0, (size_t) im.HC * 4);
            ggml_backend_tensor_set_async(im.be, im.i_bpos, im.h_bpos, 0, (size_t) BS * 4);
            ggml_backend_tensor_set_async(im.be, im.i_widx, im.h_widx, 0, (size_t) WIN * 4);
            for (int i = 0; i < 3; ++i) {
                ggml_backend_tensor_set_async(im.be, im.i_cidx[i], im.h_cidx + (size_t) (i * TOP), 0, (size_t) TOP * 4);
                ggml_backend_tensor_set_async(im.be, im.i_mask[i], im.h_mask + (size_t) (i * MP * BS), 0, (size_t) (MP * BS) * 4);
            }
            ggml_backend_tensor_set_async(im.be, im.i_cmask, im.h_cmask, 0, (size_t) MC * 4);
        }

        static const float dsp_conf_s = std::getenv("STRATA_DSPARK_CONF") ? (float) std::atof(std::getenv("STRATA_DSPARK_CONF")) : -1.0f;
        static const float dsp_cum_s = std::getenv("STRATA_DSPARK_CUM") ? (float) std::atof(std::getenv("STRATA_DSPARK_CUM")) : -1.0f;
        static const float df_conf_s = std::getenv("STRATA_DFLY2_CONF") ? (float) std::atof(std::getenv("STRATA_DFLY2_CONF")) : -2.0f;
        static const float df_cum_s = std::getenv("STRATA_DFLY2_CUM") ? (float) std::atof(std::getenv("STRATA_DFLY2_CUM")) : -2.0f;
        static const bool allow_early = !(std::getenv("STRATA_DFLY2_EARLY_STOP") && std::atoi(std::getenv("STRATA_DFLY2_EARLY_STOP")) == 0);
        const float eff_conf = df_conf_s >= -1.0f ? df_conf_s : (im.samp_t > 0.0f ? 0.26f : dsp_conf_s);
        const float eff_cum = df_cum_s >= -1.0f ? df_cum_s : (im.samp_t > 0.0f ? 0.09f : dsp_cum_s);
        if (allow_early && depth > 1 && (eff_conf > 0.0f || eff_cum > 0.0f)) {
            auto run_gpu_seq = [&](int sj) -> Impl::G * {
                Impl::G & gq = im.build_seq_graph(sj, mode, cx);
                if (!gq.alloced) {
                    if (!ggml_gallocr_reserve(gq.ga, gq.gf) || !ggml_gallocr_alloc_graph(gq.ga, gq.gf)) {
                        im.err = "DFly2 seq graph allocation failed";
                        return nullptr;
                    }
                    gq.gf->uid = ggml_graph_next_uid();
                    gq.alloced = true;
                }
                if (ggml_backend_graph_compute_async(im.be, gq.gf) != GGML_STATUS_SUCCESS) {
                    im.err = "DFly2 seq graph compute failed";
                    return nullptr;
                }
                return &gq;
            };
            Impl::G * g0 = run_gpu_seq(0);
            if (!g0) return false;
            ggml_backend_tensor_get_async(im.be, g0->id, &im.h_ids[0], 0, 4);
            ggml_backend_tensor_get_async(im.be, g0->p, &im.h_p[0], 0, 4);
            ggml_backend_synchronize(im.be);
            int ran = 1;
            float cum = im.h_p[0];
            bool keep = (eff_conf <= 0.0f || im.h_p[0] >= eff_conf) && (eff_cum <= 0.0f || cum >= eff_cum);
            if (keep && mode == 2 && !g0->q.empty()) {
                im.last_q[0] = g0->q[0];
                ggml_backend_tensor_get_async(im.be, g0->q[0], im.h_q, 0, (size_t) im.V * 4);
                im.last_q_n = 1;
                im.h_q_ready = true;
            }
            for (int j = 2; keep && j <= depth; ++j) {
                Impl::G * gj = run_gpu_seq(j);
                if (!gj) return false;
                ggml_backend_tensor_get_async(im.be, gj->id, &im.h_ids[j - 1], 0, 4);
                ggml_backend_tensor_get_async(im.be, gj->p, &im.h_p[j - 1], 0, 4);
                ggml_backend_synchronize(im.be);
                ran = j;
                cum *= im.h_p[j - 1];
                keep = (eff_conf <= 0.0f || im.h_p[j - 1] >= eff_conf) && (eff_cum <= 0.0f || cum >= eff_cum);
                if (keep && mode == 2 && !gj->q.empty()) {
                    im.last_q[j - 1] = gj->q[0];
                    ggml_backend_tensor_get_async(im.be, gj->q[0], im.h_q + (size_t) (j - 1) * (size_t) im.V, 0, (size_t) im.V * 4);
                    im.last_q_n = j;
                    im.h_q_ready = true;
                }
            }
            if (im.h_q_ready) ggml_backend_synchronize(im.be);
            std::memcpy(ids, im.h_ids, (size_t) ran * 4);
            if (prob) std::memcpy(prob, im.h_p, (size_t) ran * 4);
            for (int j = ran + 1; j < (int) BS; ++j) {
                ids[j - 1] = -1;
                if (prob) prob[j - 1] = 0.0f;
            }
            im.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            im.main_ms = im.ms;
            return true;
        }

        Impl::G & gr = im.build_fused_graph(depth, mode, cx);
        if (!gr.alloced) {
            if (!ggml_gallocr_reserve(gr.ga, gr.gf) || !ggml_gallocr_alloc_graph(gr.ga, gr.gf)) {
                im.err = "DFly2 fused graph allocation failed";
                return false;
            }
            gr.gf->uid = ggml_graph_next_uid();
            gr.alloced = true;
        }
        if (ggml_backend_graph_compute_async(im.be, gr.gf) != GGML_STATUS_SUCCESS) {
            im.err = "DFly2 fused graph compute failed";
            return false;
        }
        ggml_backend_tensor_get_async(im.be, gr.id, im.h_ids, 0, (size_t) depth * 4);
        ggml_backend_tensor_get_async(im.be, gr.p, im.h_p, 0, (size_t) depth * 4);
        if (mode == 2) {
            im.last_q_n = std::min<int>((int) gr.q.size(), 5);
            for (int i = 0; i < im.last_q_n; ++i) {
                im.last_q[i] = gr.q[(size_t) i];
                ggml_backend_tensor_get_async(im.be, gr.q[(size_t) i], im.h_q + (size_t) i * (size_t) im.V, 0, (size_t) im.V * 4);
            }
            im.h_q_ready = true;
        }
        ggml_backend_synchronize(im.be);

        std::memcpy(ids, im.h_ids, (size_t) depth * 4);
        if (prob) std::memcpy(prob, im.h_p, (size_t) depth * 4);
        for (int j = depth + 1; j < (int) BS; ++j) {
            ids[j - 1] = -1;
            if (prob) prob[j - 1] = 0.0f;
        }
        im.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        im.main_ms = im.ms;
        return true;
    }

    ds41_embd_row(im.embd, im.embd_type, D, anchor, im.h_emb);
    ds41_embd_row(im.embd, im.embd_type, D, prev, im.h_eprev);
    std::memcpy(im.h_xs, cx.x, (size_t) (im.HC * D) * 4);
    std::memcpy(im.h_pre1, cx.pre, (size_t) im.HC * 4);
    for (int64_t t = 0; t < BS; ++t) im.h_bpos[t] = a + (int) t;

    const int64_t RAW = cx.raw[0]->ne[1];
    float wm[WIN];
    for (int64_t s = 0; s < WIN; ++s) {
        const int64_t p = a - WIN + s;
        im.h_widx[s] = p >= 0 ? (int32_t) (p % RAW) : 0;
        wm[s] = p >= 0 ? 0.0f : NEG_INF;
    }

    float cm[TOP];
    for (int i = 0; i < 3; ++i) {
        int32_t * ci = im.h_cidx + (size_t) (i * TOP);
        for (int64_t s = 0; s < TOP; ++s) {
            const bool ok = s < cx.K[i] && cx.selm[i][s] == 0.0f && cx.sel[i][s] >= 0;
            ci[s] = ok ? cx.sel[i][s] : 0;
            cm[s] = ok ? 0.0f : NEG_INF;
        }
        float * m0 = im.h_mask + (size_t) (i * MP * BS);
        std::copy(cm, cm + TOP, m0);
        std::copy(wm, wm + WIN, m0 + TOP);
        for (int64_t k = NCTX; k < MP; ++k) m0[k] = k < NCTX + BS ? 0.0f : NEG_INF;
        for (int64_t t = 1; t < BS; ++t) std::memcpy(m0 + (size_t) (t * MP), m0, (size_t) MP * 4);
        if (i == 2) {
            std::fill(im.h_cmask, im.h_cmask + MC, NEG_INF);
            std::copy(cm, cm + TOP, im.h_cmask);
            std::copy(wm, wm + WIN, im.h_cmask + TOP);
        }
    }

    if (im.samp_t > 0.0f) {
        const size_t n = (size_t) (im.V * (BS - 1));
        const size_t off = std::uniform_int_distribution<size_t>(0, im.gpool.size() - n)(im.srng);
        ggml_backend_tensor_set(im.i_gum, im.gpool.data() + off, 0, n * 4);
        const float it = 1.0f / im.samp_t;
        ggml_backend_tensor_set(im.i_invt, &it, 0, 4);
    }

    ggml_backend_tensor_set(im.i_emb, im.h_emb, 0, (size_t) D * 4);
    ggml_backend_tensor_set(im.i_eprev, im.h_eprev, 0, (size_t) D * 4);
    ggml_backend_tensor_set(im.i_xs, im.h_xs, 0, (size_t) (im.HC * D) * 4);
    ggml_backend_tensor_set(im.i_pre1, im.h_pre1, 0, (size_t) im.HC * 4);
    ggml_backend_tensor_set(im.i_bpos, im.h_bpos, 0, (size_t) BS * 4);
    ggml_backend_tensor_set(im.i_widx, im.h_widx, 0, (size_t) WIN * 4);
    for (int i = 0; i < 3; ++i) {
        ggml_backend_tensor_set(im.i_cidx[i], im.h_cidx + (size_t) (i * TOP), 0, (size_t) TOP * 4);
        ggml_backend_tensor_set(im.i_mask[i], im.h_mask + (size_t) (i * MP * BS), 0, (size_t) (MP * BS) * 4);
    }
    ggml_backend_tensor_set(im.i_cmask, im.h_cmask, 0, (size_t) MC * 4);

    auto run_seq = [&](int j) -> Impl::G * {
        Impl::G & gr = im.build_seq_graph(j, mode, cx);
        if (!gr.alloced) {
            if (!ggml_gallocr_reserve(gr.ga, gr.gf) || !ggml_gallocr_alloc_graph(gr.ga, gr.gf)) {
                im.err = "DFly2 graph allocation failed";
                return nullptr;
            }
            gr.gf->uid = ggml_graph_next_uid();
            gr.alloced = true;
        }
        if (ggml_backend_graph_compute(im.be, gr.gf) != GGML_STATUS_SUCCESS) {
            im.err = "DFly2 graph compute failed";
            return nullptr;
        }
        return &gr;
    };

    Impl::G * g0 = run_seq(0);
    if (!g0) return false;
    int32_t tok = 0;
    float pr = 0;
    ggml_backend_tensor_get(g0->id, &tok, 0, 4);
    ggml_backend_tensor_get(g0->p, &pr, 0, 4);
    ids[0] = tok;
    if (prob) prob[0] = pr;
    if (mode == 2 && !g0->q.empty()) {
        im.last_q[0] = g0->q[0];
        im.last_q_n = 1;
    }
    float cum = pr;
    im.main_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int j = 2; j <= depth; ++j) {
        if (stop_p > 0 && cum < stop_p) { depth = j - 1; break; }
        ds41_embd_row(im.embd, im.embd_type, D, ids[j - 2], im.h_eprev);
        ggml_backend_tensor_set(im.i_eprev, im.h_eprev, (size_t) D * 4, (size_t) D * 4);
        Impl::G * gj = run_seq(j);
        if (!gj) return false;
        ggml_backend_tensor_get(gj->id, &tok, 0, 4);
        ggml_backend_tensor_get(gj->p, &pr, 0, 4);
        ids[j - 1] = tok;
        if (prob) prob[j - 1] = pr;
        if (mode == 2 && !gj->q.empty()) {
            im.last_q[j - 1] = gj->q[0];
            im.last_q_n = j;
        }
        cum *= pr;
    }
    for (int j = depth + 1; j < (int) BS; ++j) { ids[j - 1] = -1; if (prob) prob[j - 1] = 0.0f; }
    im.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
