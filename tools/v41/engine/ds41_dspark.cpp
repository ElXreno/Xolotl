// tools/v41/engine/ds41_dspark.cpp - see ds41_dspark.hpp.  Line references are to DeepSeek's inference/model.py
// (DSparkBlock / DSparkAttention / forward_embed / forward_head ~1021-1160, Block ~907-995, MoE / Gate ~792-905).
#include "ds41_embd.hpp"
#include "ds41_dspark.hpp"
#include "ds41_dspark_exl3.hpp"
#include "ds41_dspark_gguf.hpp"

#include "ds41_geometry.hpp"
#include "ds41_ops.hpp"

#include "ggml-alloc.h"
#include "ggml-impl.h"

#ifdef STRATA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <thread>

using namespace strata;
using namespace strata::v41;

namespace {
constexpr float NEG_INF = -INFINITY;
constexpr int64_t WIN = 128;           // config window_size (DSpark attention reach)
constexpr int64_t MP = 256;            // keys per query after padding (ggml-cuda flash-attn d 512 wants % 256)
}

struct Ds41DSpark::Impl {
    Ds41DSparkConfig cfg;
    std::string err;
    std::unique_ptr<GgufModel> side, main;
    std::unique_ptr<Ds41DSparkExl3> exl3;
    Ds41Geometry g;
    ggml_backend_t be = nullptr;
    int64_t D = 0, HC = 0, DH = 0, NH = 0, OG = 0, OL = 0, OGD = 0, NE = 0, NU = 0, NFF = 0, V = 0, BS = 0, OUT_BS = 0, KM = 0, K_FIX = 0;
    bool is_gpu = false;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, ggml_tensor *> w;
    const uint8_t * embd = nullptr;
    int embd_type = GGML_TYPE_F16;
    size_t wbytes = 0;
    ggml_context * sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<ggml_tensor *> ring;
    ggml_tensor * i_main = nullptr, * i_mpos = nullptr, * i_mslot = nullptr, * i_emb = nullptr, * i_bpos = nullptr;
    ggml_tensor * i_mask = nullptr, * i_bonus = nullptr, * i_pre = nullptr, * r_zero = nullptr;
    ggml_tensor * i_gum = nullptr, * i_invt = nullptr;
    float samp_t = 0.0f;
    std::mt19937_64 srng;
    std::vector<float> gpool;
    std::vector<ggml_tensor *> r_wts;
    std::vector<int> filled;
    ggml_gallocr_t ga_draft = nullptr, ga_feed = nullptr;
    int draft_alloced_mode = 0;
    struct G { ggml_context * c = nullptr; ggml_cgraph * gf = nullptr; ggml_tensor * out_ids = nullptr, * out_conf = nullptr; std::vector<ggml_tensor *> rids, q; };
    G * last_draft = nullptr;
    std::vector<std::vector<int64_t>> counts;
    std::vector<std::vector<int32_t>> keep;
    std::map<std::pair<int, int>, G> graphs;
    std::pair<int, int> last_feed_key { -1, 0 };
    uint8_t * hbuf = nullptr;
    bool hpinned = false;
    float * h_main = nullptr, * h_emb = nullptr, * h_mask = nullptr, * h_conf = nullptr;
    int32_t * h_mpos = nullptr, * h_mslot = nullptr, * h_bpos = nullptr, * h_bonus = nullptr, * h_ids = nullptr;
    double ms = 0;

    std::thread stash_th;
    ~Impl() {
        if (stash_th.joinable()) stash_th.join();
        if (const char * cf = std::getenv("STRATA_DSPARK_COUNT"); cf && !counts.empty()) {
            if (FILE * f = std::fopen(cf, "w")) {
                for (auto & r : counts) { for (size_t i = 0; i < r.size(); ++i) std::fprintf(f, "%s%lld", i ? " " : "", (long long) r[i]); std::fputc('\n', f); }
                std::fclose(f);
            }
        }
        for (auto & kv : graphs) ggml_free(kv.second.c);
        if (ga_draft) ggml_gallocr_free(ga_draft);
        if (ga_feed) ggml_gallocr_free(ga_feed);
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
        if (it == w.end()) { std::fprintf(stderr, "[ds41_dspark] missing weight %s\n", n.c_str()); std::abort(); }
        return it->second;
    }
    ggml_tensor * BW(int b, const std::string & n) const { return W("mtp." + std::to_string(b) + "." + n); }
    bool load(std::string & e);
    G & graph(int k, int mode);
};

Ds41DSpark::Ds41DSpark() : p_(new Impl) {}
void Ds41DSpark::set_sampling(float temp, uint64_t seed) {
    Impl & im = *p_;
    im.samp_t = temp > 0.0f ? temp : 0.0f;
    if (im.samp_t <= 0.0f) return;
    im.srng.seed(seed ^ 0x9e3779b97f4a7c15ull);
    if (im.gpool.empty()) {   // 16M Gumbel(0, 1) values, made once (~0.3 s); windows at random offsets per draft step
        im.gpool.resize((size_t) 16 << 20);
        std::mt19937_64 g(0x5eed5eedull ^ seed);
        std::uniform_real_distribution<double> u(std::nextafter(0.0, 1.0), 1.0);
        for (float & x : im.gpool) x = (float) -std::log(-std::log(u(g)));
    }
}
bool Ds41DSpark::draft_q(int i, std::vector<float> & q) const {
    const Impl & im = *p_;
    if (!im.last_draft || i < 0 || i >= (int) im.last_draft->q.size()) return false;
    q.resize((size_t) im.V);
    ggml_backend_tensor_get(im.last_draft->q[(size_t) i], q.data(), 0, q.size() * 4);
    return true;
}
int64_t Ds41DSpark::vocab() const { return p_->V; }
Ds41DSpark::~Ds41DSpark() = default;
int64_t Ds41DSpark::main_dim() const { return 3 * p_->D; }
double Ds41DSpark::last_ms() const { return p_->ms; }
size_t Ds41DSpark::weight_bytes() const { return p_->wbytes; }
const std::string & Ds41DSpark::last_error() const { return p_->err; }

bool Ds41DSpark::Impl::load(std::string & e) {
    // Legacy mtp.* sidecars keep their existing path. A modern DFlash DSpark sidecar is validated before any
    // backend allocation, then its source names are bound to the same graph weights without repacking the file.
    struct Source {
        const GgufModel * first;
        const TensorInfo * second;
        std::string name;
        bool force_f32 = false;
    };
    std::vector<Source> src;
    if (ds41_is_dflash_dspark(side->meta())) {
        std::vector<TensorInfo> tensors;
        for (size_t sh = 0; sh < side->size(); ++sh)
            for (const auto & ti : side->shard(sh).tensors()) tensors.push_back(ti);
        std::vector<Ds41DSparkGgufBinding> bindings;
        e = ds41_dflash_dspark_bindings(side->meta().metadata(), tensors, g, cfg.block, cfg.n_used, cfg.noise_id, bindings);
        if (!e.empty()) return false;
        for (const auto & binding : bindings) {
            size_t sh = 0;
            const TensorInfo * ti = side->find(binding.source, &sh);
            if (!ti || !side->in_bounds(*ti, sh)) { e = "DSpark GGUF: tensor out of bounds: " + binding.source; return false; }
            src.push_back({side.get(), ti, binding.destination, binding.force_f32});
        }
    } else {
        for (size_t sh = 0; sh < side->size(); ++sh)
            for (const auto & ti : side->shard(sh).tensors())
                if (ti.name.rfind("mtp.", 0) == 0) src.push_back({side.get(), &ti, ti.name, false});
    }
    size_t si = 0;
    const TensorInfo * out = main->find("output.weight", &si);
    const TensorInfo * te = main->find("token_embd.weight");
    if (!out || !te) { e = "the trunk GGUF lacks output.weight / token_embd.weight"; return false; }
    if (!strata::v41::ds41_embd_type_ok((int) te->type)) { e = "token_embd type has no row reader"; return false; }
    embd_type = (int) te->type;
    if (!cfg.shared_head) src.push_back({main.get(), out, out->name, false});
    // STRATA_DSPARK_EXP_TYPE=<ggml type name> (q4_K, q3_K, q2_K, iq4_xs, ...): the routed experts
    // (mtp.*.ffn.experts.w1/w2/w3, MXFP4 in the sidecar) are requantized ON LOAD (dequantize -> quantize, CPU threads).
    // A drafter's precision only moves acceptance - every draft is verified by the trunk.
    ggml_type xt = GGML_TYPE_COUNT;
    if (const char * x = std::getenv("STRATA_DSPARK_EXP_TYPE")) {
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && std::strcmp(nm, x) == 0) xt = (ggml_type) i;
        }
        if (xt == GGML_TYPE_COUNT) { e = std::string("STRATA_DSPARK_EXP_TYPE: unknown type ") + x; return false; }
        if (ggml_quantize_requires_imatrix(xt)) { e = std::string("STRATA_DSPARK_EXP_TYPE ") + x + " needs an imatrix"; return false; }
        ggml_quantize_init(xt);
    }
    ggml_type dt = GGML_TYPE_COUNT;
    if (const char * x = std::getenv("STRATA_DSPARK_DENSE_TYPE"); x && x[0] != '\0') {
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && std::strcmp(nm, x) == 0) dt = (ggml_type) i;
        }
        if (dt == GGML_TYPE_COUNT) { e = std::string("STRATA_DSPARK_DENSE_TYPE: unknown type ") + x; return false; }
        if (ggml_quantize_requires_imatrix(dt)) { e = std::string("STRATA_DSPARK_DENSE_TYPE ") + x + " needs an imatrix"; return false; }
        ggml_quantize_init(dt);
    }
    auto is_exp = [](const std::string & n) { return n.find(".ffn.experts.") != std::string::npos; };
    auto is_gate_wb = [](const std::string & n) {
        auto ends = [&](const char * x) { const size_t l = std::strlen(x); return n.size() > l && n.compare(n.size() - l, l, x) == 0; };
        return ends(".ffn.gate.weight") || ends(".ffn.gate.bias");
    };
    const std::string exl3_path = !cfg.exl3_pack.empty() ? cfg.exl3_pack
        : (std::getenv("STRATA_EXL3_DSPARK") ? std::string(std::getenv("STRATA_EXL3_DSPARK")) : std::string());
    if (!exl3_path.empty()) {
        if (!is_gpu) { e = "STRATA_EXL3_DSPARK requires a CUDA backend"; return false; }
        exl3 = std::make_unique<Ds41DSparkExl3>();
        if (!exl3->load(exl3_path, cfg.cuda_device, (int) BS, (int) NU, (float) g.swiglu_limit, e)) return false;
        std::vector<Source> filtered;
        filtered.reserve(src.size());
        for (auto & s : src) {
            if (!is_exp(s.name) && !is_gate_wb(s.name)) filtered.push_back(std::move(s));
        }
        src = std::move(filtered);
    }
    // keep: per block, the K most-used experts (ascending index order)
    auto blk_of = [](const std::string & n) { return n.rfind("mtp.", 0) == 0 ? std::atoi(n.c_str() + 4) : -1; };
    auto sliced = [&](const std::string & n) -> int {   // 0 = no, 1 = experts (ne[2]), 2 = gate weight (ne[1]), 3 = gate bias (ne[0])
        if (keep.empty() || blk_of(n) < 0) return 0;
        if (is_exp(n)) return 1;
        auto ends = [&](const char * x) { const size_t l = std::strlen(x); return n.size() > l && n.compare(n.size() - l, l, x) == 0; };
        if (ends(".ffn.gate.weight")) return 2;
        if (ends(".ffn.gate.bias")) return 3;
        return 0;
    };
    if (const char * kp = std::getenv("STRATA_DSPARK_KEEP"); kp && !exl3) {
        std::string a(kp);
        const size_t c = a.rfind(':');
        if (c == std::string::npos) { e = "STRATA_DSPARK_KEEP=<counts file>:<K>"; return false; }
        std::vector<int> Ks;   // one K for every block, or a comma list per block (block 0's picks spread more widely)
        for (const char * q = a.c_str() + c + 1; *q;) { Ks.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        FILE * f = std::fopen(a.substr(0, c).c_str(), "r");
        if (!f) { e = "STRATA_DSPARK_KEEP: cannot open " + a.substr(0, c); return false; }
        char line[65536];
        while (std::fgets(line, sizeof line, f)) {
            std::vector<std::pair<long long, int32_t>> v;
            char * q = line;
            for (int32_t i = 0;; ++i) { char * end; const long long x = std::strtoll(q, &end, 10); if (end == q) break; v.push_back({ x, i }); q = end; }
            if (v.empty()) continue;
            const int K = Ks.empty() ? 0 : Ks[std::min(keep.size(), Ks.size() - 1)];
            if (K < (int) cfg.n_used || K > (int) v.size()) { std::fclose(f); e = "STRATA_DSPARK_KEEP: K out of range"; return false; }
            std::stable_sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.first > y.first; });
            std::vector<int32_t> k;
            for (int i = 0; i < K; ++i) k.push_back(v[(size_t) i].second);
            std::sort(k.begin(), k.end());
            keep.push_back(k);
        }
        std::fclose(f);
        if (keep.size() != 3) { e = "STRATA_DSPARK_KEEP: expected 3 lines of counts"; return false; }
    }
    ggml_init_params ip = { (src.size() + 16) * ggml_tensor_overhead(), nullptr, true };
    wctx = ggml_init(ip);
    for (auto & s : src) {
        int64_t ne[GGML_MAX_DIMS] = { 1, 1, 1, 1 };
        for (size_t d = 0; d < s.second->shape.size() && d < GGML_MAX_DIMS; ++d) ne[d] = (int64_t) s.second->shape[d];
        if (const int sl = sliced(s.name)) ne[sl == 1 ? 2 : sl == 2 ? 1 : 0] = (int64_t) keep[(size_t) blk_of(s.name)].size();
        const bool dense_rq = dt != GGML_TYPE_COUNT && !s.force_f32 && !is_exp(s.name) && s.name != "output.weight" &&
                              (ggml_type) s.second->type == GGML_TYPE_Q8_0 && s.second->shape.size() >= 2 &&
                              ne[0] % ggml_blck_size(dt) == 0;
        const ggml_type ty = s.force_f32 ? GGML_TYPE_F32 :
                             (xt != GGML_TYPE_COUNT && is_exp(s.name)) ? xt :
                             dense_rq ? dt : (ggml_type) s.second->type;
        if (ty != (ggml_type) s.second->type && ne[0] % ggml_blck_size(ty)) { e = s.second->name + ": row not a multiple of the block"; return false; }
        ggml_tensor * t = ggml_new_tensor(wctx, ty, (int) s.second->shape.size(), ne);
        ggml_set_name(t, s.name.c_str());
        w[s.name] = t;
    }
    if (exl3) {
        for (int b = 0; b < 3; ++b) {
            const std::string wn = "mtp." + std::to_string(b) + ".ffn.gate.weight";
            const std::string bn = "mtp." + std::to_string(b) + ".ffn.gate.bias";
            ggml_tensor * tw = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, D, exl3->n_experts());
            ggml_set_name(tw, wn.c_str());
            w[wn] = tw;
            ggml_tensor * tb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, exl3->n_experts());
            ggml_set_name(tb, bn.c_str());
            w[bn] = tb;
        }
    }
    wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_get_default_buffer_type(be));
    if (!wbuf) { e = "cannot allocate the DSpark weights on the backend"; return false; }
    // STRATA_DSPARK_STASH=1 (llm-server): STRATA_SERVE_DSPARK_EVICT frees the drafter for every long prompt and the
    // next open_cache() loads it again - re-reading the 5.7 GB sidecar and converting (3.9 s with the prefault, 8.4 s
    // without).  The loaded buffer is kept in host memory (~2.9 GB) once; a re-created drafter with the same sources
    // and settings copies it back.  Same bytes as a load.
    struct Stash { std::string key; std::vector<uint8_t> bytes; };
    static Stash stash;
    const bool use_stash = std::getenv("STRATA_DSPARK_STASH") && std::getenv("STRATA_DSPARK_STASH")[0] == '1';
    const uint8_t * wbase = (const uint8_t *) ggml_backend_buffer_get_base(wbuf);
    const size_t wsize = ggml_backend_buffer_get_size(wbuf);
    std::string skey;
    if (use_stash) {
        skey = side->shard(0).path() + "|" + main->shard(0).path() + "|" + exl3_path + "|" + std::to_string(wsize);
        for (const char * k : { "STRATA_DSPARK_KEEP", "STRATA_DSPARK_EXP_TYPE", "STRATA_DSPARK_DENSE_TYPE", "STRATA_DSPARK_OWN_HEAD" })
            skey += std::string("|") + (std::getenv(k) ? std::getenv(k) : "");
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
    // STRATA_DSPARK_PREFAULT=1 (llm-server): the loop below reads every source through the mmap, one page fault at a
    // time.  With the sidecar out of the page cache (a 72 GiB arena; STRATA_SERVE_DSPARK_EVICT re-creates DSpark for
    // every long prompt) that is ~0.35 GB/s from ZFS: 8.4 s a prompt vs 1.9 s cached.  Touch the pages on 16 threads
    // first, 64 MiB at a time, so the faults overlap.
    if (const char * pf = std::getenv("STRATA_DSPARK_PREFAULT"); !restored && pf && pf[0] == '1') {
        std::vector<std::pair<const uint8_t *, size_t>> spans;
        for (auto & s : src) {
            size_t sh = 0;
            s.first->find(s.second->name, &sh);
            const auto * d = (const uint8_t *) s.first->shard(sh).tensor_data(*s.second);
            size_t n = (size_t) ggml_type_size((ggml_type) s.second->type);
            int64_t el = 1;
            for (auto x : s.second->shape) el *= (int64_t) x;
            n = (size_t) (el / ggml_blck_size((ggml_type) s.second->type)) * n;
            for (size_t o = 0; o < n; o += (size_t) 64 << 20) spans.emplace_back(d + o, std::min(n - o, (size_t) 64 << 20));
        }
        std::atomic<size_t> next { 0 };
        std::atomic<uint64_t> sink { 0 };
        std::vector<std::thread> th;
        for (int i = 0; i < 16; ++i)
            th.emplace_back([&]() {
                uint64_t acc = 0;
                for (size_t k; (k = next.fetch_add(1)) < spans.size();)
                    for (size_t o = 0; o < spans[k].second; o += 4096) acc += spans[k].first[o];
                sink.fetch_add(acc);
            });
        for (auto & x : th) x.join();
    }
    struct CopyTeam {
        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        std::function<void(int, int)> fn;
        int gen = 0, active = 0, nth = 0;
        bool stop = false;
        std::vector<std::thread> th;
        void start(int n) {
            nth = n;
            if (nth <= 1) return;
            th.reserve((size_t) nth);
            for (int i = 0; i < nth; ++i)
                th.emplace_back([this, i]() {
                    int seen = 0;
                    for (;;) {
                        std::function<void(int, int)> task;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() { return stop || gen != seen; });
                            if (stop) return;
                            seen = gen;
                            task = fn;
                        }
                        task(i, nth);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--active == 0) cv_done.notify_one();
                        }
                    }
                });
        }
        void run(std::function<void(int, int)> f) {
            if (nth <= 1) { f(0, 1); return; }
            std::unique_lock<std::mutex> lk(mu);
            fn = std::move(f);
            active = nth;
            ++gen;
            cv_go.notify_all();
            cv_done.wait(lk, [&]() { return active == 0; });
        }
        ~CopyTeam() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (auto & t : th) if (t.joinable()) t.join();
        }
    };
    constexpr size_t kPinChunk = (size_t) 64 << 20;
    struct PinPipe {
        uint8_t * pin[2] = { nullptr, nullptr };
#ifdef STRATA_ENABLE_CUDA
        cudaStream_t stream = nullptr;
        cudaEvent_t ev[2] = { nullptr, nullptr };
#endif
        bool ev_rec[2] = { false, false };
        bool ok = false;
        int cur = 0;
        void open(const void * dev_ptr) {
#ifdef STRATA_ENABLE_CUDA
            cudaPointerAttributes attr {};
            if (cudaPointerGetAttributes(&attr, dev_ptr) == cudaSuccess && attr.device >= 0) cudaSetDevice(attr.device);
            (void) cudaGetLastError();
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { close(); return; }
            for (int h = 0; h < 2; ++h) {
                if (cudaMallocHost((void **) &pin[h], kPinChunk) != cudaSuccess) { close(); return; }
                if (cudaEventCreateWithFlags(&ev[h], cudaEventDisableTiming) != cudaSuccess) { close(); return; }
            }
            ok = true;
#else
            (void) dev_ptr;
#endif
        }
        void sync() {
#ifdef STRATA_ENABLE_CUDA
            if (ok && stream) cudaStreamSynchronize(stream);
            ev_rec[0] = ev_rec[1] = false;
#endif
        }
        void close() {
#ifdef STRATA_ENABLE_CUDA
            if (stream) {
                if (ok) cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
                stream = nullptr;
            }
            for (int h = 0; h < 2; ++h) {
                if (ev[h]) { cudaEventDestroy(ev[h]); ev[h] = nullptr; }
                if (pin[h]) { cudaFreeHost(pin[h]); pin[h] = nullptr; }
                ev_rec[h] = false;
            }
            (void) cudaGetLastError();
#endif
            ok = false;
        }
        ~PinPipe() { close(); }
    };
    CopyTeam team;
    PinPipe pipe;
    if (!restored && is_gpu) {
        pipe.open(wbase);
        if (pipe.ok) team.start((int) std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency())));
    }
    for (auto & s : (restored ? decltype(src) {} : src)) {
        const GgufModel & m = *s.first;
        size_t sh = 0;
        m.find(s.second->name, &sh);
        ggml_tensor * t = w[s.name];
        const void * data = m.shard(sh).tensor_data(*s.second);
        const int sl = sliced(s.name);
        if (pipe.ok && t->type == (ggml_type) s.second->type) {
#ifdef STRATA_ENABLE_CUDA
            if (sl == 0) {
                const size_t nb = ggml_nbytes(t);
                for (size_t off = 0; off < nb; off += kPinChunk) {
                    const size_t len = std::min(kPinChunk, nb - off);
                    const int h = pipe.cur;
                    pipe.cur ^= 1;
                    if (pipe.ev_rec[h]) { cudaEventSynchronize(pipe.ev[h]); pipe.ev_rec[h] = false; }
                    if (len >= ((size_t) 1 << 20)) {
                        team.run([&](int tid, int nt) {
                            const size_t b0 = (len * (size_t) tid) / (size_t) nt;
                            const size_t b1 = (len * (size_t) (tid + 1)) / (size_t) nt;
                            if (b1 > b0) std::memcpy(pipe.pin[h] + b0, (const uint8_t *) data + off + b0, b1 - b0);
                        });
                    } else {
                        std::memcpy(pipe.pin[h], (const uint8_t *) data + off, len);
                    }
                    if (cudaMemcpyAsync((uint8_t *) t->data + off, pipe.pin[h], len, cudaMemcpyHostToDevice, pipe.stream) != cudaSuccess ||
                        cudaEventRecord(pipe.ev[h], pipe.stream) != cudaSuccess) {
                        e = s.second->name + ": async upload failed";
                        return false;
                    }
                    pipe.ev_rec[h] = true;
                }
                wbytes += ggml_nbytes(t);
                continue;
            }
            const ggml_type st = (ggml_type) s.second->type;
            const int64_t n0 = (int64_t) s.second->shape[0];
            const size_t unit = sl == 1 ? ggml_row_size(st, n0) * (size_t) s.second->shape[1]
                              : sl == 2 ? ggml_row_size(st, n0)
                                        : ggml_type_size(st);
            if (sl == 3 && ggml_blck_size(st) != 1) { e = s.second->name + ": quantized gate bias"; return false; }
            const auto & k = keep[(size_t) blk_of(s.name)];
            if (unit > 0 && unit <= kPinChunk) {
                const size_t per = kPinChunk / unit;
                for (size_t u0 = 0; u0 < k.size(); u0 += per) {
                    const size_t nu = std::min(per, k.size() - u0);
                    const int h = pipe.cur;
                    pipe.cur ^= 1;
                    if (pipe.ev_rec[h]) { cudaEventSynchronize(pipe.ev[h]); pipe.ev_rec[h] = false; }
                    team.run([&](int tid, int nt) {
                        const size_t c0 = (nu * (size_t) tid) / (size_t) nt;
                        const size_t c1 = (nu * (size_t) (tid + 1)) / (size_t) nt;
                        for (size_t u = c0; u < c1; ++u)
                            std::memcpy(pipe.pin[h] + u * unit, (const uint8_t *) data + (size_t) k[u0 + u] * unit, unit);
                    });
                    if (cudaMemcpyAsync((uint8_t *) t->data + u0 * unit, pipe.pin[h], nu * unit, cudaMemcpyHostToDevice, pipe.stream) != cudaSuccess ||
                        cudaEventRecord(pipe.ev[h], pipe.stream) != cudaSuccess) {
                        e = s.second->name + ": async upload failed";
                        return false;
                    }
                    pipe.ev_rec[h] = true;
                }
                wbytes += ggml_nbytes(t);
                continue;
            }
#endif
        }
        pipe.sync();
        std::vector<uint8_t> kept;
        if (sl) {
            const ggml_type st = (ggml_type) s.second->type;
            const int64_t n0 = (int64_t) s.second->shape[0];
            const size_t unit = sl == 1 ? ggml_row_size(st, n0) * (size_t) s.second->shape[1]
                              : sl == 2 ? ggml_row_size(st, n0)
                                        : ggml_type_size(st);
            if (sl == 3 && ggml_blck_size(st) != 1) { e = s.second->name + ": quantized gate bias"; return false; }
            const auto & k = keep[(size_t) blk_of(s.name)];
            kept.resize(k.size() * unit);
            for (size_t i = 0; i < k.size(); ++i) std::memcpy(kept.data() + i * unit, (const uint8_t *) data + (size_t) k[i] * unit, unit);
            data = kept.data();
        }
        if (t->type == (ggml_type) s.second->type) {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        } else {
            const ggml_type st = (ggml_type) s.second->type;
            const auto * tr = ggml_get_type_traits(st);
            if (!tr->to_float) { e = s.second->name + ": no dequantizer for " + ggml_type_name(st); return false; }
            const int64_t n0 = t->ne[0], rows = ggml_nrows(t);
            const size_t srow = ggml_row_size(st, n0), drow = ggml_row_size(t->type, n0);
            std::vector<uint8_t> out((size_t) rows * drow);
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
                        ggml_quantize_chunk(t->type, f.data(), out.data() + (size_t) r * drow, 0, nr, n0, nullptr);
                    }
                });
            for (auto & x : th) x.join();
            ggml_backend_tensor_set(t, out.data(), 0, out.size());
        }
        wbytes += ggml_nbytes(t);
    }
    pipe.sync();
    if (exl3) {
        for (int b = 0; b < 3; ++b) {
            ggml_tensor * tw = BW(b, "ffn.gate.weight");
            ggml_tensor * tb = BW(b, "ffn.gate.bias");
            ggml_backend_tensor_set(tw, exl3->gate_weight_f16(b), 0, ggml_nbytes(tw));
            ggml_backend_tensor_set(tb, exl3->gate_bias_f32(b), 0, ggml_nbytes(tb));
            wbytes += ggml_nbytes(tw) + ggml_nbytes(tb);
        }
        wbytes += exl3->device_bytes();
    }
    if (use_stash && !restored) {
        // the first load: keep its bytes for the next re-creation.  On a thread: the 2.9 GB copy into fresh host pages
        // took 3.7 s on the first prompt's critical path.  A re-creation only follows this drafter's destruction, which
        // joins the thread, so the stash is complete whenever it is read.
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
    if (cfg.shared_head) {
        const ggml_tensor * h = cfg.shared_head;
        if (h->ne[0] != (int64_t) out->shape[0] || h->ne[1] != (int64_t) out->shape[1]) { e = "shared_head: shape differs from output.weight"; return false; }
        if (!h->buffer) { e = "shared_head: weight has no device buffer"; return false; }
        const ggml_backend_buffer_type_t head_buft = ggml_backend_buffer_get_type(h->buffer);
        const ggml_backend_buffer_type_t dspark_buft = ggml_backend_get_default_buffer_type(be);
        if (head_buft != dspark_buft) {
            e = "shared_head is not on the DSpark backend (use ds41_head_dense's backend for layer-split)";
            return false;
        }
        w["output.weight"] = cfg.shared_head;
    }
    size_t se = 0;
    main->find("token_embd.weight", &se);
    embd = main->shard(se).tensor_data(*te);
    return true;
}

bool Ds41DSpark::init(const Ds41DSparkConfig & cfg, std::string & err) {
    Impl & im = *p_;
    im.cfg = cfg;
    im.be = cfg.backend;
    if (!im.be) { err = "Ds41DSpark: a backend is required"; return false; }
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
    im.OGD = G.n_head * G.d_head / G.o_groups; im.NFF = G.n_ff; im.V = G.vocab; im.BS = cfg.block; im.KM = cfg.max_append;
    im.OUT_BS = (cfg.out_block > 0 && cfg.out_block < im.BS) ? cfg.out_block : im.BS;
    im.K_FIX = std::min<int64_t>(6, im.KM);
    im.NU = cfg.n_used;
    im.is_gpu = ggml_backend_dev_type(ggml_backend_get_device(im.be)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    if (!im.load(err)) return false;
    im.NE = 0;
    if (im.exl3) {
        im.NE = im.exl3->n_experts();
    } else {
        for (int b = 0; b < 3; ++b) im.NE = std::max(im.NE, im.BW(b, "ffn.experts.w1.weight")->ne[2]);
    }
    if (im.BW(0, "main_proj.weight")->ne[0] != 3 * im.D) { err = "mtp.0.main_proj is not [3*n_embd, n_embd]"; return false; }
    ggml_init_params sp = { 64 * ggml_tensor_overhead(), nullptr, true };
    im.sctx = ggml_init(sp);
    for (int b = 0; b < 3; ++b) im.ring.push_back(ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, im.DH, WIN + im.K_FIX));
    im.i_main = ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, 3 * im.D, im.KM);
    im.i_mpos = ggml_new_tensor_1d(im.sctx, GGML_TYPE_I32, im.KM);
    im.i_mslot = ggml_new_tensor_1d(im.sctx, GGML_TYPE_I32, im.KM);
    im.i_emb = ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, im.D, im.BS);
    im.i_bpos = ggml_new_tensor_1d(im.sctx, GGML_TYPE_I32, im.BS);
    im.i_mask = ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, MP, im.BS);
    im.i_bonus = ggml_new_tensor_1d(im.sctx, GGML_TYPE_I32, 1);
    im.i_pre = ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, im.HC, im.BS);
    im.i_gum = ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, im.V, im.BS);
    im.i_invt = ggml_new_tensor_1d(im.sctx, GGML_TYPE_F32, 1);
    im.r_zero = ggml_new_tensor_1d(im.sctx, GGML_TYPE_F32, im.NE);
    for (int b = 0; b < 3; ++b) im.r_wts.push_back(ggml_new_tensor_2d(im.sctx, GGML_TYPE_F32, im.NU, im.BS));
    im.sbuf = ggml_backend_alloc_ctx_tensors_from_buft(im.sctx, ggml_backend_get_default_buffer_type(im.be));
    if (!im.sbuf) { err = "cannot allocate the DSpark state"; return false; }
    ggml_backend_buffer_clear(im.sbuf, 0);
    std::vector<float> pre((size_t) (im.HC * im.BS), 0.0f);
    for (int64_t t = 0; t < im.BS; ++t) pre[(size_t) (t * im.HC)] = 1.0f;
    ggml_backend_tensor_set(im.i_pre, pre.data(), 0, pre.size() * 4);
    std::vector<float> emb0((size_t) (im.D * im.BS));
    strata::v41::ds41_embd_row(im.embd, im.embd_type, im.D, im.cfg.noise_id, emb0.data());
    for (int64_t t = 1; t < im.BS; ++t) std::memcpy(emb0.data() + (size_t) (t * im.D), emb0.data(), (size_t) im.D * 4);
    ggml_backend_tensor_set(im.i_emb, emb0.data(), 0, emb0.size() * 4);
    auto a64 = [](size_t n) { return (n + 63) & ~(size_t) 63; };
    size_t off = 0;
    const size_t o_main = off; off += a64((size_t) (im.KM * 3 * im.D) * 4);
    const size_t o_mpos = off; off += a64((size_t) im.KM * 4);
    const size_t o_mslot = off; off += a64((size_t) im.KM * 4);
    const size_t o_emb = off; off += a64((size_t) im.D * 4);
    const size_t o_bpos = off; off += a64((size_t) im.BS * 4);
    const size_t o_mask = off; off += a64((size_t) (MP * im.BS) * 4);
    const size_t o_bonus = off; off += a64(4);
    const size_t o_ids = off; off += a64((size_t) im.BS * 4);
    const size_t o_conf = off; off += a64((size_t) im.BS * 4);
#ifdef STRATA_ENABLE_CUDA
    if (im.is_gpu && cudaHostAlloc((void **) &im.hbuf, off, cudaHostAllocDefault) == cudaSuccess) {
        im.hpinned = true;
    } else
#endif
    {
        im.hbuf = new uint8_t[off];
    }
    im.h_main = (float *) (im.hbuf + o_main);
    im.h_mpos = (int32_t *) (im.hbuf + o_mpos);
    im.h_mslot = (int32_t *) (im.hbuf + o_mslot);
    im.h_emb = (float *) (im.hbuf + o_emb);
    im.h_bpos = (int32_t *) (im.hbuf + o_bpos);
    im.h_mask = (float *) (im.hbuf + o_mask);
    im.h_bonus = (int32_t *) (im.hbuf + o_bonus);
    im.h_ids = (int32_t *) (im.hbuf + o_ids);
    im.h_conf = (float *) (im.hbuf + o_conf);
    im.ga_draft = ggml_gallocr_new(ggml_backend_get_default_buffer_type(im.be));
    im.ga_feed = ggml_gallocr_new(ggml_backend_get_default_buffer_type(im.be));
    reset();
    return true;
}

void Ds41DSpark::reset() {
    p_->filled.assign(WIN, -1);
}

static ggml_tensor * fake_quant_fp8(ggml_context * c, ggml_tensor * x) {
#if defined(STRATA_DSV41_FQ_OP)
    static const bool composite = std::getenv("STRATA_FQ_COMPOSITE") != nullptr;
    return composite ? ds41_fake_quant(c, x, Ds41Quant::FP8_POW2_32) : ggml_dsv41_fake_quant(c, x, (int) Ds41Quant::FP8_POW2_32);
#else
    return ds41_fake_quant(c, x, Ds41Quant::FP8_POW2_32);
#endif
}

Ds41DSpark::Impl::G & Ds41DSpark::Impl::graph(int k, int mode) {
    const bool draft = mode > 0, sampled = mode == 2;
    G & gr = graphs[{ k, mode }];
    if (gr.gf) return gr;
    ggml_init_params ip = { 16384 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true };
    ggml_context * c = gr.c = ggml_init(ip);
    ggml_cgraph * gf = gr.gf = ggml_new_graph_custom(c, 16384, false);
    const Ds41Geometry & Gm = g;
    // model.py 1214 rounds o to FP8 before wo_a (also in the DSpark block); the trunk GGUF's key or STRATA_O_FP8 decides
    const char * ofe = std::getenv("STRATA_O_FP8");
    const bool o_fp8 = ofe ? std::atoi(ofe) != 0 : Gm.attn_o_fp8;
    auto rms_w = [&](ggml_tensor * x, ggml_tensor * wt) { return ggml_mul(c, ggml_rms_norm(c, x, (float) Gm.rms_eps), wt); };
    auto rope = [&](ggml_tensor * a, ggml_tensor * pos, bool back) {
        const int nd = (int) Gm.d_rope;
        ggml_tensor * r = back ? ggml_rope_ext_back(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, 0, (float) Gm.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f)
                               : ggml_rope_ext(c, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, 0, (float) Gm.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(r, (int) (a->ne[0] - nd));
    };
    auto hc_mixes = [&](ggml_tensor * x, ggml_tensor * fn, ggml_tensor * sc, ggml_tensor * bs,
                        ggml_tensor ** pre, ggml_tensor ** post, ggml_tensor ** comb, std::vector<ggml_tensor *> * keep = nullptr) {
        const int64_t nt = x->ne[2];
        ggml_tensor * flat = ggml_rms_norm(c, ggml_reshape_2d(c, x, HC * D, nt), (float) Gm.rms_eps);
        ggml_tensor * mixes = ggml_mul_mat(c, fn, flat);
        ggml_mul_mat_set_prec(mixes, GGML_PREC_F32);
#if defined(STRATA_DSV41_HC_MIX)
        static const bool composite_hc = std::getenv("STRATA_HC_MIX_COMPOSITE") != nullptr;
        if (!composite_hc) {
            ggml_tensor * mix = ggml_dsv41_hc_mixes(c, mixes, ggml_view_1d(c, sc, 2, 0), ggml_view_1d(c, bs, 2 * HC, 0), (float) Gm.hc_eps);
            *pre = ggml_view_2d(c, mix, HC, nt, mix->nb[1], 0);
            *post = ggml_view_2d(c, mix, HC, nt, mix->nb[1], (size_t) nt * mix->nb[1]);
            *comb = ggml_dsv4_hc_comb(c, mixes, sc, bs, (float) Gm.hc_eps, (int32_t) Gm.hc_iters);
            if (keep) keep->insert(keep->end(), { flat, mixes, mix, *comb });
            return;
        }
#endif
        ggml_tensor * m_pre = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], 0);
        ggml_tensor * m_post = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], (size_t) HC * mixes->nb[0]);
        *pre = ggml_add(c, ggml_mul(c, m_pre, ggml_view_1d(c, sc, 1, 0)), ggml_view_1d(c, bs, HC, 0));
        *pre = ggml_scale_bias(c, ggml_sigmoid(c, *pre), 1.0f, (float) Gm.hc_eps);
        *post = ggml_add(c, ggml_mul(c, m_post, ggml_view_1d(c, sc, 1, sizeof(float))), ggml_view_1d(c, bs, HC, (size_t) HC * sizeof(float)));
        *post = ggml_scale(c, ggml_sigmoid(c, *post), 2.0f);
        *comb = ggml_dsv4_hc_comb(c, mixes, sc, bs, (float) Gm.hc_eps, (int32_t) Gm.hc_iters);
        if (keep) keep->insert(keep->end(), { flat, mixes, *pre, *post, *comb });
    };

    ggml_tensor * main = ggml_view_2d(c, i_main, 3 * D, k, i_main->nb[1], 0);
    ggml_tensor * mx = rms_w(ggml_mul_mat(c, W("mtp.0.main_proj.weight"), main), W("mtp.0.main_norm.weight"));
    ggml_tensor * mpos = ggml_view_1d(c, i_mpos, k, 0);
    ggml_tensor * mslot = ggml_view_1d(c, i_mslot, k, 0);
    std::vector<ggml_tensor *> ring_w(3);
    for (int b = 0; b < 3; ++b) {
        ggml_tensor * mkv = rms_w(ggml_mul_mat(c, BW(b, "attn.wkv.weight"), mx), BW(b, "attn.kv_norm.weight"));
        mkv = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, mkv, DH, 1, k), mpos, false), DH, k);
        mkv = fake_quant_fp8(c, ggml_cont(c, mkv));
        ring_w[b] = ggml_set_rows(c, ring[(size_t) b], mkv, mslot);
    }
    if (!draft) {
        for (auto * t : ring_w) ggml_build_forward_expand(gf, t);
        return gr;
    }

    ggml_tensor * bpos = i_bpos;
    ggml_tensor * x = ggml_repeat(c, ggml_reshape_3d(c, i_emb, D, 1, BS), ggml_new_tensor_3d(c, GGML_TYPE_F32, D, HC, BS));
    ggml_tensor * pre = i_pre;
    ggml_tensor * m4 = ggml_cast(c, ggml_reshape_4d(c, i_mask, MP, BS, 1, 1), GGML_TYPE_F16);
    static const int dspark_conc = [] { const char * e = std::getenv("STRATA_DSPARK_CONC"); return e ? std::atoi(e) : 3; }();
    const int conc = is_gpu ? dspark_conc : 0;
    const float lim = (float) Gm.swiglu_limit;
    for (int b = 0; b < 3; ++b) {
        ggml_tensor * a_pre = nullptr, * a_post = nullptr, * a_comb = nullptr, * a_join = nullptr;
        ggml_tensor * xin = ggml_dsv4_hc_pre(c, x, pre);
        if (conc & 1) {
            std::vector<ggml_tensor *> a_keep;
            hc_mixes(ggml_dsv41_stream(c, x, 0, 1, &xin, 1), BW(b, "hc_attn_fn"), BW(b, "hc_attn_scale"), BW(b, "hc_attn_base"),
                     &a_pre, &a_post, &a_comb, &a_keep);
            ggml_tensor * ap[2] = { a_pre, a_post };
            ggml_tensor * ae = ggml_dsv41_stream(c, a_comb, 1, 1, ap, 2);
            ggml_build_forward_expand(gf, ae);
            a_keep.push_back(x);
            a_join = ggml_dsv41_stream(c, ae, 2, 1, a_keep.data(), (int) a_keep.size());
        } else {
            hc_mixes(x, BW(b, "hc_attn_fn"), BW(b, "hc_attn_scale"), BW(b, "hc_attn_base"), &a_pre, &a_post, &a_comb);
        }
        ggml_tensor * xn = rms_w(xin, BW(b, "attn_norm.weight"));
        ggml_tensor * qr = rms_w(ggml_mul_mat(c, BW(b, "attn.wq_a.weight"), xn), BW(b, "attn.q_norm.weight"));
        ggml_tensor * q = rope(ggml_reshape_3d(c, ggml_mul_mat(c, BW(b, "attn.wq_b.weight"), qr), DH, NH, BS), bpos, false);
        ggml_tensor * kvb = rms_w(ggml_mul_mat(c, BW(b, "attn.wkv.weight"), xn), BW(b, "attn.kv_norm.weight"));
        kvb = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, kvb, DH, 1, BS), bpos, false), DH, BS);
        kvb = fake_quant_fp8(c, ggml_cont(c, kvb));
        ggml_tensor * ring_vis = ggml_view_2d(c, ring_w[(size_t) b], DH, WIN, ring_w[(size_t) b]->nb[1], 0);
        ggml_tensor * K = ggml_pad(c, ggml_concat(c, ring_vis, kvb, 1), 0, (int) (MP - WIN - BS), 0, 0);
        ggml_tensor * k4 = ggml_cast(c, ggml_reshape_4d(c, K, DH, MP, 1, 1), GGML_TYPE_F16);
        ggml_tensor * q4 = ggml_permute(c, ggml_reshape_4d(c, q, DH, NH, BS, 1), 0, 2, 1, 3);
        ggml_tensor * o = ggml_flash_attn_ext(c, q4, k4, k4, m4, 1.0f / std::sqrt((float) DH), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o, BW(b, "attn.attn_sink"));
        o = rope(ggml_reshape_3d(c, o, DH, NH, BS), bpos, true);
        o = ggml_permute(c, ggml_reshape_3d(c, o, OGD, OG, BS), 0, 2, 1, 3);
        if (o_fp8) o = fake_quant_fp8(c, ggml_cont(c, o));
        ggml_tensor * wo_a = ggml_reshape_3d(c, BW(b, "attn.wo_a.weight"), OGD, OL, OG);
        ggml_tensor * oa = ggml_permute(c, ggml_mul_mat(c, wo_a, o), 0, 2, 1, 3);
        ggml_tensor * attn = ggml_mul_mat(c, BW(b, "attn.wo_b.weight"), ggml_cont_2d(c, oa, OL * OG, BS));
        ggml_tensor * h = ggml_dsv4_hc_post(c, attn, x, a_post, a_join ? a_join : a_comb);
        ggml_tensor * f_pre = nullptr, * f_post = nullptr, * f_comb = nullptr, * f_join = nullptr;
        ggml_tensor * xffn = ggml_dsv4_hc_pre(c, h, a_pre);
        if (conc & 1) {
            std::vector<ggml_tensor *> f_keep;
            hc_mixes(ggml_dsv41_stream(c, h, 0, 1, &xffn, 1), BW(b, "hc_ffn_fn"), BW(b, "hc_ffn_scale"), BW(b, "hc_ffn_base"),
                     &f_pre, &f_post, &f_comb, &f_keep);
            ggml_tensor * fp[2] = { f_pre, f_post };
            ggml_tensor * fe = ggml_dsv41_stream(c, f_comb, 1, 1, fp, 2);
            ggml_build_forward_expand(gf, fe);
            f_keep.push_back(h);
            f_join = ggml_dsv41_stream(c, fe, 2, 1, f_keep.data(), (int) f_keep.size());
        } else {
            hc_mixes(h, BW(b, "hc_ffn_fn"), BW(b, "hc_ffn_scale"), BW(b, "hc_ffn_base"), &f_pre, &f_post, &f_comb);
        }
        ggml_tensor * fn = rms_w(xffn, BW(b, "ffn_norm.weight"));
        ggml_tensor * se = nullptr;
        if (conc & 2) {
            ggml_tensor * fn2 = ggml_dsv41_stream(c, fn, 0, 2, nullptr, 0);
            ggml_tensor * gt = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w1.weight"), fn2);
            ggml_tensor * up = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w3.weight"), fn2);
            ggml_tensor * glu = lim > 0 ? ggml_swiglu_clamp(c, gt, up, lim) : ggml_swiglu_split(c, gt, up);
            ggml_tensor * se0 = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w2.weight"), glu);
            ggml_tensor * se_e = ggml_dsv41_stream(c, se0, 1, 2, nullptr, 0);
            ggml_build_forward_expand(gf, se_e);
            ggml_tensor * se_keep[4] = { fn, gt, up, glu };
            se = ggml_dsv41_stream(c, se_e, 2, 2, se_keep, 4);
        }
        ggml_tensor * rl = ggml_mul_mat(c, BW(b, "ffn.gate.weight"), fn);
        ggml_mul_mat_set_prec(rl, GGML_PREC_F32);
        ggml_tensor * ids = nullptr, * wts = nullptr;
        if (is_gpu) {
            ids = ggml_dsv41_route(c, rl, BW(b, "ffn.gate.bias"), ggml_view_1d(c, r_zero, rl->ne[0], 0), nullptr,
                                   r_wts[(size_t) b], (int) NU, Gm.norm_topk && NU > 1, (float) Gm.weights_scale);
            wts = r_wts[(size_t) b];
        } else {
            ggml_tensor * sc = ggml_sqrt(c, ggml_softplus(c, rl));
            ids = ggml_argsort_top_k(c, ggml_add(c, sc, BW(b, "ffn.gate.bias")), (int) NU);
            wts = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, sc, 1, sc->ne[0], BS), ids), NU, BS);
            if (Gm.norm_topk && NU > 1) wts = ggml_div(c, wts, ggml_scale_bias(c, ggml_sum_rows(c, wts), 1.0f, 1e-20f));
            wts = ggml_scale(c, wts, (float) Gm.weights_scale);
        }
        if (std::getenv("STRATA_DSPARK_COUNT")) { ggml_set_output(ids); gr.rids.push_back(ids); ggml_build_forward_expand(gf, ids); }
        ggml_tensor * routed = nullptr;
        if (exl3) {
            routed = exl3->build_moe(c, b, fn, ids, wts);
        } else {
            ggml_tensor * x3 = ggml_reshape_3d(c, fn, D, 1, BS);
            ggml_tensor * ge = ggml_mul_mat_id(c, BW(b, "ffn.experts.w1.weight"), x3, ids);
            ggml_tensor * ue = ggml_mul_mat_id(c, BW(b, "ffn.experts.w3.weight"), x3, ids);
            ggml_tensor * sw = lim > 0 ? ggml_swiglu_clamp(c, ge, ue, lim) : ggml_swiglu_split(c, ge, ue);
            ggml_tensor * act = ggml_mul(c, sw, ggml_reshape_3d(c, wts, 1, NU, BS));
            ggml_tensor * de = ggml_mul_mat_id(c, BW(b, "ffn.experts.w2.weight"), act, ids);
            routed = ggml_view_2d(c, de, D, BS, de->nb[2], 0);
            for (int64_t u = 1; u < NU; ++u) routed = ggml_add(c, routed, ggml_view_2d(c, de, D, BS, de->nb[2], (size_t) u * de->nb[1]));
        }
        if (!se) {
            ggml_tensor * gt = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w1.weight"), fn);
            ggml_tensor * up = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w3.weight"), fn);
            se = ggml_mul_mat(c, BW(b, "ffn.shared_experts.w2.weight"),
                              lim > 0 ? ggml_swiglu_clamp(c, gt, up, lim) : ggml_swiglu_split(c, gt, up));
        }
        x = ggml_dsv4_hc_post(c, ggml_add(c, routed, se), h, f_post, f_join ? f_join : f_comb);
        pre = f_pre;
    }
    ggml_tensor * hn = ggml_dsv4_hc_pre(c, x, pre);
    ggml_tensor * hn_out = OUT_BS < BS ? ggml_view_2d(c, hn, D, OUT_BS, hn->nb[1], 0) : hn;
    ggml_tensor * lg = ggml_mul_mat(c, W("output.weight"), rms_w(hn_out, W("mtp.2.norm.weight")));
    ggml_mul_mat_set_prec(lg, GGML_PREC_F32);
    ggml_tensor * tok = i_bonus;
    ggml_tensor * out_ids = nullptr, * out_conf = nullptr;
    for (int64_t i = 0; i < OUT_BS; ++i) {
        ggml_tensor * e = ggml_get_rows(c, W("mtp.2.markov_head.embed.weight"), tok);
        ggml_tensor * bias = ggml_mul_mat(c, W("mtp.2.markov_head.head.weight"), e);
        ggml_mul_mat_set_prec(bias, GGML_PREC_F32);
        ggml_tensor * li = ggml_add(c, ggml_view_2d(c, lg, V, 1, lg->nb[1], (size_t) i * lg->nb[1]), bias);
        if (sampled) {
            ggml_tensor * ls = ggml_mul(c, li, i_invt);
            ggml_tensor * qi = ggml_soft_max(c, ls);
            ggml_set_output(qi);
            gr.q.push_back(qi);
            ggml_build_forward_expand(gf, qi);
            tok = ggml_argmax(c, ggml_add(c, ls, ggml_view_2d(c, i_gum, V, 1, i_gum->nb[1], (size_t) i * i_gum->nb[1])));
        } else {
            tok = ggml_argmax(c, li);
        }
        ggml_tensor * hc = ggml_concat(c, ggml_view_2d(c, hn, D, 1, hn->nb[1], (size_t) i * hn->nb[1]), e, 0);
        ggml_tensor * cf = ggml_reshape_1d(c, ggml_mul_mat(c, W("mtp.2.confidence_head.proj.weight"), hc), 1);
        out_ids = out_ids ? ggml_concat(c, out_ids, tok, 0) : tok;
        out_conf = out_conf ? ggml_concat(c, out_conf, cf, 0) : cf;
    }
    ggml_set_output(out_ids);
    ggml_set_output(out_conf);
    gr.out_ids = out_ids;
    gr.out_conf = out_conf;
    ggml_build_forward_expand(gf, out_ids);
    ggml_build_forward_expand(gf, out_conf);
    return gr;
}

bool Ds41DSpark::step(const float * mh, const int * pos, int k, int bonus, int * ids, float * conf) {
    Impl & im = *p_;
    if (k < 1 || k > im.KM) { im.err = "DSpark step: k out of range"; return false; }
#ifdef STRATA_ENABLE_CUDA
    int prev_dev = -1;
    if (im.cfg.cuda_device >= 0) {
        if (im.cfg.restore_device) cudaGetDevice(&prev_dev);
        cudaSetDevice(im.cfg.cuda_device);
    }
    struct DevBack { int d; ~DevBack() { if (d >= 0) cudaSetDevice(d); } } dev_back{prev_dev};
#endif
    const auto t0 = std::chrono::steady_clock::now();
    const bool draft = bonus >= 0;
    const bool use_static = draft && k <= im.K_FIX;
    const int k_run = use_static ? (int) im.K_FIX : k;
    const size_t row_bytes = (size_t) (3 * im.D) * 4;
    std::memcpy(im.h_main, mh, (size_t) k * row_bytes);
    for (int i = 0; i < k; ++i) {
        im.h_mpos[i] = pos[i];
        im.h_mslot[i] = pos[i] % (int) WIN;
        im.filled[(size_t) im.h_mslot[i]] = pos[i];
    }
    for (int i = k; i < k_run; ++i) {
        std::memcpy((uint8_t *) im.h_main + (size_t) i * row_bytes, (const uint8_t *) mh + (size_t) (k - 1) * row_bytes, row_bytes);
        im.h_mpos[i] = pos[k - 1];
        im.h_mslot[i] = (int) WIN + i;
    }
    if (draft) {
        const int p = pos[k - 1];
        strata::v41::ds41_embd_row(im.embd, im.embd_type, im.D, bonus, im.h_emb);
        for (int64_t t = 0; t < im.BS; ++t) im.h_bpos[t] = p + 1 + (int) t;
        for (int64_t s = 0; s < MP; ++s) im.h_mask[s] = NEG_INF;
        for (int64_t s = 0; s < WIN; ++s) { const int q = im.filled[(size_t) s]; if (q >= 0 && q <= p && q > p - WIN) im.h_mask[s] = 0.0f; }
        for (int64_t j = 0; j < im.BS; ++j) im.h_mask[WIN + j] = 0.0f;
        for (int64_t t = 1; t < im.BS; ++t) std::memcpy(im.h_mask + (size_t) (t * MP), im.h_mask, (size_t) MP * 4);
        im.h_bonus[0] = bonus;
        ggml_backend_tensor_set_async(im.be, im.i_main, im.h_main, 0, (size_t) k_run * row_bytes);
        ggml_backend_tensor_set_async(im.be, im.i_mpos, im.h_mpos, 0, (size_t) k_run * 4);
        ggml_backend_tensor_set_async(im.be, im.i_mslot, im.h_mslot, 0, (size_t) k_run * 4);
        ggml_backend_tensor_set_async(im.be, im.i_emb, im.h_emb, 0, (size_t) im.D * 4);
        ggml_backend_tensor_set_async(im.be, im.i_bpos, im.h_bpos, 0, (size_t) im.BS * 4);
        ggml_backend_tensor_set_async(im.be, im.i_mask, im.h_mask, 0, (size_t) (MP * im.BS) * 4);
        ggml_backend_tensor_set_async(im.be, im.i_bonus, im.h_bonus, 0, 4);
        if (im.samp_t > 0.0f) {
            const size_t n = (size_t) (im.V * im.BS);
            const size_t off = std::uniform_int_distribution<size_t>(0, im.gpool.size() - n)(im.srng);
            ggml_backend_tensor_set(im.i_gum, im.gpool.data() + off, 0, n * 4);
            const float it = 1.0f / im.samp_t;
            ggml_backend_tensor_set(im.i_invt, &it, 0, 4);
        }
    } else {
        ggml_backend_tensor_set(im.i_main, im.h_main, 0, (size_t) k_run * row_bytes);
        ggml_backend_tensor_set(im.i_mpos, im.h_mpos, 0, (size_t) k_run * 4);
        ggml_backend_tensor_set(im.i_mslot, im.h_mslot, 0, (size_t) k_run * 4);
    }
    const int mode = draft ? (im.samp_t > 0.0f ? 2 : 1) : 0;
    Impl::G & gr = im.graph(k_run, mode);
    im.last_draft = mode == 2 ? &gr : nullptr;
    if (use_static) {
        if (im.draft_alloced_mode != mode) {
            for (ggml_tensor * t = ggml_get_first_tensor(gr.c); t; t = ggml_get_next_tensor(gr.c, t)) {
                t->data = nullptr;
                t->buffer = nullptr;
            }
            if (!ggml_gallocr_reserve(im.ga_draft, gr.gf)) { im.err = "DSpark graph reserve failed"; return false; }
            if (!ggml_gallocr_alloc_graph(im.ga_draft, gr.gf)) { im.err = "DSpark graph allocation failed"; return false; }
            gr.gf->uid = ggml_graph_next_uid();
            im.draft_alloced_mode = mode;
        }
    } else {
        for (ggml_tensor * t = ggml_get_first_tensor(gr.c); t; t = ggml_get_next_tensor(gr.c, t)) {
            t->data = nullptr;
            t->buffer = nullptr;
        }
        const std::pair<int, int> key { k_run, mode };
        if (im.last_feed_key != key) {
            if (!ggml_gallocr_reserve(im.ga_feed, gr.gf)) { im.err = "DSpark graph reserve failed"; return false; }
            im.last_feed_key = key;
        }
        if (!ggml_gallocr_alloc_graph(im.ga_feed, gr.gf)) { im.err = "DSpark graph allocation failed"; return false; }
    }
    if (draft) {
        if (ggml_backend_graph_compute_async(im.be, gr.gf) != GGML_STATUS_SUCCESS) { im.err = "DSpark graph compute failed"; return false; }
        ggml_backend_tensor_get_async(im.be, gr.out_ids, im.h_ids, 0, (size_t) im.OUT_BS * 4);
        ggml_backend_tensor_get_async(im.be, gr.out_conf, im.h_conf, 0, (size_t) im.OUT_BS * 4);
        ggml_backend_synchronize(im.be);
        std::memcpy(ids, im.h_ids, (size_t) im.OUT_BS * 4);
        std::memcpy(conf, im.h_conf, (size_t) im.OUT_BS * 4);
        for (int64_t i = im.OUT_BS; i < im.BS; ++i) { ids[i] = 0; conf[i] = NEG_INF; }
    } else {
        if (ggml_backend_graph_compute(im.be, gr.gf) != GGML_STATUS_SUCCESS) { im.err = "DSpark graph compute failed"; return false; }
    }
    if (!gr.rids.empty()) {
        if (im.counts.empty()) im.counts.assign(gr.rids.size(), std::vector<int64_t>((size_t) im.NE, 0));
        for (size_t b = 0; b < gr.rids.size(); ++b) {
            std::vector<int32_t> v((size_t) ggml_nelements(gr.rids[b]));
            ggml_backend_tensor_get(gr.rids[b], v.data(), 0, v.size() * 4);
            for (int32_t x : v) if (x >= 0 && x < im.NE) ++im.counts[b][(size_t) x];
        }
    }
    im.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
