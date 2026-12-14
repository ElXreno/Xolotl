#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Ds41DFly2Config {
    ggml_backend_t backend = nullptr;
    std::string sidecar;
    std::string exl3_pack;
    std::string main_gguf;
    ggml_tensor * shared_head = nullptr;
    ggml_tensor * shared_out_norm = nullptr;
    int cuda_device = -1;
};

struct Ds41DFly2Ctx {
    ggml_tensor * raw[3] = { nullptr, nullptr, nullptr };
    ggml_tensor * comp[3] = { nullptr, nullptr, nullptr };
    const int32_t * sel[3] = { nullptr, nullptr, nullptr };
    const float * selm[3] = { nullptr, nullptr, nullptr };
    const int32_t * d_sel[3] = { nullptr, nullptr, nullptr };
    const float * d_selm[3] = { nullptr, nullptr, nullptr };
    int K[3] = { 0, 0, 0 };
    const float * x = nullptr;
    const float * pre = nullptr;
    const float * d_x = nullptr;
    const float * d_pre = nullptr;
};

class Ds41DFly2 {
public:
    struct Impl;
    Ds41DFly2();
    ~Ds41DFly2();
    bool init(const Ds41DFly2Config & cfg, std::string & err);
    const std::vector<int> & target_layers() const;
    int n_draft() const;
    bool draft(const Ds41DFly2Ctx & c, int a, int anchor, int prev, int depth, int * ids, float * prob = nullptr);
    void set_sampling(float temp, uint64_t seed);
    bool draft_q(int i, std::vector<float> & q) const;
    int64_t vocab() const;
    double last_ms() const;
    double last_main_ms() const;
    size_t weight_bytes() const;
    const std::string & last_error() const;
private:
    std::unique_ptr<Impl> p_;
};
