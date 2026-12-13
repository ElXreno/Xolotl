#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct ggml_context;
struct ggml_tensor;

struct Ds41DSparkExl3Header {
    char magic[8];
    uint32_t version;
    uint32_t n_blocks;
    uint32_t n_experts;
    uint32_t n_embd;
    uint32_t n_ff;
    float swiglu_limit;
    uint64_t gate_w_off;
    uint64_t gate_b_off;
    uint64_t table_off;
    uint64_t data_off;
    uint64_t data_bytes;
};

struct Ds41DSparkExl3Entry {
    uint64_t rel_off;
    uint32_t bytes;
    uint16_t k2_gate;
    uint16_t k2_up;
    uint16_t k2_down;
    uint16_t flags;
    uint32_t reserved;
};

static_assert(sizeof(Ds41DSparkExl3Header) == 72, "Ds41DSparkExl3Header size");
static_assert(sizeof(Ds41DSparkExl3Entry) == 24, "Ds41DSparkExl3Entry size");

class Ds41DSparkExl3 {
public:
    Ds41DSparkExl3();
    ~Ds41DSparkExl3();

    bool load(const std::string & path, int cuda_device, int max_bs, int nu, float swiglu_limit, std::string & err);
    size_t device_bytes() const;
    int n_experts() const;
    const uint16_t * gate_weight_f16(int b) const;
    const float * gate_bias_f32(int b) const;
    ggml_tensor * build_moe(ggml_context * c, int b, ggml_tensor * fn, ggml_tensor * ids, ggml_tensor * wts);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
