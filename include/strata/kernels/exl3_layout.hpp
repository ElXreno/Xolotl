#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kExl3TypeBase = 200;
inline constexpr int kExl3HalfBase = 208;
inline constexpr int kExl3TypeMin = 201;
inline constexpr int kExl3TypeMax = 215;
inline constexpr int kExl3CodebookMul1 = 2;
inline constexpr uint8_t kExl3PackFlagK2 = 1u;

inline constexpr bool is_exl3_type(int t) noexcept {
    return t >= kExl3TypeMin && t <= kExl3TypeMax;
}

inline constexpr int exl3_k2(int t) noexcept {
    if (t >= 201 && t <= 208) return 2 * (t - kExl3TypeBase);
    if (t >= 209 && t <= 215) return 2 * (t - kExl3HalfBase) + 1;
    return 0;
}

inline constexpr int exl3_bits(int t) noexcept {
    const int k2 = exl3_k2(t);
    return (k2 > 0 && (k2 & 1) == 0) ? (k2 / 2) : 0;
}

inline constexpr int exl3_type_for_k2(int k2) noexcept {
    if (k2 < 2 || k2 > 16) return -1;
    return (k2 & 1) ? (kExl3HalfBase + (k2 - 1) / 2) : (kExl3TypeBase + k2 / 2);
}

inline constexpr int exl3_type_for_bits(int k) noexcept {
    return (k >= 1 && k <= 8) ? (kExl3TypeBase + k) : -1;
}

inline constexpr size_t exl3_align256(size_t n) noexcept {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline constexpr size_t exl3_trellis_bytes_k2(int64_t k, int64_t n, int k2) noexcept {
    return static_cast<size_t>(k / 16) * static_cast<size_t>(n / 16) * 16u * static_cast<size_t>(k2);
}

inline constexpr size_t exl3_trellis_bytes(int64_t k, int64_t n, int bits) noexcept {
    return exl3_trellis_bytes_k2(k, n, 2 * bits);
}

struct Exl3MatLayout {
    size_t trellis = 0;
    size_t suh = 0;
    size_t svh = 0;
    size_t trellis_bytes = 0;
    size_t suh_bytes = 0;
    size_t svh_bytes = 0;
    size_t bytes = 0;
};

inline constexpr Exl3MatLayout exl3_mat_layout_k2(int64_t k, int64_t n, int k2, size_t base = 0) noexcept {
    Exl3MatLayout m;
    m.trellis_bytes = exl3_trellis_bytes_k2(k, n, k2);
    m.suh_bytes = static_cast<size_t>(k) * 2u;
    m.svh_bytes = static_cast<size_t>(n) * 2u;
    m.trellis = base;
    m.suh = base + exl3_align256(m.trellis_bytes);
    m.svh = m.suh + exl3_align256(m.suh_bytes);
    m.bytes = (m.svh - base) + exl3_align256(m.svh_bytes);
    return m;
}

inline constexpr Exl3MatLayout exl3_mat_layout(int64_t k, int64_t n, int bits, size_t base = 0) noexcept {
    return exl3_mat_layout_k2(k, n, 2 * bits, base);
}

struct Exl3ExpertLayout {
    int K[3] = {0, 0, 0};
    int K2[3] = {0, 0, 0};
    size_t trellis[3] = {0, 0, 0};
    size_t suh[3] = {0, 0, 0};
    size_t svh[3] = {0, 0, 0};
    size_t up_off = 0;
    size_t down_off = 0;
    size_t bytes = 0;
};

inline constexpr Exl3ExpertLayout exl3_expert_layout(int gate_type, int up_type, int down_type,
                                                     int64_t n_embd, int64_t n_ff) noexcept {
    Exl3ExpertLayout e;
    const int k2g = exl3_k2(gate_type);
    const int k2u = exl3_k2(up_type >= 0 ? up_type : gate_type);
    const int k2d = exl3_k2(down_type);
    e.K2[0] = k2g;
    e.K2[1] = k2u;
    e.K2[2] = k2d;
    e.K[0] = (k2g & 1) ? 0 : (k2g / 2);
    e.K[1] = (k2u & 1) ? 0 : (k2u / 2);
    e.K[2] = (k2d & 1) ? 0 : (k2d / 2);
    const Exl3MatLayout mg = exl3_mat_layout_k2(n_embd, n_ff, k2g, 0);
    e.up_off = mg.bytes;
    const Exl3MatLayout mu = exl3_mat_layout_k2(n_embd, n_ff, k2u, e.up_off);
    e.down_off = e.up_off + mu.bytes;
    const Exl3MatLayout md = exl3_mat_layout_k2(n_ff, n_embd, k2d, e.down_off);
    e.bytes = e.down_off + md.bytes;
    e.trellis[0] = mg.trellis; e.suh[0] = mg.suh; e.svh[0] = mg.svh;
    e.trellis[1] = mu.trellis; e.suh[1] = mu.suh; e.svh[1] = mu.svh;
    e.trellis[2] = md.trellis; e.suh[2] = md.suh; e.svh[2] = md.svh;
    return e;
}

inline constexpr char kExl3PackMagic[8] = {'X', 'O', 'L', '3', 'E', 'X', 'P', '1'};
inline constexpr uint32_t kExl3PackVersion = 1;

struct Exl3PackHeader {
    char magic[8];
    uint32_t version;
    uint32_t codebook;
    int64_t n_layers;
    int64_t n_experts;
    int64_t n_embd;
    int64_t n_ff;
    int64_t top_k;
    float swiglu_limit;
    uint32_t reserved;
    uint64_t table_off;
    uint64_t data_off;
};

struct Exl3PackEntry {
    uint64_t off;
    uint32_t bytes;
    uint8_t k_gate;
    uint8_t k_up;
    uint8_t k_down;
    uint8_t flags;
};

static_assert(sizeof(Exl3PackHeader) == 80, "Exl3PackHeader size");
static_assert(sizeof(Exl3PackEntry) == 16, "Exl3PackEntry size");

}  // namespace strata::kernels
