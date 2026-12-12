// our/include/whale_kv.hpp
// 中性 KV 格式：左手（Whitesea）和右手（Whitesea）都对齐它，谁都不塞进谁。
//
// 为什么要有这个：
//   两边是同源架构（DeepSeek V4.1 的 MLA + 滑动窗口 + 压缩 KV），但容器不同 ——
//     Whitesea  std::vector<ConversationKv>，每层一个结构体，k / v / k_scale / v_scale / pooled 分块
//     Whitesea  std::vector<uint8_t>，带 magic + identity 的裸流，每层铺满 4096 的窗口环
//   直接 memcpy 不行（结构不同），直接互相塞也不行（一边要多存 20 倍）。
//
// 这个格式的原则：
//   1) **按实际位置数存**，不按固定环存 —— 202 个 token 就存 202 行，不铺 4096
//   2) **每块的字节数写死在头里**，不靠任何一方的公式推 —— 谁读谁照着 len 跳
//   3) 大小端固定小端，float 只出现在 header 里，body 全是原始字节
//
// 用法：
//   左手  save_cells() → to_neutral() → std::vector<uint8_t>（就是核心持有的那份）
//   右手  from_neutral() → 它自己的布局 → slot_load
//
// 作者备注（2026-12-11 03:17）：
//   实测左手 200 token 的 KV = 4 层 / 0.177 MB / cells=202 → 约 184 字节每位置每层。
//   注意只有 4 层有窗口（其余是 MLA 压缩的），这不是 bug，是 V4.1 的混合架构。

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace whale {

// 一层的布局。字节数由产出方填写，消费方照着跳，不做任何假设。
struct LayerKvView {
    int32_t  kind = 0;          // 0: 只有窗口环   1: 窗口环 + 压缩 KV
    int32_t  ratio = 0;         // 压缩比（kind==1 时有效，0 表示未知）
    uint64_t k_bytes = 0;       // 窗口 K 的原始字节
    uint64_t v_bytes = 0;       // 窗口 V
    uint64_t k_scale_bytes = 0; // K 的 scale（FP8 时是 UE8M0，可能为 0）
    uint64_t v_scale_bytes = 0;
    uint64_t pooled_bytes = 0;  // Whitesea 特有的池化行（Whitesea 没有，填 0）
    uint64_t ckv_bytes = 0;     // 压缩 KV（kind==1；Whitesea 的 c_kv 层）
    uint64_t ik_bytes = 0;      // index keys（kind==1）

    uint64_t body_bytes() const {
        return k_bytes + v_bytes + k_scale_bytes + v_scale_bytes +
               pooled_bytes + ckv_bytes + ik_bytes;
    }
};

struct Header {
    char     magic[8];      // "WHALEKV1"
    uint32_t version;       // 1
    uint32_t n_layers;      // 有多少层带 KV（可能 < 40）
    int64_t  n_tokens;      // 实际位置数
    int64_t  win;           // 窗口大小（4096），消费方要铺满时用
    int32_t  hd;            // 窗口 K 的维度（每位置每头）
    int32_t  ix_hd;         // index key 的维度
    int32_t  n_heads;
    int32_t  format_hint;   // 产出方自己的格式号，仅供调试
    uint64_t body_bytes;    // 所有层 body 之和
};

static constexpr char kMagic[8] = {'W', 'H', 'A', 'L', 'E', 'K', 'V', '1'};

// ---- 组装 ----

class Writer {
public:
    explicit Writer(const Header& h) : h_(h) {}

    // 开一层：只登记表项，数据走 put()
    void begin_layer(const LayerKvView& v) { layers_.push_back(v); }

    void put(const void* p, uint64_t n) {
        if (n == 0) return;
        const size_t at = body_.size();
        body_.resize(at + (size_t) n);
        std::memcpy(body_.data() + at, p, (size_t) n);
    }

    // 收口：布局固定成 [header][全部层表][body]
    //   （踩过：边写层表边写数据会让层 1 之后全错位 —— 自环验证抓到的）
    std::vector<uint8_t> finish() {
        uint64_t body = 0;
        for (const auto& v : layers_) body += v.body_bytes();
        h_.body_bytes = body;
        h_.n_layers = (uint32_t) layers_.size();

        const size_t hdr = sizeof(Header);
        const size_t tbl = layers_.size() * sizeof(LayerKvView);
        std::vector<uint8_t> out(hdr + tbl + body_.size());
        std::memcpy(out.data(), &h_, hdr);
        if (tbl) std::memcpy(out.data() + hdr, layers_.data(), tbl);
        if (!body_.empty()) std::memcpy(out.data() + hdr + tbl, body_.data(), body_.size());
        return out;
    }

private:
    Header h_;
    std::vector<LayerKvView> layers_;
    std::vector<uint8_t> body_;   // 只有数据，不含表
};

// ---- 解析 ----

struct Reader {
    Header h{};
    std::vector<LayerKvView> layers;
    const uint8_t* base = nullptr;   // 整块的首字节
    size_t total = 0;
    std::string err;

    bool open(const std::vector<uint8_t>& blob) {
        return open(blob.data(), blob.size());
    }

    bool open(const uint8_t* data, size_t n) {
        base = data;
        total = n;
        err.clear();
        if (n < sizeof(Header)) { err = "shorter than a header"; return false; }
        std::memcpy(&h, data, sizeof(Header));
        if (std::memcmp(h.magic, kMagic, 8) != 0) { err = "bad magic"; return false; }
        if (h.version != 1) { err = "unknown version"; return false; }

        size_t off = sizeof(Header);
        const size_t need = sizeof(Header) + (size_t) h.n_layers * sizeof(LayerKvView) + (size_t) h.body_bytes;
        if (n < need) { err = "truncated"; return false; }

        layers.resize(h.n_layers);
        for (uint32_t i = 0; i < h.n_layers; ++i) {
            if (off + sizeof(LayerKvView) > n) { err = "layer table truncated"; return false; }
            std::memcpy(&layers[i], data + off, sizeof(LayerKvView));
            off += sizeof(LayerKvView);
        }
        // body 起点 = 层表之后
        body_off_ = off;
        // 校验每层的字节数加起来 == body_bytes（早发现写坏）
        uint64_t sum = 0;
        for (const auto& v : layers) sum += v.body_bytes();
        if (sum != h.body_bytes) { err = "body size mismatch"; return false; }
        return true;
    }

    // 取第 i 层的某一块（只读视图，不拷贝）
    struct Slice { const uint8_t* p = nullptr; uint64_t n = 0; bool ok() const { return p != nullptr; } };

    Slice layer_block(uint32_t i, int which) const {
        if (i >= layers.size()) return {};
        size_t off = body_off_;
        for (uint32_t j = 0; j < i; ++j) off += (size_t) layers[j].body_bytes();
        const LayerKvView& v = layers[i];
        const uint64_t sizes[7] = {v.k_bytes, v.v_bytes, v.k_scale_bytes, v.v_scale_bytes,
                                   v.pooled_bytes, v.ckv_bytes, v.ik_bytes};
        for (int k = 0; k < which; ++k) off += (size_t) sizes[k];
        return {base + off, sizes[which]};
    }

private:
    size_t body_off_ = 0;
};

// 块序号，避免调用方记顺序
enum Block { kK = 0, kV, kKScale, kVScale, kPooled, kCkv, kIk };

}  // namespace whale
