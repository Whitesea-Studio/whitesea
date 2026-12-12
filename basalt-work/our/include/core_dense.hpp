// ===========================================================================
//  core_dense.hpp —— 核心持有的唯一一份 dense（2026-12-12）
// ===========================================================================
//
//  为什么要有这个：
//    左手（basalt）和右手（strata）本来各加载一份 dense（5.96 GB）。
//    8 GB 的卡装两份装不下，而且这本来就是同一批权重 —— 不该有两份。
//    所以由核心持有，两只手只拿指针、负责算。
//
//  怎么用：
//    核心在开两只手之前清空表；先开的那只手负责「填」，后开的那只手「命中」。
//    填的时候按引擎自己的逻辑决定放哪（显存 / page-locked 内存），
//    表只记结果，不改变策略。
//
//  为什么能共用：
//    两边读同一个 .basalt 包、同一份 tensors.txt，类型编号都是 GGUF 的枚举；
//    BF16→F32 的 widen 转换两边都做，且是精确无损的。所以同一名字指向的字节一致。
//
//  回退：
//    不设 OURS_CORE_DENSE=1 时，两边照旧各加载各的（表不启用）。
// ---------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ours {

// 一个张量在设备侧的样子。
struct CoreTensor {
    void*    ptr    = nullptr;   // 显存指针，或 page-locked 主机内存的设备映射地址
    uint64_t bytes  = 0;
    int32_t  type   = 0;         // GGUF 类型码（转换后的，比如 widen 过就是 F32=0）
    int32_t  device = 0;
};

class DenseTable {
public:
    bool  enabled() const { return enabled_; }
    void  set_enabled(bool on) { enabled_ = on; }

    void  clear() { t_.clear(); }
    size_t size() const { return t_.size(); }

    // 用「包内偏移」做 key，不用名字：
    // basalt 那边叫 blk.N.ffn_gate_inp.weight，strata 叫 layers.N.ffn.gate.weight，
    // 885 个张量逐个映射太脆；但两边读同一份 tensors.txt，offset 是同一个数。
    const CoreTensor* find(uint64_t offset) const {
        auto it = t_.find(offset);
        return it == t_.end() ? nullptr : &it->second;
    }

    // 登记：已存在就不覆盖（先到先得 —— 先开的那只手说了算）
    void put(uint64_t offset, const CoreTensor& v) {
        t_.emplace(offset, v);
    }

private:
    bool enabled_ = false;
    std::map<uint64_t, CoreTensor> t_;
};

DenseTable& core_dense();

}  // namespace ours
