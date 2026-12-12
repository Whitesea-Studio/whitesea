// our/include/hand.hpp
// 两只手的接口（步 0：只有骨架，没有肉）。
//
// 左手 · 注入（prefill）
//   连 GPU。一次几千 token，专家临时搬上卡算完就扔。
//   来源：Whitesea 的 prefill，26~28 t/s，**不动它**。
//   这里只是给它一个「可以被总线调用」的外壳，实现直接转给 Whitesea 原来的路。
//
// 右手 · 输出（decode）
//   连 CPU。一次一个 token，专家常驻内存、CPU 算。
//   来源：Strata 的调度思路，**重写**，目标 5.67（现在 Whitesea 是 1.3）。
//   步 0：一个空壳，什么都不做，也不被调用。
//
// 两只手都不认识对方；它们只知道 Bus。
//
// 开关：OURS_BUS=1 才有意义。默认关，程序行为跟现在完全一样。

#pragma once

#include "bus.hpp"

#include <cstdint>

namespace ours {

// ---- KV 的抽象（核心实现，两只手只认这三个动作）------------------------
//
// 为什么做成函数指针而不是直接给结构体：
//   方案第三节定死「KV 在核心里，两只手直接读，不经过总线」。
//   但两只手又必须能读写 KV（左手填、右手读），所以给一个不透明的 impl
//   + 两个函数指针。手不知道 KV 是 FP8 还是 BF16、是分块还是连续，
//   核心想怎么改布局都不用动两只手。
//
// 目前核心还没写，所以 impl/put/get 都是 nullptr；哪只手拿到空的 kv，
// 就应该当作「核心里没有 KV」直接返回 ok=false（走原来的路）。
struct KvHandle {
    void* impl = nullptr;
    // 把第 pos 个位置、第 layer 层的 K/V 写进去（左手注入时用）
    bool (*put)(void* impl, int layer, int64_t pos, const float* k, const float* v) = nullptr;
    // 读第 pos 个位置、第 layer 层的 K/V（右手输出时用）
    bool (*get)(void* impl, int layer, int64_t pos, float* k, float* v) = nullptr;
};

// 两只手共同的输入：这一次要处理哪些 token
struct HandInput {
    const int32_t* tokens = nullptr;   // token id 数组
    int n_tokens = 0;                  // 几个（注入是几千，输出是 1）
    int64_t pos = 0;                   // 从第几个位置开始

    KvHandle kv;                       // 核心里那份 KV（可能为空）

    // 输出：最后那个位置的 logits。注入跑完要靠它采样第一个 token，
    // 所以它必须从注入那一步就接上，不能等输出。
    float* logits = nullptr;           // 调用方给的缓冲，长 vocab
    int n_logits = 0;                  // 缓冲能放几个（0 = 不要 logits）
};

// 一只手干完活的结果
struct HandResult {
    bool ok = false;
    int n_tokens = 0;      // 真正处理了几个
    double ms = 0.0;       // 花了多久
    bool has_logits = false;   // logits 有没有写进去
};

// ---- 左手 · 注入 -----------------------------------------------------
//
// 步 0：这一版不接管任何东西。run() 返回 ok=false，
//       调用方看到 false 就走 Whitesea 原来的 prefill。
class HandPrefill {
public:
    // 步 0 总是 false —— 还没接线，别让它抢活。
    HandResult run(const HandInput& in);

    // 这一轮注入占了多少显存（步 0：0）
    size_t vram_needed() const { return 0; }
};

// ---- 右手 · 输出 -----------------------------------------------------
//
// 步 0：一个空壳。run() 返回 ok=false，调用方走 Whitesea 原来的 decode。
// 步 1 开始往这里填 Strata 的三块逻辑（一次等待 / 专家调度 / IO）。
class HandDecode {
public:
    HandResult run(const HandInput& in);

    // 右手不碰显存（方案第二节：输出只用 CPU 和内存）
    size_t vram_needed() const { return 0; }
};

// 取两只手的实例（全局各一个）
HandPrefill& hand_prefill();
HandDecode& hand_decode();

}  // namespace ours
