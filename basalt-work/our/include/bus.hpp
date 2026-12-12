// our/include/bus.hpp
// 总线：两只手之间唯一的缝。
//
// 为什么要有这个东西（2026-12-09 主人定的「双手」结构）：
//   核心 CORE 提供数据（权重 / KV / 路由 / 专家仓库），它不认识「手」。
//   左手 = 注入（prefill），连 GPU，Whitesea 的，不动，26 t/s。
//   右手 = 输出（decode），连 CPU，从 Strata 重写，目标 5.67。
//   两只手互不认识，只能通过这里说话。同一时刻只有一只手在动。
//
// 三条硬边界（方案-双手-完整.md 第二节）：
//   1. 核心不认识手：核心只提供 kv/weights/router/store。
//   2. 两只手互不认识：不许直接调对方。
//   3. 同一时刻只有一只手在动：注入完交棒给输出，输出完交棒回注入。
//
// 这一版（步 0）只搭骨架：接口定死，实现全部为空，行为一点不改。
// 开关 OURS_BUS=1 才打开；默认关着，走 Whitesea 原来的路。
//
// 回退：把 OURS_BUS 去掉（或设 0），这份代码就完全不被调用。

#pragma once

#include <cstddef>
#include <cstdint>

namespace ours {

// 现在轮到哪只手
enum class BusSide {
    kNone = 0,      // 还没开始（启动后的初始态）
    kPrefill = 1,   // 左手 · 注入
    kDecode = 2,    // 右手 · 输出
};

// 一次交棒的结果：谁把棒子交给了谁
struct BusHandover {
    BusSide from = BusSide::kNone;
    BusSide to = BusSide::kNone;
    uint64_t at_token = 0;   // 交棒时的 token 位置（报数用）
};

// 总线。全局只有一个实例，用 bus() 取。
//
// 注意：这里的方法在步 0 全是「记账 + 报数」，不搬任何数据。
// 真正的实现在后面几步里填（步 2 接总线时才有数据流）。
class Bus {
public:
    // ---- 1. 交棒 -------------------------------------------------------
    // 注入完 → 输出开始。KV 已在核心里，这里不传任何数据。
    void hand_to_decode(uint64_t at_token);
    // 输出完 → 注入开始（下一轮对话）。
    void hand_to_prefill(uint64_t at_token);

    // 现在轮到谁
    BusSide side() const { return side_; }
    // 上一次交棒是什么样（没交过就是 kNone → kNone）
    BusHandover last() const { return last_; }

    // ---- 2. 取专家（两手策略不同）--------------------------------------
    // 左手要「一大批，算完就扔」；右手要「少数几个，留住」。
    // 步 0：返回 nullptr 表示「总线还没有仓库」，调用方据此走原来的路。
    const uint8_t* expert(int layer, int e);
    void pin(int layer, int e);     // 左手用完就 unpin
    void unpin(int layer, int e);

    // ---- 3. 借显存（8G 卡跑起来的关键）---------------------------------
    // 注入要工作区，输出不要。借不到就返回 false，调用方自己降级。
    // 步 0：永远返回 false（没有人真的借），所以调用方走原路，安全。
    bool borrow_vram(size_t bytes);
    void return_vram();

    // ---- 4. 统一报数 ----------------------------------------------------
    // 两边都往同一个出口报，格式前缀统一成 "[bus] "。
    // (没有用 ... 变参：步 0 只报整数和字符串两种，够用且不引入 <cstdarg>)
    void stat(const char* tag, long long v);
    void stat(const char* tag, const char* s);

    // ---- 开关 ----------------------------------------------------------
    // OURS_BUS=1/true/on 打开。每次调用都重读，改环境变量能生效。
    static bool enabled();

private:
    BusSide side_ = BusSide::kNone;
    BusHandover last_{};
    size_t vram_borrowed_ = 0;
};

// 全局唯一实例
Bus& bus();

}  // namespace ours
