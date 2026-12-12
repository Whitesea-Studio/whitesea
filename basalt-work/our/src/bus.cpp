// our/src/bus.cpp
// 总线的空实现（步 0）。
//
// 这一版只做三件事：记账、报数、开关。
// 不搬数据、不碰显存、不改任何现有路径。
//
// 为什么要单独一个 .cpp：bus.hpp 不引 <windows.h>，但报数那一侧以后要接
// Whitesea 的日志（它也未必干净），放独立 TU 里省得踩宏污染。

#include "bus.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ours {

namespace {

// 环境变量开关。值 "0" / 空 / 未设置 都算关。
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    return true;
}

}  // namespace

bool Bus::enabled() {
    // 不缓存：改环境变量立刻生效（跟 ours::parts() 一个约定）
    return env_on("OURS_BUS");
}

Bus& bus() {
    static Bus g;
    return g;
}

// ---- 1. 交棒 ---------------------------------------------------------

void Bus::hand_to_decode(uint64_t at_token) {
    if (!enabled()) return;
    last_.from = side_;
    last_.to = BusSide::kDecode;
    last_.at_token = at_token;
    side_ = BusSide::kDecode;
    std::fprintf(stderr, "ds4: [bus] hand prefill -> decode at token %llu\n",
                 (unsigned long long) at_token);
}

void Bus::hand_to_prefill(uint64_t at_token) {
    if (!enabled()) return;
    last_.from = side_;
    last_.to = BusSide::kPrefill;
    last_.at_token = at_token;
    side_ = BusSide::kPrefill;
    std::fprintf(stderr, "ds4: [bus] hand decode -> prefill at token %llu\n",
                 (unsigned long long) at_token);
}

// ---- 2. 取专家 -------------------------------------------------------
// 步 0：仓库还没接上来，一律返回空。调用方看到空就走自己原来的路。

const uint8_t* Bus::expert(int layer, int e) {
    (void) layer;
    (void) e;
    return nullptr;
}

void Bus::pin(int layer, int e) {
    (void) layer;
    (void) e;
}

void Bus::unpin(int layer, int e) {
    (void) layer;
    (void) e;
}

// ---- 3. 借显存 -------------------------------------------------------
// 步 0：没有人真借，所以永远借不到 → 调用方降级到原路，安全。

bool Bus::borrow_vram(size_t bytes) {
    if (!enabled()) return false;
    std::fprintf(stderr, "ds4: [bus] borrow_vram(%zu) refused (step 0: no lender yet)\n", bytes);
    return false;
}

void Bus::return_vram() {
    if (!enabled()) return;
    if (vram_borrowed_ != 0)
        std::fprintf(stderr, "ds4: [bus] vram returned (%zu bytes)\n", vram_borrowed_);
    vram_borrowed_ = 0;
}

// ---- 4. 统一报数 -----------------------------------------------------

void Bus::stat(const char* tag, long long v) {
    if (!enabled()) return;
    std::fprintf(stderr, "ds4: [bus] %s = %lld\n", tag != nullptr ? tag : "?", v);
}

void Bus::stat(const char* tag, const char* s) {
    if (!enabled()) return;
    std::fprintf(stderr, "ds4: [bus] %s = %s\n", tag != nullptr ? tag : "?", s != nullptr ? s : "(null)");
}

}  // namespace ours
