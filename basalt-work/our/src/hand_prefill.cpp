// our/src/hand_prefill.cpp
// 左手 · 注入 —— 步 0 的空实现。
//
// 它现在什么都不做，只报一句「我这只空手被叫到了」。
// 这样接上去之后能立刻验证：总线通不通、谁在什么时候叫谁。
// 真正的注入仍然由 Whitesea 原来的 prefill 走（26~28 t/s，不动）。
//
// [2026-12-10] 接口补了 kv / logits 两样东西（见 hand.hpp 的 KvHandle）。
//   · kv 为空  -> 说明核心还没接 KV，这一版照旧返回 ok=false，走 Whitesea 原路。
//   · logits   -> 注入跑完要拿它采样第一个 token，所以从注入这一步就得接上；
//                 步 0 不写它，has_logits 保持 false。

#include "hand.hpp"

#include <chrono>
#include <cstdio>

namespace ours {

HandResult HandPrefill::run(const HandInput& in) {
    HandResult r;
    // 步 0：不接管。ok=false 是对调用方的约定 —— 走原来的路。
    r.ok = false;
    r.n_tokens = 0;
    r.ms = 0.0;
    r.has_logits = false;

    if (!Bus::enabled()) return r;

    const auto t0 = std::chrono::steady_clock::now();
    (void) t0;

    // 核心没给 KV 的时候，这只手拿什么都不做 —— 这是它必须尊重的边界：
    // 没有 KV 就写不进去，硬跑只会把上下文写坏（对应 hand.hpp 里 KvHandle 的说明）。
    const char* kv_state = (in.kv.impl != nullptr && in.kv.put != nullptr) ? "wired" : "not wired";

    std::fprintf(stderr,
                 "ds4: [hand] prefill called with %d tokens at pos %lld "
                 "(step 0: not taking over; kv=%s, logits=%s)\n",
                 in.n_tokens, (long long) in.pos, kv_state,
                 (in.logits != nullptr && in.n_logits > 0) ? "asked" : "none");
    return r;
}

HandPrefill& hand_prefill() {
    static HandPrefill g;
    return g;
}

}  // namespace ours
