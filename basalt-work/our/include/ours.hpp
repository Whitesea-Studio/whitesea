// our/include/ours.hpp
// 我们自己的部件开关。
//
// 原来这里还有一套 LFU 缓存（lfu_init / lfu_lookup / ...），
// 2026-12-08 20:33 删掉了 —— 它跟 store_ours.cpp 功能重复，
// 两套并存会在意想不到的地方触发 bug。
// 旧的实现留了一份参考：our/旧LFU实现-参考.md

#pragma once

namespace ours {

// 部件开关：环境变量 OURS_XXX=1/true/on 打开
struct Parts {
    bool lfu_ram_cache = false;   // OURS_LFU      RAM 缓存（现在由 store_ours 实现）
    bool pooled_threads = false;  // OURS_POOL     常驻线程池
    bool prefetch = false;        // OURS_PREFETCH 预取
    bool pd_bridge = false;       // OURS_PD       PD 分离桥
};

// 读一次环境变量，构造部件开关。每次调用都重新读，所以改环境变量能生效。
Parts parts();

}  // namespace ours
