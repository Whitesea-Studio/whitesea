// our/src/ours.cpp
// 部件开关。
//
// 原来这里有整套 LFU 缓存（173 行），2026-12-08 20:33 删掉了。
// 原因：跟 store_ours.cpp 功能重复，两套并存会打架。
// 旧实现留了参考：our/旧LFU实现-参考.md
//
// 现在这个文件只干一件事：读环境变量，告诉外面哪些部件开着。

#include "ours.hpp"

#include <cstdlib>

namespace ours {
namespace {

// 读一个布尔环境变量：OURS_XXX=0/off 算关，其他（含没设）算开。
// 默认开：服务是父子进程，环境变量不一定传得下去，所以反过来——显式关才关。
bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    if (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F') return false;
    if (v[0] == 'o' || v[0] == 'O') {   // off
        if (v[1] == 'f' || v[1] == 'F') return false;
    }
    return true;
}

}  // namespace

Parts parts() {
    Parts p;
    p.pooled_threads = env_flag("OURS_POOL", false);
    p.prefetch = env_flag("OURS_PREFETCH", false);
    p.pd_bridge = env_flag("OURS_PD", false);
    return p;
}

}  // namespace ours
