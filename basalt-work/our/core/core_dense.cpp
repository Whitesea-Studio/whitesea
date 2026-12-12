// core_dense.cpp —— 核心唯一的 dense 表（2026-12-12）
//
// 开关：OURS_CORE_DENSE=1 才启用。不启用时两只手照旧各加载各的，行为和以前完全一样。

#include "core_dense.hpp"

#include <cstdlib>
#include <cstring>

namespace ours {

DenseTable& core_dense() {
    static DenseTable t;
    static bool inited = false;
    if (!inited) {
        inited = true;
        const char* v = std::getenv("OURS_CORE_DENSE");
        t.set_enabled(v != nullptr && *v != '0');
    }
    return t;
}

}  // namespace ours
