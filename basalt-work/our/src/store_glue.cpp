// our/src/store_glue.cpp - 把 ExpertStore 编进来（所有实现都是 header-inline）
#include "ours_store/store.hpp"

namespace ours {
// 强制实例化一次，确保 store.hpp 里每个成员函数都被编译器检查
void store_glue_anchor() {}
}  // namespace ours