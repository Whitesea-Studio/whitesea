// hand_switch.hpp —— 环境变量开关的统一读法
// ============================================================================
// 为什么有这个文件
// ----------------------------------------------------------------------------
// 之前左手 / 右手 / 核心各写了一份「环境变量是不是开着」的判断，三份语义相同
// 但写法不同：
//
//   左手：if (v == nullptr || *v == '\0') return false;
//         return !(v[0] == '0' && v[1] == '\0');
//
//   右手：if (v == nullptr || v[0] == '\0') return false;
//         if (strcmp(v, "0") == 0) return false;
//         return true;
//
//   核心：return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
//
// 三种写法结果一样（"0" = 关，其它非空 = 开），但：
//   - 加一个新开关就得再抄一遍这个绕逻辑
//   - 三份里改错一份，行为就不一致（而且不报错）
//   - 排查时看到三种写法，会怀疑它们真的等价
//
// 所以收到这里，一句话能看懂。
// ============================================================================
#ifndef OURS_HAND_SWITCH_HPP
#define OURS_HAND_SWITCH_HPP

#include <cstdlib>

namespace ours {

/// 环境变量开关：存在、非空、且不是 "0" → 开。
///   OURS_CORE=1       开
///   OURS_CORE=yes     开（任何非 "0" 的字符串都算开）
///   OURS_CORE=0       关（唯一明确的关）
///   OURS_CORE=（空）   关
///   不设              关
inline bool env_switch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    // 只有单个字符 '0' 是明确的「关」，避免 atoi("abc")==0 那种歧义
    return !(v[0] == '0' && v[1] == '\0');
}

}  // namespace ours

#endif   // OURS_HAND_SWITCH_HPP
