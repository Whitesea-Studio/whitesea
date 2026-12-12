// [2026-12-12 01:26] restore_normal_io_priority 的补位实现
//
// 为什么有这个文件：
//   改名把 strata:: 换成 whitesea:: 之后，这个函数的实现跟着 ds4_main.cpp 一起
//   被 CMake 排除（ds4_main.cpp 有自己的 main，不能编进右手）。
//   于是 hand_main.cpp 调它时链接不上。
//
// 它做什么：把进程的 IO 优先级恢复成正常（本来是给 `--ple-io direct` 那种
// 「把盘怪到驱动器头上」的测量路径收尾用的）。**对推理结果没有任何影响**，
// 这里给个空实现，返回 0 表示「已经是正常了」。

#include <cstdio>

#include "whitesea/platform/io_priority.hpp"

namespace whitesea::platform {

int restore_normal_io_priority(std::FILE* log) {
    (void) log;
    return 0;
}

}  // namespace whitesea::platform
