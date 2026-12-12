// our/include/prefetch_ours.hpp
// 预取：算第 L 层时，提前把第 L+1 层要用的专家读进来

#pragma once

#include <cstdint>

namespace ours {

struct PrefetchStats {
    int64_t queued = 0;     // 总共塞进来多少
    int64_t done = 0;       // 后台读完多少
    int64_t dropped = 0;    // 队列满了丢掉的
    int64_t pending = 0;    // 现在队列里还有几个
};

// 起后台线程。幂等。
bool prefetch_start();
void prefetch_stop();

// 塞一个要预取的专家。队列满了丢最老的（保证新的能进去）。
void prefetch_add(int32_t layer, int32_t expert);

// 清空队列（换 prompt / 换阶段时用）
void prefetch_clear();

PrefetchStats prefetch_stats();

}  // namespace ours
