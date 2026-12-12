// our/include/lane_ours.hpp
// CPU lane：常驻线程 + 环形队列，仿 Strata 的 serve_lane。
//
// 为什么要有这个：
//   Whitesea 现在是「每层调用 pool 算 CPU 专家，层结束就等它算完」（CpuJoin 析构里 finish_cpu）。
//   40 层就等 40 次，这就是 decode 慢的主因。
//   Strata 的做法是：设备写队列，常驻线程算，设备只在真正要用结果的地方等。
//
// 这一版只做队列和线程本身，不改 forward。验证能跑通再接线。

#pragma once

#include <cstdint>

namespace ours {

// 环形槽数量（跟 Strata 一样 64）
constexpr int kLaneRing = 64;
// 一个请求最多几个 token（decode 是 1，窗口最多 8）
constexpr int kLaneWin = 8;
// 一个 token 最多几个专家（top_k）
constexpr int kLanePicks = 8;
// 向量维度上限
constexpr int kLaneDim = 8192;

// 设备 → CPU lane 的请求
struct LaneReq {
    unsigned seq;                      // 序号：设备写，lane 等它
    int layer;                         // 哪一层
    int T;                             // 几个 token
    int k;                             // 每 token 几个专家
    int ids[kLaneWin][kLanePicks];     // 专家 id
    float w[kLaneWin][kLanePicks];     // 权重
    float x[kLaneWin][kLaneDim];       // 输入（要去算的激活）
};

// CPU lane → 设备的回答
struct LaneResp {
    unsigned seq;                      // 序号：lane 写，设备等它
    int cpu[kLaneWin];                 // 每个 token 的 CPU 部分算好了没有
    float part[kLaneWin][kLaneDim];    // CPU 算出的加权和
};

struct LaneStats {
    int64_t requests = 0;    // 收到几个请求
    int64_t layers = 0;      // 算了几层
    int64_t waits = 0;       // 设备等了多久（微秒）
    int64_t spins = 0;       // 自旋了多少次
};

// 回调：真算一个请求的是什么。由 ExpertTier 注册。
// 返回 true 表示算好了，false 表示这单放弃（超时/取消）。
using LaneCompute = bool (*)(void* ctx, const LaneReq& req, LaneResp& resp);

// 起常驻线程。幂等。compute 为空时只记录不算（验证队列用）。
bool lane_start(LaneCompute compute = nullptr, void* ctx = nullptr);
void lane_stop();

// 设备侧：发一个请求，拿到它的槽位号（0..kLaneRing-1）。
// 同一个 seq 只能发一次。
int lane_publish(int layer, int T, int k, const int ids[][kLanePicks],
                 const float w[][kLanePicks], const float x[][kLaneDim], unsigned seq);

// 设备侧：等这个 seq 的结果（有超时，超时返回 false）。
bool lane_wait(unsigned seq, int timeout_ms);

// CPU lane 侧（由常驻线程调用）：拿一个待处理的请求，没有就返回 nullptr。
LaneReq* lane_take();
// 写回答并发布 seq。
void lane_answer(LaneReq* req);

LaneStats lane_stats();

}  // namespace ours
