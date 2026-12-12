// our/src/lane_ours.cpp
// CPU lane：常驻线程 + 环形队列。
//
// 抄自 Strata 的 serve_lane()（ds4_model.cu:9387）：
//   设备写 req.seq → lane 自旋看到 → 算 → 写 resp.seq → 设备在需要处等。
//
// 但这一版先不接 forward，只把队列和线程跑通，验证它能稳定工作。

#include "lane_ours.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <functional>
#include <deque>

namespace ours {
namespace {

struct Lane {
    // 队列：设备写 req，lane 写 resp
    LaneReq reqs[kLaneRing];
    LaneResp resps[kLaneRing];
    std::atomic<unsigned> req_seq{kLaneRing + 1};   // 设备下次要用的 seq
    std::atomic<unsigned> done_seq{0};              // 已完成的 seq（连续）

    std::vector<std::thread> ths;
    unsigned taken = 0;
    unsigned published = 0;
    std::atomic<bool> quit{false};
    std::atomic<bool> live{false};

    std::mutex mu;
    std::condition_variable cv;

    LaneStats st;

    LaneCompute compute = nullptr;   // ExpertTier 注册的算法
    void* ctx = nullptr;
};

// lane 自己的线程数（主人：CPU 才 7%，没必要省）
constexpr int kLaneThreads = 6;   // 缓池：6 个专家 × 1 线程

Lane g;

// 自旋等待（跟 Strata 一样：先转，转够久再睡）
void relax_wait() {
    static const auto spin_ms = 250;
    static thread_local auto last = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) {
#ifdef _MSC_VER
        _mm_pause();
#else
        __builtin_ia32_pause();
#endif
        ++g.st.spins;
    }
    if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(spin_ms)) {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        last = std::chrono::steady_clock::now();
    }
}

// 一个 worker：从队列拿序号，算完写回答
void lane_worker(int id) {
    (void) id;
    for (;;) {
        unsigned next;
        {
            std::unique_lock<std::mutex> lk(g.mu);
            g.cv.wait(lk, [] { return g.quit.load() || g.taken < g.published; });
            if (g.quit.load() && g.taken >= g.published) return;
            next = g.taken + 1;
            ++g.taken;
        }
        const unsigned slot = next % kLaneRing;
        LaneReq& r = g.reqs[slot];
        // 等到设备把 req 填好（seq 匹配）
        while (r.seq != next && !g.quit.load()) relax_wait();
        if (g.quit.load()) return;

        LaneResp& rp = g.resps[slot];
        if (g.compute != nullptr) {
            // 真算：交给 ExpertTier 注册的算法。
            // 它返回 false（放弃）也要推进 seq，不然设备永远等下去。
            g.compute(g.ctx, r, rp);
        } else {
            // 没注册算法：只标记，验证队列用
            for (int t = 0; t < r.T && t < kLaneWin; ++t) rp.cpu[t] = 1;
        }
        rp.seq = next;

        {
            std::lock_guard<std::mutex> lk(g.mu);
            ++g.st.requests;
            ++g.st.layers;
        }
        g.done_seq.store(next, std::memory_order_release);
    }
}

}  // namespace

bool lane_start(LaneCompute compute, void* ctx) {
    if (g.live.load(std::memory_order_acquire)) return true;
    g.compute = compute;
    g.ctx = ctx;
    g.quit.store(false);
    g.live.store(true);
    g.req_seq.store(kLaneRing + 1);
    g.done_seq.store(0);
    g.st = LaneStats{};
    for (int i = 0; i < kLaneThreads; ++i) g.ths.emplace_back(lane_worker, i);
    return true;
}

void lane_stop() {
    if (!g.live.load(std::memory_order_acquire)) return;
    g.quit.store(true);
    for (auto& t : g.ths) if (t.joinable()) t.join();
    g.ths.clear();
    g.live.store(false);
}

int lane_publish(int layer, int T, int k, const int ids[][kLanePicks],
                 const float w[][kLanePicks], const float x[][kLaneDim], unsigned seq) {
    if (!g.live.load(std::memory_order_acquire)) return -1;
    const int slot = (int) (seq % kLaneRing);
    LaneReq& r = g.reqs[slot];
    r.layer = layer;
    r.T = T > kLaneWin ? kLaneWin : T;
    r.k = k > kLanePicks ? kLanePicks : k;
    for (int t = 0; t < r.T; ++t) {
        for (int i = 0; i < r.k; ++i) {
            r.ids[t][i] = ids[t][i];
            r.w[t][i] = w[t][i];
        }
        for (int d = 0; d < kLaneDim; ++d) r.x[t][d] = x[t][d];
    }
    // 最后写 seq：这是「发布」动作，lane 看到 seq 才会动
    std::atomic_thread_fence(std::memory_order_release);
    r.seq = seq;
    {
        std::lock_guard<std::mutex> lk(g.mu);
        g.published = seq;
        g.cv.notify_one();
    }
    return slot;
}

bool lane_wait(unsigned seq, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (g.done_seq.load(std::memory_order_acquire) < seq) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        relax_wait();
    }
    return true;
}

LaneReq* lane_take() { return nullptr; }   // 由常驻线程用，外部不需要
void lane_answer(LaneReq*) {}

LaneStats lane_stats() {
    LaneStats s = g.st;
    return s;
}

}  // namespace ours
