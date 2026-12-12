// our/src/prefetch_ours.cpp
// 预取：算第 L 层时，提前把第 L+1 层要用的专家读进来
//
// 拆自 Strata 的 ds4_store.hpp 里的 pf_q / pf_th / pf_cv：
//   主线程把「要预取的专家」塞进队列，后台线程慢慢读。
//
// 为什么有用：
//   读盘是 I/O，算专家是 CPU。
//   两者能重叠 —— 算这层的时候，下一层的专家已经在读了。
//   Strata 靠这个把「等 I/O」的时间吃掉一部分。
//
// 这一版只做「队列 + 线程」。谁往里塞、读进来放哪，等接线时再定。

#include "prefetch_ours.hpp"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace ours {
namespace {

struct Item {
    int32_t layer = -1;
    int32_t expert = -1;
};

struct Pf {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Item> q;
    std::thread th;
    bool quit = false;
    bool live = false;

    // 统计
    int64_t queued = 0;
    int64_t done = 0;
    int64_t dropped = 0;   // 队列满了丢掉的
};

Pf g_pf;

// 队列上限：太多会占内存，太少来不及
constexpr size_t kMaxQueue = 256;

// 后台线程的主循环
void worker() {
    for (;;) {
        Item it;
        {
            std::unique_lock<std::mutex> lk(g_pf.mu);
            g_pf.cv.wait(lk, [] { return g_pf.quit || !g_pf.q.empty(); });
            if (g_pf.quit && g_pf.q.empty()) return;
            it = g_pf.q.front();
            g_pf.q.pop_front();
        }
        // 这里本该真的去读盘，但读盘的接口在 Whitesea 那边（blob_of），
        // 等接线时接上。现在只把队列跑通。
        ++g_pf.done;
    }
}

}  // namespace

bool prefetch_start() {
    std::lock_guard<std::mutex> g(g_pf.mu);
    if (g_pf.live) return true;
    g_pf.quit = false;
    g_pf.q.clear();
    g_pf.queued = g_pf.done = g_pf.dropped = 0;
    g_pf.th = std::thread(worker);
    g_pf.live = true;
    return true;
}

void prefetch_stop() {
    {
        std::lock_guard<std::mutex> g(g_pf.mu);
        if (!g_pf.live) return;
        g_pf.quit = true;
    }
    g_pf.cv.notify_all();
    if (g_pf.th.joinable()) g_pf.th.join();
    std::lock_guard<std::mutex> g(g_pf.mu);
    g_pf.live = false;
    g_pf.q.clear();
}

// 塞一个要预取的专家。队列满了就丢最老的。
void prefetch_add(int32_t layer, int32_t expert) {
    std::lock_guard<std::mutex> g(g_pf.mu);
    if (!g_pf.live) return;
    if (g_pf.q.size() >= kMaxQueue) {
        g_pf.q.pop_front();
        ++g_pf.dropped;
    }
    g_pf.q.push_back(Item{layer, expert});
    ++g_pf.queued;
    g_pf.cv.notify_one();
}

// 清空队列（换 prompt 或换阶段时用）
void prefetch_clear() {
    std::lock_guard<std::mutex> g(g_pf.mu);
    g_pf.q.clear();
}

PrefetchStats prefetch_stats() {
    std::lock_guard<std::mutex> g(g_pf.mu);
    PrefetchStats out;
    out.queued = g_pf.queued;
    out.done = g_pf.done;
    out.dropped = g_pf.dropped;
    out.pending = (int64_t) g_pf.q.size();
    return out;
}

}  // namespace ours
