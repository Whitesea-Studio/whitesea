// ===========================================================================
//  channel.cpp —— 两个通道的实现
//
//  通道 = 核心和一只手之间的那条线。核心往通道里塞 Task，通道负责：
//    · 看那只手能不能用（ready）
//    · 把 Task 翻译成那只手能听懂的话，调它
//    · 把结果填回 Task（ok / err / ms / out_tokens）
//
//  为什么多这一层：核心只管「派给左还是派给右」，不用知道那只手里面
//  是 Whitesea 的还是我们自己的。将来换手只改通道，核心一行不动。
//
//  ── 两个通道分别接的是谁 ──────────────────────────────────────────────
//    LeftChannel  → ours::HandPrefill （第 1 天做的左手，注入，GPU，125.8 t/s）
//    RightChannel → ours::HandDecode  （更早做的右手，输出，CPU，10.05 t/s）
//
//  两只手现在都是「自己 open 一次」的形态。核心把 open 挪到自己这里之后，
//  通道只负责 submit —— 但第一版先让通道做薄封装，手仍然自己 open，
//  这样能最快验证「通道通不通」，不用同时改两处。
//  第二版再把 open 收上来（那一步要改 KV，见 core.cpp 的说明）。
// ===========================================================================

#include "core.hpp"

#include "hand_decode_ours.hpp"
#include "hand_prefill_ours.hpp"

#include <chrono>

namespace ours {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

// ---------------------------------------------------------------------------
//  左手通道：注入
// ---------------------------------------------------------------------------
class LeftChannel final : public Channel {
public:
    explicit LeftChannel(HandPrefill* hand) : hand_(hand) {}

    bool ready() const override { return hand_ != nullptr && hand_->is_open(); }

    ChannelState state() const override {
        if (!ready()) return ChannelState::Closed;
        return busy_ ? ChannelState::Busy : ChannelState::Idle;
    }

    bool submit(Task& t) override {
        if (!ready()) {
            t.err = "left channel: the hand is not open";
            return false;
        }
        if (t.kind != Task::Kind::Prefill) {
            t.err = "left channel: only prefill is dispatched here";
            return false;
        }
        const auto t0 = Clock::now();
        busy_ = true;
        // 左手要 total_tokens：引擎靠它判断远行可以停在哪一层，
        // 少了它就从 125.8 掉到 73.9（今晚实测）。
        t.ok = hand_->run(t.tokens, t.n_tokens, t.pos, t.total_tokens,
                          t.logits, t.n_logits, t.err);
        busy_ = false;
        t.ms = ms_since(t0);
        return t.ok;
    }

private:
    HandPrefill* hand_ = nullptr;
    bool busy_ = false;
};

// ---------------------------------------------------------------------------
//  右手通道：输出
// ---------------------------------------------------------------------------
class RightChannel final : public Channel {
public:
    explicit RightChannel(HandDecode* hand) : hand_(hand) {}

    bool ready() const override { return hand_ != nullptr && hand_->is_open(); }

    ChannelState state() const override {
        if (!ready()) return ChannelState::Closed;
        return busy_ ? ChannelState::Busy : ChannelState::Idle;
    }

    bool submit(Task& t) override {
        if (!ready()) {
            t.err = "right channel: the hand is not open";
            return false;
        }
        if (t.kind != Task::Kind::Decode) {
            t.err = "right channel: only decode is dispatched here";
            return false;
        }
        const auto t0 = Clock::now();
        busy_ = true;
        std::vector<int> got;
        t.ok = hand_->run(t.tokens, t.n_tokens, t.want_tokens, got, t.err);
        busy_ = false;
        t.ms = ms_since(t0);
        if (t.ok) {
            t.n_out = (int) got.size();
            for (int i = 0; i < t.n_out && t.out_tokens != nullptr && i < t.want_tokens; ++i)
                t.out_tokens[i] = got[(size_t) i];
        }
        return t.ok;
    }

private:
    HandDecode* hand_ = nullptr;
    bool busy_ = false;
};

// ---------------------------------------------------------------------------
//  造通道的工厂（core.cpp 用）
// ---------------------------------------------------------------------------
std::unique_ptr<Channel> make_left_channel(HandPrefill* h) {
    return std::make_unique<LeftChannel>(h);
}

std::unique_ptr<Channel> make_right_channel(HandDecode* h) {
    return std::make_unique<RightChannel>(h);
}

}  // namespace ours
