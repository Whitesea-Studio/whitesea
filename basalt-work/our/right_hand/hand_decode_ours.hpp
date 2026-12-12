// ===========================================================================
//  hand_decode.hpp —— 右手（输出）
//
//  完成标准（主人 2026-12-10 定的原话）：
//    「这个功能在这个部分能实现，唯一需要对外联系的就是输入和输出，还有开关」
//
//  所以这个类对外只有三样东西：
//    ① 输入：tokens + 位置
//    ② 输出：生成的 tokens
//    ③ 开关：enabled()
//  别的全部在内部：加载权重、建 KV、attention、路由、专家调度、读盘、线程池。
//  外面的人不需要知道它里面有什么，也碰不到。
//
//  ── 它是怎么来的 ──────────────────────────────────────────────────────
//  2026-12-10 06:11，hand-test.exe（CMake 编）跑通 20 token / 9.30 t/s。
//  那个程序是整段抄的 ds4_main.cpp（2888 行），能跑但「核心调不动它，只能启动它」。
//  这个类就是把那段「加载 + 喂 prompt + 逐步生成」抽出来，包成一个黑盒。
//
//  抽出来的只有三段（其余 serve/score/profile 那些一律不要）：
//    open()  : Options 填充 -> m.load()
//    run()   : m.begin_request() -> m.feed() 分窗 -> m.sample() -> m.step() 循环
//    close() : 析构
//
//  ── 关键约束（都是踩过的坑）──────────────────────────────────────────
//  · 不要调 m.reset()：里面 cudaMemsetAsync(l.win,...)，某些层 l.win 没分配 -> 空指针
//  · feed 的 logits_rows，最后一个窗口要传 1
//  · tp 保持默认 2，让 load() 内部按卡数自己改
//  · 必须用 CMake 编（跟 ds4_model.cu 同一个编译器），手敲 cl 会 ABI 不一致直接崩
//
//  ── 回退 ──────────────────────────────────────────────────────────────
//  · enabled() 读环境变量 OURS_HAND，没设或设为 0 时整条路不启用
//  · 调用方拿到 false 就走原来的路（Basalt 自己的 decode），什么都不受影响
//  · 这个类不碰任何现有代码，是纯新增
// ===========================================================================

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hand_geo.hpp"

namespace ours {

// 一次调用的结果：除了成败和 token，只额外给两样东西。
// 它们不是"对外联系"，是给日志/计时看的，调用方可以完全不读。
struct HandDecodeStats {
    double load_ms = 0.0;      // open() 花了多久
    double prompt_ms = 0.0;    // 喂 prompt 花了多久
    double decode_ms = 0.0;    // 生成花了多久
    int    n_prompt = 0;
    int    n_decoded = 0;
};

class HandDecode {
public:
    HandDecode();
    ~HandDecode();

    HandDecode(const HandDecode&) = delete;
    HandDecode& operator=(const HandDecode&) = delete;

    // ---- 开关 ----------------------------------------------------------
    // 读环境变量 OURS_HAND：空 / "0" -> false，其它 -> true。
    // 每次调用都重读，这样同一进程里能临时开关（不用重启）。
    static bool enabled();

    // ---- 打开 ----------------------------------------------------------
    // pack         : 模型包路径（那个 .basalt 目录，含 engram.bin / expert-profile.bin）
    // max_context  : KV 窗口上限
    // profile      : 专家热度文件；传空字符串 = `pack/expert-profile.bin`
    // 成功返回 true。失败时 err 里是原因，对象保持"未打开"状态，可以再调一次。
    bool open(const std::string& pack,
              int max_context,
              const std::string& profile,
              std::string& err);

    // ---- 跑 ------------------------------------------------------------
    // in / n_in     : 这个 token 序列（第一次调用时是整个 prompt 的 token）
    // n_out         : 想生成几个 token
    // out           : 输出，只有生成的 token，不含输入的 prompt
    //
    // 语义：喂 in -> 生成 n_out 个。
    //   n_out == 0 时只做注入（prefill），不生成，用于"先把 prompt 算进 KV"。
    bool run(const int32_t* in, int n_in, int n_out,
             std::vector<int>& out, std::string& err);

    // ---- 带着现成的 KV 进来（左手注入的成果）------------------------
    // blob : 中性格式的 KV（由 HandPrefill::produce_neutral_kv 产出）
    // n_pos: 这份 KV 覆盖多少个位置
    //
    // 语义：不自己读 prompt，直接从这份 KV 接着生成。
    // 内部把它拼成 Strata 的 slot 格式，再调 Model::slot_load。
    //
    // 为什么能拼：两边底层编码一致（FP4 压缩 KV 288 字节/行、FP4p index 80 字节/行），
    // 差的是 Strata 多存「窗口环」和「压缩器 partial group」——
    //   · pos % ratio == 0 时 partial 是空的，补零即可
    //   · 窗口环补零（模型的 sliding_window 只有 128，真实用到的那 128 个位置后续补算）
    /// 把当前状态按 Strata 自己的 slot 格式导出来（调试用：和手拼的 slot 做字节对比）

    /// [ours 2026-12-11] 视觉：把一张 RGB 图编成 span（BF16，每位置 dim 个值）。
    /// 只是转发到 Model::encode_image，不动上游。
    ///   rgb    : width*height*3 字节，行主序，RGB
    ///   span   : 输出，size = n_positions * dim
    /// 返回 false 说明视觉塔没加载（或图片尺寸不合规）。
    bool encode_image_ours(const uint8_t* rgb, int width, int height,
                           std::vector<uint16_t>& span, std::string& err);

    /// 视觉塔起来了没有（image_token() >= 0 就是起来了）
    int image_token_ours() const;


    bool enter_with_kv(const uint8_t* blob, size_t bytes, int64_t n_pos,
                       const int32_t* tokens, int n_tokens, std::string& err);

    // ---- 关闭 ----------------------------------------------------------
    // 释放模型与所有内部资源。对象可以再 open() 一次。
    void close();

    // [2026-12-12] Write the store's learned expert heat to the profile file.  close() destroys the
    // Model and with it the store, so this has to be called while the model is still open.
    void save_profile();

    bool is_open() const;
    // [ours 2026-12-12] 核心要拿形状（写 KV 的头、算 vocab 大小），open 之后才有值
    int dim() const;
    int vocab() const;

    // ---- 只读的形状（调用方拼 buffer 用，不算"对外联系"）------------

    // ---- 上一次调用的计时（可完全不读）--------------------------------

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// 全局单例：一只右手。同一时刻只能有一只，因为显存/内存只够一份。
HandDecode& hand_decode();

}  // namespace ours
