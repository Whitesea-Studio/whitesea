// ===========================================================================
//  hand_prefill_ours.hpp —— 左手（注入 / prefill）
//
//  完成标准（主人 2026-12-10 定的原话）：
//    「这个功能在这个部分能实现，唯一需要对外联系的就是输入和输出，还有开关」
//
//  所以这个类对外只有三样东西：
//    ① 输入：tokens + 起始位置
//    ② 输出：KV 填好 + 最后位置的 logits
//    ③ 开关：enabled()
//  别的全部在内部：加载权重、建 KV、建算子、建 prefill、Engram、专家调度。
//  外面的人不需要知道它里面有什么，也碰不到。
//
//  ── 它跟右手是一对 ────────────────────────────────────────────────────
//  右手 ours::HandDecode（C:\merge\whitesea-ref\src\dsv41\hand_decode_ours.hpp）
//      run(tokens) -> 生成的 tokens        连 CPU，一次一个 token
//  左手 本文件
//      run(tokens) -> KV + logits          连 GPU，一次几千 token
//
//  ── 它是怎么来的 ──────────────────────────────────────────────────────
//  2026-12-11 00:45 定的做法：**不照抄 session.cpp 那 800 行初始化**，而是
//  内部持有一个 Whitesea 的 ModelSession，调它的 prefill_chunk()。
//  这样左手是薄壳（~200 行），而不是又造一遍 Whitesea。
//
//  为什么这样做不算偷懒：
//    · 「自足」的定义是「外面不用管它里面有什么」，不是「不用任何现成的代码」。
//    · 里面现在是 Whitesea 的 ModelSession；将来核心写完，换掉内部实现，
//      这个头文件一行不改，调用方也一行不改。
//    · 现在就能跑，能测出 122 t/s 那条已经验证过的路。
//
//  ── 关键约束（踩过的坑，别踩第二次）──────────────────────────────────
//  · 要用 --expert-cache 240：不限制的话 expert tier 会自动装到 20/层，
//    把卡占满，prompt workspace 就没地方了（那时会直接报 not enough memory）
//  · --kv-resident 1：让 KV 全走 pinned RAM。实测 8K / 128K 上下文都是 121 t/s，
//    这样上下文能开到 16 倍，显存一个字节不占
//  · prepatch：prefill 开始前要把 expert tier 的槽借出来（lend_all），
//    否则 workspace 差 62 MiB 就起不来
//
//  ── 回退 ──────────────────────────────────────────────────────────────
//  · enabled() 读环境变量 OURS_HAND_PREFILL，没设或设为 0 时整条路不启用
//  · 调用方拿到 false 就走 Whitesea 原来的 prefill，什么都不受影响
//  · 这个类不碰任何现有代码，是纯新增
// ===========================================================================

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ours {

// 一次注入的结果。除了成败，只额外给几样给日志/计时看的东西，
// 调用方可以完全不读。
struct HandPrefillStats {
    double load_ms = 0.0;      // open() 花了多久
    double prefill_ms = 0.0;   // 这次注入花了多久
    int    n_tokens = 0;       // 真正注入了几个 token
    double tps = 0.0;          // 注入速度（tokens/s），prefill_ms 为 0 时是 0
};

class HandPrefill {
public:
    HandPrefill();
    ~HandPrefill();

    HandPrefill(const HandPrefill&) = delete;
    HandPrefill& operator=(const HandPrefill&) = delete;

    // ---- 开关 ----------------------------------------------------------
    // 读环境变量 OURS_HAND_PREFILL：空 / "0" -> false，其它 -> true。
    // 每次调用都重读，这样同一进程里能临时开关（不用重启）。
    static bool enabled();

    // ---- 打开 ----------------------------------------------------------
    // pack         : 模型包路径（那个 .whitesea 文件）
    // max_context  : KV 窗口上限（128K 也行，KV 在内存里）
    // profile      : 专家热度文件；传空字符串 = 引擎自带的
    // 成功返回 true。失败时 err 里是原因，对象保持"未打开"状态，可以再调一次。
    bool open(const std::string& pack,
              int max_context,
              const std::string& profile,
              std::string& err);

    // ---- 跑 ------------------------------------------------------------
    // in / n_in   : 这次要注入的 token（一次可以几千个）
    // pos         : 从第几个位置开始（新会话是 0，接着上文就传已有的长度）
    // logits      : 输出缓冲，长 n_logits。注入跑完要拿最后位置的 logits 采样，
    //               所以它必须从这一步就接上。传 nullptr = 不要 logits
    // n_logits    : 缓冲能放几个（0 = 不要）
    //
    // 失败时 err 里是原因；KV 里已经算过的部分是有效的（下一段接着算就行）。
    // total_tokens：整个 prompt 一共有多少 token（不是这一次的 n_in）。
    // 引擎靠它判断哪些行是"远行"、可以提前停止上后面的层（prompt_skip）。
    // 填错了不会算错，只是会白算——填 pos+n_in 就是一次都不跳。
    bool run(const int32_t* in, int n_in, int64_t pos, int total_tokens,
             float* logits, int n_logits, std::string& err);

    // ---- 图片（视觉编码 → 注入）---------------------------------------
    // [2026-12-12] 视觉归核心：核心拿到一张图，调这两个就把它当成 prompt 的一部分。
    //   encode_image : 图片 -> n_rows 行 embedding（每行 dim 个 float），nx/ny 是格子
    //   prefill_embeddings : 把这 n_rows 行当 token 一样注入（图片行用 image bias，不进 n-gram）
    // 两步之间核心可以插文本 token：先 prefill 文字，再 encode+feed 图，再继续文字。
    bool encode_image(const uint8_t* data, size_t bytes,
                      std::vector<float>& rows, int& n_rows, int& nx, int& ny,
                      std::string& err);
    bool prefill_embeddings(const float* rows, int n_rows, int64_t pos, int nx, int ny,
                            std::string& err);

    // ---- 关闭 ----------------------------------------------------------
    // 释放模型与所有内部资源。对象可以再 open() 一次。
    void close();

    bool is_open() const;

    // ---- 只读的形状（调用方拼 buffer 用，不算"对外联系"）------------

    // ---- 上一次调用的计时（可完全不读）--------------------------------
    /// 产出中性格式的 KV（whale::kMagic 那一套）。
    /// 这是「左手只填 KV」的对外接口：prompt 进来、KV 出去，中间全包在里面。
    /// 空 vector 表示失败，err 里有原因。
    std::vector<uint8_t> produce_neutral_kv(int64_t positions, std::string& err);

    // 只读的形状与计时（调用方拼 buffer、打印用）
    int dim() const;
    int vocab() const;
    int context() const;
    const HandPrefillStats& stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;

    // [2026-12-12] 抓 KV 存进 kv_blob：run() 和 prefill_embeddings() 共用。
    // 必须是成员函数 —— Impl 是私有的，文件内的自由函数访问不到。
    // 注意：声明要放在 struct Impl 之后，否则参数类型还不存在。
    static void capture_kv_into(Impl& pi, int64_t positions);
};

// 全局单例：一只左手。同一时刻只能有一只，因为显存/内存只够一份。
HandPrefill& hand_prefill();

}  // namespace ours
