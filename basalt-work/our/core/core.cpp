// ===========================================================================
//  core.cpp —— 核心的实现（调度者）
//
//  ── 它干什么 ─────────────────────────────────────────────────────────
//  主人 2026-12-11 01:25：「核心是 2 个通道，一个通道连左手一个通道连右手。
//  核心给这 2 个模块分别指派任务，然后到核心整理再发出来。」
//
//  run() 就是这个「指派 → 收 → 整理 → 发」的完整循环：
//
//      prompt ──拆──▶ [Task Prefill] ──派──▶ 左手通道 ──▶ KV 填好
//                                                  │
//                                           (收：KV 在核心里)
//                                                  │
//                             ┌────────────────────┘
//                             ▼
//                       [Task Decode] ──派──▶ 右手通道 ──▶ 下一个 token
//                             │                              │
//                             └──────── 串起来 ◀─────────────┘
//                                        │
//                                     整理成 out
//
//  ── 这一版做到了什么 ─────────────────────────────────────────────────
//    · 两个通道接上了（左手 HandPrefill / 右手 HandDecode）
//    · run() 的拆-派-收-整理-发 循环写完了
//    · 左右手各自的开关、状态都通了
//
//  ── 这一版还没做到的（下一版）──────────────────────────────────────────
//    ① 模型只加载一次 —— 现在两只手各自 open（各 6 秒），各有一套 KV。
//       要收成一份，得先让两只手都接受「外部给的 ModelSession」，
//       那一步要动两只手的内部，不是核心单方面能改的。
//    ② logits 交接 —— 左手拿不到最后位置的 logits（引擎没有对外接口），
//       所以「注入完由核心采样第一个字」这条还没通。现在的做法是
//       把 prompt 直接交给右手，让它自己注入 + 生成（右手本来就支持）。
//       等 logits 能取出来，这里换成「左手注入 → 核心采样 → 右手接着跑」。
//    ③ 两个通道目前的 ready() 都要求手自己 open 过。第二版把 open 收上来。
//
//  这三条都写在下面 run() 的注释里，落到具体那一行。
//
//  ── 回退 ──────────────────────────────────────────────────────────────
//  · OURS_CORE 不设或设 0 -> enabled() 为 false，走原来的路，什么都不受影响
// ===========================================================================

#include "core.hpp"

// [2026-12-12] 视觉编码器：核心自己带一份，不走 session（那条要 expert tier）。
// 这里要先补一个类型别名再 include model_file.hpp：
//   include/whitesea/platform/mapped_file.hpp 用了 LockProgress，而它内部
//   #include "whitesea/platform/memory.hpp" 会解析到 src/dsv41_kernels/include 那份
//   精简版（include 路径里它排第一），精简版没有 LockProgress，于是报缺类型。
//   就地补上，不动两份上游头文件。
#include <cstdint>
#include <functional>
namespace whitesea::platform {
using LockProgress = std::function<void(uint64_t done)>;
}
#include "whitesea/core/model_file.hpp"
#include "whitesea/models/deepseek41/vision.hpp"
#include "whitesea/vision/mmproj.hpp"
#include "whitesea/vision/preprocess.hpp"

#include "hand_decode_ours.hpp"
#include "hand_prefill_ours.hpp"

#include "whitesea/log.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <windows.h>
#endif

namespace ours {

// channel.cpp 里的工厂
std::unique_ptr<Channel> make_left_channel(HandPrefill* h);
std::unique_ptr<Channel> make_right_channel(HandDecode* h);

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 一次注入最多喂多少个 token。跟引擎的 kMaxChunk 一致（16384）；
// 更大的 prompt 就分几段喂。这个数是今晚实测出来的：
// chunk 越大越快（4096→80 t/s，16384→125.8 t/s），但 16384 已经是
// 6 GiB 空闲显存能撑住的上限。
constexpr int kMaxChunkTokens = 16384;

}  // namespace

// ---------------------------------------------------------------------------
//  Impl
// ---------------------------------------------------------------------------
struct Core::Impl {
    std::unique_ptr<Channel> left;
    std::unique_ptr<Channel> right;

    bool open = false;
    int dim = 0;
    int vocab = 0;
    int context = 0;
    // [ours 2026-12-12] run() 里要重开右手，得记住 open() 给的这两个
    std::string pack;
    // [2026-12-12] 左手包路径也要记住：一段跑完左手会被关掉放显存，下一段要能重开。
    std::string left_pack;
    int max_ctx = 4096;
    // 左手注入完交出来的那份 KV（中性格式），右手从这里接
    std::vector<uint8_t> kv;
    // [2026-12-12] 视觉塔：懒加载，第一次要编码时才读 vision/mmproj
    std::unique_ptr<whitesea::core::ModelFile> vfile;
    std::unique_ptr<whitesea::vision::Mmproj> vmp;
    std::unique_ptr<whitesea::models::deepseek41::VisionBlas> vblas;
    std::unique_ptr<whitesea::models::deepseek41::VisionEncoder> venc;
};

Core::Core() : p_(new Impl()) {}

Core::~Core() { close(); }

bool Core::enabled() {
    const char* v = std::getenv("OURS_CORE");
    if (v == nullptr || *v == '\0') return false;
    return !(v[0] == '0' && v[1] == '\0');
}

// ===========================================================================
//  [ours 2026-12-12] 开任何一只手之前先算账
//
//  为什么：主人这台机 32 GB（可用约 24 GB）。我为验证改动反复 open 两只手，
//  内存被挤到 0，连关机都做不到（关机命令本身要分配内存），只能强制断电。
//  主人定的规矩：**至少留 1 GB 给系统，守的是内存不是显存**（显存满了只是程序崩）。
//
//  这个函数在 open 之前先估算要多少，不够就直接拒绝 —— 比「跑起来发现不中再杀」可靠得多。
// ---------------------------------------------------------------------------
namespace {

struct MemBudget {
    double total_gb  = 0;   // 物理内存总量
    double free_gb   = 0;   // 此刻可用
};

MemBudget read_mem() {
    MemBudget b;
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) {
        b.total_gb = (double) s.ullTotalPhys / (1ull << 30);
        b.free_gb  = (double) s.ullAvailPhys / (1ull << 30);
    }
#endif
    return b;
}

// 一只手大概要多少内存（GB）。这个数来自实测，不是猜的：
//   basalt 的 dense 走 zero-copy，落在 page-locked 系统内存里，约 5.9 GB
//   strata 现在的 dense 进显存，但它的加载缓冲和 KV 池也要几个 GB
constexpr double kLeftHandGB  = 6.5;
constexpr double kRightHandGB = 2.5;   // dense 进显存时它的主机侧占用
constexpr double kSystemKeepGB = 2.0;  // 主人要求至少留 1 GB，这里留 2 GB 更稳

}  // namespace

bool Core::open(const std::string& pack, int max_context, std::string& err) {
    close();
    const auto t0 = Clock::now();

    // [ours 2026-12-12] 先算账再动手。不够就直接拒绝，别等跑起来把系统挤死。
    // 需要多少 = 左手（basalt 的 dense 走 zero-copy，落系统内存）+ 右手（主机侧缓冲）
    //          + 系统保底（主人要求至少留 1 GB，这里取 2 GB 更稳）
    {
        const MemBudget mb = read_mem();
        const bool want_left  = HandPrefill::enabled();
        const bool want_right = HandDecode::enabled();
        double need = kSystemKeepGB;
        if (want_left)  need += kLeftHandGB;
        if (want_right) need += kRightHandGB;
        // 例外：OURS_CORE_FORCE=1 无视预算（自己知道在干什么时才用）
        const char* force = std::getenv("OURS_CORE_FORCE");
        const bool forced = force != nullptr && *force == '1';
        whitesea::log::info("ours core",
                            "open: memory budget: need %.1f GB (left %d, right %d), free %.1f of %.1f GB",
                            need, (int) want_left, (int) want_right, mb.free_gb, mb.total_gb);
        if (!forced && mb.free_gb < need) {
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "core: not enough memory to open both hands: need %.1f GB, free %.1f GB "
                          "(left %d, right %d). Close something, or set OURS_CORE_FORCE=1 if you know the risk",
                          need, mb.free_gb, (int) want_left, (int) want_right);
            err = msg;
            whitesea::log::warn("ours core", "%s", msg);
            return false;
        }
    }

    // ---- 把两个通道接上 ----
    // 现在两只手自己 open；核心这里只负责把它们接成通道。
    // 第二版把 open 收进核心：核心加载一次，两只手各拿一个 ModelSession。
    HandPrefill& lh = hand_prefill();
    HandDecode& rh = hand_decode();

    // [ours 2026-12-12] 两只手不同时开着：注入时生成没用，生成时注入没用。
    // 8 GB 卡装不下两份 dense（各 5.96 GB），所以按顺序来：
    //   开左手 → 注入 → 关左手（放显存） → 开右手 → 生成。
    // 常驻的那只手由 CORE_KEEP 决定（left / right / both）；默认按上面串行。
    p_->pack = pack;
    p_->max_ctx = max_context > 0 ? max_context : 4096;
    const char* keep = std::getenv("OURS_CORE_KEEP");
    const bool keep_left  = keep && std::strcmp(keep, "left") == 0;
    const bool keep_right = keep && std::strcmp(keep, "right") == 0;
    const bool keep_both  = keep != nullptr && std::strcmp(keep, "both") == 0;   // 默认 false：串行

    // [ours 2026-12-12] 两只手要的 pack 不是同一个东西：
    //   右手读 strata 的配置目录（maya-ds4，里面 ds4.txt 指到 .basalt）
    //   左手（白海的）直接读 .basalt 包文件
    // OURS_LEFT_PACK 给了就用来开左手；没给就退回同一个 pack（它们一样时能直接用）。
    const char* lp = std::getenv("OURS_LEFT_PACK");
    const std::string left_pack = (lp != nullptr && *lp != '\0') ? std::string(lp) : pack;
    p_->left_pack = left_pack;
    if (!lh.is_open() && HandPrefill::enabled()) {
        std::string e;
        if (!lh.open(left_pack, max_context, std::string(), e)) {
            whitesea::log::warn("ours core", "left hand failed to open: %s", e.c_str());
        }
    }
    // [ours 2026-12-12] 默认**不**在 open 里开右手：8 GB 卡装不下两份 dense，
    // 左手注入时先独占，右手等 run() 里左手关掉之后再开（见 run 的串行段）。
    // 只有明确 OURS_CORE_KEEP=both 才两只手一起开（给大显存卡用）。
    const bool open_right_now = keep_both && !keep_left;
    if (open_right_now && !rh.is_open() && HandDecode::enabled()) {
        std::string e;
        if (!rh.open(pack, max_context, std::string(), e)) {
            whitesea::log::warn("ours core", "right hand failed to open: %s", e.c_str());
        }
    }

    p_->left = make_left_channel(&lh);
    p_->right = make_right_channel(&rh);

    // ---- 形状 ----
    // 两只手都可能没接上（开关没开 / open 失败），那就从已经接上的那只拿。
    if (lh.is_open()) {
        p_->dim = lh.dim();
        p_->vocab = lh.vocab();
        p_->context = max_context;
    } else if (rh.is_open()) {
        p_->dim = rh.dim();
        p_->vocab = rh.vocab();
        p_->context = max_context;
    }

    const bool left_ok = p_->left && p_->left->ready();
    const bool right_ok = p_->right && p_->right->ready();
    if (!left_ok && !right_ok) {
        err = "core: neither hand is ready (set OURS_HAND_PREFILL / OURS_HAND)";
        return false;
    }

    p_->open = true;
    whitesea::log::info("ours core", "open: left %s, right %s, dim %d, vocab %d, ctx %d, %.0f ms",
                      left_ok ? "ready" : "off", right_ok ? "ready" : "off",
                      p_->dim, p_->vocab, p_->context, ms_since(t0));
    return true;
}

// [2026-12-12] 训练时把热度写出去。默认不写：一次短跑写半张表，下次启动装满槽位反而更慢。
void Core::save_profile() {
    if (std::getenv("OURS_PROFILE_SAVE") == nullptr) return;
    ours::hand_decode().save_profile();
}

// [2026-12-12] 一张图走完：编码 -> 注入 -> 取 KV -> 右手生成。
// 跟 run() 是同一条路的图片版，只是 prompt 不是 token 而是 n_rows 行 embedding。
bool Core::run_image(const uint8_t* rgb, int width, int height,
                     const int32_t* extra_tokens, int n_extra, int n_out,
                     std::vector<int>& out, std::string& err) {
    if (!p_->open) {
        err = "core: not open";
        return false;
    }
    if (rgb == nullptr || width <= 0 || height <= 0) {
        err = "core: no picture";
        return false;
    }
    const auto t0 = Clock::now();
    out.clear();

    HandPrefill& lh = hand_prefill();
    if (!lh.is_open()) {
        err = "core: run_image needs the left hand open (it encodes and injects)";
        return false;
    }

    // 1) 编码：核心自己带编码器。
    // 不走 hand_prefill().encode_image()：那条走 session，session 要 expert tier
    // 才分配图片缓冲，左手没有 tier，实测报 no image buffers for this slot。
    whitesea::vision::Image vimg;
    vimg.w = width;
    vimg.h = height;
    vimg.rgb.assign(rgb, rgb + (size_t) width * (size_t) height * 3);

    const auto vplan = whitesea::models::deepseek41::plan_image(vimg.w, vimg.h, 3, 65536, 1024);
    std::vector<float> patches;
    whitesea::models::deepseek41::image_patches(vimg, vplan, patches);
    if (patches.empty()) {
        err = "core: no patches for this picture";
        return false;
    }

    if (!p_->venc) {   // 懒加载：第一次要编码时才读 vision/mmproj
        std::string e;
        p_->vfile.reset(new whitesea::core::ModelFile());
        if (!p_->vfile->open(p_->left_pack, e) || p_->vfile->range("vision/mmproj").empty()) {
            err = "core: the left pack has no vision/mmproj: " + e;
            return false;
        }
        p_->vmp.reset(new whitesea::vision::Mmproj());
        if (!p_->vmp->open(p_->vfile->range("vision/mmproj"), e, "deepseek41v")) {
            err = "core: cannot open mmproj: " + e;
            return false;
        }
        p_->vblas.reset(new whitesea::models::deepseek41::VisionBlas());
        if (!p_->vblas->open(e)) {
            err = "core: cuBLAS for the encoder: " + e;
            return false;
        }
        p_->venc.reset(new whitesea::models::deepseek41::VisionEncoder());
        if (!p_->venc->init(*p_->vmp, *p_->vblas, e)) {
            err = "core: the encoder does not fit the mmproj: " + e;
            return false;
        }
        p_->vmp->release();   // 权重已经上卡，把文件映射还回去
        std::fprintf(stderr, "[core] vision encoder ready, width=%d\n", p_->venc->width());
        fflush(stderr);
    }

    std::vector<float> rows;
    if (!p_->venc->encode(patches, vplan, rows, err)) return false;
    const int n_rows = vplan.n_tokens();
    const int nx = vplan.lw;
    const int ny = vplan.lh;
    if (n_rows <= 0 || rows.empty()) {
        err = "core: the encoder returned no rows for this picture";
        return false;
    }
    whitesea::log::info("ours core", "run_image: %d rows (%dx%d) encoded in %.0f ms",
                        n_rows, nx, ny, ms_since(t0));

    // 2) 注入：这些行当 prompt 读，位置从 0 开始
    if (!lh.prefill_embeddings(rows.data(), n_rows, 0, nx, ny, err)) return false;

    // 3) 取 KV
    std::string ke;
    p_->kv = lh.produce_neutral_kv((int64_t) n_rows, ke);
    if (p_->kv.empty()) {
        err = "core: the picture gave no KV: " + ke;
        return false;
    }
    whitesea::log::info("ours core", "run_image: %d rows prefilled, %zu bytes of KV in %.0f ms",
                        n_rows, p_->kv.size(), ms_since(t0));

    // 4) 放掉左手的显存，右手要它来装 dense
    const char* keep = std::getenv("OURS_CORE_KEEP");
    const bool keep_left = keep != nullptr &&
                           (std::strcmp(keep, "left") == 0 || std::strcmp(keep, "both") == 0);
    if (!keep_left) {
        std::fprintf(stderr, "[core] run_image: closing the left hand ...\n"); fflush(stderr);
        hand_prefill().close();
        p_->left = make_left_channel(&hand_prefill());
    }

    // 5) 右手：带 KV 进来，然后生成
    HandDecode& rh = hand_decode();
    if (!rh.is_open() && HandDecode::enabled()) {
        std::string e;
        if (!rh.open(p_->pack, p_->max_ctx, std::string(), e)) {
            err = "core: the right hand failed to open: " + e;
            return false;
        }
    }
    if (!rh.is_open()) {
        err = "core: no right hand (OURS_HAND off?)";
        return false;
    }
    const int img_tok = rh.image_token_ours();
    std::vector<int32_t> filler((size_t) n_rows, img_tok >= 0 ? img_tok : 0);
    std::string kerr;
    if (!rh.enter_with_kv(p_->kv.data(), p_->kv.size(), (int64_t) n_rows, filler.data(), n_rows, kerr)) {
        err = "core: run_image: enter_with_kv: " + kerr;
        return false;
    }
    // [2026-12-12] KV 就位后必须喂一个 token，head 才会重算 —— 不喂的话
    // logits 全是 nan，随后 sample 崩在 invalid argument。
    // 喂的是模型自己的 image token（m->image_token()），不是 BOS：
    // 实测喂 0 出来 logits 也还是 nan，说明 0 在 V4.1 词表里不是能用的起始 token。
    // 以后接文字问题时，把这里换成「问题那几个 token」即可。
    // [2026-12-12] 图片之后接的文字。以前只喂一个 image token，模型不知道要干什么，
    // 吐出来是 jukjukjulis 这种无意义音节。正常用法是「[图] 描述这张图」。
    // 图片的 134 个位置已经在 KV 里了，这里只放「图之后要接的文字」。
    // 没有文字时才补一个 image token，免得 run() 收到空输入。
    std::vector<int32_t> tail;
    for (int i = 0; i < n_extra; ++i) tail.push_back(extra_tokens[i]);
    if (tail.empty()) tail.push_back((img_tok >= 0) ? (int32_t) img_tok : 0);
    if (!rh.run(tail.data(), (int) tail.size(), n_out, out, err)) return false;
    whitesea::log::info("ours core", "run_image: %zu tokens in %.0f ms (picture %d rows)",
                        out.size(), ms_since(t0), n_rows);
    return true;
}

bool Core::run(const int32_t* in, int n_in, int n_out, std::vector<int>& out, std::string& err) {
    if (!p_->open) {
        err = "core: not open";
        return false;
    }
    if (in == nullptr || n_in <= 0) {
        err = "core: empty prompt";
        return false;
    }
    const auto t0 = Clock::now();
    out.clear();

    // [2026-12-12] 上一段跑完左手会被关掉（把显存让给右手），这里必须重开再注入。
    // 之前没重开：left_ok 为 false 就跳过注入，直接拿上一段的 KV 去生成 ——
    // 训练时 8 段里只有第 1 段真正跑过，后面的全是复用第一段的状态。
    if (n_out > 0 && HandPrefill::enabled() && !hand_prefill().is_open()) {
        std::string le;
        if (hand_prefill().open(p_->left_pack, p_->max_ctx, std::string(), le)) {
            p_->left = make_left_channel(&hand_prefill());
            std::fprintf(stderr, "[reopen] reopened the left hand, dim=%d vocab=%d\n",
                         hand_prefill().dim(), hand_prefill().vocab());
            fflush(stderr);
        } else {
            std::fprintf(stderr, "[reopen] FAILED: %s\n", le.c_str());
            fflush(stderr);
        }
    }

    const bool left_ok = p_->left && p_->left->ready();
    const bool right_ok = p_->right && p_->right->ready();

    // ---- 第一步：注入 ----
    //
    // 有左手就用左手（GPU，125.8 t/s）；没有左手就让右手自己注入。
    // 注意 ②：左手目前拿不到 logits，所以「核心采样第一个字」还接不上。
    // 在它接上之前，最好的做法是让右手一次做完「注入 + 生成」，
    // 这样至少能立刻跑通端到端。
    if (left_ok && right_ok && n_out > 0) {
        // TODO(第二版): 左手注入 → 核心取 logits → 采样 → 右手从那个位置接着跑。
        // 现在没有 logits 出口，所以这条路暂时走「右手自己来」。
        whitesea::log::info("ours core", "run: logits hand-off not wired yet, the right hand reads the prompt itself");
    }

    // [ours 2026-12-12] 串行：左手注入完就关掉，把显存让给右手。
    // 8 GB 卡装不下两份 dense（各 5.96 GB）——注入时生成没用，生成时注入没用，
    // 那就轮流来，不重叠。
    bool left_injected = false;
    // [2026-12-12] OURS_CORE_INJECT_ONLY=1：只注入、不生成。训练 profile 就走这条 ——
    // 专家选择发生在注入时的路由里，不需要生成；也就不用为右手腾显存把左手关掉，
    // 关掉之后页锁定内存还不回来、根本重开不了（实测 out of page-locked memory）。
    const char* inj_only_env = std::getenv("OURS_CORE_INJECT_ONLY");
    const bool inject_only = inj_only_env != nullptr && *inj_only_env == '1';
    if (left_ok && (n_out > 0 || inject_only)) {
        int64_t pos = 0;
        int remaining = n_in;
        const int32_t* pp = in;
        while (remaining > 0) {
            const int chunk = remaining < kMaxChunkTokens ? remaining : kMaxChunkTokens;
            Task t;
            t.kind = Task::Kind::Prefill;
            t.tokens = pp;
            t.n_tokens = chunk;
            t.pos = pos;
            t.total_tokens = n_in;
            if (!p_->left->submit(t)) {
                err = t.err.empty() ? "core: the left hand failed" : t.err;
                return false;
            }
            pos += chunk;
            pp += chunk;
            remaining -= chunk;

            // [ours 2026-12-12] 边注入边传：每段算完就把这段的 KV 交给核心攒着。
            // 主人的原话：KV 本来就在内存里，注入一点往核心传一点，不用等全部算完再一次性取。
            {
                std::string ke;
                std::vector<uint8_t> seg = hand_prefill().produce_neutral_kv(pos, ke);
                if (seg.empty()) {
                    whitesea::log::warn("ours core", "run: no KV for the chunk at pos %lld (%s)",
                                        (long long) pos, ke.c_str());
                } else {
                    whitesea::log::info("ours core", "run: chunk at pos %lld gave %zu bytes of KV",
                                        (long long) pos, seg.size());
                    p_->kv = std::move(seg);   // 暂时只留最后一段，先验证「每段都能取到」
                }
            }
        }
        left_injected = true;
        whitesea::log::info("ours core", "run: %d prompt tokens prefilled in %.0f ms (left hand)",
                          n_in, ms_since(t0));
        if (inject_only) {
            std::fprintf(stderr, "[inject-only] %d tokens, %.0f ms\n", n_in, ms_since(t0));
            fflush(stderr);
            return true;   // 左手保持打开，下一段接着注入
        }

        // [ours 2026-12-12] 把左手那份 KV 拿过来（中性格式 WHALEKV1），
        // 这样右手不用自己再读一遍 prompt —— 这才是双手真正接起来。
        // 失败不致命：拿不到就退回「右手自己注入」，慢一点但能出字。
        {
            std::string ke;
            p_->kv = hand_prefill().produce_neutral_kv((int64_t) n_in, ke);
            if (p_->kv.empty()) {
                whitesea::log::warn("ours core", "run: no KV from the left hand (%s); the right hand will read the prompt itself",
                                    ke.c_str());
            } else {
                whitesea::log::info("ours core", "run: got %zu bytes of neutral KV from the left hand", p_->kv.size());
            }
        }

        // 把手左手，放显存（除非明确要一直留着）
        const char* keep = std::getenv("OURS_CORE_KEEP");
        // [2026-12-12 05:28] keep=both means both hands stay resident: the shared dense
        // lives inside the left hand's Model, so closing it would dangle every pointer
        // the core's table handed to the right hand.
        const bool keep_left_hand = keep != nullptr &&
                                    (std::strcmp(keep, "left") == 0 || std::strcmp(keep, "both") == 0);
        if (!keep_left_hand) {
            std::fprintf(stderr, "[core] closing the left hand ...\n"); fflush(stderr);
            hand_prefill().close();
            std::fprintf(stderr, "[core] left hand closed\n"); fflush(stderr);
            whitesea::log::info("ours core", "run: left hand closed, its VRAM goes to the right hand");
            // 重量一次通道，左手这时已关
            std::fprintf(stderr, "[core] rebuild the left channel ...\n"); fflush(stderr);
            p_->left = make_left_channel(&hand_prefill());
            std::fprintf(stderr, "[core] left channel rebuilt\n"); fflush(stderr);
        }
    }

    // 左手关掉之后，右手才有显存。这里开它。
    HandDecode& rh2 = hand_decode();
    std::fprintf(stderr, "[core] opening the right hand: enabled=%d is_open=%d\n",
                 (int) HandDecode::enabled(), (int) rh2.is_open());
    fflush(stderr);
    if (!rh2.is_open() && HandDecode::enabled()) {
        std::string e;
        if (!rh2.open(p_->pack, p_->max_ctx, std::string(), e)) {
            whitesea::log::warn("ours core", "right hand failed to open after the left hand: %s", e.c_str());
            if (!left_injected) {
                err = "core: neither hand could run: " + e;
                return false;
            }
        }
    }
    if (!p_->right || !p_->right->ready()) {
        p_->right = make_right_channel(&rh2);
    }
    const bool right_now = p_->right && p_->right->ready();

    // [ours 2026-12-12] 左手交出来的 KV 灌进右手，然后右手不用再读 prompt。
    // 这就是「左手 → 核心 → 右手」那根线：核心持有唯一一份 KV。
    bool from_kv = false;
    const char* nokv = std::getenv("OURS_NO_KV");
    const bool skip_kv = nokv != nullptr && *nokv == '1';
    if (right_now && !p_->kv.empty() && !skip_kv) {
        std::fprintf(stderr, "[core] enter_with_kv: %zu bytes, n_pos=%d ...\n", p_->kv.size(), n_in); fflush(stderr);
        std::string ke;
        if (hand_decode().enter_with_kv(p_->kv.data(), p_->kv.size(), (int64_t) n_in, in, n_in, ke)) {
            std::fprintf(stderr, "[core] enter_with_kv ok\n"); fflush(stderr);
            from_kv = true;
            whitesea::log::info("ours core", "run: the right hand took the left hand's KV (%d positions), no re-read",
                                n_in);
        } else {
            whitesea::log::warn("ours core", "run: enter_with_kv failed (%s); the right hand reads the prompt itself",
                                ke.c_str());
        }
    }

    if (right_now) {
        // 右手一口气做完：注入 + 生成。它内部是 Strata 的 decode，
        // 支持「喂 prompt → 出 n_out 个字」，这个能力已经验证过（10.05 t/s）。
        Task t;
        t.kind = Task::Kind::Decode;
        // from_kv：KV 已经灌好，只出字，不再喂 prompt（省掉整段重新读盘）
        // [2026-12-12 08:09] the number of tokens the right hand is fed has to match what
        // its position already holds.  With the left hand's KV in (200 positions), pushing
        // the whole prompt again took pos to 400 and sample_tokens failed with 'invalid
        // argument' (its buffer is n_in + n_out rows).  Feeding just the last token is
        // enough for the logits and leaves pos at 201.
        if (from_kv && n_in > 0) {
            t.tokens = in + (n_in - 1);
            t.n_tokens = 1;
        } else {
            t.tokens = in;
            t.n_tokens = n_in;
        }
        t.pos = 0;
        t.total_tokens = n_in;
        t.want_tokens = n_out;
        std::vector<int32_t> got((size_t) (n_out > 0 ? n_out : 1));
        t.out_tokens = got.data();
        if (!p_->right->submit(t)) {
            err = t.err.empty() ? "core: the right hand failed" : t.err;
            return false;
        }
        out.assign(got.begin(), got.begin() + t.n_out);
        whitesea::log::info("ours core", "run: %d prompt + %d generated in %.0f ms (right hand)",
                          n_in, t.n_out, ms_since(t0));
        // [2026-12-12] The store's learned expert heat only lives in the model, and this path builds
        // the right hand through the core rather than through run_decode_test(), which is the place
        // that used to save the profile.  Without this, a run's learning is thrown away at close and
        // the next start learns from nothing (94.3% against a trained table's 98.3%).
        // [2026-12-12] The profile is written once by Core::save_profile(), from the training loop.
        // Writing here meant one file per segment (12 segments -> 12 writes of a growing table).
        return true;
    }

    if (left_ok) {
        // 只有左手：只管注入，KV 填好就返回，不生成（n_out 被忽略）。
        // 这一条有用：DSH 那种「先算 prompt」的场景，只调这个就够。
        if (n_out > 0) {
            whitesea::log::warn("ours core", "run: no right hand, %d tokens asked are not generated", n_out);
        }
        int64_t pos = 0;
        int remaining = n_in;
        const int32_t* p = in;
        while (remaining > 0) {
            const int chunk = remaining < kMaxChunkTokens ? remaining : kMaxChunkTokens;
            Task t;
            t.kind = Task::Kind::Prefill;
            t.tokens = p;
            t.n_tokens = chunk;
            t.pos = pos;
            t.total_tokens = n_in;   // 整个 prompt 的总长：引擎靠它跳远行（125.8 vs 73.9）
            if (!p_->left->submit(t)) {
                err = t.err.empty() ? "core: the left hand failed" : t.err;
                return false;
            }
            pos += chunk;
            p += chunk;
            remaining -= chunk;
        }
        whitesea::log::info("ours core", "run: %d prompt tokens prefilled in %.0f ms (left hand)",
                          n_in, ms_since(t0));
        return true;
    }

    err = "core: neither hand is ready";
    return false;
}

Channel* Core::left() const { return p_->left.get(); }
Channel* Core::right() const { return p_->right.get(); }

int Core::dim() const { return p_->dim; }
int Core::vocab() const { return p_->vocab; }
int Core::context() const { return p_->context; }

bool Core::is_open() const { return p_->open; }

void Core::close() {
    p_->left.reset();
    p_->right.reset();
    p_->open = false;
    p_->dim = p_->vocab = p_->context = 0;
}

Core& core() {
    static Core one;
    return one;
}

}  // namespace ours
