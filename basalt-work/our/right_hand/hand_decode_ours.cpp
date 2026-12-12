// ===========================================================================
//  hand_decode_ours.cpp —— 右手的实现
//
//  这个文件把 hand_main.cpp 里「加载 + 喂 prompt + 逐步生成」三段抽出来，
//  包进 HandDecode。其余的东西（serve / score / profile_run / spec_eval /
//  check_multi / vision）一律不要——它们对外是另外的入口，不属于右手。
//
//  抽哪三段（对应 hand_main.cpp 的行号，2026-12-10 那版）：
//    open()  : 2636~2645   填 Options -> m.load()
//    run()   : 2712~2784   begin_request -> feed 分窗 -> sample -> step 循环
//    close() : 释放
//
//  没抽的东西（说清楚，免得以后有人问）：
//    · round()  —— 草稿层（DSpark）的投机解码。我们 o.dspark = false，
//                   所以 spec = false，round 内部就是 step + sample，
//                   这里直接内联成两行，不搬那个函数。
//    · serve() / score() / profile_run() / spec_eval() / check_multi()
//                —— 都是命令行工具，不是右手的职责。
//    · vision   —— 图片编码，跟输出无关。
// ===========================================================================

#include "hand_decode_ours.hpp"

#include "whale_kv.hpp"   // 中性 KV 格式（和左手共用的数据契约）

#include "ds4_model.hpp"
#include "hand_geo.hpp"   // [ours] 几何参数从 ds4.txt 读（HandGeo::load）

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hand_switch.hpp"

namespace ours {
namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

// ---------------------------------------------------------------------------
//  Impl：所有内部状态。外面看不见。
//
//  Model 用 unique_ptr 拿：Model 内部有一堆 unique_ptr/句柄，
//  手动析构 + placement new 去重置它太险，交给 reset() 干净。
// ---------------------------------------------------------------------------
struct HandDecode::Impl {
    std::unique_ptr<whitesea::ds4::Model> m;
    HandDecodeStats st;
    // [ours 2026-12-11] enter_with_kv 装过 KV 之后置真：run() 这时不喂 prompt，直接生成
    bool kv_entered = false;
    bool            is_open = false;
    int             max_ctx = 4096;

    // [ours 2026-12-11] open() 时从 ds4.txt 读的几何参数。
    // enter_with_kv 里原来写死的 hd / ix_hd / win_ring / src_layers / n_layers 全从这里取。
    whitesea::ds4::HandGeo geo;
};

HandDecode::HandDecode() : p_(new Impl()) {}

HandDecode::~HandDecode() = default;


// ===========================================================================
//  enter_with_kv —— 右手「带着左手注入好的 KV 进来」
// ===========================================================================
//  它替代 run() 里的「① 喂 prompt」那一段：不读 prompt，直接装状态。
//
//  为什么要拼一个 Strata 的 slot：Strata 的 Model 只认自己的 slot 格式
//  （slot_save / slot_load 是一对）。两边的底层编码其实一样：
//     压缩 KV   288 字节/行（FP4, hd 512）    = Basalt 的 k.k 行宽
//     index key  80 字节/行（FP4p, ix_hd 128）= Basalt 的 k.v 行宽
//  差的只是 Strata 多存两块：
//     · 每层的窗口环（4096 × 528）—— Basalt 不导出，这里补零；
//       模型的 sliding_window 只有 128，那 128 个位置后续再补算
//     · 压缩器的 partial group（FP32）—— pos % ratio == 0 时它本来就是空的
//
//  回退：这个函数是纯新增，没被任何现有路径调用；坏了不影响原来的 run()。
// ===========================================================================
bool HandDecode::enter_with_kv(const uint8_t* blob, size_t bytes, int64_t n_pos,
                               const int32_t* tokens, int n_tokens, std::string& err) {
    std::fprintf(stderr, "[kv] enter_with_kv ENTER: %zu bytes n_pos=%lld\n",
                 bytes, (long long) n_pos); fflush(stderr);
    if (!p_->is_open || !p_->m) {
        err = "HandDecode::enter_with_kv: 还没 open()";
        return false;
    }
    if (blob == nullptr || bytes == 0) {
        err = "HandDecode::enter_with_kv: KV 为空";
        return false;
    }
    if (tokens == nullptr || n_tokens <= 0 || (int64_t) n_tokens != n_pos) {
        err = "HandDecode::enter_with_kv: tokens 与 n_pos 不一致";
        return false;
    }

    whale::Reader rd;
    if (!rd.open(blob, bytes)) {
        err = "HandDecode::enter_with_kv: " + rd.err;
        return false;
    }
    if (rd.h.n_tokens != n_pos) {
        err = "HandDecode::enter_with_kv: KV 里的 n_tokens 与 n_pos 不一致";
        return false;
    }

    whitesea::ds4::Model& m = *p_->m;

    // V4.1 的固定几何（ds4.txt: head_dim 512 / index_head_dim 128）
    // 行宽用 ds4_kernels.cuh 的 kv_row_bytes 公式，手算成常量，避免依赖那个头
    // [ours 2026-12-11] 从 ds4.txt 读（open() 时已读好）。
    // 原来写死 512 / 128 / 128，换模型或改配置会静默错位。
    const size_t kHd      = (size_t) p_->geo.hd;
    const size_t kIxHd    = (size_t) p_->geo.ix_hd;
    const size_t kWinRing = (size_t) p_->geo.win_ring;
    const size_t kWinRb  = (kHd + kHd / 32 + 15) / 16 * 16;        // 528
    const size_t kCkvRb  = (kHd / 2 + kHd / 16 + 15) / 16 * 16;    // 288
    const size_t kIkRb   = (kIxHd / 2 + kIxHd / 32 + 15) / 16 * 16;// 80

    // 有压缩缓存的层：从 ds4.txt 的 kv_source_layer_ids 读
    const std::vector<int>& kSrcLayers = p_->geo.src_layers;
    const int kNumSrc = (int) kSrcLayers.size();

    std::vector<uint8_t> slot;
    // [ours 2026-12-11] 按实际层数算，不再写死 96 MB。
    // reserve 只是预估：算小了 vector 自己会扩，不影响正确性。
    {
        const size_t ring_per_layer = kWinRing * (size_t) 528 + 8;   // 528 = kWinRb
        // [2026-12-12 05:33] parentheses matter: + binds tighter than <<, so the
        // old form reserved (2703768 + 8) << 20 = 2.8 TB and died in reserve().
        slot.reserve((size_t) p_->geo.n_layers * ring_per_layer + ((size_t) 8 << 20));
    }
    auto put = [&](const void* src, size_t n) {
        if (!n) return;
        const size_t at = slot.size();
        slot.resize(at + n);
        std::memcpy(slot.data() + at, src, n);
    };

    // ---- 头 ----
    const uint64_t magic = 0x31544f4c53345344ull;   // "DS4SLOT1"
    const std::string id = m.slot_identity();
    const uint64_t il = (uint64_t) id.size();
    // [ours 2026-12-11 03:56] slot 里只放前 n_kv 个位置（剩下的留给 feed 补算），
    // 头里的 n 和 tokens 也必须跟着 n_kv，否则 slot_load 会报
    // "the conversation's position is not this prompt's"
    // [2026-12-12] 先看左手有没有导出窗口环。有的话 slot 就把全部位置都放进去
    // （n = n_pos），因为那 128 个位置的真数据已经在窗口环里了，不需要补算；
    // 没有的话还是老办法：只放前 n_pos-128 个，剩下靠 feed 重算。
    bool ring_from_kv = false;
    {
        for (int k = 0; k < kNumSrc; ++k) {
            if (k >= (int) rd.h.n_layers) break;
            const whale::Reader::Slice ring = rd.layer_block((uint32_t) k, whale::kPooled);
            if (ring.ok() && ring.n >= (uint64_t) kWinRing * kWinRb) { ring_from_kv = true; break; }
        }
    }
    const int64_t n_kv = ring_from_kv ? n_pos
                       : ((n_pos > (int64_t) kWinRing) ? (n_pos - (int64_t) kWinRing) : n_pos);
    const uint64_t n  = (uint64_t) n_kv;
    put(&magic, 8);
    put(&il, 8);
    put(id.data(), (size_t) il);
    put(&n, 8);
    put(tokens, (size_t) n * 4);

    // ---- 每一层：窗口环 + 压缩层的 partial（补零）----
    // 中性 KV 是「按 src 层排的」，一层一层对到 Strata 的层号上
    //
    // [2026-12-12] 窗口环现在用左手导出的真实数据（whale 的 kPooled 块）。
    // 以前是补零、再靠 feed(最后 128 个 token) 重算 —— 这条路对图片是死的：
    // 图片位置根本没有 token（是 embedding 行），重算喂进去的是 image token，
    // 算出来整片 NaN，logits 变 nan，采样全 0。
    for (int il_l = 0; il_l < p_->geo.n_layers; ++il_l) {
        const uint64_t wb = (uint64_t) kWinRing * kWinRb;
        put(&wb, 8);

        bool filled = false;
        for (int k = 0; k < kNumSrc; ++k) {
            if (kSrcLayers[k] != il_l) continue;
            if (k >= (int) rd.h.n_layers) break;
            const whale::Reader::Slice ring = rd.layer_block((uint32_t) k, whale::kPooled);
            if (!ring.ok() || ring.n < (uint64_t) kWinRing * kWinRb) break;
            // pooled 里按位置顺序放着 n_pos 行；窗口环要的是最后 kWinRing 行
            const uint64_t rows_in = ring.n / kWinRb;
            const uint64_t skip = rows_in > (uint64_t) kWinRing ? rows_in - kWinRing : 0;
            put(ring.p + skip * kWinRb, (size_t) wb);
            filled = true;
            ring_from_kv = true;
            break;
        }
        if (!filled) {
            std::vector<uint8_t> zeros((size_t) wb, 0);
            put(zeros.data(), (size_t) wb);
        }

        // [ours 2026-12-11 03:55] slot_save 对**每一层**都写 cn（非压缩层写 0），
        // 踩过一次：只给压缩层写，后面全错位，报 "compressor's group of another size"
        int which = -1;
        for (int k = 0; k < kNumSrc; ++k)
            if (kSrcLayers[k] == il_l) { which = k; break; }

        const int32_t ratio = (which >= 0 && which < (int) rd.h.n_layers)
                            ? rd.layers[(size_t) which].ratio : 0;
        uint64_t cn = 0;
        if (which >= 0) {
            if (ratio <= 0) {
                err = "HandDecode::enter_with_kv: 层 " + std::to_string(il_l) + " 没有 ratio";
                return false;
            }
            // [ours 2026-12-11 03:56] 只有 ratio > 1 的层才分配 c_kv（那个 partial group）。
            // 层 20 的 ratio=1 —— 它照样是 src 层（有压缩成果），但没有 partial group，cn 必须是 0。
            // 源码依据：ds4_model.cu:5214  if (l.ratio > 1 && (!dalloc(d, l.c_kv, ...)))
            cn = (ratio > 1) ? (uint64_t) ratio * kHd : 0;
        }
        put(&cn, 8);
        if (cn > 0) {
            std::vector<float> fz((size_t) cn, 0.0f);
            put(fz.data(), (size_t) cn * 4);                 // comp[2i]
            put(fz.data(), (size_t) cn * 4);                 // comp[2i+1]
        }
    }

    // ---- 4 个 src：压缩成果（这是真正从左手搬过来的东西）----
    for (int k = 0; k < kNumSrc; ++k) {
        if (k >= (int) rd.h.n_layers) {
            err = "HandDecode::enter_with_kv: 中性 KV 只有 " + std::to_string(rd.h.n_layers) + " 层";
            return false;
        }
        const int32_t ratio = rd.layers[(size_t) k].ratio;
        if (ratio <= 0) { err = "HandDecode::enter_with_kv: src 层没有 ratio"; return false; }

        // [ours 2026-12-11 03:57] Strata 要 rows = n_kv / ratio（整除，n_kv 是 slot 里的位置数，
        // 不是外面的 n_pos —— 这两个差一个窗口环，踩过一次）；
        // Basalt 给的是 positions/ratio + 1，多留一行
        const uint64_t rows = (uint64_t) n_kv / (uint64_t) ratio;
        put(&rows, 8);
        if (rows == 0) continue;

        const auto sk = rd.layer_block((uint32_t) k, whale::kK);   // 压缩 KV
        const auto sv = rd.layer_block((uint32_t) k, whale::kV);   // index keys
        const size_t cb = (size_t) rows * kCkvRb;
        const size_t ib = (size_t) rows * kIkRb;

        if (!sk.ok() || sk.n < cb) { err = "HandDecode::enter_with_kv: 压缩 KV 不够长"; return false; }
        if (!sv.ok() || sv.n < ib) { err = "HandDecode::enter_with_kv: index 不够长"; return false; }

        put(sk.p, cb);   // 前 rows 行（丢掉 Basalt 多留的那一行）
        put(sv.p, ib);
    }

    // ---- 检查点：不给（0 个）----
    const uint64_t nc = 0;
    put(&nc, 8);

    // ---- 尾 magic ----
    put(&magic, 8);


    // ---- 交给 Strata ----
    // slot 只装前 n_kv 个位置（n_kv 在头部分算好了）
    if (!m.slot_load(slot.data(), slot.size(), n_kv, err)) {
        err = "HandDecode::enter_with_kv: slot_load 失败: " + err;
        return false;
    }

    // ---- 补算最后 kWinRing 个位置的窗口环 -------------------------------
    // [ours 2026-12-11 03:58] 为什么必须补：slot 里的窗口环是补零的，
    // 模型的注意力只读最近 sliding_window（128）个位置，读到 0 就会复读最后一个 token
    // （实测：输出 "463 463 463 463 463"，463 正是 prompt 末位）。
    //
    // 做法：把最后 128 个 token 交给正常的 prefill 跑一遍 —— 它会把窗口环填成真实数据，
    // 顺带把压缩 KV 的后半段也算进来。128 token 按注入速度不到 1 秒。
    // [2026-12-12] 窗口环已经从左手导出的真数据填好了，就不再按 token 重算 ——
    // 那条路只有 token 一条输入，图片位置是 embedding 行，重算一定是错的。
    if (!ring_from_kv && n_pos > (int64_t) kWinRing) {
        const int warm = (int) kWinRing;
        const int32_t* t = tokens + (n_tokens - warm);
        std::string werr;
        if (!m.feed(t, warm, 1, werr)) {   // logits_rows=1：最后一个位置留 logits，正好接着采样
            err = "HandDecode::enter_with_kv: 补算窗口环失败: " + werr;
            return false;
        }
    }

    p_->kv_entered = true;

    std::fprintf(stderr,
        "[ours] enter_with_kv: %lld 位置  KV %zu B  -> slot %zu B  (窗口环补零 %.1f MB，补算最后 %zu 个位置)\n",
        (long long) n_pos, bytes, slot.size(),
        (double) ((size_t) p_->geo.n_layers * kWinRing * kWinRb) / 1048576.0,
        (size_t) (n_pos > (int64_t) kWinRing ? kWinRing : 0));
    return true;
}

// ---------------------------------------------------------------------------
//  开关
//
//  读 OURS_HAND。没设 / "0" -> false。
//  每次调用都重读，这样同一进程里能临时开（不用重启）。
// ---------------------------------------------------------------------------
bool HandDecode::enabled() {
    return ours::env_switch("OURS_HAND");
}

// ---------------------------------------------------------------------------
//  打开
// ---------------------------------------------------------------------------
bool HandDecode::open(const std::string& pack,
                      int max_context,
                      const std::string& profile,
                      std::string& err) {
    if (p_->is_open) close();      // 已经开着：先关，避免两份占内存

    p_->max_ctx = max_context > 0 ? max_context : 4096;

    // [ours 2026-12-10] store 的 reader 线程数：8 -> 16。
    // 实测（hand-decode-test，40 token）：
    //   8 线程  9.92 ~ 9.96 t/s   （Strata 默认）
    //   16 线程 10.36 t/s         ← 最优，+4%
    //   24 线程 10.11 t/s         （回落，抢 CPU lane 的核）
    // 原因：每 token 缺的 2.2 个专家（约 55 MB）原来摊在 8 个线程上，
    // 盘能跑 6.8 GB/s 但只用到 3.9，线程不够铺不开。
    // 注意要放在 load() 之前——ds4_model.cu:6651 在 load 里读这个变量。
    // 回退：设 OURS_HAND_STORE_THREADS=0 就用 Strata 默认的 8。
    // [ours 2026-12-12] OURS_HAND_PURE=1：这一轮所有的 ours 覆盖全部不生效，Options 就是 Strata 的默认值。
    // 用来做「右手到底是 strata 还是我们改坏了」的对照——命中率 95.4 对原生 97.9 那 2.5 个点就靠它定位。
    const bool pure = std::getenv("OURS_HAND_PURE") != nullptr;
    if (pure) std::fprintf(stderr, "[hand] OURS_HAND_PURE=1：全部参数按 Strata 默认走\n");
    if (!pure && std::getenv("DS4_STORE_THREADS") == nullptr) {
        const char* off = std::getenv("OURS_HAND_STORE_THREADS");
        const bool want_default = (off != nullptr && std::atoi(off) == 0);
        if (!want_default) {
            static char buf[8];
            // [ours 2026-12-12] 8 after all: 16 threads measured worse once experts was pinned to 5
            std::snprintf(buf, sizeof buf, "%d", std::getenv("OURS_HAND_READERS") ? std::atoi(std::getenv("OURS_HAND_READERS")) : 8);
#ifdef _WIN32
            _putenv_s("DS4_STORE_THREADS", buf);
#else
            setenv("DS4_STORE_THREADS", buf, 0);
#endif
        }
    }

    whitesea::ds4::Options o;
    // [ours 2026-12-12] --vram-experts auto 在 hand_main 里解析成 vram_experts=0.0 且 auto=false
    // （atof("auto")==0）。模块一直是 1.0 + auto=true，量出来 step 215 ms；对齐成 0.0 + false 是 94 ms。
    // [ours 2026-12-12] 没设 OURS_HAND_VRAM_SHARE 时不再硬写 0.0，保持 Strata 默认（1.0 + auto）——
    // 0.0 那笔是我们自己加的偏离，跟原生比命中率时它就是嫌疑之一。
    if (!pure) if (const char* vs = std::getenv("OURS_HAND_VRAM_SHARE")) o.vram_experts = std::atof(vs);
    // [2026-12-12 08:37] measured both ways on this run: 1.0 + auto=true gave step 118 ms
    // (9.39 t/s), 0.0 + auto=false gave 154 ms (7.06 t/s).  The 94 ms in the note above
    // was a different scenario (no 16k store tier).  Auto wins here.
    o.vram_experts_auto = pure || std::getenv("OURS_HAND_VRAM_SHARE") == nullptr;
    o.pack          = pack;
    o.max_context   = p_->max_ctx;
    o.gpus          = {0};
        // 这台机器只有 0 号卡
    // [ours 2026-12-12] 0 = auto：引擎按物理核数排线程，并做 --pool-affinity 绑核。
    // 手设 16 会跳过那段（不绑核），实测 step 215 ms；auto 是 89 ms。OURS_HAND_THREADS=N 覆盖。
    o.cpu_threads   = std::getenv("OURS_HAND_THREADS") ? std::atoi(std::getenv("OURS_HAND_THREADS")) : 0;
    // [ours 2026-12-12] 16 GB 是 12-10 单跑右手时的数；现在两只手同时在，固定 7.5 GB。
    // 两只手各自按「空闲内存 -12 GB」自动算的话，加起来会爆物理内存（实测掉到 0.13 GB）。
    {
        // [ours 2026-12-12] 16 GB 是 12-10「单跑右手」时实测好的数。
        // 现在两只手串行 + dense 要在内存里映射，16 张不开：
        //   27.4 可用 − 16 − 5.9(dense) − 6.8(系统) = −1.3，实测内存归零、强制断电。
        // 降到 8 GB：25.7 − 8 − 5.9 − 6.8 = 5.0 GB，比守线多 3 GB 余量。
        // 代价是命中率会掉（12-10 账：store 16 GB → 96.8%），但先让它能跑完一轮。
        const char* env = std::getenv("OURS_STORE_GB");
        // [ours 2026-12-12] 没设 OURS_STORE_GB 时保持 Strata 默认 -1（auto：按可用内存开 store）。
        // 原来硬写 0 就是「专家全从盘读、一个都不缓存」——命中率 95.4 对 97.9 差的那 2.5 个点，最可能就是它。
        // 两只手同时跑时仍然显式给 OURS_STORE_GB，别让两边 auto 加起来爆内存。
        if (!pure && env) o.ssd_cache_gb = std::atof(env);
        std::fprintf(stderr, "[hand] right hand RAM store: %.1f GB (was 16.0 when right hand ran alone)\n", o.ssd_cache_gb);
    }
    // [ours 2026-12-12] experts 钉死 5。-1（引擎自己判）在 hand-test 上量出 3.24 t/s，
    // 显式 5 是 10.29——引擎在"每词几个专家"上的自动判断在这块 8G 卡上选错了。
    // OURS_HAND_EXPERTS=N 覆盖；6 = 完整质量，代价约 14%。
    // [2026-12-12] pure 时保持 -1（Strata 的规则：16 GiB 以下给 5，否则模型自己的 6），两边同一个口径。
    if (!pure) o.experts = std::getenv("OURS_HAND_EXPERTS") ? std::atoi(std::getenv("OURS_HAND_EXPERTS")) : 5;
    // [ours 2026-12-10] DSpark = DeepSeek 的投机解码草稿层（checkpoint 里的 mtp.* blocks）。它不压缩、不改权重，
    // 被验证才收下，所以不影响质量；llama.cpp 官方 MTP 同思路。
    // 引擎自己会判：专家 115 GB 远超显存 6 GB 时，verify 轮要读 3.3 倍的字节，收益抵不过，于是把 dspark 关掉
    // （ds4_model.cu 2922~2931）。这里 dspark_auto=false 就是要绕过那条自动判断，强制按 on 走一次，量出实测值。
    // OURS_HAND_DSPARK=1 强制开；不设就是原来的关。回退：把这行改回 false。
    // [ours 2026-12-12] 对齐 hand-test 的默认：加载 drafter 并让引擎自己判要不要用。
    // 之前默认关（false）量出 4.8 t/s，hand-test（默认 true + auto）是 10.5——差别在这里。
    o.dspark        = std::getenv("OURS_HAND_DSPARK") ? (std::atoi(std::getenv("OURS_HAND_DSPARK")) != 0) : true;
    o.dspark_auto   = !std::getenv("OURS_HAND_DSPARK");   // 没指定就让引擎按显存比自己判
    // tp 保持默认 2：load() 内部会按实际卡数改成 1。
    //   手设 1 会跳过那段按卡数分配的逻辑（踩过）。
    // [ours 2026-12-12] 视觉塔按需加载，不随 open() 一起读。
    // 实测：默认 vision=true 时 open() 会去读 vision 段（972 MB），把这些页从 page cache 挤出去，
    // 后面对专家的读盘全部变慢 —— step 从 89 ms 涨到 215 ms。图要编码时再开（OURS_HAND_VISION=1）。
    // [2026-12-12] Open the tower but lazily.  Reading all of vision/mmproj at start-up pushes the
    // expert pages out of the page cache (step 89 -> 215 ms); lazy reads it on the first picture and
    // then hands it back (vision_idle), so a text-only run never pays for it and a picture still works.
    o.vision        = true;
    o.vision_lazy   = false;   // [test] 先真加载，看 buffer 能不能分到
    o.profile       = profile.empty() ? (pack + "/expert-profile.bin") : profile;
    if (o.profile == "none") o.profile.clear();
    // profile_readonly 留默认 false：让这次的访问计数也写回去，下次摆得更准。

    p_->m.reset(new whitesea::ds4::Model());
    const auto t0 = Clock::now();
    std::fprintf(stderr, "whitesea: [hand] calling load\n"); fflush(stderr);
    if (!p_->m->load(o, err)) {
        err = "HandDecode::open: load 失败: " + err;
        p_->m.reset();
        return false;
    }
    p_->st = HandDecodeStats{};
    p_->st.load_ms = ms_since(t0);
    p_->is_open = true;

    // [ours 2026-12-11] 几何参数：从 ds4.txt 读，不再写死在 enter_with_kv 里。
    // 读不到的项用默认值 + 打 WARNING —— 这是「静默错位」变「启动就提示」的关键。
    p_->geo = whitesea::ds4::HandGeo::load(pack);
    if (p_->geo.n_read < 5) {
        std::fprintf(stderr,
            "whitesea: [ours] WARNING: ds4.txt 几何参数只读到 %d/5 项（%s）\n"
            "     其余用默认值。如果输出乱码，先查这里。\n",
            p_->geo.n_read, p_->geo.missing.c_str());
    } else {
        std::fprintf(stderr,
            "whitesea: [ours] geo: %d 层  hd=%d  ix_hd=%d  win=%d  src=%zu 个\n",
            p_->geo.n_layers, p_->geo.hd, p_->geo.ix_hd,
            p_->geo.win_ring, p_->geo.src_layers.size());
    }

    std::fprintf(stderr, "whitesea: [hand] 打开完成 %.0f ms  dim %d vocab %d ctx %d\n",
                 p_->st.load_ms, (int) p_->m->dim(), (int) p_->m->vocab(), p_->max_ctx);
    p_->kv_entered = true;   // [2026-12-12 06:11] let run() know it must not feed
    return true;
}

// ---------------------------------------------------------------------------
//  跑
//
//  这是右手唯一的动作：给 tokens，出 tokens。
//  内部就是 hand_main.cpp 2712~2784 那段，没别的东西。
// ---------------------------------------------------------------------------
bool HandDecode::run(const int32_t* in, int n_in, int n_out,
                     std::vector<int>& out, std::string& err) {
    out.clear();
    if (!p_->is_open || !p_->m) {
        err = "HandDecode::run: 还没 open()";
        return false;
    }
    // [ours 2026-12-11] 装过 KV 时允许 n_in == 0：这时 KV 已经填好，只做生成
    // [2026-12-12 06:13] from_kv means: the KV is already in, so do not feed the
    // whole prompt again - but the tokens do arrive, because the last one is needed
    // for the head's logits.
    // [2026-12-12] 恢复 from_kv。之前写死 false 是为了对比排查（那时怀疑 kv_entered
    // 在没跑 enter_with_kv 时也读 1）；现在 enter_with_kv 已经实测成功（日志 enter_with_kv ok），
    // KV 就在模型里，不需要再把 prompt 喂一遍。
    // 图片那条更明显：注入的是 embedding 行，根本没有 token 可喂。
    const bool from_kv = p_->kv_entered;
    if (!from_kv && (in == nullptr || n_in <= 0)) {
        err = "HandDecode::run: 输入为空";
        return false;
    }
    // 只清"这一次 run"的字段。load_ms 是 open() 留下的，不能清
    // （第一版整个 HandDecodeStats{} 覆盖，结果 load 显示 0 ms，踩过）
    p_->st.prompt_ms = 0.0;
    p_->st.decode_ms = 0.0;
    p_->st.n_prompt  = 0;
    p_->st.n_decoded = 0;

    whitesea::ds4::Model& m = *p_->m;

    // ---- ① 喂 prompt ---------------------------------------------------
    // 注意：不要写 m.reset()。reset() 里 cudaMemsetAsync(l.win,...)，
    // 某些层的 l.win 在 load 后还没分配 -> 空指针，就是 12-10 那晚崩 9 轮的原因。
    m.begin_request();

    int window = (int) m.feed_unit();
    if (window < 16) window = 16;

    const auto tp0 = Clock::now();
    if (!from_kv) {                       // [ours] 装过 KV 就不喂了
        for (int a = 0; a < n_in; ) {
            const int T = (window < n_in - a) ? window : (n_in - a);
            const bool last = (a + T == n_in);
            // logits_rows：最后一个窗口必须传 1（别的传 0）。踩过。
            if (!m.feed(in + a, T, last ? 1 : 0, err)) {
                err = "HandDecode::run: feed 失败: " + err;
                return false;
            }
            a += T;
        }
    } else if (in != nullptr && n_in > 0) {
        // [2026-12-12] from_kv 模式下要把 in 里**全部** token 喂进去，不能只喂最后一个。
        // 踩过：只喂 in[n_in-1]，前面几个问题 token 全被丢掉，模型只看到半个问题，
        // 于是复读（58241 58241 58241 ...）。KV 已经装到 pos n_pos，feed 从那里往后接。
        if (!m.feed(in, n_in, 1, err)) {
            err = "HandDecode::run: feed failed: " + err;
            return false;
        }
    }
    {
        std::vector<float> lg;
        if (m.logits(lg) && lg.size() >= 3)
            std::fprintf(stderr, "[kv] right-hand logits after feed: %.6g %.6g %.6g (n=%zu)\n",
                         lg[0], lg[1], lg[2], lg.size());
        else
            std::fprintf(stderr, "[kv] right-hand logits: unavailable\n");
        fflush(stderr);
    }
    p_->st.prompt_ms = ms_since(tp0);
    p_->st.n_prompt = n_in;

    // ---- ② 生成 --------------------------------------------------------
    if (n_out > 0) {
        const auto td0 = Clock::now();
        unsigned long long counter = 0;
        long long st_step_us = 0, st_sample_us = 0, st_n = 0;
        // greedy（temperature 0）：确定性，好对比，也省得引入随机
        // [2026-12-12] 原来是 (0, 1.0, 1, 0, ...) 纯 greedy：同一个上下文永远选同一个字，
// 必然复读（实测吐出 123528 123528 123528...）。改成正常采样。
        // [2026-12-12] Strata 的首次 forward 会吐出 NaN —— 实测短 prompt 第 1 次是 nan、
        // 第 2 次就正常；长 prompt 每个 chunk 的第一行都是 nan。这是 Strata 自己早就有的
        // 毛病（拿它跑 R1 也是同样的复读 + nan），不是我们这套改动引入的。
        //
        // 注意：m.logits() 读到的和 [sample] 打印的不是同一份缓冲（一个主机一个设备），
        // 所以只能看「采样结果」本身：第一个 token 出来是 0（NaN 的 argmax）就重算一次。
        int tok = m.sample(0.7f, 0.9f, 40, 0.05f, (uint64_t) counter + 1, counter++);
        if (tok == 0) {
            std::fprintf(stderr, "[kv] first token is 0 (nan logits), recomputing once\n");
            fflush(stderr);
            if (!m.feed(in + (n_in - 1), 1, 1, err)) {
                err = "HandDecode::run: recompute failed: " + err;
                return false;
            }
            tok = m.sample(0.7f, 0.9f, 40, 0.05f, (uint64_t) counter + 1, counter++);
            std::fprintf(stderr, "[kv] after recompute first token = %d\n", tok);
            fflush(stderr);
        }

        for (;;) {
            if (tok < 0) {
                err = "HandDecode::run: 采样失败";
                return false;
            }
            out.push_back(tok);
            if (tok == 1) break;                          // EOS
            if ((int) out.size() >= n_out) break;         // 够了
            // [ours 2026-12-12] split the two so a slow sample cannot hide inside step's time
            const auto ts0 = Clock::now();
            if (!m.step(tok, true, err)) {
                err = "HandDecode::run: step 失败: " + err;
                return false;
            }
            const auto ts1 = Clock::now();
            tok = m.sample(0.7f, 0.9f, 40, 0.05f, (uint64_t) counter + 1, counter++);
            const auto ts2 = Clock::now();
            st_step_us += std::chrono::duration_cast<std::chrono::microseconds>(ts1 - ts0).count();
            st_sample_us += std::chrono::duration_cast<std::chrono::microseconds>(ts2 - ts1).count();
            ++st_n;
        }
        p_->st.decode_ms = ms_since(td0);
        p_->st.n_decoded = (int) out.size();

        if (st_n > 0)
            std::fprintf(stderr, "whitesea: [hand] per token: step %.2f ms, sample %.2f ms (%lld tokens)\n",
                         (double) st_step_us / 1000.0 / (double) st_n,
                         (double) st_sample_us / 1000.0 / (double) st_n, st_n);
        std::fprintf(stderr,
                     "whitesea: [hand] prompt %d token %.0f ms | decode %d token %.0f ms (%.2f t/s)\n",
                     p_->st.n_prompt, p_->st.prompt_ms,
                     p_->st.n_decoded, p_->st.decode_ms,
                     p_->st.decode_ms > 0 ? 1000.0 * p_->st.n_decoded / p_->st.decode_ms : 0.0);
    } else {
        std::fprintf(stderr, "whitesea: [hand] 只注入 %d token，%.0f ms\n",
                     p_->st.n_prompt, p_->st.prompt_ms);
    }
    if (p_->m) {
        const whitesea::ds4::Stats s = p_->m->stats();
        const double tok = s.tokens > 0 ? (double) s.tokens : 1.0;
        std::fprintf(stderr,
                     "[hand] store: %.1f%% RAM (%.1f hit %.1f miss per token); read %.1f MB a token; "
                     "waited %.1f ms a token; slots %lld of %lld\n",
                     100.0 * (double) s.store_hits / (double) (s.store_hits + s.store_misses + 1),
                     (double) s.store_hits, (double) s.store_misses,
                     (double) s.store_bytes / 1e6, s.store_wait_ms / tok,
                     (long long) s.store_slots, (long long) s.store_slots_max);
        std::fprintf(stderr, "[hand] per-token: layers %.1f ms, cpu lane %.1f ms, gpu wait %.1f ms\n",
                     s.layer_ms / tok, s.cpu_ms / tok, s.gpu_wait_ms / tok);
        std::fprintf(stderr,
                     "[hand] detail: layer %.1f head %.1f engram %.1f | prof %.1f %.1f %.1f %.1f %.1f %.1f\n",
                     s.layer_ms / tok, s.head_ms / tok, s.engram_ms / tok,
                     s.prof_ms[0] / tok, s.prof_ms[1] / tok, s.prof_ms[2] / tok,
                     s.prof_ms[3] / tok, s.prof_ms[4] / tok, s.prof_ms[5] / tok);
        fflush(stderr);
    }
    return true;
}

// ---------------------------------------------------------------------------
//  关闭
// ---------------------------------------------------------------------------
void HandDecode::save_profile() {
    if (p_->m) p_->m->save_profile();
}

void HandDecode::close() {
    std::fprintf(stderr, "[HandDecode] close: m=%p\n", (void*) p_->m.get());
    p_->is_open = false;
    p_->m.reset();
    p_->st = HandDecodeStats{};
}

bool HandDecode::is_open() const { return p_->is_open; }

// [ours 2026-12-12] 形状：没 open 时返回 0，不假装知道
int HandDecode::dim() const { return (p_->is_open && p_->m) ? (int) p_->m->dim() : 0; }
int HandDecode::vocab() const { return (p_->is_open && p_->m) ? (int) p_->m->vocab() : 0; }

// ===========================================================================
//  dump_slot —— 把当前状态按 Strata 自己的格式导出来（调试用）
// ===========================================================================
//  目的：和 enter_with_kv 手拼的 slot 做字节级对比，找出到底哪一块不一样。
//  它不是对外功能，只是排错的手电筒。


// [ours 2026-12-11] 视觉转发：一张 RGB 图 → span（BF16）
bool HandDecode::encode_image_ours(const uint8_t* rgb, int width, int height,
                                   std::vector<uint16_t>& span, std::string& err) {
    if (!p_->is_open || !p_->m) {
        err = "HandDecode::encode_image_ours: 还没 open()";
        return false;
    }
    span.clear();
    if (!p_->m->encode_image(rgb, width, height, span, err)) {
        err = "encode_image 失败: " + err;
        return false;
    }
    return true;
}

int HandDecode::image_token_ours() const {
    if (!p_->is_open || !p_->m) return -1;
    return p_->m->image_token();
}





// ---------------------------------------------------------------------------
//  全局唯一的那只右手
// ---------------------------------------------------------------------------
HandDecode& hand_decode() {
    static HandDecode h;
    return h;
}

}  // namespace ours
