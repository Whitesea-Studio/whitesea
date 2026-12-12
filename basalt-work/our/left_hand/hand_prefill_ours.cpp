// ===========================================================================
//  hand_prefill_ours.cpp —— 左手（注入）的实现
//
//  做法见头文件的注释。这里只说三件事：
//
//  ① 里面是什么：一个 Whitesea 的 ModelFile + Started（model + session）。
//     左手不自己造模型，就调 session->prefill_chunk()。
//
//  ② 为什么这么写：prefill 的活 Whitesea 已经做对了（122 t/s 实测），
//     重写一遍不会更快，只会多一处要维护的代码。等核心写完，
//     把这个 Impl 换掉就行，头文件不动。
//
//  ③ 参数：内部固定开两个开关，都是今晚实测出来的，不是猜的：
//     · expert_cache = 240    （6 个/层。不限制会装到 20/层把卡占满）
//     · kv_resident  = 1      （KV 全走 pinned RAM，上下文能开 16 倍）
//     要改的话改下面常量，改完记得重测一遍注入速度。
//
//  回退：OURS_HAND_PREFILL 不设或设 0 -> enabled() 为 false，整条路不启用。
// ===========================================================================

#include "hand_prefill_ours.hpp"

#include "whitesea/core/model_file.hpp"
#include "whitesea/core/conversation_cache.hpp"
#include "whale_kv.hpp"   // [ours] ConversationKv 的完整定义
#include "whitesea/models/builtin.hpp"
#include "whitesea/platform/file.hpp"
#include "whitesea/log.hpp"
#include "whitesea/model/adapter.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include "hand_switch.hpp"

// [ours 2026-12-12] session 那个模块交出来的 KV 扁平缓冲（模块内静态，不跨模块分配/释放）
extern "C" size_t whitesea_ds4_saved_cells_count();
extern "C" void whitesea_ds4_saved_cell_info(size_t i, int32_t* ratio, int64_t* cells,
                                              uint64_t* kb, uint64_t* vb,
                                              const uint8_t** kdata, const uint8_t** vdata,
                                              uint64_t* pb, const uint8_t** pdata);

namespace ours {
namespace {

// 今晚实测出来的两个数（见头文件"关键约束"）
constexpr int kExpertCacheSlots = 240;    // 6 个/层 × 40 层
constexpr int64_t kKvResident = 1;       // KV 走 pinned RAM

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

// ---------------------------------------------------------------------------
//  Impl
// ---------------------------------------------------------------------------
struct HandPrefill::Impl {
    // [ours 2026-12-12] 注入完抓下来的那份 KV（中性格式），produce_neutral_kv 直接交出去
    std::vector<uint8_t> kv_blob;
    whitesea::core::ModelFile file;
    whitesea::model::Started started;
    whitesea::model::ModelSession* session = nullptr;

    int dim = 0;
    int vocab = 0;
    int context = 0;
    HandPrefillStats stats;
};

HandPrefill::HandPrefill() : p_(new Impl()) {}

HandPrefill::~HandPrefill() { close(); }

bool HandPrefill::enabled() {
    return ours::env_switch("OURS_HAND_PREFILL");
}

bool HandPrefill::open(const std::string& pack, int max_context, const std::string& profile, std::string& err) {
    if (is_open()) close();
    const auto t0 = Clock::now();

    // ---- 读包 ----
    std::string merr;
    // [ours 2026-12-11] pack 可以是逗号串（多个 GGUF 分片）：meta 只从**第一个**文件读，
    // 剩下的交给 LoadRequest.paths。这样同一份代码既能跑 .whitesea，也能直接跑 GGUF 分片 ——
    // 是「包坏了」还是「引擎坏了」，用两种数据一跑就分开了。
    const std::string meta_file = pack.find(',') == std::string::npos ? pack : pack.substr(0, pack.find(','));
    if (!p_->file.open(meta_file, merr) || !p_->file.load_meta(merr) || !p_->file.register_gguf_view(merr)) {
        err = "hand_prefill: --model: " + merr;
        return false;
    }

    // ---- 找这个包对应的 adapter ----
    // 跟 program/cli/startup.cpp:37 一样的做法：架构名在 gguf_kv.general.architecture，
    // 拿它去 registry 里找。不自己猜，也不硬编码 deepseek41。
    whitesea::models::register_builtin_models();
    const whitesea::core::Json* kv = p_->file.meta().get("gguf_kv");
    const whitesea::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    const std::string arch_name = (arch && arch->is_string()) ? arch->s : std::string();
    const whitesea::model::ModelAdapter* adapter = whitesea::model::find_adapter(arch_name);
    if (adapter == nullptr) {
        err = "hand_prefill: no adapter for architecture '" + arch_name + "'";
        return false;
    }

    // ---- 填 LoadRequest：只填必要的，其余用默认 ----
    whitesea::model::LoadRequest lreq;
    // [ours 2026-12-11] pack 允许是逗号分隔的多个文件：GGUF 分片也能直接喂给引擎
    // （adapter.hpp 的 LoadRequest.paths: "pack or GGUF shards"），用来把「包坏了」和「引擎坏了」分开。
    lreq.paths.clear();
    // [ours 2026-12-11] 逗号分隔的多个路径：按 ',' 切，空段跳过
    for (size_t at = 0; at <= pack.size();) {
        const size_t next = pack.find(',', at);
        const size_t end = (next == std::string::npos) ? pack.size() : next;
        if (end > at) lreq.paths.push_back(pack.substr(at, end - at));
        if (next == std::string::npos) break;
        at = next + 1;
    }
    if (lreq.paths.empty()) lreq.paths.push_back(pack);

    // [ours 2026-12-12] 专家仓库固定大小，不走「按空闲内存自动算」。
    // 原因：两只手各自按空闲内存算，各留 12 GB 余量 —— 加起来 21 GB，直接爆物理内存。
    // 主人定的：两边各 7.5 GB，固定死。
    {
        // 主人 2026-12-12 定的：左手不给内存，专家全从盘读。
        // 理由：注入要一千多个专家、每个只用一次，放进内存等于白放；
        // 而它是顺序读（1.7 s 左右），慢一点只是等一等，不占内存才是真的。
        // 内存全省出来给右手的生成仓库 + dense。
        // resident_budget = 0 在引擎里是「按空闲内存自动算」，不是「不用」——
        // 真正关掉的是 diag_tier_ram：固定每层放几个专家进内存，0 = 一个都不放。
        const char* env = std::getenv("OURS_LEFT_TIER_RAM");
        lreq.diag_tier_ram = env ? std::atoi(env) : 0;   // 0 = 每层 0 个在 RAM，全从盘读
        std::fprintf(stderr, "[hand] left hand RAM tier: %d experts/layer (0 = all from disk)\n", lreq.diag_tier_ram);
    }
    // [ours-dbg 2026-12-11] OURS_DUMP=<dir> 时把每层中间结果落盘：验「权重是不是 0」
    {
        static const std::string dump_dir = [] { const char* v = std::getenv("OURS_DUMP"); return v ? std::string(v) : std::string(); }();
        if (!dump_dir.empty()) {
            lreq.diag_dump = dump_dir;
            whitesea::log::info("ours hand_prefill", "diag_dump -> %s", dump_dir.c_str());
        }
    }
    lreq.max_context = max_context;
    lreq.sessions = 1;
    // [2026-12-12 07:58] The left hand is a GPU-heavy prefill: its CPU pool has no
    // work worth 15 threads, but 15 workers of its own plus the right hand's 15
    // oversubscribe this 16-thread machine and the right hand's forward went from
    // 42 ms to 326 ms a token (9.51 -> 1.14 tokens/s).
    lreq.pool_workers = 1;
    lreq.expert_cache = kExpertCacheSlots;
    lreq.kv_resident = kKvResident;
    lreq.profile_dir = whitesea::platform::install_root() + "/data/profiles";
    if (!profile.empty()) lreq.expert_profile = profile;

    // ---- 起 ----
    const whitesea::model::Result r = adapter->start(lreq, p_->started);
    if (!r.ok() || p_->started.sessions.empty()) {
        err = "hand_prefill: start failed: " + r.message;
        return false;
    }
    p_->session = p_->started.sessions.front().get();
    // [ours 2026-12-11] 照 src/model/gpu_check.cpp 的 record_gpu_trace：session 起来之后先 prepare()
    // 再喂 prompt。少了这一步，第一个 decode 窗口没有它的工作区，head 写不出来（logits 全 0）。
    {
        const whitesea::model::Result pr = p_->session->prepare();
        if (!pr.ok()) {
            err = "hand_prefill: session prepare failed: " + pr.message;
            return false;
        }
    }

    // ---- 形状 ----
    const whitesea::model::ModelDesc& d = p_->started.model->desc();
    p_->dim = d.n_embd;
    p_->vocab = d.n_vocab;
    p_->context = (int) p_->started.model->context();
    if (p_->context != 0 && max_context > p_->context) {
        whitesea::log::warn("ours hand_prefill", "the model kept %d of the %d tokens asked", p_->context, max_context);
    }

    p_->stats = HandPrefillStats{};
    p_->stats.load_ms = ms_since(t0);
    whitesea::log::info("ours hand_prefill", "open: %s, dim %d, vocab %d, ctx %d, %.0f ms",
                      pack.c_str(), p_->dim, p_->vocab, p_->context, p_->stats.load_ms);
    return true;
}


// [2026-12-12] 抓 KV 存进 kv_blob。run() 和 prefill_embeddings() 共用：
//   · 必须在 end_prompt() 之前调 —— 之后 session 的状态已经收了，
//     save_cells 会读到半截，实测崩在 0xC0000005。
//   · 抓下来存在 Impl 里，produce_neutral_kv() 只负责取出来打包。
void HandPrefill::capture_kv_into(Impl& pi, int64_t positions) {
    (void) pi;

    // [ours 2026-12-12] 先等 GPU 算完再抓 —— prefill_chunk 是异步的，
    // 不等就 save_cache 会读到还在飞的缓存（崩 0xC0000005）
    cudaDeviceSynchronize();
    std::vector<whitesea::core::ConversationKv> kv0;
    const whitesea::model::Result rs = pi.session->save_cells(kv0, positions);
    std::fprintf(stderr, "[hand] save_cells: ok=%d msg=%s n=%zu vec=%p cap=%zu\n", (int) rs.ok(), rs.message.c_str(), kv0.size(), (void*) &kv0, kv0.capacity());
    // [ours 2026-12-12] save_cells 把数据就地打包塞在 message 里（ConversationKv 跨函数会被踩）。
    // 格式：[uint64 n_layers][每层: int32 ratio, int64 cells, uint64 kb, uint64 vb, k, v]...
    // [ours 2026-12-12] 数据在 session 那个模块的静态缓冲里（跨模块传 std::string 会踩内存）
const size_t nl = whitesea_ds4_saved_cells_count();
    if (rs.ok() && nl > 0) {
        whale::Header h{};
        std::memcpy(h.magic, whale::kMagic, 8);
        h.version = 1;
        h.n_tokens = positions;
        // basalt 的 ConversationKv 不填 head_dim；右手那边从 ds4.txt 读几何，
        // 头里这两个只是信息，不参与计算。V4.1 固定：512 / 128。
        h.hd = 512;
        h.ix_hd = 128;
        h.n_heads = 64;
        h.format_hint = 0;
        h.win = 128;

        whale::Writer w(h);
        for (size_t li = 0; li < nl; ++li) {
            int32_t ratio = 0; int64_t cells = 0;
            uint64_t kb = 0, vb = 0;
            const uint8_t* kd = nullptr; const uint8_t* vd = nullptr;
            uint64_t pb = 0;
            const uint8_t* pd = nullptr;
            whitesea_ds4_saved_cell_info(li, &ratio, &cells, &kb, &vb, &kd, &vd, &pb, &pd);
            whale::LayerKvView v;
            v.kind = 0;
            v.ratio = ratio > 0 ? ratio : 1;
            v.k_bytes = kb;
            v.v_bytes = vb;
            v.k_scale_bytes = 0;
            v.v_scale_bytes = 0;
            // [2026-12-12] 窗口环放 pooled：右手拿它直接填 slot，不用按 token 重算
            v.pooled_bytes = pb;
            v.ckv_bytes = 0;
            v.ik_bytes = 0;
            w.begin_layer(v);
            if (kb && kd) w.put(kd, kb);
            if (vb && vd) w.put(vd, vb);
            if (pb && pd) w.put(pd, pb);   // 窗口环
        }
        pi.kv_blob = w.finish();
        std::fprintf(stderr, "[hand] KV captured: %zu bytes, %zu layers\n", pi.kv_blob.size(), nl);
    } else {
        std::fprintf(stderr, "[hand] save_cells gave nothing: ok=%d cells=%zu\n", (int) rs.ok(), nl);
    }
}

bool HandPrefill::run(const int32_t* in, int n_in, int64_t pos, int total_tokens,
                      float* logits, int n_logits, std::string& err) {
    // ========================================================================
    //  [ours 2026-12-11 04:40] 砍干净：左手只做「注入」
    // ========================================================================
    //  之前这里有「prefill n-1 + decode 1 拿 logits」那一段，那是为了验证而生，
    //  不是注入该干的事 —— 主人的原话：「左右手只留纯粹的各自功能多余的都不要留」。
    //
    //  现在：
    //    · logits / n_logits 参数保留（为了不破坏调用方），但**一律忽略**
    //    · 只调 prefill_chunk，把 KV 填好
    //    · 要拿 KV 走 produce_neutral_kv()
    //
    //  验证方式也随之改变：不再比 logits，而是「左手交 KV → 右手吃 → 出 token」。
    // ========================================================================
    (void) logits;
    (void) n_logits;

    if (p_->session == nullptr) {
        err = "hand_prefill: not open";
        return false;
    }
    if (in == nullptr || n_in <= 0) {
        err = "hand_prefill: empty prompt";
        return false;
    }
    const auto t0 = Clock::now();

    whitesea::model::PrefillRequest req;
    req.tokens = in;
    req.n_tokens = n_in;
    req.pos = pos;
    // rows_after：后面还有多少 token 要读。0 = 已知没有，那就把每一行都算满 40 层
    // （注入本来就要算满，不然 KV 是空的）
    req.rows_after = (total_tokens > 0 && total_tokens > pos + n_in) ? (total_tokens - pos - n_in) : 0;
    req.total_tokens = total_tokens > 0 ? total_tokens : (int) (pos + n_in);
    req.more = false;
    req.progress = [](int) {};

    const whitesea::model::Result r = p_->session->prefill_chunk(req);
    if (!r.ok()) {
        err = "hand_prefill: prefill_chunk failed: " + r.message;
        return false;
    }
    capture_kv_into(*p_, (int64_t) (pos + n_in));
    p_->session->end_prompt();

    p_->stats.prefill_ms = ms_since(t0);
    p_->stats.n_tokens = n_in;
    p_->stats.tps = p_->stats.prefill_ms > 0.0 ? n_in * 1000.0 / p_->stats.prefill_ms : 0.0;
    return true;
}


// ============================================================================
// produce_neutral_kv：左手「只填 KV」的对外接口
// ============================================================================
// 一次调用做完：save_cells 拿 5 个块 -> 按 whale::LayerKvView 拼成中性格式。
// 不做任何数值运算，纯内存搬运。空返回 = 失败。
std::vector<uint8_t> HandPrefill::produce_neutral_kv(int64_t positions, std::string& err) {
    if (p_->session == nullptr) {
        err = "produce_neutral_kv: the hand is not open";
        return {};
    }
    // [ours 2026-12-12] KV 在 run() 里注入完就抓好了，这里只是交出去。
    // （原来的实现重新 save_cells，那时 session 已 end_prompt，会崩）
    if (p_->kv_blob.empty()) {
        err = "produce_neutral_kv: nothing captured (run() did not save it)";
        return {};
    }
    return p_->kv_blob;
}

// [2026-12-12] 视觉归核心：图片先编码成 embedding 行，再当 prompt 的一部分注进去。
bool HandPrefill::encode_image(const uint8_t* data, size_t bytes,
                               std::vector<float>& rows, int& n_rows, int& nx, int& ny,
                               std::string& err) {
    rows.clear();
    n_rows = 0;
    nx = ny = 0;
    if (p_->session == nullptr) {
        err = "hand_prefill: 还没 open()";
        return false;
    }
    whitesea::model::ImageGrid grid;
    const whitesea::model::Result r = p_->session->encode_image(data, bytes, rows, n_rows, grid);
    if (!r.ok()) {
        err = "hand_prefill: encode_image: " + r.message;
        return false;
    }
    nx = grid.nx;
    ny = grid.ny;
    return true;
}

bool HandPrefill::prefill_embeddings(const float* rows, int n_rows, int64_t pos, int nx, int ny,
                                     std::string& err) {
    if (p_->session == nullptr) {
        err = "hand_prefill: 还没 open()";
        return false;
    }
    whitesea::model::ImageGrid grid;
    grid.nx = nx;
    grid.ny = ny;
    const whitesea::model::Result r = p_->session->prefill_embeddings(rows, n_rows, pos, grid);
    if (!r.ok()) {
        err = "hand_prefill: prefill_embeddings: " + r.message;
        return false;
    }
    // [2026-12-12] 跟 run() 一样把 KV 抓下来，否则 produce_neutral_kv() 拿不到东西：
    // 报 nothing captured (run() did not save it)。
    capture_kv_into(*p_, (int64_t) (pos + n_rows));
    p_->session->end_prompt();
    return true;
}

void HandPrefill::close() {
    p_->session = nullptr;
    p_->started.sessions.clear();
    p_->started.model.reset();
    p_->dim = p_->vocab = p_->context = 0;

}

bool HandPrefill::is_open() const { return p_->session != nullptr; }



int HandPrefill::dim() const { return p_->dim; }
int HandPrefill::vocab() const { return p_->vocab; }
int HandPrefill::context() const { return p_->context; }
const HandPrefillStats& HandPrefill::stats() const { return p_->stats; }

HandPrefill& hand_prefill() {
    static HandPrefill g;
    return g;
}

}  // namespace ours
