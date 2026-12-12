// hand_geo.hpp —— 从 ds4.txt 读几何参数（右手用）
// ============================================================================
// 为什么需要这个文件
// ----------------------------------------------------------------------------
// hand_decode_ours.cpp 的 enter_with_kv() 里原来写死了这些：
//
//     constexpr size_t kHd     = 512;    // head_dim
//     constexpr size_t kIxHd   = 128;    // index_head_dim
//     constexpr size_t kWinRing = 128;   // sliding_window
//     static const int kSrcLayers[] = {2, 8, 14, 20};   // kv_source_layer_ids
//     for (int il_l = 0; il_l < 40; ++il_l)             // num_hidden_layers
//
// 这些数 ds4.txt 里全都有，写死的后果是：
//   - 换模型 / 改配置 → **不报错**，slot 里的数据静默错位 → 输出乱码
//   - 排查时得从解出来的字反推是哪一层开始错，极难
//
// 为什么不用 Model 的接口
// ----------------------------------------------------------------------------
// whitesea::ds4::Model 只暴露 dim() / vocab() / max_context() / pos()，
// 没有 sliding_window 或 kv_source_layer_ids 的 getter。改上游加 getter
// 也可以，但那就多一处要跟上游更新的地方。
//
// 所以这里自己读：ds4.txt 就是「key value」的纯文本，open() 拿到的 pack
// 参数就是那个目录。
//
// 用法
// ----------------------------------------------------------------------------
//     HandGeo geo = HandGeo::load(pack);       // pack = maya-ds4 目录
//     if (!geo.missing.empty()) {
//         fprintf(stderr, "ds4: [ours] geo: 以下项没读到，用默认值: %s\n",
//                 geo.missing.c_str());
//     }
//     // 然后 geo.hd / geo.ix_hd / geo.win_ring / geo.n_layers / geo.src_layers
//
// 关键：读不到**不是静默用默认值**，而是记进 missing，让调用方打出来。
// ============================================================================
#ifndef WHITESEA_DS4_HAND_GEO_HPP
#define WHITESEA_DS4_HAND_GEO_HPP

#include <string>
#include <vector>

namespace whitesea {
namespace ds4 {

struct HandGeo {
    // V4.1-Flash 的默认值（读不到时用这些）
    int n_layers = 40;                        // num_hidden_layers
    int hd       = 512;                       // head_dim
    int ix_hd    = 128;                       // index_head_dim
    int win_ring = 128;                       // sliding_window
    std::vector<int> src_layers = {2, 8, 14, 20};   // kv_source_layer_ids

    // 读到了几项 / 哪几项没读到（"" = 全读到了）
    int n_read = 0;
    std::string missing;

    // 从 pack 目录读 ds4.txt。文件不存在 / 某行格式不对 → 记进 missing，不抛异常。
    static HandGeo load(const std::string& pack_dir);

    // 从已经打开的 FILE* 读（测试用）
    static HandGeo parse(const char* text, size_t len);
};

}   // namespace ds4
}   // namespace whitesea

#endif   // WHITESEA_DS4_HAND_GEO_HPP
