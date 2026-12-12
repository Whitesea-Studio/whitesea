// ===========================================================================
//  hand_decode_test.cpp —— 验证「右手是个黑盒」
//
//  它只做三件事，正好是主人定的对外三样东西：
//    ① 开关：HandDecode::enabled()          （读 OURS_HAND）
//    ② 输入：open() + run(tokens)           （给一串 token）
//    ③ 输出：out                            （拿一串 token）
//
//  除此之外它不碰任何内部：
//    · 不知道有 Model 这个东西
//    · 不知道 KV / attention / 专家 / store
//    · 不 include ds4_model.hpp
//  这一点是验收标准：**如果这个文件能不靠任何引擎内部头文件编过并跑通，
//  说明右手真的封住了。**
//
//  用法：
//    set OURS_HAND=1
//    hand-decode-test <pack> [max_context] [n_out]
// ===========================================================================

#include "hand_decode_ours.hpp"
#include "hand_geo.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    // ---- ① 开关 --------------------------------------------------------
    std::printf("=== 右手黑盒测试 ===\n");

    // [ours 2026-12-11] 几何参数自检：读 ds4.txt，打得出来的东西和硬编码的比
    if (const char* gt = std::getenv("OURS_GEO_TEST")) {
        if (gt[0] == '1') {
            const std::string pack_dir = "E:\\Whitesea\\Whitesea-data\\models\\deepseek-v4.1-flash-IST-DAS-1.75bpw\\maya-ds4";
            const whitesea::ds4::HandGeo geo = whitesea::ds4::HandGeo::load(pack_dir);
            std::printf("\n=== 几何自检 ===\n");
            std::printf("  读到 %d/5 项%s%s\n", geo.n_read,
                        geo.missing.empty() ? "" : "  missing: ", geo.missing.c_str());
            std::printf("  n_layers   %d   (写死的 40)\n", geo.n_layers);
            std::printf("  hd         %d   (写死的 512)\n", geo.hd);
            std::printf("  ix_hd      %d   (写死的 128)\n", geo.ix_hd);
            std::printf("  win_ring   %d   (写死的 128)\n", geo.win_ring);
            std::printf("  src_layers ");
            for (int v : geo.src_layers) std::printf("%d ", v);
            std::printf("  (写死的 2 8 14 20)\n");
            std::printf("  判定: %s\n", (geo.n_read == 5 &&
                        geo.n_layers == 40 && geo.hd == 512 && geo.ix_hd == 128 &&
                        geo.win_ring == 128 && geo.src_layers.size() == 4)
                        ? "全部和硬编码一致 —— 可以放心替换" : "有对不上的，替换前先查");
        }
    }


    if (!ours::HandDecode::enabled()) {
        std::printf("OURS_HAND 没开，不跑。\n");
        std::printf("（这就是开关：没开时整条路不启用，调用方走原来的路）\n");
        return 0;
    }
    std::printf("开关: OURS_HAND=1，启用\n");

    const char* pack = (argc > 1) ? argv[1] : nullptr;
    if (pack == nullptr) {
        std::printf("用法: hand-decode-test <pack> [max_context] [n_out]\n");
        return 2;
    }
    const int max_ctx = (argc > 2) ? std::atoi(argv[2]) : 4096;
    const int n_out   = (argc > 3) ? std::atoi(argv[3]) : 20;

    std::string err;

    // ---- ② 输入 --------------------------------------------------------
    ours::HandDecode& h = ours::hand_decode();
    std::printf("打开 %s ...\n", pack);
    std::fflush(stdout);
    if (!h.open(pack, max_ctx, "", err)) {
        std::printf("打开失败: %s\n", err.c_str());
        return 1;
    }

    // [ours 2026-12-11] 视觉实验：OURS_VISION_TEST=1 时，open 完就编一张图
    if (const char* vt = std::getenv("OURS_VISION_TEST")) {
        if (vt[0] == '1') {
            const int itok = h.image_token_ours();
            std::printf("\n=== 视觉实验 ===\n");
            std::printf("  image_token: %d %s\n", itok, itok >= 0 ? "(视觉塔已加载)" : "(没加载，图看不了)");
            if (itok >= 0) {
                // 672x672 的棋盘图（8 格），RGB
                const int W = 672, H = 672;
                std::vector<uint8_t> rgb((size_t) W * H * 3);
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const int cell = ((x / 84) + (y / 84)) & 1;
                        const uint8_t v = cell ? 240 : 16;
                        const size_t o = ((size_t) y * W + x) * 3;
                        rgb[o + 0] = v;
                        rgb[o + 1] = v;
                        rgb[o + 2] = v;
                    }
                }
                std::printf("  图: %dx%d 棋盘\n", W, H);
                std::vector<uint16_t> span;
                std::string verr;
                const auto t0 = std::chrono::steady_clock::now();
                if (!h.encode_image_ours(rgb.data(), W, H, span, verr)) {
                    std::printf("  encode_image 失败: %s\n", verr.c_str());
                } else {
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("  span: %zu 个 BF16，用时 %.0f ms\n", span.size(), ms);
                    const int dim = 5120;
                    const size_t n_pos = span.size() / (size_t) dim;
                    std::printf("  = %zu 个位置 x %d 维\n", n_pos, dim);
                    // 统计非零和数值范围
                    size_t nz = 0;
                    float mn = 1e30f, mx = -1e30f;
                    for (size_t i = 0; i < span.size(); ++i) {
                        const uint16_t b = span[i];
                        float f;
                        std::memcpy(&f, &b, 2);  // 粗糙：按半精度位模式看
                        if (b != 0) ++nz;
                        const uint32_t u = (uint32_t) b << 16;
                        float g;
                        std::memcpy(&g, &u, 4);
                        if (g < mn) mn = g;
                        if (g > mx) mx = g;
                    }
                    std::printf("  非零: %zu / %zu (%.1f%%)\n", nz, span.size(), 100.0 * nz / span.size());
                    std::printf("  前 8 个原始位: ");
                    for (int i = 0; i < 8 && i < (int) span.size(); ++i) std::printf("%04x ", span[i]);
                    std::printf("\n");
                    std::printf("  判定: %s\n", nz > 0 ? "有数值 —— 视觉塔在出东西" : "全零 —— 塔在但没算");
                }
            }
        }
    }

    // ---- ②b 带着现成的 KV 进来（左手注入的成果）-------------------------
    // [ours 2026-12-11] 这是「两只手接起来」的验证入口：
    //   环境变量 OURS_KV_IN   = 中性 KV 文件路径
    //   环境变量 OURS_KV_POS  = 这份 KV 覆盖多少个位置
    //   环境变量 OURS_KV_TOK  = "100,137" 这样的 prompt token 列表
    //
    // 走这条路时**不喂 prompt**，直接从 KV 接着生成 —— 这就是「右手只出 token」。
    const char* kv_in = std::getenv("OURS_KV_IN");
    if (kv_in && *kv_in) {
        std::string kverr;
        const int64_t n_pos = (const char*) std::getenv("OURS_KV_POS") ? std::atoll(std::getenv("OURS_KV_POS")) : 0;
        std::vector<int32_t> toks;
        if (const char* ts = std::getenv("OURS_KV_TOK")) {
            int acc = -1;
            for (const char* c = ts; ; ++c) {
                if (*c >= '0' && *c <= '9') { acc = (acc < 0 ? 0 : acc * 10) + (*c - '0'); }
                else {
                    if (acc >= 0) toks.push_back(acc);
                    acc = -1;
                    if (*c == 0) break;
                }
            }
        }
        if (n_pos <= 0 || toks.empty() || (int64_t) toks.size() != n_pos) {
            std::printf("OURS_KV_POS / OURS_KV_TOK 不对：pos=%lld tok=%zu\n", (long long) n_pos, toks.size());
            return 2;
        }
        std::FILE* kf = std::fopen(kv_in, "rb");
        if (!kf) { std::printf("打不开 KV 文件: %s\n", kv_in); return 1; }
        std::fseek(kf, 0, SEEK_END);
        const long ksz = std::ftell(kf);
        std::fseek(kf, 0, SEEK_SET);
        std::vector<uint8_t> blob((size_t) ksz);
        if (std::fread(blob.data(), 1, (size_t) ksz, kf) != (size_t) ksz) {
            std::fclose(kf); std::printf("读 KV 文件失败\n"); return 1;
        }
        std::fclose(kf);
        std::printf("带着 KV 进来: %ld B, %lld 位置, %zu 个 token\n", ksz, (long long) n_pos, toks.size());

        const auto tk0 = std::chrono::steady_clock::now();
        if (!h.enter_with_kv(blob.data(), blob.size(), n_pos, toks.data(), (int) toks.size(), kverr)) {
            std::printf("enter_with_kv 失败: %s\n", kverr.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
        std::printf("KV 装好了（%.0f ms）\n", ms);

        // 直接生成：不喂 prompt
        std::vector<int> out;
        // [ours 2026-12-11] 传 n_in=0：KV 连最后 128 个位置都补算好了，直接出 token，不再喂任何东西
        const auto td0 = std::chrono::steady_clock::now();
        if (!h.run(nullptr, 0, n_out, out, kverr)) {
            std::printf("接着生成失败: %s\n", kverr.c_str());
            return 1;
        }
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("生成 %zu 个:", out.size());
        for (int t : out) std::printf(" %d", t);
        std::printf("\n%.0f ms (%.2f t/s)\n", dms, out.empty() ? 0.0 : out.size() * 1000.0 / dms);


        h.close();
        return 0;
    }

    // 一串 token。内容无关紧要，这里只要"跑满层"。
    // [ours 2026-12-11] 正常路径的 prompt：环境变量 OURS_KV_TOK 给了就用它，否则 1..5
    std::vector<int32_t> in_owned;
    if (const char* ts = std::getenv("OURS_KV_TOK")) {
        int acc = -1;
        for (const char* c = ts; ; ++c) {
            if (*c >= '0' && *c <= '9') { acc = (acc < 0 ? 0 : acc * 10) + (*c - '0'); }
            else {
                if (acc >= 0) in_owned.push_back(acc);
                acc = -1;
                if (*c == 0) break;
            }
        }
    }
    if (in_owned.empty()) in_owned = {1, 2, 3, 4, 5};
    const int32_t* in = in_owned.data();
    const int n_in = (int) (sizeof(in) / sizeof(in[0]));

    std::vector<int> out;
    std::printf("run: 输入 %d token，要 %d token ...\n", n_in, n_out);
    std::fflush(stdout);
    const int n_in_real = (int) in_owned.size();
    if (!h.run(in, n_in_real, n_out, out, err)) {
        std::printf("run 失败: %s\n", err.c_str());
        h.close();
        return 1;
    }

    // ---- ③ 输出 --------------------------------------------------------
    std::printf("\n=== 结果 ===\n");


    std::printf("输出 %d 个 token: ", (int) out.size());
    for (int t : out) std::printf("%d ", t);
    std::printf("\n");

    h.save_profile();   // [2026-12-12] before close: the store's heat dies with the model
    h.close();
    return 0;
}
