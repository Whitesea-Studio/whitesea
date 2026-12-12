// ===========================================================================
//  iq_speed.cpp —— 单个 IQ1_S kernel 到底多快
//
//  要回答的问题：
//    12-09 算出「读内存 38 ms + 算 17 ms = 55 ≈ 实测 56」，看起来完全串行。
//    但也可能是：内存带宽根本没跑满，38 这个数本身虚高。
//    分不清这两种，就不知道该不该做 double buffer。
//
//  怎么分：
//    ① 先把同样的数据用 memcpy 搬一遍 —— 这是纯带宽，硬件上限
//    ② 再让 iq1s kernel 跑一遍 —— 这是"读 + 算"
//    ③ 两者一比：
//         差不多  -> 带宽已经饱和，double buffer 没用（只能压缩数据）
//         慢很多  -> 有空间，double buffer 值得做
//
//  注意：数据是随机造的，但格式合法（IQ1_S 的 block 结构 + 合法的 fp16 缩放）。
//        算出来的数是垃圾，但耗时是真的。
// ===========================================================================

// 直接 include 实现文件，为的是拿到 own_rows / iq1s_rows_n（它们不在 header 里）。
// 这是测试程序的写法，不改上游任何东西。
#include "ds4_iq_cpu.cpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
    g_codes_ok = true;              // (iq_cpu_own_rows 的前置条件)

    const int K = 2048;                                     // 输入维度
    const int rows = 2304;                                   // 一个专家一个矩阵的行数
    const size_t rb = ggml_row_size(GGML_TYPE_IQ1_S, K);     // 一行多少字节
    const size_t total = rb * (size_t) rows;
    printf("\n=== 单个 IQ1_S kernel 速度 ===\n");
    printf("K %d, 行 %d, 一行 %.0f 字节, 共 %.2f MB\n", K, rows, (double) rb, total / 1048576.0);

    // ---- 造权知：随机字节 + 每块一个合法 fp16 缩放 ----
    std::vector<uint8_t> w(total);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st;
    };
    for (auto& b : w) b = (uint8_t) next();
    const size_t bb = ggml_type_size(GGML_TYPE_IQ1_S);
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        std::memcpy(&w[o], &d, sizeof d);
    }

    // ---- 造激活（q8_K），4 个 token ----
    const int nt = 4;
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, K);
    std::vector<uint8_t> act(ab * (size_t) nt);
    std::vector<float> x((size_t) K);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    q8->from_float(x.data(), act.data(), K);        // (全 0 激活，合法即可)
    for (int t = 1; t < nt; ++t) std::memcpy(act.data() + ab * (size_t) t, act.data(), ab);

    std::vector<const void*> ap((size_t) nt);
    std::vector<float> outbuf((size_t) nt * (size_t) rows);
    std::vector<float*> op((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        ap[(size_t) t] = act.data() + ab * (size_t) t;
        op[(size_t) t] = outbuf.data() + (size_t) t * (size_t) rows;
    }

    // ---- ① 纯带宽：把同样多的字节 memcpy 一遍 ----
    std::vector<uint8_t> dst(total);
    const int bw_rep = 20;
    auto t0 = Clock::now();
    for (int i = 0; i < bw_rep; ++i) std::memcpy(dst.data(), w.data(), total);
    const double bw_ms = ms(t0) / bw_rep;
    const double bw_gbs = total / (bw_ms / 1000.0) / 1e9;

    // ---- ② kernel：读 + 算 ----
    const int kn_rep = 20;
    t0 = Clock::now();
    for (int i = 0; i < kn_rep; ++i) iq1s_rows_n(w.data(), rb, K, ap.data(), nt, op.data(), 0, rows);
    const double kn_ms = ms(t0) / kn_rep;
    const double kn_gbs = total / (kn_ms / 1000.0) / 1e9;

    printf("\n  ① 纯 memcpy（纯带宽）      %.3f ms   %.1f GB/s\n", bw_ms, bw_gbs);
    printf("  ② iq1s kernel（读+解包+算） %.3f ms   %.1f GB/s（有效）\n", kn_ms, kn_gbs);
    printf("\n  比值 kernel/带宽 = %.2fx\n", kn_ms / bw_ms);

    printf("\n=== 判读 ===\n");
    if (kn_ms / bw_ms < 1.15) {
        printf("  差不多 -> 带宽已经饱和，double buffer 拿不到收益，只能压缩数据\n");
    } else if (kn_ms / bw_ms < 1.6) {
        printf("  略慢 -> 有一部分重叠了，double buffer 可能拿到一半\n");
    } else {
        printf("  明显慢 -> 读和算基本串行，double buffer 有真空间\n");
    }
    printf("\n（这是单线程跑 4 个 token；引擎里 16 线程同时跑 6 个专家）\n\n");
    return 0;
}
