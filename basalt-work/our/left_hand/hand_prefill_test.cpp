// ===========================================================================
//  hand_prefill_test.cpp —— 左手的验收测试
//
//  要验证的三件事（跟右手那个验收一样的标准）：
//    ① 不 include 任何引擎头 -> 黑盒成立
//    ② open 成功 -> 模型能加载
//    ③ run 出数字 -> 注入真的在跑
//
//  用法：
//    hand_prefill_test.exe <pack.whitesea> [tokens]
//
//  默认注入 16384 个 token（合成 prompt，内容不重要，测的是速度）。
//  昨晚用引擎自己的 bench 测出来是 122 t/s（--expert-cache 240, --kv-resident 1）。
//  这个测试如果能跑到同一量级，左手就算验收通过。
// ===========================================================================

#include "hand_prefill_ours.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <pack> [tokens] [max_ctx] [kv_out] [ids]\n", argv[0]);
        return 2;
    }
    const std::string pack = argv[1];
    int n_tokens = argc >= 3 ? std::atoi(argv[2]) : 16384;
    if (n_tokens <= 0) {
        std::printf("tokens must be positive\n");
        return 2;
    }

    ours::HandPrefill& hand = ours::hand_prefill();
    std::string err;

    // ---- ① open ----
    std::printf("[test] opening %s (max_context %d) ...\n", pack.c_str(), argc >= 4 ? std::atoi(argv[3]) : 8192);
    const auto t0 = std::chrono::steady_clock::now();
    if (!hand.open(pack, argc >= 4 ? std::atoi(argv[3]) : 8192, std::string(), err)) {
        std::printf("[test] open FAILED: %s\n", err.c_str());
        return 1;
    }
    const double open_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[test] open ok  %.0f ms  dim=%d vocab=%d\n", open_ms, hand.dim(), hand.vocab());
    if (hand.vocab() <= 0) {
        std::printf("[test] vocab is %d: the shape was not filled, something is off\n", hand.vocab());
    }

    // ---- ② run ----
    // 合成的 token：都在词表内，循环用。测的是注入速度，不关心内容。
    // [ours 2026-12-11] 拿 logits：给的 token 少而实，就是验「注入完能不能采样」。
    // 用 200,300,400 这一组，和 Strata 喂同一个 prompt（它的输出是 4676,8811）。
    std::vector<int32_t> tokens((size_t) n_tokens);
    for (int i = 0; i < n_tokens; ++i) tokens[(size_t) i] = (int32_t) (100 + (i * 37) % 1000);
    if (argc >= 6) {   // [ours] 真 prompt：逗号分隔的 token id
        tokens.clear();
        const char* s = argv[5];
        while (*s) {
            while (*s == ',' || *s == ' ') ++s;
            if (!*s) break;
            tokens.push_back((int32_t) std::strtol(s, nullptr, 10));
            while (*s && *s != ',' && *s != ' ') ++s;
        }
        if (tokens.empty()) {
            std::printf("[test] ids parsed empty\n");
            return 2;
        }
        n_tokens = (int) tokens.size();
    }

    const int vocab = hand.vocab();
    std::vector<float> logits((size_t) (vocab > 0 ? vocab : 1) * 4, 0.0f);   // 最多 4 行
    const bool want_logits = (n_tokens <= 512 && vocab > 0);   // [ours] 200 也取，好对比长短 prompt 两条分支

    std::printf("[test] prefilling %d tokens%s ...\n", n_tokens, want_logits ? " (and taking logits)" : "");
    const auto t1 = std::chrono::steady_clock::now();
    const bool ok = hand.run(tokens.data(), n_tokens, 0, n_tokens,
                             want_logits ? logits.data() : nullptr,
                             want_logits ? vocab * 4 : 0, err);
    const double run_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    if (!ok) {
        std::printf("[test] run FAILED: %s\n", err.c_str());
        hand.close();
        return 1;
    }

    // ---- ②b 导出中性 KV（左右手交接用）----
    {
        std::string kerr;
        std::vector<uint8_t> kv = hand.produce_neutral_kv(n_tokens, kerr);
        if (kv.empty()) {
            std::printf("[test] produce_neutral_kv FAILED: %s\n", kerr.c_str());
        } else {
            const char* out = argc >= 5 ? argv[4] : "left.kv";
            std::FILE* f = std::fopen(out, "wb");
            if (f) {
                std::fwrite(kv.data(), 1, kv.size(), f);
                std::fclose(f);
                std::printf("[test] KV %.3f MB -> %s\n", kv.size() / 1048576.0, out);
            } else {
                std::printf("[test] cannot write %s\n", out);
            }
        }
    }

    // ---- ③ 结论 ----
    const ours::HandPrefillStats& st = hand.stats();
    std::printf("\n");
    std::printf("[test] ---- result ----\n");
    std::printf("[test] tokens   : %d\n", st.n_tokens);
    std::printf("[test] wall     : %.0f ms\n", run_ms);
    std::printf("[test] engine   : %.1f t/s\n", st.tps);
    std::printf("[test] wall t/s : %.1f\n", run_ms > 0.0 ? n_tokens * 1000.0 / run_ms : 0.0);
    std::printf("[test] baseline : 122 t/s (engine bench, 16384 tokens)\n");
    std::printf("[test] ---- %s ----\n",
                (run_ms > 0.0 && n_tokens * 1000.0 / run_ms > 60.0) ? "PASS (>= 60 t/s)" : "SLOW or FAILED");

    if (want_logits) {
        // top-5：跟 Strata 喂同一 prompt 的输出比（它吐 4676,8811）
        std::vector<int> idx((size_t) vocab);
        for (int i = 0; i < vocab; ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        std::printf("\n[test] ---- logits (prompt %d tokens) ----\n", n_tokens);
        for (int k = 0; k < 5; ++k) {
            const int t = idx[(size_t) k];
            std::printf("[test] top%d: token %-8d  logit %+.4f\n", k + 1, t, logits[(size_t) t]);
        }
    std::printf("[test] argmax = %d\n", idx[0]);
    }

    hand.close();
    return 0;
}
