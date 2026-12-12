// ===========================================================================
//  encode_image_ours.cpp —— 白海视觉：把一张图片编码成 embedding 块
// ===========================================================================
//  和 tools/vision 的 whitesea-vision 不同：那个只认 qwen3vl（embd 1152 /
//  ffn 4304 / patch 16），而本包的 vision/mmproj 是 deepseek41v
//  （embd 1024 / ffn 2816 / 32 层 / 16 头 / patch 14 / proj 5120）。
//
//  用法：
//    encode_image_ours <model.basalt> <image.png> <out.bin> [max_tokens]
//
//  输出 out.bin：magic "WSEYES01" + uint32 n_tokens + uint32 width
//                + n_tokens*width 个 float32
// ===========================================================================

#include "whitesea/core/model_file.hpp"
#include "whitesea/models/deepseek41/vision.hpp"
#include "whitesea/vision/mmproj.hpp"
#include "whitesea/vision/preprocess.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "usage: encode_image_ours <model> <image> <out.bin> [max_tokens]\n");
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string image_path = argv[2];
    const std::string out_path   = argv[3];
    const int max_tokens = (argc > 4) ? std::atoi(argv[4]) : 1024;

    std::string err;

    // ---- 1. 读图片 ----
    std::FILE* f = std::fopen(image_path.c_str(), "rb");
    if (f == nullptr) { std::fprintf(stderr, "ERR 打不开图片\n"); return 1; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> raw((size_t) (sz > 0 ? sz : 0));
    const size_t got = raw.empty() ? 0 : std::fread(raw.data(), 1, raw.size(), f);
    std::fclose(f);
    if (got != raw.size() || raw.empty()) { std::fprintf(stderr, "ERR 图片读不全\n"); return 1; }

    whitesea::vision::Image img;
    if (!whitesea::vision::decode_image(raw.data(), raw.size(), img, err)) {
        std::fprintf(stderr, "ERR 解图片失败: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[vis] image %dx%d\n", img.w, img.h);

    // ---- 2. 规划画布 ----
    const auto plan = whitesea::models::deepseek41::plan_image(img.w, img.h, 3, 65536, max_tokens);
    std::fprintf(stderr, "[vis] canvas %dx%d grid %dx%d merged %dx%d tokens %d\n",
                 plan.width, plan.height, plan.gx, plan.gy, plan.lw, plan.lh, plan.n_tokens());

    // ---- 3. patch 行 ----
    std::vector<float> rows;
    whitesea::models::deepseek41::image_patches(img, plan, rows);
    if (rows.empty()) { std::fprintf(stderr, "ERR patch 行为空\n"); return 1; }
    std::fprintf(stderr, "[vis] patches %zu floats\n", rows.size());

    // ---- 4. 打开 mmproj（deepseek41v）----
    whitesea::core::ModelFile file;
    if (!file.open(model_path, err) || file.range("vision/mmproj").empty()) {
        if (err.empty()) err = "包里有没 vision/mmproj 段";
        std::fprintf(stderr, "ERR 打开包失败: %s\n", err.c_str());
        return 1;
    }
    whitesea::vision::Mmproj mp;
    if (!mp.open(file.range("vision/mmproj"), err, "deepseek41v")) {
        std::fprintf(stderr, "ERR 打不开 mmproj: %s\n", err.c_str());
        return 1;
    }
    const auto& hp = mp.hp();
    std::fprintf(stderr, "[vis] mmproj embd=%d ffn=%d layers=%d heads=%d patch=%d merge=%d proj=%d\n",
                 hp.embd, hp.ffn, hp.layers, hp.heads, hp.patch, hp.merge, hp.proj);

    // ---- 5. 编码 ----
    whitesea::models::deepseek41::VisionBlas blas;
    if (!blas.open(err)) {
        std::fprintf(stderr, "ERR cuBLAS 打不开: %s\n", err.c_str());
        return 1;
    }
    whitesea::models::deepseek41::VisionEncoder enc;
    if (!enc.init(mp, blas, err)) {
        std::fprintf(stderr, "ERR 编码器吃不下这个 mmproj: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[vis] encoder ready, width=%d\n", enc.width());

    std::vector<float> out;
    if (!enc.encode(rows, plan, out, err)) {
        std::fprintf(stderr, "ERR 编码失败: %s\n", err.c_str());
        return 1;
    }
    const int width = enc.width();
    std::fprintf(stderr, "[vis] encoded %zu floats (%d x %d)\n",
                 out.size(), plan.n_tokens(), width);

    // ---- 6. 落盘 ----
    std::FILE* o = std::fopen(out_path.c_str(), "wb");
    if (o == nullptr) { std::fprintf(stderr, "ERR 写不了 %s\n", out_path.c_str()); return 1; }
    const char magic[8] = {'W','S','E','Y','E','S','0','1'};
    const uint32_t nt = (uint32_t) plan.n_tokens();
    const uint32_t wd = (uint32_t) width;
    std::fwrite(magic, 1, 8, o);
    std::fwrite(&nt, sizeof(nt), 1, o);
    std::fwrite(&wd, sizeof(wd), 1, o);
    std::fwrite(out.data(), sizeof(float), out.size(), o);
    std::fclose(o);
    std::fprintf(stderr, "[vis] wrote %s\n", out_path.c_str());
    return 0;
}
