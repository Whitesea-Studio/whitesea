// requant-tool.cpp - rewrite a Q5_K tensor in place as Q4_K (176 -> 144 bytes/block).
//
//   requant-tool <pack> <list.txt> [--dry] [--limit N]
//
// list.txt: one line per tensor, "name offset bytes" where offset is relative to
// the gguf section and bytes is the original Q5_K byte count.
//
// Each block is dequantized with the reference q5_K decoder and requantized with
// the reference q4_K encoder from ggml_quants, so the result matches llama.cpp.
// The tensor keeps its offset; only its byte count shrinks, and the tail of the
// old span is zero filled. Nothing after the tensor moves.

// The ggml block layouts need the C++ flavour selected before the header is read.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "whitesea/ggml/ggml_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#include <cerrno>

extern "C" {
void dequantize_row_q5_K(const block_q5_K* x, float* y, int64_t k);
void quantize_row_q4_K_ref(const float* x, block_q4_K* y, int64_t k);
void dequantize_row_q4_K(const block_q4_K* x, float* y, int64_t k);
}

namespace {

// Windows' fseek takes a 32-bit offset; this pack is 242 GB, so every seek
// past the first 2 GiB needs the 64-bit entry point.
static int seek64(std::FILE* f, long long pos) {
#ifdef _WIN32
    return _fseeki64(f, pos, SEEK_SET);
#else
    return std::fseeko(f, (off_t) pos, SEEK_SET);
#endif
}

constexpr int QK = 256;
constexpr size_t Q5K_BLOCK = 176;
constexpr size_t Q4K_BLOCK = 144;

struct Item {
    std::string name;
    long long offset;
    long long bytes;
};

bool read_list(const char* path, std::vector<Item>& out, std::string& err) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) {
        err = std::string("cannot open ") + path;
        return false;
    }
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char name[256] = {0};
        long long off = 0, bytes = 0;
        if (std::sscanf(line, "%255s %lld %lld", name, &off, &bytes) != 3) continue;
        Item it;
        it.name = name;
        it.offset = off;
        it.bytes = bytes;
        out.push_back(it);
    }
    std::fclose(f);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <pack> <list.txt> [--dry] [--limit N]\n", argv[0]);
        return 2;
    }
    const char* pack_path = argv[1];
    const char* list_path = argv[2];
    bool dry = false;
    long long limit = -1;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dry") == 0) dry = true;
        else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc) limit = std::atoll(argv[++i]);
    }

    std::vector<Item> items;
    std::string err;
    if (!read_list(list_path, items, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("checklist: %zu tensors%s\n", items.size(), dry ? "  (DRY RUN)" : "");
    if (limit > 0 && (long long) items.size() > limit) {
        items.resize((size_t) limit);
        std::printf("limited to %lld\n", limit);
    }

    std::FILE* fp = std::fopen(pack_path, dry ? "rb" : "r+b");
    if (!fp) {
        std::fprintf(stderr, "cannot open pack: %s\n", std::strerror(errno));
        return 1;
    }

    // Locate the gguf section from the file header's section table.
    unsigned char hdr[64];
    if (std::fread(hdr, 1, 64, fp) != 64) {
        std::fprintf(stderr, "short header\n");
        std::fclose(fp);
        return 1;
    }
    unsigned int n_sec = 0;
    std::memcpy(&n_sec, hdr + 12, 4);
    std::vector<unsigned char> table((size_t) n_sec * 128);
    seek64(fp, 64);
    if (std::fread(table.data(), 1, table.size(), fp) != table.size()) {
        std::fprintf(stderr, "short section table\n");
        std::fclose(fp);
        return 1;
    }
    long long gguf_off = -1;
    for (unsigned int s = 0; s < n_sec; ++s) {
        const unsigned char* e = table.data() + (size_t) s * 128;
        char nm[65] = {0};
        std::memcpy(nm, e, 64);
        if (std::strcmp(nm, "gguf") == 0) {
            std::memcpy(&gguf_off, e + 64, 8);
            break;
        }
    }
    if (gguf_off < 0) {
        std::fprintf(stderr, "no gguf section in the header\n");
        std::fclose(fp);
        return 1;
    }
    std::printf("gguf section at %lld\n", gguf_off);
    std::fflush(stdout);

    std::vector<float> xb(QK);
    std::vector<float> yb(QK);
    std::vector<unsigned char> src;
    std::vector<unsigned char> dst;
    long long total_saved = 0;
    double worst = 0;
    int done = 0;

    for (size_t idx = 0; idx < items.size(); ++idx) {
        const Item& it = items[idx];
        if (it.bytes <= 0 || it.bytes % (long long) Q5K_BLOCK != 0) {
            std::printf("[%zu/%zu] %s SKIP bytes=%lld\n", idx + 1, items.size(),
                        it.name.c_str(), it.bytes);
            continue;
        }
        const long long nb = it.bytes / (long long) Q5K_BLOCK;
        const long long new_bytes = nb * (long long) Q4K_BLOCK;

        // The write starts at the tensor's own offset, so that offset only has to
        // satisfy the pack's usual 32-byte alignment, not the block size.
        if (it.offset % 32 != 0) {
            std::printf("[%zu/%zu] %s SKIP offset misaligned %lld\n", idx + 1, items.size(),
                        it.name.c_str(), it.offset);
            continue;
        }

        src.resize((size_t) it.bytes);
        seek64(fp, gguf_off + it.offset);
        if (std::fread(src.data(), 1, src.size(), fp) != src.size()) {
            std::fprintf(stderr, "%s: short read\n", it.name.c_str());
            std::fclose(fp);
            return 1;
        }

        dst.assign((size_t) it.bytes, 0);
        double worst_here = 0;
        double worst_abs = 0;     // max absolute error; a small ratio over a large range still hurts
        double worst_range = 0;   // the range of the block that saw it

        for (long long b = 0; b < nb; ++b) {
            const unsigned char* s5 = src.data() + (size_t) b * Q5K_BLOCK;
            unsigned char* s4 = dst.data() + (size_t) b * Q4K_BLOCK;
            dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(s5), xb.data(), QK);
            quantize_row_q4_K_ref(xb.data(), reinterpret_cast<block_q4_K*>(s4), QK);
            // Diagnostic on the very first block: if these are all zero the reference
            // decoders are not being reached and every error reading below is fake.
            if (idx == 0 && b == 0) {
                dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(s4), yb.data(), QK);
                std::printf("  probe q5k: %.6f %.6f %.6f %.6f  raw %02x %02x %02x %02x\n",
                            xb[0], xb[1], xb[2], xb[3], s5[0], s5[1], s5[2], s5[3]);
                std::printf("  probe q4k: %.6f %.6f %.6f %.6f  raw %02x %02x %02x %02x\n",
                            yb[0], yb[1], yb[2], yb[3], s4[0], s4[1], s4[2], s4[3]);
                std::fflush(stdout);
            }
            // Error on the first few blocks only: the rest costs time and tells nothing new.
            if (b < 32) {
                dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(s4), yb.data(), QK);
                float lo = xb[0], hi = xb[0], mx = 0;
                for (int i = 0; i < QK; ++i) {
                    if (xb[i] < lo) lo = xb[i];
                    if (xb[i] > hi) hi = xb[i];
                    const float d = std::fabs(yb[i] - xb[i]);
                    if (d > mx) mx = d;
                }
                const double range = (double) hi - (double) lo;
                if (range > 0) {
                    const double rel = 100.0 * (double) mx / range;
                    if (rel > worst_here) worst_here = rel;
                }
                if ((double) mx > worst_abs) { worst_abs = mx; worst_range = range; }
            }
        }

        total_saved += (it.bytes - new_bytes);
        if (worst_here > worst) worst = worst_here;
        ++done;
        std::printf("[%zu/%zu] %-42s %7.1f -> %7.1f MB  err %.2f%%  abs %.5f  range %.3f\n",
                    idx + 1, items.size(), it.name.c_str(),
                    it.bytes / 1048576.0, new_bytes / 1048576.0, worst_here,
                    worst_abs, worst_range);
        std::fflush(stdout);

        if (!dry) {
            seek64(fp, gguf_off + it.offset);
            if (std::fwrite(dst.data(), 1, dst.size(), fp) != dst.size()) {
                std::fprintf(stderr, "%s: short write\n", it.name.c_str());
                std::fclose(fp);
                return 1;
            }
        }
    }

    std::fclose(fp);
    std::printf("\n=== done: %d tensors ===\n", done);
    std::printf("saved: %.1f MB\n", total_saved / 1048576.0);
    std::printf("worst relative error: %.2f%%\n", worst);
    return 0;
}
