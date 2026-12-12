// hand_geo.cpp —— 从 ds4.txt 读几何参数
#include "hand_geo.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace whitesea {
namespace ds4 {

namespace {

// 从一行 "key value" 里取 key；不是这行的 key 就返回 false
bool is_key(const char* line, const char* key, const char*& val) {
    const size_t kl = std::strlen(key);
    if (std::strncmp(line, key, kl) != 0) return false;
    // key 后面必须是空格或 tab（避免 "num_hidden_layers" 匹配到 "num_hidden_layers_x"）
    const char sep = line[kl];
    if (sep != ' ' && sep != '\t') return false;
    const char* p = line + kl;
    while (*p == ' ' || *p == '\t') ++p;
    val = p;
    return true;
}

// "2,8,14,20" → {2,8,14,20}
void parse_int_list(const char* s, std::vector<int>& out) {
    out.clear();
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == ',') ++s;
        if (!*s) break;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) break;                  // 不是数字，停
        out.push_back((int) v);
        s = end;
    }
}

}   // namespace

HandGeo HandGeo::parse(const char* text, size_t len) {
    HandGeo g;
    int got = 0;
    const char* p = text;
    const char* end = text + len;

    while (p < end) {
        // 取一行
        const char* eol = p;
        while (eol < end && *eol != '\n') ++eol;
        const size_t ll = (size_t) (eol - p);
        if (ll > 0 && *p != '#') {
            // 临时拷成 C 串（去掉行尾 \r）
            char line[512];
            const size_t n = ll < sizeof(line) - 1 ? ll : sizeof(line) - 1;
            std::memcpy(line, p, n);
            line[n] = '\0';
            if (n > 0 && line[n - 1] == '\r') line[n - 1] = '\0';

            const char* v = nullptr;
            if (is_key(line, "num_hidden_layers", v)) {
                g.n_layers = std::atoi(v); ++got;
            } else if (is_key(line, "head_dim", v)) {
                g.hd = std::atoi(v); ++got;
            } else if (is_key(line, "index_head_dim", v)) {
                g.ix_hd = std::atoi(v); ++got;
            } else if (is_key(line, "sliding_window", v)) {
                g.win_ring = std::atoi(v); ++got;
            } else if (is_key(line, "kv_source_layer_ids", v)) {
                parse_int_list(v, g.src_layers); ++got;
            }
        }
        p = (eol < end) ? eol + 1 : end;
    }

    g.n_read = got;
    // 5 项要都读到才算齐；缺的记进 missing
    if (got < 5) {
        char buf[256] = {0};
        if (g.n_layers == 40 && got < 1) {}
        std::snprintf(buf, sizeof buf, "读到 %d/5 项", got);
        g.missing = buf;
    }
    return g;
}

HandGeo HandGeo::load(const std::string& pack_dir) {
    HandGeo g;
    const std::string path = pack_dir + "/ds4.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        // 换条路：pack 可能是 .basalt 文件，ds4.txt 在旁边的目录里
        g.missing = "打不开 " + path;
        return g;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (long) (1 << 20)) {
        std::fclose(f);
        g.missing = path + " 大小异常";
        return g;
    }
    std::string text((size_t) sz, '\0');
    const size_t rd = std::fread(&text[0], 1, (size_t) sz, f);
    std::fclose(f);
    text.resize(rd);
    return parse(text.data(), text.size());
}

}   // namespace ds4
}   // namespace whitesea
