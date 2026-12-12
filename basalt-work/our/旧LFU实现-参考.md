# 旧 LFU 实现（参考）

> 这是 2026-12-08 最早写的那版 LFU，**已经从代码里删掉了**。
> 留着是因为逻辑本身是对的，将来要查也好翻。
>
> **为什么删**：跟 `store_ours.cpp` 功能重复。两套并存，总会在意想不到的地方触发 bug。

## 原文件：our/src/ours.cpp（第 30-197 行）

```cppstruct Slot {
    int32_t layer = -1;
    int32_t expert = -1;
    int64_t tick = 0;            // 鏈€鍚庝竴娆¤璁块棶鐨勫簭鍙?    int32_t pins = 0;            // 鏈夊紩鐢ㄦ椂涓嶈鎸ゆ帀
};

struct Lfu {
    std::mutex mu;
    LfuCfg cfg;
    std::vector<Slot> slots;
    std::unordered_map<int64_t, int32_t> index;   // key = layer * n_expert + expert -> slot
    std::vector<float> heat;                       // [layer * n_expert] 鐑害
    std::vector<uint64_t> hits_in_layer;           // 姣忓眰绱璁块棶娆℃暟
    int64_t clock = 0;
    bool live = false;
    LfuStats st;

    static int64_t key(int32_t l, int32_t e) { return (int64_t) l * 100000 + e; }

    size_t hidx(int32_t l, int32_t e) const { return (size_t) l * (size_t) cfg.n_expert + (size_t) e; }

    // 鍔犱竴娆＄儹搴︼紱鏀掑 decay_every 娆″氨鎶婅繖涓€灞傛暣浣撹“鍑?    void touch_heat(int32_t l, int32_t e) {
        heat[hidx(l, e)] += 1.0f;
        if (++hits_in_layer[(size_t) l] % (uint64_t) cfg.decay_every == 0) {
            float* row = &heat[(size_t) l * (size_t) cfg.n_expert];
            for (int32_t i = 0; i < cfg.n_expert; ++i) row[i] *= cfg.decay;
        }
    }

    double score(const Slot& s) const {
        return (double) heat[hidx(s.layer, s.expert)] + 1e-9 * (double) s.tick;
    }

    // 鎵句竴涓兘鎸ゆ帀鐨勬Ы锛氭病 pin 鐨勯噷闈?score 鏈€灏忥紱鏈夌┖妲界洿鎺ョ敤
    int32_t victim() {
        int32_t best = -1;
        double best_v = 0.0;
        for (int32_t i = 0; i < (int32_t) slots.size(); ++i) {
            if (slots[i].pins > 0) continue;
            if (slots[i].layer < 0) return i;      // 绌烘Ы浼樺厛
            const double v = score(slots[i]);
            if (best < 0 || v < best_v) { best = i; best_v = v; }
        }
        return best;
    }
};

Lfu g_lfu;

}  // namespace

Parts parts() {
    Parts p;
    p.lfu_ram_cache = env_flag("OURS_LFU");
    p.pooled_threads = env_flag("OURS_POOL");
    p.prefetch = env_flag("OURS_PREFETCH");
    p.pd_bridge = env_flag("OURS_PD");
    return p;
}

bool lfu_init(const LfuCfg& cfg, std::string& err) {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    if (cfg.n_layers <= 0 || cfg.n_expert <= 0 || cfg.slots <= 0) {
        err = "lfu_init: n_layers/n_expert/slots must be positive";
        return false;
    }
    if (cfg.decay_every <= 0) {
        err = "lfu_init: decay_every must be positive";
        return false;
    }
    g_lfu.cfg = cfg;
    g_lfu.slots.assign((size_t) cfg.slots, Slot{});
    g_lfu.index.clear();
    g_lfu.index.reserve((size_t) cfg.slots * 2);
    g_lfu.heat.assign((size_t) cfg.n_layers * (size_t) cfg.n_expert, 0.0f);
    g_lfu.hits_in_layer.assign((size_t) cfg.n_layers, 0);
    g_lfu.clock = 0;
    g_lfu.st = LfuStats{};
    g_lfu.live = true;
    return true;
}

void lfu_init_if_needed(int32_t n_layers, int32_t n_expert, int64_t slots) {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    if (g_lfu.live) return;          // 宸茬粡鍒濆鍖栬繃
    if (n_layers <= 0 || n_expert <= 0 || slots <= 0) return;
    LfuCfg cfg;
    cfg.n_layers = n_layers;
    cfg.n_expert = n_expert;
    cfg.slots = slots;
    g_lfu.cfg = cfg;
    g_lfu.slots.assign((size_t) cfg.slots, Slot{});
    g_lfu.index.clear();
    g_lfu.index.reserve((size_t) cfg.slots * 2);
    g_lfu.heat.assign((size_t) cfg.n_layers * (size_t) cfg.n_expert, 0.0f);
    g_lfu.hits_in_layer.assign((size_t) cfg.n_layers, 0);
    g_lfu.clock = 0;
    g_lfu.st = LfuStats{};
    g_lfu.live = true;
}

void lfu_shutdown() {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    g_lfu.slots.clear();
    g_lfu.index.clear();
    g_lfu.heat.clear();
    g_lfu.hits_in_layer.clear();
    g_lfu.live = false;
}

int64_t lfu_lookup(int32_t layer, int32_t expert) {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    if (!g_lfu.live) return -1;
    if (layer < 0 || layer >= g_lfu.cfg.n_layers || expert < 0 || expert >= g_lfu.cfg.n_expert) return -1;
    g_lfu.touch_heat(layer, expert);
    auto it = g_lfu.index.find(Lfu::key(layer, expert));
    if (it == g_lfu.index.end()) {
        ++g_lfu.st.misses;
        return -1;
    }
    ++g_lfu.st.hits;
    g_lfu.slots[(size_t) it->second].tick = ++g_lfu.clock;
    return it->second;
}

int64_t lfu_ensure(int32_t layer, int32_t expert) {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    if (!g_lfu.live) return -1;
    if (layer < 0 || layer >= g_lfu.cfg.n_layers || expert < 0 || expert >= g_lfu.cfg.n_expert) return -1;
    g_lfu.touch_heat(layer, expert);
    const int64_t k = Lfu::key(layer, expert);
    auto it = g_lfu.index.find(k);
    if (it != g_lfu.index.end()) {
        Slot& s = g_lfu.slots[(size_t) it->second];
        s.tick = ++g_lfu.clock;
        ++g_lfu.st.hits;
        return it->second;
    }
    const int32_t v = g_lfu.victim();
    if (v < 0) return -1;    // 鍏ㄨ pin 浣?    Slot& s = g_lfu.slots[(size_t) v];
    if (s.layer >= 0) {
        g_lfu.index.erase(Lfu::key(s.layer, s.expert));
        ++g_lfu.st.evictions;
    }
    s.layer = layer;
    s.expert = expert;
    s.tick = ++g_lfu.clock;
    s.pins = 0;
    g_lfu.index[k] = v;
    ++g_lfu.st.misses;       // 鏈懡涓繃涓€娆★紙杩欐鎵嶈杩涙潵锛?    return v;
}

void lfu_release(int32_t layer, int32_t expert) {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    auto it = g_lfu.index.find(Lfu::key(layer, expert));
    if (it != g_lfu.index.end() && g_lfu.slots[(size_t) it->second].pins > 0)
        --g_lfu.slots[(size_t) it->second].pins;
}

LfuStats lfu_stats() {
    std::lock_guard<std::mutex> g(g_lfu.mu);
    return g_lfu.st;
}

}  // namespace ours
```

## 它做了什么（一句话版）

- `heat[layer][expert]`：按层独立记热度
- 每 240 次访问，整层乘 0.97（衰减）
- 淘汰选 `score = heat + 1e-9 * tick` 最低的
- `pins`：正在用的不许淘汰

## 现在的替代

`store_ours.cpp` 里的 `Ledger` + `gain()` + `victim()`。
比它多了「两套账本」（prefill / decode）和「按实际收益算」。