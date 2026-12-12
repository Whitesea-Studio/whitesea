# 左手 · 注入（prefill）—— 从 Whitesea 复制过来的

**日期**：2026-12-10
**做法**：从 `src/models/deepseek41/` **复制**（不是移动），原引擎一个字没动。

## 搬过来的（3238 行）

| 文件 | 行数 | 干什么 |
|---|---|---|
| `prefill.cpp` | 859 | 主流程：一次喂一个 chunk，逐层跑 |
| `prefill.hpp` | 50 | **对外接口**（见下） |
| `prefill_ffn.cpp` | 1159 | FFN 计算（路由 + 专家） |
| `prefill_ffn.hpp` | 62 | FFN 接口 |
| `prefill_ffn.cu` | 55 | FFN 的 CUDA kernel 入口 |
| `prefill_plan.hpp` | 113 | chunk 划分、stage 专家规划 |
| `layer_ops.hpp` | 130 | **每层要调的算子接口**（只有声明，实现在 core） |
| `attn_batch.cpp` | 399 | 批量 attention |
| `attn_batch.hpp` | 37 | |
| `kernels/prefill_attn.cu` | 374 | attention kernel |

## 对外接口（这就是「黑盒」的边界）

```cpp
namespace whitesea::models::deepseek41 {

class Prefill {
public:
    std::function<void(int)> progress;                    // 每个 chunk 完成
    std::function<void(int)> live;                        // 每层 GPU 完成
    std::function<bool()> stop;                           // 每 chunk 问一次：停不停
    std::function<void(int, const float*, int, void*)> layer_tap;
    std::function<bool(int, int64_t, std::string&)> chunk_done;

    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after,
                     std::vector<int32_t>& hist, std::string& err,
                     const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    virtual bool left_rows() const = 0;
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0,
                                std::vector<int32_t>& hist, std::string& err) = 0;
    virtual void cancel_ahead() {}
    virtual void open_split_shares(int total_tokens) {}
    virtual void close_split_shares() {}
};

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream,
                                      int max_chunk, std::string& err);
}
```

**输入**：token 序列 + 起始位置 + 历史 → **输出**：KV 填好 + hist 扩展 + 回调。

## 现在缺什么（编不过的原因）

**`Prefill::run()` 每层要调 `LayerOps` 的一堆方法，那些方法的实现在 `ops_kernels.cpp`（1266 行）里，没搬。**

也就是说这 3238 行是「完整的逻辑 + 空的算子」：
- ✅ prefill 主流程、chunk 规划、FFN 调度、attention 调用点 —— 全在
- ❌ `LayerOps::gemm()` / `moe_gate_up()` / `rmsnorm()` 这些 —— 只有声明，没有实现

**这是故意的**：按「双手」方案，算子属于**核心**，两只手都从核心拿。

## 醒了要决定的事

1. `ops_kernels.cpp` 那 1266 行里，哪些搬进核心、哪些留在左手
2. `DsModel` / `LayerOps` 的完整定义谁来给（现在只有 `layer_ops.hpp` 的接口）
3. 原引擎的性能优化在 `C:\merge\whitesea-work\src\models\deepseek41\` 里做，做完再「换过来」

## 原引擎状态

**未改动。** `C:\merge\whitesea-work\src\models\deepseek41\` 一个字节都没动，`whitesea.exe` 还是 10:26:30 那版。
