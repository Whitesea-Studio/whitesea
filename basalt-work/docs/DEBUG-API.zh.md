# 调试、接口与手动使用

> 这份文档给不想让 agent 接管、想自己手搓的人。
>
> 白海（Whitesea）v0.7.1 · 2026-12-11
>
> English version: [DEBUG-API.md](DEBUG-API.md)

---

## 一、程序在哪

| 文件 | 路径 | 是什么 |
|---|---|---|
| `whitesea.exe` | `whitesea-work/bin/whitesea.exe` | 主程序（引擎本体，包含左右手和核心） |
| `whitesea-gguf.exe` | `build/whitesea-gguf.exe` | GGUF 读写工具 |
| `hand_prefill_test.exe` | `build/hand_prefill_test.exe` | 左手单独测试 |
| `whitesea-vision.exe` | `whitesea-work/bin/whitesea-vision.exe` | 视觉编码（独立进程） |

---

## 二、三个开关（环境变量）

整套双手架构靠三个环境变量控制，**全部默认关闭**，没设就走引擎原来的路，什么都不受影响。

| 环境变量 | 控制什么 | 关掉之后 |
|---|---|---|
| `OURS_HAND_PREFILL` | 左手（注入） | 走引擎自己的 prefill |
| `OURS_HAND` | 右手（生成） | 走引擎自己的 decode |
| `OURS_CORE` | 核心（接力） | 两只手各跑各的 |

值规则：**空字符串或 `"0"` = 关，其它任何值 = 开**。

```bat
set OURS_HAND_PREFILL=1
set OURS_HAND=1
set OURS_CORE=1
```

三个都读自进程环境，**每次调用都重读**，同一进程里可以临时开关，不用重启。

---

## 三、三个接口

三样东西的共同点：**输入 + 输出 + 开关，别的全包在里面。**

### 左手 —— `ours::HandPrefill`

头文件：`our/include/hand_prefill_ours.hpp`

```cpp
namespace ours {

struct HandPrefillStats {
    double load_ms;      // open() 花了多久
    double prefill_ms;   // 这次注入花了多久
    int    n_tokens;     // 真正注入了几个 token
    double tps;          // 注入速度 tokens/s
};

class HandPrefill {
public:
    static bool enabled();

    bool open(const std::string& pack,        // .whitesea 模型包路径
              int max_context,                // KV 窗口上限（128K 也行，KV 在内存）
              const std::string& profile,     // 专家热度文件，空 = 引擎自带
              std::string& err);

    // in/n_in   要注入的 token（一次可以几千个）
    // pos       从第几个位置开始（新会话传 0）
    // total_tokens  整个 prompt 一共多少 token（不是这次 n_in）
    //               引擎靠它做 prompt_skip，填错不会算错，只是白算
    // logits/n_logits  输出缓冲（最后位置的 logits），传 nullptr = 不要
    bool run(const int32_t* in, int n_in, int64_t pos, int total_tokens,
             float* logits, int n_logits, std::string& err);

    void close();
    bool is_open() const;

    // 产出中性格式的 KV（WHALEKV1），交给右手
    std::vector<uint8_t> produce_neutral_kv(int64_t positions, std::string& err);
};

// 全局单例：同一时刻只能有一只左手（显存/内存只够一份）
HandPrefill& hand_prefill();

}
```

**左手关键约束（踩过的坑）**

```
--expert-cache 240    不限制的话 expert tier 自动装到 20/层，把卡占满，
                      prompt workspace 就没地方了（报 not enough memory）
--kv-resident 1       KV 全走 pinned RAM。实测 8K/128K 都是 121 t/s，
                      上下文能开到 16 倍，显存一个字节不占
prepatch              prefill 前要把 expert tier 的槽借出来（lend_all），
                      否则 workspace 差 62 MiB 起不来
```

### 右手 —— `ours::HandDecode`

头文件：`whitesea/hand-right/hand_decode_ours.hpp`

```cpp
namespace ours {

struct HandDecodeStats {
    double decode_ms;    // 生成花了多久
    int    n_prompt;
    int    n_decoded;
};

class HandDecode {
public:
    static bool enabled();

    bool open(const std::string& pack, const std::string& profile, std::string& err);
    bool run(const int32_t* in, int n_in, int n_out, std::string& err);
    void close();
    bool is_open() const;
};

}
```

**右手关键约束（踩过的坑）**

```
不要调 m.reset()      里面 cudaMemsetAsync(l.win,...)，某些层 l.win 没分配 -> 空指针
feed 的 logits_rows   最后一个窗口要传 1
tp 保持默认 2         让 load() 内部按卡数自己改
必须用 CMake 编        跟 ds4_model.cu 同一个编译器；手敲 cl 会 ABI 不一致直接崩
```

### 核心 —— `ours::CoreMin`

头文件：`our/include/core_min.hpp`

核心只做四件事，**没有任务队列、没有通道对象、没有状态机**：

```
run(prompt) =
  ① 左手注入      left.run(prompt)                  -> KV 填好
  ② 左手交 KV     left.produce_neutral_kv()          -> 一份字节
  ③ 右手喂 KV     right.enter_with_kv(kv)            -> 状态装好
  ④ 右手生成      right.run(nullptr, 0, n_out)       -> token
```

```cpp
namespace ours {

struct CoreMinStats {
    double left_ms;   // ① 注入
    double kv_ms;     // ② 交 KV
    double enter_ms;  // ③ 喂 KV
    double gen_ms;    // ④ 生成
    int    n_prompt;
    int    n_generated;
    size_t kv_bytes;
};

class CoreMin {
public:
    static bool enabled();
    bool run(const std::vector<int32_t>& prompt, int n_out, std::string& err);
};

}
```

**核心的三条硬边界（2026-12-09 定的，仍然有效）**

```
① 核心不认识手的内部 —— 只调它们的四个方法
② 两只手互不认识 —— 它们只跟核心说话
③ 同一时刻只有一只手在动 —— 串行调用就是这条约束的字面实现
```

**核心不缓存、不复制、不池化**。它自己持有的东西只有一件：KV（中性格式，2000 token 约 1.8 MB）。

---

## 四、命令行怎么用

### 完整生成

```bat
whitesea.exe ^
  --model C:\models\whitesea.whitesea ^
  --tokens "100,200,300,400" ^
  --max-context 8192 ^
  --max-new 8
```

注意：
- **没有 `generate` 这个子命令词**，参数直接跟在程序名后面
- `--tokens` 是 token id 列表（逗号分隔），不是文本
- `--max-new` 是要生成几个（默认 16）
- `--max-context` 是 KV 容量（默认 8192）

### 注入测速

```bat
whitesea.exe --model MODEL --tokens-file prompt.txt --prefill 32000 --max-new 0
```

`--prefill CHUNK` 是分批注入的大小。**越大越快**，实测曲线：

| chunk | 速度 |
|---|---|
| 4096 | 80 t/s |
| 8192 | 102 t/s |
| 16384 | 118.9 t/s |
| 32000 | 131 t/s |

### 服务模式（OpenAI 兼容接口）

```bat
whitesea.exe serve --config whitesea_config.json
```

默认监听 127.0.0.1，接口和 OpenAI 一致。

---

## 五、调试手段

### 5.1 计时

| 参数 | 打印什么 |
|---|---|
| `--stats` | 每阶段的分项耗时 |
| `--profile` | decode 窗口的 GPU 阶段时间 |
| `--decode-timing` | 每个请求一行：decode 时间花在哪 |
| `--wait-stats` | decode 循环里 host 的等待时间 |
| `--stage-timing` | 每个阶段占的 kernel 数量比例（**不是时间**） |

### 5.2 追踪

| 参数 | 干什么 |
|---|---|
| `--trace-ring SECONDS` | 飞行记录仪：留下最近 N 秒的事件 |
| `--trace-dir DIR` | trace 落盘目录 |
| `--trace-gap-ms MS` | decode 出现 ≥MS 毫秒的空隙时 dump 一次 |
| `--gap-warnings N\|all` | 超过 N 毫秒的 decode 空隙打一行警告 |

### 5.3 数据转储

| 参数 | 转储什么 |
|---|---|
| `--dump-residual PATH` | 最终残差 R（hc × n_embd, f32） |
| `--dump-routing PATH` | 路由到的专家 id 和权重 |
| `--dump-mixed PATH` | attention 之后的残差 |

### 5.4 诊断开关

```bat
set DS4_PROF=1              :: 每段真实耗时
set OURS_DEBUG=1            :: ours 模块的调试打印（[ours-dbg2..5]）
set OURS_STORE=0            :: 关掉我们的专家仓库，走引擎原来的
```

### 5.5 当前已知的调试残留

**`whitesea.exe` 里还有 `[ours-dbg2]` ~ `[ours-dbg5]` 的调试打印，刷屏。** 这些是定位 decode 问题留下的，正式发布前要清掉（`src/models/deepseek41/` 和 `our/left_hand/` 里各有一份）。

---

## 六、当前状态（哪些能用，哪些还坏）

| 项 | 状态 | 说明 |
|---|---|---|
| 左手注入 | ✅ 能用 | 16384 token 118.9 t/s，32000 token 131 t/s |
| 右手生成（独立） | ✅ 能用 | 10.2 t/s |
| 完整接力 | ❌ **坏** | 见下 |
| 视觉 | ⚠️ 未验 | 独立 exe，没接进主程序 |
| serve | ⚠️ 部分 | 需 `--spec 0`（投机解码会触发注意力单 token 限制） |

### 完整接力现在坏在哪

```
whitesea generate: batched prefill 7 tokens in 9294 ms
whitesea generate: error: deepseek41: attention called for a position that was not staged
```

根因在 `src/models/deepseek41/ops_kernels.cpp:604`：

```cpp
bool attention(il, pos, token, x, out, stream, err) {
    if (staged_pos_ != pos || staged_T_ != 1) {
        err = "deepseek41: attention called for a position that was not staged";
        return false;
    }
    ...
}
```

这个函数要求「这个位置已经 stage 过，且 `staged_T_ == 1`」。但 prefill 结束时 `staged_T_ = N`（这次注入了 N 个 token），紧接着第一步 decode 调用 `attention()` 时 `staged_T_` 还是 N，对不上。

**现象规律**：给 N 个 token，prefill 处理 N-1 个，最后 1 个进单步 decode 就报这个错。

**要修的地方**：prefill 结束后、第一步 decode 之前，缺一次 `stage_positions(pos, 1)`，把状态重置成单步。

调用点在 `src/models/deepseek41/session.cpp:1803`：

```cpp
if (T == 1 ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
           : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
    return false;
```

---

## 七、自己编译

```bat
:: 主程序
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd C:\merge\build
cmake --build . --config Release --target whitesea

:: 左手测试
cmake --build . --config Release --target hand_prefill_test
```

**必须用 CMake**。手敲 `cl` 编出来的跟 `ds4_model.cu` ABI 不一致，运行时会直接崩。

---

## 八、常见报错对照

| 报错 | 含义 | 怎么办 |
|---|---|---|
| `unknown argument: generate` | 没有 generate 子命令词 | 参数直接跟在程序名后面 |
| `attention called for a position that was not staged` | prefill 后没重新 stage | 见第六节，已知 bug |
| `the position exceeds the context (N tokens)` | token 数超过 `--max-context` | 加大 `--max-context` |
| `not enough free device memory for the prompt workspaces` | 显存被专家占了 | 加 `--expert-cache 240` |
| `asks for N expert(s) per layer on the card` | 专家缓存要得太多 | 降 `--expert-cache` |

---

*数据都是 RTX 5060 Laptop 8GB + Ryzen 9 8945HX + 32GB DDR5 上实测的。没实测的会标出来。*
