# HOOKS —— 我们改过上游的地方

**这个文件是上游更新的保命符。** 每次改上游文件，必须在这儿加一行。
上游更新后，照着这张表把改动补回去就行。

格式：`文件路径:行号  —— 加了什么`

---

## 当前钩子表

### 钩子 #1 —— 已落地 2026-12-08

**文件**：`CMakeLists.txt:1126` 附近（`whitesea_embed_manifest(whitesea)` 之后）

**加了什么**：
```cmake
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/our/src/ours.cpp)
  target_sources(whitesea PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/our/src/ours.cpp)
  target_include_directories(whitesea PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/our/include)
endif()
```

**作用**：把 `our/src/ours.cpp` 编进 whitesea 主程序。

**上游更新时**：搜 `whitesea_embed_manifest(whitesea)`，在它后面把这段贴回去。

---

## 钩子 #2~#4 —— 剔除其他模型 2026-12-08

**为什么**：上游支持 9 个模型，我们只用 DeepSeek。源码里其他 7 个（qwen4exp / qwen35 / qwen35moe / hy4flash / inkling2 / ernie55 / gemma4 / glm5next）全部移到了 `C:\merge\removed-models\`。它们的代码还在，但不在构建里。

**改了什么**（都在 `CMakeLists.txt`）：

| 钩子 | 位置 | 改动 |
|---|---|---|
| #2 | `whitesea-device` 定义（原 797 行） | 用 `if(EXISTS .../qwen4exp/plan/device_main.cpp)` 包起来 |
| #3 | `add_dependencies(whitesea-bench ...)` | 改成 `if(TARGET whitesea-device)`，有就依赖、没有就不依赖 |
| #4 | `WHITESEA_BENCH_DEVICE` 宏 | 同上；**没有 target 时给空字符串**（`bench_main.cpp` 无条件用这个宏，不给会报「未声明的标识符」） |

**注意 #4 这个坑**：只加 `if(TARGET)` 不给 `else()` 分支是不够的——`bench_main.cpp:727` 硬使用了那个宏。必须给空值。

**恢复办法**：把 `C:\merge\removed-models\*` 挪回 `src/models/` 和 `include/whitesea/models/`（带 `inc-` 前缀的回到 include 那边），再把这 4 个钩子撤掉，就和上游一样了。

**效果**：源码从 30.6 MB 降到 22.8 MB；`whitesea-device` / `whitesea-load` / `whitesea-plan` 这三个调试工具不再生成（它们依赖 qwen4exp，我们不用）。主程序 `whitesea.exe` 不受影响。

---

## 钩子 #5 —— 已知模型清单只剩一个 2026-12-08

**文件**：`cmake/models.cmake:6`

**上游原样**：
```cmake
set(WHITESEA_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next)
```

**改成**：
```cmake
set(WHITESEA_BUILTIN_MODELS deepseek41)
```

**为什么重要**：这个变量是框架的「已知模型全集」。
- `WHITESEA_MODELS` 决定「编哪些」
- `WHITESEA_BUILTIN_MODELS` 决定「框架认得哪些」

只改前者，框架还认为那 8 个模型存在（`-DWHITESEA_MODELS=qwen4exp` 照样能过配置、然后因为源码不在而编译失败）。改了这个，框架从根上不认它们。

**验证方式**（改完跑一次就有结论）：
```
-DWHITESEA_MODELS=deepseek41;qwen4exp  → 报 "qwen4exp is not a Whitesea model"  ✓
-DWHITESEA_MODELS=deepseek41           → 通过                                   ✓
```

**恢复**：把名字加回第 6 行，再把对应目录从 `C:\merge\removed-models\` 挪回 `src/models/` 和 `include/whitesea/models/`。

---

## 框架的隔离机制（搞清楚了的）

**注册表模式**，源码里一个模型名都没有：

```
cmake/models.cmake
  → 生成 build\generated\builtin_models.inc
       WHITESEA_BUILT_MODEL(deepseek41)     ← 每个编进去的模型一行
  → src/models/builtin.cpp 把它展开成 register_adapter(deepseek41::make_adapter())
```

**所以「只支持一个模型」是框架天生支持的**，不需要改 C++ 代码，只改两个 CMake 变量。

---

## 预登记的钩子点（还没做）

这些是推进方向上**一定会**碰到的位置，先记在这儿，动的时候直接填：

| 文件 | 大概位置 | 用途 | 状态 |
|---|---|---|---|
| `src/core/expert_tier.cpp` | `seed_copies()` 附近 | 接我们的 LFU 淘汰 | 待做 |
| `src/core/expert_tier.cpp` | `place_of_rank()` 调用处 | 让 RAM 分配走我们的策略 | 待做 |
| `src/moe/cpu_experts.cpp` | `std::async` 那一行 | 换成常驻线程池 | 待做 |
| `src/models/deepseek41/model.cpp` | decode 入口 | 接 PD 桥的 KV 导入 | 待做 |
| `CMakeLists.txt` | 末尾 | 加 `our/src/*.cpp` | 待做 |

---

## 历史记录

### 2026-12-08 之前（在原版 `E:\whitesea` 上改的，未纳入本工作区）

这些改动是在摸索阶段做的，**不在 `C:\merge\whitesea-work` 里**，记录备查：

| 文件 | 改了什么 | 为什么 |
|---|---|---|
| `prefill_plan.hpp` | `kHomeChunk` 8192 → 256 | 8G 卡显存不够，压预填充工作区 |
| `expert_tier.cpp` | 显存预算改动态 `cudaMemGetInfo` | 绕过硬编码阈值 |
| `models/deepseek41/model.cpp` | dense 支持零拷贝（`cudaHostAlloc`） | 8G 装不下 dense 6.4G |
| `models/deepseek41/ops_kernels.cpp` | homes 计算去掉 vision 预留 | 省 900 MiB |

**这四处是「摸索期的临时补丁」，不是最终方案。**
新工作区从干净的上游代码开始，需要的部分重新用 `our/` 的规矩实现。
