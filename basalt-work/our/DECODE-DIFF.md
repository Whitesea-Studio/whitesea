# 阶段 0 产出：两边 decode 的差异

> 2026-12-08 20:25
> 这一份是「拆代码前的地图」。看完它，就知道要拆什么、拆多少。

---

## 一、结论先说

**两个引擎的 decode 差不在这几个地方：**
- 不是 GPU 算法（两边都用同样的 kernel）
- 不是模型结构（同一个模型）
- **差在「专家怎么存、怎么淘汰」**

**Whitesea 是静态的，Strata 是动态的。**

---

## 二、Whitesea 的做法

**文件**：`src/core/expert_tier.cpp`（1,786 行）

**机制**：
```
启动时读 expert-profile，按热度排个序
    ↓
place_of_rank() 按排序结果，把专家摆进 RAM tier
    ↓
摆好之后就不动了（直到下次启动）
```

**关键函数**：
- `place_of_rank()` —— 静态摆放
- `seed_copies()` —— 只在模型切换时调用

**问题**：
- **运行中完全不调整** —— 如果实际访问跟 profile 不符，就一直错着
- **没有预取** —— 要什么读什么
- **没有淘汰** —— 摆进去就不动

---

## 三、Strata 的做法

**文件**：`src/dsv41/ds4_store.hpp`（578 行）里的 `ExpertStore` 类

**核心注释（原文）**：
```
1: the RAM tier of the DeepSeek-V4.1 routed experts as a cache of its own:
2:   whole experts read from the model's files by unbuffered requests
3:   (the OS page cache neither used nor disturbed),
4:   kept in a fixed arena of slots that a replacement policy owns,
5:   filled on demand (the CPU lane's picks) and ahead of time (the lookahead's guesses).
6:
7: A slot holds an expert in the engine's blob layout (gate | up | down at the layer's offsets),
8:   so the CPU lane's rows read it in place
9:   and - when the arena is registered with the GPU -
10:   the device kernels read it over PCIe (zero-copy, 24 GB/s on a 5070)
11:   through the same plan pointers as a VRAM expert.
...
14: Policy (the slot to give up, among the unpinned, not GPU-visible ones):
15:   lru (oldest touch), lfu (lowest decayed hit count).
16: A slot whose expert a window is computing is pinned from ensure() to release();
17:   a slot the GPU may read is `visible` until sync() takes it back at a window boundary.
```

**四件事全在这段话里：**

| 机制 | 干什么 |
|---|---|
| **槽位布局跟 VRAM 一样** | CPU 和 GPU 读同一份，不用拷贝 |
| **无缓冲读** | 不碰 OS page cache |
| **LFU/LRU 双策略** | 按衰减命中数淘汰 |
| **pin / visible** | 正在算的不许淘汰，GPU 可能读的要标记 |
| **预取（lookahead）** | 算这层时，提前把下层的专家读进来 |

---

## 四、差异对照表

| 项 | Whitesea | Strata |
|---|---|---|
| 摆放方式 | **静态**（`place_of_rank`） | **动态**（LFU/LRU 淘汰） |
| 槽位布局 | 自己的 | **跟 VRAM 一样** |
| 读盘方式 | 走 file cache | **无缓冲**（不污染 OS 缓存） |
| 预取 | ❌ 没有 | ✅ lookahead |
| 保护机制 | 有 pin | pin + visible 两级 |
| 命中率 | 6.2%（显存） / 86% 待测 | **86.2%**（实测） |

---

## 五、要拆的四块逻辑

**从 `ds4_store.hpp` 的 `ExpertStore` 里提取，用自己的接口重写：**

| # | 拆什么 | 大概行数 | 去哪 |
|---|---|---|---|
| 1 | **槽位竞技场**（按需分配、按 chunk 增长） | 80~120 | `our/src/store_ours.cpp` |
| 2 | **LFU/LRU 淘汰**（含热度衰减） | 60~100 | 同上 |
| 3 | **pin/visible 保护** | 40~60 | 同上 |
| 4 | **预取队列**（一个线程 + 条件变量） | 60~80 | 同上 |

**合计 240~360 行。**

---

## 六、要加的东西（Whitesea 没有的）

**主人定的「两套账本 + 一个仓库 + 实时动态分配」：**

| 加什么 | 在哪 | 行数 |
|---|---|---|
| **prefill 账本**（独立热度数组） | `store_ours.cpp` | 20 |
| **decode 账本**（独立热度数组） | 同上 | 20 |
| **动态分配决策**（算收益，决定给谁） | 同上 | 40~60 |

**合计 80~100 行。**

---

## 七、总共要写多少

| 块 | 行数 |
|---|---|
| 拆来的四块逻辑 | 240~360 |
| 新增的两套账本 + 动态分配 | 80~100 |
| **合计** | **320~460 行** |

**全部写在 `our/src/` 底下，上游文件一行不改。**

---

## 八、上游文件要改的地方（只有一处）

**在 `expert_tier.cpp` 的 `lookup()` 里加一段：**

```cpp
// ours/hook-10: 把访问记到我们的账本，并按我们的策略决定装谁
if (ours::store_on()) {
    ours::store_touch(layer, e, /*is_decode=*/!in_prefill);
    // 下面接着走上游原来的逻辑，只是 RAM tier 的摆放由我们接管
}
```

**就这一处，10~20 行。**

---

## 九、下一步

**阶段 1：写 `our/src/store_ours.cpp`（320~460 行）**

**分三小步：**
1. **槽位竞技场 + 淘汰**（180~220 行）—— 先让它能装、能换
2. **两套账本 + 动态分配**（80~100 行）—— 再加决策
3. **预取**（60~80 行）—— 最后加性能

**每步单独编译验证，不一次写完。**

---

**写于 2026-12-08 20:25**
