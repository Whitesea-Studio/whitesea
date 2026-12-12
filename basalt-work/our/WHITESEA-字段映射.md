# Whitesea `layer()` → Whitesea 的字段映射

代码来源：`C:\merge\whitesea-ref\src\dsv41\ds4_model.cu` 第 13948–14453 行（`bool layer(...)`，约 500 行）。

这是 Whitesea 的 decode 核心，也是它 5.67 tok/s 的全部来源。搬它就是搬这一段 + 它的依赖。

---

## 一、已能对上的（Whitesea 的 `WindowRows` 里有对应物）

| Whitesea 的字段 | 用途 | Whitesea 的对应 | 备注 |
|---|---|---|---|
| `d.x` | 本层输入（normed 后） | `normed` | 同一份 |
| `d.glog` | gate logits | `rlogits` | 同一份 |
| `d.glog_a` | lookahead 的下一层 logits | `la_logits`（我今天加的） | 已就位 |
| `d.ridx` | 选中专家 id | `ids` | 同一份 |
| `d.rw` | 专家权重 | `rw` | 同一份 |
| `d.ridx_a` | lookahead 的 id | `la_ids`（要做成 GPU 缓冲） | 待补 |
| `d.rw_a` | lookahead 的权重 | `la_w`（同上） | 待补 |
| `d.moe_out` | 路由专家输出 | `moe_out` | 同一份 |
| `d.sh_out` | 共享专家输出 | `sh_out` | 同一份 |
| `d.plan_ptr` | 专家在显存的计划表 | `ms.ptr` | 语义相同，布局待核 |
| `d.sg` / `d.su` | 共享专家的 gate / up 结果 | `ms.h16` / `ms.y` | 布局待核 |
| `d.sh` | SwiGLU 中间结果 | `ms.h16` | 同上 |

**这 12 个能直接或轻微适配就通。**

---

## 二、attention 相关的（两边都有，但布局不同）

| Whitesea | Whitesea | 说明 |
|---|---|---|
| `d.q` / `d.qr` | 无对应（Whitesea 在 `kc`/`vc` 里） | attention 内部缓冲 |
| `d.kvr` | `st.kc[ai]` / `st.vc[ai]` | KV 缓存 |
| `d.o` / `d.oa` | `attn_out` | attention 输出 |
| `d.cgr` / `d.ckr` | 无对应 | compressed KV 索引，DeepSeek 特有 |
| `d.pre` / `d.post` / `d.mix` | 无直接对应 | attention 的 pre/post norm 中间量 |
| `d.a_pre` / `d.a_post` / `d.a_comb` | `coef_a` / `hc_ws` | 混合系数 |
| `d.f_pre` / `d.f_post` / `d.f_comb` | `coef_f[2]` | FFN 混合系数 |

**这批要按 Whitesea 的 attention 重写——不能照搬，因为两边 attention 实现不同（Whitesea 是自家 MQA，Whitesea 是 GQA）。**

---

## 三、要新造的

| 字段 | 是什么 | 怎么做 |
|---|---|---|
| `reqs` / `resps`（环形队列） | 设备 ↔ CPU lane 的请求/应答 | **已有 `our/src/lane_ours.cpp`，接上即可** |
| `store` | `ExpertStore`（LFU 槽位管理） | **最大的缺口，要完整搬 `ds4_store.hpp`** |
| `d.st` | 本层要等的 CUDA event | 新建 |
| `d.ev` / `d.ev2` | 同步事件 | 新建 |
| `d.n_groups` / `d.grp_ptr` / `d.grp_start` / `d.grp_ent` | 专家的分组（按 slot 排序） | 用 Whitesea 的 `ms.bounds` / `ms.tok` / `ms.exp` 替代 |
| `d.xg` / `d.xe` / `d.xu` / `d.xhh` | 专家算的中间激活 | 用 Whitesea 的 `ms.a4x` / `ms.xh` 替代 |
| `d.h` / `d.h2` | SwiGLU 的两个半 | 用 `ms.gu` |
| `d.ed` | engram 数据 | Whitesea 有 `engram_*`，要接 |
| `d.eg_*` | engram 的输入/输出 | 同上 |
| `d.freqs_comp` / `d.freqs_win` / `d.hccnt` / `d.xcnt` / `d.ar_seq` | 频率/计数/序列 | 纯统计，可以先给常量 0，不影响正确性 |

---

## 四、结论

**三层难度：**

| 层 | 数量 | 工作量 |
|---|---|---|
| **能直接对上的** | 12 个 | 半天（写适配 + 编译） |
| **attention 要重写的** | 8 组 | 2~3 天（两边 attention 不同） |
| **要新造的（主要是 `store`）** | 10 组 | 3~5 天（`ExpertStore` 是独立的 578 行模块） |

**所以整体 1~2 周。不是「今晚就能看到 5.67」。**

---

## 五、但如果只想要「收益」，有一条更短的路

**`layer()` 里真正让它快的，其实只有两个动作：**

1. **`route_publish` 把 ids 发给 CPU lane（不阻塞）**
2. **`wait_seq` 放到「专家求和之前」而不是「层结束」**

**而 Whitesea 现在已经是「层结束前等」——区别只在于「提前多久发」。**

**所以「短路径」是：不改 `layer()`，只改 Whitesea 的 `routed_run`：**

- **在「上一层」的末尾，用 lookahead 的 ids 提前调 `start_cpu`**
- **本层 `finish_cpu` 时，CPU 已经算了一半**

**这条路只需要改 `routed_run` 里两处，不动 attention、不动 store。** 收益估计是「省掉 CPU 那 16 ms 的一半」，也就是 decode 从 1.0 涨到 1.3~1.5。

**代价小得多，但收益也只有 1.5 倍，不是 5.7 倍。**

**要 5.7 倍，没有捷径，只能把上面三层都搬完。**
