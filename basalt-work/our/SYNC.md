# SYNC —— 上游更新时怎么同步

Whitesea 和 Strata 都在更新。这份文件写清楚「上游出新版了，我们怎么办」。

**目标：半小时内跟上一个上游版本，不让项目脱轨。**

---

## 一、判断这次更新要不要跟

先看上游改了什么：

1. 打开 https://github.com/jesdga95/whitesea/releases 和 https://github.com/Niko1221/Strata/releases
2. 读 changelog，只关心三类：
   - **性能改动**（prefill / decode 提速）→ 一定要跟
   - **内存/缓存策略改动** → 一定要跟
   - **DeepSeek 相关的 bug 修复** → 要跟
   - 其他（新模型支持、UI、别的引擎）→ 可以不跟

## 二、拿到新版本

没有 git 的情况（当前）：

1. 下 source zip：
   - Whitesea: `https://github.com/jesdga95/whitesea/archive/refs/tags/vX.Y.Z.zip`
   - Strata: `https://github.com/Niko1221/Strata/archive/refs/tags/vX.Y.Z.zip`
2. 解压到 `C:\merge\upstream-new\`
3. 跟我们当前的 `whitesea-work` 对比

有 git 之后（以后装了 git）：

```bash
cd C:\merge\whitesea-work
git fetch whitesea
git log whitesea/main --oneline | head -20
git cherry-pick <有用提交的哈希>
```

## 三、对比差异（重点）

```powershell
# 看哪些文件变了
Compare-Object `
  (Get-ChildItem C:\merge\upstream-new\whitesea-* -Recurse -File | ForEach-Object { $_.FullName.Replace('C:\merge\upstream-new\whitesea-X.Y.Z\','') }) `
  (Get-ChildItem C:\merge\whitesea-work -Recurse -File | ForEach-Object { $_.FullName.Replace('C:\merge\whitesea-work\','') })
```

**只关心三类文件：**
- `src/core/*`（专家调度、缓存）
- `src/kernels/*`（CUDA kernel）
- `src/models/deepseek41/*`（DeepSeek 专用）

## 四、同步步骤（按顺序）

```
1. 备份当前工作区
   Copy-Item C:\merge\whitesea-work C:\merge\whitesea-work.bak-YYYYMMDD -Recurse

2. 用新版覆盖我们工作区的上游文件（不动 our/ 目录）
   robocopy C:\merge\upstream-new\whitesea-X.Y.Z C:\merge\whitesea-work /E /XD our /XF *.md

3. 照 HOOKS.md 的表，把我们的钩子一行行补回去
   （所以钩子越少越好——这是唯一的返工）

4. 编译
   cmd /c C:\merge\whitesea-work\build.bat

5. 实测
   跑一次 decode + 一次 1 万 token prefill，对比速度有没有退步
```

## 五、如果编译不过

**按这个顺序回退：**

1. 先看报错是不是我们钩子的行号变了 → 按报错重新定位，补进去
2. 如果上游改了接口（函数签名变了）→ 去 `our/src/` 改我们的适配
3. 如果改不动 → **整个回退到备份：**
   ```powershell
   Remove-Item C:\merge\whitesea-work -Recurse -Force
   Copy-Item C:\merge\whitesea-work.bak-YYYYMMDD C:\merge\whitesea-work -Recurse
   ```
   记一条：这次上游更新暂时不跟，等有空再说。

## 六、同步之后必做

1. 更新 `our/HOOKS.md` 里的行号
2. 在本文末尾记一条时间线：

```
## 同步记录

### 2026-12-XX  Whitesea v0.7.1 → v0.8.0
- 跟了：decode 提速 15%
- 钩子返工：3 处（行号都变了，内容没变）
- 编译：一次通过
- 实测：prefill 26 → 28，decode 1.0 → 1.0
```

---

## 为什么这份文件重要

**没有它，半年后回来看这个项目，就是一堆不知道改过什么的代码，没法再跟上游。**
有了它，任何一次同步都是照着表走流程，不用重新理解整个引擎。
