# Whitesea

**224 GB of DeepSeek-V4.1-Flash on a laptop with 8 GB of VRAM: 124.5 t/s prefill, 11.15 t/s decode.**

Whitesea is rebuilt from two engines: [Basalt](https://github.com/jesdga95/basalt) and [Strata](https://github.com/Niko1221/strata).
The skeleton comes from Basalt (it reads fast), the scheduling ideas from Strata (it emits fast), and the core in between is ours.

> If this project helped you or saved you time, you can [buy me a coffee](https://ko-fi.com/whitesea) ☕

---

## Requirements (read this first — if it doesn't match, it won't run)

### GPU

```
YES  NVIDIA 50 series (sm_120; this machine is an RTX 5060 Laptop, 8 GB)
NO   20/30/40 series — the CUDA kernels are compiled for Blackwell, those cards lack the instructions
NO   AMD / Intel — never tested, and there is no branch for them in the build
```

### Model

**DeepSeek-V4.1-Flash quantised packs only.** Every other model is stripped at compile time (`-DWHITESEA_MODELS=deepseek41`); swapping one in will not run.

Supported quantisation levels (1.5 bpw to 8.5 bpw):

```
FP8   IQ1_M  IQ1_S   IQ2_S   IQ2_XS  IQ2_XXS
IQ3_S IQ3_XXS IQ4_NL MXFP4   NVFP4   Q2_K_XL
Q5_K  Q6_K   Q8_K
```

This machine runs **IQ1_M**, measuring about 1.7488 bpw for the whole pack: one file mixes three expert tensor types — IQ1_S (~60.9%), IQ2_XXS (~19.4%), IQ1_M (~12.3%). 1.56 and 1.75 are not two files, they are two tensor types inside one pack.

### OS

**Verified on Windows x64 only.** Linux probably builds, but it was never tested — do not assume it runs.

### Memory

**32 GB is the floor.** This machine has 31.8 GB: 20 GB for resident experts (2297 slots), 5.5 GB for the dense stack.
More memory only raises the hit rate; it does not change the architecture.

---

## 1. Measurements

### Hardware

| Item | Spec |
|---|---|
| GPU | RTX 5060 Laptop, 8 GB VRAM (sm_120) |
| CPU | Ryzen 9 8945HX |
| Memory | 32 GB DDR5-6000 |
| Disk | Ordinary SSD / PCIe 4.0 |
| OS | Windows |

### Prefill

**Basalt native: 26–28 t/s. We measure 124.5 — 4.5–4.8× faster.**

Chunk curve:

| chunk | speed | vs native |
|---|---|---|
| 4096 | 80 t/s | 2.9× |
| 8192 | 102 t/s | 3.6× |
| 16384 | 122 t/s | 4.4× |
| 20000 | 124 t/s | 4.4× |
| 32000 | 131 t/s | **4.7×** |
| **common value (16000)** | **124.5 t/s** | **4.5×** |

**The larger the chunk, the faster.** More tokens per pass keeps the GPU fed, so utilisation goes up.

### Decode

**Strata native: 5.67 t/s. We measure 11.15 — about 2.0× faster.**

| Condition | Speed | Hit rate | vs native |
|---|---|---|---|
| Strata native | 5.67 t/s | 60% | — |
| Single hand (right hand alone, 1000 tokens) | 10.98 t/s | 99.4% | 1.9× |
| **Both hands (left prefills and hands over KV, right generates 1000 tokens)** | **11.15 t/s** | 99.3% | **2.0×** |

Both hands are not slower than one under identical conditions — 1000 tokens in 131 s, with 6.46 GB of memory still free at the lowest point.

### Per-token latency breakdown (1000 tokens)

| Item | Single hand | Both hands |
|---|---|---|
| layers (host launches) | 35.70 ms | 35.8 ms |
| CPU lane (expert compute; runs in parallel with layers) | 59.14 ms | 57.9 ms |
| head wait (waiting on the CPU lane) | 54.49 ms | 54.1 ms |
| **disk wait** | **2.9 ms** | **2.7 ms** |
| disk read per token | 10.2 MB | 28.8 MB |

**Disk wait is not the bottleneck any more.** Both hands read 28.8 MB per token (3× the single hand), yet wait only 2.7 ms — completely covered by the CPU lane's 57.9 ms. What actually costs time is expert compute and host-side command issue.

### Expert hit rate (how it was pushed up)

```
Strata native              60%
after eviction changes     84.4%
after profile work         97.8%
now (20 GB / 2297 slots)   99.3%
```

| Stage | Hit rate | What was done |
|---|---|---|
| Strata native | 60% | — |
| Round one | 84.4% | eviction switched from LRU to LFU, scored by heat |
| Round two | 97.8% | profile cleared and re-learned over 30 topics, slots assigned by real usage |
| Now | 99.3% | store raised to 20 GB (2297 slots), 1.4 missing experts per token |

**The hit rate climbs with conversation length**: 92.5% at 100 tokens → 96.3% at 300 → 99.3% at 1000. A low number from a short run is not the engine's fault; the profile is simply not warm yet.

### Decode is capped by memory bandwidth

Every generated token walks 40 layers, reading 6 experts per layer — about 2 GB in total. Nearly all of it comes from RAM (99.3% hit rate; only 28.8 MB per token reaches the disk).

This machine is dual-channel DDR5-6000: 96 GB/s theoretical, ~40 GB/s measured. 2 GB ÷ 40 GB/s ≈ 52 ms, and that is the bulk of one token's time.

**CPU compute is never the limit** — it sits far below peak during decode. **The SSD is not the limit either** — measured disk wait is 2.7 ms per token.

So the only lever left is **bandwidth**:

| Memory | Measured bandwidth | Expert read per token | Decode |
|---|---|---|---|
| Dual-channel DDR5-6000 (now) | ~40 GB/s | ~52 ms | **11.15 (measured)** |
| Quad-channel DDR5-6000 | ~80 GB/s | ~26 ms | **around 15 (projected)** |

A faster CPU, a faster SSD, or more software tuning will not move it — none of them is the bottleneck.

**Caveat: that second row is a projection** assuming every other stage stays exactly as it is. Laptops have no quad-channel memory, so verifying it means a different platform. The other route to bandwidth (UCLK 1:1, 61.4 → 96 GB/s) was tried on this machine and it would not boot.

### The two engines are strong in opposite places

| | Prefill | Decode |
|---|---|---|
| **Basalt** | 26–28 t/s (we reach 124.5) | 1.0 t/s |
| **Strata** | 5 t/s | 5.67 t/s (we reach 11.15) |

One is compute-bound, the other bandwidth-bound. That is precisely why the engine is split into two hands.

---

## 2. The two hands

```
Core (one copy)
├─ model / KV / attention / routing / expert store
│
├─ Left hand: prefill only   (Basalt path)  124.5 t/s
└─ Right hand: decode only   (Strata path)   11.15 t/s
```

**KV exists once, in the core. The left hand fills it, the right hand picks it up directly.** The handover format is a neutral KV blob (`WHALEKV1`).
After a 16000-token prefill the handover carries 15,009,016 bytes across 4 layers.

### Code size

| Part | Lines | Job |
|---|---|---|
| Left hand | 313 | prefill only; every decode path removed |
| Right hand | 472 | decode only; every prefill path removed |
| Core | 160 | six jobs, zero abstraction |

Those 160 lines take a task, issue commands, move data, collect results, straighten them out, report. No wrapper layers, no virtual functions, no callbacks wrapped around callbacks.

**Why strip the abstraction: the more of it there is, the harder a bug is to find.** That is a maintainability decision, not a performance one.

---

## 3. Pitfalls

### 1. The model file was never fully downloaded

**Symptom**: speed would not come up. We suspected the engine, the scheduler, the VRAM — went around in circles.

**Cause**: four shards were each missing 4–5 GB, and one critical tensor was entirely zeros.

**How to check**:

```
fsutil queryvaliddata <file>
```

**Cost**: 3.7 GiB of traffic to refill the tensors, but an entire afternoon of optimisation wasted — every speed test had been run against a broken model.

**Lesson**: verify data integrity before optimising anything. Otherwise you are optimising your way to a wrong conclusion.

---

### 2. An exclusive write handle can stall async IO

**Symptom**: a background job filling a 240 GB file ran for forty minutes, then stopped. Process alive, CPU flat, disk IO at zero.

**Cause**: another process was reading the same file (just the header). On Windows, one process holding an exclusive write handle while another opens the file for reading can stall its async writes.

**Not a crash, not an error — just silent. It looks like it is still running.**

**Fix**: kill it, resume from the recorded position, back in thirty seconds.

**Lesson**: do not open a second handle on a large file while something is writing it.

---

### 3. Recognising a deadlock

This deserves its own section because **it does not look like a failure**.

Three criteria:

1. The process exists, but its CPU time stops growing
2. Disk IO falls to near zero
3. The progress file (`.done`) stops changing

All three together mean a deadlock, not "still running slowly".

**Do not trust the timestamp on the last log line** — that is the last thing it wrote, not evidence it is alive.

---

### 4. The meta section was empty

**Symptom**: a 224 GB pack that crashed every tool that touched it on the very first byte. `meta: json: unexpected character`.

**Cause**: the packer never wrote the meta section — the section table claimed 4.55 MB, the contents were all zeros. The tensors themselves were fine; only the table of contents was missing.

**Fix**: rebuild the meta from the adjacent `tensors.txt` + `ds4.txt` and write it back into the section. Not a byte of the tensor data was touched; only that section's length in the table changed. The result: 884 tensors, 471,973 bytes.

**Lesson**: a section table saying how big a section is does not mean there is data there. **The first thing to do with an unfamiliar pack is hash every section, not read the table.**

---

### 5. Two naming schemes made the dense stack load twice

**Symptom**: the dense stack reported 883 tensors at 10.34 GiB, when this card should hold only 5.46 GiB of it.

**Cause**: the same tensor exists under two names in the pack — the right hand (ds4) calls it `layers.N.attn.wkv.weight`, the left engine (GGUF style) calls it `blk.N.attn_kv.weight`. The meta listed both, and the engine dutifully loaded the same bytes twice.

**Fix**: list only the engine's names in the meta. The right hand reads `tensors.txt` and never consults the meta.

**Effect**: 5.46 GiB, saving 4.88 GiB of VRAM.

**Lesson**: when two consumers use two naming schemes for shared data, there is still only one copy — index it once.

---

### 6. Shape order reversed: short prompts fine, long prompts crash

**Symptom**: 200, 400 and 480 tokens ran happily; **512 crashed**. So did 1000. Access violation, `0xc0000005`, at a fixed offset.

**Tracing it**: the linker map pinned the crash offset to a function — `dequantize_q5_K`, called from `embedding_row()` in `model.cpp`.

**Cause**: `embedding_row()` treats `shape[0]` as the embedding width and `shape[1]` as the vocabulary. The meta carried the file order `[129280, 5120]`, so it believed each embedding row held 129280 floats, dequantised 505 blocks of 88924 bytes per row — while the caller's buffer held only 5120 floats (20 KB). **It wrote 500 KB past the end.**

At 400 tokens it happened to miss a guard page; at 512 it hit one, which is why it looked like "512 is a threshold".

**Fix**: write shapes in GGUF order (width first, `[5120, 129280]`).

**The nasty part**: code that computes byte counts by multiplying dimensions cannot notice this at all. Only code that indexes by shape goes out of bounds. **Reverse the order and short prompts still run — only long ones explode.**

---

### 7. Page-locked memory never goes back to the system

**Symptom**: with two hands taking turns, the left one closed, and the right one could only get 16 GB — the 20 GB expert store refused to open.

**Measuring**: available memory right before and after closing the left hand —

```
[mem] left close: free 15.40 -> 17.66 GB (gave back 2.26)
```

**Only 2.26 GB came back. The other 6.6 GB stayed.**

**Cause**: the part of the dense stack that does not fit in VRAM is allocated with `cudaHostAlloc` (page-locked, mapped so the GPU can read it over PCIe). The pointers went into a **function-local static vector**, and `~DsModel` had no matching `cudaFreeHost`. The upstream comment says it outright:

```
// the page-locked dense blocks are never handed back: the process owns them until it ends
```

**Fix**: move the container into the model object, and in the destructor call `cudaDeviceSynchronize()` (kernels may still be reading over PCIe) then `cudaFreeHost` on each.

**Effect**: only then does a 20 GB store actually fit.

**Side lesson**: this changed a structure in the header, and an incremental build crashed during dense loading (exit after 4 s, no error text) because of stale objects. **Clear `CMakeFiles/model_deepseek41.dir` and `model_deepseek41.lib` and rebuild fully after touching it.**

---

### 8. The store does not get what you ask for

**Symptom**: ask for 20 GB, get 4. Ask for 24 GB, still 4.

**Cause**: one hardcoded line in `ds4_model.cu` —

```cpp
const double room = (double) avail / 1e9 - 12.0 - ctx_gb;   // 12 GB kept for the system
const double now  = room >= 4.0 ? std::min(store_cap_gb(), room) : 0.0;
```

The ceiling is **min(your request, available − 12)**. With 24.5 GB available you get 12.5; with 16.2 GB you get 4.2 — regardless of whether you asked for 20 or 24.

**Fix**: made it configurable via `DS4_STORE_KEEP_GB` (default 12, i.e. the original behaviour). Set to 6 on this machine, a 20 GB store finally opens.

**Lesson**: when a parameter seems ignored, go find the hardcoded number in the code instead of tuning the parameter.

---

## 4. Maintainability work

The core ask was: **not speed — simple structure that is easy to fix when it breaks.**

### Before: five groups of hardcoded values

The right-hand code had these written in:

```
hd          head_dim
ix_hd       head_dim of the KV source layer
win_ring    window ring width
src_layers  which layers act as KV sources
layer count
reserve
```

**These are model geometry, and the config file is the source of truth.**

**Why it is dangerous**: change the model and it does not error — it silently computes the wrong thing, emits garbage, and you blame the model.

**Fix**: read them from the config (`ds4.txt`) at startup; abort with a clear message if incomplete.

### Core switches merged

The `enabled` logic used to live in three places; fixing one left two behind. Now it is one `env_switch`, one entry point.

### Each failure path says which step broke

Every failure used to report a vague "initialisation failed". Now:

```
left prefill failed: KV allocation failed
right decode failed: expert store did not open
core straightening failed: neutral KV format mismatch (got version X, want Y)
```

**Goal: turn silent misalignment into a startup complaint.**

---

## 5. Dead ends (so you don't repeat them)

### Why prefetch does not help here

**Prefetch pays only when the gap is large. With a low hit rate the guess often lands, so it is worth doing.**

Our situation:

```
hit rate 97.8%+
6 experts per layer, only ~2 missing
→ nearly everything is already resident; there is nothing to prefetch
```

**How do you guess 2 missing experts?**

- Most of the 6 guessed are already in the store
- The wrong guesses **evict hot experts**
- Result: hit rate unchanged, speed down (DS4_AHEAD=1: 7.53 vs 9.96, 24% slower)

**Four separate attempts, one conclusion:**

| Date | Attempt | Result |
|---|---|---|
| 12-08 | lookahead alone | zero gain, hit rate 11–12% |
| 12-08 | same-layer madvise | zero gain |
| 12-09 | DS4_AHEAD=1 | 4.09 vs 6.34 (rolled back) |
| 12-10 | DS4_AHEAD=1 | 7.53 vs 9.96 (rolled back again) |

**Conclusion: prefetch needs a ~40% gap to be worth guessing. With a 2-expert gap, any prediction is a net loss.**

**If someone's hit rate is 60–70%, prefetch is worth trying. At 95%+, skip it entirely.**

### Other dead ends

| Direction | Conclusion | Evidence |
|---|---|---|
| Predicting next-layer routing | hit rate already 99%, wrong guesses are pure cost | measured |
| Eviction-policy variants (LFU flavours) | 60% → 84.4% worked; nothing past that | the expert set a layer touches is simply scattered; further gains need memory |
| AVX-512 | fine cold, slower hot | negative on the 8945HX, rolled back |
| Compressing `dspark` | saves ~8 GB, useless | not worth the size |
| Quantising dense to FP8 | saves ~2.9 GB, but the engine has `add_fp8` with no call site | would need wiring for too little gain |

**The real reason decode was slow** was not code: another program held the VRAM. Freeing 2.2 GB took it from 3.6 straight to 10.2.

### One negative result: expert cache policy

Three policies — LRU, LFU, and a two-part scheme (LFU base + LRU ageing) — measure **within noise on long runs** (11.15 vs 10.98), while LRU is clearly better on short runs (85.3% vs 68.8%). The default is the two-part scheme, but that is caution, not speed.

---

## 6. Known limits

### Vision is currently unavailable

The pack's `vision/mmproj` section (972 MB) is empty, and `tensors.txt` lists zero vision tensors. **The code works** — the whole chain was measured once: an image encoded to 134 rows (565 ms) → prefilled → KV handed over → generated. What is missing is the 972 MB of weights; they have to be extracted from the original GGUF and written back into the section.

### Long-prompt ceiling

Up to 16000 tokens it is a **single submission** (kMaxChunkTokens = 16384 on our side); the engine then loops over it internally in 1024-token blocks — 16000 measures 124.5 t/s across 16 internal blocks.

Above 16384 our layer splits the prompt itself, but **resumed prefill (a second submission at pos != 0) is broken in practice**: the first block runs, the second crashes. Root cause not found, so the current working ceiling is 16384.

### The service layer is not end-to-end verified

The config exists (`whitesea_config.json`), the OpenAI-compatible server starts, but no full client integration test has been run.

---

## 7. Licence and origins

Upstream: Basalt (MIT, Jesús Gulfo), Strata (MIT, Niko1221 and contributors).

Kept: LICENSE, NOTICE.md, THIRD_PARTY_LICENSES. See `NOTICE.md` for full attribution.

---

*All numbers are measured on the laptop described above. Anything computed rather than measured is labelled as such.*
