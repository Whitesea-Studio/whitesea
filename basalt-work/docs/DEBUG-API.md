# Debugging, interfaces, and manual use

> For people who would rather drive this by hand than hand it to an agent.
>
> Whitesea v0.7.1 · 2026-12-11
>
> 中文版: [DEBUG-API.zh.md](DEBUG-API.zh.md)

---

## 1. Where the binaries are

| File | Path | What it is |
|---|---|---|
| `whitesea.exe` | `whitesea-work/bin/whitesea.exe` | The main program (engine proper: both hands and the core) |
| `whitesea-gguf.exe` | `build/whitesea-gguf.exe` | GGUF read/write tool |
| `hand_prefill_test.exe` | `build/hand_prefill_test.exe` | Left hand standalone test |
| `whitesea-vision.exe` | `whitesea-work/bin/whitesea-vision.exe` | Vision encoder (separate process) |

---

## 2. The three switches (environment variables)

The two-hand architecture is gated by three environment variables. **All default to off.** Unset means the engine takes its original path and nothing is affected.

| Variable | Controls | When off |
|---|---|---|
| `OURS_HAND_PREFILL` | Left hand (prefill) | The engine's own prefill |
| `OURS_HAND` | Right hand (decode) | The engine's own decode |
| `OURS_CORE` | Core (handoff) | Each hand runs on its own |

Value rule: **empty string or `"0"` = off, anything else = on.**

```bat
set OURS_HAND_PREFILL=1
set OURS_HAND=1
set OURS_CORE=1
```

All three read the process environment and **re-read on every call**, so you can toggle them mid-process without restarting.

---

## 3. The three interfaces

All three share the same contract: **input, output, switch — everything else is inside.**

### Left hand — `ours::HandPrefill`

Header: `our/include/hand_prefill_ours.hpp`

```cpp
namespace ours {

struct HandPrefillStats {
    double load_ms;      // time spent in open()
    double prefill_ms;   // time spent on this prefill
    int    n_tokens;     // tokens actually prefilled
    double tps;          // prefill speed, tokens/s
};

class HandPrefill {
public:
    static bool enabled();

    bool open(const std::string& pack,        // path to the .whitesea pack
              int max_context,                // KV window limit (128K is fine, KV lives in RAM)
              const std::string& profile,     // expert heat file; empty = the engine's own
              std::string& err);

    // in / n_in     tokens to prefill (thousands at a time is fine)
    // pos           starting position (0 for a new session)
    // total_tokens  the whole prompt's length (NOT this call's n_in)
    //               the engine uses it for prompt_skip; a wrong value only wastes
    //               work, it does not compute wrong
    // logits / n_logits  output buffer for the last position; nullptr = don't want it
    bool run(const int32_t* in, int n_in, int64_t pos, int total_tokens,
             float* logits, int n_logits, std::string& err);

    void close();
    bool is_open() const;

    // Produce the neutral-format KV (WHALEKV1) to hand to the right hand
    std::vector<uint8_t> produce_neutral_kv(int64_t positions, std::string& err);
};

// Global singleton: only one left hand at a time (VRAM/RAM only fits one)
HandPrefill& hand_prefill();

}
```

**Left hand constraints (all of these were bugs once)**

```
--expert-cache 240    without it the expert tier packs 20 per layer, fills the card,
                      and the prompt workspace has no room (reports not enough memory)
--kv-resident 1       route all KV through pinned RAM. Measured 121 t/s at both 8K and
                      128K, so context scales 16x with zero VRAM cost
prepatch              before prefill, lend the expert tier's slots (lend_all);
                      without it the workspace falls 62 MiB short and never starts
```

### Right hand — `ours::HandDecode`

Header: `whitesea/hand-right/hand_decode_ours.hpp`

```cpp
namespace ours {

struct HandDecodeStats {
    double decode_ms;    // time spent generating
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

**Right hand constraints (all of these were bugs once)**

```
Don't call m.reset()  it does cudaMemsetAsync(l.win, ...) and some layers never
                      allocated l.win -> null pointer
feed's logits_rows    the last window must pass 1
tp stays at default 2 let load() adjust it per card count internally
Build with CMake only a hand-written cl invocation gets a different ABI from
                      ds4_model.cu and crashes at runtime
```

### Core — `ours::CoreMin`

Header: `our/include/core_min.hpp`

The core does exactly four things. **No task queue, no channel objects, no state machine.**

```
run(prompt) =
  1  left prefill     left.run(prompt)                  -> KV filled
  2  left hands KV    left.produce_neutral_kv()          -> a blob of bytes
  3  right takes KV   right.enter_with_kv(kv)            -> state ready
  4  right generates  right.run(nullptr, 0, n_out)       -> tokens
```

```cpp
namespace ours {

struct CoreMinStats {
    double left_ms;   // 1 prefill
    double kv_ms;     // 2 KV handoff
    double enter_ms;  // 3 KV load
    double gen_ms;    // 4 generate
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

**The core's three hard boundaries (set 2026-12-09, still in force)**

```
1  The core does not know the hands' internals — it calls four methods on them
2  The hands do not know each other — they only talk to the core
3  Only one hand moves at a time — serial calls are the literal form of this
```

**The core does not cache, copy, or pool.** The only thing it holds is the KV (neutral format, ~1.8 MB for 2000 tokens).

---

## 4. Command line

### Full generation

```bat
whitesea.exe ^
  --model C:\models\whitesea.whitesea ^
  --tokens "100,200,300,400" ^
  --max-context 8192 ^
  --max-new 8
```

Notes:
- **There is no `generate` subcommand word.** Flags go straight after the program name.
- `--tokens` is a list of token IDs (comma separated), not text.
- `--max-new` is how many tokens to generate (default 16).
- `--max-context` is the KV capacity (default 8192).

### Prefill benchmark

```bat
whitesea.exe --model MODEL --tokens-file prompt.txt --prefill 32000 --max-new 0
```

`--prefill CHUNK` sets the batched prefill chunk. **Bigger is faster.** Measured curve:

| chunk | speed |
|---|---|
| 4096 | 80 t/s |
| 8192 | 102 t/s |
| 16384 | 118.9 t/s |
| 32000 | 131 t/s |

### Server mode (OpenAI-compatible API)

```bat
whitesea.exe serve --config whitesea_config.json
```

Listens on 127.0.0.1 by default; the API matches OpenAI's.

---

## 5. Debugging

### 5.1 Timing

| Flag | Prints |
|---|---|
| `--stats` | per-stage breakdown |
| `--profile` | GPU stage times of the decode windows |
| `--decode-timing` | one line per request: where its decode time went |
| `--wait-stats` | the host's wait times in the decode loop |
| `--stage-timing` | per-stage KERNEL-COUNT share (**not** time) |

### 5.2 Tracing

| Flag | What it does |
|---|---|
| `--trace-ring SECONDS` | flight recorder: keeps the last N seconds of events |
| `--trace-dir DIR` | where trace dumps go |
| `--trace-gap-ms MS` | dump a trace on any decode gap of ≥MS ms |
| `--gap-warnings N\|all` | one warning line per decode gap over N ms |

### 5.3 Data dumps

| Flag | Dumps |
|---|---|
| `--dump-residual PATH` | the final residual R (hc x n_embd, f32) |
| `--dump-routing PATH` | routed expert IDs and weights |
| `--dump-mixed PATH` | the post-attention residual |

### 5.4 Diagnostic switches

```bat
set DS4_PROF=1              :: real per-stage timings
set OURS_DEBUG=1            :: ours module debug prints ([ours-dbg2..5])
set OURS_STORE=0            :: disable our expert store, use the engine's own
```

### 5.5 Known debug leftovers

**`whitesea.exe` still prints `[ours-dbg2]` through `[ours-dbg5]`, and it floods the output.** These were left in while chasing the decode problem. They must be removed before release — one copy in `src/models/deepseek41/`, another in `our/left_hand/`.

---

## 6. Current state (what works, what doesn't)

| Item | State | Notes |
|---|---|---|
| Left hand prefill | Works | 118.9 t/s at 16384 tokens, 131 t/s at 32000 |
| Right hand decode (standalone) | Works | 10.2 t/s |
| Full handoff | **Broken** | See below |
| Vision | Unverified | Separate exe, not wired into the main program |
| serve | Partial | Needs `--spec 0` (speculative decoding trips the single-token attention check) |

### Where the full handoff breaks

```
whitesea generate: batched prefill 7 tokens in 9294 ms
whitesea generate: error: deepseek41: attention called for a position that was not staged
```

Root cause is in `src/models/deepseek41/ops_kernels.cpp:604`:

```cpp
bool attention(il, pos, token, x, out, stream, err) {
    if (staged_pos_ != pos || staged_T_ != 1) {
        err = "deepseek41: attention called for a position that was not staged";
        return false;
    }
    ...
}
```

This requires "the position is already staged AND `staged_T_ == 1`". But when prefill finishes, `staged_T_ == N` (however many tokens went in), and the very first decode step calls `attention()` while `staged_T_` is still N. They don't match.

**Observed pattern**: give it N tokens, prefill handles N-1, and the last token's single-step decode throws this error.

**What needs fixing**: after prefill and before the first decode step, a `stage_positions(pos, 1)` call is missing — it should reset the state to single-step.

The call site is `src/models/deepseek41/session.cpp:1803`:

```cpp
if (T == 1 ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
           : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
    return false;
```

---

## 7. Building it yourself

```bat
:: main program
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd C:\merge\build
cmake --build . --config Release --target whitesea

:: left hand test
cmake --build . --config Release --target hand_prefill_test
```

**CMake only.** A hand-written `cl` build has a different ABI from `ds4_model.cu` and crashes at runtime.

---

## 8. Error reference

| Error | Meaning | What to do |
|---|---|---|
| `unknown argument: generate` | There is no generate subcommand word | Put the flags straight after the program name |
| `attention called for a position that was not staged` | No re-stage after prefill | See section 6; known bug |
| `the position exceeds the context (N tokens)` | Token count exceeds `--max-context` | Raise `--max-context` |
| `not enough free device memory for the prompt workspaces` | VRAM is taken by experts | Add `--expert-cache 240` |
| `asks for N expert(s) per layer on the card` | Expert cache asks for too much | Lower `--expert-cache` |

---

*All numbers measured on an RTX 5060 Laptop 8 GB + Ryzen 9 8945HX + 32 GB DDR5. Estimates are marked as such.*
