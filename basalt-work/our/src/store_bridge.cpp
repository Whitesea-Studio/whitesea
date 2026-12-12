// our/src/store_bridge.cpp
// ours/hook-14: hook Strata's O_DIRECT expert store onto ExpertTier.
//
// Why this lives in its own translation unit: store.hpp pulls in <windows.h>, and
// windows.h still carries the 16-bit era `#define far`. That macro turns
//     bool main = false, far = false;
// into
//     bool main = false, = false;
// so nothing that includes <windows.h> may share a TU with expert_tier.cpp.
#include "whitesea/core/expert_tier.hpp"

#include "ours_store/store.hpp"
#include <algorithm>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace whitesea::core {

// v1 only initialises the store (no path takes over yet): it verifies the thing
// starts and that the geometry we hand it points at the right bytes.
//   OURS_STORE=1      enable
//   OURS_STORE_MIB=N  budget in MiB (default 512, so it does not compete with the RAM tier yet)
bool ExpertTier::open_store(std::string& err) {
    const char* on = std::getenv("OURS_STORE");
    if (on == nullptr || *on == 0 || *on == '0') return true;   // off by default
    if (s_.path.empty() || s_.layers.empty() || n_layers_ <= 0) return true;
    (void) err;

    // the mapped file goes through the page cache; this handle bypasses it
    std::vector<ours::os::fd_t> dfds(1), pfds(1);
    dfds[0] = ours::os::open_direct(s_.path);
    if (dfds[0] == ours::os::kBadFd) {
        whitesea::log::warn(s_.area.c_str(), "ours/store: cannot open %s unbuffered, staying on mmap", s_.path.c_str());
        return true;
    }
    pfds[0] = dfds[0];

    // Whitesea lays an expert out as one contiguous [gate|up|down] blob, so only
    // segment 0 is filled; segments 1 and 2 stay empty (start_fill skips them).
    std::vector<ours::ExpertStore::LayerGeo> geo((size_t) n_layers_);
    uint64_t max_blob = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        ours::ExpertStore::LayerGeo& gl = geo[(size_t) l];
        gl.n_exp = n_expert_;
        gl.file[0] = 0;
        gl.off[0] = s_.range.offset + el.offset;
        gl.stride[0] = el.blob_bytes;
        gl.bytes[0] = el.blob_bytes;
        gl.tr[0] = 0;
        gl.blob = el.blob_bytes;
        gl.file[1] = -1;
        gl.file[2] = -1;
        gl.bytes[1] = 0;
        gl.bytes[2] = 0;
        if (el.blob_bytes > max_blob) max_blob = el.blob_bytes;
    }

    ours::ExpertStore::Cfg cfg;
    const char* mib = std::getenv("OURS_STORE_MIB");
    const uint64_t budget = (uint64_t) (mib != nullptr ? std::atoi(mib) : 512) << 20;
    cfg.budget_bytes = budget;
    cfg.floor_bytes = 0;    // the RAM floor was already taken by ram_reserve
    cfg.threads = 8;
    cfg.policy = ours::ExpertStore::kLfu;
    cfg.reserve = 64;
    cfg.vis_percent = 0;    // no zero-copy: Strata measured PCIe reads slower than the CPU lane
    cfg.decay = 0.97f;
    cfg.decay_every = 240;

    store_ = new ours::ExpertStore();
    if (!store_->init(cfg, geo, dfds, pfds)) {
        whitesea::log::warn(s_.area.c_str(), "ours/store: init failed (budget %llu MiB, blob %llu), staying on mmap",
                          (unsigned long long) (budget >> 20), (unsigned long long) max_blob);
        delete store_;
        store_ = nullptr;
        return true;
    }
    whitesea::log::info(s_.area.c_str(), "ours/store: ready, %llu slots of %.2f MiB (budget %llu MiB, lfu %.2f/%d, unbuffered)",
                      (unsigned long long) store_->slots_max(), (double) store_->slot_bytes() / 1048576.0,
                      (unsigned long long) (budget >> 20), cfg.decay, cfg.decay_every);
    store_warm();   // ours/hook-14: fill it from the routing profile before the first request waits on it
    return true;
}

// ---------------------------------------------------------------------------
// The three forwarders expert_tier.cpp calls. Everything that needs the full
// ExpertStore type stays in this TU.
// ---------------------------------------------------------------------------

bool ExpertTier::store_has(int layer, int e) const {
    if (store_ == nullptr) return false;
    return store_->find(layer, e) >= 0;
}

const uint8_t* ExpertTier::store_blob(int layer, int e) const {
    if (store_ == nullptr) return nullptr;
    const int s = store_->find(layer, e);
    return s >= 0 ? store_->blob(s) : nullptr;
}

// Blocking: begin() starts the reads, wait_slots() waits for them. v1 trades the
// overlap for a simple correctness check; the begin/ready/wait split comes later.
int ExpertTier::store_ensure(int layer, const int32_t* es, int n) {
    if (store_ == nullptr || es == nullptr || n <= 0) return 0;
    if (n > kMaxK) return 0;
    int ids[512];
    for (int i = 0; i < n; ++i) ids[i] = es[i];
    std::vector<char> ok;
    store_->ensure(layer, ids, n, ok);
    int got = 0;
    for (char c : ok) if (c) ++got;
    return got;
}


// ---------------------------------------------------------------------------
// Warm start: fill the store from the routing profile before the first request.
//
// Without it the LFU has to relearn the hot set from scratch, and until it has,
// every decode step still reads ~2.3 GB off the SSD. Strata does the same thing
// ("the 38 hottest experts read in"); its 61% RAM hit rate comes from this step,
// not from the eviction policy.
//
// OURS_STORE_WARM=0 turns it off; OURS_STORE_WARM_SEC how long to wait for the
// reads to land (default 12).
// ---------------------------------------------------------------------------
void ExpertTier::store_warm() {
    if (store_ == nullptr) return;
    const char* off = std::getenv("OURS_STORE_WARM");
    if (off != nullptr && *off != 0 && *off != '0') return;

    std::vector<std::pair<int, int>> want;
    std::string src;

    // ours/hook-16: this model's own record first (what it actually routed to),
    // because a static profile guesses what is hot on someone else's build.
    {
        const char* gp = std::getenv("OURS_GAIN_FILE");
        const std::string gf = (gp != nullptr && *gp != 0) ? std::string(gp) : std::string("C:\\merge\\ours-gain.bin");
        std::vector<float> gm;
        // ours/hook-22: read the record straight from the file (no shadow warehouse).
        {
            std::FILE* hf = std::fopen(gf.c_str(), "rb");
            if (hf != nullptr) {
                int32_t hdr[2] = {0, 0};
                if (std::fread(hdr, sizeof hdr, 1, hf) == 1) {
                    const size_t n = (size_t) hdr[0] * (size_t) hdr[1];
                    if (n == (size_t) n_layers_ * (size_t) n_expert_) {
                        gm.resize(n);
                        if (std::fread(gm.data(), sizeof(float), n, hf) != n) gm.clear();
                    }
                }
                std::fclose(hf);
            }
        }
        if (gm.size() == (size_t) n_layers_ * (size_t) n_expert_) {
            for (int l = 0; l < n_layers_; ++l)
                for (int e = 0; e < n_expert_; ++e)
                    if (gm[(size_t) l * (size_t) n_expert_ + (size_t) e] > 0.0f) want.emplace_back(l, e);
            // [2026-12-12] hottest first: preload() weights the head of the list highest and fills the
            // slots from the tail. Sorting coldest-first put the never-routed experts on top, so the
            // 1838 warmed slots held the ones nothing asks for (36.8% hit where the profile holds ~87%).
            std::sort(want.begin(), want.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return gm[(size_t) a.first * (size_t) n_expert_ + (size_t) a.second] >
                       gm[(size_t) b.first * (size_t) n_expert_ + (size_t) b.second];   // hottest first
            });
            src = gf + " (learned)";
        }
    }

    // fall back to the static routing profile
    if (want.empty() && !s_.expert_profile.empty()) {
        std::error_code fec;
        const uint64_t bytes = (uint64_t) std::filesystem::file_size(s_.expert_profile, fec);
        if (!fec && bytes > 0) {
            std::vector<std::pair<int32_t, int32_t>> pairs;
            int64_t slots = 0;
            std::string perr;
            const int64_t pl = s_.profile_layers > 0 ? (int64_t) s_.profile_layers : (int64_t) n_layers_;
            if (core::read_expert_profile(core::FileRange{s_.expert_profile, 0, bytes}, pl, n_expert_, pairs, slots, perr)) {
                // [2026-12-12] preload() takes the list hottest first (it gives the first entry the top
                // weight and fills the slots from the tail). The profile file is written hottest first,
                // so walk it in file order - walking it backwards ranked the coldest experts highest and
                // the store warmed itself full of the ones nothing asks for (36.8% hit instead of ~87%).
                for (size_t i = 0; i < pairs.size(); ++i) {
                    const int l = pairs[i].first - s_.profile_layer_lo;
                    const int e = pairs[i].second;
                    if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) continue;
                    want.emplace_back(l, e);
                }
                if (!want.empty()) src = s_.expert_profile + " (profile)";
            }
        }
    }

    if (want.empty()) {
        whitesea::log::warn(s_.area.c_str(), "ours/store: nothing to warm from (no record, no profile) - the LFU starts cold");
        return;
    }

    const size_t took = store_->preload(want, 8);
    whitesea::log::info(s_.area.c_str(), "ours/store: warming from %s - %zu of %zu experts queued",
                      src.c_str(), took, want.size());

    // preload() only starts the reads; wait for them so the first request finds them
    const char* wsec = std::getenv("OURS_STORE_WARM_SEC");
    const int sec = wsec != nullptr ? std::atoi(wsec) : 12;
    for (int t = 0; t < sec * 10; ++t) {
        if (store_->busy_ms() < 1.0 && store_->slots_allocated() >= (size_t) took) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    whitesea::log::info(s_.area.c_str(), "ours/store: warm done - %llu slots, %llu MiB read, %.1f s busy",
                      (unsigned long long) store_->slots_allocated(),
                      (unsigned long long) (store_->stats().bytes_read.load() >> 20), store_->busy_ms() / 1000.0);
}

void ExpertTier::store_hit_rate(double& rate, long long& hits, long long& misses) const {
    rate = 0.0;
    hits = misses = 0;
    if (store_ == nullptr) return;
    const auto& st = store_->stats();
    hits = (long long) st.hits.load();
    misses = (long long) st.misses.load();
    const long long n = hits + misses;
    rate = n > 0 ? (double) hits / (double) n : 0.0;
}

void ExpertTier::store_save_heat() {
    if (store_ == nullptr) return;
    const char* gp = std::getenv("OURS_GAIN_FILE");
    const std::string gf = (gp != nullptr && *gp != 0) ? std::string(gp) : std::string("C:\\merge\\ours-gain.bin");
    std::vector<float> h;
    store_->export_heat(h);
    if (h.empty()) return;
    std::FILE* f = std::fopen(gf.c_str(), "wb");
    if (f == nullptr) return;
    const int32_t hdr[2] = {(int32_t) n_layers_, (int32_t) n_expert_};
    std::fwrite(hdr, sizeof hdr, 1, f);
    std::fwrite(h.data(), sizeof(float), h.size(), f);
    std::fclose(f);
}

// ours/hook-19: start the next layer's likely reads now, while this layer computes.
// Returned count = how many were queued (0 when they are all in already).
int ExpertTier::store_prefetch_layer(int layer, int n) {
    if (store_ == nullptr || layer < 0 || layer >= n_layers_) return 0;
    std::vector<int> ids;
    store_->top_experts(layer, n, ids);
    if (ids.empty()) return 0;
    std::vector<std::pair<int, int>> want;
    want.reserve(ids.size());
    for (int e : ids)
        if (store_->find(layer, e) < 0) want.emplace_back(layer, e);   // only what is not here yet
    if (want.empty()) return 0;
    return (int) store_->prefetch_async(want, 4);   // ours/hook-19: fire and forget
}

int ExpertTier::store_prefetch(int layer, const int32_t* es, int n) {
    if (store_ == nullptr || es == nullptr || n <= 0) return 0;
    std::vector<std::pair<int, int>> want;
    want.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        const int e = es[i];
        if (e < 0 || e >= n_expert_) continue;
        if (store_->find(layer, e) < 0) want.emplace_back(layer, e);
    }
    if (want.empty()) return 0;
    return (int) store_->prefetch_async(want, 4);
}
}  // namespace whitesea::core
