#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include "qwen4_common.hpp"
#include "qwen4_tables.hpp"
#include "qwen4_shaders_core.hpp"
#include "qwen4_shaders_quant.hpp"
#include "qwen4_loader.hpp"
struct Sampler { int vocab_size; float temperature; float topp; unsigned long long rng_state; };
#include "qwen4_server.hpp"

// ----------------------------------------------------------------------------
// Fast Dispatch Helpers

static inline bool use_blocked_f16_mv36() {
    return fast_mv_kernels_enabled36() && blocked_mv_kernels_enabled36();
}

static inline void mv16_ds36(const DeviceTensor36& w, VulkanCompute::Pipeline* pipe,
                             VkDescriptorSet ds, int accum = 0, int off = 0) {
    if (w.raw && pipe != &p36_mv16) {
        PCMatQ36 p{w.k, w.n, accum, off, w.base_byte,
                   (int)ggml_block_size36(w.type), (int)ggml_block_elems36(w.type)};
        // Unified quant static matvec runs 2 rows/subgroup.
        vk.dispatch_ds(*pipe, ds, &p, sizeof(p), mat_groups_blk36(w.n, 2), 1, 1);
        return;
    }
    PCMat36 p{w.k, w.n, accum, off};
    const uint32_t grp = use_blocked_f16_mv36() ? mat_groups_blk36(w.n, 4) : mat_groups36(w.n);
    vk.dispatch_ds(*pipe, ds, &p, sizeof(p), grp, 1, 1);
}

static inline void mv32_ds36(const DeviceTensor36& w, VkDescriptorSet ds, int accum = 0, int off = 0) {
    PCMat36 p{w.k, w.n, accum, off};
    vk.dispatch_ds(p36_mv32, ds, &p, sizeof(p), mat_groups36(w.n), 1, 1);
}

static inline void barrier36(std::initializer_list<VulkanBuffer*> b) {
    vk.compute_barrier(b);
}

// ----------------------------------------------------------------------------
// Qwen4 PLE / Engram Host N-gram Hash + Lazy Mmap Row Gather

static void record_token_history36(Transformer36& t, int pos, int token) {
    if (pos < 0) return;
    if ((size_t)pos >= t.token_history.size())
        t.token_history.resize((size_t)pos + 1, -1);
    t.token_history[(size_t)pos] = token;
}

static void prefetch_ple_range36(const Transformer36& t, int pos0, int n) {
#if !defined _WIN32
    const auto& c = t.config;
    if (!c.ple_active || !t.ple_table_ptr || n <= 0) return;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const int eos = (int)c.ple_eos_token_id;
    const size_t rb = t.ple_row_bytes;
    for (int i = 0; i < n; ++i) {
        const int pos = pos0 + i;
        int64_t ctx[16];
        ctx[0] = (pos >= 0 && (size_t)pos < t.token_history.size() && t.token_history[(size_t)pos] >= 0)
               ? (int64_t)t.token_history[(size_t)pos] : (int64_t)eos;
        bool cut = false;
        for (int s = 1; s < c.ple_ngram_size; ++s) {
            int prev_tok = (pos - s >= 0 && (size_t)(pos - s) < t.token_history.size())
                         ? t.token_history[(size_t)(pos - s)] : -1;
            cut = cut || prev_tok < 0 || prev_tok == eos;
            ctx[s] = cut ? (int64_t)eos : (int64_t)prev_tok;
        }
        for (int ng = 2; ng <= c.ple_ngram_size; ++ng) {
            uint64_t mixed = (uint64_t)ctx[0] * c.ple_layer_multipliers[0];
            for (int j = 1; j < ng; ++j)
                mixed ^= (uint64_t)ctx[j] * c.ple_layer_multipliers[(size_t)j];
            const int base = (ng - 2) * c.ple_heads_per_ngram;
            for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                const int h_i = base + g;
                const uint64_t row = (mixed % c.ple_head_vocab_sizes[(size_t)h_i]) + c.ple_head_offsets[(size_t)h_i];
                if (row >= t.ple_table_rows) continue;
                uintptr_t p0 = reinterpret_cast<uintptr_t>(t.ple_table_ptr + row * (uint64_t)rb);
                uintptr_t pa = p0 & ~(uintptr_t)(page - 1);
                madvise(reinterpret_cast<void*>(pa), (size_t)((p0 + rb) - pa), MADV_WILLNEED);
            }
        }
    }
#else
    (void)t; (void)pos0; (void)n;
#endif
}

struct PlePool36 {
    static constexpr int N = 8;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::thread workers[N];
    std::function<void(int)> fn;
    int count = 0;
    std::atomic<int> next_idx{0};
    int remaining = 0;
    uint64_t gen = 0;
    bool stop = false;
    PlePool36() {
        for (int i = 0; i < N; ++i) {
            workers[i] = std::thread([this]() {
                uint64_t my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    lk.unlock();
                    for (;;) {
                        int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= count) break;
                        fn(idx);
                    }
                    lk.lock();
                    if (--remaining == 0) cv_done.notify_one();
                }
            });
        }
    }
    ~PlePool36() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv_go.notify_all();
        for (int i = 0; i < N; ++i) if (workers[i].joinable()) workers[i].join();
    }
    void run(int n, std::function<void(int)> f) {
        if (n <= 1) { for (int i = 0; i < n; ++i) f(i); return; }
        std::unique_lock<std::mutex> lk(mu);
        fn = std::move(f);
        count = n;
        next_idx.store(0, std::memory_order_relaxed);
        remaining = N;
        ++gen;
        lk.unlock();
        cv_go.notify_all();
        lk.lock();
        cv_done.wait(lk, [&]() { return remaining == 0; });
    }
};

static void gather_ple_embedding36(const Transformer36& t, int pos, float* dst) {
    const auto& c = t.config;
    if (!c.ple_active || !t.ple_table_ptr) return;
    int64_t ctx[16];
    const int eos = (int)c.ple_eos_token_id;
    ctx[0] = (pos >= 0 && (size_t)pos < t.token_history.size() && t.token_history[(size_t)pos] >= 0)
           ? (int64_t)t.token_history[(size_t)pos] : (int64_t)eos;
    bool cut = false;
    for (int s = 1; s < c.ple_ngram_size; ++s) {
        int prev_tok = (pos - s >= 0 && (size_t)(pos - s) < t.token_history.size())
                     ? t.token_history[(size_t)(pos - s)] : -1;
        cut = cut || prev_tok < 0 || prev_tok == eos;
        ctx[s] = cut ? (int64_t)eos : (int64_t)prev_tok;
    }
    const uint32_t ty = t.ple_table_type;
    const int hd = c.ple_head_dim;
    const size_t rb = t.ple_row_bytes;
    const size_t be = ggml_block_elems36(ty);
    const size_t bs = ggml_block_size36(ty);
    const int n_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
    const uint8_t* srcs[64];
    for (int n = 2; n <= c.ple_ngram_size; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * c.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j)
            mixed ^= (uint64_t)ctx[j] * c.ple_layer_multipliers[(size_t)j];
        const int base = (n - 2) * c.ple_heads_per_ngram;
        for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
            const int h_i = base + g;
            const uint64_t row = (mixed % c.ple_head_vocab_sizes[(size_t)h_i]) + c.ple_head_offsets[(size_t)h_i];
            if (row >= t.ple_table_rows) throw std::runtime_error("PLE hashed row out of table bounds");
            srcs[h_i] = t.ple_table_ptr + row * (uint64_t)rb;
        }
    }
    bool any_cold = false;
#if !defined(_WIN32)
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    for (int h_i = 0; h_i < n_heads; ++h_i) {
        uintptr_t p0 = reinterpret_cast<uintptr_t>(srcs[h_i]);
        uintptr_t pa = p0 & ~(uintptr_t)(page - 1);
        size_t span = (size_t)((p0 + rb) - pa);
        size_t np = (span + page - 1) / page;
        unsigned char vec[4] = {};
        bool hot = (np <= 4) && (mincore(reinterpret_cast<void*>(pa), span, vec) == 0);
        if (hot) { for (size_t k = 0; k < np; ++k) if ((vec[k] & 1u) == 0u) { hot = false; break; } }
        if (!hot) {
            any_cold = true;
            madvise(reinterpret_cast<void*>(pa), span, MADV_WILLNEED);
        }
    }
#endif
    auto decode_head = [&](int h_i) {
        const uint8_t* src = srcs[h_i];
        float* out = dst + (size_t)h_i * (size_t)hd;
        if (ty == GGML_TYPE_BF16) {
            for (int j = 0; j < hd; ++j) out[j] = bf16_f32_36(rd16(src + (size_t)j * 2));
        } else if (ty == GGML_TYPE_F16) {
            for (int j = 0; j < hd; ++j) out[j] = f16_f32_36(rd16(src + (size_t)j * 2));
        } else if (ty == GGML_TYPE_F32) {
            memcpy(out, src, (size_t)hd * 4);
        } else {
            for (size_t b = 0; b < (size_t)hd / be; ++b)
                dequant_block36(ty, src + b * bs, out + b * be);
        }
    };
    if (any_cold && n_heads > 1) {
        static PlePool36 pool;
        pool.run(n_heads, decode_head);
    } else {
        for (int h_i = 0; h_i < n_heads; ++h_i) decode_head(h_i);
    }
}

// ----------------------------------------------------------------------------
// Staged Expert Cache Management (Fixed Shared-Cache Ownership)

#include "qwen4_cpu_experts.hpp"

static const char* glsl_vec_add_36 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(std430, binding = 0) buffer Out { float y[]; };
layout(std430, binding = 1) readonly buffer In { float x[]; };
layout(push_constant) uniform PC { int n; int u0; int u1; int u2; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < n) y[i] += x[i];
}
)GLSL";

static inline int cpu_miss_mode36() {
    const char* e = getenv("QWEN36_CPU_MISS");
    if (!e || !*e) return 0;
    if (strcmp(e, "auto") == 0 || strcmp(e, "adaptive") == 0) return 1;
    int v = atoi(e);
    return v < 0 ? 0 : (v > 2 ? 2 : v);
}

static inline bool cpu_miss_gate_ok36(const Shard36& shd, const Config36& c) {
    const int m = cpu_miss_mode36();
    if (m == 0) return false;
    if (m == 2) return true;
    const uint64_t tot = shd.cache_live_hits + shd.cache_live_misses;
    if (tot < 64) return false;
    const double miss_rate = (double)shd.cache_live_misses / (double)tot;
    return (miss_rate * (double)c.experts_used) >= 6.0;
}

static inline bool cpu_miss_enabled36() {
    return cpu_miss_mode36() != 0;
}

struct CpuMissScratch36 {
    VulkanBuffer x_host, ids_host, w_host, out_host;
    int dim = 0;
    void ensure(int d) {
        if (dim == d && x_host.handle) return;
        dim = d;
        x_host   = vk.create_gtt_buffer((VkDeviceSize)d * sizeof(float));
        ids_host = vk.create_gtt_buffer(64);
        w_host   = vk.create_gtt_buffer(64);
        out_host = vk.create_gtt_buffer((VkDeviceSize)d * sizeof(float));
    }
};
static CpuMissScratch36 g_cpu_miss_scratch;
static CpuMissPool36 g_cpu_miss_pool;

static void stage_active_experts36(Transformer36& t, Layer36& w, int layer, size_t si, bool trace) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    auto& s = shd.s;
    if (w.exp_gate.converted && w.exp_up.converted && w.exp_down.converted) return;

    const bool batched = vk.recording;
    auto gpuStart = std::chrono::steady_clock::now();
    if (batched) {
        vk.end_commands();
        ++vk.statSubmits;
        ++vk.statPreRouterSubmits;
        VkSubmitInfo preRouter{};
        preRouter.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        preRouter.commandBufferCount = 1;
        preRouter.pCommandBuffers = &vk.cmdBuf;
        VulkanCompute::check(vkQueueSubmit(vk.queue, 1, &preRouter, vk.fence), "vkQueueSubmit(pre-router)");
        vk.submit_router_readback(s.route_ids, s.route_weights,
                                  s.route_ids.mapped, s.route_weights.mapped, true);
        vk.wait_router_readback(s.route_ids, s.route_weights,
                                s.route_ids.mapped, s.route_weights.mapped);
        // Drain pre-router fence before resetting main cmdBuf below.
        VulkanCompute::check(vkWaitForFences(vk.device, 1, &vk.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(pre-router)");
        VulkanCompute::check(vkResetFences(vk.device, 1, &vk.fence), "vkResetFences(pre-router)");
    } else {
        vk.submit_router_readback(s.route_ids, s.route_weights,
                                  s.route_ids.mapped, s.route_weights.mapped, false);
        vk.wait_deferred();
    }

    int* ids = static_cast<int*>(s.route_ids.mapped);
    double gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gpuStart).count();

    int cur[8];
    for (int i = 0; i < c.experts_used; i++) {
        cur[i] = ids[i];
        if (cur[i] < 0 || cur[i] >= c.experts)
            throw std::runtime_error("router produced an invalid expert id");
    }

    // Shared cache belongs exclusively to shd.last_staged_layer.
    // A hit or dirty-slot reuse is valid iff THIS layer already owns the cache.
    const bool sameOwner = (shd.last_staged_layer == layer) && w.cache_valid;
    bool fullHit = false;
    if (sameOwner && c.experts_used > 0) {
        int sortedCur[8], sortedLast[8];
        memcpy(sortedCur, cur, (size_t)c.experts_used * sizeof(int));
        memcpy(sortedLast, w.last_ids, (size_t)c.experts_used * sizeof(int));
        std::sort(sortedCur, sortedCur + c.experts_used);
        std::sort(sortedLast, sortedLast + c.experts_used);
        fullHit = (memcmp(sortedCur, sortedLast, (size_t)c.experts_used * sizeof(int)) == 0);
    }

    (fullHit ? w.cache_hits : w.cache_misses)++;
    int dirty[8];
    int nDirty = 0;
    auto copyStart = std::chrono::steady_clock::now();

    if (fullHit) {
        int perm[8];
        for (int i = 0; i < c.experts_used; i++) {
            for (int j = 0; j < c.experts_used; j++) {
                if (w.last_ids[i] == cur[j]) { perm[i] = j; break; }
            }
        }
        float* rw = static_cast<float*>(s.route_weights.mapped);
        float oldw[8];
        for (int i = 0; i < c.experts_used; i++) oldw[i] = rw[i];
        for (int i = 0; i < c.experts_used; i++) {
            rw[i] = oldw[perm[i]];
            ids[i] = i;
        }
        w.cache_hit_tokens++;
    } else {
        // Build slot assignment preserving any expert already resident in-place
        // if this layer still owns the cache, minimizing PCIe upload bytes.
        int slot_expert[8];
        int cur_to_slot[8];
        for (int i = 0; i < c.experts_used; i++) { slot_expert[i] = -1; cur_to_slot[i] = -1; }

        if (sameOwner) {
            for (int i = 0; i < c.experts_used; i++) {
                int res = w.cache_slot_ids[i];
                for (int j = 0; j < c.experts_used; j++) {
                    if (cur[j] == res) {
                        slot_expert[i] = res;
                        cur_to_slot[j] = i;
                        break;
                    }
                }
            }
        }
        // Fill remaining experts into empty/dirty slots.
        int next_free = 0;
        for (int j = 0; j < c.experts_used; j++) {
            if (cur_to_slot[j] >= 0) continue;
            while (next_free < c.experts_used && slot_expert[next_free] >= 0) ++next_free;
            slot_expert[next_free] = cur[j];
            cur_to_slot[j] = next_free;
            dirty[nDirty++] = next_free;
        }

        // Copy only dirty slots into host staging buffers.
        for (int k = 0; k < nDirty; k++) {
            const int slot = dirty[k];
            const int eid = slot_expert[slot];
            if (!w.exp_gate.converted && s.expert_gate_stage.mapped && w.exp_gate.slice_bytes) {
                memcpy(static_cast<uint8_t*>(s.expert_gate_stage.mapped) + (size_t)slot * w.exp_gate.slice_bytes,
                       w.exp_gate.host + (size_t)eid * w.exp_gate.slice_bytes, w.exp_gate.slice_bytes);
            }
            if (!w.exp_up.converted && s.expert_up_stage.mapped && w.exp_up.slice_bytes) {
                memcpy(static_cast<uint8_t*>(s.expert_up_stage.mapped) + (size_t)slot * w.exp_up.slice_bytes,
                       w.exp_up.host + (size_t)eid * w.exp_up.slice_bytes, w.exp_up.slice_bytes);
            }
            if (!w.exp_down.converted && s.expert_down_stage.mapped && w.exp_down.slice_bytes) {
                memcpy(static_cast<uint8_t*>(s.expert_down_stage.mapped) + (size_t)slot * w.exp_down.slice_bytes,
                       w.exp_down.host + (size_t)eid * w.exp_down.slice_bytes, w.exp_down.slice_bytes);
            }
        }

        // Map router slot indices directly to cache slots (route_weights stays in cur order).
        for (int j = 0; j < c.experts_used; j++) ids[j] = cur_to_slot[j];
        for (int i = 0; i < c.experts_used; i++) {
            w.cache_slot_ids[i] = slot_expert[i];
            w.last_ids[i] = slot_expert[i];
        }
        w.cache_dirty_copies += (uint64_t)nDirty;
        w.cache_miss_tokens++;
        w.cache_valid = true;
        shd.last_staged_layer = layer;
    }

    double copyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copyStart).count();
    if (trace) {
        fprintf(stderr, "[First token] layer %d router %.1f ms; CPU pack %.1f ms (%s, dirty=%d)\n",
                layer + 1, gpuMs, copyMs, fullHit ? "HIT" : "MISS", nDirty);
    }

    if (!vk.recording) vk.begin_commands();
    if (!fullHit && nDirty > 0) {
        vk.host_to_transfer_barrier({&s.expert_gate_stage, &s.expert_up_stage, &s.expert_down_stage});
        for (int k = 0; k < nDirty; k++) {
            const VkDeviceSize slot = (VkDeviceSize)dirty[k];
            if (!w.exp_gate.converted && w.exp_gate.slice_bytes)
                vk.copy_buffer_recorded(s.expert_gate_stage, s.expert_gate_cache, w.exp_gate.slice_bytes,
                                        slot * w.exp_gate.slice_bytes, slot * w.exp_gate.slice_bytes);
            if (!w.exp_up.converted && w.exp_up.slice_bytes)
                vk.copy_buffer_recorded(s.expert_up_stage, s.expert_up_cache, w.exp_up.slice_bytes,
                                        slot * w.exp_up.slice_bytes, slot * w.exp_up.slice_bytes);
            if (!w.exp_down.converted && w.exp_down.slice_bytes)
                vk.copy_buffer_recorded(s.expert_down_stage, s.expert_down_cache, w.exp_down.slice_bytes,
                                        slot * w.exp_down.slice_bytes, slot * w.exp_down.slice_bytes);
        }
        vk.transfer_to_compute_barrier({&s.expert_gate_cache, &s.expert_up_cache, &s.expert_down_cache});
    }
    vk.host_to_compute_barrier(s.route_ids);
    vk.host_to_compute_barrier(s.route_weights);
}

// ----------------------------------------------------------------------------
// Per-Shard Forward Pass (Zero-Hash Pre-Resolved Dispatches + FlashDecoding)

static void flush_expert_cache_promotes36(Transformer36& t, size_t si) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    auto& s = shd.s;
    if (shd.pending_promotes.empty() || shd.cache_tier_count == 0 || !s.expert_cache_map.handle) return;
    const VkDeviceSize map_bytes = (VkDeviceSize)(shd.cache_map_host.size() * sizeof(int32_t));
    const bool bulk_map = (shd.pending_promotes.size() > 32 && map_bytes > 0 && map_bytes <= 65536);
    if (!bulk_map) {
        const int32_t neg1 = -1;
        for (const auto& p : shd.pending_promotes) {
            if (p.old_key >= 0)
                vkCmdUpdateBuffer(vk.cmdBuf, s.expert_cache_map.handle,
                                  (VkDeviceSize)((size_t)p.old_key * sizeof(int32_t)), sizeof(int32_t), &neg1);
        }
    }
    for (const auto& p : shd.pending_promotes) {
        auto& w = t.weights.layer[(size_t)p.layer];
        auto& ct = shd.cache_tiers[w.cache_tier >= 0 ? w.cache_tier : 0];
        const VkDeviceSize dst_base = (VkDeviceSize)(ct.base_byte + (uint64_t)p.slot * (uint64_t)ct.slot_bytes);
        vk.copy_buffer_recorded(w.expert_file, ct.pool, (VkDeviceSize)w.exp_down.slice_bytes,
                                (VkDeviceSize)(w.expert_tensor_off[0] + (uint64_t)p.eid * (uint64_t)w.exp_down.slice_bytes),
                                dst_base + (VkDeviceSize)ct.off[0]);
        vk.copy_buffer_recorded(w.expert_file, ct.pool, (VkDeviceSize)w.exp_gate.slice_bytes,
                                (VkDeviceSize)(w.expert_tensor_off[1] + (uint64_t)p.eid * (uint64_t)w.exp_gate.slice_bytes),
                                dst_base + (VkDeviceSize)ct.off[1]);
        vk.copy_buffer_recorded(w.expert_file, ct.pool, (VkDeviceSize)w.exp_up.slice_bytes,
                                (VkDeviceSize)(w.expert_tensor_off[2] + (uint64_t)p.eid * (uint64_t)w.exp_up.slice_bytes),
                                dst_base + (VkDeviceSize)ct.off[2]);
        if (!bulk_map) {
            const int32_t new_key = p.layer * c.experts + p.eid;
            const int32_t slot_v = p.slot;
            vkCmdUpdateBuffer(vk.cmdBuf, s.expert_cache_map.handle,
                              (VkDeviceSize)((size_t)new_key * sizeof(int32_t)), sizeof(int32_t), &slot_v);
        }
    }
    if (bulk_map)
        vkCmdUpdateBuffer(vk.cmdBuf, s.expert_cache_map.handle, 0, map_bytes, shd.cache_map_host.data());
    vk.transfer_to_compute_barrier({&s.expert_cache_map});
    for (int bi = 0; bi < shd.cache_tier_count; ++bi)
        if (shd.cache_tiers[bi].pool.handle) vk.transfer_to_compute_barrier({&shd.cache_tiers[bi].pool});
    shd.pending_promotes.clear();
}

static void seed_expert_cache_prefill36(Transformer36& t, size_t si, int M, bool do_flush) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    if (shd.cache_slots == 0 || shd.cache_map_host.empty() || !shd.s.prefill_route_log.mapped || M <= 0) return;
    static const int seed_max_env = []() {
        const char* e = getenv("QWEN36_CACHE_SEED_MAX");
        return e ? std::max(0, atoi(e)) : -1;
    }();
    if (seed_max_env == 0) return;
    const uint8_t* base = static_cast<const uint8_t*>(shd.s.prefill_route_log.mapped);
    const int n_ids = M * c.experts_used;
    for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
        const auto& w = t.weights.layer[(size_t)l];
        if (!w.dc.use_expert_cache) continue;
        if ((w.expert_file.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
        const int* ids = reinterpret_cast<const int*>(base + (size_t)(l - shd.layer_begin) * shd.prefill_log_stride);
        for (int i = 0; i < n_ids; ++i) {
            const int eid = ids[i];
            if (eid < 0 || eid >= c.experts) continue;
            ++shd.cache_freq[(size_t)(l * c.experts + eid)];
        }
    }
    if (!do_flush) return;
    struct Cand { int layer; int eid; int key; uint32_t freq; };
    int seeded = 0;
    for (int ti = 0; ti < shd.cache_tier_count; ++ti) {
        auto& ct = shd.cache_tiers[ti];
        if (ct.slots == 0) continue;
        std::vector<Cand> cands;
        cands.reserve(2048);
        for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
            const auto& w = t.weights.layer[(size_t)l];
            if (!w.dc.use_expert_cache || w.cache_tier != ti) continue;
            if ((w.expert_file.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
            for (int eid = 0; eid < c.experts; ++eid) {
                const int key = l * c.experts + eid;
                const uint32_t f = shd.cache_freq[(size_t)key];
                if (f == 0 || shd.cache_map_host[(size_t)key] >= 0) continue;
                cands.push_back({l, eid, key, f});
            }
        }
        if (cands.empty()) continue;
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });
        const int free_slots = (int)(ct.slots - ct.used);
        int cap = (free_slots > 0) ? free_slots : 96;
        if (seed_max_env > 0) {
            cap = std::min<int>((int)ct.slots, (int)(((uint64_t)seed_max_env * ct.slots + shd.cache_slots - 1) / shd.cache_slots));
        }
        int t_seeded = 0;
        for (const Cand& cd : cands) {
            if (t_seeded >= cap) break;
            int slot = -1;
            int old_key = -1;
            if (ct.used < ct.slots) {
                slot = (int)ct.used++;
                ++shd.cache_used;
            } else {
                size_t victim = 0;
                uint32_t vfreq = UINT32_MAX;
                uint64_t vtick = UINT64_MAX;
                for (size_t s_i = 0; s_i < ct.slots; ++s_i) {
                    const int32_t vkey = ct.slot_key[s_i];
                    const uint32_t vf = (vkey >= 0) ? shd.cache_freq[(size_t)vkey] : 0u;
                    const uint64_t vt = ct.slot_tick[s_i];
                    if (vf < vfreq || (vf == vfreq && vt < vtick)) {
                        vfreq = vf; vtick = vt; victim = s_i;
                    }
                }
                if (cd.freq <= vfreq) break;
                slot = (int)victim;
                old_key = ct.slot_key[victim];
                if (old_key >= 0) shd.cache_map_host[(size_t)old_key] = -1;
                ++shd.cache_evictions;
            }
            shd.cache_map_host[(size_t)cd.key] = slot;
            ct.slot_key[(size_t)slot] = cd.key;
            ct.slot_tick[(size_t)slot] = shd.cache_tick;
            shd.pending_promotes.push_back({cd.layer, cd.eid, slot, old_key});
            ++shd.cache_promotions;
            ++t_seeded;
            ++seeded;
        }
    }
    if (!shd.pending_promotes.empty()) {
        const double prevSubmit = vk.lastSubmitMs, prevWait = vk.lastWaitMs;
        auto t0 = std::chrono::steady_clock::now();
        vk.begin_commands();
        flush_expert_cache_promotes36(t, si);
        vk.end_commands();
        vk.submit_and_wait();
        vk.lastSubmitMs = prevSubmit;
        vk.lastWaitMs = prevWait;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[vram-cache] seeded %d/%zu slots from prefill in %.1f ms\n", seeded, shd.cache_slots, ms);
    }
}

static void update_expert_cache_decode36(Transformer36& t, size_t si) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    if (shd.cache_slots == 0 || shd.cache_map_host.empty() || !shd.s.route_log.mapped) return;
    static const uint32_t min_hits = []() {
        const char* e = getenv("QWEN36_CACHE_MIN_HITS");
        return (uint32_t)std::max(1, e ? atoi(e) : 2);
    }();
    static const int env_promote_max = []() {
        const char* e = getenv("QWEN36_CACHE_PROMOTE_MAX");
        return e ? std::max(0, atoi(e)) : -1;
    }();
    const uint8_t* base = static_cast<const uint8_t*>(shd.s.route_log.mapped);
    uint64_t tok_hits = 0, tok_total = 0;
    struct Cand { int layer; int eid; int key; uint32_t freq; int tier; };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
        const auto& w = t.weights.layer[(size_t)l];
        if (!w.dc.use_expert_cache) continue;
        if ((w.expert_file.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
        const int ti = w.cache_tier;
        auto& ct = shd.cache_tiers[ti];
        const int* ids = reinterpret_cast<const int*>(base + (size_t)(l - shd.layer_begin) * shd.route_log_stride);
        for (int k = 0; k < c.experts_used; ++k) {
            const int eid = ids[k];
            if (eid < 0 || eid >= c.experts) continue;
            const int key = l * c.experts + eid;
            ++shd.cache_tick;
            ++tok_total;
            const uint32_t f = ++shd.cache_freq[(size_t)key];
            const int32_t cur_slot = shd.cache_map_host[(size_t)key];
            if (cur_slot >= 0) {
                ct.slot_tick[(size_t)cur_slot] = shd.cache_tick;
                ++shd.cache_live_hits;
                ++tok_hits;
            } else {
                ++shd.cache_live_misses;
                const uint32_t req = (ct.used < ct.slots) ? 1u : min_hits;
                if (f >= req) cands.push_back({l, eid, key, f, ti});
            }
        }
    }
    shd.cache_live_last_hits = tok_hits;
    shd.cache_live_last_total = tok_total;
    ++shd.cache_live_tokens;
    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });
        const int cap = (env_promote_max >= 0)
            ? env_promote_max
            : ((shd.cache_used < shd.cache_slots) ? 64 : 6);
        int promoted = 0;
        for (const Cand& cd : cands) {
            if (promoted >= cap) break;
            if (shd.cache_map_host[(size_t)cd.key] >= 0) continue;
            auto& ct = shd.cache_tiers[cd.tier];
            int slot = -1;
            int old_key = -1;
            if (ct.used < ct.slots) {
                slot = (int)ct.used++;
                ++shd.cache_used;
            } else {
                size_t victim = 0;
                uint32_t vfreq = UINT32_MAX;
                uint64_t vtick = UINT64_MAX;
                for (size_t s_i = 0; s_i < ct.slots; ++s_i) {
                    const int32_t vkey = ct.slot_key[s_i];
                    const uint32_t vf = (vkey >= 0) ? shd.cache_freq[(size_t)vkey] : 0u;
                    const uint64_t vt = ct.slot_tick[s_i];
                    if (vf < vfreq || (vf == vfreq && vt < vtick)) {
                        vfreq = vf; vtick = vt; victim = s_i;
                    }
                }
                if (cd.freq <= vfreq) continue;
                slot = (int)victim;
                old_key = ct.slot_key[victim];
                if (old_key >= 0) shd.cache_map_host[(size_t)old_key] = -1;
                ++shd.cache_evictions;
            }
            shd.cache_map_host[(size_t)cd.key] = slot;
            ct.slot_key[(size_t)slot] = cd.key;
            ct.slot_tick[(size_t)slot] = shd.cache_tick;
            shd.pending_promotes.push_back({cd.layer, cd.eid, slot, old_key});
            ++shd.cache_promotions;
            ++promoted;
        }
    }
    if ((shd.cache_live_tokens & 127ull) == 0) {
        for (uint32_t& f : shd.cache_freq) if (f > 1) f = (f + 1u) >> 1;
    }
}

static void record_route_log_decode36(Transformer36& t, size_t si) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    if (!shd.s.route_log.mapped) return;
    if (shd.cache_slots > 0 && !shd.cache_map_host.empty()) {
        update_expert_cache_decode36(t, si);
        return;
    }
    if (shd.sim_slots == 0) {
        if (shd.cache_slots > 0 && shd.cache_slot_bytes > 0) {
            shd.sim_slots = shd.cache_slots;
            shd.sim_slot_bytes = shd.cache_slot_bytes;
            shd.sim_budget_mb = (size_t)(((uint64_t)shd.cache_slots * (uint64_t)shd.cache_slot_bytes) / (1024ull * 1024ull));
        } else {
            size_t mb = 1536;
            if (const char* e = getenv("QWEN36_EXPERT_CACHE_MB")) mb = (size_t)std::max(64, atoi(e));
            auto a4k = [](size_t x) { return (x + 4095u) & ~size_t(4095u); };
            const size_t sb = a4k(shd.expert_tensor_bytes[0]) + a4k(shd.expert_tensor_bytes[1]) + a4k(shd.expert_tensor_bytes[2]);
            if (sb == 0) return;
            shd.sim_budget_mb = mb;
            shd.sim_slot_bytes = sb;
            shd.sim_slots = std::max<size_t>(1, (mb * 1024ull * 1024ull) / sb);
        }
        shd.sim_slot_key.assign(shd.sim_slots, -1);
        shd.sim_slot_tick.assign(shd.sim_slots, 0);
        shd.sim_seen.assign((size_t)c.layers * (size_t)c.experts, 0);
    }
    const uint8_t* base = static_cast<const uint8_t*>(shd.s.route_log.mapped);
    uint64_t tok_hits = 0, tok_total = 0;
    for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
        const auto& w = t.weights.layer[(size_t)l];
        if (w.expert_converted || w.expert_source != 1) continue;
        const int* ids = reinterpret_cast<const int*>(base + (size_t)(l - shd.layer_begin) * shd.route_log_stride);
        for (int k = 0; k < c.experts_used; ++k) {
            const int eid = ids[k];
            if (eid < 0 || eid >= c.experts) continue;
            const int key = l * c.experts + eid;
            if (!shd.sim_seen[(size_t)key]) { shd.sim_seen[(size_t)key] = 1; ++shd.sim_seen_count; }
            ++shd.sim_tick;
            ++tok_total;
            auto it = shd.sim_key_to_slot.find(key);
            if (it != shd.sim_key_to_slot.end()) {
                shd.sim_slot_tick[(size_t)it->second] = shd.sim_tick;
                ++shd.sim_hits;
                ++tok_hits;
            } else {
                ++shd.sim_misses;
                size_t victim = 0;
                uint64_t best_tick = UINT64_MAX;
                for (size_t s_i = 0; s_i < shd.sim_slots; ++s_i) {
                    if (shd.sim_slot_key[s_i] < 0) { victim = s_i; break; }
                    if (shd.sim_slot_tick[s_i] < best_tick) { best_tick = shd.sim_slot_tick[s_i]; victim = s_i; }
                }
                if (shd.sim_slot_key[victim] >= 0) shd.sim_key_to_slot.erase(shd.sim_slot_key[victim]);
                shd.sim_slot_key[victim] = key;
                shd.sim_slot_tick[victim] = shd.sim_tick;
                shd.sim_key_to_slot[key] = (int)victim;
            }
        }
    }
    shd.sim_last_tok_hits = tok_hits;
    shd.sim_last_tok_total = tok_total;
    ++shd.sim_tokens;
}

struct PCMissPrune36 { int M; int top; int cmap_base; int min_keep; float thresh; };

static const char* glsl_miss_prune = R"(
#version 450
layout(local_size_x=16) in;
layout(set=0,binding=0) buffer IDS { int ids[]; };
layout(set=0,binding=1) buffer RW  { float rw[]; };
layout(set=0,binding=2) readonly buffer CMAP { int cmap[]; };
layout(push_constant) uniform PC { int M; int top; int cmap_base; int min_keep; float thresh; };
shared float sw[16];
void main(){
    int m = int(gl_WorkGroupID.x);
    int k = int(gl_LocalInvocationID.x);
    if(m >= M || k >= top) return;
    int idx = m * top + k;
    int eid = ids[idx];
    float w = rw[idx];
    if(k >= min_keep && eid >= 0 && cmap[cmap_base + eid] < 0 && w < thresh){
        ids[idx] = -1;
        w = 0.0;
    }
    sw[k] = w;
    barrier();
    float tot = 0.0;
    for(int j = 0; j < top; ++j) tot += sw[j];
    rw[idx] = (tot > 0.0) ? (w / tot) : 0.0;
}
)";

static float miss_prune_thresh36() {
    static const float v = []() {
        const char* e = getenv("QWEN36_MISS_PRUNE");
        return e ? std::max(0.0f, (float)atof(e)) : 0.0f;
    }();
    return v;
}

static int miss_prune_min_keep36() {
    static const int v = []() {
        const char* e = getenv("QWEN36_MISS_MIN_KEEP");
        return e ? std::max(1, std::min(8, atoi(e))) : 4;
    }();
    return v;
}

static float* forward_shard36(Transformer36& t, size_t si, int token, int pos, bool need_logits,
                              int sample_mode, float sample_temp, uint32_t sample_seed,
                              bool batch, int boundary_row) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    auto& s = shd.s;
    auto& sdc = shd.dc;
    const bool last = (si + 1) == t.shards.size();
    const bool q4 = c.is_qwen4;
    const char* traceEnv = getenv("QWEN36_TRACE_FIRST_TOKEN");
    const bool trace = pos == 0 && traceEnv && atoi(traceEnv) != 0;
    const bool hcProf = vk.profiling && !batch;

    auto checkpoint = [&](const std::string& label) {
        vk.end_commands();
        auto t0 = std::chrono::steady_clock::now();
        vk.submit_and_wait(label.c_str());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[First token] %s %.1f ms\n", label.c_str(), ms);
        vk.begin_commands();
    };

    const bool blkLo = blocked_mv_kernels_enabled36();
    const uint32_t hc_lo_grp_inj  = blkLo ? mat_groups_blk36(256 + c.hc_streams, 4) : (uint32_t)(256 + c.hc_streams);
    const uint32_t hc_lo_grp_head = blkLo ? mat_groups_blk36(256, 4) : 256u;
    const uint32_t exp_gu_grp     = mat_groups_blk36(c.experts_used * c.expert_ff, 2);
    const uint32_t exp_down_grp   = mat_groups_blk36(c.dim, 2);
    const uint32_t router_sel_grp = mat_groups36(c.experts + 1);
    const uint32_t sh_gu2_grp     = use_blocked_f16_mv36() ? mat_groups_blk36(2 * c.shared_ff, 2)
                                                           : mat_groups36(2 * c.shared_ff);

    const bool fresh_cb = !vk.recording;
    if (fresh_cb) vk.begin_commands();
    if (fresh_cb && !batch) flush_expert_cache_promotes36(t, si);
    vk.profile_begin_token();

    if (si == 0) {
        auto& tok = shd.token;
        const uint32_t egrp = (uint32_t)((c.dim * c.hc_streams + 255) / 256);
        if (tok.raw && sdc.p_embed != &p36_embed) {
            PCMatQ36 pq{c.dim, token, c.hc_streams, 0, tok.base_byte,
                        (int)ggml_block_size36(tok.type), (int)ggml_block_elems36(tok.type)};
            vk.dispatch_ds(*sdc.p_embed, sdc.ds_embed, &pq, sizeof(pq), egrp, 1, 1);
        } else {
            PC4 pe{token, c.dim, c.hc_streams, 0};
            vk.dispatch_ds(p36_embed, sdc.ds_embed, &pe, 12, egrp, 1, 1);
        }
        barrier36({&s.x_hc});
    } else {
        const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(c);
        vk.host_to_transfer_barrier({&shd.boundary_in});
        vk.copy_buffer_recorded(shd.boundary_in, s.x_hc, rowb, (VkDeviceSize)((size_t)boundary_row * rowb), 0);
        vk.transfer_to_compute_barrier({&s.x_hc});
    }
    if (shd.ple_layers > 0) {
        const VkDeviceSize pleb = (VkDeviceSize)c.ple_dim * 4;
        vk.host_to_transfer_barrier({&shd.ple_emb_host});
        vk.copy_buffer_recorded(shd.ple_emb_host, s.ple_emb, pleb, (VkDeviceSize)((size_t)boundary_row * pleb), 0);
        vk.transfer_to_compute_barrier({&s.ple_emb});
    }
    if (hcProf) vk.profile_mark(PS_EMBED);

    const uint32_t ple_kv2_grp = use_blocked_f16_mv36()
        ? mat_groups_blk36(c.dim * (c.hc_streams + 1), 2)
        : mat_groups36(c.dim * (c.hc_streams + 1));

    bool hc_norm_fused = false;
    for (int l = shd.layer_begin; l < shd.layer_end; l++) {
        auto& w = t.weights.layer[(size_t)l];
        auto& dc = w.dc;

        // 0. PLE / Engram injection before hc_attn (runs only on ple_layers, e.g. blk.1)
        if (w.has_ple) {
            if (dc.ds_ple_kv2 != VK_NULL_HANDLE) {
                PCMat2_36 pk{c.ple_dim, c.dim * c.hc_streams, c.dim, 0};
                vk.dispatch_ds(p36_mv2_16, dc.ds_ple_kv2, &pk, sizeof(pk), ple_kv2_grp, 1, 1);
            } else {
                mv16_ds36(w.ple_key, dc.p_ple_key, dc.ds_ple_key);
                mv16_ds36(w.ple_value, dc.p_ple_val, dc.ds_ple_val);
            }
            barrier36({&s.ple_key, &s.ple_val});
            PC4 pg{c.dim, 0, 0, 0};
            vk.dispatch_ds(p36_ple_gate_norm, dc.ds_ple_gate_norm, &pg, sizeof(pg), (uint32_t)c.hc_streams, 1, 1);
            barrier36({&s.x_hc, &s.ple_key});
            PC4 pc{w.ple_slot, c.dim * c.hc_streams, c.ple_conv_kernel, c.ple_ngram_size};
            vk.dispatch_ds(p36_ple_conv_add, dc.ds_ple_conv_add, &pc, sizeof(pc),
                           (uint32_t)((c.dim * c.hc_streams + 255) / 256), 1, 1);
            barrier36({&s.x_hc, &s.ple_conv_state});
        }

        // 1. Pre-attention norm / HC mix
        if (q4) {
            if (!hc_norm_fused) {
                PCHCNorm36 hn{c.dim, 0, 0, 0};
                vk.dispatch_ds(p36_hc_norm, dc.ds_hc_attn_norm, &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
                barrier36({&s.hc_xn});
            }
            hc_norm_fused = false;
            PCHCLo36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
            const uint32_t hc_lo8_rpw_a = 128u / (vk.forceSubgroup32 ? 32u : vk.subgroupProperties.subgroupSize);
            const uint32_t hc_lo_gx_a = w.hc_q8
                ? (uint32_t)((256 + c.hc_streams + (int)hc_lo8_rpw_a - 1) / (int)hc_lo8_rpw_a) : hc_lo_grp_inj;
            vk.dispatch_ds(*dc.p_hc_attn_lo, dc.ds_hc_attn_lo, &hl, sizeof(hl), hc_lo_gx_a, 1, 1);
            barrier36({&s.hc_lo});
            PCHCGateMixed36 hm{c.dim, 256, 1, c.hc_streams};
            vk.dispatch_ds(*dc.p_hc_attn_gm, dc.ds_hc_attn_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
            barrier36({&s.xb, &s.hc_inject});
        } else {
            PCRms36 nr{c.dim, 8, 0, 0, 0};
            vk.dispatch_ds(p36_rms, dc.ds_rms_attn, &nr, sizeof(nr), 1, 1, 1);
            barrier36({&s.xb});
        }
        if (hcProf) vk.profile_mark(PS_HC_ATTN);

        // 2. Token Mixer (GDN or FlashDecoding Full Attention)
        if (w.recurrent) {
            if (w.qkv_gate_full.b.handle) {
                mv16_ds36(w.qkv_gate_full, dc.p_qkv_gate, dc.ds_qkv_gate);
                mv32_ds36(w.beta_alpha_full, dc.ds_beta_alpha, 0, 12288);
            } else {
                mv16_ds36(w.qkv, dc.p_qkv, dc.ds_qkv);
                mv16_ds36(w.attn_gate, dc.p_attn_gate, dc.ds_attn_gate);
                mv32_ds36(w.beta, dc.ds_beta);
                mv32_ds36(w.alpha, dc.ds_alpha);
            }
            barrier36({&s.gdn_y});

            // conv and params touch disjoint ranges of gdn_y (0..8191 vs 12288..12351) -> run together!
            PC4 pc{w.recur_slot, 8192, 0, 0};
            vk.dispatch_ds(p36_gdn_conv_qknorm, dc.ds_conv, &pc, sizeof(pc), 64, 1, 1);
            PC4 pp{32, 0, 0, 0};
            vk.dispatch_ds(p36_params, dc.ds_params, &pp, sizeof(pp), 1, 1, 1);
            barrier36({&s.gdn_y, &s.conv_state});

            PC4 du{w.recur_slot, 32, 128, 16};
            vk.dispatch_ds(p36_delta, dc.ds_delta, &du, sizeof(du), 128, 1, 1);
            barrier36({&s.core, &s.delta_state});

            PC4 gn{32, 128, q4 ? 1 : 0, 0};
            vk.dispatch_ds(p36_gnorm, dc.ds_gnorm, &gn, sizeof(gn), 32, 1, 1);
            barrier36({&s.gdn_out});

            mv16_ds36(w.ssm_out, dc.p_ssm_out, dc.ds_ssm_out);
        } else {
            mv16_ds36(w.q, dc.p_q, dc.ds_q);
            mv16_ds36(w.k, dc.p_k, dc.ds_k);
            mv16_ds36(w.v, dc.p_v, dc.ds_v);
            barrier36({&s.qfull, &s.k, &s.v});

            PCPrep36 pp{pos, c.seq, w.attn_slot, c.heads, c.kv_heads, c.head_dim, c.rot_dim, c.rope_base};
            const uint32_t vgroups = (uint32_t)c.kv_heads;
            vk.dispatch_ds(p36_attn_prep, dc.ds_attn_prep, &pp, sizeof(pp),
                           (uint32_t)(c.heads + c.kv_heads) + vgroups, 1, 1);
            barrier36({&s.q, &s.key_cache, &s.value_cache});

            // Adaptive FlashDecoding split-KV: single pass when short, parallel splits when long.
            const int num_splits = (pos < 128)
                ? 1
                : std::min(FLASH_ATTN_MAX_SPLITS, std::max(2, (pos + 1) / 64));
            PCA36 ap{pos, c.seq, w.attn_slot, c.kv_heads, c.heads / c.kv_heads, c.head_dim, c.attn_scale, num_splits};
            vk.dispatch_ds(p36_attn_split, dc.ds_attn_split, &ap, sizeof(ap),
                           (uint32_t)c.heads, (uint32_t)num_splits, 1);
            if (num_splits > 1) {
                barrier36({&s.attn_partial});
                PCAttnReduce36 ar{c.head_dim, num_splits, 0, 0};
                vk.dispatch_ds(p36_attn_reduce, dc.ds_attn_reduce, &ar, sizeof(ar), (uint32_t)c.heads, 1, 1);
            }
            barrier36({&s.attn});

            mv16_ds36(w.o, dc.p_o, dc.ds_o);
        }
        barrier36({&s.tmp2048});
        if (hcProf) vk.profile_mark(PS_MIXER);
        if (trace) checkpoint("layer " + std::to_string(l + 1) + " mixer");

        // 3. Residual combine + FFN input mix / norm
        if (q4) {
            PCHCCombineNorm36 hcn{c.dim, 0, 0, 0};
            vk.dispatch_ds(p36_hc_combine_norm, dc.ds_hc_ffn_cn, &hcn, sizeof(hcn), (uint32_t)c.hc_streams, 1, 1);
            barrier36({&s.x_hc, &s.hc_xn});
            PCHCLo36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
            const uint32_t hc_lo8_rpw_f = 128u / (vk.forceSubgroup32 ? 32u : vk.subgroupProperties.subgroupSize);
            const uint32_t hc_lo_gx_f = w.hc_q8
                ? (uint32_t)((256 + c.hc_streams + (int)hc_lo8_rpw_f - 1) / (int)hc_lo8_rpw_f) : hc_lo_grp_inj;
            vk.dispatch_ds(*dc.p_hc_ffn_lo, dc.ds_hc_ffn_lo, &hl, sizeof(hl), hc_lo_gx_f, 1, 1);
            barrier36({&s.hc_lo});
            PCHCGateMixed36 hm{c.dim, 256, 1, c.hc_streams};
            vk.dispatch_ds(*dc.p_hc_ffn_gm, dc.ds_hc_ffn_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
            barrier36({&s.xb, &s.hc_inject});
        } else {
            PCRms36 an{c.dim, 8, 0, 0, 0};
            vk.dispatch_ds(p36_accum_norm, dc.ds_accum_norm, &an, 12, 1, 1, 1);
            barrier36({&s.x_hc, &s.tmp2048});
        }
        if (hcProf) vk.profile_mark(PS_HC_MID);

        // 4. Router + shared expert gate/up (independent -> one barrier)
        {
            PCMat2_36 rs{c.dim, c.experts, 1, 0};
            vk.dispatch_ds(p36_mv2_32, dc.ds_router_sel, &rs, sizeof(rs), router_sel_grp, 1, 1);
            if (dc.ds_sh_gu2 != VK_NULL_HANDLE) {
                PCMat2_36 sg{c.dim, c.shared_ff, c.shared_ff, 0};
                vk.dispatch_ds(p36_mv2_16, dc.ds_sh_gu2, &sg, sizeof(sg), sh_gu2_grp, 1, 1);
            } else {
                mv16_ds36(w.sh_gate, dc.p_sh_gate, dc.ds_sh_gate);
                mv16_ds36(w.sh_up,   dc.p_sh_up,   dc.ds_sh_up);
            }
        }
        barrier36({&s.router_logits, &s.shared_scalar, &s.shared_gate, &s.shared_up});

        PC4 tk{c.experts, c.experts_used, 0, 0};
        vk.dispatch_ds(p36_top8, dc.ds_top8, &tk, sizeof(tk), 1, 1, 1);
        PC4 sm{c.shared_ff, 0, 0, 0};
        vk.dispatch_ds(p36_silu, dc.ds_sh_silu, &sm, sizeof(sm), (uint32_t)((c.shared_ff + 255) / 256), 1, 1);
        barrier36({&s.route_ids, &s.route_weights, &s.route_ids_real, &s.route_weights_real, &s.shared_gate});
        if (w.dc.use_expert_cache && miss_prune_thresh36() > 0.0f) {
            PCMissPrune36 mp{1, c.experts_used, l * c.experts, miss_prune_min_keep36(), miss_prune_thresh36()};
            vk.dispatch(p36_miss_prune, {&s.route_ids, &s.route_weights, &s.expert_cache_map}, &mp, sizeof(mp), 1, 1, 1);
            barrier36({&s.route_ids, &s.route_weights});
        }
        if (hcProf) vk.profile_mark(PS_ROUTER);

        // 5. Routed experts + shared down
        int gate_base = w.exp_gate.base_byte, up_base = w.exp_up.base_byte, down_base = w.exp_down.base_byte;
        if (w.expert_source == 0) {
            stage_active_experts36(t, w, l, si, trace);
            gate_base = up_base = down_base = 0;
        } else if (w.expert_source == 1) {
            w.cache_host_hits++;
        }

        if (dc.use_expert_cache && cpu_miss_gate_ok36(shd, c)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                fprintf(stderr, "[cpu-miss-diag] l=%d mapped=%p gate_ty=%u up_ty=%u down_ty=%u\n",
                        l, w.expert_file.mapped, w.exp_gate.type, w.exp_up.type, w.exp_down.type);
            }
        }
        if (w.expert_converted) {
            // Fused F16 gate+up+SiLU -> single dispatch, writes activated output to s.expert_gate.
            PC4 eg{0, c.expert_ff, c.dim, c.experts_used};
            vk.dispatch_ds(p36_exp_gu_f16, dc.ds_exp_gu_f16, &eg, sizeof(eg), exp_gu_grp, 1, 1);
            barrier36({&s.expert_gate});
            PC4 ed{0, c.dim, c.expert_ff, c.experts_used};
            vk.dispatch_ds(p36_exp_down_f16, dc.ds_exp_down_f16, &ed, sizeof(ed), exp_down_grp, 1, 1);
        } else if (dc.use_expert_cache && cpu_miss_gate_ok36(shd, c) && w.expert_file.mapped &&
                   cpu_miss_type_supported36(w.exp_gate.type) &&
                   cpu_miss_type_supported36(w.exp_down.type) &&
                   w.exp_gate.type == w.exp_up.type) {
            const auto& ct = shd.cache_tiers[w.cache_tier];
            g_cpu_miss_scratch.ensure(c.dim);
            // 1. Copy ffn_in + route_ids + route_weights to host-cached scratch and submit GPU work so far
            vk.compute_to_transfer_barrier(s.xb);
            vk.compute_to_transfer_barrier(s.route_ids);
            vk.compute_to_transfer_barrier(s.route_weights);
            vk.copy_buffer_recorded(s.xb, g_cpu_miss_scratch.x_host, (VkDeviceSize)c.dim * sizeof(float), 0, 0);
            vk.copy_buffer_recorded(s.route_ids, g_cpu_miss_scratch.ids_host, (VkDeviceSize)c.experts_used * sizeof(int), 0, 0);
            vk.copy_buffer_recorded(s.route_weights, g_cpu_miss_scratch.w_host, (VkDeviceSize)c.experts_used * sizeof(float), 0, 0);
            const bool was_rec = vk.recording;
            if (was_rec) {
                vk.end_commands();
                ++vk.statSubmits;
                VkSubmitInfo siA{};
                siA.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                siA.commandBufferCount = 1;
                siA.pCommandBuffers = &vk.cmdBuf;
                VulkanCompute::check(vkQueueSubmit(vk.queue, 1, &siA, vk.fence), "vkQueueSubmit(cpu-miss-A)");
                VulkanCompute::check(vkWaitForFences(vk.device, 1, &vk.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(cpu-miss-A)");
                VulkanCompute::check(vkResetFences(vk.device, 1, &vk.fence), "vkResetFences(cpu-miss-A)");
                vk.begin_commands();
            }
            const int* r_ids = reinterpret_cast<const int*>(g_cpu_miss_scratch.ids_host.mapped);
            const float* r_w = reinterpret_cast<const float*>(g_cpu_miss_scratch.w_host.mapped);
            CpuMissPool36::Job job{};
            job.base = reinterpret_cast<const uint8_t*>(w.expert_file.mapped);
            job.off_down = w.expert_tensor_off[0];
            job.off_gate = w.expert_tensor_off[1];
            job.off_up   = w.expert_tensor_off[2];
            job.ty_gu    = w.exp_gate.type;
            job.ty_down  = w.exp_down.type;
            job.dim      = c.dim;
            job.expert_ff = c.expert_ff;
            job.x        = reinterpret_cast<const float*>(g_cpu_miss_scratch.x_host.mapped);
            job.out      = reinterpret_cast<float*>(g_cpu_miss_scratch.out_host.mapped);
            for (int k = 0; k < c.experts_used; ++k) {
                const int eid = r_ids[k];
                if (eid >= 0 && eid < c.experts && shd.cache_map_host[(size_t)(l * c.experts + eid)] < 0) {
                    job.miss_eids[job.n_miss] = eid;
                    job.miss_weights[job.n_miss] = r_w[k];
                    ++job.n_miss;
                }
            }
            // 2. Dispatch GPU VRAM-cached hits (negative slot_bytes skips misses)
            const int sb_arg = (job.n_miss > 0) ? -(int)ct.slot_bytes : (int)ct.slot_bytes;
            PCGuFusedC36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                            c.expert_ff, c.dim, c.experts_used,
                            l * c.experts, sb_arg,
                            (int)(ct.base_byte + ct.off[1]), (int)(ct.base_byte + ct.off[2])};
            vk.dispatch_ds(*dc.p_exp_gu_fused, dc.ds_exp_gu_fused, &gf, sizeof(gf), exp_gu_grp, 1, 1);
            barrier36({&s.expert_gate});
            PCDownC36 ed{down_base, c.dim, c.expert_ff, c.experts_used,
                         l * c.experts, sb_arg, (int)(ct.base_byte + ct.off[0]), 0};
            vk.dispatch_ds(*dc.p_exp_down, dc.ds_exp_down, &ed, sizeof(ed), exp_down_grp, 1, 1);
            if (job.n_miss > 0) {
                // Submit GPU hits asynchronously, run CPU AVX2 misses in parallel, then merge
                if (was_rec) {
                    vk.end_commands();
                    ++vk.statSubmits;
                    VkSubmitInfo siB{};
                    siB.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    siB.commandBufferCount = 1;
                    siB.pCommandBuffers = &vk.cmdBuf;
                    VulkanCompute::check(vkQueueSubmit(vk.queue, 1, &siB, vk.fence), "vkQueueSubmit(cpu-miss-B)");
                }
                g_cpu_miss_pool.execute(job);
                if (was_rec) {
                    VulkanCompute::check(vkWaitForFences(vk.device, 1, &vk.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(cpu-miss-B)");
                    VulkanCompute::check(vkResetFences(vk.device, 1, &vk.fence), "vkResetFences(cpu-miss-B)");
                    vk.begin_commands();
                }
                PC4 pa{c.dim, 0, 0, 0};
                vk.dispatch(p36_vec_add, {&s.routed, &g_cpu_miss_scratch.out_host}, &pa, sizeof(pa),
                            (uint32_t)((c.dim + 255) / 256), 1, 1);
            }
        } else if (dc.use_expert_cache) {
            const auto& ct = shd.cache_tiers[w.cache_tier];
            PCGuFusedC36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                            c.expert_ff, c.dim, c.experts_used,
                            l * c.experts, (int)ct.slot_bytes,
                            (int)(ct.base_byte + ct.off[1]), (int)(ct.base_byte + ct.off[2])};
            vk.dispatch_ds(*dc.p_exp_gu_fused, dc.ds_exp_gu_fused, &gf, sizeof(gf), exp_gu_grp, 1, 1);
            barrier36({&s.expert_gate});
            PCDownC36 ed{down_base, c.dim, c.expert_ff, c.experts_used,
                         l * c.experts, (int)ct.slot_bytes, (int)(ct.base_byte + ct.off[0]), 0};
            vk.dispatch_ds(*dc.p_exp_down, dc.ds_exp_down, &ed, sizeof(ed), exp_down_grp, 1, 1);
        } else {
            if (dc.gu_fused_index >= 0) {
                // Fused quant gate+up+SiLU -> writes activated output directly to s.expert_gate.
                PCGuFused36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                               c.expert_ff, c.dim, c.experts_used};
                vk.dispatch_ds(*dc.p_exp_gu_fused, dc.ds_exp_gu_fused, &gf, sizeof(gf), exp_gu_grp, 1, 1);
                barrier36({&s.expert_gate});
            } else {
                // Unfused (staged or mixed-quant): compute gate & up, then single SiLU pass (4096 elems).
                PC4 eg{gate_base, c.expert_ff, c.dim, c.experts_used};
                vk.dispatch_ds(*dc.p_exp_gate, dc.ds_exp_gate, &eg, sizeof(eg), exp_gu_grp, 1, 1);
                PC4 eu{up_base, c.expert_ff, c.dim, c.experts_used};
                vk.dispatch_ds(*dc.p_exp_up, dc.ds_exp_up, &eu, sizeof(eu), exp_gu_grp, 1, 1);
                barrier36({&s.expert_gate, &s.expert_up});
                PC4 es{c.experts_used * c.expert_ff, 0, 0, 0};
                vk.dispatch_ds(p36_silu, dc.ds_exp_silu, &es, sizeof(es),
                               (uint32_t)((c.experts_used * c.expert_ff + 255) / 256), 1, 1);
                barrier36({&s.expert_gate});
            }
            PC4 ed{down_base, c.dim, c.expert_ff, c.experts_used};
            vk.dispatch_ds(*dc.p_exp_down, dc.ds_exp_down, &ed, sizeof(ed), exp_down_grp, 1, 1);
        }
        mv16_ds36(w.sh_down, dc.p_sh_down, dc.ds_sh_down);
        barrier36({&s.routed, &s.shared_out});

        // 6. MoE finish + HC combine
        PCHCFinish36 hf{c.dim, q4 ? c.hc_streams : 1, q4 ? 0 : 1, 0};
        if (q4 && dc.ds_hc_finish_norm != VK_NULL_HANDLE) {
            vk.dispatch_ds(p36_hc_finish_norm, dc.ds_hc_finish_norm, &hf, sizeof(hf), (uint32_t)c.hc_streams, 1, 1);
            barrier36({&s.x_hc, &s.hc_xn});
            hc_norm_fused = true;
        } else {
            vk.dispatch_ds(p36_hc_finish, dc.ds_hc_finish, &hf, sizeof(hf), (uint32_t)((c.dim + 255) / 256), 1, 1);
            barrier36({&s.x_hc});
        }
        if (hcProf) vk.profile_mark(w.expert_source == 2 ? PS_EXPERTS : PS_EXPERTS_HOST);
        if (trace) checkpoint("layer " + std::to_string(l + 1) + " experts");
    }

    if (!last) {
        const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(c);
        vk.compute_to_transfer_barrier(s.x_hc);
        vk.copy_buffer_recorded(s.x_hc, shd.boundary_out, rowb, 0, (VkDeviceSize)((size_t)boundary_row * rowb));
        vk.transfer_to_host_barrier(shd.boundary_out);
        if (!batch) {
            vk.end_commands();
            vk.submit_and_wait();
            auto& next = *t.shards[si + 1];
            memcpy(static_cast<uint8_t*>(next.boundary_in.mapped) + (size_t)boundary_row * rowb,
                   static_cast<const uint8_t*>(shd.boundary_out.mapped) + (size_t)boundary_row * rowb,
                   (size_t)rowb);
        }
        return nullptr;
    }

    // Final head mixer / norm
    if (q4) {
        PCHCNorm36 hn{c.dim, 0, 0, 0};
        vk.dispatch_ds(p36_hc_norm, sdc.ds_head_norm, &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
        barrier36({&s.hc_xn});
        PCHCLo36 hl{256, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
        vk.dispatch_ds(*sdc.p_head_lo, sdc.ds_head_lo, &hl, sizeof(hl), hc_lo_grp_head, 1, 1);
        barrier36({&s.hc_lo});
        PCHCGateMixed36 hm{c.dim, 256, 0, c.hc_streams};
        vk.dispatch_ds(*sdc.p_head_gm, sdc.ds_head_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
        barrier36({&s.xb});
    } else {
        PCRms36 fn{c.dim, 8, 0, 0, 0};
        vk.dispatch_ds(p36_rms, sdc.ds_out_rms, &fn, sizeof(fn), 1, 1, 1);
        barrier36({&s.xb});
    }
    if (hcProf) vk.profile_mark(PS_HEAD);

    if (need_logits) {
        static const bool no_split_head = (getenv("QWEN36_NO_SPLIT_HEAD") && atoi(getenv("QWEN36_NO_SPLIT_HEAD")) != 0);
        const bool split_head = !no_split_head && !batch && sample_mode != 0 &&
                                t.shards.size() == 2 && si == 1 &&
                                t.shards[0]->head_split_v0 > 0;
        if (split_head) {
            const VkDeviceSize xb_bytes = (VkDeviceSize)c.dim * sizeof(float);
            vk.compute_to_transfer_barrier(s.xb);
            vk.copy_buffer_recorded(s.xb, s.head_xb_host, xb_bytes, 0, 0);
            vk.transfer_to_host_barrier(s.head_xb_host);
            vk.end_commands();
            vk.submit_and_wait(trace ? "split head xb" : nullptr);

            auto& shd0 = *t.shards[0];
            auto& s0   = shd0.s;
            auto& sdc0 = shd0.dc;
            const int v0 = shd0.head_split_v0;
            const int v1 = c.vocab - v0;
            memcpy(s0.head_xb_host.mapped, s.head_xb_host.mapped, (size_t)xb_bytes);

            // Shard 0 async: vocab [0, v0)
            switch_device36(0);
            vk.begin_commands();
            vk.host_to_transfer_barrier({&s0.head_xb_host});
            vk.copy_buffer_recorded(s0.head_xb_host, s0.xb, xb_bytes, 0, 0);
            vk.transfer_to_compute_barrier({&s0.xb});
            mv16_ds36(shd0.output, sdc0.p_output, sdc0.ds_output);
            barrier36({&s0.logits});
            {
                const int groups0 = (v0 + 255) / 256;
                PCGumbel36 gp0{v0, sample_mode == 2 ? sample_temp : 1.0f, sample_seed, sample_mode == 2 ? 1 : 0};
                vk.dispatch_ds(pipe_gumbel_partial, sdc0.ds_gumbel_partial, &gp0, sizeof(gp0), (uint32_t)groups0, 1, 1);
                barrier36({&s0.cand});
                PCGumbelFinal36 gf0{groups0, 0, 0, 0};
                vk.dispatch_ds(pipe_gumbel_final, sdc0.ds_gumbel_final, &gf0, sizeof(gf0), 1, 1, 1);
                vk.compute_to_host_barrier(s0.out_token);
            }
            vk.end_commands();
            vk.submit_async();

            // Shard 1 async: vocab [v0, c.vocab)
            switch_device36(1);
            vk.begin_commands();
            DeviceTensor36 out1 = shd.output;
            const size_t row_bytes = (size_t)(out1.k / (int)ggml_block_elems36(out1.type)) * (size_t)ggml_block_size36(out1.type);
            out1.n = v1;
            out1.base_byte = shd.output.base_byte + (int)((size_t)v0 * row_bytes);
            mv16_ds36(out1, sdc.p_output, sdc.ds_output);
            barrier36({&s.logits});
            if (hcProf) vk.profile_mark(PS_LOGITS);
            {
                const int groups1 = (v1 + 255) / 256;
                const int noisy1 = (v0 << 11) | (sample_mode == 2 ? 1 : 0);
                PCGumbel36 gp1{v1, sample_mode == 2 ? sample_temp : 1.0f, sample_seed, noisy1};
                vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp1, sizeof(gp1), (uint32_t)groups1, 1, 1);
                barrier36({&s.cand});
                PCGumbelFinal36 gf1{groups1, 0, 0, 0};
                vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf1, sizeof(gf1), 1, 1, 1);
                vk.compute_to_host_barrier(s.out_token);
                if (hcProf) vk.profile_mark(PS_SAMPLE);
            }
            vk.end_commands();
            vk.submit_async();

            switch_device36(0); vk.wait_async();
            switch_device36(1); vk.wait_async();

            const volatile int* r0 = static_cast<const volatile int*>(s0.out_token.mapped);
            volatile int* r1       = static_cast<volatile int*>(s.out_token.mapped);
            int idx0 = r0[0], bits0 = r0[1];
            int idx1 = r1[0], bits1 = r1[1];
            float val0, val1;
            memcpy(&val0, &bits0, 4);
            memcpy(&val1, &bits1, 4);
            if (val0 > val1) { r1[0] = idx0; r1[1] = bits0; }
            return nullptr;
        }
        mv16_ds36(shd.output, sdc.p_output, sdc.ds_output);
        barrier36({&s.logits});
        if (hcProf) vk.profile_mark(PS_LOGITS);
        if (sample_mode != 0) {
            static const int min_p_q = []() {
                const char* e = getenv("QWEN36_MIN_P");
                float v = e ? (float)atof(e) : 0.05f;
                if (v <= 0.0f) return 0;
                if (v >= 1.0f) return 1000;
                return (int)(v * 1000.0f + 0.5f);
            }();
            const int groups = (c.vocab + 255) / 256;
            PCGumbelFinal36 gf{groups, 0, 0, 0};
            if (sample_mode == 2 && min_p_q > 0) {
                PCGumbel36 gp_max{c.vocab, 1.0f, sample_seed, 0};
                vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp_max, sizeof(gp_max), (uint32_t)groups, 1, 1);
                barrier36({&s.cand});
                vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
                barrier36({&s.out_token});
            }
            const int noisy_flags = (sample_mode == 2) ? (1 | (min_p_q << 1)) : 0;
            PCGumbel36 gp{c.vocab, sample_mode == 2 ? sample_temp : 1.0f, sample_seed, noisy_flags};
            vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp, sizeof(gp), (uint32_t)groups, 1, 1);
            barrier36({&s.cand});
            vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
            vk.compute_to_host_barrier(s.out_token);
            if (hcProf) vk.profile_mark(PS_SAMPLE);
        }
    }
    if (batch) return nullptr;
    if (s.route_log.handle) vk.compute_to_host_barrier(s.route_log);
    vk.end_commands();
    vk.submit_and_wait(trace ? "first token final projection" : nullptr);
    record_route_log_decode36(t, si);
    return nullptr;
}

static float* forward36(Transformer36& t, int token, int pos, bool need_logits = true,
                        int sample_mode = 0, float sample_temp = 0.0f, uint32_t sample_seed = 0,
                        bool batch = false) {
    record_token_history36(t, pos, token);
    for (size_t si = 0; si < t.shards.size(); si++) {
        auto tp0 = std::chrono::steady_clock::now();
        if (t.shards[si]->ple_layers > 0)
            gather_ple_embedding36(t, pos, static_cast<float*>(t.shards[si]->ple_emb_host.mapped));
        auto tp1 = std::chrono::steady_clock::now();
        switch_device36(si);
        forward_shard36(t, si, token, pos, need_logits && (si + 1 == t.shards.size()),
                        sample_mode, sample_temp, sample_seed, batch, 0);
        auto tp2 = std::chrono::steady_clock::now();
        if (vk.profiling) {
            fprintf(stderr, "[decode pos=%d] ple=%.2fms shard_wall=%.2fms ioctl=%.2fms wait=%.2fms\n", pos,
                    std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                    std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                    vk.lastSubmitMs, vk.lastWaitMs);
        }
    }
    return nullptr;
}


// ----------------------------------------------------------------------------
// Batched Tiled GEMM Prefill (M <= PREFILL_BATCH_MAX = 32)

static bool batch_gemm_enabled36() {
    const char* e = getenv("QWEN36_BATCH_GEMM");
    return !(e && strcmp(e, "0") == 0);
}

// ----------------------------------------------------------------------------
// DEBUG-ONLY (gemmq_debug.patch): numerical checkers for the two batched
// dispatches that only exist with -q 1: the static quant GEMM (p36_gemmq_b) and
// the batched quant embedding (p36_embedq_b). Each flushes the command buffer,
// downloads the result and compares it against dequant_block36() on the CPU,
// printing one stderr line per checked dispatch.
// Inert unless QWEN36_GEMMQ_CHECK=1|2 / QWEN36_EMBEDQ_CHECK=1 is set.
// Returns -1 when disabled/skipped, otherwise the number of mismatching
// (row, token) pairs. Do not combine with QWEN36_PROFILE: the flush splits the
// command buffer, so the profile only covers part of a token.
// ----------------------------------------------------------------------------

static std::string bad_per_m_text36(const std::vector<int>& badM) {
    std::string s;
    for (size_t i = 0; i < badM.size(); ++i) { if (i) s += ","; s += std::to_string(badM[i]); }
    return s;
}

// GPU: o[m * o_stride + out_offset + row]   CPU: sum_c dequant(W[row], c) * x[m*k + c]
static int gemmq_check36(DeviceTensor36& w, VulkanBuffer& x, VulkanBuffer& o, const PCGemmQ36& pc,
                         double* maxRelOut = nullptr, std::vector<int>* badMOut = nullptr) {
    const char* env = getenv("QWEN36_GEMMQ_CHECK");
    if (!env || !atoi(env)) return -1;
    if (w.type == GGML_TYPE_IQ3_S) return -1;  // dequant_block36() has no IQ3_S path
    if (pc.accum != 0) return -1;              // result would include a previous o[] value
    const bool sampled = (atoi(env) == 2);
    const int M = pc.M, k = pc.k, n = pc.n;
    const size_t be = ggml_block_elems36(w.type), bs = ggml_block_size36(w.type);
    const int stride = (int)((size_t)(k / (int)be) * bs);
    // download_buffer() refuses to run while recording: flush first.
    const bool wasRecording = vk.recording;
    if (wasRecording) { vk.end_commands(); vk.submit_and_wait("gemmq_check"); }
    std::vector<uint8_t> hw((size_t)w.b.size);
    vk.download_buffer(w.b, hw.data(), w.b.size);
    const size_t xn = std::min<size_t>(x.size / 4, (size_t)M * (size_t)k);
    std::vector<float> hx(xn);
    vk.download_buffer(x, hx.data(), (VkDeviceSize)xn * 4);
    const size_t on = o.size / 4;
    std::vector<float> ho(on);
    vk.download_buffer(o, ho.data(), (VkDeviceSize)on * 4);
    if (wasRecording) vk.begin_commands();
    const int mchk = (int)std::min<size_t>((size_t)M, xn / (size_t)k);
    std::vector<int> rows;
    if (!sampled) { rows.resize((size_t)n); for (int r = 0; r < n; ++r) rows[(size_t)r] = r; }
    else for (int r : {0, 1, n / 5, n / 3, n / 2, 2 * n / 3, 4 * n / 5, n - 2, n - 1})
        if (r >= 0 && r < n) rows.push_back(r);
    double maxAbs = 0.0, maxRel = 0.0;
    int bad = 0; std::vector<int> badM((size_t)std::max(M, 1), 0);
    std::vector<float> y(be);
    for (int r : rows) {
        // ref = sum(y*x); l1 = sum|y*x| is the natural error scale, so heavily
        // cancelled sums do not produce false alarms.
        std::vector<double> ref((size_t)mchk, 0.0), l1((size_t)mchk, 0.0);
        const uint8_t* rp = hw.data() + pc.base_byte + (size_t)r * (size_t)stride;
        for (int c0 = 0; c0 < k; c0 += (int)be) {
            dequant_block36(w.type, rp + (size_t)(c0 / (int)be) * bs, y.data());
            for (int m = 0; m < mchk; ++m) {
                const float* xp = hx.data() + (size_t)m * (size_t)k + (size_t)c0;
                double s = 0.0, a = 0.0;
                for (size_t j = 0; j < be; ++j) {
                    const double p = (double)y[j] * (double)xp[j];
                    s += p; a += std::fabs(p);
                }
                ref[(size_t)m] += s; l1[(size_t)m] += a;
            }
        }
        for (int m = 0; m < mchk; ++m) {
            const size_t idx = (size_t)m * (size_t)pc.o_stride + (size_t)pc.out_offset + (size_t)r;
            if (idx >= on) continue;
            const double ad = std::fabs((double)ho[idx] - ref[(size_t)m]);
            const double rd = ad / std::max(l1[(size_t)m], 1e-6);
            maxAbs = std::max(maxAbs, ad); maxRel = std::max(maxRel, rd);
            if (rd > 0.05 && ad > 1e-3) {
                ++bad; ++badM[(size_t)m];
                if (bad <= 6) fprintf(stderr, "[gemmq]   row=%d m=%d gpu=%.6g ref=%.6g\n",
                                      r, m, (double)ho[idx], ref[(size_t)m]);
            }
        }
    }
    if (maxRelOut) *maxRelOut = maxRel;
    if (badMOut) *badMOut = badM;
    fprintf(stderr, "[gemmq] %s k=%d n=%d M=%d base=%d off=%d ostride=%d rows=%zu "
                    "max_abs=%.3e max_rel=%.3e bad=%d bad_per_m=[%s]\n",
            ggml_type_name36(w.type), k, n, mchk, pc.base_byte, pc.out_offset, pc.o_stride,
            rows.size(), maxAbs, maxRel, bad, bad_per_m_text36(badM).c_str());
    return bad;
}

// GPU: o[(m*streams + s)*k + c]   CPU: dequant(W[toks[m]], c)
static int embedq_check36(DeviceTensor36& tok, VulkanBuffer& o, VulkanBuffer& tokens_host,
                          int k, int M, int streams,
                          double* maxRelOut = nullptr, std::vector<int>* badMOut = nullptr) {
    const char* env = getenv("QWEN36_EMBEDQ_CHECK");
    if (!env || !atoi(env)) return -1;
    if (tok.type == GGML_TYPE_IQ3_S) return -1;
    const size_t be = ggml_block_elems36(tok.type), bs = ggml_block_size36(tok.type);
    const int stride = (int)((size_t)(k / (int)be) * bs);
    const bool wasRecording = vk.recording;
    if (wasRecording) { vk.end_commands(); vk.submit_and_wait("embedq_check"); }
    std::vector<int> toks((size_t)M);
    memcpy(toks.data(), tokens_host.mapped, (size_t)M * sizeof(int));
    const size_t on = std::min<size_t>(o.size / 4, (size_t)M * (size_t)streams * (size_t)k);
    std::vector<float> ho(on);
    vk.download_buffer(o, ho.data(), (VkDeviceSize)on * 4);
    double maxAbs = 0.0, maxRel = 0.0;
    int bad = 0; std::vector<int> badM((size_t)std::max(M, 1), 0);
    std::vector<uint8_t> hr((size_t)stride);   // one embedding row at a time (not the whole table)
    std::vector<float> y(be);
    for (int m = 0; m < M; ++m) {
        const int row = toks[(size_t)m];
        vk.download_buffer(tok.b, hr.data(), (VkDeviceSize)stride,
                           (VkDeviceSize)((size_t)tok.base_byte + (size_t)row * (size_t)stride));
        for (int c0 = 0; c0 < k; c0 += (int)be) {
            dequant_block36(tok.type, hr.data() + (size_t)(c0 / (int)be) * bs, y.data());
            for (int s = 0; s < streams; ++s) {
                const size_t base = ((size_t)m * (size_t)streams + (size_t)s) * (size_t)k + (size_t)c0;
                if (base + be > on) continue;
                for (size_t j = 0; j < be; ++j) {
                    const double ad = std::fabs((double)ho[base + j] - (double)y[j]);
                    const double rd = ad / std::max(1e-6, std::fabs((double)y[j]));
                    maxAbs = std::max(maxAbs, ad); maxRel = std::max(maxRel, rd);
                    if (rd > 0.05 && ad > 1e-3) {
                        ++bad; ++badM[(size_t)m];
                        if (bad <= 6) fprintf(stderr, "[embedq]   m=%d s=%d c=%zu gpu=%.6g ref=%.6g\n",
                                               m, s, (size_t)c0 + j, (double)ho[base + j], (double)y[j]);
                    }
                }
            }
        }
    }
    if (wasRecording) vk.begin_commands();
    if (maxRelOut) *maxRelOut = maxRel;
    if (badMOut) *badMOut = badM;
    fprintf(stderr, "[embedq] %s k=%d M=%d streams=%d base=%d max_abs=%.3e max_rel=%.3e bad=%d bad_per_m=[%s]\n",
            ggml_type_name36(tok.type), k, M, streams, tok.base_byte,
            maxAbs, maxRel, bad, bad_per_m_text36(badM).c_str());
    return bad;
}

static inline uint32_t mat_groups_default_sg36(int n) {
    const uint32_t rows_per_wg = 256u / vk.subgroupProperties.subgroupSize;
    return ((uint32_t)n + rows_per_wg - 1u) / rows_per_wg;
}

static inline void gemm16_b36(DeviceTensor36& w, VulkanBuffer& x, VulkanBuffer& o,
                              int M, int accum = 0, int out_offset = 0, int o_stride = 0) {
    if (o_stride <= 0) o_stride = w.n;
    const uint32_t gy = (uint32_t)((M + 7) / 8);
    if (w.raw) {
        if (auto* pipe = quant_gemm_pipeline_b36(w.type)) {
            PCGemmQ36 pc{w.k, w.n, M, accum, out_offset, o_stride, w.base_byte};
            vk.dispatch(*pipe, {&o, &x, &w.b}, &pc, sizeof(pc), mat_groups_default_sg36(w.n), gy, 1);
            gemmq_check36(w, x, o, pc);  // DEBUG (gemmq_debug.patch)
            return;
        }
    }
    PCGemm36 pc{w.k, w.n, M, accum, out_offset, o_stride};
    vk.dispatch(p36_gemm16_b, {&o, &x, &w.b}, &pc, sizeof(pc), mat_groups36(w.n), gy, 1);
}

static inline void gemm32_b36(DeviceTensor36& w, VulkanBuffer& x, VulkanBuffer& o,
                              int M, int accum = 0, int out_offset = 0, int o_stride = 0) {
    if (o_stride <= 0) o_stride = w.n;
    const uint32_t gy = (uint32_t)((M + 7) / 8);
    PCGemm36 pc{w.k, w.n, M, accum, out_offset, o_stride};
    vk.dispatch(p36_gemm32_b, {&o, &x, &w.b}, &pc, sizeof(pc), mat_groups36(w.n), gy, 1);
}

static void forward_shard_batched36(Transformer36& t, size_t si, const int* tokens,
                                    int M, int pos0, bool tail_logits,
                                    int sample_mode, float sample_temp, uint32_t sample_seed,
                                    bool async_submit = false,
                                    bool verify_all = false, const uint32_t* verify_seeds = nullptr) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    auto& s = shd.s;
    auto& bs = s.b;
    auto& sdc = shd.dc;
    const bool last = (si + 1) == t.shards.size();
    const bool q4 = c.is_qwen4;
    const uint32_t gy8 = (uint32_t)((M + 7) / 8);
    const uint32_t max_tiles = (uint32_t)(M * c.experts_used);
    const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(c);

    vk.begin_commands();
    if (verify_all) flush_expert_cache_promotes36(t, si);

    // 1. Token embedding or boundary handoff from previous shard
    if (si == 0) {
        memcpy(bs.tokens_host.mapped, tokens, (size_t)M * sizeof(int));
        vk.host_to_compute_barrier(bs.tokens_host);
        auto& tok = shd.token;
        if (tok.raw) {
            if (auto* pipe = quant_embed_pipeline_b36(tok.type)) {
                PC4 pq{c.dim, M, c.hc_streams, tok.base_byte};
                vk.dispatch(*pipe, {&bs.x_hc, &tok.b, &bs.tokens_host}, &pq, sizeof(pq), 1, (uint32_t)M, 1);
                embedq_check36(tok, bs.x_hc, bs.tokens_host, c.dim, M, c.hc_streams);  // DEBUG (gemmq_debug.patch)
            } else {
                PC4 pe{M, c.dim, c.hc_streams, 0};
                vk.dispatch(p36_embed_b, {&bs.x_hc, &tok.b, &bs.tokens_host}, &pe, sizeof(pe),
                            (uint32_t)((c.dim * c.hc_streams + 255) / 256), (uint32_t)M, 1);
            }
        } else {
            PC4 pe{M, c.dim, c.hc_streams, 0};
            vk.dispatch(p36_embed_b, {&bs.x_hc, &tok.b, &bs.tokens_host}, &pe, sizeof(pe),
                        (uint32_t)((c.dim * c.hc_streams + 255) / 256), (uint32_t)M, 1);
        }
        barrier36({&bs.x_hc});
    } else {
        vk.host_to_transfer_barrier({&shd.boundary_in});
        vk.copy_buffer_recorded(shd.boundary_in, bs.x_hc, (VkDeviceSize)M * rowb, 0, 0);
        vk.transfer_to_compute_barrier({&bs.x_hc});
    }

    if (shd.ple_layers > 0) {
        const VkDeviceSize ple_bytes = (VkDeviceSize)M * (VkDeviceSize)c.ple_dim * 4;
        vk.host_to_transfer_barrier({&shd.ple_emb_host});
        vk.copy_buffer_recorded(shd.ple_emb_host, bs.ple_emb, ple_bytes, 0, 0);
        vk.transfer_to_compute_barrier({&bs.ple_emb});
    }

    for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
        auto& w = t.weights.layer[(size_t)l];

        // 0. Batched PLE / Engram injection
        if (w.has_ple) {
            if (!w.ple_key.raw && !w.ple_value.raw) {
                PCGemm2_36 pk{c.ple_dim, c.dim * c.hc_streams, c.dim, M, 0};
                vk.dispatch(p36_gemm2_16_b, {&bs.ple_key, &bs.ple_val, &bs.ple_emb, &w.ple_key.b, &w.ple_value.b},
                            &pk, sizeof(pk), mat_groups36(c.dim * (c.hc_streams + 1)), gy8, 1);
            } else {
                gemm16_b36(w.ple_key, bs.ple_emb, bs.ple_key, M, 0, 0, c.dim * c.hc_streams);
                gemm16_b36(w.ple_value, bs.ple_emb, bs.ple_val, M, 0, 0, c.dim);
            }
            barrier36({&bs.ple_key, &bs.ple_val});
            PC4 pg{c.dim, c.hc_streams, M, 0};
            vk.dispatch(p36_ple_gate_norm_b,
                        {&bs.x_hc, &bs.ple_key, &bs.ple_val, &w.ple_norm_key, &w.ple_norm_query, &w.ple_norm_conv},
                        &pg, sizeof(pg), (uint32_t)c.hc_streams, (uint32_t)M, 1);
            barrier36({&bs.x_hc, &bs.ple_key});
            const int save_m0_ple = (verify_all && M == 2 && t.mtp.enabled && s.snap_ple_conv_state.handle) ? 1 : 0;
            VulkanBuffer* snap_ple = s.snap_ple_conv_state.handle ? &s.snap_ple_conv_state : &s.ple_conv_state;
            PCPleConvB36 pc{w.ple_slot, c.dim * c.hc_streams, c.ple_conv_kernel, c.ple_ngram_size, M, save_m0_ple};
            vk.dispatch(p36_ple_conv_add_b, {&bs.x_hc, &bs.ple_key, &s.ple_conv_state, &w.ple_conv1d, snap_ple},
                        &pc, sizeof(pc), (uint32_t)((c.dim * c.hc_streams + 255) / 256), 1, 1);
            barrier36({&bs.x_hc, &s.ple_conv_state});
        }

        // 1. Pre-attention norm / HC mix
        if (q4) {
            PC4 hn{c.dim, c.hc_streams, M, 0};
            vk.dispatch(p36_hc_norm_b, {&bs.x_hc, &w.hc_attn_norm, &bs.hc_xn},
                        &hn, sizeof(hn), (uint32_t)c.hc_streams, (uint32_t)M, 1);
            barrier36({&bs.hc_xn});
            PCHCLoB36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams), M};
            vk.dispatch(w.hc_q8 ? p36_hc_lo8_b : (w.hc_w16 ? p36_hc_lo16_b : p36_hc_lo_b), {&bs.hc_xn, &w.hc_attn_down_inject, &bs.hc_lo},
                        &hl, sizeof(hl), mat_groups36(256 + c.hc_streams), gy8, 1);
            barrier36({&bs.hc_lo});
            PCHCGmB36 hm{c.dim, 256, 1, c.hc_streams, M};
            vk.dispatch(w.hc_q8 ? p36_hc_gm8_b : (w.hc_w16 ? p36_hc_gm16_b : p36_hc_gm_b),
                        {&bs.hc_xn, &w.hc_attn_up, &bs.hc_lo, &bs.xb, &bs.hc_inject},
                        &hm, sizeof(hm), (uint32_t)c.dim, gy8, 1);
            barrier36({&bs.xb, &bs.hc_inject});
        } else {
            PCRmsB36 nr{c.dim, M, c.dim, c.dim};
            vk.dispatch(p36_rms_b, {&bs.xb, &bs.x_hc, &w.attn_norm}, &nr, sizeof(nr), (uint32_t)M, 1, 1);
            barrier36({&bs.xb});
        }

        // 2. Token Mixer (Batched GDN or Batched Causal Attention)
        if (w.recurrent) {
            if (w.qkv_gate_full.b.handle) {
                gemm16_b36(w.qkv_gate_full, bs.xb, bs.gdn_y, M, 0, 0, 12352);
                gemm32_b36(w.beta_alpha_full, bs.xb, bs.gdn_y, M, 0, 12288, 12352);
            } else {
                gemm16_b36(w.qkv, bs.xb, bs.gdn_y, M, 0, 0, 12352);
                gemm16_b36(w.attn_gate, bs.xb, bs.gdn_y, M, 0, 8192, 12352);
                gemm32_b36(w.beta, bs.xb, bs.gdn_y, M, 0, 12288, 12352);
                gemm32_b36(w.alpha, bs.xb, bs.gdn_y, M, 0, 12320, 12352);
            }
            barrier36({&bs.gdn_y});

            const int save_m0 = (verify_all && M == 2 && t.mtp.enabled && s.snap_conv_state.handle) ? 1 : 0;
            VulkanBuffer* snap_conv = s.snap_conv_state.handle ? &s.snap_conv_state : &s.conv_state;
            VulkanBuffer* snap_delta = s.snap_delta_state.handle ? &s.snap_delta_state : &s.delta_state;
            PCGdnConvB36 pc{w.recur_slot, 8192, M, 12352, save_m0};
            vk.dispatch(p36_gdn_conv_b, {&bs.gdn_y, &s.conv_state, &w.conv, snap_conv}, &pc, sizeof(pc), (8192 + 255) / 256, 1, 1);
            PC4 pp{32, M, 12352, 12288};
            vk.dispatch(p36_gdn_params_b, {&bs.gdn_y, &w.a, &w.dt}, &pp, sizeof(pp), (uint32_t)M, 1, 1);
            barrier36({&bs.gdn_y, &s.conv_state});

            PC4 qn{16, 128, 2048, 12352};
            vk.dispatch(p36_gdn_qknorm_b, {&bs.gdn_y}, &qn, sizeof(qn), 16, (uint32_t)M, 1);
            barrier36({&bs.gdn_y});

            PCGdnUpdB36 du{w.recur_slot, 32, 128, 16, M, save_m0};
            vk.dispatch(p36_gdn_delta_b, {&bs.core, &bs.gdn_y, &s.delta_state, snap_delta}, &du, sizeof(du), 128, 1, 1);
            barrier36({&bs.core, &s.delta_state});

            PCGdnNormB36 gn{32, 128, q4 ? 1 : 0, 12352, 8192};
            vk.dispatch(p36_gdn_gnorm_b, {&bs.gdn_out, &bs.core, &bs.gdn_y, &w.ssm_norm},
                        &gn, sizeof(gn), 32, (uint32_t)M, 1);
            barrier36({&bs.gdn_out});

            gemm16_b36(w.ssm_out, bs.gdn_out, bs.tmp2048, M);
        } else {
            gemm16_b36(w.q, bs.xb, bs.qfull, M);
            gemm16_b36(w.k, bs.xb, bs.k, M);
            gemm16_b36(w.v, bs.xb, bs.v, M);
            barrier36({&bs.qfull, &bs.k, &bs.v});

            PCPrep36 pp{pos0, c.seq, w.attn_slot, c.heads, c.kv_heads, c.head_dim, c.rot_dim, c.rope_base};
            const uint32_t vgroups = (uint32_t)c.kv_heads;
            vk.dispatch(p36_attn_prep_b,
                        {&bs.q, &bs.qfull, &w.q_norm, &bs.k, &w.k_norm, &s.key_cache, &bs.v, &s.value_cache},
                        &pp, sizeof(pp), (uint32_t)(c.heads + c.kv_heads) + vgroups, (uint32_t)M, 1);
            barrier36({&bs.q, &s.key_cache, &s.value_cache});

            PCAttnCausB36 ac{pos0, c.seq, w.attn_slot, c.kv_heads, c.heads / c.kv_heads, c.head_dim, c.attn_scale};
            vk.dispatch(p36_attn_causal_b, {&bs.attn, &bs.q, &bs.qfull, &s.key_cache, &s.value_cache},
                        &ac, sizeof(ac), (uint32_t)c.heads, (uint32_t)M, 1);
            barrier36({&bs.attn});

            gemm16_b36(w.o, bs.attn, bs.tmp2048, M);
        }
        barrier36({&bs.tmp2048});

        // 3. Residual combine + FFN mix / norm
        if (q4) {
            PC4 hcn{c.dim, c.hc_streams, M, 0};
            vk.dispatch(p36_hc_combine_norm_b, {&bs.x_hc, &w.hc_ffn_norm, &bs.hc_xn, &bs.tmp2048, &bs.hc_inject},
                        &hcn, sizeof(hcn), (uint32_t)c.hc_streams, (uint32_t)M, 1);
            barrier36({&bs.x_hc, &bs.hc_xn});
            PCHCLoB36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams), M};
            vk.dispatch(w.hc_q8 ? p36_hc_lo8_b : (w.hc_w16 ? p36_hc_lo16_b : p36_hc_lo_b), {&bs.hc_xn, &w.hc_ffn_down_inject, &bs.hc_lo},
                        &hl, sizeof(hl), mat_groups36(256 + c.hc_streams), gy8, 1);
            barrier36({&bs.hc_lo});
            PCHCGmB36 hm{c.dim, 256, 1, c.hc_streams, M};
            vk.dispatch(w.hc_q8 ? p36_hc_gm8_b : (w.hc_w16 ? p36_hc_gm16_b : p36_hc_gm_b),
                        {&bs.hc_xn, &w.hc_ffn_up, &bs.hc_lo, &bs.xb, &bs.hc_inject},
                        &hm, sizeof(hm), (uint32_t)c.dim, gy8, 1);
            barrier36({&bs.xb, &bs.hc_inject});
        } else {
            PC4 an{c.dim, M, 0, 0};
            vk.dispatch(p36_accum_norm_b, {&bs.x_hc, &bs.tmp2048, &w.post_norm}, &an, sizeof(an), (uint32_t)M, 1, 1);
            barrier36({&bs.x_hc, &bs.tmp2048});
        }

        VulkanBuffer* ffn_in = q4 ? &bs.xb : &bs.tmp2048;

        // 4. Batched Router + Shared Expert Gate/Up
        {
            PCGemm2_36 rs{c.dim, c.experts, 1, M, 0};
            vk.dispatch(p36_gemm2_32_b, {&bs.router_logits, &bs.shared_scalar, ffn_in, &w.router.b, &w.sh_select.b},
                        &rs, sizeof(rs), mat_groups36(c.experts + 1), gy8, 1);
            if (!w.sh_gate.raw && !w.sh_up.raw) {
                PCGemm2_36 sg{c.dim, c.shared_ff, c.shared_ff, M, 0};
                vk.dispatch(p36_gemm2_16_b, {&bs.shared_gate, &bs.shared_up, ffn_in, &w.sh_gate.b, &w.sh_up.b},
                            &sg, sizeof(sg), mat_groups36(2 * c.shared_ff), gy8, 1);
            } else {
                gemm16_b36(w.sh_gate, *ffn_in, bs.shared_gate, M);
                gemm16_b36(w.sh_up,   *ffn_in, bs.shared_up,   M);
            }
        }
        barrier36({&bs.router_logits, &bs.shared_scalar, &bs.shared_gate, &bs.shared_up});

        PC4 tk{c.experts, c.experts_used, M, 0};
        vk.dispatch(p36_top8_b, {&bs.router_logits, &bs.route_ids, &bs.route_weights}, &tk, sizeof(tk), (uint32_t)M, 1, 1);
        PC4 sm{M * c.shared_ff, 0, 0, 0};
        vk.dispatch(p36_silu, {&bs.shared_gate, &bs.shared_up}, &sm, sizeof(sm),
                    (uint32_t)((M * c.shared_ff + 255) / 256), 1, 1);
        barrier36({&bs.route_ids, &bs.route_weights, &bs.shared_gate});
        if (verify_all && w.dc.use_expert_cache && miss_prune_thresh36() > 0.0f) {
            PCMissPrune36 mp{M, c.experts_used, l * c.experts, miss_prune_min_keep36(), miss_prune_thresh36()};
            vk.dispatch(p36_miss_prune, {&bs.route_ids, &bs.route_weights, &s.expert_cache_map}, &mp, sizeof(mp), (uint32_t)M, 1, 1);
            barrier36({&bs.route_ids, &bs.route_weights});
        }
        if (w.dc.use_expert_cache && s.prefill_route_log.handle) {
            vk.compute_to_transfer_barrier(bs.route_ids);
            vk.copy_buffer_recorded(bs.route_ids, s.prefill_route_log,
                                    (VkDeviceSize)((size_t)M * (size_t)c.experts_used * sizeof(int)),
                                    0, (VkDeviceSize)((size_t)(l - shd.layer_begin) * shd.prefill_log_stride));
        }

        // Bucketize M*8 router assignments by expert ID on GPU
        PCMoeGrp36 mg{M, c.experts_used, c.experts, 0};
        vk.dispatch(p36_moe_group_b, {&bs.route_ids, &bs.moe_tiles, &bs.moe_items}, &mg, sizeof(mg), 1, 1, 1);
        barrier36({&bs.moe_tiles, &bs.moe_items});

        // 5. Grouped Routed Experts + Batched Shared Down
        if (w.expert_converted) {
            PC4 eg{0, c.expert_ff, c.dim, c.experts_used};
            vk.dispatch(p36_exp_gu_f16_b,
                        {&bs.expert_gate, ffn_in, &w.exp_gate.b, &w.exp_up.b, &bs.moe_tiles, &bs.moe_items},
                        &eg, sizeof(eg), mat_groups36(c.expert_ff), max_tiles, 1);
            barrier36({&bs.expert_gate});
            PC4 ed{0, c.dim, c.expert_ff, c.experts_used};
            vk.dispatch(p36_exp_down_f16_b,
                        {&bs.routed_slots, &bs.expert_gate, &w.exp_down.b, &bs.moe_tiles, &bs.moe_items, &bs.route_weights},
                        &ed, sizeof(ed), mat_groups36(c.dim), max_tiles, 1);
        } else if (w.dc.use_expert_cache) {
            const auto& ct = shd.cache_tiers[w.cache_tier];
            const int gu_fused = expert_type_index36(w.exp_gate.type);
            const int di = expert_type_index36(w.exp_down.type);
            PCGuFusedC36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                            c.expert_ff, c.dim, c.experts_used,
                            l * c.experts, (int)ct.slot_bytes,
                            (int)(ct.base_byte + ct.off[1]), (int)(ct.base_byte + ct.off[2])};
            VulkanBuffer* bank_pool = &shd.cache_tiers[w.cache_tier].pool;
            vk.dispatch(p36_exp_gu_fused_bc[gu_fused],
                        {&bs.expert_gate, ffn_in, &w.expert_file, &bs.moe_tiles, &bs.moe_items,
                         bank_pool, &s.expert_cache_map},
                        &gf, sizeof(gf), mat_groups36(c.expert_ff), max_tiles, 1);
            barrier36({&bs.expert_gate});
            PCDownC36 ed{w.exp_down.base_byte, c.dim, c.expert_ff, c.experts_used,
                         l * c.experts, (int)ct.slot_bytes, (int)(ct.base_byte + ct.off[0]), 0};
            vk.dispatch(p36_exp_down_bc[di],
                        {&bs.routed_slots, &bs.expert_gate, &w.exp_down.b, &bs.moe_tiles, &bs.moe_items, &bs.route_weights,
                         bank_pool, &s.expert_cache_map},
                        &ed, sizeof(ed), mat_groups36(c.dim), max_tiles, 1);
        } else {
            const int gu_fused = (w.exp_gate.type == w.exp_up.type) ? expert_type_index36(w.exp_gate.type) : -1;
            if (gu_fused >= 0) {
                PCExpGuB36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                              c.expert_ff, c.dim, c.experts_used};
                vk.dispatch(p36_exp_gu_fused_b[gu_fused],
                            {&bs.expert_gate, ffn_in, &w.expert_file, &bs.moe_tiles, &bs.moe_items},
                            &gf, sizeof(gf), mat_groups36(c.expert_ff), max_tiles, 1);
                barrier36({&bs.expert_gate});
            } else {
                const int gi = expert_type_index36(w.exp_gate.type);
                const int ui = expert_type_index36(w.exp_up.type);
                PCExpDnB36 eg{w.exp_gate.base_byte, c.expert_ff, c.dim, c.experts_used};
                vk.dispatch(p36_exp_gu_b[gi],
                            {&bs.expert_gate, ffn_in, &w.exp_gate.b, &bs.moe_tiles, &bs.moe_items},
                            &eg, sizeof(eg), mat_groups36(c.expert_ff), max_tiles, 1);
                PCExpDnB36 eu{w.exp_up.base_byte, c.expert_ff, c.dim, c.experts_used};
                vk.dispatch(p36_exp_gu_b[ui],
                            {&bs.expert_up, ffn_in, &w.exp_up.b, &bs.moe_tiles, &bs.moe_items},
                            &eu, sizeof(eu), mat_groups36(c.expert_ff), max_tiles, 1);
                barrier36({&bs.expert_gate, &bs.expert_up});
                PC4 es{M * c.experts_used * c.expert_ff, 0, 0, 0};
                vk.dispatch(p36_silu, {&bs.expert_gate, &bs.expert_up}, &es, sizeof(es),
                            (uint32_t)((M * c.experts_used * c.expert_ff + 255) / 256), 1, 1);
                barrier36({&bs.expert_gate});
            }
            const int di = expert_type_index36(w.exp_down.type);
            PCExpDnB36 ed{w.exp_down.base_byte, c.dim, c.expert_ff, c.experts_used};
            vk.dispatch(p36_exp_down_b[di],
                        {&bs.routed_slots, &bs.expert_gate, &w.exp_down.b, &bs.moe_tiles, &bs.moe_items, &bs.route_weights},
                        &ed, sizeof(ed), mat_groups36(c.dim), max_tiles, 1);
        }
        gemm16_b36(w.sh_down, bs.shared_gate, bs.shared_out, M);
        barrier36({&bs.routed_slots, &bs.shared_out});

        // 6. Reduce 8 expert slots + shared gate + HC scatter-add
        PCHCFinishB36 hf{c.dim, q4 ? c.hc_streams : 1, q4 ? 0 : 1, M, c.experts_used};
        vk.dispatch(p36_hc_finish_b, {&bs.x_hc, &bs.routed_slots, &bs.shared_out, &bs.shared_scalar, &bs.hc_inject},
                    &hf, sizeof(hf), (uint32_t)((c.dim + 255) / 256), (uint32_t)M, 1);
        barrier36({&bs.x_hc});
    }

    if (!last) {
        vk.compute_to_transfer_barrier(bs.x_hc);
        vk.copy_buffer_recorded(bs.x_hc, shd.boundary_out, (VkDeviceSize)M * rowb, 0, 0);
        vk.transfer_to_host_barrier(shd.boundary_out);
        vk.end_commands();
        if (async_submit) vk.submit_async();
        else vk.submit_and_wait();
        return;
    }

    // Final shard: compute head + LM head + sampling for all M positions (verify_all) or tail only.
    if (verify_all && t.mtp.enabled && M <= 5) {
        // Batched head collapse + single-pass M-token lm_head
        PC4 hn{c.dim, c.hc_streams, M, 0};
        vk.dispatch(p36_hc_norm_b, {&bs.x_hc, &shd.hc_head_norm, &bs.hc_xn},
                    &hn, sizeof(hn), (uint32_t)c.hc_streams, (uint32_t)M, 1);
        barrier36({&bs.hc_xn});
        PCHCLoB36 hl{256, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams), M};
        vk.dispatch(shd.hc_head_w16 ? p36_hc_lo16_b : p36_hc_lo_b,
                    {&bs.hc_xn, &shd.hc_head_down, &bs.hc_lo},
                    &hl, sizeof(hl), mat_groups36(256), gy8, 1);
        barrier36({&bs.hc_lo});
        PCHCGmB36 hm{c.dim, 256, 0, c.hc_streams, M};
        vk.dispatch(shd.hc_head_w16 ? p36_hc_gm16_b : p36_hc_gm_b,
                    {&bs.hc_xn, &shd.hc_head_up, &bs.hc_lo, &bs.xb, &bs.hc_inject},
                    &hm, sizeof(hm), (uint32_t)c.dim, gy8, 1);
        barrier36({&bs.xb});
        gemm16_b36(shd.output, bs.xb, t.mtp.verify_logits, M, 0, 0, c.vocab);
        barrier36({&t.mtp.verify_logits});
        const int groups = (c.vocab + 255) / 256;
        PCGumbelFinal36 gf{groups, 0, 0, 0};
        for (int mi = 0; mi < M; ++mi) {
            VulkanBuffer lg_view = vk.descriptor_view(
                t.mtp.verify_logits, (VkDeviceSize)((size_t)mi * (size_t)c.vocab * sizeof(float)),
                (VkDeviceSize)((size_t)c.vocab * sizeof(float)));
            const uint32_t sd = verify_seeds ? verify_seeds[mi] : sample_seed;
            PCGumbel36 gp{c.vocab, 1.0f, sd, 0};
            vk.dispatch(pipe_gumbel_partial, {&lg_view, &s.cand, &s.out_token}, &gp, sizeof(gp), (uint32_t)groups, 1, 1);
            barrier36({&s.cand});
            vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
            vk.compute_to_transfer_barrier(s.out_token);
            vk.copy_buffer_recorded(s.out_token, t.mtp.verify_tokens_host, 4, 0, (VkDeviceSize)(mi * 4));
        }
        vk.transfer_to_host_barrier(t.mtp.verify_tokens_host);
    } else if (tail_logits) {
        vk.compute_to_transfer_barrier(bs.x_hc);
        vk.copy_buffer_recorded(bs.x_hc, s.x_hc, rowb, (VkDeviceSize)(M - 1) * rowb, 0);
        vk.transfer_to_compute_barrier({&s.x_hc});

        const bool blkLo = blocked_mv_kernels_enabled36();
        const uint32_t hc_lo_grp_head = blkLo ? mat_groups_blk36(256, 4) : 256u;
        if (q4) {
            PCHCNorm36 hn{c.dim, 0, 0, 0};
            vk.dispatch_ds(p36_hc_norm, sdc.ds_head_norm, &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
            barrier36({&s.hc_xn});
            PCHCLo36 hl{256, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
            vk.dispatch_ds(*sdc.p_head_lo, sdc.ds_head_lo, &hl, sizeof(hl), hc_lo_grp_head, 1, 1);
            barrier36({&s.hc_lo});
            PCHCGateMixed36 hm{c.dim, 256, 0, c.hc_streams};
            vk.dispatch_ds(*sdc.p_head_gm, sdc.ds_head_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
            barrier36({&s.xb});
        } else {
            PCRms36 fn{c.dim, 8, 0, 0, 0};
            vk.dispatch_ds(p36_rms, sdc.ds_out_rms, &fn, sizeof(fn), 1, 1, 1);
            barrier36({&s.xb});
        }
        mv16_ds36(shd.output, sdc.p_output, sdc.ds_output);
        barrier36({&s.logits});
        if (sample_mode != 0) {
            static const int min_p_q = []() {
                const char* e = getenv("QWEN36_MIN_P");
                float v = e ? (float)atof(e) : 0.05f;
                if (v <= 0.0f) return 0;
                if (v >= 1.0f) return 1000;
                return (int)(v * 1000.0f + 0.5f);
            }();
            const int groups = (c.vocab + 255) / 256;
            PCGumbelFinal36 gf{groups, 0, 0, 0};
            if (sample_mode == 2 && min_p_q > 0) {
                PCGumbel36 gp_max{c.vocab, 1.0f, sample_seed, 0};
                vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp_max, sizeof(gp_max), (uint32_t)groups, 1, 1);
                barrier36({&s.cand});
                vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
                barrier36({&s.out_token});
            }
            const int noisy_flags = (sample_mode == 2) ? (1 | (min_p_q << 1)) : 0;
            PCGumbel36 gp{c.vocab, sample_mode == 2 ? sample_temp : 1.0f, sample_seed, noisy_flags};
            vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp, sizeof(gp), (uint32_t)groups, 1, 1);
            barrier36({&s.cand});
            vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
            vk.compute_to_host_barrier(s.out_token);
        }
    }
    if (s.prefill_route_log.handle) vk.transfer_to_host_barrier(s.prefill_route_log);
    vk.end_commands();
    if (async_submit) vk.submit_async();
    else {
        vk.submit_and_wait();
        if (!verify_all && s.prefill_route_log.handle) seed_expert_cache_prefill36(t, si, M, tail_logits);
    }
}

static double g_mtp_prefill_ms = 0.0;

static int mtp_eh_order36() {
    static const int v = []() {
        const char* e = getenv("QWEN36_MTP_EH_ORDER");
        return e ? atoi(e) : 0;
    }();
    return v;
}

static int mtp_head_mode36() {
    static const int v = []() {
        const char* e = getenv("QWEN36_MTP_HEAD");
        return e ? atoi(e) : 0;
    }();
    return v;
}

static int mtp_fusion_mode36() {
    static const int v = []() {
        const char* e = getenv("QWEN36_MTP_FUSION");
        return e ? atoi(e) : 0;
    }();
    return v;
}

static void mtp_debug_buf36(const char* tag, VulkanBuffer& buf, int n, int streams = 1) {
    vk.end_commands();
    vk.submit_and_wait();
    std::vector<float> h((size_t)n);
    vk.download_buffer(buf, h.data(), (VkDeviceSize)((size_t)n * sizeof(float)));
    int bad = 0;
    float mn = 1e30f, mx = -1e30f;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        float v = h[(size_t)i];
        if (!(v == v) || v > 1e30f || v < -1e30f) { ++bad; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        ss += (double)v * (double)v;
    }
    fprintf(stderr, "[mtp-dbg] %-18s n=%d min=%8.4f max=%8.4f rms=%8.4f bad=%d",
            tag, n, mn, mx, std::sqrt(ss / std::max(1, n - bad)), bad);
    if (streams > 1 && n % streams == 0) {
        int d = n / streams;
        fprintf(stderr, " s_rms=[");
        for (int s = 0; s < streams; ++s) {
            double sss = 0.0;
            for (int i = 0; i < d; ++i) { double v = h[(size_t)(s * d + i)]; sss += v * v; }
            fprintf(stderr, "%s%.3f", s ? "," : "", std::sqrt(sss / d));
        }
        fprintf(stderr, "]");
    }
    fprintf(stderr, "\n");
    vk.begin_commands();
}

// Records one blk.40 MTP step into the active command buffer.
// Assumes the conditioning 4-stream hidden state h is already in t.mtp.x_hc_save.
static void mtp_probe_logits36(Transformer36& t, const char* tag, bool use_mtp_head) {
    auto& c   = t.config;
    auto& m   = t.mtp;
    auto& shd = *t.shards[(size_t)m.shard];
    auto& s   = shd.s;
    auto& sdc = shd.dc;
    const bool blkLo = blocked_mv_kernels_enabled36();
    const uint32_t hc_lo_grp_head = blkLo ? mat_groups_blk36(256, 4) : 256u;
    PCHCNorm36 hn{c.dim, 0, 0, 0};
    vk.dispatch_ds(p36_hc_norm, use_mtp_head ? m.ds_head_norm : sdc.ds_head_norm,
                   &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
    barrier36({&s.hc_xn});
    PCHCLo36 hl{256, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
    vk.dispatch_ds(use_mtp_head ? *m.p_head_lo : *sdc.p_head_lo,
                   use_mtp_head ? m.ds_head_lo : sdc.ds_head_lo,
                   &hl, sizeof(hl), hc_lo_grp_head, 1, 1);
    barrier36({&s.hc_lo});
    PCHCGateMixed36 hm{c.dim, 256, 0, c.hc_streams};
    vk.dispatch_ds(use_mtp_head ? *m.p_head_gm : *sdc.p_head_gm,
                   use_mtp_head ? m.ds_head_gm : sdc.ds_head_gm,
                   &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
    barrier36({&s.xb});
    mv16_ds36(shd.output, sdc.p_output, sdc.ds_output);
    barrier36({&s.logits});
    vk.end_commands();
    vk.submit_and_wait();
    std::vector<float> lg((size_t)c.vocab);
    vk.download_buffer(s.logits, lg.data(), (VkDeviceSize)((size_t)c.vocab * sizeof(float)));
    std::vector<int> idx((size_t)c.vocab);
    for (int i = 0; i < c.vocab; ++i) idx[(size_t)i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int a, int b) { return lg[(size_t)a] > lg[(size_t)b]; });
    fprintf(stderr, "[mtp-probe] %-18s (%s):", tag, use_mtp_head ? "mtp " : "main");
    for (int k = 0; k < 3; ++k) {
        char* ts = decode_token_id(idx[(size_t)k]);
        fprintf(stderr, " %d(%s)=%.2f", idx[(size_t)k], ts, lg[(size_t)idx[(size_t)k]]);
        free(ts);
    }
    fprintf(stderr, "\n");
    vk.begin_commands();
}

static void record_mtp_step36(Transformer36& t, int next_token, int mtp_pos, bool need_logits, bool dbg = false) {
    auto& c   = t.config;
    auto& m   = t.mtp;
    auto& shd = *t.shards[(size_t)m.shard];
    auto& s   = shd.s;
    auto& sdc = shd.dc;
    auto& w   = m.layer;
    auto& dc  = w.dc;

    const bool blkLo = blocked_mv_kernels_enabled36();
    const uint32_t hc_lo_grp_inj  = blkLo ? mat_groups_blk36(256 + c.hc_streams, 4) : (uint32_t)(256 + c.hc_streams);
    const uint32_t hc_lo_grp_head = blkLo ? mat_groups_blk36(256, 4) : 256u;
    const uint32_t hc_lo8_rpw     = 128u / (vk.forceSubgroup32 ? 32u : vk.subgroupProperties.subgroupSize);
    const uint32_t hc_lo_gx       = w.hc_q8
        ? (uint32_t)((256 + c.hc_streams + (int)hc_lo8_rpw - 1) / (int)hc_lo8_rpw) : hc_lo_grp_inj;
    const uint32_t exp_gu_grp     = mat_groups_blk36(c.experts_used * c.expert_ff, 2);
    const uint32_t exp_down_grp   = mat_groups_blk36(c.dim, 2);
    const uint32_t router_sel_grp = mat_groups36(c.experts + 1);
    const uint32_t sh_gu2_grp     = use_blocked_f16_mv36() ? mat_groups_blk36(2 * c.shared_ff, 2)
                                                           : mat_groups36(2 * c.shared_ff);

    // 1. Embed next_token into m.emb_tmp [dim]
    {
        auto& tok = shd.token;
        const uint32_t egrp = (uint32_t)((c.dim + 255) / 256);
        if (tok.raw && sdc.p_embed != &p36_embed) {
            PCMatQ36 pq{c.dim, next_token, 1, 0, tok.base_byte,
                        (int)ggml_block_size36(tok.type), (int)ggml_block_elems36(tok.type)};
            vk.dispatch_ds(*sdc.p_embed, m.ds_embed, &pq, sizeof(pq), egrp, 1, 1);
        } else {
            PC4 pe{next_token, c.dim, 1, 0};
            vk.dispatch_ds(p36_embed, m.ds_embed, &pe, 12, egrp, 1, 1);
        }
        barrier36({&m.emb_tmp});
    }

    if (dbg) {
        mtp_debug_buf36("emb_tmp", m.emb_tmp, c.dim);
        mtp_debug_buf36("x_hc_save", m.x_hc_save, c.dim * c.hc_streams, c.hc_streams);
        const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(c);
        vk.copy_buffer_recorded(m.x_hc_save, s.x_hc, rowb, 0, 0);
        vk.transfer_to_compute_barrier({&s.x_hc});
        mtp_probe_logits36(t, "x_hc_save", false);
        mtp_probe_logits36(t, "x_hc_save", true);
    }
    // 2. enorm(emb) + hnorm(x_hc_save) -> m.eh_cat -> eh_proj -> s.x_hc [hc, dim]
    {
        const int fusion = mtp_fusion_mode36();
        const bool collapsed = (fusion == 1 || fusion == 2 || fusion == 4);
        PC4 pc_cat{c.dim, c.hc_streams, mtp_eh_order36(), fusion};
        vk.dispatch_ds(p36_mtp_eh_cat, m.ds_eh_cat, &pc_cat, sizeof(pc_cat), collapsed ? 1u : (uint32_t)c.hc_streams, 1, 1);
        barrier36({&m.eh_cat});
        if (dbg) mtp_debug_buf36("eh_cat[s0]", m.eh_cat, 2 * c.dim, 2);
        const int bypass_eh = (getenv("QWEN36_MTP_BYPASS_EH") && atoi(getenv("QWEN36_MTP_BYPASS_EH")) != 0);
        const int resid_eh  = (getenv("QWEN36_MTP_EH_RESID") && atoi(getenv("QWEN36_MTP_EH_RESID")) != 0);
        if (bypass_eh || resid_eh) {
            vk.copy_buffer_recorded(m.x_hc_save, s.x_hc, (VkDeviceSize)boundary_row_bytes36(c), 0, 0);
            vk.transfer_to_compute_barrier({&s.x_hc});
        }
        if (!bypass_eh) {
            for (int st = 0; st < c.hc_streams; ++st)
                mv16_ds36(m.eh_proj, m.p_eh_proj, m.ds_eh_proj_s[collapsed ? 0 : st], resid_eh ? 1 : 0, st * c.dim);
        }
        barrier36({&s.x_hc});
        if (dbg) {
            mtp_debug_buf36("after_eh_proj", s.x_hc, c.dim * c.hc_streams, c.hc_streams);
            mtp_probe_logits36(t, "after_eh_proj", false);
            mtp_probe_logits36(t, "after_eh_proj", true);
        }
    }

    // 3. Pre-attention HC mix
    {
        PCHCNorm36 hn{c.dim, 0, 0, 0};
        vk.dispatch_ds(p36_hc_norm, dc.ds_hc_attn_norm, &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
        barrier36({&s.hc_xn});
        PCHCLo36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
        vk.dispatch_ds(*dc.p_hc_attn_lo, dc.ds_hc_attn_lo, &hl, sizeof(hl), hc_lo_gx, 1, 1);
        barrier36({&s.hc_lo});
        PCHCGateMixed36 hm{c.dim, 256, 1, c.hc_streams};
        vk.dispatch_ds(*dc.p_hc_attn_gm, dc.ds_hc_attn_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
        barrier36({&s.xb, &s.hc_inject});
    }

    // 4. Full attention on MTP KV cache (slot 0, position = mtp_pos)
    {
        mv16_ds36(w.q, dc.p_q, dc.ds_q);
        mv16_ds36(w.k, dc.p_k, dc.ds_k);
        mv16_ds36(w.v, dc.p_v, dc.ds_v);
        barrier36({&s.qfull, &s.k, &s.v});

        PCPrep36 pp{mtp_pos, c.seq, 0, c.heads, c.kv_heads, c.head_dim, c.rot_dim, c.rope_base};
        vk.dispatch_ds(p36_attn_prep, dc.ds_attn_prep, &pp, sizeof(pp),
                       (uint32_t)(c.heads + 2 * c.kv_heads), 1, 1);
        barrier36({&s.q, &m.key_cache, &m.value_cache});

        const int num_splits = (mtp_pos < 128)
            ? 1
            : std::min(FLASH_ATTN_MAX_SPLITS, std::max(2, (mtp_pos + 1) / 64));
        PCA36 ap{mtp_pos, c.seq, 0, c.kv_heads, c.heads / c.kv_heads, c.head_dim, c.attn_scale, num_splits};
        vk.dispatch_ds(p36_attn_split, dc.ds_attn_split, &ap, sizeof(ap),
                       (uint32_t)c.heads, (uint32_t)num_splits, 1);
        if (num_splits > 1) {
            barrier36({&s.attn_partial});
            PCAttnReduce36 ar{c.head_dim, num_splits, 0, 0};
            vk.dispatch_ds(p36_attn_reduce, dc.ds_attn_reduce, &ar, sizeof(ar), (uint32_t)c.heads, 1, 1);
        }
        barrier36({&s.attn});
        mv16_ds36(w.o, dc.p_o, dc.ds_o);
        barrier36({&s.tmp2048});
        if (dbg) {
            mtp_debug_buf36("hc_attn_xb", s.xb, c.dim);
            mtp_debug_buf36("attn_out", s.tmp2048, c.dim);
        }
    }

    // 5. Mid HC combine + FFN mix
    {
        PCHCCombineNorm36 hcn{c.dim, 0, 0, 0};
        vk.dispatch_ds(p36_hc_combine_norm, dc.ds_hc_ffn_cn, &hcn, sizeof(hcn), (uint32_t)c.hc_streams, 1, 1);
        barrier36({&s.x_hc, &s.hc_xn});
        if (dbg) {
            const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(c);
            vk.compute_to_transfer_barrier(s.hc_xn);
            vk.copy_buffer_recorded(s.hc_xn, m.eh_cat, rowb, 0, 0);
            vk.transfer_to_compute_barrier({&m.eh_cat});
            mtp_probe_logits36(t, "after_blk40_attn", false);
            mtp_probe_logits36(t, "after_blk40_attn", true);
            vk.copy_buffer_recorded(m.eh_cat, s.hc_xn, rowb, 0, 0);
            vk.transfer_to_compute_barrier({&s.hc_xn});
        }
        PCHCLo36 hl{256 + c.hc_streams, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
        vk.dispatch_ds(*dc.p_hc_ffn_lo, dc.ds_hc_ffn_lo, &hl, sizeof(hl), hc_lo_gx, 1, 1);
        barrier36({&s.hc_lo});
        PCHCGateMixed36 hm{c.dim, 256, 1, c.hc_streams};
        vk.dispatch_ds(*dc.p_hc_ffn_gm, dc.ds_hc_ffn_gm, &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
        barrier36({&s.xb, &s.hc_inject});
    }

    // 6. Router + shared expert + routed experts
    {
        PCMat2_36 rs{c.dim, c.experts, 1, 0};
        vk.dispatch_ds(p36_mv2_32, dc.ds_router_sel, &rs, sizeof(rs), router_sel_grp, 1, 1);
        if (dc.ds_sh_gu2 != VK_NULL_HANDLE) {
            PCMat2_36 sg{c.dim, c.shared_ff, c.shared_ff, 0};
            vk.dispatch_ds(p36_mv2_16, dc.ds_sh_gu2, &sg, sizeof(sg), sh_gu2_grp, 1, 1);
        } else {
            mv16_ds36(w.sh_gate, dc.p_sh_gate, dc.ds_sh_gate);
            mv16_ds36(w.sh_up,   dc.p_sh_up,   dc.ds_sh_up);
        }
        barrier36({&s.router_logits, &s.shared_scalar, &s.shared_gate, &s.shared_up});

        PC4 tk{c.experts, c.experts_used, 0, 0};
        vk.dispatch_ds(p36_top8, dc.ds_top8, &tk, sizeof(tk), 1, 1, 1);
        PC4 sm{c.shared_ff, 0, 0, 0};
        vk.dispatch_ds(p36_silu, dc.ds_sh_silu, &sm, sizeof(sm), (uint32_t)((c.shared_ff + 255) / 256), 1, 1);
        barrier36({&s.route_ids, &s.route_weights, &s.shared_gate});

        if (dc.gu_fused_index >= 0) {
            PCGuFused36 gf{(int)w.expert_tensor_off[1], (int)w.expert_tensor_off[2],
                           c.expert_ff, c.dim, c.experts_used};
            vk.dispatch_ds(*dc.p_exp_gu_fused, dc.ds_exp_gu_fused, &gf, sizeof(gf), exp_gu_grp, 1, 1);
            barrier36({&s.expert_gate});
        } else {
            PC4 eg{w.exp_gate.base_byte, c.expert_ff, c.dim, c.experts_used};
            vk.dispatch_ds(*dc.p_exp_gate, dc.ds_exp_gate, &eg, sizeof(eg), exp_gu_grp, 1, 1);
            PC4 eu{w.exp_up.base_byte, c.expert_ff, c.dim, c.experts_used};
            vk.dispatch_ds(*dc.p_exp_up, dc.ds_exp_up, &eu, sizeof(eu), exp_gu_grp, 1, 1);
            barrier36({&s.expert_gate, &s.expert_up});
            PC4 es{c.experts_used * c.expert_ff, 0, 0, 0};
            vk.dispatch_ds(p36_silu, dc.ds_exp_silu, &es, sizeof(es),
                           (uint32_t)((c.experts_used * c.expert_ff + 255) / 256), 1, 1);
            barrier36({&s.expert_gate});
        }
        PC4 ed{w.exp_down.base_byte, c.dim, c.expert_ff, c.experts_used};
        vk.dispatch_ds(*dc.p_exp_down, dc.ds_exp_down, &ed, sizeof(ed), exp_down_grp, 1, 1);
        mv16_ds36(w.sh_down, dc.p_sh_down, dc.ds_sh_down);
        barrier36({&s.routed, &s.shared_out});

        PCHCFinish36 hf{c.dim, c.hc_streams, 0, 0};
        vk.dispatch_ds(p36_hc_finish, dc.ds_hc_finish, &hf, sizeof(hf), (uint32_t)((c.dim + 255) / 256), 1, 1);
        barrier36({&s.x_hc});
        if (dbg) {
            mtp_debug_buf36("moe_routed", s.routed, c.dim);
            mtp_debug_buf36("moe_shared", s.shared_out, c.dim);
            mtp_debug_buf36("after_blk40", s.x_hc, c.dim * c.hc_streams, c.hc_streams);
        }
    }

    // 7. MTP head collapse + shared lm_head + greedy argmax
    if (need_logits) {
        const bool use_main_head = (mtp_head_mode36() != 0);
        PCHCNorm36 hn{c.dim, 0, 0, 0};
        vk.dispatch_ds(p36_hc_norm, use_main_head ? sdc.ds_head_norm : m.ds_head_norm,
                       &hn, sizeof(hn), (uint32_t)c.hc_streams, 1, 1);
        barrier36({&s.hc_xn});
        PCHCLo36 hl{256, c.dim * c.hc_streams, 256, 1.0f / float(c.hc_streams)};
        vk.dispatch_ds(use_main_head ? *sdc.p_head_lo : *m.p_head_lo,
                       use_main_head ? sdc.ds_head_lo : m.ds_head_lo,
                       &hl, sizeof(hl), hc_lo_grp_head, 1, 1);
        barrier36({&s.hc_lo});
        PCHCGateMixed36 hm{c.dim, 256, 0, c.hc_streams};
        vk.dispatch_ds(use_main_head ? *sdc.p_head_gm : *m.p_head_gm,
                       use_main_head ? sdc.ds_head_gm : m.ds_head_gm,
                       &hm, sizeof(hm), (uint32_t)c.dim, 1, 1);
        barrier36({&s.xb});

        if (dbg) mtp_debug_buf36("head_xb", s.xb, c.dim);
        mv16_ds36(shd.output, sdc.p_output, sdc.ds_output);
        barrier36({&s.logits});
        if (dbg) {
            mtp_debug_buf36("logits", s.logits, c.vocab);
            vk.end_commands();
            vk.submit_and_wait();
            std::vector<float> lg((size_t)c.vocab);
            vk.download_buffer(s.logits, lg.data(), (VkDeviceSize)((size_t)c.vocab * sizeof(float)));
            std::vector<int> idx((size_t)c.vocab);
            for (int i = 0; i < c.vocab; ++i) idx[(size_t)i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[(size_t)a] > lg[(size_t)b]; });
            fprintf(stderr, "[mtp-dbg] top5:");
            for (int k = 0; k < 5; ++k) {
                char* ts = decode_token_id(idx[(size_t)k]);
                fprintf(stderr, " %d(%s)=%.3f", idx[(size_t)k], ts, lg[(size_t)idx[(size_t)k]]);
                free(ts);
            }
            fprintf(stderr, "\n");
            vk.begin_commands();
        }
        const int groups = (c.vocab + 255) / 256;
        PCGumbel36 gp{c.vocab, 1.0f, 0u, 0};
        vk.dispatch_ds(pipe_gumbel_partial, sdc.ds_gumbel_partial, &gp, sizeof(gp), (uint32_t)groups, 1, 1);
        barrier36({&s.cand});
        PCGumbelFinal36 gf{groups, 0, 0, 0};
        vk.dispatch_ds(pipe_gumbel_final, sdc.ds_gumbel_final, &gf, sizeof(gf), 1, 1, 1);
        vk.compute_to_host_barrier(s.out_token);
    }
    m.kv_len = mtp_pos + 1;
}

static int forward_mtp_step36(Transformer36& t, int next_token, int mtp_pos,
                              bool read_from_saved_h, bool need_logits, double* ms_out = nullptr) {
    auto& m   = t.mtp;
    auto& shd = *t.shards[(size_t)m.shard];
    auto& s   = shd.s;
    switch_device36((size_t)m.shard);
    const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(t.config);
    auto t0 = std::chrono::steady_clock::now();
    vk.begin_commands();
    if (!read_from_saved_h) {
        vk.copy_buffer_recorded(s.x_hc, m.x_hc_save, rowb, 0, 0);
        vk.transfer_to_compute_barrier({&m.x_hc_save});
    }
    static bool dbg_done = false;
    const bool do_dbg = need_logits && !dbg_done && getenv("QWEN36_MTP_DEBUG") && atoi(getenv("QWEN36_MTP_DEBUG")) != 0;
    if (do_dbg) dbg_done = true;
    record_mtp_step36(t, next_token, mtp_pos, need_logits, do_dbg);
    vk.end_commands();
    vk.submit_and_wait();
    if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return need_logits ? *(volatile int*)s.out_token.mapped : -1;
}

static void prefill_mtp_chunk36(Transformer36& t, const int* tokens, int M, int pos0, bool from_batched) {
    if (!t.mtp.enabled || M <= 0) return;
    auto& m   = t.mtp;
    auto& shd = *t.shards[(size_t)m.shard];
    auto& s   = shd.s;
    auto& bs  = s.b;
    switch_device36((size_t)m.shard);
    const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(t.config);
    auto t0 = std::chrono::steady_clock::now();
    vk.begin_commands();
    if (from_batched) {
        if (pos0 > 0) {
            record_mtp_step36(t, tokens[0], pos0 - 1, false);
            vk.compute_to_transfer_barrier(m.x_hc_save);
        }
        for (int i = 0; i < M - 1; ++i) {
            vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, (VkDeviceSize)((size_t)i * rowb), 0);
            vk.transfer_to_compute_barrier({&m.x_hc_save});
            record_mtp_step36(t, tokens[i + 1], pos0 + i, false);
            vk.compute_to_transfer_barrier(m.x_hc_save);
        }
        vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, (VkDeviceSize)((size_t)(M - 1) * rowb), 0);
        vk.transfer_to_compute_barrier({&m.x_hc_save});
    } else {
        // Single-token fallback: preserve s.x_hc in bs.x_hc[0] while stepping previous saved h
        vk.copy_buffer_recorded(s.x_hc, bs.x_hc, rowb, 0, 0);
        vk.transfer_to_compute_barrier({&bs.x_hc});
        if (pos0 > 0) {
            record_mtp_step36(t, tokens[0], pos0 - 1, false);
            vk.compute_to_transfer_barrier(m.x_hc_save);
        }
        vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, 0, 0);
        vk.transfer_to_compute_barrier({&m.x_hc_save});
    }
    vk.end_commands();
    vk.submit_and_wait();
    g_mtp_prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void snapshot_recurrent_state36(Transformer36& t) {
    auto& shd = *t.shards[(size_t)t.mtp.shard];
    auto& s = shd.s;
    switch_device36((size_t)t.mtp.shard);
    vk.begin_commands();
    vk.copy_buffer_recorded(s.conv_state, s.snap_conv_state, s.conv_state.size, 0, 0);
    vk.copy_buffer_recorded(s.delta_state, s.snap_delta_state, s.delta_state.size, 0, 0);
    if (s.ple_conv_state.handle && s.snap_ple_conv_state.handle)
        vk.copy_buffer_recorded(s.ple_conv_state, s.snap_ple_conv_state, s.ple_conv_state.size, 0, 0);
    vk.transfer_to_compute_barrier({&s.snap_conv_state, &s.snap_delta_state});
    vk.end_commands();
    vk.submit_and_wait();
}

static void restore_recurrent_state36(Transformer36& t) {
    auto& shd = *t.shards[(size_t)t.mtp.shard];
    auto& s = shd.s;
    switch_device36((size_t)t.mtp.shard);
    vk.begin_commands();
    vk.copy_buffer_recorded(s.snap_conv_state, s.conv_state, s.conv_state.size, 0, 0);
    vk.copy_buffer_recorded(s.snap_delta_state, s.delta_state, s.delta_state.size, 0, 0);
    if (s.ple_conv_state.handle && s.snap_ple_conv_state.handle)
        vk.copy_buffer_recorded(s.snap_ple_conv_state, s.ple_conv_state, s.ple_conv_state.size, 0, 0);
    vk.transfer_to_compute_barrier({&s.conv_state, &s.delta_state});
    vk.end_commands();
    vk.submit_and_wait();
}

static void update_expert_cache_verify36(Transformer36& t, size_t si, int n_accepted_tokens) {
    auto& c = t.config;
    auto& shd = *t.shards[si];
    if (shd.cache_slots == 0 || shd.cache_map_host.empty() || !shd.s.prefill_route_log.mapped || n_accepted_tokens <= 0) return;
    static const uint32_t min_hits = []() {
        const char* e = getenv("QWEN36_CACHE_MIN_HITS");
        return (uint32_t)std::max(1, e ? atoi(e) : 2);
    }();
    const uint8_t* base = static_cast<const uint8_t*>(shd.s.prefill_route_log.mapped);
    struct Cand { int layer; int eid; int key; uint32_t freq; int tier; };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (int mi = 0; mi < n_accepted_tokens; ++mi) {
        uint64_t tok_hits = 0, tok_total = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
            const auto& w = t.weights.layer[(size_t)l];
            if (!w.dc.use_expert_cache) continue;
            const int ti = w.cache_tier;
            auto& ct = shd.cache_tiers[ti];
            const int* ids = reinterpret_cast<const int*>(base + (size_t)(l - shd.layer_begin) * shd.prefill_log_stride)
                           + mi * c.experts_used;
            for (int k = 0; k < c.experts_used; ++k) {
                const int eid = ids[k];
                if (eid < 0 || eid >= c.experts) continue;
                const int key = l * c.experts + eid;
                ++shd.cache_tick;
                ++tok_total;
                const uint32_t f = ++shd.cache_freq[(size_t)key];
                const int32_t cur_slot = shd.cache_map_host[(size_t)key];
                if (cur_slot >= 0) {
                    ct.slot_tick[(size_t)cur_slot] = shd.cache_tick;
                    ++shd.cache_live_hits;
                    ++tok_hits;
                } else {
                    ++shd.cache_live_misses;
                    const uint32_t req = (ct.used < ct.slots) ? 1u : min_hits;
                    if (f >= req) cands.push_back({l, eid, key, f, ti});
                }
            }
        }
        shd.cache_live_last_hits = tok_hits;
        shd.cache_live_last_total = tok_total;
        ++shd.cache_live_tokens;
        if ((shd.cache_live_tokens & 127ull) == 0) {
            for (uint32_t& f : shd.cache_freq) if (f > 1) f = (f + 1u) >> 1;
        }
    }
    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });
        const int cap = 6 * n_accepted_tokens;
        int promoted = 0;
        for (const Cand& cd : cands) {
            if (promoted >= cap) break;
            if (shd.cache_map_host[(size_t)cd.key] >= 0) continue;
            auto& ct = shd.cache_tiers[cd.tier];
            int slot = -1, old_key = -1;
            if (ct.used < ct.slots) {
                slot = (int)ct.used++;
                ++shd.cache_used;
            } else {
                size_t victim = 0; uint32_t vfreq = UINT32_MAX; uint64_t vtick = UINT64_MAX;
                for (size_t s_i = 0; s_i < ct.slots; ++s_i) {
                    const int32_t vkey = ct.slot_key[s_i];
                    const uint32_t vf = (vkey >= 0) ? shd.cache_freq[(size_t)vkey] : 0u;
                    const uint64_t vt = ct.slot_tick[s_i];
                    if (vf < vfreq || (vf == vfreq && vt < vtick)) { vfreq = vf; vtick = vt; victim = s_i; }
                }
                if (cd.freq <= vfreq) continue;
                slot = (int)victim;
                old_key = ct.slot_key[victim];
                if (old_key >= 0) shd.cache_map_host[(size_t)old_key] = -1;
                ++shd.cache_evictions;
            }
            shd.cache_map_host[(size_t)cd.key] = slot;
            ct.slot_key[(size_t)slot] = cd.key;
            ct.slot_tick[(size_t)slot] = shd.cache_tick;
            shd.pending_promotes.push_back({cd.layer, cd.eid, slot, old_key});
            ++shd.cache_promotions;
            ++promoted;
        }
    }
}

// Catch up MTP KV for accepted draft tokens (no logits), then draft K tokens from bs.x_hc[n_accept].
static void mtp_catchup_and_draft36(Transformer36& t, const int* accepted_drafts, int n_accept,
                                    int next_root, int pos_after_accept, int K,
                                    int* out_drafts, double* ms_out = nullptr) {
    auto& m   = t.mtp;
    auto& shd = *t.shards[(size_t)m.shard];
    auto& s   = shd.s;
    auto& bs  = s.b;
    switch_device36((size_t)m.shard);
    const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(t.config);
    auto t0 = std::chrono::steady_clock::now();
    const int base_pos = pos_after_accept - 1 - n_accept;
    // 1. Fill MTP KV for accepted draft tokens (no logits, 1 submit)
    if (n_accept > 0) {
        vk.begin_commands();
        for (int j = 0; j < n_accept; ++j) {
            vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, (VkDeviceSize)((size_t)j * rowb), 0);
            vk.transfer_to_compute_barrier({&m.x_hc_save});
            record_mtp_step36(t, accepted_drafts[j], base_pos + j, false);
            vk.compute_to_transfer_barrier(m.x_hc_save);
        }
        vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, (VkDeviceSize)((size_t)n_accept * rowb), 0);
        vk.transfer_to_compute_barrier({&m.x_hc_save});
        record_mtp_step36(t, next_root, pos_after_accept - 1, true);
        vk.end_commands();
        vk.submit_and_wait();
        out_drafts[0] = *(volatile int*)s.out_token.mapped;
    } else {
        vk.begin_commands();
        vk.copy_buffer_recorded(bs.x_hc, m.x_hc_save, rowb, 0, 0);
        vk.transfer_to_compute_barrier({&m.x_hc_save});
        record_mtp_step36(t, next_root, pos_after_accept - 1, true);
        vk.end_commands();
        vk.submit_and_wait();
        out_drafts[0] = *(volatile int*)s.out_token.mapped;
    }
    // 2. Autoregressive multi-step drafts (K > 1)
    for (int j = 1; j < K; ++j) {
        if (out_drafts[j - 1] < 0 || is_stop_token(out_drafts[j - 1]) || pos_after_accept - 1 + j >= t.config.seq_len) {
            for (int r = j; r < K; ++r) out_drafts[r] = -1;
            break;
        }
        out_drafts[j] = forward_mtp_step36(t, out_drafts[j - 1], pos_after_accept - 1 + j, false, true);
    }
    if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static int forward_prefill36(Transformer36& t, const int* tokens, int n, int pos0, float temp, uint32_t seed, bool compute_tail_logits) {
    if (n < 1) throw std::runtime_error("forward_prefill36 requires >= 1 token");
    const double ple_ms0 = g_prefill_ple_ms, gpu_ms0 = g_prefill_gpu_ms;
    const size_t rowb = boundary_row_bytes36(t.config);
    int chunk = 32;
    if (const char* env = getenv("QWEN36_PREFILL_CHUNK")) {
        char* end = nullptr; long parsed = strtol(env, &end, 10);
        if (!end || *end != '\0' || parsed < 1 || parsed > prefill_chunk_max36())
            throw std::runtime_error("invalid QWEN36_PREFILL_CHUNK");
        chunk = (int)parsed;
    }
    bool anyStaged = false;
    for (const auto& wl : t.weights.layer)
        if (wl.expert_source == 0 && !wl.expert_converted) { anyStaged = true; break; }
    const bool useBatch = batch_gemm_enabled36() && !anyStaged;
    if (useBatch && chunk > PREFILL_BATCH_MAX) chunk = PREFILL_BATCH_MAX;
    for (int i = 0; i < n; i++) record_token_history36(t, pos0 + i, tokens[i]);
    {
        auto tp0 = std::chrono::steady_clock::now();
        prefetch_ple_range36(t, pos0, n);
        g_prefill_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    }
    const size_t nshards = t.shards.size();
    uint64_t prefillSubmits = 0;
    const char* no_pipe = getenv("QWEN36_NO_PIPELINE");
    const bool use_pipe2 = (nshards == 2) && useBatch && !(no_pipe && atoi(no_pipe) != 0);
    int pipe_end = 0;
    if (use_pipe2) {
        // Count how many leading chunks have cnt > 1 (batched) so we can overlap Shard 0 & Shard 1.
        std::vector<std::pair<int,int>> chunks;
        for (int b = 0; b < n; b += chunk) {
            int c = std::min(chunk, n - b);
            if (c > 1) chunks.push_back({b, c});
        }
        if (chunks.size() >= 2) {
            auto gather_ple_chunk = [&](size_t si, int base, int cnt) {
                auto& shd = *t.shards[si];
                if (shd.ple_layers > 0) {
                    auto tp1 = std::chrono::steady_clock::now();
                    float* dst = static_cast<float*>(shd.ple_emb_host.mapped);
                    for (int i = 0; i < cnt; i++)
                        gather_ple_embedding36(t, pos0 + base + i, dst + (size_t)i * (size_t)t.config.ple_dim);
                    g_prefill_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
                }
            };
            auto tg_all = std::chrono::steady_clock::now();
            // Prime Shard 0 with chunk 0
            switch_device36(0);
            gather_ple_chunk(0, chunks[0].first, chunks[0].second);
            forward_shard_batched36(t, 0, tokens + chunks[0].first, chunks[0].second, pos0 + chunks[0].first,
                                    false, 0, temp, seed, true);
            ++prefillSubmits;
            vk.wait_async();
            memcpy(t.shards[1]->boundary_in.mapped, t.shards[0]->boundary_out.mapped, (size_t)chunks[0].second * rowb);

            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                const int b1 = chunks[ci].first, c1 = chunks[ci].second;
                const bool is_last_overall = (b1 + c1 == n);
                const bool tail = compute_tail_logits && is_last_overall;
                // Launch chunk ci on Shard 1 asynchronously
                switch_device36(1);
                gather_ple_chunk(1, b1, c1);
                forward_shard_batched36(t, 1, tokens + b1, c1, pos0 + b1, tail,
                                        tail ? (temp > 0.0f ? 2 : 1) : 0, temp, seed, true);
                ++prefillSubmits;

                // Overlap: immediately launch chunk ci+1 on Shard 0 asynchronously
                if (ci + 1 < chunks.size()) {
                    const int b0 = chunks[ci + 1].first, c0 = chunks[ci + 1].second;
                    switch_device36(0);
                    gather_ple_chunk(0, b0, c0);
                    forward_shard_batched36(t, 0, tokens + b0, c0, pos0 + b0,
                                            false, 0, temp, seed, true);
                    ++prefillSubmits;
                }

                // Wait for Shard 1 (chunk ci) to finish
                switch_device36(1);
                vk.wait_async();

                // Wait for Shard 0 (chunk ci+1) and copy boundary for next iteration
                if (ci + 1 < chunks.size()) {
                    switch_device36(0);
                    vk.wait_async();
                    memcpy(t.shards[1]->boundary_in.mapped, t.shards[0]->boundary_out.mapped,
                           (size_t)chunks[ci + 1].second * rowb);
                }
                fprintf(stderr, "\r[Prefill] %d/%d", std::min(b1 + c1, n), n);
                fflush(stderr);
            }
            g_prefill_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg_all).count();
            pipe_end = chunks.back().first + chunks.back().second;
        }
    }
    for (int base = pipe_end; base < n; base += chunk) {
        const int cnt = std::min(chunk, n - base);
        const bool is_last_chunk = (base + cnt == n);
        for (size_t si = 0; si < nshards; si++) {
            switch_device36(si);
            auto& shd = *t.shards[si];
            if (shd.ple_layers > 0) {
                auto tp1 = std::chrono::steady_clock::now();
                float* dst = static_cast<float*>(shd.ple_emb_host.mapped);
                for (int i = 0; i < cnt; i++)
                    gather_ple_embedding36(t, pos0 + base + i, dst + (size_t)i * (size_t)t.config.ple_dim);
                g_prefill_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
            }
            const bool last_shard = (si + 1 == nshards);
            auto tg0 = std::chrono::steady_clock::now();
            if (useBatch && (cnt > 1 || getenv("QWEN36_BATCH_M1"))) {  // DEBUG (gemmq_debug.patch)
                const bool tail = compute_tail_logits && last_shard && is_last_chunk;
                forward_shard_batched36(t, si, tokens + base, cnt, pos0 + base, tail,
                                        tail ? (temp > 0.0f ? 2 : 1) : 0, temp, seed);
                if (t.mtp.enabled && last_shard)
                    prefill_mtp_chunk36(t, tokens + base, cnt, pos0 + base, true);
            } else {
                vk.reset_router_readback_ring();
                for (int i = 0; i < cnt; i++) {
                    const int idx = base + i;
                    const bool tail = compute_tail_logits && last_shard && (idx == n - 1);
                    forward_shard36(t, si, tokens[idx], pos0 + idx, tail,
                                    tail ? (temp > 0.0f ? 2 : 1) : 0, temp, seed, !t.mtp.enabled, i);
                    if (t.mtp.enabled && last_shard)
                        prefill_mtp_chunk36(t, tokens + idx, 1, pos0 + idx, false);
                }
                if (vk.recording) { vk.end_commands(); vk.submit_and_wait(); }
            }
            g_prefill_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            ++prefillSubmits;
            if (si + 1 < nshards) {
                auto& next = *t.shards[si + 1];
                memcpy(next.boundary_in.mapped, shd.boundary_out.mapped, (size_t)cnt * rowb);
            }
        }
        fprintf(stderr, "\r[Prefill] %d/%d", std::min(base + cnt, n), n);
        fflush(stderr);
    }
    fprintf(stderr, "\n[Prefill] %d tokens, %llu chunk-shard submits (ple=%.1fms gpu_wall=%.1fms ioctl=%.1fms wait=%.1fms)\n",
            n, (unsigned long long)prefillSubmits,
            g_prefill_ple_ms - ple_ms0, g_prefill_gpu_ms - gpu_ms0,
            vk.lastSubmitMs, vk.lastWaitMs);
    return compute_tail_logits ? *(volatile int*)t.shards.back()->s.out_token.mapped : -1;
}

static void reset36(Transformer36& t) {
    for (size_t si = 0; si < t.shards.size(); si++) {
        switch_device36(si);
        auto& s = t.shards[si]->s;
        vk.clear_buffer(s.key_cache);
        vk.clear_buffer(s.value_cache);
        vk.clear_buffer(s.conv_state);
        vk.clear_buffer(s.delta_state);
        if (s.ple_conv_state.handle) vk.clear_buffer(s.ple_conv_state);
    }
    if (t.mtp.enabled) {
        switch_device36((size_t)t.mtp.shard);
        vk.clear_buffer(t.mtp.key_cache);
        vk.clear_buffer(t.mtp.value_cache);
        t.mtp.kv_len = 0;
    }
    t.token_history.clear();
}

using Transformer = Transformer36;

static float* forward_sample(Transformer* t, int token, int pos, float temp, uint32_t seed) {
    return forward36(*t, token, pos, true, temp > 0.0f ? 2 : 1, temp, seed);
}
static void build_transformer(Transformer* t, char* path, int ctx, int gpu_layers, bool quant_static,
                              const std::string& expert_mode, const std::vector<int>& devices, std::vector<int> split,
                              int mtp_draft_k = 0) {
    t->config.gpu_layers = gpu_layers;
    t->config.quant_static = quant_static;
    t->config.expert_mode = expert_mode;
    t->config.mtp_draft_k = mtp_draft_k;
    load_checkpoint36(*t, path, ctx, devices, split);
    alloc_state36(*t);
}
static void reset_transformer_kv(Transformer* t) { reset36(*t); }

static void report_r15c36(const Transformer36& t) {
    bool any = false;
    for (const auto& w : t.weights.layer)
        if (w.expert_source != 2 || w.expert_converted) { any = true; break; }
    if (!any) return;
    fprintf(stderr, "\n[cache] per-shard expert summary:\n");
    for (size_t si = 0; si < t.shards.size(); si++) {
        const auto& shd = *t.shards[si];
        int staged = 0, conv = 0, host = 0, vram = 0;
        uint64_t hits = 0, misses = 0, dirty = 0, hostHits = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; l++) {
            const auto& w = t.weights.layer[(size_t)l];
            if (w.expert_converted) ++conv;
            else if (w.expert_source == 2) ++vram;
            else if (w.expert_source == 1) ++host;
            else ++staged;
            hits += w.cache_hits; misses += w.cache_misses;
            dirty += w.cache_dirty_copies; hostHits += w.cache_host_hits;
        }
        fprintf(stderr, "  shard %zu: %d vram, %d f16-conv, %d host, %d staged | hits=%llu misses=%llu dirty=%llu host_hits=%llu\n",
                si, vram, conv, host, staged,
                (unsigned long long)hits, (unsigned long long)misses,
                (unsigned long long)dirty, (unsigned long long)hostHits);
        if (shd.cache_live_tokens > 0) {
            const uint64_t tot = shd.cache_live_hits + shd.cache_live_misses;
            const double pct = tot ? (100.0 * (double)shd.cache_live_hits / (double)tot) : 0.0;
            const double last_pct = shd.cache_live_last_total
                ? (100.0 * (double)shd.cache_live_last_hits / (double)shd.cache_live_last_total) : 0.0;
            const double pool_mb = double(shd.cache_pool_bytes ? shd.cache_pool_bytes
                : ((uint64_t)shd.cache_slots * (uint64_t)shd.cache_slot_bytes)) / (1024.0 * 1024.0);
            fprintf(stderr, "  [vram-cache] %.1f MiB (%zu/%zu slots, %llu dec toks): "
                            "overall %.1f%% (%llu/%llu), last-tok %.1f%% (%llu/%llu), promotes=%llu evicts=%llu\n",
                    pool_mb, shd.cache_used, shd.cache_slots,
                    (unsigned long long)shd.cache_live_tokens, pct,
                    (unsigned long long)shd.cache_live_hits, (unsigned long long)tot,
                    last_pct, (unsigned long long)shd.cache_live_last_hits, (unsigned long long)shd.cache_live_last_total,
                    (unsigned long long)shd.cache_promotions, (unsigned long long)shd.cache_evictions);
        } else if (shd.sim_tokens > 0) {
            const uint64_t tot = shd.sim_hits + shd.sim_misses;
            const double pct = tot ? (100.0 * (double)shd.sim_hits / (double)tot) : 0.0;
            const double last_pct = shd.sim_last_tok_total
                ? (100.0 * (double)shd.sim_last_tok_hits / (double)shd.sim_last_tok_total) : 0.0;
            fprintf(stderr, "  [cache-sim] %zu MiB (%zu slots @ %.2f MiB/exp, %llu dec toks): "
                            "overall %.1f%% (%llu/%llu), last-tok %.1f%% (%llu/%llu), unique=%zu\n",
                    shd.sim_budget_mb, shd.sim_slots, double(shd.sim_slot_bytes) / (1024.0 * 1024.0),
                    (unsigned long long)shd.sim_tokens, pct,
                    (unsigned long long)shd.sim_hits, (unsigned long long)tot,
                    last_pct, (unsigned long long)shd.sim_last_tok_hits, (unsigned long long)shd.sim_last_tok_total,
                    shd.sim_seen_count);
        }
    }
}

// ----------------------------------------------------------------------------
// Sampler & Generation Loop


static void build_sampler(Sampler* s, int vocab_size, float temperature, float topp, unsigned long long seed) {
    s->vocab_size = vocab_size; s->temperature = temperature; s->topp = topp; s->rng_state = seed;
}
static unsigned int random_u32(unsigned long long* state) {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1Dull) >> 32);
}
static int sample_current(Transformer* transformer, Sampler* sampler) {
    (void)sampler;
    return *(volatile int*)transformer->shards.back()->s.out_token.mapped;
}
static bool is_stop_token(int token) { return token == im_end_id || token == endoftext_id; }

static const char* assistant_generation_prompt36() {
    const char* disable = getenv("QWEN36_DISABLE_THINKING");
    return (disable && atoi(disable) != 0)
        ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        : "<|im_start|>assistant\n<think>\n";
}

static double generate(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler,
                       char* prompt, int max_new_tokens, int* current_pos_ptr, int* root_ptr) {
    int cache_pos = *current_pos_ptr;
    int root = *root_ptr;
    if (prompt != NULL) {
        int num_prompt_tokens = 0;
        int* prompt_tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));
        encode(tokenizer, prompt, prompt_tokens, &num_prompt_tokens, 0);
        if (num_prompt_tokens < 1) { free(prompt_tokens); fprintf(stderr, "Empty prompt\n"); exit(EXIT_FAILURE); }
        if (cache_pos + num_prompt_tokens >= transformer->config.seq_len) {
            free(prompt_tokens); fprintf(stderr, "Prompt exceeds context length\n"); exit(EXIT_FAILURE);
        }
        auto p0 = std::chrono::high_resolution_clock::now();
        uint32_t prefill_seed = random_u32(&sampler->rng_state);
        root = forward_prefill36(*transformer, prompt_tokens, num_prompt_tokens, cache_pos, sampler->temperature, prefill_seed);
        double ps = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - p0).count();
        fprintf(stderr, "[Prefill] Done in %.2fs (%.2f tok/s)\n", ps, num_prompt_tokens / std::max(ps, 1e-9));
        cache_pos += num_prompt_tokens;
        free(prompt_tokens);
    }

    int emitted = 0, forward_iters = 0;
    double total_forward_time = 0.0;
    auto sum_stats = [](auto getter) { uint64_t n = 0; for (auto& d : g_devices36) n += getter(*d); return n; };
    const uint64_t d0_disp = sum_stats([](const VulkanCompute& d) { return d.statDispatches; });
    const uint64_t d0_bar  = sum_stats([](const VulkanCompute& d) { return d.statBarriers; });
    const uint64_t d0_sub  = sum_stats([](const VulkanCompute& d) { return d.statSubmits; });
    const bool traceLogits = getenv("QWEN36_LOGIT_TRACE") != nullptr;
    std::vector<float> traceBuf;

    const bool mtp_shadow_mode = getenv("QWEN36_MTP_SHADOW") && atoi(getenv("QWEN36_MTP_SHADOW")) != 0;
    const bool mtp_live = transformer->mtp.enabled && !mtp_shadow_mode && sampler->temperature == 0.0f && transformer->shards.size() == 1;
    int mtp_pred = -1;
    uint64_t mtp_shadow_hits = 0, mtp_shadow_total = 0, mtp_steps = 0;
    double mtp_draft_ms = 0.0, mtp_verify_ms = 0.0, mtp_rollback_ms = 0.0;
    const bool mtp_verbose = getenv("QWEN36_MTP_VERBOSE") && atoi(getenv("QWEN36_MTP_VERBOSE")) != 0;
    auto gen_start = std::chrono::high_resolution_clock::now();
    if (mtp_live && cache_pos > 0 && !is_stop_token(root) && emitted < max_new_tokens) {
        const int K_cfg = std::min(4, std::max(1, transformer->config.mtp_draft_k));
        int drafts[4] = {-1, -1, -1, -1};
        double dms = 0.0;
        drafts[0] = forward_mtp_step36(*transformer, root, cache_pos - 1, true, true, &dms);
        for (int j = 1; j < K_cfg; ++j) {
            if (drafts[j - 1] < 0 || is_stop_token(drafts[j - 1]) || cache_pos - 1 + j >= transformer->config.seq_len) break;
            double dms2 = 0.0;
            drafts[j] = forward_mtp_step36(*transformer, drafts[j - 1], cache_pos - 1 + j, false, true, &dms2);
            dms += dms2;
        }
        mtp_draft_ms += dms;
        ++mtp_steps;
        while (emitted < max_new_tokens) {
            if (is_stop_token(root) || cache_pos >= transformer->config.seq_len) break;
            char* s = decode_token_id(root); printf("%s", s); fflush(stdout); free(s);
            emitted++;
            if (emitted >= max_new_tokens) {
                forward_sample(transformer, root, cache_pos, sampler->temperature, random_u32(&sampler->rng_state));
                cache_pos++; root = sample_current(transformer, sampler);
                break;
            }
            int K = 0;
            while (K < K_cfg && drafts[K] >= 0 && !is_stop_token(drafts[K]) &&
                   cache_pos + 1 + K < transformer->config.seq_len && emitted + K < max_new_tokens) {
                ++K;
            }
            if (K == 0) {
                forward_sample(transformer, root, cache_pos, sampler->temperature, random_u32(&sampler->rng_state));
                cache_pos++; root = sample_current(transformer, sampler);
                if (!is_stop_token(root) && cache_pos < transformer->config.seq_len) {
                    double d2 = 0.0;
                    drafts[0] = forward_mtp_step36(*transformer, root, cache_pos - 1, false, true, &d2);
                    for (int j = 1; j < K_cfg; ++j) drafts[j] = -1;
                    mtp_draft_ms += d2; ++mtp_steps;
                }
                continue;
            }
            int vtoks[5];
            vtoks[0] = root;
            for (int j = 0; j < K; ++j) vtoks[1 + j] = drafts[j];
            const int M = 1 + K;
            for (int i = 0; i < M; ++i) record_token_history36(*transformer, cache_pos + i, vtoks[i]);
            auto& shd = *transformer->shards[0];
            if (shd.ple_layers > 0) {
                float* dst = static_cast<float*>(shd.ple_emb_host.mapped);
                for (int i = 0; i < M; ++i)
                    gather_ple_embedding36(*transformer, cache_pos + i, dst + (size_t)i * (size_t)transformer->config.ple_dim);
            }
            auto tv0 = std::chrono::steady_clock::now();
            if (M > 2) snapshot_recurrent_state36(*transformer);
            switch_device36(0);
            forward_shard_batched36(*transformer, 0, vtoks, M, cache_pos, false, 1, 0.0f, 0u, false, true, nullptr);
            mtp_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            const int* vout = static_cast<const int*>(transformer->mtp.verify_tokens_host.mapped);
            int n_accept = 0;
            while (n_accept < K && vout[n_accept] == drafts[n_accept]) ++n_accept;
            const int next_root = vout[n_accept];
            mtp_shadow_hits += (uint64_t)n_accept;
            mtp_shadow_total += (uint64_t)K;
            for (int j = 0; j < n_accept; ++j) {
                char* ds = decode_token_id(drafts[j]); printf("%s", ds); fflush(stdout); free(ds);
                emitted++;
            }
            update_expert_cache_verify36(*transformer, 0, n_accept + 1);
            const int new_pos = cache_pos + n_accept + 1;
            if (n_accept < K) {
                auto tr0 = std::chrono::steady_clock::now();
                restore_recurrent_state36(*transformer);
                if (M > 2) {
                    if (n_accept == 0) {
                        forward_shard36(*transformer, 0, vtoks[0], cache_pos, false, 0, 0.0f, 0u, false, 0);
                        const VkDeviceSize rowb = (VkDeviceSize)boundary_row_bytes36(transformer->config);
                        vk.begin_commands();
                        vk.copy_buffer_recorded(shd.s.x_hc, shd.s.b.x_hc, rowb, 0, 0);
                        vk.transfer_to_compute_barrier({&shd.s.b.x_hc});
                        vk.end_commands();
                        vk.submit_and_wait();
                    } else {
                        forward_shard_batched36(*transformer, 0, vtoks, n_accept + 1, cache_pos, false, 0, 0.0f, 0u, false, false, nullptr);
                    }
                }
                mtp_rollback_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            }
            cache_pos = new_pos;
            root = next_root;
            forward_iters++;
            if (emitted < max_new_tokens && !is_stop_token(root) && cache_pos < transformer->config.seq_len) {
                double d2 = 0.0;
                mtp_catchup_and_draft36(*transformer, drafts, n_accept, root, cache_pos, K_cfg, drafts, &d2);
                mtp_draft_ms += d2;
                ++mtp_steps;
            }
        }
        double gen_elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - gen_start).count();
        printf("\n");
        double tps = emitted > 0 ? emitted / std::max(gen_elapsed, 1e-9) : 0.0;
        if (emitted > 0) printf("[Speed: %.2f tokens/sec, %d tokens]\n", tps, emitted);
        fprintf(stderr, "[MTP] accepted=%llu/%llu (%.1f%%), avg_accept=%.2f tok/step | draft=%.1fms verify=%.1fms rollback=%.1fms prefill_mtp=%.1fms\n",
                (unsigned long long)mtp_shadow_hits, (unsigned long long)mtp_shadow_total,
                mtp_shadow_total ? (100.0 * (double)mtp_shadow_hits / (double)mtp_shadow_total) : 0.0,
                forward_iters ? ((double)emitted / (double)forward_iters) : 0.0,
                mtp_draft_ms, mtp_verify_ms, mtp_rollback_ms, g_mtp_prefill_ms);
        g_mtp_prefill_ms = 0.0;
        for (auto& d : g_devices36) d->profile_report();
        *current_pos_ptr = cache_pos;
        *root_ptr = root;
        return tps;
    }
    if (transformer->mtp.enabled && mtp_shadow_mode && cache_pos > 0 && !is_stop_token(root)) {
        double dms = 0.0;
        mtp_pred = forward_mtp_step36(*transformer, root, cache_pos - 1, true, true, &dms);
        mtp_draft_ms += dms;
        ++mtp_steps;
    }
    while (emitted < max_new_tokens) {
        if (is_stop_token(root) || cache_pos >= transformer->config.seq_len) break;
        char* s = decode_token_id(root); printf("%s", s); fflush(stdout); free(s);
        emitted++;
        auto t0 = std::chrono::high_resolution_clock::now();
        uint32_t seed = random_u32(&sampler->rng_state);
        for (auto& d : g_devices36) d->step_debug_begin_token();
        forward_sample(transformer, root, cache_pos, sampler->temperature, seed);
        if (traceLogits) {
            traceBuf.resize((size_t)transformer->config.vocab);
            g_devices36.back()->download_buffer(transformer->shards.back()->s.logits, traceBuf.data(),
                                                (VkDeviceSize)transformer->config.vocab * 4);
            float mx = -3.402823e38f; double mean = 0; int amx = 0; bool bad = false;
            for (int i = 0; i < transformer->config.vocab; i++) {
                float v = traceBuf[(size_t)i];
                if (v != v || v > 3.0e38f || v < -3.0e38f) { bad = true; continue; }
                mean += v; if (v > mx) { mx = v; amx = i; }
            }
            fprintf(stderr, "[logit %4d] max %10.4f (id %d) mean %8.3f%s\n",
                    cache_pos, double(mx), amx, mean / double(transformer->config.vocab),
                    bad ? "  ** NON-FINITE **" : "");
        }
        cache_pos++;
        root = sample_current(transformer, sampler);
        for (auto& d : g_devices36) d->step_debug_end_token();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        total_forward_time += ms;
        forward_iters++;
        if (transformer->mtp.enabled) {
            if (mtp_pred >= 0) {
                ++mtp_shadow_total;
                const bool hit = (mtp_pred == root);
                if (hit) ++mtp_shadow_hits;
                if (mtp_verbose && mtp_shadow_total <= 24) {
                    char* sp = decode_token_id(mtp_pred);
                    char* sr = decode_token_id(root);
                    fprintf(stderr, "\n[mtp pos=%d] pred=%d(%s) real=%d(%s) %s",
                            cache_pos, mtp_pred, sp, root, sr, hit ? "HIT" : "MISS");
                    free(sp); free(sr);
                }
            }
            if (emitted < max_new_tokens && !is_stop_token(root) && cache_pos < transformer->config.seq_len) {
                double dms = 0.0;
                mtp_pred = forward_mtp_step36(*transformer, root, cache_pos - 1, false, true, &dms);
                mtp_draft_ms += dms;
                ++mtp_steps;
            } else {
                mtp_pred = -1;
            }
        }
    }
    double gen_elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - gen_start).count();
    printf("\n");
    double tps = emitted > 0 ? emitted / std::max(gen_elapsed, 1e-9) : 0.0;
    if (emitted > 0) printf("[Speed: %.2f tokens/sec, %d tokens]\n", tps, emitted);
    if (forward_iters > 0) {
        const uint64_t d1_disp = sum_stats([](const VulkanCompute& d) { return d.statDispatches; });
        const uint64_t d1_bar  = sum_stats([](const VulkanCompute& d) { return d.statBarriers; });
        const uint64_t d1_sub  = sum_stats([](const VulkanCompute& d) { return d.statSubmits; });
        fprintf(stderr, "[Decode] avg %.2f ms/tok (%.2f tok/s) | %llu dispatches, %llu barriers, %llu submits / tok\n",
                total_forward_time / forward_iters, tps,
                (unsigned long long)((d1_disp - d0_disp) / (uint64_t)forward_iters),
                (unsigned long long)((d1_bar  - d0_bar)  / (uint64_t)forward_iters),
                (unsigned long long)((d1_sub  - d0_sub)  / (uint64_t)forward_iters));
    }
    if (transformer->mtp.enabled && mtp_shadow_total > 0) {
        fprintf(stderr, "[MTP shadow] top1=%llu/%llu (%.1f%%), avg_draft=%.2f ms/step, prefill_mtp=%.1f ms (fusion=%d, order=%d, head=%s)\n",
                (unsigned long long)mtp_shadow_hits, (unsigned long long)mtp_shadow_total,
                100.0 * (double)mtp_shadow_hits / (double)mtp_shadow_total,
                mtp_steps ? (mtp_draft_ms / (double)mtp_steps) : 0.0,
                g_mtp_prefill_ms, mtp_fusion_mode36(), mtp_eh_order36(), mtp_head_mode36() ? "main" : "mtp");
        g_mtp_prefill_ms = 0.0;
    }
    for (auto& d : g_devices36) d->profile_report();
    *current_pos_ptr = cache_pos;
    *root_ptr = root;
    return tps;
}

static void chat(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler, int max_new_tokens) {
    int current_pos = 0, root = -1;
    char line[1024];
    printf("Entering chat mode. Type 'exit' to quit.\n\n");
    while (true) {
        printf("user> "); fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (strcmp(line, "exit") == 0) break;
        if (strlen(line) == 0) continue;
        char rendered[PROMPT_BUFFER_SIZE];
        snprintf(rendered, PROMPT_BUFFER_SIZE, "<|im_start|>user\n%s<|im_end|>\n%s",
                 line, assistant_generation_prompt36());
        int ntok = 0;
        int* toks = (int*)malloc((strlen(rendered) + 3) * sizeof(int));
        encode(tokenizer, rendered, toks, &ntok, 0);
        if (ntok < 1) { free(toks); continue; }
        auto p0 = std::chrono::high_resolution_clock::now();
        root = forward_prefill36(*transformer, toks, ntok, current_pos, sampler->temperature, random_u32(&sampler->rng_state));
        double ps = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - p0).count();
        fprintf(stderr, "[Prefill] %d tokens in %.2fs (%.2f tok/s)\n", ntok, ps, ntok / std::max(ps, 1e-9));
        current_pos += ntok;
        printf("assistant> "); fflush(stdout);
        generate(transformer, tokenizer, sampler, NULL, max_new_tokens, &current_pos, &root);
        free(toks);
        printf("\n\n");
        if (current_pos + max_new_tokens > transformer->config.seq_len) {
            printf("[Context window full, resetting...]\n");
            current_pos = 0;
            reset_transformer_kv(transformer);
        }
    }
}

// ----------------------------------------------------------------------------
// Pipeline Compilation & Device Initialization

static std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open shader table file: " + path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static VulkanCompute::Pipeline create_pipeline_shared36(VulkanCompute& v, const std::string& src,
                                                        uint32_t pcSize, uint32_t numBindings,
                                                        uint32_t requiredSubgroupSize,
                                                        const char* debugName = nullptr, int debugIndex = -1) {
    static std::unordered_map<std::string, std::vector<uint32_t>> spirvCache;
    auto it = spirvCache.find(src);
    if (it == spirvCache.end()) {
        shaderc::SpvCompilationResult result =
            v.compiler.CompileGlslToSpv(src, shaderc_glsl_compute_shader, "main", v.options);
        if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
            fprintf(stderr, "Shader compile error in %s:\n%s\n",
                    debugName ? debugName : "unnamed", result.GetErrorMessage().c_str());
            throw std::runtime_error(result.GetErrorMessage());
        }
        it = spirvCache.emplace(src, std::vector<uint32_t>(result.cbegin(), result.cend())).first;
    }
    return v.create_pipeline_spv(it->second, pcSize, numBindings, requiredSubgroupSize, debugName, debugIndex);
}

static std::string hc_gm_rows_src36(int up_f16) {
    const char* tail = strstr(glsl_hc_gate_mixed_rows, "\nlayout(local_size_x");
    if (!tail) throw std::runtime_error("hc_gm_rows_src36: layout line not found");
    return std::string(glsl_hc_gate_mixed_rows, tail + 1)
         + std::string("#define UP_F16 ") + char('0' + up_f16) + '\n'
         + std::string(tail + 1);
}

static void build_pipelines36(VulkanCompute& v, Pipes36& p, const std::string& tables) {
    const uint32_t sg32 = v.forceSubgroup32 ? 32u : 0u;
    const bool fastmv = fast_mv_kernels_enabled36();
    const bool blockmv = blocked_mv_kernels_enabled36();

    p.rms        = create_pipeline_shared36(v, glsl_rmsnorm, 20, 3, 0, "p36_rms");
    p.accum_norm = create_pipeline_shared36(v, glsl_accum_rmsnorm, 12, 3, 0, "p36_accum_norm");
    p.mv16       = create_pipeline_shared36(v, !fastmv ? glsl_matvec_f16 : blockmv ? glsl_matvec_f16_blk4 : glsl_matvec_f16_wide, 16, 3, sg32, "p36_mv16");
    p.mv32       = create_pipeline_shared36(v, glsl_matvec_f32, 16, 3, sg32, "p36_mv32");
    p.embed      = create_pipeline_shared36(v, glsl_embed_f16, 12, 2, 0, "p36_embed");
    p.qnorm      = create_pipeline_shared36(v, glsl_full_q_norm_rope, 20, 3, 0, "p36_qnorm");
    p.knorm      = create_pipeline_shared36(v, glsl_full_k_norm_store, 28, 3, 0, "p36_knorm");
    p.vstore     = create_pipeline_shared36(v, glsl_full_v_store, 16, 2, 0, "p36_vstore");
    p.attn_split  = create_pipeline_shared36(v, glsl_full_attention_split, sizeof(PCA36), 6, 0, "p36_attn_split");
    p.attn_reduce = create_pipeline_shared36(v, glsl_full_attention_reduce, sizeof(PCAttnReduce36), 3, 0, "p36_attn_reduce");
    p.conv       = create_pipeline_shared36(v, glsl_gdn_conv, 16, 3, 0, "p36_conv");
    p.qknorm     = create_pipeline_shared36(v, glsl_gdn_qk_norm, 16, 1, 0, "p36_qknorm");
    p.params     = create_pipeline_shared36(v, glsl_gdn_params, 16, 4, 0, "p36_params");
    p.delta      = create_pipeline_shared36(v, glsl_gdn_update, 16, 5, 0, "p36_delta");
    p.gnorm      = create_pipeline_shared36(v, glsl_gdn_norm_gate, 16, 4, 0, "p36_gnorm");
    p.top8       = create_pipeline_shared36(v, glsl_top8, 16, 5, 0, "p36_top8");
    p.miss_prune = create_pipeline_shared36(v, glsl_miss_prune, sizeof(PCMissPrune36), 3, 0, "p36_miss_prune");
    p.vec_add    = create_pipeline_shared36(v, glsl_vec_add_36, 16, 2, 0, "p36_vec_add");
    p.silu       = create_pipeline_shared36(v, glsl_silu_mul, 16, 2, 0, "p36_silu");

    p.hc_norm         = create_pipeline_shared36(v, glsl_hc_norm, sizeof(PCHCNorm36), 3, 0, "p36_hc_norm");
    p.hc_lo           = create_pipeline_shared36(v, blockmv ? glsl_hc_lo_blk4 : glsl_hc_lo, sizeof(PCHCLo36), 3, sg32, "p36_hc_lo");
    p.hc_lo16         = create_pipeline_shared36(v, blockmv ? glsl_hc_lo16_blk4 : glsl_hc_lo16, sizeof(PCHCLo36), 3, sg32, "p36_hc_lo16");
    p.hc_gm           = create_pipeline_shared36(v, hc_gm_rows_src36(0), sizeof(PCHCGateMixed36), 5, sg32, "p36_hc_gm");
    p.hc_gm16         = create_pipeline_shared36(v, hc_gm_rows_src36(1), sizeof(PCHCGateMixed36), 5, sg32, "p36_hc_gm16");
    p.hc_lo8          = create_pipeline_shared36(v, glsl_hc_lo8_blk4, sizeof(PCHCLo36), 3, sg32, "p36_hc_lo8");
    p.hc_gm8          = create_pipeline_shared36(v, glsl_hc_gm8_rows, sizeof(PCHCGateMixed36), 5, sg32, "p36_hc_gm8");
    p.hc_combine_norm = create_pipeline_shared36(v, glsl_hc_combine_norm, sizeof(PCHCCombineNorm36), 5, 0, "p36_hc_combine_norm");
    p.hc_finish       = create_pipeline_shared36(v, glsl_hc_finish, sizeof(PCHCFinish36), 5, 0, "p36_hc_finish");
    p.hc_finish_norm  = create_pipeline_shared36(v, glsl_hc_finish_norm, sizeof(PCHCFinish36), 7, 0, "p36_hc_finish_norm");
    p.ple_gate_norm   = create_pipeline_shared36(v, glsl_ple_gate_norm, 16, 6, 0, "p36_ple_gate_norm");
    p.ple_conv_add    = create_pipeline_shared36(v, glsl_ple_conv_add,  16, 4, 0, "p36_ple_conv_add");
    p.mtp_eh_cat      = create_pipeline_shared36(v, glsl_mtp_eh_cat,    sizeof(PC4), 5, 0, "p36_mtp_eh_cat");

    p.mv2_16    = create_pipeline_shared36(v, !fastmv ? glsl_matvec2_f16 : blockmv ? glsl_matvec2_f16_blk2 : glsl_matvec2_f16_wide, sizeof(PCMat2_36), 5, sg32, "p36_mv2_16");
    p.mv2_32    = create_pipeline_shared36(v, glsl_matvec2_f32, sizeof(PCMat2_36), 5, sg32, "p36_mv2_32");
    p.attn_prep = create_pipeline_shared36(v, glsl_full_attn_prep, sizeof(PCPrep36), 8, 0, "p36_attn_prep");

    // Unified 2-row blocked, Wave32/Wave64-safe, block-amortized expert kernels
    auto build_gu = [&](uint32_t ty, const char* nm) {
        return create_pipeline_shared36(v, build_unified_quant_shader36(tables, glsl_quant_expert_gu_body, ty, true, 2), 16, 4, sg32, nm);
    };
    auto build_dn = [&](uint32_t ty, const char* nm) {
        return create_pipeline_shared36(v, build_unified_quant_shader36(tables, glsl_quant_expert_down_body, ty, true, 2), 16, 5, sg32, nm);
    };

    p.exp_gu2      = build_gu(GGML_TYPE_IQ2_XXS, "p36_exp_gu2");
    p.exp_gu3      = build_gu(GGML_TYPE_IQ3_XXS, "p36_exp_gu3");
    p.exp_gu_iq2s  = build_gu(GGML_TYPE_IQ2_S,   "p36_exp_gu_iq2s");
    p.exp_gu_iq3s  = build_gu(GGML_TYPE_IQ3_S,   "p36_exp_gu_iq3s");
    p.exp_gu_iq4xs = build_gu(GGML_TYPE_IQ4_XS,  "p36_exp_gu_iq4xs");
    p.exp_gu_iq4nl = build_gu(GGML_TYPE_IQ4_NL,  "p36_exp_gu_iq4nl");
    p.exp_gu_iq2xs = build_gu(GGML_TYPE_IQ2_XS,  "p36_exp_gu_iq2xs");
    p.exp_gu_q4k   = build_gu(GGML_TYPE_Q4_K,    "p36_exp_gu_q4k");
    p.exp_gu_q5k   = build_gu(GGML_TYPE_Q5_K,    "p36_exp_gu_q5k");
    p.exp_gu_q6k   = build_gu(GGML_TYPE_Q6_K,    "p36_exp_gu_q6k");
    p.exp_gu_iq1m  = build_gu(GGML_TYPE_IQ1_M,   "p36_exp_gu_iq1m");

    p.down2xxs   = build_dn(GGML_TYPE_IQ2_XXS, "p36_down2xxs");
    p.down2      = build_dn(GGML_TYPE_IQ2_S,   "p36_down2");
    p.down3      = build_dn(GGML_TYPE_IQ3_S,   "p36_down3");
    p.down_xxs   = build_dn(GGML_TYPE_IQ3_XXS, "p36_down_xxs");
    p.down_iq4xs = build_dn(GGML_TYPE_IQ4_XS,  "p36_down_iq4xs");
    p.down_iq4nl = build_dn(GGML_TYPE_IQ4_NL,  "p36_down_iq4nl");
    p.down_iq2xs = build_dn(GGML_TYPE_IQ2_XS,  "p36_down_iq2xs");
    p.down_q4k   = build_dn(GGML_TYPE_Q4_K,    "p36_down_q4k");
    p.down_q5k   = build_dn(GGML_TYPE_Q5_K,    "p36_down_q5k");
    p.down_q6k   = build_dn(GGML_TYPE_Q6_K,    "p36_down_q6k");
    p.down_iq1m  = build_dn(GGML_TYPE_IQ1_M,   "p36_down_iq1m");

    for (int i = 0; i < expert_type_count; i++) {
        std::string guf = build_unified_quant_shader36(tables, glsl_quant_expert_gu_fused_body, expert_types36[i], true, 2);
        p.exp_gu_fused[i] = create_pipeline_shared36(v, guf, sizeof(PCGuFused36), 4, sg32, "p36_exp_gu_fused", i);
        std::string gufc = build_unified_quant_shader36(tables, glsl_quant_expert_gu_fused_c_body, expert_types36[i], true, 2, 4, 5);
        p.exp_gu_fused_c[i] = create_pipeline_shared36(v, gufc, sizeof(PCGuFusedC36), 6, sg32, "p36_exp_gu_fused_c", i);
        std::string dnc = build_unified_quant_shader36(tables, glsl_quant_expert_down_c_body, expert_types36[i], true, 2, 5, 6);
        p.exp_down_c[i] = create_pipeline_shared36(v, dnc, sizeof(PCDownC36), 7, sg32, "p36_exp_down_c", i);
    }

    for (int i = 0; i < quant_mv_type_count; i++) {
        std::string mv = build_unified_quant_shader36(tables, glsl_quant_static_mv_body, quant_types36[i], true, 2);
        std::string em = build_unified_quant_shader36(tables, glsl_quant_embed_body,     quant_types36[i], false, 1);
        p.mvq[i]    = create_pipeline_shared36(v, mv, sizeof(PCMatQ36), 3, sg32, "p36_mvq", i);
        p.embedq[i] = create_pipeline_shared36(v, em, sizeof(PCMatQ36), 2, 0,    "p36_embedq", i);
    }

    p.exp_gu_f16     = create_pipeline_shared36(v, glsl_expert_gu_f16, 16, 5, sg32, "p36_exp_gu_f16");
    p.exp_down_f16   = create_pipeline_shared36(v, glsl_expert_down_f16, 16, 5, sg32, "p36_exp_down_f16");
    p.gumbel_partial = create_pipeline_shared36(v, glsl_gumbel_partial, sizeof(PCGumbel36), 3, 0, "pipe_gumbel_partial");
    p.gumbel_final   = create_pipeline_shared36(v, glsl_gumbel_final, sizeof(PCGumbelFinal36), 2, 0, "pipe_gumbel_final");

    // Batched prefill (M <= 32) pipelines
    p.embed_b           = create_pipeline_shared36(v, glsl_embed_f16_batched, 16, 3, 0, "p36_embed_b");
    p.gemm16_b          = create_pipeline_shared36(v, glsl_gemm_f16_batched, sizeof(PCGemm36), 3, sg32, "p36_gemm16_b");
    p.gemm32_b          = create_pipeline_shared36(v, glsl_gemm_f32_batched, sizeof(PCGemm36), 3, sg32, "p36_gemm32_b");
    p.gemm2_16_b        = create_pipeline_shared36(v, glsl_gemm2_f16_batched, sizeof(PCGemm2_36), 5, sg32, "p36_gemm2_16_b");
    p.gemm2_32_b        = create_pipeline_shared36(v, glsl_gemm2_f32_batched, sizeof(PCGemm2_36), 5, sg32, "p36_gemm2_32_b");
    p.rms_b             = create_pipeline_shared36(v, glsl_rms_batched, sizeof(PCRmsB36), 3, 0, "p36_rms_b");
    p.accum_norm_b      = create_pipeline_shared36(v, glsl_accum_rmsnorm_batched, 16, 3, 0, "p36_accum_norm_b");
    p.hc_norm_b         = create_pipeline_shared36(v, glsl_hc_norm_batched, 16, 3, 0, "p36_hc_norm_b");
    p.hc_lo_b           = create_pipeline_shared36(v, hc_lo_batched_src36(0), sizeof(PCHCLoB36), 3, sg32, "p36_hc_lo_b");
    p.hc_lo16_b         = create_pipeline_shared36(v, hc_lo_batched_src36(1), sizeof(PCHCLoB36), 3, sg32, "p36_hc_lo16_b");
    p.hc_gm_b           = create_pipeline_shared36(v, hc_gm_batched_src36(0), sizeof(PCHCGmB36), 5, sg32, "p36_hc_gm_b");
    p.hc_gm16_b         = create_pipeline_shared36(v, hc_gm_batched_src36(1), sizeof(PCHCGmB36), 5, sg32, "p36_hc_gm16_b");
    p.hc_lo8_b          = create_pipeline_shared36(v, glsl_hc_lo8_batched, sizeof(PCHCLoB36), 3, sg32, "p36_hc_lo8_b");
    p.hc_gm8_b          = create_pipeline_shared36(v, glsl_hc_gm8_batched, sizeof(PCHCGmB36), 5, sg32, "p36_hc_gm8_b");
    p.hc_combine_norm_b = create_pipeline_shared36(v, glsl_hc_combine_norm_batched, 16, 5, 0, "p36_hc_combine_norm_b");
    p.hc_finish_b       = create_pipeline_shared36(v, glsl_hc_finish_batched, sizeof(PCHCFinishB36), 5, 0, "p36_hc_finish_b");
    p.gdn_conv_qknorm   = create_pipeline_shared36(v, glsl_gdn_conv_qknorm_64wg, 16, 3, 0, "p36_gdn_conv_qknorm");
    p.gdn_conv_qknorm_b = create_pipeline_shared36(v, glsl_gdn_conv_qknorm_batched, 16, 3, 0, "p36_gdn_conv_qknorm_b");
    p.gdn_conv_b        = create_pipeline_shared36(v, glsl_gdn_conv_batched, sizeof(PCGdnConvB36), 4, 0, "p36_gdn_conv_b");
    p.gdn_qknorm_b      = create_pipeline_shared36(v, glsl_gdn_qk_norm_batched, 16, 1, 0, "p36_gdn_qknorm_b");
    p.gdn_params_b      = create_pipeline_shared36(v, glsl_gdn_params_batched, 16, 3, 0, "p36_gdn_params_b");
    p.gdn_delta_b       = create_pipeline_shared36(v, glsl_gdn_update_batched, sizeof(PCGdnUpdB36), 4, 0, "p36_gdn_delta_b");
    p.gdn_gnorm_b       = create_pipeline_shared36(v, glsl_gdn_norm_gate_batched, sizeof(PCGdnNormB36), 4, 0, "p36_gdn_gnorm_b");
    p.attn_prep_b       = create_pipeline_shared36(v, glsl_full_attn_prep_batched, sizeof(PCPrep36), 8, 0, "p36_attn_prep_b");
    p.attn_causal_b     = create_pipeline_shared36(v, glsl_full_attn_causal_batched, sizeof(PCAttnCausB36), 5, 0, "p36_attn_causal_b");
    p.top8_b            = create_pipeline_shared36(v, glsl_top8_batched, 16, 3, 0, "p36_top8_b");
    p.ple_gate_norm_b   = create_pipeline_shared36(v, glsl_ple_gate_norm_batched, 16, 6, 0, "p36_ple_gate_norm_b");
    p.ple_conv_add_b    = create_pipeline_shared36(v, glsl_ple_conv_add_batched, sizeof(PCPleConvB36), 5, 0, "p36_ple_conv_add_b");
    p.moe_group_b       = create_pipeline_shared36(v, glsl_moe_group, sizeof(PCMoeGrp36), 3, 0, "p36_moe_group_b");
    p.exp_gu_f16_b      = create_pipeline_shared36(v, glsl_gemm_expert_gu_f16_batched, 16, 6, sg32, "p36_exp_gu_f16_b");
    p.exp_down_f16_b    = create_pipeline_shared36(v, glsl_gemm_expert_down_f16_batched, 16, 6, sg32, "p36_exp_down_f16_b");
    for (int i = 0; i < quant_mv_type_count; ++i) {
    std::string gq = build_unified_quant_batch_shader36(tables, glsl_gemm_quant_static_body, quant_types36[i], true, 2);
    std::string eb = build_unified_quant_batch_shader36(tables, glsl_embed_quant_batched_body, quant_types36[i], false, 1);
    p.gemmq_b[i]  = create_pipeline_shared36(v, gq, sizeof(PCGemmQ36), 3, 0, "p36_gemmq_b", i);
    p.embedq_b[i] = create_pipeline_shared36(v, eb, 16, 3, 0, "p36_embedq_b", i);
}
    for (int i = 0; i < expert_type_count; ++i) {
        std::string gf  = build_unified_quant_batch_shader36(tables, glsl_gemm_expert_gu_fused_body,   expert_types36[i], true, 2);
        std::string gfc = build_unified_quant_batch_shader36(tables, glsl_gemm_expert_gu_fused_c_body, expert_types36[i], true, 2, 5, 6);
        std::string gu  = build_unified_quant_batch_shader36(tables, glsl_gemm_expert_gu_body,         expert_types36[i], true, 2);
        std::string dn  = build_unified_quant_batch_shader36(tables, glsl_gemm_expert_down_body,       expert_types36[i], true, 2);
        std::string dnc = build_unified_quant_batch_shader36(tables, glsl_gemm_expert_down_c_body,     expert_types36[i], true, 2, 6, 7);
        p.exp_gu_fused_b[i]  = create_pipeline_shared36(v, gf,  sizeof(PCExpGuB36),   5, sg32, "p36_exp_gu_fused_b", i);
        p.exp_gu_fused_bc[i] = create_pipeline_shared36(v, gfc, sizeof(PCGuFusedC36), 7, sg32, "p36_exp_gu_fused_bc", i);
        p.exp_gu_b[i]        = create_pipeline_shared36(v, gu,  sizeof(PCExpDnB36),   5, sg32, "p36_exp_gu_b", i);
        p.exp_down_b[i]      = create_pipeline_shared36(v, dn,  sizeof(PCExpDnB36),   6, sg32, "p36_exp_down_b", i);
        p.exp_down_bc[i]     = create_pipeline_shared36(v, dnc, sizeof(PCDownC36),    8, sg32, "p36_exp_down_bc", i);
    }
}

static void init_devices36(const std::vector<int>& devices, const char* argv0) {
    if (devices.empty()) throw std::runtime_error("no Vulkan device selected");
    g_devices36.clear();
    g_pipes36.clear();
    g_dev36 = 0;
    for (int di : devices) {
        auto dev = std::make_unique<VulkanCompute>();
        dev->init(di);
        g_devices36.push_back(std::move(dev));
    }
    g_pipes36.resize(g_devices36.size());

    std::string shader_dir = ".";
    if (const char* env = getenv("QWEN36_SHADER_DIR")) shader_dir = env;
    else { std::string exe = argv0; size_t slash = exe.find_last_of('/'); if (slash != std::string::npos) shader_dir = exe.substr(0, slash); }
    std::string tables;
    try { tables = read_text_file(shader_dir + "/qwen36_iq_tables.glsl"); }
    catch (...) { tables = read_text_file("qwen36_iq_tables.glsl"); }

    for (size_t i = 0; i < g_devices36.size(); i++) {
        switch_device36(i);
        build_pipelines36(*g_devices36[i], g_pipes36[i], tables);
    }
    fprintf(stderr, "Vulkan compute ready on %zu device(s).\n", g_devices36.size());
}

static void worker_start_barrier36() {
#if !defined _WIN32
    const char* ready_path = getenv("QWEN36_READY_FILE");
    const char* start_path = getenv("QWEN36_START_FILE");
    if (ready_path && *ready_path) {
        FILE* ready = fopen(ready_path, "w");
        if (!ready) throw std::runtime_error(std::string("cannot create ready file: ") + ready_path);
        fprintf(ready, "%ld\n", (long)getpid());
        fclose(ready);
    }
    if (start_path && *start_path) {
        while (access(start_path, F_OK) != 0) usleep(10000);
    }
#endif
}

static void error_usage() {
    fprintf(stderr,
        "Usage: runq36_vk <model.gguf> [options]\n"
        "  -t <float> temperature | -p <float> top-p | -s <int> seed\n"
        "  -c <int> ctx window    | -i <string> prompt | -n <int> max new tokens\n"
        "  -m <int> chat mode     | -g <int> GPU index | -d <list> multi-GPU list\n"
        "  --layer-split <list>   | --expert-convert-budget <MB> | --mtp <K> (speculative draft tokens)\n"
        "  -l <int> GPU static layers | -q <0|1> native quant statics | -e <auto|vram|direct|staged>\n"
        "  --serve [flag] start OpenAI HTTP server | --host <ip> (127.0.0.1) | --port <int> (8080)\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char* argv[]) {
    fprintf(stderr, "Qwen36/Qwen4 Vulkan build: optimized modular r19 (fused-SiLU 2-row quant experts, FlashDecoding split-KV, zero-hash dispatch)\n");
    char* checkpoint_path = NULL;
    float temperature = 0.0f, topp = 0.9f;
    char* prompt = NULL;
    unsigned long long rng_seed = 0;
    int ctx_length = 0, max_new_tokens = 256, chat_mode = 0;
    bool max_tokens_explicit = false;
    bool serve_mode = false;
    std::string serve_host = "127.0.0.1";
    int serve_port = 8080;
    int gpu_index = -1, gpu_layers = -1, quant_static = 0;
    std::string expert_mode, devices_csv, split_csv;
    long convert_budget_mb = 0;
    int mtp_draft_k = 0;

    if (argc >= 2) checkpoint_path = argv[1]; else error_usage();
    for (int i = 2; i < argc; i += 2) {
        if (strcmp(argv[i], "--serve") == 0)                 { serve_mode = true; i -= 1; continue; }
        if (i + 1 >= argc) error_usage();
        if (strcmp(argv[i], "--host") == 0)                  { serve_host = argv[i + 1]; continue; }
        if (strcmp(argv[i], "--port") == 0)                  { serve_port = atoi(argv[i + 1]); continue; }
        if (strcmp(argv[i], "--devices") == 0)               { devices_csv = argv[i + 1]; continue; }
        if (strcmp(argv[i], "--layer-split") == 0)           { split_csv = argv[i + 1]; continue; }
        if (strcmp(argv[i], "--expert-convert-budget") == 0) { convert_budget_mb = atol(argv[i + 1]); continue; }
        if (strcmp(argv[i], "--mtp") == 0)                   { mtp_draft_k = std::max(0, atoi(argv[i + 1])); continue; }
        if (argv[i][0] != '-' || strlen(argv[i]) != 2) error_usage();
        switch (argv[i][1]) {
            case 't': temperature = (float)atof(argv[i + 1]); break;
            case 'p': topp = (float)atof(argv[i + 1]); break;
            case 's': rng_seed = (unsigned long long)atoll(argv[i + 1]); break;
            case 'c': ctx_length = atoi(argv[i + 1]); break;
            case 'i': prompt = argv[i + 1]; break;
            case 'n': max_new_tokens = atoi(argv[i + 1]); max_tokens_explicit = true; break;
            case 'm': chat_mode = atoi(argv[i + 1]); break;
            case 'l': gpu_layers = atoi(argv[i + 1]); break;
            case 'q': quant_static = atoi(argv[i + 1]); break;
            case 'e': expert_mode = argv[i + 1]; break;
            case 'd': devices_csv = argv[i + 1]; break;
            case 'g': gpu_index = atoi(argv[i + 1]); break;
            default:  error_usage();
        }
    }

    // FIXED: apply CLI convert budget AFTER parsing argv.
    if (convert_budget_mb > 0) g_convert_budget_bytes = (uint64_t)convert_budget_mb * 1024ull * 1024ull;
    if (ctx_length == 0) ctx_length = 4096;
    if (rng_seed == 0) rng_seed = (unsigned long long)time(NULL);
    if (temperature < 0) temperature = 0;
    if (topp < 0 || topp > 1.0f) topp = 0.9f;

    std::vector<int> devices, split;
    if (!devices_csv.empty() && gpu_index != -1) error_usage();
    if (devices_csv.empty()) devices.push_back(gpu_index);
    else devices = parse_csv_ints36(devices_csv, "--devices");
    if (!split_csv.empty()) split = parse_csv_ints36(split_csv, "--layer-split");
    if (!split.empty() && split.size() != devices.size()) error_usage();

    try {
        init_devices36(devices, argv[0]);
        if (!quant_static) {
            for (auto& d : g_devices36) {
                VkDeviceSize localTotal = d->device_local_total();
                if (localTotal && localTotal < (VkDeviceSize)6ull * 1024 * 1024 * 1024) {
                    quant_static = 1;
                    fprintf(stderr, "Small VRAM (%.1f GiB): auto -q 1.\n", double(localTotal) / (1024.0 * 1024.0 * 1024.0));
                    break;
                }
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "Vulkan initialization failed: %s\n", e.what());
        return 1;
    }

    Transformer transformer;
    try {
        build_transformer(&transformer, checkpoint_path, ctx_length, gpu_layers, quant_static != 0, expert_mode, devices, split, mtp_draft_k);
    } catch (const std::exception& e) {
        fprintf(stderr, "Model load failed: %s\n", e.what());
        return 1;
    }

    Tokenizer tokenizer;
    build_tokenizer(&tokenizer);
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    try { worker_start_barrier36(); }
    catch (const std::exception& e) { fprintf(stderr, "Worker sync failed: %s\n", e.what()); return 1; }

    try {
        if (serve_mode) {
            std::string model_id = checkpoint_path;
            size_t sl = model_id.find_last_of("/\\");
            if (sl != std::string::npos) model_id = model_id.substr(sl + 1);
            int srv_max_tok = max_tokens_explicit ? max_new_tokens : std::min(transformer.config.seq_len, 16384);
            qwen4_srv::run_openai_server(transformer, tokenizer, sampler, serve_host, serve_port, model_id, srv_max_tok);
        } else if (chat_mode) {
            chat(&transformer, &tokenizer, &sampler, max_new_tokens);
        } else {
            char rendered[PROMPT_BUFFER_SIZE];
            snprintf(rendered, PROMPT_BUFFER_SIZE,
                     "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                     "<|im_start|>user\n%s<|im_end|>\n%s",
                     prompt ? prompt : "Do we perceive reality or a construct of our minds?",
                     assistant_generation_prompt36());
            int current_pos = 0, root = -1;
            generate(&transformer, &tokenizer, &sampler, rendered, max_new_tokens, &current_pos, &root);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "\nGeneration aborted: %s\n", e.what());
        report_r15c36(transformer);
        free_transformer(&transformer);
        return 1;
    }

    report_r15c36(transformer);
    free_transformer(&transformer);
    return 0;
}