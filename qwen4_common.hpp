#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <climits>
#include <cctype>
#include <stdbool.h>
#include <string>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <queue>
#include <functional>
#include <algorithm>
#include <array>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <vulkan/vulkan.h>
#include <shaderc/shaderc.hpp>

#if defined _WIN32
    #include <io.h>
    #include <windows.h>
    #define fseeko _fseeki64
    #define ftello _ftelli64
#else
    #include <unistd.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
#endif

// ----------------------------------------------------------------------------
// Constants

#define PROMPT_BUFFER_SIZE 32768

#define GGML_TYPE_F32     0
#define GGML_TYPE_F16     1
#define GGML_TYPE_Q4_0    2
#define GGML_TYPE_Q5_0    6
#define GGML_TYPE_Q8_0    8
#define GGML_TYPE_Q4_K    12
#define GGML_TYPE_Q5_K    13
#define GGML_TYPE_Q6_K    14
#define GGML_TYPE_IQ2_XXS 16
#define GGML_TYPE_IQ2_XS  17
#define GGML_TYPE_IQ3_XXS 18
#define GGML_TYPE_IQ4_NL  20
#define GGML_TYPE_IQ3_S   21
#define GGML_TYPE_IQ2_S   22
#define GGML_TYPE_IQ4_XS  23
#define GGML_TYPE_IQ1_M   29
#define GGML_TYPE_BF16    30

#define QK_K                256
#define Q4_0_BLOCK_SIZE     18
#define Q5_0_BLOCK_SIZE     22
#define Q8_0_BLOCK_SIZE     34
#define Q4_K_BLOCK_SIZE     144
#define Q5_K_BLOCK_SIZE     176
#define Q6_K_BLOCK_SIZE     210
#define IQ2_XXS_BLOCK_SIZE  66
#define IQ2_XS_BLOCK_SIZE   74
#define IQ2_S_BLOCK_SIZE    82
#define IQ3_XXS_BLOCK_SIZE  98
#define IQ3_S_BLOCK_SIZE    110
#define IQ4_XS_BLOCK_SIZE   136
#define IQ1M_BLOCK_SIZE     56
#define IQ1M_DELTA          0.125f

#define GGUF_MAGIC          0x46554747
#define QWEN4_HC_STREAMS    4
#define QWEN4_QSA_DEFAULT_K 2048

constexpr int QWEN3_MOE_EXPERTS = 256;
constexpr int FLASH_ATTN_MAX_SPLITS = 16;  // FlashDecoding split-KV max partitions

// ----------------------------------------------------------------------------
// Tokenizer

typedef struct { int dummy; } Tokenizer;
static std::vector<std::string> vocab;
static std::unordered_map<std::string, int> vocab_map;
static std::vector<std::pair<std::string, std::string>> merge_rules;
static std::vector<std::string> gguf_tokens;
static std::vector<std::string> gguf_merges;

static unsigned int byte_to_unicode[256];
static char unicode_bytes[256][5];
static int byte_to_token_id[256];
static std::unordered_map<std::string, int> unicode_to_byte_map;

static const char* special_tokens[] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"
};
static const int special_token_lens[] = {12, 10, 13, 7, 8, 11, 12};
static constexpr int num_special_tokens = 7;
static int special_token_ids[7] = {-1, -1, -1, -1, -1, -1, -1};
static int im_end_id = -1;
static int endoftext_id = -1;

static void init_byte_unicode_map() {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
            byte_to_unicode[b] = b;
        else
            byte_to_unicode[b] = 256 + n++;
        uint32_t cp = byte_to_unicode[b];
        if (cp < 128) {
            unicode_bytes[b][0] = (char)cp;
            unicode_bytes[b][1] = '\0';
        } else if (cp < 2048) {
            unicode_bytes[b][0] = (char)(0xC0 | (cp >> 6));
            unicode_bytes[b][1] = (char)(0x80 | (cp & 0x3F));
            unicode_bytes[b][2] = '\0';
        } else {
            unicode_bytes[b][0] = (char)(0xE0 | (cp >> 12));
            unicode_bytes[b][1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            unicode_bytes[b][2] = (char)(0x80 | (cp & 0x3F));
            unicode_bytes[b][3] = '\0';
        }
        unicode_to_byte_map[std::string(unicode_bytes[b])] = b;
    }
}

static inline int match_special_token(const char* str, int* match_len) {
    if (str[0] != '<') return -1;  // fast reject for 99%+ of characters
    for (int i = 0; i < num_special_tokens; i++) {
        int len = special_token_lens[i];
        if (special_token_ids[i] != -1 && strncmp(str, special_tokens[i], (size_t)len) == 0) {
            *match_len = len;
            return special_token_ids[i];
        }
    }
    return -1;
}

static char* decode_token_id(int token_id) {
    if (token_id < 0 || token_id >= (int)vocab.size()) return strdup("");
    const char* encoded = vocab[token_id].c_str();
    size_t encoded_len = vocab[token_id].size();
    char* out = (char*)malloc(encoded_len * 4 + 1);
    if (!out) throw std::bad_alloc();
    int rlen = 0;
    std::string key;
    key.reserve(4);
    for (size_t i = 0; i < encoded_len; ) {
        unsigned char c = (unsigned char)encoded[i];
        size_t utf8_len = 1;
        if ((c & 0x80) == 0x00) utf8_len = 1;
        else if ((c & 0xE0) == 0xC0) utf8_len = 2;
        else if ((c & 0xF0) == 0xE0) utf8_len = 3;
        else if ((c & 0xF8) == 0xF0) utf8_len = 4;
        if (i + utf8_len > encoded_len) utf8_len = encoded_len - i;

        key.assign(encoded + i, utf8_len);
        auto it = unicode_to_byte_map.find(key);
        if (it != unicode_to_byte_map.end()) {
            out[rlen++] = (char)it->second;
        } else {
            for (size_t j = 0; j < utf8_len; j++) out[rlen++] = encoded[i + j];
        }
        i += utf8_len;
    }
    out[rlen] = '\0';
    return out;
}

static void build_tokenizer(Tokenizer* t) {
    (void)t;
    if (gguf_tokens.empty() || gguf_merges.empty())
        throw std::runtime_error("GGUF is missing tokenizer metadata");
    vocab = std::move(gguf_tokens);
    vocab_map.reserve(vocab.size() * 2);
    for (int i = 0; i < (int)vocab.size(); ++i) vocab_map.emplace(vocab[i], i);
    merge_rules.reserve(gguf_merges.size());
    for (const std::string& merge : gguf_merges) {
        size_t split = merge.find(' ');
        if (split != std::string::npos)
            merge_rules.emplace_back(merge.substr(0, split), merge.substr(split + 1));
    }
    gguf_merges.clear();
    gguf_merges.shrink_to_fit();
    init_byte_unicode_map();
    for (int b = 0; b < 256; b++) {
        auto it = vocab_map.find(std::string(unicode_bytes[b]));
        byte_to_token_id[b] = (it != vocab_map.end()) ? it->second : -1;
    }
    for (int j = 0; j < (int)vocab.size(); j++) {
        if (vocab[j] == "<|im_end|>") im_end_id = j;
        if (vocab[j] == "<|endoftext|>") endoftext_id = j;
        for (int i = 0; i < num_special_tokens; i++)
            if (vocab[j] == special_tokens[i]) special_token_ids[i] = j;
    }
    fprintf(stderr, "Tokenizer loaded from GGUF: %zu tokens, %zu merges\n",
            vocab.size(), merge_rules.size());
}

static void encode(Tokenizer* t, char* rendered_prompt, int* prompt_tokens, int* num_prompt_tokens, int multi_turn) {
    (void)t; (void)multi_turn;
    if (rendered_prompt == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }
    size_t max_chars = strlen(rendered_prompt);
    if (max_chars == 0) { *num_prompt_tokens = 0; return; }

    static std::unordered_map<uint64_t, int> id_pair_rank;
    static std::vector<int> rank_to_merged_id;
    static bool id_merge_map_built = false;
    if (!id_merge_map_built) {
        id_pair_rank.reserve(merge_rules.size() * 2);
        rank_to_merged_id.assign(merge_rules.size(), -1);
        for (int i = 0; i < (int)merge_rules.size(); i++) {
            const std::string& left = merge_rules[i].first;
            const std::string& right = merge_rules[i].second;
            auto it_l = vocab_map.find(left);
            auto it_r = vocab_map.find(right);
            auto it_m = vocab_map.find(left + right);
            if (it_l != vocab_map.end() && it_r != vocab_map.end() && it_m != vocab_map.end()) {
                uint64_t key = ((uint64_t)(uint32_t)it_l->second << 32) | (uint32_t)it_r->second;
                id_pair_rank[key] = i;
                rank_to_merged_id[i] = it_m->second;
            }
        }
        id_merge_map_built = true;
    }

    struct BPENode { int id; int prev; int next; bool active; bool is_special; };
    std::vector<BPENode> nodes;
    nodes.reserve(max_chars);
    auto make_key = [](int a, int b) -> uint64_t {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    };

    const char* p = rendered_prompt;
    int last = -1;
    while (*p) {
        int match_len = 0;
        int special_id = match_special_token(p, &match_len);
        int new_id;
        bool is_spec;
        if (special_id >= 0) {
            new_id = special_id;
            is_spec = true;
            p += match_len;
        } else {
            unsigned char b = (unsigned char)*p++;
            new_id = byte_to_token_id[b];
            if (new_id < 0) continue;
            is_spec = false;
        }
        int idx = (int)nodes.size();
        nodes.push_back({new_id, last, -1, true, is_spec});
        if (last >= 0) nodes[last].next = idx;
        last = idx;
    }
    if (nodes.empty()) { *num_prompt_tokens = 0; return; }

    auto pair_rank = [&](int left_pos) -> int {
        if (left_pos < 0 || !nodes[left_pos].active) return INT_MAX;
        int rp = nodes[left_pos].next;
        if (rp < 0 || !nodes[rp].active) return INT_MAX;
        if (nodes[left_pos].is_special || nodes[rp].is_special) return INT_MAX;
        auto it = id_pair_rank.find(make_key(nodes[left_pos].id, nodes[rp].id));
        return (it == id_pair_rank.end()) ? INT_MAX : it->second;
    };

    using PQEntry = std::pair<int, int>;
    std::priority_queue<PQEntry, std::vector<PQEntry>, std::greater<PQEntry>> pq;
    for (int i = 0; i < (int)nodes.size(); i++) {
        int r = pair_rank(i);
        if (r != INT_MAX) pq.push(PQEntry(r, i));
    }
    while (!pq.empty()) {
        PQEntry top = pq.top();
        pq.pop();
        int rank = top.first, pos = top.second;
        if (!nodes[pos].active) continue;
        int rp = nodes[pos].next;
        if (rp < 0 || !nodes[rp].active) continue;
        if (nodes[pos].is_special || nodes[rp].is_special) continue;
        auto it = id_pair_rank.find(make_key(nodes[pos].id, nodes[rp].id));
        if (it == id_pair_rank.end() || it->second != rank) continue;
        nodes[pos].id = rank_to_merged_id[rank];
        nodes[rp].active = false;
        int after = nodes[rp].next;
        nodes[pos].next = after;
        if (after >= 0) nodes[after].prev = pos;
        int r = pair_rank(pos);
        if (r != INT_MAX) pq.push(PQEntry(r, pos));
        int pp = nodes[pos].prev;
        if (pp >= 0) {
            int pr = pair_rank(pp);
            if (pr != INT_MAX) pq.push(PQEntry(pr, pp));
        }
    }
    int count = 0;
    for (int i = 0; i >= 0 && i < (int)nodes.size(); i = nodes[i].next)
        if (nodes[i].active) prompt_tokens[count++] = nodes[i].id;
    *num_prompt_tokens = count;
}

// ----------------------------------------------------------------------------
// Vulkan Compute Wrapper

struct VulkanBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize descriptorOffset = 0;
    VkDeviceSize descriptorRange = 0;
    VkMemoryPropertyFlags properties = 0;
    bool owns = true;
    void* host_import_allocation = nullptr;
};

enum {
    PS_EMBED = 0, PS_HC_ATTN, PS_MIXER, PS_HC_MID, PS_ROUTER, PS_EXPERTS, PS_EXPERTS_HOST,
    PS_FINISH, PS_HEAD, PS_LOGITS, PS_SAMPLE, PS_SECTION_COUNT
};

static std::string vk_result_name36(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "SUCCESS";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_MEMORY_MAP_FAILED: return "MEMORY_MAP_FAILED";
        case VK_ERROR_TOO_MANY_OBJECTS: return "TOO_MANY_OBJECTS";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_FRAGMENTATION: return "FRAGMENTATION";
        case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
        default: { char b[32]; snprintf(b, sizeof(b), "VkResult %d", (int)r); return b; }
    }
}

class VulkanCompute {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkDescriptorPool globalDescPool = VK_NULL_HANDLE;
    VkPhysicalDeviceSubgroupProperties subgroupProperties{};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT subgroupSizeControlProperties{};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT externalHostProperties{};
    PFN_vkGetMemoryHostPointerPropertiesEXT getHostPointerProperties = nullptr;
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    bool memoryBudgetAvailable = false;

    // Deferred / router readback state
    VkFence deferFence = VK_NULL_HANDLE;
    VkCommandBuffer deferCmdBuf = VK_NULL_HANDLE;
    VkCommandPool routerCmdPool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> routerCmdBufs;
    std::vector<VkFence> routerFences;
    VulkanBuffer deferResult;
    bool deferPending = false;
    bool routerPending = false;
    uint32_t routerPendingFence = 0;
    uint32_t routerPendingOff = 0;
    size_t routerCursor = 0;
    size_t routerRingSize = 0;
    bool overlapDisabled = false;

    VkDeviceSize deviceLocalBytes = 0;
    bool hostQueryReset = false;
    float timestampPeriod = 1.0f;
    uint32_t timestampValidBits = 0;

    // Profiler / kernel trace
    bool profiling = false;
    VkQueryPool profilePool = VK_NULL_HANDLE;
    static const int PROFILE_MAX_MARKS = 4096;
    int profileCursor = 0;
    uint8_t ps_ids[PROFILE_MAX_MARKS] = {};
    double ps_ns[PS_SECTION_COUNT] = {};
    uint64_t ps_hits[PS_SECTION_COUNT] = {};

    static const int KT_MAX = PROFILE_MAX_MARKS / 2;
    static const uint8_t KT_ID_START = 254, KT_ID_END = 255;
    int ktraceLevel = 0;
    int ktraceCursor = 0;
    uint64_t ktraceDropped = 0;
    int ktraceMarkIdx[KT_MAX] = {};
    uint32_t ktraceSerial[KT_MAX] = {};
    uint32_t ktraceGx[KT_MAX] = {}, ktraceGy[KT_MAX] = {}, ktraceGz[KT_MAX] = {};
    char ktraceName[KT_MAX][48] = {};
    uint64_t ktraceSubmitCount = 0;
    double ktAggNs[256] = {}, ktAggGap[256] = {};
    uint64_t ktAggCalls[256] = {};
    uint32_t ktAggLastGx[256] = {};
    char ktAggName[256][48] = {};

    // Sticky command-buffer bind cache (layout-aware to avoid spec violations)
    VkPipeline lastBoundPipeline = VK_NULL_HANDLE;
    VkPipelineLayout lastBoundLayout = VK_NULL_HANDLE;
    VkDescriptorSet lastBoundSet = VK_NULL_HANDLE;
    uint32_t lastPcSize = 0;
    uint8_t lastPc[128] = {};

    VkDeviceSize minStorageBufferOffsetAlignment = 1;
    bool externalHostSupported = false;
    bool isPolaris = false;
    bool forceSubgroup32 = false;
    bool useGlobalBarriers = false;
    bool recording = false;
    uint32_t matmulRowsPerWorkgroup = 32;

    uint64_t statDispatches = 0;
    uint64_t statBarriers = 0;
    uint64_t statSubmits = 0;
    uint64_t statPreRouterSubmits = 0;
    uint64_t statRouterReadbacks = 0;
    double lastSubmitMs = 0.0;
    double lastWaitMs = 0.0;
    size_t deviceLayerCount = 0;
    void set_router_ring_size(size_t n) { routerRingSize = n; }

    // Debug knobs
    int stepDebugMode = 0;
    bool stepDebugArmed = false;
    uint64_t stepSerial = 0;
    uint64_t stepTokensDone = 0;
    uint64_t stepTokenLimit = 1;
    uint64_t dispatchSerial = 0;
    bool traceDispatch = false;
    bool zeroInit = false;
    uint32_t pipelineCounter = 0;

    shaderc::Compiler compiler;
    shaderc::CompileOptions options;

    struct Pipeline {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
        uint32_t numBindings = 0;
        uint32_t pcSize = 0;
        uint32_t serial = 0;
        char debugName[64] = "unnamed";
        void set_name(const char* name, int index) {
            if (index >= 0) snprintf(debugName, sizeof(debugName), "%s[%d]", name, index);
            else snprintf(debugName, sizeof(debugName), "%s", name);
        }
    };

    struct DescriptorKey {
        uint64_t layout = 0;
        std::array<uint64_t, 8> buffers{};
        std::array<uint64_t, 8> offsets{};
        std::array<uint64_t, 8> ranges{};
        uint32_t count = 0;
        bool operator==(const DescriptorKey& other) const {
            return layout == other.layout && count == other.count &&
                   buffers == other.buffers && offsets == other.offsets && ranges == other.ranges;
        }
    };
    struct DescriptorKeyHash {
        size_t operator()(const DescriptorKey& key) const {
            size_t h = std::hash<uint64_t>{}(key.layout);
            h ^= std::hash<uint32_t>{}(key.count) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            for (uint32_t i = 0; i < key.count; ++i) {
                h ^= std::hash<uint64_t>{}(key.buffers[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(key.offsets[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(key.ranges[i])  + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            }
            return h;
        }
    };
    std::unordered_map<DescriptorKey, VkDescriptorSet, DescriptorKeyHash> descriptorCache;

    template <typename T>
    static uint64_t handle_key(T handle) {
        uint64_t value = 0;
        static_assert(sizeof(T) <= sizeof(value), "Vulkan handle too large");
        memcpy(&value, &handle, sizeof(T));
        return value;
    }
    static void check(VkResult result, const char* what) {
        if (result != VK_SUCCESS)
            throw std::runtime_error(std::string(what) + " failed with " + vk_result_name36(result));
    }
    static void check_vk(VkResult result, const char* what) { check(result, what); }

    void init(int requestedDevice = -1) {
        options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
        if (getenv("QWEN36_SHADER_O0")) options.SetOptimizationLevel(shaderc_optimization_level_zero);  // DEBUG (gemmq_debug.patch)
        const char* globalBarrierEnv = getenv("QWEN_VK_GLOBAL_BARRIERS");
        useGlobalBarriers = !(globalBarrierEnv && atoi(globalBarrierEnv) == 0);
        const char* profileEnv = getenv("QWEN36_PROFILE");
        profiling = profileEnv && atoi(profileEnv) != 0;
        const char* ktraceEnv = getenv("QWEN36_KERNEL_TRACE");
        ktraceLevel = ktraceEnv ? std::max(0, std::min(2, atoi(ktraceEnv))) : 0;
        if (ktraceLevel && !profileEnv) profiling = true;

        if (const char* env = getenv("QWEN36_STEP_DEBUG")) {
            stepDebugMode = atoi(env);
            if (stepDebugMode < 0 || stepDebugMode > 2) stepDebugMode = 0;
        }
        if (stepDebugMode == 2) stepDebugArmed = true;
        if (const char* env = getenv("QWEN36_STEP_TOKENS")) {
            char* end = nullptr;
            long parsed = strtol(env, &end, 10);
            if (!end || *end != '\0' || parsed < 1)
                throw std::runtime_error("QWEN36_STEP_TOKENS must be a positive integer");
            stepTokenLimit = (uint64_t)parsed;
        }
        traceDispatch = getenv("QWEN36_TRACE_DISPATCH") != nullptr;
        zeroInit = getenv("QWEN36_ZERO_INIT") != nullptr;

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;
        check(vkCreateInstance(&createInfo, nullptr, &instance), "vkCreateInstance");

        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
        if (deviceCount == 0) throw std::runtime_error("No Vulkan devices found");
        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

        std::vector<VkPhysicalDevice> selectableDevices;
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                selectableDevices.push_back(candidate);
        }
        if (selectableDevices.empty()) selectableDevices = devices;

        if (requestedDevice < 0) {
            if (const char* env = getenv("QWEN_VK_DEVICE")) {
                char* end = nullptr;
                long parsed = strtol(env, &end, 10);
                if (!end || *end != '\0' || parsed < 0 || parsed > INT_MAX)
                    throw std::runtime_error("QWEN_VK_DEVICE must be a non-negative integer");
                requestedDevice = (int)parsed;
            } else {
                requestedDevice = 0;
            }
        }
        fprintf(stderr, "Vulkan selectable devices (%zu):\n", selectableDevices.size());
        for (size_t i = 0; i < selectableDevices.size(); ++i) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(selectableDevices[i], &props);
            fprintf(stderr, "  [%zu] %s%s\n", i, props.deviceName,
                    (int)i == requestedDevice ? "  <selected>" : "");
        }
        if (requestedDevice >= (int)selectableDevices.size())
            throw std::runtime_error("requested Vulkan GPU index out of range");

        physicalDevice = selectableDevices[(size_t)requestedDevice];
        VkPhysicalDeviceProperties selectedProperties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &selectedProperties);
        fprintf(stderr, "Vulkan device %d: %s\n", requestedDevice, selectedProperties.deviceName);

        // Fixed Polaris/GCN4 PCI ID detection (previous nibble mask was always false)
        {
            const uint32_t devId = selectedProperties.deviceID & 0xFFFFu;
            const bool polarisId =
                (devId >= 0x67C0u && devId <= 0x67FFu) ||   // Polaris 10/11/20/21/30 (RX 460-590)
                (devId >= 0x6980u && devId <= 0x699Fu) ||   // Polaris 12 (RX 540/550)
                (devId == 0x6FDFu);                         // RX 580 2048SP
            isPolaris = (selectedProperties.vendorID == 0x1002u) && polarisId;
            if (isPolaris) {
                fprintf(stderr, "Polaris GPU (vendor 0x1002, device 0x%04x): host-direct experts disabled by default (QWEN_VK_FORCE_HOST_EXPERTS=1 overrides).\n",
                        devId);
            }
        }

        uint32_t extensionCount = 0;
        check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr),
              "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(extensionCount);
        check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, extensions.data()),
              "vkEnumerateDeviceExtensionProperties");

        bool hasSubgroupSizeControl = false;
        externalHostSupported = false;
        bool hasMemoryBudget = false;
        for (const VkExtensionProperties& ext : extensions) {
            if (strcmp(ext.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) hasSubgroupSizeControl = true;
            if (strcmp(ext.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) externalHostSupported = true;
            if (strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) hasMemoryBudget = true;
            if (strcmp(ext.extensionName, VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME) == 0) hostQueryReset = true;
        }
        {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            props2.pNext = hasMemoryBudget ? &budget : nullptr;
            vkGetPhysicalDeviceMemoryProperties2(physicalDevice, &props2);
            memoryProperties = props2.memoryProperties;
            memoryBudgetAvailable = hasMemoryBudget;
        }

        subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        subgroupSizeControlProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
        externalHostProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        subgroupProperties.pNext = hasSubgroupSizeControl
            ? static_cast<void*>(&subgroupSizeControlProperties)
            : (externalHostSupported ? static_cast<void*>(&externalHostProperties) : nullptr);
        if (hasSubgroupSizeControl && externalHostSupported)
            subgroupSizeControlProperties.pNext = &externalHostProperties;

        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &subgroupProperties;
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
        minStorageBufferOffsetAlignment = properties2.properties.limits.minStorageBufferOffsetAlignment;

        if ((subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
            (subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0 ||
            subgroupProperties.subgroupSize == 0 || subgroupProperties.subgroupSize > 256) {
            throw std::runtime_error("Compute subgroup arithmetic is required");
        }

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT subgroupSizeControlFeatures{};
        subgroupSizeControlFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        if (hasSubgroupSizeControl) {
            VkPhysicalDeviceFeatures2 features2{};
            features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features2.pNext = &subgroupSizeControlFeatures;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);
            forceSubgroup32 = subgroupSizeControlFeatures.subgroupSizeControl &&
                              subgroupSizeControlProperties.minSubgroupSize <= 32 &&
                              subgroupSizeControlProperties.maxSubgroupSize >= 32 &&
                              (subgroupSizeControlProperties.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        }
        const char* subgroupEnv = getenv("QWEN_VK_Q4_SUBGROUP");
        if (subgroupEnv && strcmp(subgroupEnv, "default") == 0) forceSubgroup32 = false;
        uint32_t q4SubgroupSize = forceSubgroup32 ? 32u : subgroupProperties.subgroupSize;
        matmulRowsPerWorkgroup = (256u / q4SubgroupSize) * 4u;
        if (matmulRowsPerWorkgroup == 0) throw std::runtime_error("Invalid compute subgroup size");

        fprintf(stderr, "Vulkan default subgroup: %u; active subgroup: %u; rows/WG(blk4): %u\n",
                subgroupProperties.subgroupSize, q4SubgroupSize, matmulRowsPerWorkgroup);
        fprintf(stderr, "Vulkan compute barriers: %s\n",
                useGlobalBarriers ? "global" : "resource-scoped");

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());
        queueFamily = UINT32_MAX;
        for (uint32_t i = 0; i < queueFamilyCount; i++) {
            if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }
        }
        if (queueFamily == UINT32_MAX) throw std::runtime_error("No compute queue family found");

        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCreateInfo{};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = queueFamily;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;

        VkDeviceCreateInfo deviceCreateInfo{};
        deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceCreateInfo.queueCreateInfoCount = 1;
        deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT enabledSubgroupSizeControl{};
        const char* enabledExtensions[4] = {};
        uint32_t enabledExtensionCount = 0;
        if (forceSubgroup32) {
            enabledSubgroupSizeControl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
            enabledSubgroupSizeControl.subgroupSizeControl = VK_TRUE;
            deviceCreateInfo.pNext = &enabledSubgroupSizeControl;
            enabledExtensions[enabledExtensionCount++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
        }
        if (externalHostSupported) enabledExtensions[enabledExtensionCount++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        if (hostQueryReset) enabledExtensions[enabledExtensionCount++] = VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME;
        deviceCreateInfo.enabledExtensionCount = enabledExtensionCount;
        deviceCreateInfo.ppEnabledExtensionNames = enabledExtensionCount ? enabledExtensions : nullptr;
        check(vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device), "vkCreateDevice");

        if (externalHostSupported) {
            getHostPointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
            externalHostSupported = getHostPointerProperties != nullptr;
        }
        vkGetDeviceQueue(device, queueFamily, 0, &queue);
        timestampValidBits = queueFamilies[queueFamily].timestampValidBits;
        timestampPeriod = selectedProperties.limits.timestampPeriod;

        if (profiling) {
            if (!timestampValidBits || !hostQueryReset) {
                fprintf(stderr, "QWEN36_PROFILE=1 unavailable (timestamps or host_query_reset missing); disabled.\n");
                profiling = false;
                ktraceLevel = 0;
            } else {
                VkQueryPoolCreateInfo poolInfo{};
                poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
                poolInfo.queryCount = PROFILE_MAX_MARKS;
                check(vkCreateQueryPool(device, &poolInfo, nullptr, &profilePool), "vkCreateQueryPool");
                vkResetQueryPool(device, profilePool, 0, PROFILE_MAX_MARKS);
            }
        }

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queueFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = cmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &allocInfo, &cmdBuf), "vkAllocateCommandBuffers");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 100000;
        VkDescriptorPoolCreateInfo descPoolInfo{};
        descPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        descPoolInfo.poolSizeCount = 1;
        descPoolInfo.pPoolSizes = &poolSize;
        descPoolInfo.maxSets = 20000;
        check(vkCreateDescriptorPool(device, &descPoolInfo, nullptr, &globalDescPool), "vkCreateDescriptorPool");
    }

    VulkanBuffer create_buffer(VkDeviceSize size, VkMemoryPropertyFlags properties) {
        VulkanBuffer buf;
        buf.size = (size + 3) & ~3;
        buf.descriptorRange = buf.size;
        buf.properties = properties;
        if (buf.size == 0) return buf;
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = buf.size;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bufferInfo, nullptr, &buf.handle), "vkCreateBuffer");
        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(device, buf.handle, &memRequirements);
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);
        check(vkAllocateMemory(device, &allocInfo, nullptr, &buf.memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, buf.handle, buf.memory, 0), "vkBindBufferMemory");
        if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            check(vkMapMemory(device, buf.memory, 0, buf.size, 0, &buf.mapped), "vkMapMemory");
        if (zeroInit) {
            if (buf.mapped) {
                memset(buf.mapped, 0, (size_t)buf.size);
            } else if (!recording) {
                begin_commands();
                vkCmdFillBuffer(cmdBuf, buf.handle, 0, buf.size, 0);
                VkMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
                end_commands();
                submit_and_wait();
            }
        }
        if (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) deviceLocalBytes += buf.size;
        return buf;
    }

    VulkanBuffer create_device_buffer(VkDeviceSize size) {
        return create_buffer(size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    VulkanBuffer create_host_buffer(VkDeviceSize size) {
        return create_buffer(size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    VulkanBuffer create_gtt_buffer(VkDeviceSize size) {
        VulkanBuffer buf;
        buf.size = (size + 3) & ~3;
        buf.descriptorRange = buf.size;
        buf.properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (getenv("QWEN36_CPU_MISS") && atoi(getenv("QWEN36_CPU_MISS")) != 0)
            buf.properties |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (buf.size == 0) return buf;
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = buf.size;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bufferInfo, nullptr, &buf.handle), "vkCreateBuffer(gtt)");
        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(device, buf.handle, &memRequirements);
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        try {
            // Prefer non-cached WC GTT (fast GPU PCIe reads + sequential memcpy) and strictly exclude VRAM
            const bool cpu_miss = (getenv("QWEN36_CPU_MISS") && atoi(getenv("QWEN36_CPU_MISS")) != 0);
            allocInfo.memoryTypeIndex = findMemoryTypeExcluding(
                memRequirements.memoryTypeBits,
                buf.properties,
                cpu_miss ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
        } catch (...) {
            try {
                allocInfo.memoryTypeIndex = findMemoryTypeExcluding(
                    memRequirements.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            } catch (...) {
                vkDestroyBuffer(device, buf.handle, nullptr);
                throw;
            }
        }
        VkResult r = vkAllocateMemory(device, &allocInfo, nullptr, &buf.memory);
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(device, buf.handle, nullptr);
            check(r, "vkAllocateMemory(gtt)");
        }
        r = vkBindBufferMemory(device, buf.handle, buf.memory, 0);
        if (r != VK_SUCCESS) {
            vkFreeMemory(device, buf.memory, nullptr);
            vkDestroyBuffer(device, buf.handle, nullptr);
            check(r, "vkBindBufferMemory(gtt)");
        }
        r = vkMapMemory(device, buf.memory, 0, buf.size, 0, &buf.mapped);
        if (r != VK_SUCCESS) {
            vkFreeMemory(device, buf.memory, nullptr);
            vkDestroyBuffer(device, buf.handle, nullptr);
            check(r, "vkMapMemory(gtt)");
        }
        return buf;
    }
    VulkanBuffer create_readback_buffer(VkDeviceSize size) {
        try {
            return create_buffer(size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        } catch (...) {
            return create_host_buffer(size);
        }
    }

    VulkanBuffer create_external_host_buffer(void* pointer, VkDeviceSize size,
                                             const char* label = "host range", bool foreign = false) {
        if (!externalHostSupported) throw std::runtime_error("VK_EXT_external_memory_host is unavailable");
        const VkDeviceSize importAlignment = externalHostProperties.minImportedHostPointerAlignment;
        if ((reinterpret_cast<uintptr_t>(pointer) % importAlignment) != 0)
            throw std::runtime_error(std::string(label) + " address is not aligned");
        if (size == 0 || size % importAlignment != 0)
            throw std::runtime_error(std::string(label) + " size is not a multiple of alignment");

        const VkExternalMemoryHandleTypeFlagBits foreignHandles[] = {
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
        };
        const VkExternalMemoryHandleTypeFlagBits ownedHandles[] = {
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
        };
        const char* foreignNames[] = {"HOST_MAPPED_FOREIGN_MEMORY"};
        const char* ownedNames[] = {"HOST_ALLOCATION", "HOST_MAPPED_FOREIGN_MEMORY"};
        const VkExternalMemoryHandleTypeFlagBits* handleTypes = foreign ? foreignHandles : ownedHandles;
        const char* const* handleNames = foreign ? foreignNames : ownedNames;
        const int handleCount = foreign ? 1 : 2;
        std::string failures;
        for (int attempt = 0; attempt < handleCount; ++attempt) {
            const VkExternalMemoryHandleTypeFlagBits handleType = handleTypes[attempt];
            VkMemoryHostPointerPropertiesEXT hostProps{};
            hostProps.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            VkResult result = getHostPointerProperties(device, handleType, pointer, &hostProps);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": getHostPointerProperties failed; ";
                continue;
            }
            VulkanBuffer buf;
            buf.size = size;
            buf.descriptorRange = size;
            VkExternalMemoryBufferCreateInfo externalInfo{};
            externalInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            externalInfo.handleTypes = handleType;
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.pNext = &externalInfo;
            bufferInfo.size = size;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            result = vkCreateBuffer(device, &bufferInfo, nullptr, &buf.handle);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": vkCreateBuffer failed; ";
                continue;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, buf.handle, &req);
            uint32_t compatible = req.memoryTypeBits & hostProps.memoryTypeBits;
            if (compatible == 0 || req.size > size || req.size % importAlignment != 0) {
                failures += std::string(handleNames[attempt]) + ": requirements incompatible; ";
                vkDestroyBuffer(device, buf.handle, nullptr);
                continue;
            }
            uint32_t memoryType = UINT32_MAX;
            for (uint32_t i = 0; i < 32; ++i)
                if (compatible & (1u << i)) { memoryType = i; break; }
            if (memoryType == UINT32_MAX) {
                vkDestroyBuffer(device, buf.handle, nullptr);
                failures += std::string(handleNames[attempt]) + ": no common memory type; ";
                continue;
            }
            VkImportMemoryHostPointerInfoEXT importInfo{};
            importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            importInfo.handleType = handleType;
            importInfo.pHostPointer = pointer;
            VkMemoryAllocateInfo alloc{};
            alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            alloc.pNext = &importInfo;
            alloc.allocationSize = req.size;
            alloc.memoryTypeIndex = memoryType;
            result = vkAllocateMemory(device, &alloc, nullptr, &buf.memory);
            if (result != VK_SUCCESS) {
                vkDestroyBuffer(device, buf.handle, nullptr);
                failures += std::string(handleNames[attempt]) + ": vkAllocateMemory failed (" + vk_result_name36(result) + "); ";
                continue;
            }
            result = vkBindBufferMemory(device, buf.handle, buf.memory, 0);
            if (result != VK_SUCCESS) {
                vkFreeMemory(device, buf.memory, nullptr);
                vkDestroyBuffer(device, buf.handle, nullptr);
                failures += std::string(handleNames[attempt]) + ": vkBindBufferMemory failed (" + vk_result_name36(result) + "); ";
                continue;
            }
            return buf;
        }
        throw std::runtime_error(std::string(label) + " import failed: " + failures);
    }

    VulkanBuffer descriptor_view(const VulkanBuffer& parent, VkDeviceSize offset, VkDeviceSize range) const {
        VulkanBuffer view;
        VkDeviceSize align = std::max<VkDeviceSize>(1, minStorageBufferOffsetAlignment);
        VkDeviceSize aligned = offset - offset % align;
        view.handle = parent.handle;
        view.size = range + (offset - aligned);
        view.descriptorOffset = aligned;
        view.descriptorRange = view.size;
        view.owns = false;
        return view;
    }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1u << i)) &&
                (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties)
                return i;
        }
        throw std::runtime_error("Failed to find suitable memory type");
    }
    uint32_t findMemoryTypeExcluding(uint32_t typeFilter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags forbidden) {
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = memoryProperties.memoryTypes[i].propertyFlags;
            if ((typeFilter & (1u << i)) && (f & required) == required && (f & forbidden) == 0)
                return i;
        }
        throw std::runtime_error("Failed to find suitable non-VRAM host memory type");
    }

    void destroy_buffer(VulkanBuffer& buf) {
        if (!buf.owns) { buf = {}; return; }
        if (buf.mapped) vkUnmapMemory(device, buf.memory);
        if (buf.handle) vkDestroyBuffer(device, buf.handle, nullptr);
        if (buf.memory) vkFreeMemory(device, buf.memory, nullptr);
        if (buf.host_import_allocation) free(buf.host_import_allocation);
        if ((buf.properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && buf.size)
            deviceLocalBytes = deviceLocalBytes > buf.size ? deviceLocalBytes - buf.size : 0;
        buf = {};
    }

    void upload_buffer(VulkanBuffer& destination, const void* source, VkDeviceSize bytes, VkDeviceSize destinationOffset = 0) {
        if (destinationOffset + bytes > destination.size)
            throw std::runtime_error("upload_buffer range exceeds destination");
        VulkanBuffer staging = create_host_buffer(bytes);
        memcpy(staging.mapped, source, (size_t)bytes);
        upload_staging_buffer(destination, staging, bytes, destinationOffset);
        destroy_buffer(staging);
    }

    void upload_staging_buffer(VulkanBuffer& destination, VulkanBuffer& staging, VkDeviceSize bytes, VkDeviceSize destinationOffset = 0) {
        if (!staging.mapped || !(staging.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            throw std::runtime_error("upload_staging_buffer requires a mapped host buffer");
        if (bytes > staging.size || destinationOffset + bytes > destination.size)
            throw std::runtime_error("upload_staging_buffer range exceeds a buffer");
        if (recording)
            throw std::runtime_error("upload_staging_buffer() called while recording");
        begin_commands();
        VkBufferCopy copy{};
        copy.dstOffset = destinationOffset;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, staging.handle, destination.handle, 1, &copy);
        VkMemoryBarrier toCompute{};
        toCompute.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toCompute.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toCompute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &toCompute, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
    }

    void download_buffer(VulkanBuffer& source, void* destination, VkDeviceSize bytes, VkDeviceSize sourceOffset = 0) {
        if (sourceOffset + bytes > source.size)
            throw std::runtime_error("download_buffer range exceeds source");
        if (recording)
            throw std::runtime_error("download_buffer() called while recording");
        VulkanBuffer staging = create_readback_buffer(bytes);
        begin_commands();
        VkMemoryBarrier beforeCopy{};
        beforeCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        beforeCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        beforeCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &beforeCopy, 0, nullptr, 0, nullptr);
        VkBufferCopy copy{};
        copy.srcOffset = sourceOffset;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, source.handle, staging.handle, 1, &copy);
        VkMemoryBarrier toHost{};
        toHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
        memcpy(destination, staging.mapped, (size_t)bytes);
        destroy_buffer(staging);
    }

    void clear_buffer(VulkanBuffer& destination) {
        if (!destination.handle) return;
        if (recording) throw std::runtime_error("clear_buffer() called while recording");
        begin_commands();
        vkCmdFillBuffer(cmdBuf, destination.handle, 0, destination.size, 0);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
    }

    Pipeline create_pipeline_spv(const std::vector<uint32_t>& spirv, uint32_t pcSize, uint32_t numBindings,
                                 uint32_t requiredSubgroupSize = 0, const char* debugName = nullptr, int debugIndex = -1) {
        Pipeline pipe;
        pipe.numBindings = numBindings;
        pipe.pcSize = pcSize;
        pipe.serial = ++pipelineCounter;
        if (debugName) pipe.set_name(debugName, debugIndex);
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = spirv.size() * sizeof(uint32_t);
        createInfo.pCode = spirv.data();
        VkShaderModule shaderModule = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule), "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> bindings(numBindings);
        for (uint32_t i = 0; i < numBindings; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = numBindings;
        layoutInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &pipe.descLayout), "vkCreateDescriptorSetLayout");

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.size = pcSize;
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &pipe.descLayout;
        if (pcSize > 0) {
            pipelineLayoutInfo.pushConstantRangeCount = 1;
            pipelineLayoutInfo.pPushConstantRanges = &pushRange;
        }
        check(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipe.layout), "vkCreatePipelineLayout");

        VkPipelineShaderStageCreateInfo shaderStage{};
        shaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        shaderStage.module = shaderModule;
        shaderStage.pName = "main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT requiredSubgroup{};
        if (requiredSubgroupSize != 0) {
            requiredSubgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            requiredSubgroup.requiredSubgroupSize = requiredSubgroupSize;
            shaderStage.pNext = &requiredSubgroup;
        }
        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = shaderStage;
        pipelineInfo.layout = pipe.layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipe.pipeline),
              "vkCreateComputePipelines");
        vkDestroyShaderModule(device, shaderModule, nullptr);
        return pipe;
    }

    void destroy_pipeline(Pipeline& pipe) {
        if (pipe.pipeline) vkDestroyPipeline(device, pipe.pipeline, nullptr);
        if (pipe.layout) vkDestroyPipelineLayout(device, pipe.layout, nullptr);
        if (pipe.descLayout) vkDestroyDescriptorSetLayout(device, pipe.descLayout, nullptr);
        pipe = {};
    }

    VkDeviceSize free_device_local_estimate() {
        if (memoryBudgetAvailable) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            props2.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(physicalDevice, &props2);
            VkDeviceSize freeTotal = 0;
            for (uint32_t h = 0; h < props2.memoryProperties.memoryHeapCount; ++h) {
                if (props2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    freeTotal += (budget.heapBudget[h] > budget.heapUsage[h])
                        ? (budget.heapBudget[h] - budget.heapUsage[h]) : 0;
                }
            }
            return freeTotal;
        }
        VkDeviceSize total = 0;
        for (uint32_t h = 0; h < memoryProperties.memoryHeapCount; ++h)
            if (memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total += memoryProperties.memoryHeaps[h].size;
        return total > deviceLocalBytes ? total - deviceLocalBytes : 0;
    }

    VkDeviceSize device_local_total() const {
        VkDeviceSize total = 0;
        for (uint32_t h = 0; h < memoryProperties.memoryHeapCount; ++h)
            if (memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total += memoryProperties.memoryHeaps[h].size;
        return total;
    }

    void begin_commands() {
        check(vkResetCommandBuffer(cmdBuf, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmdBuf, &beginInfo), "vkBeginCommandBuffer");
        recording = true;
        lastBoundPipeline = VK_NULL_HANDLE;
        lastBoundLayout = VK_NULL_HANDLE;
        lastBoundSet = VK_NULL_HANDLE;
        lastPcSize = 0;
    }

    VkDescriptorSet get_descriptor_set(Pipeline& pipe, std::initializer_list<VulkanBuffer*> buffers) {
        if (buffers.size() != pipe.numBindings)
            throw std::runtime_error(std::string("Descriptor count mismatch for ") + pipe.debugName);
        if (buffers.size() > 8)
            throw std::runtime_error("Descriptor buffer count exceeds fixed cache key capacity");
        DescriptorKey key;
        key.layout = handle_key(pipe.descLayout);
        key.count = (uint32_t)buffers.size();
        uint32_t keyIndex = 0;
        for (VulkanBuffer* buffer : buffers) {
            key.buffers[keyIndex] = handle_key(buffer->handle);
            key.offsets[keyIndex] = buffer->descriptorOffset;
            key.ranges[keyIndex] = buffer->descriptorRange ? buffer->descriptorRange : buffer->size;
            ++keyIndex;
        }
        auto found = descriptorCache.find(key);
        if (found != descriptorCache.end()) return found->second;

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = globalDescPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &pipe.descLayout;
        VkDescriptorSet descSet = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(device, &allocInfo, &descSet), "vkAllocateDescriptorSets");

        std::array<VkDescriptorBufferInfo, 8> bufferInfos{};
        std::array<VkWriteDescriptorSet, 8> writes{};
        size_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            bufferInfos[i].buffer = buffer->handle;
            bufferInfos[i].offset = buffer->descriptorOffset;
            bufferInfos[i].range = buffer->descriptorRange ? buffer->descriptorRange : buffer->size;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descSet;
            writes[i].dstBinding = (uint32_t)i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bufferInfos[i];
            ++i;
        }
        vkUpdateDescriptorSets(device, (uint32_t)buffers.size(), writes.data(), 0, nullptr);
        descriptorCache.emplace(key, descSet);
        return descSet;
    }

    // Zero-hash fast dispatch path for pre-cached per-layer descriptor sets.
    inline void dispatch_ds(Pipeline& pipe, VkDescriptorSet descSet,
                            const void* pushConstants, uint32_t pcSize,
                            uint32_t gx, uint32_t gy, uint32_t gz) {
        if (pipe.pipeline != lastBoundPipeline) {
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            lastBoundPipeline = pipe.pipeline;
        }
        if (pipe.layout != lastBoundLayout) {
            lastBoundLayout = pipe.layout;
            lastBoundSet = VK_NULL_HANDLE;
            lastPcSize = 0;
        }
        if (descSet != lastBoundSet) {
            vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &descSet, 0, nullptr);
            lastBoundSet = descSet;
        }
        if (pcSize > 0 && (pcSize != lastPcSize || memcmp(pushConstants, lastPc, pcSize) != 0)) {
            vkCmdPushConstants(cmdBuf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pushConstants);
            memcpy(lastPc, pushConstants, pcSize);
            lastPcSize = pcSize;
        }

        const bool kt = ktraceLevel && recording && profileCursor + 1 < PROFILE_MAX_MARKS && ktraceCursor < KT_MAX;
        if (kt) {
            vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profilePool, (uint32_t)profileCursor);
            ps_ids[profileCursor] = KT_ID_START;
            ktraceMarkIdx[ktraceCursor] = profileCursor;
            ktraceSerial[ktraceCursor] = pipe.serial;
            ktraceGx[ktraceCursor] = gx; ktraceGy[ktraceCursor] = gy; ktraceGz[ktraceCursor] = gz;
            snprintf(ktraceName[ktraceCursor], sizeof(ktraceName[0]), "%.47s", pipe.debugName);
            ++ktraceCursor;
            ++profileCursor;
        } else if (ktraceLevel && recording) {
            ++ktraceDropped;
        }

        vkCmdDispatch(cmdBuf, gx, gy, gz);

        if (kt) {
            vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profilePool, (uint32_t)profileCursor);
            ps_ids[profileCursor] = KT_ID_END;
            ++profileCursor;
        }
        ++statDispatches;
        ++dispatchSerial;

        if (traceDispatch) {
            fprintf(stderr, "[disp %llu] #%u %s grid=(%u,%u,%u)\n",
                    (unsigned long long)dispatchSerial, pipe.serial, pipe.debugName, gx, gy, gz);
        }
        if (stepDebugArmed) {
            ++stepSerial;
            fprintf(stderr, "[step %llu] #%u %s grid=(%u,%u,%u)\n",
                    (unsigned long long)stepSerial, pipe.serial, pipe.debugName, gx, gy, gz);
            fflush(stderr);
            end_commands();
            auto stepT0 = std::chrono::steady_clock::now();
            submit_and_wait(pipe.debugName);
            double stepMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - stepT0).count();
            fprintf(stderr, "[step %llu] #%u %s ok %.2f ms\n",
                    (unsigned long long)stepSerial, pipe.serial, pipe.debugName, stepMs);
            begin_commands();
        }
    }

    void dispatch(Pipeline& pipe, std::initializer_list<VulkanBuffer*> buffers,
                  const void* pushConstants, uint32_t pcSize,
                  uint32_t gx, uint32_t gy, uint32_t gz) {
        if (pcSize != pipe.pcSize)
            throw std::runtime_error(std::string("Push constant size mismatch for ") + pipe.debugName);
        if (pcSize > sizeof(lastPc))
            throw std::runtime_error("Push constant block too large");
        VkDescriptorSet descSet = get_descriptor_set(pipe, buffers);
        dispatch_ds(pipe, descSet, pushConstants, pcSize, gx, gy, gz);
    }

    void step_debug_begin_token() {
        if (stepDebugMode == 1 && stepTokensDone < stepTokenLimit) {
            stepDebugArmed = true;
            fprintf(stderr, "[step] decode token %llu: flushing after every dispatch\n",
                    (unsigned long long)(stepTokensDone + 1));
        }
    }
    void step_debug_end_token() {
        if (stepDebugArmed && stepDebugMode == 1) {
            stepDebugArmed = false;
            ++stepTokensDone;
        }
    }

    void compute_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        ++statBarriers;
        if (buffers.size() == 0 || buffers.size() > 8)
            throw std::runtime_error("Invalid barrier buffer count");
        if (useGlobalBarriers) {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            return;
        }
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, i, barriers.data(), 0, nullptr);
    }

    void compute_to_host_barrier(VulkanBuffer& buffer, VkCommandBuffer cb = VK_NULL_HANDLE) {
        if (!cb) cb = cmdBuf;
        ++statBarriers;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void compute_to_transfer_barrier(VulkanBuffer& buffer, VkCommandBuffer cb = VK_NULL_HANDLE) {
        if (!cb) cb = cmdBuf;
        ++statBarriers;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void transfer_to_host_barrier(VulkanBuffer& buffer, VkCommandBuffer cb = VK_NULL_HANDLE) {
        if (!cb) cb = cmdBuf;
        ++statBarriers;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void host_to_transfer_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        ++statBarriers;
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, i, barriers.data(), 0, nullptr);
    }

    void host_to_compute_barrier(VulkanBuffer& buffer) {
        ++statBarriers;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void copy_buffer_recorded(VulkanBuffer& source, VulkanBuffer& destination, VkDeviceSize bytes,
                              VkDeviceSize srcOffset = 0, VkDeviceSize dstOffset = 0) {
        if (srcOffset + bytes > source.size || dstOffset + bytes > destination.size)
            throw std::runtime_error("copy_buffer_recorded range exceeds buffer");
        VkBufferCopy copy{};
        copy.srcOffset = srcOffset;
        copy.dstOffset = dstOffset;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, source.handle, destination.handle, 1, &copy);
    }

    void transfer_to_compute_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        ++statBarriers;
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, i, barriers.data(), 0, nullptr);
    }

    void profile_mark(uint8_t sectionId) {
        if (!profiling || !recording || profileCursor >= PROFILE_MAX_MARKS) return;
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profilePool, (uint32_t)profileCursor);
        ps_ids[profileCursor++] = sectionId;
    }

    void profile_begin_token() {
        if (!profiling || !recording) return;
        if (profileCursor == 0) {
            vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profilePool, 0);
            ps_ids[0] = PS_SECTION_COUNT;
            profileCursor = 1;
        }
    }

    void profile_read_and_reset() {
        if (!profiling || profileCursor == 0) return;
        uint64_t ticks[PROFILE_MAX_MARKS];
        VkResult r = vkGetQueryPoolResults(device, profilePool, 0, (uint32_t)profileCursor,
                                           sizeof(ticks), ticks, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) {
            const uint64_t mask = timestampValidBits >= 64 ? ~0ull : ((1ull << timestampValidBits) - 1);
            if (ktraceLevel) {
                double sumK = 0.0, sumG = 0.0;
                uint64_t prevEnd = 0;
                bool havePrev = false;
                for (int j = 0; j < ktraceCursor; ++j) {
                    int s = ktraceMarkIdx[j], e = s + 1;
                    double dur = double((ticks[e] - ticks[s]) & mask) * double(timestampPeriod);
                    double gap = havePrev ? double((ticks[s] - prevEnd) & mask) * double(timestampPeriod) : 0.0;
                    prevEnd = ticks[e];
                    havePrev = true;
                    sumK += dur; sumG += gap;
                    uint32_t slot = ktraceSerial[j] & 255u;
                    ktAggNs[slot] += dur;
                    ktAggGap[slot] += gap;
                    ktAggCalls[slot] += 1;
                    ktAggLastGx[slot] = ktraceGx[j];
                    if (!ktAggName[slot][0]) snprintf(ktAggName[slot], sizeof(ktAggName[0]), "%.47s", ktraceName[j]);
                    if (ktraceLevel == 1) {
                        fprintf(stderr, "[ktrace] sub=%llu seq=%u pipe=%u name=%s grid=%u,%u,%u dur_ns=%.0f gap_ns=%.0f\n",
                                (unsigned long long)ktraceSubmitCount, (unsigned)j, ktraceSerial[j],
                                ktraceName[j], ktraceGx[j], ktraceGy[j], ktraceGz[j], dur, gap);
                    }
                }
                if (ktraceCursor) {
                    fprintf(stderr, "[ktrace] submit=%llu dispatches=%d kernel_us=%.1f gap_us=%.1f dropped=%llu\n",
                            (unsigned long long)ktraceSubmitCount, ktraceCursor,
                            sumK / 1e3, sumG / 1e3, (unsigned long long)ktraceDropped);
                }
                ++ktraceSubmitCount;
            }
            uint64_t lastSectionTick = ticks[0];
            for (int i = 1; i < profileCursor; ++i) {
                int id = ps_ids[i];
                if (id == KT_ID_START || id == KT_ID_END) continue;
                uint64_t dt = (ticks[i] - lastSectionTick) & mask;
                if (id < PS_SECTION_COUNT) {
                    ps_ns[id] += double(dt) * double(timestampPeriod);
                    ps_hits[id] += 1;
                }
                lastSectionTick = ticks[i];
            }
        }
        profileCursor = 0;
        ktraceCursor = 0;
        ktraceDropped = 0;
        if (profilePool) vkResetQueryPool(device, profilePool, 0, PROFILE_MAX_MARKS);
    }

    void profile_report() {
        if (!profiling) return;
        double total = 0;
        for (int i = 0; i < PS_SECTION_COUNT; ++i) total += ps_ns[i];
        if (total <= 0 && !ktraceLevel) return;
        static const char* names[PS_SECTION_COUNT] = {
            "embed", "hc_mix(attn)", "token mixer", "hc_mix+combine", "router+shared",
            "experts(vram)", "experts(host)", "finish+combine", "hc head", "lm head", "sampling"
        };
        if (total > 0) {
            fprintf(stderr, "\n[GPU profile] section            total ms    per-call us    calls\n");
            for (int i = 0; i < PS_SECTION_COUNT; ++i) {
                if (!ps_hits[i]) continue;
                fprintf(stderr, "  %-18s %10.2f  %12.1f  %8llu\n", names[i], ps_ns[i] / 1e6,
                        ps_ns[i] / double(ps_hits[i]) / 1e3, (unsigned long long)ps_hits[i]);
            }
            fprintf(stderr, "  %-18s %10.2f\n", "TOTAL", total / 1e6);
        }
        memset(ps_ns, 0, sizeof(ps_ns));
        memset(ps_hits, 0, sizeof(ps_hits));
        if (ktraceLevel) {
            int order[256], nAgg = 0;
            for (int s = 0; s < 256; ++s) if (ktAggCalls[s]) order[nAgg++] = s;
            std::sort(order, order + nAgg, [&](int a, int b) { return ktAggNs[a] > ktAggNs[b]; });
            uint64_t totCalls = 0;
            double totK = 0.0, totG = 0.0;
            for (int s = 0; s < 256; ++s) { totCalls += ktAggCalls[s]; totK += ktAggNs[s]; totG += ktAggGap[s]; }
            if (nAgg) {
                fprintf(stderr, "\n[ktrace] kernel totals per pipeline:\n");
                fprintf(stderr, "  %-28s %8s %10s %12s %10s %10s\n",
                        "name", "calls", "total_ms", "per_call_us", "gap_ms", "last_gx");
                for (int i = 0; i < nAgg; ++i) {
                    int s = order[i];
                    fprintf(stderr, "  %-28s %8llu %10.2f %12.1f %10.2f %10u\n",
                            ktAggName[s], (unsigned long long)ktAggCalls[s],
                            ktAggNs[s] / 1e6, ktAggNs[s] / double(ktAggCalls[s]) / 1e3,
                            ktAggGap[s] / 1e6, ktAggLastGx[s]);
                }
                fprintf(stderr, "  %-28s %8llu %10.2f %12s %10.2f\n",
                        "TOTAL", (unsigned long long)totCalls, totK / 1e6, "", totG / 1e6);
            }
            memset(ktAggNs, 0, sizeof(ktAggNs));
            memset(ktAggGap, 0, sizeof(ktAggGap));
            memset(ktAggCalls, 0, sizeof(ktAggCalls));
            memset(ktAggName, 0, sizeof(ktAggName));
        }
    }

    uint32_t matmul_groups(uint32_t rows) const {
        return (rows + matmulRowsPerWorkgroup - 1) / matmulRowsPerWorkgroup;
    }

    void end_commands() {
        check(vkEndCommandBuffer(cmdBuf), "vkEndCommandBuffer");
        recording = false;
    }

    void submit_and_wait(const char* progressLabel = nullptr) {
        if (deferPending) wait_deferred();
        if (routerPending) {
            check(vkWaitForFences(device, 1, &routerFences[routerPendingFence], VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(router)");
            check(vkResetFences(device, 1, &routerFences[routerPendingFence]), "vkResetFences(router)");
            routerPending = false;
        }
        if (recording)
            throw std::runtime_error("submit_and_wait() called while recording; end_commands() first");
        ++statSubmits;
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmdBuf;
        auto ts0 = std::chrono::steady_clock::now();
        check(vkQueueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit");
        auto ts1 = std::chrono::steady_clock::now();
        if (progressLabel) {
            uint64_t elapsedSeconds = 0;
            for (;;) {
                VkResult result = vkWaitForFences(device, 1, &fence, VK_TRUE, 1000000000ull);
                if (result == VK_SUCCESS) break;
                if (result != VK_TIMEOUT) check(result, "vkWaitForFences");
                ++elapsedSeconds;
                if (elapsedSeconds == 1 || elapsedSeconds % 5 == 0) {
                    fprintf(stderr, "\r[GPU] %s: still running (%llus)", progressLabel, (unsigned long long)elapsedSeconds);
                    fflush(stderr);
                }
            }
            if (elapsedSeconds)
                fprintf(stderr, "\r[GPU] %s: complete after %llus          \n", progressLabel, (unsigned long long)elapsedSeconds);
        } else {
            check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        }
        auto ts2 = std::chrono::steady_clock::now();
        lastSubmitMs = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        lastWaitMs   = std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        check(vkResetFences(device, 1, &fence), "vkResetFences");
        profile_read_and_reset();
    }

    // Async submit without blocking (used for multi-GPU pipelining in prefill)
    void submit_async() {
        if (recording)
            throw std::runtime_error("submit_async() called while recording");
        ++statSubmits;
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmdBuf;
        check(vkQueueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit(async)");
    }

    void wait_async() {
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(async)");
        check(vkResetFences(device, 1, &fence), "vkResetFences(async)");
        profile_read_and_reset();
    }

    struct DeferredCopy { void* dst; size_t src_off; size_t bytes; };
    std::vector<DeferredCopy> deferredCopies;
    size_t deferResultSize = 0;

    void set_deferred_result(VulkanBuffer& buf) {
        deferResult = buf;
        deferResultSize = (size_t)buf.size;
        deferredCopies.clear();
    }

    void defer_copy_back() {
        uint8_t* base = static_cast<uint8_t*>(deferResult.mapped);
        for (const DeferredCopy& dc : deferredCopies) memcpy(dc.dst, base + dc.src_off, dc.bytes);
        deferredCopies.clear();
    }

    void wait_deferred() {
        if (!deferPending) return;
        check(vkWaitForFences(device, 1, &deferFence, VK_TRUE, UINT64_MAX), "vkWaitForFences(deferFence)");
        check(vkResetFences(device, 1, &deferFence), "vkResetFences(deferFence)");
        defer_copy_back();
        deferPending = false;
    }

    // Fixed router readback: properly begins/ends CB, inserts compute->transfer
    // and transfer->host barriers, fixes route_weights srcOffset=0, and checks ring bounds.
    void submit_router_readback(VulkanBuffer& route_ids, VulkanBuffer& route_weights,
                                void* ids_dst, void* weights_dst, bool batched = false) {
        if (!batched && recording) {
            end_commands();
            submit_async();
            wait_async();
        }
        if (deferResult.mapped == nullptr)
            throw std::runtime_error("submit_router_readback(): deferResult not mapped");

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence f = VK_NULL_HANDLE;
        uint32_t copyOff = 0;
        const size_t region = ((size_t)route_ids.size + (size_t)route_weights.size + 255u) & ~size_t(255u);

        if (batched) {
            if (routerPending)
                throw std::runtime_error("submit_router_readback(): routerPending already set");
            if (routerCmdBufs.empty()) {
                VkCommandPoolCreateInfo pci{};
                pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                pci.queueFamilyIndex = queueFamily;
                check(vkCreateCommandPool(device, &pci, nullptr, &routerCmdPool), "vkCreateCommandPool(router)");
                const uint32_t n = (uint32_t)(routerRingSize ? routerRingSize : 8);
                routerCmdBufs.resize(n);
                routerFences.resize(n);
                VkCommandBufferAllocateInfo alloc{};
                alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                alloc.commandPool = routerCmdPool;
                alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                alloc.commandBufferCount = n;
                check(vkAllocateCommandBuffers(device, &alloc, routerCmdBufs.data()), "vkAllocateCommandBuffers(router)");
                for (VkFence& fe : routerFences) {
                    VkFenceCreateInfo fc{};
                    fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                    check(vkCreateFence(device, &fc, nullptr, &fe), "vkCreateFence(router)");
                }
            }
            if (routerCursor >= routerCmdBufs.size() || (routerCursor + 1) * region > (size_t)deferResult.size) {
                check(vkQueueWaitIdle(queue), "vkQueueWaitIdle(router ring refill)");
                routerCursor = 0;
            }
            if (region > (size_t)deferResult.size)
                throw std::runtime_error("submit_router_readback(): deferResult too small");
            cb = routerCmdBufs[routerCursor];
            f = routerFences[routerCursor];
            copyOff = (uint32_t)(routerCursor * region);
            routerPendingFence = (uint32_t)routerCursor;
            routerPendingOff = copyOff;
            ++routerCursor;
            ++statRouterReadbacks;
        } else {
            if (deferPending) wait_deferred();
            if (!deferFence) {
                VkFenceCreateInfo fc{};
                fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                check(vkCreateFence(device, &fc, nullptr, &deferFence), "vkCreateFence(deferFence)");
            }
            if (!deferCmdBuf) {
                VkCommandBufferAllocateInfo alloc{};
                alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                alloc.commandPool = cmdPool;
                alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                alloc.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(device, &alloc, &deferCmdBuf), "vkAllocateCommandBuffers(deferCmdBuf)");
            }
            cb = deferCmdBuf;
            f = deferFence;
        }

        check(vkResetFences(device, 1, &f), "vkResetFences(router)");
        check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer(router)");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &begin), "vkBeginCommandBuffer(router)");

        compute_to_transfer_barrier(route_ids, cb);
        compute_to_transfer_barrier(route_weights, cb);

        VkBufferCopy copyIds{};
        copyIds.srcOffset = 0;
        copyIds.dstOffset = copyOff;
        copyIds.size = route_ids.size;
        vkCmdCopyBuffer(cb, route_ids.handle, deferResult.handle, 1, &copyIds);

        VkBufferCopy copyW{};
        copyW.srcOffset = 0;  // FIXED: was route_ids.size (OOB read)
        copyW.dstOffset = copyOff + route_ids.size;
        copyW.size = route_weights.size;
        vkCmdCopyBuffer(cb, route_weights.handle, deferResult.handle, 1, &copyW);

        transfer_to_host_barrier(deferResult, cb);
        check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(router)");

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue, 1, &submitInfo, f), "vkQueueSubmit(router)");

        if (batched) {
            routerPending = true;
        } else {
            deferredCopies.push_back({ids_dst, 0, (size_t)route_ids.size});
            deferredCopies.push_back({weights_dst, (size_t)route_ids.size, (size_t)route_weights.size});
            deferPending = true;
        }
    }

    void reset_router_readback_ring() {
        routerCursor = 0;
        routerPending = false;
    }

    void wait_router_readback(VulkanBuffer& route_ids, VulkanBuffer& route_weights,
                              void* ids_dst, void* weights_dst) {
        if (!routerPending) return;
        check(vkWaitForFences(device, 1, &routerFences[routerPendingFence], VK_TRUE, UINT64_MAX),
              "vkWaitForFences(router)");
        check(vkResetFences(device, 1, &routerFences[routerPendingFence]), "vkResetFences(router)");
        uint8_t* base = static_cast<uint8_t*>(deferResult.mapped) + routerPendingOff;
        memcpy(ids_dst, base, (size_t)route_ids.size);
        memcpy(weights_dst, base + route_ids.size, (size_t)route_weights.size);
        routerPending = false;
    }

    ~VulkanCompute() {
        if (device) vkDeviceWaitIdle(device);
        if (profilePool) vkDestroyQueryPool(device, profilePool, nullptr);
        if (globalDescPool) vkDestroyDescriptorPool(device, globalDescPool, nullptr);
        if (deferFence) vkDestroyFence(device, deferFence, nullptr);
        if (deferCmdBuf) vkFreeCommandBuffers(device, cmdPool, 1, &deferCmdBuf);
        for (VkFence f : routerFences) if (f) vkDestroyFence(device, f, nullptr);
        if (routerCmdPool) vkDestroyCommandPool(device, routerCmdPool, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdBuf) vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

// ----------------------------------------------------------------------------
// Multi-GPU per-device pipeline registry

struct Pipes36 {
    VulkanCompute::Pipeline rms, accum_norm, mv16, mv32, embed, qnorm, knorm, vstore;
    VulkanCompute::Pipeline attn, attn_split, attn_reduce;  // FlashDecoding split-KV
    VulkanCompute::Pipeline conv, qknorm, params, delta, gnorm, top8, miss_prune, vec_add, silu;
    VulkanCompute::Pipeline exp_gu2, exp_gu3, exp_gu_iq2s;
    VulkanCompute::Pipeline exp_gu_iq3s, exp_gu_iq4xs, exp_gu_iq4nl, exp_gu_iq2xs;
    VulkanCompute::Pipeline down2, down2xxs, down3, down_xxs;
    VulkanCompute::Pipeline down_iq4xs, down_iq4nl, down_iq2xs;
    VulkanCompute::Pipeline exp_gu_q4k, exp_gu_q5k, exp_gu_q6k, exp_gu_iq1m;
    VulkanCompute::Pipeline down_q4k, down_q5k, down_q6k, down_iq1m;
    VulkanCompute::Pipeline hc_norm, hc_lo, hc_lo16, hc_gm, hc_gm16;
    VulkanCompute::Pipeline hc_combine_norm, hc_finish, hc_finish_norm;
    VulkanCompute::Pipeline ple_gate_norm, ple_conv_add;
    VulkanCompute::Pipeline mtp_eh_cat;
    VulkanCompute::Pipeline mv2_16, mv2_32, attn_prep;
    VulkanCompute::Pipeline gumbel_partial, gumbel_final;
    VulkanCompute::Pipeline exp_gu_f16, exp_down_f16;
    VulkanCompute::Pipeline mvq[14];
    VulkanCompute::Pipeline embedq[14];
    VulkanCompute::Pipeline exp_gu_fused[11];
    VulkanCompute::Pipeline exp_gu_fused_c[11];
    VulkanCompute::Pipeline exp_down_c[11];
    // Batched prefill (M <= 32) pipelines
    VulkanCompute::Pipeline embed_b, gemm16_b, gemm32_b, gemm2_16_b, gemm2_32_b;
    VulkanCompute::Pipeline rms_b, accum_norm_b;
    VulkanCompute::Pipeline hc_lo8, hc_gm8;
    VulkanCompute::Pipeline hc_norm_b, hc_lo_b, hc_lo16_b, hc_lo8_b, hc_gm_b, hc_gm16_b, hc_gm8_b;
    VulkanCompute::Pipeline hc_combine_norm_b, hc_finish_b;
    VulkanCompute::Pipeline gdn_conv_qknorm, gdn_conv_qknorm_b;
    VulkanCompute::Pipeline gdn_conv_b, gdn_qknorm_b, gdn_params_b, gdn_delta_b, gdn_gnorm_b;
    VulkanCompute::Pipeline attn_prep_b, attn_causal_b, top8_b;
    VulkanCompute::Pipeline ple_gate_norm_b, ple_conv_add_b;
    VulkanCompute::Pipeline moe_group_b, exp_gu_f16_b, exp_down_f16_b;
    VulkanCompute::Pipeline gemmq_b[14];
    VulkanCompute::Pipeline embedq_b[14];
    VulkanCompute::Pipeline exp_gu_fused_b[11];
    VulkanCompute::Pipeline exp_gu_fused_bc[11];
    VulkanCompute::Pipeline exp_gu_b[11];
    VulkanCompute::Pipeline exp_down_b[11];
    VulkanCompute::Pipeline exp_down_bc[11];

    void destroy(VulkanCompute& v) {
        auto d = [&v](VulkanCompute::Pipeline& p) { v.destroy_pipeline(p); };
        d(rms); d(accum_norm); d(mv16); d(mv32); d(embed); d(qnorm); d(knorm); d(vstore);
        d(attn); d(attn_split); d(attn_reduce);
        d(conv); d(qknorm); d(params); d(delta); d(gnorm); d(top8); d(miss_prune); d(silu);
        d(exp_gu2); d(exp_gu3); d(exp_gu_iq2s); d(exp_gu_iq3s); d(exp_gu_iq4xs); d(exp_gu_iq4nl); d(exp_gu_iq2xs);
        d(down2); d(down2xxs); d(down3); d(down_xxs); d(down_iq4xs); d(down_iq4nl); d(down_iq2xs);
        d(exp_gu_q4k); d(exp_gu_q5k); d(exp_gu_q6k); d(exp_gu_iq1m);
        d(down_q4k); d(down_q5k); d(down_q6k); d(down_iq1m);
        d(hc_norm); d(hc_lo); d(hc_lo16); d(hc_gm); d(hc_gm16); d(hc_combine_norm); d(hc_finish); d(hc_finish_norm);
        d(ple_gate_norm); d(ple_conv_add); d(mtp_eh_cat);
        d(mv2_16); d(mv2_32); d(attn_prep); d(gumbel_partial); d(gumbel_final);
        d(exp_gu_f16); d(exp_down_f16);
        for (auto& p : mvq) d(p);
        for (auto& p : embedq) d(p);
        for (auto& p : exp_gu_fused) d(p);
        for (auto& p : exp_gu_fused_c) d(p);
        for (auto& p : exp_down_c) d(p);
        d(embed_b); d(gemm16_b); d(gemm32_b); d(gemm2_16_b); d(gemm2_32_b);
        d(rms_b); d(accum_norm_b);
        d(hc_lo8); d(hc_gm8);
        d(hc_norm_b); d(hc_lo_b); d(hc_lo16_b); d(hc_lo8_b); d(hc_gm_b); d(hc_gm16_b); d(hc_gm8_b);
        d(hc_combine_norm_b); d(hc_finish_b);
        d(gdn_conv_qknorm); d(gdn_conv_qknorm_b);
        d(gdn_conv_b); d(gdn_qknorm_b); d(gdn_params_b); d(gdn_delta_b); d(gdn_gnorm_b);
        d(attn_prep_b); d(attn_causal_b); d(top8_b);
        d(ple_gate_norm_b); d(ple_conv_add_b);
        d(moe_group_b); d(exp_gu_f16_b); d(exp_down_f16_b);
        for (auto& p : gemmq_b) d(p);
        for (auto& p : embedq_b) d(p);
        for (auto& p : exp_gu_fused_b) d(p);
        for (auto& p : exp_gu_fused_bc) d(p);
        for (auto& p : exp_gu_b) d(p);
        for (auto& p : exp_down_b) d(p);
        for (auto& p : exp_down_bc) d(p);
    }
};

static std::vector<std::unique_ptr<VulkanCompute>> g_devices36;
static std::vector<Pipes36> g_pipes36;
static size_t g_dev36 = 0;

static void switch_device36(size_t ordinal) {
    if (!g_devices36.empty() && g_devices36[g_dev36]->deferPending && ordinal != g_dev36)
        g_devices36[g_dev36]->wait_deferred();
    if (ordinal >= g_devices36.size()) throw std::runtime_error("device ordinal out of range");
    g_dev36 = ordinal;
}

static VulkanCompute& vk_ref36() {
    if (g_devices36.empty()) throw std::runtime_error("no Vulkan device initialized yet");
    return *g_devices36[g_dev36];
}

#define vk (vk_ref36())

#define p36_rms             (g_pipes36[g_dev36].rms)
#define p36_accum_norm      (g_pipes36[g_dev36].accum_norm)
#define p36_mv16            (g_pipes36[g_dev36].mv16)
#define p36_mv32            (g_pipes36[g_dev36].mv32)
#define p36_embed           (g_pipes36[g_dev36].embed)
#define p36_qnorm           (g_pipes36[g_dev36].qnorm)
#define p36_knorm           (g_pipes36[g_dev36].knorm)
#define p36_vstore          (g_pipes36[g_dev36].vstore)
#define p36_attn            (g_pipes36[g_dev36].attn)
#define p36_attn_split      (g_pipes36[g_dev36].attn_split)
#define p36_attn_reduce     (g_pipes36[g_dev36].attn_reduce)
#define p36_conv            (g_pipes36[g_dev36].conv)
#define p36_qknorm          (g_pipes36[g_dev36].qknorm)
#define p36_params          (g_pipes36[g_dev36].params)
#define p36_delta           (g_pipes36[g_dev36].delta)
#define p36_gnorm           (g_pipes36[g_dev36].gnorm)
#define p36_top8            (g_pipes36[g_dev36].top8)
#define p36_miss_prune        (g_pipes36[g_dev36].miss_prune)
#define p36_vec_add           (g_pipes36[g_dev36].vec_add)
#define p36_silu            (g_pipes36[g_dev36].silu)
#define p36_exp_gu2         (g_pipes36[g_dev36].exp_gu2)
#define p36_exp_gu3         (g_pipes36[g_dev36].exp_gu3)
#define p36_exp_gu_iq2s     (g_pipes36[g_dev36].exp_gu_iq2s)
#define p36_exp_gu_iq3s     (g_pipes36[g_dev36].exp_gu_iq3s)
#define p36_exp_gu_iq4xs    (g_pipes36[g_dev36].exp_gu_iq4xs)
#define p36_exp_gu_iq4nl    (g_pipes36[g_dev36].exp_gu_iq4nl)
#define p36_exp_gu_iq2xs    (g_pipes36[g_dev36].exp_gu_iq2xs)
#define p36_down2           (g_pipes36[g_dev36].down2)
#define p36_down2xxs        (g_pipes36[g_dev36].down2xxs)
#define p36_down3           (g_pipes36[g_dev36].down3)
#define p36_down_xxs        (g_pipes36[g_dev36].down_xxs)
#define p36_down_iq4xs      (g_pipes36[g_dev36].down_iq4xs)
#define p36_down_iq4nl      (g_pipes36[g_dev36].down_iq4nl)
#define p36_down_iq2xs      (g_pipes36[g_dev36].down_iq2xs)
#define p36_exp_gu_q4k      (g_pipes36[g_dev36].exp_gu_q4k)
#define p36_exp_gu_q5k      (g_pipes36[g_dev36].exp_gu_q5k)
#define p36_exp_gu_q6k      (g_pipes36[g_dev36].exp_gu_q6k)
#define p36_exp_gu_f16      (g_pipes36[g_dev36].exp_gu_f16)
#define p36_exp_down_f16    (g_pipes36[g_dev36].exp_down_f16)
#define p36_down_q4k        (g_pipes36[g_dev36].down_q4k)
#define p36_down_q5k        (g_pipes36[g_dev36].down_q5k)
#define p36_down_q6k        (g_pipes36[g_dev36].down_q6k)
#define p36_exp_gu_iq1m     (g_pipes36[g_dev36].exp_gu_iq1m)
#define p36_down_iq1m       (g_pipes36[g_dev36].down_iq1m)
#define p36_hc_norm         (g_pipes36[g_dev36].hc_norm)
#define p36_hc_lo           (g_pipes36[g_dev36].hc_lo)
#define p36_hc_lo16         (g_pipes36[g_dev36].hc_lo16)
#define p36_hc_gm           (g_pipes36[g_dev36].hc_gm)
#define p36_hc_gm16         (g_pipes36[g_dev36].hc_gm16)
#define p36_hc_combine_norm (g_pipes36[g_dev36].hc_combine_norm)
#define p36_hc_finish       (g_pipes36[g_dev36].hc_finish)
#define p36_hc_finish_norm    (g_pipes36[g_dev36].hc_finish_norm)
#define p36_ple_gate_norm   (g_pipes36[g_dev36].ple_gate_norm)
#define p36_ple_conv_add    (g_pipes36[g_dev36].ple_conv_add)
#define p36_mtp_eh_cat      (g_pipes36[g_dev36].mtp_eh_cat)
#define p36_mv2_16          (g_pipes36[g_dev36].mv2_16)
#define p36_mv2_32          (g_pipes36[g_dev36].mv2_32)
#define p36_attn_prep       (g_pipes36[g_dev36].attn_prep)
#define pipe_gumbel_partial (g_pipes36[g_dev36].gumbel_partial)
#define pipe_gumbel_final   (g_pipes36[g_dev36].gumbel_final)
#define p36_mvq             (g_pipes36[g_dev36].mvq)
#define p36_embedq          (g_pipes36[g_dev36].embedq)
#define p36_exp_gu_fused      (g_pipes36[g_dev36].exp_gu_fused)
#define p36_exp_gu_fused_c    (g_pipes36[g_dev36].exp_gu_fused_c)
#define p36_exp_down_c        (g_pipes36[g_dev36].exp_down_c)
#define p36_embed_b           (g_pipes36[g_dev36].embed_b)
#define p36_gemm16_b          (g_pipes36[g_dev36].gemm16_b)
#define p36_gemm32_b          (g_pipes36[g_dev36].gemm32_b)
#define p36_gemm2_16_b        (g_pipes36[g_dev36].gemm2_16_b)
#define p36_gemm2_32_b        (g_pipes36[g_dev36].gemm2_32_b)
#define p36_rms_b             (g_pipes36[g_dev36].rms_b)
#define p36_accum_norm_b      (g_pipes36[g_dev36].accum_norm_b)
#define p36_hc_norm_b         (g_pipes36[g_dev36].hc_norm_b)
#define p36_hc_lo8            (g_pipes36[g_dev36].hc_lo8)
#define p36_hc_gm8            (g_pipes36[g_dev36].hc_gm8)
#define p36_hc_lo_b           (g_pipes36[g_dev36].hc_lo_b)
#define p36_hc_lo8_b          (g_pipes36[g_dev36].hc_lo8_b)
#define p36_hc_gm8_b          (g_pipes36[g_dev36].hc_gm8_b)
#define p36_hc_lo16_b         (g_pipes36[g_dev36].hc_lo16_b)
#define p36_hc_gm_b           (g_pipes36[g_dev36].hc_gm_b)
#define p36_hc_gm16_b         (g_pipes36[g_dev36].hc_gm16_b)
#define p36_hc_combine_norm_b (g_pipes36[g_dev36].hc_combine_norm_b)
#define p36_hc_finish_b       (g_pipes36[g_dev36].hc_finish_b)
#define p36_gdn_conv_qknorm   (g_pipes36[g_dev36].gdn_conv_qknorm)
#define p36_gdn_conv_qknorm_b (g_pipes36[g_dev36].gdn_conv_qknorm_b)
#define p36_gdn_conv_b        (g_pipes36[g_dev36].gdn_conv_b)
#define p36_gdn_qknorm_b      (g_pipes36[g_dev36].gdn_qknorm_b)
#define p36_gdn_params_b      (g_pipes36[g_dev36].gdn_params_b)
#define p36_gdn_delta_b       (g_pipes36[g_dev36].gdn_delta_b)
#define p36_gdn_gnorm_b       (g_pipes36[g_dev36].gdn_gnorm_b)
#define p36_attn_prep_b       (g_pipes36[g_dev36].attn_prep_b)
#define p36_attn_causal_b     (g_pipes36[g_dev36].attn_causal_b)
#define p36_top8_b            (g_pipes36[g_dev36].top8_b)
#define p36_ple_gate_norm_b   (g_pipes36[g_dev36].ple_gate_norm_b)
#define p36_ple_conv_add_b    (g_pipes36[g_dev36].ple_conv_add_b)
#define p36_moe_group_b       (g_pipes36[g_dev36].moe_group_b)
#define p36_exp_gu_f16_b      (g_pipes36[g_dev36].exp_gu_f16_b)
#define p36_exp_down_f16_b    (g_pipes36[g_dev36].exp_down_f16_b)
#define p36_gemmq_b           (g_pipes36[g_dev36].gemmq_b)
#define p36_embedq_b          (g_pipes36[g_dev36].embedq_b)
#define p36_exp_gu_fused_b    (g_pipes36[g_dev36].exp_gu_fused_b)
#define p36_exp_gu_fused_bc   (g_pipes36[g_dev36].exp_gu_fused_bc)
#define p36_exp_gu_b          (g_pipes36[g_dev36].exp_gu_b)
#define p36_exp_down_b        (g_pipes36[g_dev36].exp_down_b)
#define p36_exp_down_bc       (g_pipes36[g_dev36].exp_down_bc)