// GPU path of the learned generator (prototype, sketch network); see gpu.hpp.
#include "gpu.hpp"
#include "timing.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace om::nn::gpu {

namespace {

// SPIR-V of the shaders in gpu/*.comp (tools/gpu_shaders.sh).
#include "gpu/shaders.inc"

#define OM_VK_INSTANCE_FNS(X)                    \
    X(vkEnumeratePhysicalDevices)                \
    X(vkGetPhysicalDeviceProperties)             \
    X(vkGetPhysicalDeviceProperties2)            \
    X(vkGetPhysicalDeviceFeatures)               \
    X(vkGetPhysicalDeviceFeatures2)              \
    X(vkGetPhysicalDeviceQueueFamilyProperties)  \
    X(vkGetPhysicalDeviceMemoryProperties)       \
    X(vkEnumerateDeviceExtensionProperties)      \
    X(vkCreateDevice)                            \
    X(vkGetDeviceProcAddr)
#define OM_VK_DEVICE_FNS(X)          \
    X(vkGetDeviceQueue)              \
    X(vkCreateBuffer)                \
    X(vkDestroyBuffer)               \
    X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory)              \
    X(vkFreeMemory)                  \
    X(vkBindBufferMemory)            \
    X(vkMapMemory)                   \
    X(vkCreateShaderModule)          \
    X(vkDestroyShaderModule)         \
    X(vkCreateDescriptorSetLayout)   \
    X(vkCreatePipelineLayout)        \
    X(vkCreateComputePipelines)      \
    X(vkCreateCommandPool)           \
    X(vkAllocateCommandBuffers)      \
    X(vkBeginCommandBuffer)          \
    X(vkEndCommandBuffer)            \
    X(vkResetCommandBuffer)          \
    X(vkCmdBindPipeline)             \
    X(vkCmdPushConstants)            \
    X(vkCmdPushDescriptorSetKHR)     \
    X(vkCmdDispatch)                 \
    X(vkCmdCopyBuffer)               \
    X(vkCmdPipelineBarrier)          \
    X(vkQueueSubmit)                 \
    X(vkCreateFence)                 \
    X(vkWaitForFences)               \
    X(vkResetFences)

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    void* p = nullptr;
    size_t size = 0;    ///< size class (bytes)
    size_t alloc = 0;   ///< bytes of device memory
};

enum Kernel { kQuant, kQuantG, kChMax, kQGemm, kQConvK, kGStats, kNormDw, kNormApply, kAddUp2, kEmbed, kEmbedT, kScale, kGFinal, kQuantL, kQGemm4, kGNorm, kKernels };

constexpr int kBindings = 8;

class Ctx {
public:
    Buf* wins = nullptr;   ///< the window table of the network running (binding 7)
    bool ok = false, dot = false, integrated = false, cached = false, int64 = false, devMem = false;
    std::string name;
    size_t held = 0, peak = 0;

    Ctx() {
        try {
            init();
            ok = true;
            if (std::getenv("OM_MAPGEN_GPU"))
                std::fprintf(stderr, "op2maplib gpu: %s%s%s\n", name.c_str(), dot ? ", int8 dot" : "",
                             cached ? ", cached memory" : devMem ? ", device memory" : "");
        } catch (const std::exception& e) {
            if (std::getenv("OM_MAPGEN_GPU")) std::fprintf(stderr, "op2maplib gpu: not used (%s)\n", e.what());
        }
    }

    // ---- buffers. Integrated GPU (memory shared with the CPU, n5): all
    // host-visible and mapped, host-cached. Discrete GPU: tensors in device
    // memory, data in and out through staging buffers and copies in the
    // command stream (devMem). ----
    Buf* get(size_t bytes) { return make(bytes, false); }
    void put(Buf* b) {
        if (b) free_[b->size].push_back(b);
    }
    /// Writes `bytes` of `data` to the start of b. Mapped: runs the recorded
    /// commands first (a pooled buffer may still be read by one of them).
    /// Device memory: a staging buffer and a copy in the command stream.
    void write(Buf* b, const void* data, size_t bytes) {
        if (b->p) {
            flush();
            std::memcpy(b->p, data, bytes);
            return;
        }
        Buf* st = make(bytes, true);
        std::memcpy(st->p, data, bytes);
        begin();
        const VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cb_, st->b, b->b, 1, &cp);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        staged_.push_back(st);   // back to its pool after the next flush
    }
    /// A buffer with `data` in it.
    Buf* upload(const void* data, size_t bytes) {
        Buf* b = get(bytes);
        write(b, data, bytes);
        return b;
    }
    /// Reads `bytes` from the start of b, after running the recorded commands.
    void read(const Buf* b, void* out, size_t bytes) {
        if (b->p) {
            flush();
            std::memcpy(out, b->p, bytes);
            return;
        }
        Buf* st = make(bytes, true);
        begin();
        const VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cb_, b->b, st->b, 1, &cp);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        flush();
        std::memcpy(out, st->p, bytes);
        stageFree_[st->size].push_back(st);
    }

    // ---- commands: recorded into one command buffer, run by flush() ----
    void run(Kernel k, std::initializer_list<Buf*> bufs, const void* pc, uint32_t pcBytes, uint32_t gx, uint32_t gy = 1) {
        if (gx > 65535 || gy > 65535) throw std::runtime_error("dispatch too large");
        begin();
        VkDescriptorBufferInfo info[kBindings];
        VkWriteDescriptorSet wr[kBindings];
        int i = 0;
        for (Buf* b : bufs) {
            info[i] = {b ? b->b : dummy_->b, 0, VK_WHOLE_SIZE};
            ++i;
        }
        for (; i < kBindings; ++i) info[i] = {dummy_->b, 0, VK_WHOLE_SIZE};
        info[kBindings - 1] = {(wins ? wins : dummy_)->b, 0, VK_WHOLE_SIZE};   // the window table (common.glsl)
        for (int j = 0; j < kBindings; ++j) {
            wr[j] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[j].dstBinding = uint32_t(j);
            wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[j].pBufferInfo = &info[j];
        }
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_[k]);
        vkCmdPushDescriptorSetKHR(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, kBindings, wr);
        if (pcBytes) vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes, pc);
        vkCmdDispatch(cb_, gx, gy, 1);
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        ++dispatches;
        if (prof()) {   // OM_MAPGEN_GPU_PROF: each kernel on its own, wall time per kind (measuring only)
            const auto t0 = std::chrono::steady_clock::now();
            flush();
            profSec[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++profN[k];
        }
    }
    static bool prof() {
        static const bool v = std::getenv("OM_MAPGEN_GPU_PROF") != nullptr;
        return v;
    }
    double profSec[kKernels] = {}, cpuStatsSec = 0;
    long profN[kKernels] = {};
    ~Ctx() = default;
    void flush() {
        if (!recording_) return;
        check(vkEndCommandBuffer(cb_), "end");
        recording_ = false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_;
        check(vkQueueSubmit(q_, 1, &si, fence_), "submit");
        check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, uint64_t(60) * 1000000000ull), "wait");
        check(vkResetFences(dev_, 1, &fence_), "reset fence");
        ++flushes;
        for (Buf* st : staged_) stageFree_[st->size].push_back(st);
        staged_.clear();
    }
    long dispatches = 0, flushes = 0, batches = 0, batchWindows = 0, batchCells = 0, singles = 0, singleCells = 0;
    double batchSec = 0, waitSec = 0, singleSec = 0;

private:
    static void check(VkResult r, const char* what) {
        if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
    }
    /// Everything before (stage `src`, writes `acc`) is done and visible
    /// before anything after: shaders, copies, the host.
    void barrier(VkPipelineStageFlags src, VkAccessFlags acc) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = acc;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb_, src,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    /// A buffer from the pool: tensors (stage = false: device memory with
    /// devMem, else mapped) or staging (mapped, host-visible).
    Buf* make(size_t bytes, bool stage) {
        bytes = sizeClass(bytes);
        auto& fl = (stage ? stageFree_ : free_)[bytes];
        if (!fl.empty()) {
            Buf* b = fl.back();
            fl.pop_back();
            return b;
        }
        auto* b = new Buf;
        b->size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev_, &bi, nullptr, &b->b), "buffer");
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev_, b->b, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = devMem && !stage ? devType_ : memType_;
        check(vkAllocateMemory(dev_, &ai, nullptr, &b->m), "memory");
        check(vkBindBufferMemory(dev_, b->b, b->m, 0), "bind");
        if (!devMem || stage) check(vkMapMemory(dev_, b->m, 0, VK_WHOLE_SIZE, 0, &b->p), "map");
        b->alloc = size_t(mr.size);
        held += b->alloc;
        peak = held > peak ? held : peak;
        return b;
    }
    /// Sizes in classes of 2^k and 1.5 * 2^k bytes (at least 4096), so that
    /// windows of many sizes share buffers (at most a third unused).
    static size_t sizeClass(size_t bytes) {
        size_t c = 4096;
        while (c < bytes) {
            const size_t mid = c + c / 2;
            if (mid >= bytes) return mid;
            c *= 2;
        }
        return c;
    }
    void destroy(Buf* b) {
        vkDestroyBuffer(dev_, b->b, nullptr);
        vkFreeMemory(dev_, b->m, nullptr);
        held -= b->alloc;
        delete b;
    }

public:
    /// After a network: frees pooled buffers not in use, largest first, while
    /// more than the limit is held (OM_MAPGEN_GPU_LIMIT in MB, default 512;
    /// the GPU is shared with other programs). Weights stay.
    void trim() {
        static const size_t limit = [] {
            const char* e = std::getenv("OM_MAPGEN_GPU_LIMIT");
            return (e && *e ? size_t(std::strtoull(e, nullptr, 10)) : size_t(512)) << 20;
        }();
        flush();
        for (auto* pool : {&stageFree_, &free_})
            for (auto it = pool->rbegin(); it != pool->rend() && held > limit; ++it)
                while (!it->second.empty() && held > limit) {
                    destroy(it->second.back());
                    it->second.pop_back();
                }
    }

private:
    void begin() {
        if (recording_) return;
        check(vkResetCommandBuffer(cb_, 0), "reset");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb_, &bi), "begin");
        recording_ = true;
    }

    void init() {
#if defined(_WIN32)
        HMODULE lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) throw std::runtime_error("no vulkan-1.dll");
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr")));
#else
        void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error("no libvulkan.so.1");
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#endif
        if (!gipa) throw std::runtime_error("no vkGetInstanceProcAddr");
        auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "op2maplib";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(createInstance(&ici, nullptr, &inst_), "instance");
#define OM_LOAD_I(f) f = reinterpret_cast<PFN_##f>(gipa(inst_, #f)); if (!f) throw std::runtime_error("no " #f);
        OM_VK_INSTANCE_FNS(OM_LOAD_I)
#undef OM_LOAD_I
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst_, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst_, &n, devs.data());
        if (devs.empty()) throw std::runtime_error("no device");
        int pick = -1;
        if (const char* e = std::getenv("OM_MAPGEN_GPU_DEVICE"); e && *e) {
            pick = std::atoi(e);
            if (pick < 0 || pick >= int(devs.size())) throw std::runtime_error("bad OM_MAPGEN_GPU_DEVICE");
        } else {   // a real GPU: discrete before integrated, never the CPU (llvmpipe)
            int best = 0;
            for (int i = 0; i < int(devs.size()); ++i) {
                VkPhysicalDeviceProperties pr;
                vkGetPhysicalDeviceProperties(devs[size_t(i)], &pr);
                const int score = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
                                  : pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                                                           : 0;
                if (score > best) best = score, pick = i;
            }
            if (pick < 0) throw std::runtime_error("no GPU (only software devices)");
        }
        pd_ = devs[size_t(pick)];
        VkPhysicalDeviceFloatControlsPropertiesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &fc;
        vkGetPhysicalDeviceProperties2(pd_, &p2);
        name = p2.properties.deviceName;
        if (p2.properties.apiVersion < VK_API_VERSION_1_1) throw std::runtime_error("needs Vulkan 1.1");
        if (!fc.shaderDenormPreserveFloat32 || !fc.shaderRoundingModeRTEFloat32 || !fc.shaderSignedZeroInfNanPreserveFloat32)
            throw std::runtime_error(name + ": float controls missing");
        VkPhysicalDeviceFeatures f{};
        vkGetPhysicalDeviceFeatures(pd_, &f);
        if (!f.shaderFloat64) throw std::runtime_error(name + ": no shaderFloat64");
        int64 = f.shaderInt64;   // GroupNorm statistics on the GPU (gfinal.comp), else on the CPU
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, exts.data());
        auto has = [&](const char* e) {
            for (auto& x : exts)
                if (std::strcmp(x.extensionName, e) == 0) return true;
            return false;
        };
        std::vector<const char*> want{VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
        if (!has(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) throw std::runtime_error(name + ": no push descriptors");
        if (has(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)) want.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
        else if (p2.properties.apiVersion < VK_API_VERSION_1_2) throw std::runtime_error(name + ": no float controls");
        // queue with compute
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd_, &nq, qf.data());
        uint32_t fam = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                fam = i;
                break;
            }
        if (fam == UINT32_MAX) throw std::runtime_error("no compute queue");
        const float prio = 1.f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = fam;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures en{};
        en.shaderFloat64 = VK_TRUE;
        en.shaderInt64 = int64 ? VK_TRUE : VK_FALSE;
        // packed int8 dot product, where the GPU has it (OM_MAPGEN_GPU_DOT=0 turns it off)
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dotF{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
        if (has(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &dotF;
            vkGetPhysicalDeviceFeatures2(pd_, &f2);
            const char* e = std::getenv("OM_MAPGEN_GPU_DOT");
            dot = dotF.shaderIntegerDotProduct && !(e && std::strcmp(e, "0") == 0);
        }
        if (dot) want.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
        dotF.pNext = nullptr;
        dotF.shaderIntegerDotProduct = VK_TRUE;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        if (dot) di.pNext = &dotF;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(want.size());
        di.ppEnabledExtensionNames = want.data();
        di.pEnabledFeatures = &en;
        check(vkCreateDevice(pd_, &di, nullptr, &dev_), "device");
#define OM_LOAD_D(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(dev_, #f)); if (!f) throw std::runtime_error("no " #f);
        OM_VK_DEVICE_FNS(OM_LOAD_D)
#undef OM_LOAD_D
        vkGetDeviceQueue(dev_, fam, 0, &q_);
        // memory: host-visible + coherent, device-local if there is such a type
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd_, &mp);
        const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        int bestType = -1;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const auto fl = mp.memoryTypes[i].propertyFlags;
            if ((fl & need) != need) continue;
            if (bestType < 0 || ((fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                                 !(mp.memoryTypes[bestType].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
                bestType = int(i);
        }
        // Integrated GPU (memory shared with the CPU, n5): host-cached memory, so
        // that the CPU reads tensors fast (GroupNorm statistics, see normParams).
        // Discrete GPU: tensors in device memory (devMem), host-cached staging.
        // OM_MAPGEN_GPU_MEM = cached / host (host-visible, as before) / dev overrides (measuring).
        const char* memEnv = std::getenv("OM_MAPGEN_GPU_MEM");
        integrated = p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        cached = memEnv ? std::strcmp(memEnv, "cached") == 0 : integrated;
        devMem = memEnv ? std::strcmp(memEnv, "dev") == 0 : !integrated;
        if (devMem) {
            int dt = -1;
            for (uint32_t i = 0; i < mp.memoryTypeCount && dt < 0; ++i)
                if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                    !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    dt = int(i);
            for (uint32_t i = 0; i < mp.memoryTypeCount && dt < 0; ++i)
                if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) dt = int(i);
            if (dt < 0) devMem = false;
            else devType_ = uint32_t(dt);
        }
        if (cached || devMem)
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
                if ((mp.memoryTypes[i].propertyFlags & (need | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                    (need | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                    bestType = int(i);
                    break;
                }
        if (bestType < 0) throw std::runtime_error("no host-visible memory");
        memType_ = uint32_t(bestType);
        // one layout for every kernel: 8 storage buffers (push descriptors; the
        // last one the window table), 32 bytes of constants
        VkDescriptorSetLayoutBinding bind[kBindings];
        for (uint32_t i = 0; i < kBindings; ++i)
            bind[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dl.bindingCount = kBindings;
        dl.pBindings = bind;
        check(vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &dsl_), "set layout");
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &dsl_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pr;
        check(vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_), "pipeline layout");
        const struct {
            const uint32_t* code;
            size_t bytes;
        } spv[kKernels] = {{spv_quant, sizeof spv_quant},
                           {spv_quantg, sizeof spv_quantg},
                           {spv_chmax, sizeof spv_chmax},
                           {dot ? spv_qgemm_dot : spv_qgemm, dot ? sizeof spv_qgemm_dot : sizeof spv_qgemm},
                           {dot ? spv_qconvk_dot : spv_qconvk, dot ? sizeof spv_qconvk_dot : sizeof spv_qconvk},
                           {spv_gstats, sizeof spv_gstats},
                           {spv_normdw, sizeof spv_normdw},       {spv_normapply, sizeof spv_normapply},
                           {spv_addup2, sizeof spv_addup2},       {spv_embed, sizeof spv_embed},
                           {spv_embedt, sizeof spv_embedt},       {spv_scale, sizeof spv_scale},
                           {spv_gfinal, sizeof spv_gfinal},       {spv_quantl, sizeof spv_quantl},
                           {dot ? spv_qgemm4_dot : spv_qgemm4, dot ? sizeof spv_qgemm4_dot : sizeof spv_qgemm4},
                           {spv_gnorm, sizeof spv_gnorm}};
        for (int k = 0; k < kKernels; ++k) {
            if ((k == kGFinal || k == kGNorm) && !int64) continue;
            VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = spv[k].bytes;
            sm.pCode = spv[k].code;
            VkShaderModule mod;
            check(vkCreateShaderModule(dev_, &sm, nullptr, &mod), "shader");
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = mod;
            ci.stage.pName = "main";
            ci.layout = layout_;
            check(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe_[k]), "pipeline");
            vkDestroyShaderModule(dev_, mod, nullptr);
        }
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = fam;
        check(vkCreateCommandPool(dev_, &cp, nullptr, &pool_), "command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool_;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(dev_, &ca, &cb_), "command buffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(dev_, &fi, nullptr, &fence_), "fence");
        dummy_ = get(4096);
    }

#define OM_DECL(f) PFN_##f f = nullptr;
    OM_VK_INSTANCE_FNS(OM_DECL)
    OM_VK_DEVICE_FNS(OM_DECL)
#undef OM_DECL
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice pd_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue q_ = VK_NULL_HANDLE;
    uint32_t memType_ = 0, devType_ = 0;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_[kKernels] = {};
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool recording_ = false;
    Buf* dummy_ = nullptr;
    std::map<size_t, std::vector<Buf*>> free_, stageFree_;
    std::vector<Buf*> staged_;   ///< staging buffers of recorded copies
};

// The context lives for the whole process (the driver keeps it anyway); one
// network evaluation at a time.
std::mutex& ctxLock() {
    static std::mutex m;
    return m;
}
std::atomic<bool> ctxMade{false};
Ctx& ctx() {
    static Ctx* c = [] {
        auto* x = new Ctx;
        ctxMade = true;
        if (Ctx::prof() || std::getenv("OM_MAPGEN_GPU_INFO"))
            std::atexit([] {
                static const char* names[kKernels] = {"quant", "quantg", "chmax", "qgemm", "qconvk",
                                                      "gstats", "normdw", "normapply", "addup2", "embed", "embedt", "scale", "gfinal", "quantl", "qgemm4", "gnorm"};
                Ctx& g = ctx();
                for (int k = 0; k < kKernels; ++k)
                    std::fprintf(stderr, "gpu kernel %-10s %8.3f s %7ld x\n", names[k], g.profSec[k], g.profN[k]);
                std::fprintf(stderr, "gpu: group norm statistics on the CPU %.3f s\n", g.cpuStatsSec);
                std::fprintf(stderr, "gpu peak memory %.1f MB\n", double(g.peak) / 1048576.0);
                std::fprintf(stderr, "gpu: %ld batches of %ld small windows, %ld cells, %.3f s on the GPU; waiting for the GPU %.3f s (threads summed)\n",
                             g.batches, g.batchWindows, g.batchCells, g.batchSec, g.waitSec);
                std::fprintf(stderr, "gpu: %ld large windows alone, %ld cells, %.3f s\n", g.singles, g.singleCells, g.singleSec);
            });
        return x;
    }();
    return *c;
}

/// A buffer returned to the pool when dropped.
struct B {
    Buf* b = nullptr;
    explicit B(Buf* x = nullptr) : b(x) {}
    B(B&& o) noexcept : b(o.b) { o.b = nullptr; }
    B& operator=(B&& o) noexcept {
        if (this != &o) {
            ctx().put(b);
            b = o.b;
            o.b = nullptr;
        }
        return *this;
    }
    ~B() { ctx().put(b); }
};

/// The windows of the network running (oml#19): a tensor of level l (l
/// halvings) holds them side by side in each channel plane, window i at
/// cells [off, off + H * W) (see common.glsl). One window is the plain
/// tensor; several (the small spots of patch and close gaps) run in the same
/// dispatches, each with its own statistics and scales - the same bits as
/// one by one.
struct Wins {
    int n = 0;
    uint32_t tot[3] = {};   ///< cells of all windows, per level
    uint32_t most[3] = {};   ///< cells of the largest window, per level
    std::vector<uint32_t> tab;   ///< n, then (off, H, W) per level and window
    B buf;
    explicit Wins(const std::vector<std::pair<int, int>>& hw) : n(int(hw.size())) {
        tab.push_back(uint32_t(n));
        for (int l = 0; l < 3; ++l) {
            uint32_t off = 0;
            for (const auto& [h, w] : hw) {
                tab.push_back(off);
                tab.push_back(uint32_t(h >> l));
                tab.push_back(uint32_t(w >> l));
                off += uint32_t(h >> l) * uint32_t(w >> l);
                most[l] = (std::max)(most[l], uint32_t(h >> l) * uint32_t(w >> l));
            }
            tot[l] = off;
        }
        buf = B(ctx().upload(tab.data(), tab.size() * 4));
        ctx().wins = buf.b;
        cur = this;
    }
    ~Wins() {
        ctx().wins = nullptr;
        cur = nullptr;
    }
    Wins(const Wins&) = delete;
    Wins& operator=(const Wins&) = delete;
    static Wins* cur;
};
Wins* Wins::cur = nullptr;

/// A tensor in GPU memory (C x cells of level lvl, all windows), returned to the pool when dropped.
struct T {
    int c = 0, lvl = 0;
    uint32_t p = 0;
    Buf* b = nullptr;
    T() = default;
    T(int ch, int level) : c(ch), lvl(level), p(Wins::cur->tot[level]), b(ctx().get(size_t(ch) * p * sizeof(float))) {}
    T(T&& o) noexcept : c(o.c), lvl(o.lvl), p(o.p), b(o.b) { o.b = nullptr; }
    T& operator=(T&& o) noexcept {
        if (this != &o) {
            ctx().put(b);
            c = o.c, lvl = o.lvl, p = o.p, b = o.b;
            o.b = nullptr;
        }
        return *this;
    }
    ~T() { ctx().put(b); }
    uint32_t plane() const { return p; }
};

/// A level-0 tensor holding `data` (c x cells of all windows, floats).
T upT(const float* data, int c) {
    T t(c, 0);
    ctx().write(t.b, data, size_t(c) * t.p * sizeof(float));
    return t;
}

uint32_t groups(uint32_t n) { return (n + 63) / 64; }

/// int8 weights of a Conv on the GPU: w packed 4 per word in the order
/// j = (c, ky, kx), scales, bias.
struct ConvW {
    B wq, sw, bias;
    uint32_t jn = 0;
};

std::map<const void*, std::unique_ptr<ConvW>>& convCache() {
    static std::map<const void*, std::unique_ptr<ConvW>> m;
    return m;
}
std::map<const void*, B>& floatCache() {
    static std::map<const void*, B> m;
    return m;
}

const ConvW& weights(const Conv& c) {
    auto& slot = convCache()[&c];
    if (slot) return *slot;
    auto w = std::make_unique<ConvW>();
    const int kk = c.k * c.k, jn = c.cin * kk, jp = (jn + 1) / 2, words = (jn + 3) / 4;
    const bool pairs = c.k > 1 && c.stride == 1;   // Conv::load stored kxk stride 1 in channel pairs
    std::vector<uint32_t> wq(size_t(c.cout) * words, 0u);
    // 1x1 and stride k: word j / 4 of row co holds j = (c, ky, kx). k x k stride 1
    // (qconvk.comp, cin a multiple of 4): word (co * kk + tap) * cin / 4 + c / 4.
    for (int co = 0; co < c.cout; ++co)
        for (int j = 0; j < jn; ++j) {
            const int ch = j / kk, t = j % kk;
            const size_t at = pairs ? (size_t(ch / 2) * kk + t) * 2 + size_t(ch % 2) : size_t(j);
            const int16_t v = c.qw[size_t(co) * jp * 2 + at];
            const size_t word = pairs ? (size_t(co) * kk + t) * size_t(c.cin / 4) + size_t(ch / 4) : size_t(co) * words + size_t(j / 4);
            const int byte = pairs ? ch % 4 : j % 4;
            wq[word] |= (uint32_t(uint8_t(int8_t(v)))) << (8 * byte);
        }
    std::vector<float> bias(size_t(c.cout), 0.f);
    for (int co = 0; co < c.cout; ++co) bias[size_t(co)] = c.b ? c.b[co] : 0.f;
    w->wq = B(ctx().upload(wq.data(), wq.size() * 4));
    w->sw = B(ctx().upload(c.qs.data(), c.qs.size() * 4));
    w->bias = B(ctx().upload(bias.data(), bias.size() * 4));
    w->jn = uint32_t(jn);
    slot = std::move(w);
    return *slot;
}

Buf* floats(const float* p, size_t n) {
    auto& slot = floatCache()[p];
    if (!slot.b) slot = B(ctx().upload(p, n * sizeof(float)));
    return slot.b;
}

/// Per-pixel quantisation of x (mode 0: 1x1, mode 1: k x k stride k), then the product.
T conv1(const T& x, const Conv& cv, int epi = 0, T* into = nullptr) {
    Ctx& g = ctx();
    const ConvW& w = weights(cv);
    const bool strided = cv.k > 1;   // k x k stride k: k = 2, one level down
    if (strided && cv.k != 2) throw std::runtime_error("stride other than 2");
    const int lo = strided ? x.lvl + 1 : x.lvl;
    const uint32_t P = Wins::cur->tot[lo], words = (w.jn + 3) / 4;
    B q(g.get(size_t(words) * P * 4)), sx(g.get(size_t(P) * 4));
    const uint32_t pq[6] = {P, w.jn, strided ? 1u : 0u, uint32_t(cv.k), uint32_t(x.lvl), x.plane()};
    // Small tensors (the spots' windows): 4 threads per pixel (quantl.comp)
    // and 4 outputs per thread in the product (qgemm4), the same values.
    // OM_MAPGEN_GPU_QL = cells below which (default 32768; measuring).
    static const uint32_t qlBelow = [] {
        const char* e = std::getenv("OM_MAPGEN_GPU_QL");
        return e && *e ? uint32_t(std::strtoul(e, nullptr, 10)) : uint32_t(32768);
    }();
    if (P < qlBelow) g.run(kQuantL, {x.b, q.b, sx.b}, pq, sizeof pq, (P + 15) / 16);
    else g.run(kQuant, {x.b, q.b, sx.b}, pq, sizeof pq, groups(P));
    T y;
    if (!into) y = T(cv.cout, lo);
    struct {
        uint32_t P, jn, epi, sxConst;
        float sxv;
        uint32_t cout;
    } pg{P, w.jn, uint32_t(epi), 0u, 0.f, uint32_t(cv.cout)};
    if (P < qlBelow)
        g.run(kQGemm4, {q.b, sx.b, w.wq.b, w.sw.b, w.bias.b, into ? into->b : y.b}, &pg, sizeof pg, groups(P),
              (uint32_t(cv.cout) + 3) / 4);
    else
        g.run(kQGemm, {q.b, sx.b, w.wq.b, w.sw.b, w.bias.b, into ? into->b : y.b}, &pg, sizeof pg, groups(P),
              (uint32_t(cv.cout) + 15) / 16);
    return y;
}

/// GroupNorm statistics of x -> per channel (m, sc, sh) as NormOf in net.cpp.
/// The CPU's thread pool while a network runs: GroupNorm statistics on the
/// CPU, straight from the (shared, host-visible) GPU memory. The sums are a
/// serial chain of double additions per lane (a fixed order, for the same
/// bits); on the GPU that chain is slow (gstats.comp, OM_MAPGEN_GPU_STATS=gpu).
Pool* cpuPool = nullptr;

B normParams(const T& x, const float* gamma, const float* beta) {
    Ctx& g = ctx();
    const int per = x.c / 8, n = Wins::cur->n;
    const uint32_t P = x.plane(), lvl = uint32_t(x.lvl);
    double mean[8], inv[8];
    // Where: on the GPU without waiting (gstats + gfinal) for small tensors
    // and wherever the CPU cannot read GPU memory fast; on the CPU (its own
    // code, reading the host-cached memory, n5) for large ones, where the
    // serial chains of gstats are slow. OM_MAPGEN_GPU_STATS = cpu / gpu /
    // cells from which the CPU counts (default 16384; measuring).
    static const size_t cpuFrom = [&g] {
        const char* e = std::getenv("OM_MAPGEN_GPU_STATS");
        if (e && std::strcmp(e, "cpu") == 0) return size_t(0);
        if (e && std::strcmp(e, "gpu") == 0) return SIZE_MAX;
        if (e && *e) return size_t(std::strtoull(e, nullptr, 10));
        return g.cached && !g.devMem ? size_t(16384) : SIZE_MAX;
    }();
    // Several windows: always on the GPU, each window on its own (the
    // batches need shaderInt64, see tileFeatures); small windows in one
    // dispatch (gnorm.comp: one workgroup per window).
    if (g.int64 && n > 1 && x.c * 8 <= 1024 && Wins::cur->most[x.lvl] <= 4096) {
        B nm(g.get(size_t(n) * x.c * 3 * 4));
        const uint32_t pn[4] = {P, uint32_t(x.c), uint32_t(per), lvl};
        g.run(kGNorm, {x.b, nullptr, floats(gamma, size_t(x.c)), floats(beta, size_t(x.c)), nm.b}, pn, sizeof pn,
              uint32_t(n));
        return nm;
    }
    if (g.int64 && (P < cpuFrom || n > 1)) {
        B lanes(g.get(size_t(n) * x.c * 8 * sizeof(double))), meanBuf(g.get(size_t(n) * 8 * sizeof(double))),
            nm(g.get(size_t(n) * x.c * 3 * 4));
        Buf* gb = floats(gamma, size_t(x.c));
        Buf* bb = floats(beta, size_t(x.c));
        for (uint32_t mode = 0; mode < 2; ++mode) {
            const uint32_t ps[5] = {P, uint32_t(x.c), uint32_t(per), mode, lvl};
            g.run(kGStats, {x.b, meanBuf.b, lanes.b}, ps, sizeof ps, uint32_t(x.c), uint32_t(n));
            const uint32_t pf[4] = {uint32_t(x.c), uint32_t(per), lvl, mode};
            g.run(kGFinal, {lanes.b, meanBuf.b, gb, bb, nm.b}, pf, sizeof pf, uint32_t(n));
        }
        return nm;
    }
    if (n > 1) throw std::runtime_error("several windows without shaderInt64");
    if (P >= cpuFrom && cpuPool && x.b->p) {
        g.flush();
        const auto t0 = std::chrono::steady_clock::now();
        groupStatsOf(static_cast<const float*>(x.b->p), x.c, P, *cpuPool, mean, inv);
        g.cpuStatsSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> nm(size_t(x.c) * 3);
        for (int c = 0; c < x.c; ++c) {
            nm[size_t(c) * 3] = static_cast<float>(mean[c / per]);
            nm[size_t(c) * 3 + 1] = static_cast<float>(inv[c / per]) * gamma[c];
            nm[size_t(c) * 3 + 2] = beta[c];
        }
        return B(g.upload(nm.data(), nm.size() * 4));
    }
    B lanes(g.get(size_t(x.c) * 8 * sizeof(double)));
    std::vector<double> part(size_t(x.c));
    auto pass = [&](uint32_t mode, Buf* meanBuf, double* out, bool squares) {
        const uint32_t pc[5] = {P, uint32_t(x.c), uint32_t(per), mode, lvl};
        g.run(kGStats, {x.b, meanBuf, lanes.b}, pc, sizeof pc, uint32_t(x.c));
        std::vector<double> lv(size_t(x.c) * 8);
        g.read(lanes.b, lv.data(), lv.size() * sizeof(double));
        const double* l = lv.data();
        for (int c = 0; c < x.c; ++c) {
            double s = 0;
            for (int k = 0; k < 8; ++k) s += l[size_t(c) * 8 + size_t(k)];
            part[size_t(c)] = s;
        }
        for (int gr = 0; gr < 8; ++gr) {
            double s = 0;
            for (int c = gr * per; c < (gr + 1) * per; ++c) s += part[size_t(c)];
            out[gr] = squares ? 1.0 / std::sqrt(s / (double(per) * double(P)) + 1e-5) : s / (double(per) * double(P));
        }
    };
    pass(0, nullptr, mean, false);
    B meanBuf(g.upload(mean, sizeof mean));
    pass(1, meanBuf.b, inv, true);
    std::vector<float> nm(size_t(x.c) * 3);
    for (int c = 0; c < x.c; ++c) {
        nm[size_t(c) * 3] = static_cast<float>(mean[c / per]);
        nm[size_t(c) * 3 + 1] = static_cast<float>(inv[c / per]) * gamma[c];
        nm[size_t(c) * 3 + 2] = beta[c];
    }
    return B(g.upload(nm.data(), nm.size() * 4));
}

void sep(T& x, const Sep& s) {
    Ctx& g = ctx();
    B nm = normParams(x, s.ng, s.nb);
    T d(s.c, x.lvl);
    const uint32_t pc[3] = {x.plane(), uint32_t(x.lvl), uint32_t(x.c)};
    g.run(kNormDw, {x.b, d.b, floats(s.aw, size_t(s.c) * 25), floats(s.ab, size_t(s.c)), nm.b}, pc, sizeof pc,
          groups(x.plane()), uint32_t(s.c));
    T e = conv1(d, s.b, 1);
    conv1(e, s.cc, 2, &x);
}

void addUp2(T& into, const T& s) {
    const uint32_t pc[3] = {into.plane(), s.plane(), uint32_t(into.lvl)};
    ctx().run(kAddUp2, {into.b, s.b}, pc, sizeof pc, groups(into.plane()), uint32_t(into.c));
}

void body(T& h, const Body& b) {
    for (const Sep& s : b.v1) sep(h, s);
    T a = conv1(h, b.d1);
    for (const Sep& s : b.h1) sep(a, s);
    T c = conv1(a, b.d2);
    for (const Sep& s : b.h2) sep(c, s);
    addUp2(a, conv1(c, b.u2));
    for (const Sep& s : b.h3) sep(a, s);
    addUp2(h, conv1(a, b.u1));
    for (const Sep& s : b.v2) sep(h, s);
    B nm = normParams(h, b.ng, b.nb);
    const uint32_t P = h.plane(), pa[3] = {P, uint32_t(h.lvl), uint32_t(h.c)};
    ctx().run(kNormApply, {h.b, nullptr, nullptr, nullptr, nm.b}, pa, sizeof pa, groups(P), uint32_t(h.c));
}

/// Whether qconvk.comp takes this k x k convolution (int8, channels in fours).
bool einOk(const Conv& c) { return c.k > 1 && c.stride == 1 && c.int8 && c.cin % 4 == 0; }

/// k x k, stride 1, int8 with one scale for the whole input (qconvK in net.cpp).
T einConv(const T& x, const Conv& ein) {
    Ctx& g = ctx();
    const uint32_t P = x.plane();
    const int W = x.c, n = Wins::cur->n;
    B mx(g.get(size_t(n) * W * 4)), sc(g.get(size_t(n) * 8));
    const uint32_t pm[2] = {P, uint32_t(W)};
    g.run(kChMax, {x.b, mx.b}, pm, sizeof pm, uint32_t(W), uint32_t(n));
    const uint32_t nc = uint32_t(W);
    g.run(kScale, {mx.b, sc.b}, &nc, sizeof nc, uint32_t(n));
    B q(g.get(size_t((W + 3) / 4) * P * 4));
    const uint32_t pq[2] = {P, uint32_t(W)};
    g.run(kQuantG, {x.b, q.b, sc.b}, pq, sizeof pq, groups(P));
    const ConvW& ew = weights(ein);
    T hh(ein.cout, 0);
    struct {
        uint32_t P, unused, cin, k;
        float sxv;
        uint32_t cout;
    } pk{P, 0u, uint32_t(ein.cin), uint32_t(ein.k), 0.f, uint32_t(ein.cout)};
    g.run(kQConvK, {q.b, sc.b, ew.wq.b, ew.sw.b, ew.bias.b, hh.b}, &pk, sizeof pk, groups(P),
          (uint32_t(ein.cout) + 15) / 16);
    return hh;
}

}  // namespace

int mode(const Pool& pool) {
    static const int env = [] {
        const char* e = std::getenv("OM_MAPGEN_GPU");
        if (!e || !*e) return -1;
        if (std::strcmp(e, "0") == 0) return 0;
        return std::strcmp(e, "check") == 0 ? 2 : 1;
    }();
    return env >= 0 ? env : pool.gpu() ? 1 : 0;
}

void verified(const char* what, bool same) {
    if (same) return;
    std::lock_guard<std::mutex> lk(ctxLock());
    Ctx& g = ctx();
    if (g.ok) std::fprintf(stderr, "op2maplib gpu: %s differs from the CPU, GPU switched off\n", what);
    g.ok = false;
}

void dropWeights() {
    if (!ctxMade) return;
    std::lock_guard<std::mutex> lk(ctxLock());
    ctx().flush();
    convCache().clear();
    floatCache().clear();
}

std::string deviceName() {
    std::lock_guard<std::mutex> lk(ctxLock());
    Ctx& g = ctx();
    if (!g.ok) return std::string();
    return g.name + (g.dot ? ", int8 dot" : "") + (g.cached ? ", cached memory" : "");
}

size_t peakBytes() {
    std::lock_guard<std::mutex> lk(ctxLock());
    return ctx().peak;
}

bool sketchRun(const SketchNet& net, int h, int w, const int32_t* wall, const int32_t* ground, const int32_t* zone,
               Act& wallLogits, Act& groundLogits, Pool& pool) {
    std::lock_guard<std::mutex> lk(ctxLock());
    Ctx& g = ctx();
    if (!g.ok) return false;
    struct PoolScope {
        explicit PoolScope(Pool* p) { cpuPool = p; }
        ~PoolScope() { cpuPool = nullptr; }
    } poolScope(&pool);
    if (h % 4 || w % 4 || size_t(h) * w > size_t(65535) * 64) return false;   // body: two halvings; dispatch size
    if (!einOk(net.ein)) return false;
    try {
        const uint32_t P = uint32_t(h) * uint32_t(w);
        const int W = net.width;
        Wins wins({{h, w}});
        T x;
        {
            const Act bp = borderPlanes(h, w, 8.f);
            T planes = upT(bp.v.data(), 4);
            x = conv1(planes, net.pos);
            g.flush();   // planes is returned to the pool below and could be overwritten by the next upload
        }
        B idx;
        {
            std::vector<int32_t> d(size_t(P) * 3);
            std::memcpy(d.data(), wall, size_t(P) * 4);
            std::memcpy(d.data() + P, ground, size_t(P) * 4);
            std::memcpy(d.data() + 2 * size_t(P), zone, size_t(P) * 4);
            idx = B(g.upload(d.data(), d.size() * 4));
        }
        auto& emb = floatCache()[&net.ew];
        if (!emb.b) {
            std::vector<float> e(size_t(19) * W);
            std::memcpy(e.data(), net.ew, size_t(10) * W * 4);
            std::memcpy(e.data() + size_t(10) * W, net.eb, size_t(6) * W * 4);
            std::memcpy(e.data() + size_t(16) * W, net.ez, size_t(3) * W * 4);
            emb = B(g.upload(e.data(), e.size() * 4));
        }
        const uint32_t pe[2] = {P, uint32_t(W)};
        g.run(kEmbed, {x.b, idx.b, emb.b}, pe, sizeof pe, groups(P), uint32_t(W));
        T hh = einConv(x, net.ein);
        x = T();
        body(hh, net.body);
        T lw = conv1(hh, net.ow), lg = conv1(hh, net.ob);
        wallLogits = Act(lw.c, h, w, Act::Uninit{});
        groundLogits = Act(lg.c, h, w, Act::Uninit{});
        g.read(lw.b, wallLogits.v.data(), wallLogits.v.size() * sizeof(float));
        g.read(lg.b, groundLogits.v.data(), groundLogits.v.size() * sizeof(float));
        lw = T();
        lg = T();
        hh = T();
        g.trim();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "op2maplib gpu: sketch failed (%s), CPU used\n", e.what());
        g.ok = false;
        return false;
    }
}

}  // namespace om::nn::gpu

namespace om::nn::gpu {

namespace {

/// One call of tileFeatures waiting for the GPU.
struct Job {
    const TileNet* net;
    int h, w;
    const int32_t* tiles;
    const Act* pos;
    const Act* sketch;
    Act* out;
    int state = 0;   ///< 0 waiting, 1 done, 2 failed (the caller uses the CPU)
};

/// The tile network's body for the windows of `jobs` (one network) in the
/// same dispatches; the caller holds ctxLock.
bool tileRun(const TileNet& net, const std::vector<Job*>& jobs, Pool& pool) {
    Ctx& g = ctx();
    if (!g.ok) return false;
    struct PoolScope {
        explicit PoolScope(Pool* p) { cpuPool = p; }
        ~PoolScope() { cpuPool = nullptr; }
    } poolScope(&pool);
    try {
        const int W = net.width;
        std::vector<std::pair<int, int>> hw;
        for (const Job* j : jobs) hw.emplace_back(j->h, j->w);
        Wins wins(hw);
        const uint32_t P = wins.tot[0];
        T x;
        {
            // the inputs of all windows side by side in each channel plane
            T planes, k;
            B idx;
            if (jobs.size() == 1) {
                planes = upT(jobs[0]->pos->v.data(), 4);
                k = upT(jobs[0]->sketch->v.data(), W);
                idx = B(g.upload(jobs[0]->tiles, size_t(P) * 4));
            } else {
                std::vector<float> pv(size_t(4) * P), kv(size_t(W) * P);
                std::vector<int32_t> tv(P);
                size_t off = 0;
                for (const Job* j : jobs) {
                    const size_t n = size_t(j->h) * j->w;
                    for (int c = 0; c < 4; ++c) std::memcpy(&pv[size_t(c) * P + off], j->pos->ch(c), n * 4);
                    for (int c = 0; c < W; ++c) std::memcpy(&kv[size_t(c) * P + off], j->sketch->ch(c), n * 4);
                    std::memcpy(&tv[off], j->tiles, n * 4);
                    off += n;
                }
                planes = upT(pv.data(), 4);
                k = upT(kv.data(), W);
                idx = B(g.upload(tv.data(), tv.size() * 4));
            }
            x = conv1(planes, net.pos);
            const uint32_t pe[2] = {P, uint32_t(W)};
            g.run(kEmbedT, {x.b, idx.b, floats(net.emb, size_t(net.vocab + 2) * W), k.b}, pe, sizeof pe, groups(P),
                  uint32_t(W));
            g.flush();   // planes, idx and k go back to the pool
        }
        T hh = einConv(x, net.ein);
        x = T();
        body(hh, net.body);
        if (jobs.size() == 1) {
            Job& j = *jobs[0];
            *j.out = Act(hh.c, j.h, j.w, Act::Uninit{});
            g.read(hh.b, j.out->v.data(), j.out->v.size() * sizeof(float));
        } else {
            std::vector<float> all(size_t(hh.c) * P);
            g.read(hh.b, all.data(), all.size() * sizeof(float));
            size_t off = 0;
            for (Job* j : jobs) {
                const size_t n = size_t(j->h) * j->w;
                *j->out = Act(hh.c, j->h, j->w, Act::Uninit{});
                for (int c = 0; c < hh.c; ++c) std::memcpy(j->out->ch(c), &all[size_t(c) * P + off], n * 4);
                off += n;
            }
        }
        hh = T();
        g.trim();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "op2maplib gpu: tile network failed (%s), CPU used\n", e.what());
        g.ok = false;
        return false;
    }
}

/// Small windows waiting for the next batch.
std::mutex queueMu;
std::condition_variable queueCv;
std::vector<Job*> queue;
bool leading = false;

}  // namespace

bool tileFeatures(const TileNet& net, int h, int w, const int32_t* tiles, const Act& posPlanes, const Act& sketch,
                  Act& out, Pool& pool) {
    // Large windows (fill) run on their own, waiting for the GPU. Small ones
    // (the spots of patch, close gaps and mend, many threads at once) go in
    // batches: one GPU call costs ~140 dispatches whatever the size (n5: ~5 ms
    // for a 20x20 window, one CPU thread ~12 ms), so the windows that come in
    // while a batch runs go together in the next one, in the same dispatches.
    // OM_MAPGEN_GPU_WAIT = cells from which a window runs alone (default
    // 4096); OM_MAPGEN_GPU_BATCH = windows per batch at most (default 32; 0 =
    // no batches: a small window runs on the CPU while the GPU is busy, as
    // before); OM_MAPGEN_GPU_BATCH_CELLS = cells per batch at most (default
    // 65536, GPU memory). Measuring.
    auto envNum = [](const char* name, size_t def) {
        const char* e = std::getenv(name);
        return e && *e ? size_t(std::strtoull(e, nullptr, 10)) : def;
    };
    static const size_t waitFrom = envNum("OM_MAPGEN_GPU_WAIT", 4096), batchMax = envNum("OM_MAPGEN_GPU_BATCH", 32),
                        batchCells = envNum("OM_MAPGEN_GPU_BATCH_CELLS", 65536);
    const size_t cells = size_t(h) * w;
    if (h % 4 || w % 4 || cells > size_t(65535) * 64 || !einOk(net.ein)) return false;
    Job job{&net, h, w, tiles, &posPlanes, &sketch, &out};
    if (cells >= waitFrom || batchMax <= 1) {
        std::unique_lock<std::mutex> lk(ctxLock(), std::defer_lock);
        if (cells >= waitFrom) lk.lock();
        else if (!lk.try_lock()) return false;
        const auto tb = std::chrono::steady_clock::now();
        const bool ok = tileRun(net, {&job}, pool);
        Ctx& g = ctx();
        g.singleSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        ++g.singles;
        g.singleCells += long(cells);
        return ok;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> q(queueMu);
    queue.push_back(&job);
    while (job.state == 0) {
        if (leading) {
            queueCv.wait(q);
            continue;
        }
        // Lead the next batch: the waiting windows of the first one's network, in order.
        leading = true;
        std::vector<Job*> take, keep;
        size_t sum = 0;
        for (Job* j : queue) {
            const size_t n = size_t(j->h) * j->w;
            if (j->net == queue.front()->net && take.size() < batchMax && (take.empty() || sum + n <= batchCells)) {
                take.push_back(j);
                sum += n;
            } else {
                keep.push_back(j);
            }
        }
        queue.swap(keep);
        q.unlock();
        bool ok;
        std::vector<char> alone(take.size(), 0);   // without shaderInt64: each on its own (1 done, 2 failed)
        {
            std::lock_guard<std::mutex> lk(ctxLock());
            Ctx& g = ctx();
            ok = g.ok;
            if (ok && take.size() > 1 && !g.int64) {   // batches need shaderInt64 (normParams): one by one
                for (size_t i = 0; i < take.size(); ++i) alone[i] = tileRun(*take[i]->net, {take[i]}, pool) ? 1 : 2;
            } else if (ok && take.size() > 1) {
                const auto tb = std::chrono::steady_clock::now();
                ok = tileRun(*take.front()->net, take, pool);
                g.batchSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
                ++g.batches;
                g.batchWindows += long(take.size());
                g.batchCells += long(sum);
            } else if (ok) {
                ok = tileRun(*take.front()->net, take, pool);
            }
        }
        q.lock();
        for (size_t i = 0; i < take.size(); ++i) take[i]->state = alone[i] ? alone[i] : ok ? 1 : 2;
        leading = false;
        queueCv.notify_all();
    }
    ctx().waitSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();   // under queueMu
    return job.state == 1;
}

}  // namespace om::nn::gpu
