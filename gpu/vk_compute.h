// Headless Vulkan 1.4 Compute Runtime for Goose `embed_shader("comp", ...)`.
//
// Zero external header dependencies: dynamically loads libvulkan.so.1 via dlopen
// with minimal ABI-exact Vulkan 1.0/1.1 C definitions. Selects the discrete GPU
// (e.g. NVIDIA GeForce RTX 5080), allocates device-local VRAM buffers with
// staging transfers, extracts SPIR-V directly from Goose's "GSHD" shader bundle,
// and dispatches compute pipelines with zero window/UI creation.

#ifdef __APPLE__
#include "metal_compute.h"
#else

#define _POSIX_C_SOURCE 200112L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Minimal Vulkan 1.0/1.1 ABI types & constants (64-bit Linux)
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

typedef struct VkInstance_T*             VkInstance;
typedef struct VkPhysicalDevice_T*       VkPhysicalDevice;
typedef struct VkDevice_T*               VkDevice;
typedef struct VkQueue_T*                VkQueue;
typedef struct VkCommandBuffer_T*        VkCommandBuffer;
typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;

#define VK_SUCCESS 0
#define VK_NULL_HANDLE 0ULL
#define VK_WHOLE_SIZE (~0ULL)

#define VK_STRUCTURE_TYPE_APPLICATION_INFO                  0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO                       4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 8
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO             9
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         16
#define VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO        17
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         42
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER                    46
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES   1000082000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES         1000083000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES   1000211000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR 1000506000

#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2
#define VK_QUEUE_GRAPHICS_BIT 0x00000001
#define VK_QUEUE_COMPUTE_BIT  0x00000002
#define VK_QUEUE_TRANSFER_BIT 0x00000004
#define VK_FENCE_CREATE_SIGNALED_BIT 0x00000001
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 0x00000001
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020
#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_SHARING_MODE_CONCURRENT 1
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT 0x00000008
#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800
#define VK_PIPELINE_STAGE_TRANSFER_BIT 0x00001000
#define VK_PIPELINE_STAGE_HOST_BIT 0x00004000
#define VK_ACCESS_SHADER_READ_BIT 0x00000020
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000040
#define VK_ACCESS_TRANSFER_READ_BIT 0x00000800
#define VK_ACCESS_TRANSFER_WRITE_BIT 0x00001000
#define VK_ACCESS_HOST_READ_BIT 0x00002000

typedef struct {
    int32_t sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion, driverVersion, vendorID, deviceID;
    int32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint64_t limits_and_sparse[128]; // 8-byte aligned oversized pad for VkPhysicalDeviceProperties
} VkPhysicalDeviceProperties;

typedef struct {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex; uint32_t queueCount;
    const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    int32_t sType; void* pNext;
    VkBool32 storageBuffer16BitAccess;
    VkBool32 uniformAndStorageBuffer16BitAccess;
    VkBool32 storagePushConstant16;
    VkBool32 storageInputOutput16;
} VkPhysicalDevice16BitStorageFeatures;

typedef struct {
    int32_t sType; void* pNext;
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
} VkPhysicalDeviceShaderFloat16Int8Features;

typedef struct {
    int32_t sType; void* pNext;
    VkBool32 vulkanMemoryModel;
    VkBool32 vulkanMemoryModelDeviceScope;
    VkBool32 vulkanMemoryModelAvailabilityVisibilityChains;
} VkPhysicalDeviceVulkanMemoryModelFeatures;

typedef struct {
    int32_t sType; void* pNext;
    VkBool32 shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;

typedef struct {
    int32_t sType; void* pNext;
    VkBool32 cooperativeMatrix;
    VkBool32 cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; int32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    int32_t sType; const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    size_t codeSize; const uint32_t* pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t binding; int32_t descriptorType; uint32_t descriptorCount;
    VkFlags stageFlags; const void* pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    VkFlags stageFlags; uint32_t offset; uint32_t size;
} VkPushConstantRange;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    VkFlags stage; VkShaderModule module; const char* pName;
    const void* pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
    int32_t type; uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t maxSets; uint32_t poolSizeCount; const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    int32_t sType; const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    int32_t sType; const void* pNext;
    VkDescriptorSet dstSet; uint32_t dstBinding; uint32_t dstArrayElement;
    uint32_t descriptorCount; int32_t descriptorType;
    const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    int32_t sType; const void* pNext;
    VkCommandPool commandPool; int32_t level; uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    const void* pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkDeviceSize srcOffset, dstOffset, size;
} VkBufferCopy;

typedef struct {
    int32_t sType; const void* pNext;
    VkFlags srcAccessMask; VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    int32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
} VkFenceCreateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
} VkSemaphoreCreateInfo;

typedef struct {
    int32_t sType; const void* pNext; VkFlags flags;
    size_t initialDataSize; const void* pInitialData;
} VkPipelineCacheCreateInfo;

// Function pointers loaded from libvulkan.so.1
static void* g_vk_lib = NULL;
static VkResult (*p_vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
static void     (*p_vkDestroyInstance)(VkInstance, const void*);
static VkResult (*p_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
static void     (*p_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
static void     (*p_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
static void     (*p_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
static VkResult (*p_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
static VkResult (*p_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
static void     (*p_vkDestroyDevice)(VkDevice, const void*);
static void     (*p_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
static VkResult (*p_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
static void     (*p_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
static void     (*p_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
static VkResult (*p_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
static void     (*p_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
static VkResult (*p_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
static VkResult (*p_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
static void     (*p_vkUnmapMemory)(VkDevice, VkDeviceMemory);
static VkResult (*p_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
static void     (*p_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*);
static VkResult (*p_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
static void     (*p_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*);
static VkResult (*p_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
static void     (*p_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
static VkResult (*p_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
static void     (*p_vkDestroyPipeline)(VkDevice, VkPipeline, const void*);
static VkResult (*p_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
static void     (*p_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*);
static VkResult (*p_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
static void     (*p_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
static VkResult (*p_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
static void     (*p_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*);
static VkResult (*p_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
static VkResult (*p_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
static VkResult (*p_vkEndCommandBuffer)(VkCommandBuffer);
static VkResult (*p_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
static void     (*p_vkCmdBindPipeline)(VkCommandBuffer, int32_t, VkPipeline);
static void     (*p_vkCmdBindDescriptorSets)(VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
static void     (*p_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
static void     (*p_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
static void     (*p_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
static VkResult (*p_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
static VkResult (*p_vkQueueWaitIdle)(VkQueue);
static VkResult (*p_vkCreatePipelineCache)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*);
static void     (*p_vkDestroyPipelineCache)(VkDevice, VkPipelineCache, const void*);
static VkResult (*p_vkCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
static void     (*p_vkDestroySemaphore)(VkDevice, VkSemaphore, const void*);
static VkResult (*p_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
static void     (*p_vkDestroyFence)(VkDevice, VkFence, const void*);
static VkResult (*p_vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
static VkResult (*p_vkResetFences)(VkDevice, uint32_t, const VkFence*);

#define MAX_BUFS 4096
#define MAX_PIPES 4096
#define MAX_PIPE_CACHE 512

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    void* mapped;
    int in_use;
} BufSlot;

typedef struct {
    VkDescriptorSetLayout dsl_ro;
    VkDescriptorSetLayout dsl_rw;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkDescriptorSet ds_ro;
    VkDescriptorSet ds_rw;
    int n_ro;
    int n_rw;
    int shared;
    int in_use;
} PipeSlot;

typedef struct {
    uint64_t h1;
    uint64_t h2;
    size_t spv_len;
    int n_ro;
    int n_rw;
    VkDescriptorSetLayout dsl_ro;
    VkDescriptorSetLayout dsl_rw;
    VkPipelineLayout layout;
    VkPipeline pipe;
} PipeCacheEntry;

static VkInstance g_inst = NULL;
static VkPhysicalDevice g_phys = NULL;
static VkDevice g_dev = NULL;
static VkQueue g_queue = NULL;
static uint32_t g_qfam = 0;
static VkQueue g_dma_queue = NULL;
static uint32_t g_dma_qfam = 0;
static int g_has_dma_queue = 0;
static VkPhysicalDeviceMemoryProperties g_mem_props;
#define VK_MAX_CMDS 128
static VkCommandPool g_cmd_pool = VK_NULL_HANDLE;
static VkCommandBuffer g_cmds[VK_MAX_CMDS];
static VkCommandBuffer g_xfer_cmd = NULL;
static VkCommandBuffer g_cmd = NULL;
static VkCommandPool g_dma_pool = VK_NULL_HANDLE;
static VkCommandBuffer g_dma_cmds[2] = { NULL, NULL };
static VkSemaphore g_dma_sems[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
static VkFence g_dma_fences[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
static VkFence g_dma_comp_fences[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
static VkPipelineCache g_pipe_cache = VK_NULL_HANDLE;
static PipeCacheEntry g_pipe_dedup[MAX_PIPE_CACHE];
static int g_pipe_dedup_cnt = 0;
static VkBuffer g_stg_buf = VK_NULL_HANDLE;
static VkDeviceMemory g_stg_mem = VK_NULL_HANDLE;
static void* g_stg_mapped = NULL;
static VkDeviceSize g_stg_cap = 0;
static uint64_t g_async_t0 = 0;
static int g_has_sg32_ctrl = 0;
static VkDescriptorPool g_desc_pool = VK_NULL_HANDLE;
static char g_gpu_name[256] = "unknown";
static BufSlot g_bufs[MAX_BUFS];
static PipeSlot g_pipes[MAX_PIPES];

static uint64_t vk_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int find_mem_type(uint32_t bits, VkFlags req) {
    for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (g_mem_props.memoryTypes[i].propertyFlags & req) == req) {
            return (int)i;
        }
    }
    return -1;
}

static int create_raw_buf(VkDeviceSize sz, VkFlags usage, VkFlags mem_flags, VkBuffer* out_b, VkDeviceMemory* out_m) {
    *out_b = VK_NULL_HANDLE;
    *out_m = VK_NULL_HANDLE;
    if (!g_dev || sz == 0) return -1;
    uint32_t qfams[2] = { g_qfam, g_dma_qfam };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz, .usage = usage,
        .sharingMode = g_has_dma_queue ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = g_has_dma_queue ? 2u : 0u,
        .pQueueFamilyIndices = g_has_dma_queue ? qfams : NULL,
    };
    if (p_vkCreateBuffer(g_dev, &bci, NULL, out_b) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    p_vkGetBufferMemoryRequirements(g_dev, *out_b, &mr);
    int mt = find_mem_type(mr.memoryTypeBits, mem_flags);
    if (mt < 0) { p_vkDestroyBuffer(g_dev, *out_b, NULL); *out_b = VK_NULL_HANDLE; return -1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)mt,
    };
    if (p_vkAllocateMemory(g_dev, &mai, NULL, out_m) != VK_SUCCESS) {
        p_vkDestroyBuffer(g_dev, *out_b, NULL); *out_b = VK_NULL_HANDLE; return -1;
    }
    if (p_vkBindBufferMemory(g_dev, *out_b, *out_m, 0) != VK_SUCCESS) {
        p_vkDestroyBuffer(g_dev, *out_b, NULL); *out_b = VK_NULL_HANDLE;
        p_vkFreeMemory(g_dev, *out_m, NULL); *out_m = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

#define LOAD_SYM(name) do { *(void**)(&p_##name) = dlsym(g_vk_lib, #name); if (!p_##name) return -1; } while (0)

int64_t goose_vk_init(void) {
    if (g_dev) return 0;
    g_vk_lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!g_vk_lib) return -1;

    LOAD_SYM(vkCreateInstance); LOAD_SYM(vkDestroyInstance);
    LOAD_SYM(vkEnumeratePhysicalDevices); LOAD_SYM(vkGetPhysicalDeviceProperties);
    LOAD_SYM(vkGetPhysicalDeviceQueueFamilyProperties); LOAD_SYM(vkGetPhysicalDeviceMemoryProperties);
    LOAD_SYM(vkEnumerateDeviceExtensionProperties);
    LOAD_SYM(vkCreateDevice); LOAD_SYM(vkDestroyDevice); LOAD_SYM(vkGetDeviceQueue);
    LOAD_SYM(vkCreateBuffer); LOAD_SYM(vkDestroyBuffer); LOAD_SYM(vkGetBufferMemoryRequirements);
    LOAD_SYM(vkAllocateMemory); LOAD_SYM(vkFreeMemory); LOAD_SYM(vkBindBufferMemory);
    LOAD_SYM(vkMapMemory); LOAD_SYM(vkUnmapMemory);
    LOAD_SYM(vkCreateShaderModule); LOAD_SYM(vkDestroyShaderModule);
    LOAD_SYM(vkCreateDescriptorSetLayout); LOAD_SYM(vkDestroyDescriptorSetLayout);
    LOAD_SYM(vkCreatePipelineLayout); LOAD_SYM(vkDestroyPipelineLayout);
    LOAD_SYM(vkCreateComputePipelines); LOAD_SYM(vkDestroyPipeline);
    LOAD_SYM(vkCreateDescriptorPool); LOAD_SYM(vkDestroyDescriptorPool);
    LOAD_SYM(vkAllocateDescriptorSets); LOAD_SYM(vkUpdateDescriptorSets);
    LOAD_SYM(vkCreateCommandPool); LOAD_SYM(vkDestroyCommandPool);
    LOAD_SYM(vkAllocateCommandBuffers); LOAD_SYM(vkBeginCommandBuffer);
    LOAD_SYM(vkEndCommandBuffer); LOAD_SYM(vkResetCommandBuffer);
    LOAD_SYM(vkCmdBindPipeline); LOAD_SYM(vkCmdBindDescriptorSets);
    LOAD_SYM(vkCmdDispatch); LOAD_SYM(vkCmdCopyBuffer); LOAD_SYM(vkCmdPipelineBarrier);
    LOAD_SYM(vkQueueSubmit); LOAD_SYM(vkQueueWaitIdle);
    LOAD_SYM(vkCreatePipelineCache); LOAD_SYM(vkDestroyPipelineCache);
    LOAD_SYM(vkCreateSemaphore); LOAD_SYM(vkDestroySemaphore);
    LOAD_SYM(vkCreateFence); LOAD_SYM(vkDestroyFence);
    LOAD_SYM(vkWaitForFences); LOAD_SYM(vkResetFences);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "goose-antt-gpu",
        .apiVersion = (1u << 22) | (3u << 12), // Vulkan 1.3 (supports VK_KHR_cooperative_matrix + FP16)
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (p_vkCreateInstance(&ici, NULL, &g_inst) != VK_SUCCESS) return -2;

    uint32_t dev_cnt = 0;
    p_vkEnumeratePhysicalDevices(g_inst, &dev_cnt, NULL);
    if (dev_cnt == 0) return -3;
    VkPhysicalDevice devs[16];
    if (dev_cnt > 16) dev_cnt = 16;
    p_vkEnumeratePhysicalDevices(g_inst, &dev_cnt, devs);

    g_phys = devs[0];
    for (uint32_t i = 0; i < dev_cnt; i++) {
        VkPhysicalDeviceProperties props;
        p_vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g_phys = devs[i];
            snprintf(g_gpu_name, sizeof(g_gpu_name), "%s", props.deviceName);
            break;
        }
        if (i == 0) snprintf(g_gpu_name, sizeof(g_gpu_name), "%s", props.deviceName);
    }

    uint32_t qcnt = 0;
    p_vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qcnt, NULL);
    VkQueueFamilyProperties qprops[16];
    if (qcnt > 16) qcnt = 16;
    p_vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qcnt, qprops);
    g_qfam = 0;
    for (uint32_t i = 0; i < qcnt; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g_qfam = i; break; }
    }
    g_dma_qfam = g_qfam;
    g_has_dma_queue = 0;
    for (uint32_t i = 0; i < qcnt; i++) {
        VkFlags f = qprops[i].queueFlags;
        if (i != g_qfam && (f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
            g_dma_qfam = i;
            g_has_dma_queue = 1;
            break;
        }
    }

    // Probe for VK_KHR_cooperative_matrix (Blackwell/Ampere/Ada Tensor Cores in Vulkan 1.3+)
    int has_coop_mat = 0;
    uint32_t ext_cnt = 0;
    if (p_vkEnumerateDeviceExtensionProperties(g_phys, NULL, &ext_cnt, NULL) == VK_SUCCESS && ext_cnt > 0) {
        VkExtensionProperties* exts = (VkExtensionProperties*)malloc((size_t)ext_cnt * sizeof(VkExtensionProperties));
        if (exts) {
            if (p_vkEnumerateDeviceExtensionProperties(g_phys, NULL, &ext_cnt, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < ext_cnt; i++) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) {
                        has_coop_mat = 1;
                        break;
                    }
                }
            }
            free(exts);
        }
    }

    typedef struct { int32_t sType; const void* pNext; uint32_t subgroupSizeControl; uint32_t computeFullSubgroups; } VkSgCtrlFeat;
    typedef struct { int32_t sType; const void* pNext; uint32_t storageBuffer8BitAccess; uint32_t uniformAndStorageBuffer8BitAccess; uint32_t storagePushConstant8; } Vk8BitFeat;
    VkSgCtrlFeat sg_feat = {
        .sType = 1000225002, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
        .pNext = NULL, .subgroupSizeControl = 1, .computeFullSubgroups = 1,
    };
    Vk8BitFeat s8_feat = {
        .sType = 1000177001, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES
        .pNext = &sg_feat, .storageBuffer8BitAccess = 1,
        .uniformAndStorageBuffer8BitAccess = 0, .storagePushConstant8 = 0,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_feat = {
        .sType = 1000280000, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
        .pNext = &s8_feat, .shaderIntegerDotProduct = 1,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = &dp4a_feat, .cooperativeMatrix = 1, .cooperativeMatrixRobustBufferAccess = 0,
    };
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
        .pNext = &cm_feat, .vulkanMemoryModel = 1, .vulkanMemoryModelDeviceScope = 1,
        .vulkanMemoryModelAvailabilityVisibilityChains = 0,
    };
    VkPhysicalDeviceShaderFloat16Int8Features f16_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        .pNext = &vmm_feat, .shaderFloat16 = 1, .shaderInt8 = 1,
    };
    VkPhysicalDevice16BitStorageFeatures s16_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .pNext = &f16_feat, .storageBuffer16BitAccess = 1,
        .uniformAndStorageBuffer16BitAccess = 0, .storagePushConstant16 = 0, .storageInputOutput16 = 0,
    };
    const char* dev_exts[1] = { "VK_KHR_cooperative_matrix" };

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qcis[2];
    uint32_t qci_cnt = 1;
    qcis[0] = (VkDeviceQueueCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g_qfam, .queueCount = 1, .pQueuePriorities = &prio,
    };
    if (g_has_dma_queue) {
        qcis[1] = (VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = g_dma_qfam, .queueCount = 1, .pQueuePriorities = &prio,
        };
        qci_cnt = 2;
    }
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = has_coop_mat ? (const void*)&s16_feat : (const void*)&dp4a_feat,
        .queueCreateInfoCount = qci_cnt, .pQueueCreateInfos = qcis,
        .enabledExtensionCount = has_coop_mat ? 1u : 0u,
        .ppEnabledExtensionNames = has_coop_mat ? dev_exts : NULL,
    };
    g_has_sg32_ctrl = 1;
    if (p_vkCreateDevice(g_phys, &dci, NULL, &g_dev) != VK_SUCCESS) {
        g_has_sg32_ctrl = 0;
        dp4a_feat.pNext = NULL;
        dci.pNext = &dp4a_feat;
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = NULL;
        if (p_vkCreateDevice(g_phys, &dci, NULL, &g_dev) != VK_SUCCESS) {
            dci.pNext = NULL;
            if (p_vkCreateDevice(g_phys, &dci, NULL, &g_dev) != VK_SUCCESS) return -4;
        }
    }
    p_vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);
    if (g_has_dma_queue) p_vkGetDeviceQueue(g_dev, g_dma_qfam, 0, &g_dma_queue);
    else g_dma_queue = g_queue;
    p_vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem_props);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_qfam,
    };
    if (p_vkCreateCommandPool(g_dev, &cpci, NULL, &g_cmd_pool) != VK_SUCCESS) return -5;
    VkCommandBuffer all_cmds[VK_MAX_CMDS + 1];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = VK_MAX_CMDS + 1,
    };
    if (p_vkAllocateCommandBuffers(g_dev, &cbai, all_cmds) != VK_SUCCESS) return -6;
    for (int i = 0; i < VK_MAX_CMDS; i++) g_cmds[i] = all_cmds[i];
    g_xfer_cmd = all_cmds[VK_MAX_CMDS];
    g_cmd = g_cmds[0];

    VkCommandPoolCreateInfo dp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_dma_qfam,
    };
    if (p_vkCreateCommandPool(g_dev, &dp_ci, NULL, &g_dma_pool) != VK_SUCCESS) return -8;
    VkCommandBufferAllocateInfo dcb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_dma_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2,
    };
    if (p_vkAllocateCommandBuffers(g_dev, &dcb_ai, g_dma_cmds) != VK_SUCCESS) return -9;
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
    for (int i = 0; i < 2; i++) {
        if (p_vkCreateSemaphore(g_dev, &sci, NULL, &g_dma_sems[i]) != VK_SUCCESS) return -10;
        if (p_vkCreateFence(g_dev, &fci, NULL, &g_dma_fences[i]) != VK_SUCCESS) return -11;
        if (p_vkCreateFence(g_dev, &fci, NULL, &g_dma_comp_fences[i]) != VK_SUCCESS) return -12;
    }
    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    (void)p_vkCreatePipelineCache(g_dev, &pcci, NULL, &g_pipe_cache);
    g_pipe_dedup_cnt = 0;

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 65536 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 8192, .poolSizeCount = 1, .pPoolSizes = &dps,
    };
    if (p_vkCreateDescriptorPool(g_dev, &dpci, NULL, &g_desc_pool) != VK_SUCCESS) return -7;
    return 0;
}

void goose_vk_print_device(void) {
    printf("Vulkan GPU: %s\n", g_gpu_name);
}

static inline int64_t goose_vk_buf_create(int64_t size_bytes) {
    if (!g_dev || size_bytes <= 0) return -1;
    int slot = -1;
    for (int i = 0; i < MAX_BUFS; i++) if (!g_bufs[i].in_use) { slot = i; break; }
    if (slot < 0) return -1;
    if (create_raw_buf((VkDeviceSize)size_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        &g_bufs[slot].buf, &g_bufs[slot].mem) != 0) return -1;
    g_bufs[slot].size = (VkDeviceSize)size_bytes;
    g_bufs[slot].mapped = NULL;
    g_bufs[slot].in_use = 1;
    return slot;
}

static inline int64_t goose_vk_buf_create_host(int64_t size_bytes) {
    if (!g_dev || size_bytes <= 0) return -1;
    int slot = -1;
    for (int i = 0; i < MAX_BUFS; i++) if (!g_bufs[i].in_use) { slot = i; break; }
    if (slot < 0) return -1;
    // Prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED for fast CPU read/write
    if (create_raw_buf((VkDeviceSize)size_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        &g_bufs[slot].buf, &g_bufs[slot].mem) != 0) {
        if (create_raw_buf((VkDeviceSize)size_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &g_bufs[slot].buf, &g_bufs[slot].mem) != 0) return -1;
    }
    void* ptr = NULL;
    if (p_vkMapMemory(g_dev, g_bufs[slot].mem, 0, (VkDeviceSize)size_bytes, 0, &ptr) != VK_SUCCESS || !ptr) {
        p_vkDestroyBuffer(g_dev, g_bufs[slot].buf, NULL);
        p_vkFreeMemory(g_dev, g_bufs[slot].mem, NULL);
        return -1;
    }
    g_bufs[slot].size = (VkDeviceSize)size_bytes;
    g_bufs[slot].mapped = ptr;
    g_bufs[slot].in_use = 1;
    return slot;
}

static int ensure_staging_buf(VkDeviceSize n_bytes) {
    if (g_stg_buf != VK_NULL_HANDLE && g_stg_cap >= n_bytes) return 0;
    if (g_stg_buf != VK_NULL_HANDLE) {
        if (g_stg_mapped) { p_vkUnmapMemory(g_dev, g_stg_mem); g_stg_mapped = NULL; }
        p_vkDestroyBuffer(g_dev, g_stg_buf, NULL);
        p_vkFreeMemory(g_dev, g_stg_mem, NULL);
        g_stg_buf = VK_NULL_HANDLE; g_stg_mem = VK_NULL_HANDLE; g_stg_cap = 0;
    }
    VkDeviceSize alloc_sz = n_bytes < (16ULL * 1024ULL * 1024ULL) ? (16ULL * 1024ULL * 1024ULL) : n_bytes;
    if (create_raw_buf(alloc_sz,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        &g_stg_buf, &g_stg_mem) != 0) {
        if (create_raw_buf(alloc_sz,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &g_stg_buf, &g_stg_mem) != 0) return -1;
    }
    if (p_vkMapMemory(g_dev, g_stg_mem, 0, alloc_sz, 0, &g_stg_mapped) != VK_SUCCESS || !g_stg_mapped) {
        p_vkDestroyBuffer(g_dev, g_stg_buf, NULL);
        p_vkFreeMemory(g_dev, g_stg_mem, NULL);
        g_stg_buf = VK_NULL_HANDLE; g_stg_mem = VK_NULL_HANDLE; g_stg_mapped = NULL;
        return -1;
    }
    g_stg_cap = alloc_sz;
    return 0;
}

static int64_t transfer_buf_at(int64_t id, int64_t dev_off_bytes, void* host_ptr, int64_t n_bytes, int to_gpu) {
    if (!g_dev || !host_ptr || n_bytes <= 0 || dev_off_bytes < 0 || id < 0 || id >= MAX_BUFS || !g_bufs[id].in_use) return -1;
    if ((VkDeviceSize)(dev_off_bytes + n_bytes) > g_bufs[id].size) return -1;
    if (g_bufs[id].mapped) {
        if (to_gpu) memcpy((uint8_t*)g_bufs[id].mapped + dev_off_bytes, host_ptr, (size_t)n_bytes);
        else memcpy(host_ptr, (uint8_t*)g_bufs[id].mapped + dev_off_bytes, (size_t)n_bytes);
        return 0;
    }
    int use_persistent = ((VkDeviceSize)n_bytes <= (64ULL * 1024ULL * 1024ULL)) && (ensure_staging_buf((VkDeviceSize)n_bytes) == 0);
    VkBuffer stg_b = VK_NULL_HANDLE;
    VkDeviceMemory stg_m = VK_NULL_HANDLE;
    void* mapped = NULL;
    if (use_persistent) {
        stg_b = g_stg_buf;
        mapped = g_stg_mapped;
        if (to_gpu) memcpy(mapped, host_ptr, (size_t)n_bytes);
    } else {
        if (create_raw_buf((VkDeviceSize)n_bytes,
            to_gpu ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &stg_b, &stg_m) != 0) return -1;
        if (p_vkMapMemory(g_dev, stg_m, 0, (VkDeviceSize)n_bytes, 0, &mapped) != VK_SUCCESS || !mapped) {
            p_vkDestroyBuffer(g_dev, stg_b, NULL);
            p_vkFreeMemory(g_dev, stg_m, NULL);
            return -1;
        }
        if (to_gpu) {
            memcpy(mapped, host_ptr, (size_t)n_bytes);
            p_vkUnmapMemory(g_dev, stg_m);
        }
    }

    p_vkResetCommandBuffer(g_xfer_cmd, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (p_vkBeginCommandBuffer(g_xfer_cmd, &bi) != VK_SUCCESS) {
        if (!use_persistent) {
            if (!to_gpu) p_vkUnmapMemory(g_dev, stg_m);
            p_vkDestroyBuffer(g_dev, stg_b, NULL);
            p_vkFreeMemory(g_dev, stg_m, NULL);
        }
        return -1;
    }
    VkBufferCopy cp = {
        .srcOffset = to_gpu ? 0 : (VkDeviceSize)dev_off_bytes,
        .dstOffset = to_gpu ? (VkDeviceSize)dev_off_bytes : 0,
        .size = (VkDeviceSize)n_bytes,
    };
    if (to_gpu) {
        p_vkCmdCopyBuffer(g_xfer_cmd, stg_b, g_bufs[id].buf, 1, &cp);
    } else {
        p_vkCmdCopyBuffer(g_xfer_cmd, g_bufs[id].buf, stg_b, 1, &cp);
        VkMemoryBarrier hbar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        p_vkCmdPipelineBarrier(g_xfer_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hbar, 0, NULL, 0, NULL);
    }
    p_vkEndCommandBuffer(g_xfer_cmd);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_xfer_cmd };
    VkResult sr = p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
    if (sr == VK_SUCCESS) sr = p_vkQueueWaitIdle(g_queue);

    if (!to_gpu && sr == VK_SUCCESS) memcpy(host_ptr, mapped, (size_t)n_bytes);
    if (!use_persistent) {
        if (!to_gpu) p_vkUnmapMemory(g_dev, stg_m);
        p_vkDestroyBuffer(g_dev, stg_b, NULL);
        p_vkFreeMemory(g_dev, stg_m, NULL);
    }
    return (sr == VK_SUCCESS) ? 0 : -1;
}

static int64_t transfer_buf(int64_t id, void* host_ptr, int64_t n_bytes, int to_gpu) {
    return transfer_buf_at(id, 0, host_ptr, n_bytes, to_gpu);
}

static inline int64_t goose_vk_upload_f32(int64_t id, sl_f32 data) {
    return transfer_buf(id, (void*)data.data, data.len * 4, 1);
}

static inline int64_t goose_vk_upload_f32_at(int64_t id, int64_t off_bytes, sl_f32 data) {
    return transfer_buf_at(id, off_bytes, (void*)data.data, data.len * 4, 1);
}

static inline int64_t goose_vk_download_f32(int64_t id, sl_f32 data) {
    return transfer_buf(id, (void*)data.data, data.len * 4, 0);
}

static inline int64_t goose_vk_download_f32_at(int64_t id, int64_t off_bytes, sl_f32 data) {
    return transfer_buf_at(id, off_bytes, (void*)data.data, data.len * 4, 0);
}

static inline int64_t goose_vk_upload_u32(int64_t id, sl_u32 data) {
    return transfer_buf(id, (void*)data.data, data.len * 4, 1);
}

static inline int64_t goose_vk_upload_u32_at(int64_t id, int64_t off_bytes, sl_u32 data) {
    return transfer_buf_at(id, off_bytes, (void*)data.data, data.len * 4, 1);
}

static inline int64_t goose_vk_download_u32(int64_t id, sl_u32 data) {
    return transfer_buf(id, (void*)data.data, data.len * 4, 0);
}

static inline int64_t goose_vk_download_u32_at(int64_t id, int64_t off_bytes, sl_u32 data) {
    return transfer_buf_at(id, off_bytes, (void*)data.data, data.len * 4, 0);
}

static void vk_spv_hash128(const uint8_t* p, size_t n, uint64_t* out_h1, uint64_t* out_h2) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; i++) {
        h1 ^= (uint64_t)p[i];
        h1 *= 1099511628211ULL;
        h2 ^= (uint64_t)p[n - 1 - i] + (uint64_t)(i & 255);
        h2 *= 0xbf58476d1ce4e5b9ULL;
    }
    *out_h1 = h1;
    *out_h2 = h2;
}

// Create a compute pipeline from a Goose `embed_shader("comp", ...)` GSHD bundle or raw SPIR-V.
// Uses Goose's SDL3/GLSL set layout: set 0 = n_ro read-only storage buffers, set 1 = n_rw read-write storage buffers.
// Deduplicates identical (SPIR-V, n_ro, n_rw) pipelines so multi-layer models compile each shader once!
static inline int64_t goose_vk_pipe_create(sl_u8 blob, int64_t n_ro, int64_t n_rw) {
    if (!g_dev || n_ro < 0 || n_ro > 32 || n_rw < 0 || n_rw > 32 || blob.len <= 0) return -1;
    int slot = -1;
    for (int i = 0; i < MAX_PIPES; i++) if (!g_pipes[i].in_use) { slot = i; break; }
    if (slot < 0) return -1;

    const uint8_t* spv_ptr = blob.data;
    size_t spv_len = (size_t)blob.len;
    if (blob.len >= 40 && memcmp(blob.data, "GSHD", 4) == 0) {
        uint32_t off = 0, sz = 0;
        memcpy(&off, blob.data + 32, 4);
        memcpy(&sz, blob.data + 36, 4);
        if ((uint64_t)off + (uint64_t)sz > (uint64_t)blob.len || sz == 0 || (sz & 3u) != 0) return -2;
        spv_ptr = blob.data + off;
        spv_len = (size_t)sz;
    } else if (spv_len == 0 || (spv_len & 3u) != 0) {
        return -2;
    }

    uint64_t h1 = 0, h2 = 0;
    vk_spv_hash128(spv_ptr, spv_len, &h1, &h2);
    int cached = -1;
    for (int c = 0; c < g_pipe_dedup_cnt; c++) {
        if (g_pipe_dedup[c].h1 == h1 && g_pipe_dedup[c].h2 == h2 &&
            g_pipe_dedup[c].spv_len == spv_len &&
            g_pipe_dedup[c].n_ro == (int)n_ro && g_pipe_dedup[c].n_rw == (int)n_rw) {
            cached = c;
            break;
        }
    }

    if (cached >= 0) {
        g_pipes[slot].dsl_ro = g_pipe_dedup[cached].dsl_ro;
        g_pipes[slot].dsl_rw = g_pipe_dedup[cached].dsl_rw;
        g_pipes[slot].layout = g_pipe_dedup[cached].layout;
        g_pipes[slot].pipe   = g_pipe_dedup[cached].pipe;
        g_pipes[slot].shared = 1;
    } else {
        uint32_t* aligned = (uint32_t*)malloc(spv_len);
        if (!aligned) return -2;
        memcpy(aligned, spv_ptr, spv_len);
        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spv_len, .pCode = aligned,
        };
        VkShaderModule mod = VK_NULL_HANDLE;
        VkResult res = p_vkCreateShaderModule(g_dev, &smci, NULL, &mod);
        free(aligned);
        if (res != VK_SUCCESS) return -3;

        VkDescriptorSetLayoutBinding b_ro[32], b_rw[32];
        for (int i = 0; i < n_ro; i++) {
            b_ro[i] = (VkDescriptorSetLayoutBinding){
                .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
        }
        for (int i = 0; i < n_rw; i++) {
            b_rw[i] = (VkDescriptorSetLayoutBinding){
                .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
        }

        VkDescriptorSetLayoutCreateInfo dci0 = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = (uint32_t)n_ro, .pBindings = n_ro ? b_ro : NULL,
        };
        VkDescriptorSetLayoutCreateInfo dci1 = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = (uint32_t)n_rw, .pBindings = n_rw ? b_rw : NULL,
        };
        p_vkCreateDescriptorSetLayout(g_dev, &dci0, NULL, &g_pipes[slot].dsl_ro);
        p_vkCreateDescriptorSetLayout(g_dev, &dci1, NULL, &g_pipes[slot].dsl_rw);

        VkDescriptorSetLayout set_layouts_c[2] = { g_pipes[slot].dsl_ro, g_pipes[slot].dsl_rw };
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 2, .pSetLayouts = set_layouts_c,
        };
        if (p_vkCreatePipelineLayout(g_dev, &plci, NULL, &g_pipes[slot].layout) != VK_SUCCESS) {
            p_vkDestroyShaderModule(g_dev, mod, NULL);
            return -4;
        }

        typedef struct { int32_t sType; const void* pNext; uint32_t requiredSubgroupSize; } VkReqSg32;
        VkReqSg32 req_sg32 = {
            .sType = 1000225001, // VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
            .pNext = NULL, .requiredSubgroupSize = 32,
        };
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = g_has_sg32_ctrl ? (const void*)&req_sg32 : NULL,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main",
            },
            .layout = g_pipes[slot].layout,
        };
        res = p_vkCreateComputePipelines(g_dev, g_pipe_cache, 1, &cpci, NULL, &g_pipes[slot].pipe);
        if (res != VK_SUCCESS && g_has_sg32_ctrl) {
            cpci.stage.pNext = NULL;
            res = p_vkCreateComputePipelines(g_dev, g_pipe_cache, 1, &cpci, NULL, &g_pipes[slot].pipe);
        }
        p_vkDestroyShaderModule(g_dev, mod, NULL);
        if (res != VK_SUCCESS) {
            p_vkDestroyPipelineLayout(g_dev, g_pipes[slot].layout, NULL);
            p_vkDestroyDescriptorSetLayout(g_dev, g_pipes[slot].dsl_ro, NULL);
            p_vkDestroyDescriptorSetLayout(g_dev, g_pipes[slot].dsl_rw, NULL);
            g_pipes[slot].layout = VK_NULL_HANDLE;
            g_pipes[slot].dsl_ro = VK_NULL_HANDLE;
            g_pipes[slot].dsl_rw = VK_NULL_HANDLE;
            return -5;
        }

        if (g_pipe_dedup_cnt < MAX_PIPE_CACHE) {
            g_pipe_dedup[g_pipe_dedup_cnt++] = (PipeCacheEntry){
                .h1 = h1, .h2 = h2, .spv_len = spv_len, .n_ro = (int)n_ro, .n_rw = (int)n_rw,
                .dsl_ro = g_pipes[slot].dsl_ro, .dsl_rw = g_pipes[slot].dsl_rw,
                .layout = g_pipes[slot].layout, .pipe = g_pipes[slot].pipe,
            };
            g_pipes[slot].shared = 1;
        } else {
            g_pipes[slot].shared = 0;
        }
    }

    VkDescriptorSetLayout set_layouts[2] = { g_pipes[slot].dsl_ro, g_pipes[slot].dsl_rw };
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = g_desc_pool, .descriptorSetCount = 2, .pSetLayouts = set_layouts,
    };
    VkDescriptorSet sets[2];
    if (p_vkAllocateDescriptorSets(g_dev, &dsai, sets) != VK_SUCCESS) return -6;
    g_pipes[slot].ds_ro = sets[0];
    g_pipes[slot].ds_rw = sets[1];
    g_pipes[slot].n_ro = (int)n_ro;
    g_pipes[slot].n_rw = (int)n_rw;
    g_pipes[slot].in_use = 1;
    return slot;
}

static inline int64_t goose_vk_pipe_bind(int64_t pipe_id, sl_i64 ro_ids, sl_i64 rw_ids) {
    if (!g_dev || pipe_id < 0 || pipe_id >= MAX_PIPES || !g_pipes[pipe_id].in_use) return -1;
    PipeSlot* p = &g_pipes[pipe_id];
    if (ro_ids.len < 0 || rw_ids.len < 0 || ro_ids.len > p->n_ro || rw_ids.len > p->n_rw || ro_ids.len + rw_ids.len > 64) {
        return -1;
    }
    VkDescriptorBufferInfo bi[64];
    VkWriteDescriptorSet w[64];
    int wc = 0;
    for (int64_t i = 0; i < ro_ids.len; i++) {
        int64_t bid = ro_ids.data[i];
        if (bid < 0 || bid >= MAX_BUFS || !g_bufs[bid].in_use) return -1;
        BufSlot* b = &g_bufs[bid];
        bi[wc] = (VkDescriptorBufferInfo){ .buffer = b->buf, .offset = 0, .range = VK_WHOLE_SIZE };
        w[wc] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = p->ds_ro, .dstBinding = (uint32_t)i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[wc],
        };
        wc++;
    }
    for (int64_t i = 0; i < rw_ids.len; i++) {
        int64_t bid = rw_ids.data[i];
        if (bid < 0 || bid >= MAX_BUFS || !g_bufs[bid].in_use) return -1;
        BufSlot* b = &g_bufs[bid];
        bi[wc] = (VkDescriptorBufferInfo){ .buffer = b->buf, .offset = 0, .range = VK_WHOLE_SIZE };
        w[wc] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = p->ds_rw, .dstBinding = (uint32_t)i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[wc],
        };
        wc++;
    }
    if (wc > 0) p_vkUpdateDescriptorSets(g_dev, (uint32_t)wc, w, 0, NULL);
    return 0;
}

// Dispatches `iters` consecutive compute passes in a single command buffer and returns wall time in ns.
double goose_vk_dispatch_timed(int64_t pipe_id, int64_t gx, int64_t gy, int64_t gz, int64_t iters) {
    if (pipe_id < 0 || pipe_id >= MAX_PIPES || !g_pipes[pipe_id].in_use) return -1.0;
    PipeSlot* p = &g_pipes[pipe_id];
    p_vkResetCommandBuffer(g_cmd, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    p_vkBeginCommandBuffer(g_cmd, &bi);
    p_vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    VkDescriptorSet sets[2] = { p->ds_ro, p->ds_rw };
    p_vkCmdBindDescriptorSets(g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 2, sets, 0, NULL);
    VkMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    for (int64_t k = 0; k < iters; k++) {
        p_vkCmdDispatch(g_cmd, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
        if (k + 1 < iters) {
            p_vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, NULL, 0, NULL);
        }
    }
    p_vkEndCommandBuffer(g_cmd);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_cmd };
    uint64_t t0 = vk_now_ns();
    p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
    p_vkQueueWaitIdle(g_queue);
    uint64_t dt = vk_now_ns() - t0;
    return (double)dt;
}

static inline int64_t goose_vk_cmd_select(int64_t slot) {
    if (!g_dev || slot < 0 || slot >= VK_MAX_CMDS) return -1;
    g_cmd = g_cmds[slot];
    return 0;
}

static inline int64_t goose_vk_cmd_begin(void) {
    if (!g_dev) return -1;
    if (p_vkResetCommandBuffer(g_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    return (p_vkBeginCommandBuffer(g_cmd, &bi) == VK_SUCCESS) ? 0 : -1;
}

static inline int64_t goose_vk_cmd_dispatch(int64_t pipe_id, int64_t gx, int64_t gy, int64_t gz) {
    if (!g_dev || pipe_id < 0 || pipe_id >= MAX_PIPES || !g_pipes[pipe_id].in_use) return -1;
    if (gx <= 0 || gy <= 0 || gz <= 0) return -1;
    PipeSlot* p = &g_pipes[pipe_id];
    p_vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    VkDescriptorSet sets[2] = { p->ds_ro, p->ds_rw };
    p_vkCmdBindDescriptorSets(g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 2, sets, 0, NULL);
    p_vkCmdDispatch(g_cmd, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
    return 0;
}

static inline int64_t goose_vk_cmd_copy_buffer_raw(int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    if (!g_dev || size_bytes <= 0 || src_off < 0 || dst_off < 0) return -1;
    if (src_id < 0 || src_id >= MAX_BUFS || !g_bufs[src_id].in_use) return -1;
    if (dst_id < 0 || dst_id >= MAX_BUFS || !g_bufs[dst_id].in_use) return -1;
    if ((VkDeviceSize)(src_off + size_bytes) > g_bufs[src_id].size) return -1;
    if ((VkDeviceSize)(dst_off + size_bytes) > g_bufs[dst_id].size) return -1;
    VkBufferCopy cp = {
        .srcOffset = (VkDeviceSize)src_off,
        .dstOffset = (VkDeviceSize)dst_off,
        .size = (VkDeviceSize)size_bytes,
    };
    p_vkCmdCopyBuffer(g_cmd, g_bufs[src_id].buf, g_bufs[dst_id].buf, 1, &cp);
    return 0;
}

static inline void goose_vk_cmd_transfer_barrier(void) {
    if (!g_dev) return;
    VkMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
    };
    p_vkCmdPipelineBarrier(g_cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &bar, 0, NULL, 0, NULL);
}

static inline int64_t goose_vk_cmd_copy_buffer(int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    goose_vk_cmd_transfer_barrier();
    int64_t r = goose_vk_cmd_copy_buffer_raw(src_id, src_off, dst_id, dst_off, size_bytes);
    if (r == 0) goose_vk_cmd_transfer_barrier();
    return r;
}

static inline void goose_vk_cmd_barrier(void) {
    if (!g_dev) return;
    VkMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    p_vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, NULL, 0, NULL);
}

static inline int64_t goose_vk_cmd_begin_reusable(void) {
    if (!g_dev) return -1;
    if (p_vkResetCommandBuffer(g_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0, // reusable across multiple vkQueueSubmit calls
    };
    return (p_vkBeginCommandBuffer(g_cmd, &bi) == VK_SUCCESS) ? 0 : -1;
}

static inline int64_t goose_vk_cmd_end(void) {
    if (!g_dev) return -1;
    VkMemoryBarrier hbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    p_vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hbar, 0, NULL, 0, NULL);
    return (p_vkEndCommandBuffer(g_cmd) == VK_SUCCESS) ? 0 : -1;
}

static inline double goose_vk_cmd_resubmit_timed(void) {
    if (!g_dev) return -1.0;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_cmd };
    uint64_t t0 = vk_now_ns();
    if (p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1.0;
    if (p_vkQueueWaitIdle(g_queue) != VK_SUCCESS) return -1.0;
    return (double)(vk_now_ns() - t0);
}

static inline int64_t goose_vk_cmd_submit_async(void) {
    if (!g_dev) return -1;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_cmd };
    g_async_t0 = vk_now_ns();
    return (p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) ? 0 : -1;
}

static inline double goose_vk_cmd_wait(void) {
    if (!g_dev) return -1.0;
    if (p_vkQueueWaitIdle(g_queue) != VK_SUCCESS) return -1.0;
    return (double)(vk_now_ns() - g_async_t0);
}

static inline double goose_vk_cmd_submit_timed(void) {
    if (!g_dev) return -1.0;
    // Ensure device shader writes are visible to host-mapped coherent buffers.
    VkMemoryBarrier hbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    p_vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hbar, 0, NULL, 0, NULL);
    if (p_vkEndCommandBuffer(g_cmd) != VK_SUCCESS) return -1.0;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_cmd };
    uint64_t t0 = vk_now_ns();
    if (p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1.0;
    if (p_vkQueueWaitIdle(g_queue) != VK_SUCCESS) return -1.0;
    return (double)(vk_now_ns() - t0);
}

// Dedicated hardware async DMA transfer queue (overlaps PCIe copies with compute!).
static inline int64_t goose_vk_dma_has_queue(void) {
    return g_has_dma_queue ? 1 : 0;
}

static inline int64_t goose_vk_dma_begin(int64_t slot) {
    if (!g_dev || slot < 0 || slot > 1) return -1;
    VkFence fs[2] = { g_dma_fences[slot], g_dma_comp_fences[slot] };
    if (p_vkWaitForFences(g_dev, 2, fs, 1, ~0ULL) != VK_SUCCESS) return -1;
    if (p_vkResetCommandBuffer(g_dma_cmds[slot], 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    return (p_vkBeginCommandBuffer(g_dma_cmds[slot], &bi) == VK_SUCCESS) ? 0 : -1;
}

static inline int64_t goose_vk_dma_copy(int64_t slot, int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    if (!g_dev || slot < 0 || slot > 1 || size_bytes <= 0 || src_off < 0 || dst_off < 0) return -1;
    if (src_id < 0 || src_id >= MAX_BUFS || !g_bufs[src_id].in_use) return -1;
    if (dst_id < 0 || dst_id >= MAX_BUFS || !g_bufs[dst_id].in_use) return -1;
    if ((VkDeviceSize)(src_off + size_bytes) > g_bufs[src_id].size) return -1;
    if ((VkDeviceSize)(dst_off + size_bytes) > g_bufs[dst_id].size) return -1;
    VkBufferCopy cp = {
        .srcOffset = (VkDeviceSize)src_off,
        .dstOffset = (VkDeviceSize)dst_off,
        .size = (VkDeviceSize)size_bytes,
    };
    p_vkCmdCopyBuffer(g_dma_cmds[slot], g_bufs[src_id].buf, g_bufs[dst_id].buf, 1, &cp);
    return 0;
}

static inline int64_t goose_vk_dma_submit_signal(int64_t slot) {
    if (!g_dev || slot < 0 || slot > 1) return -1;
    if (p_vkEndCommandBuffer(g_dma_cmds[slot]) != VK_SUCCESS) return -1;
    if (p_vkResetFences(g_dev, 1, &g_dma_fences[slot]) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &g_dma_cmds[slot],
        .signalSemaphoreCount = 1, .pSignalSemaphores = &g_dma_sems[slot],
    };
    return (p_vkQueueSubmit(g_dma_queue, 1, &si, g_dma_fences[slot]) == VK_SUCCESS) ? 0 : -1;
}

static inline int64_t goose_vk_cmd_submit_wait_dma(int64_t slot) {
    if (!g_dev || slot < 0 || slot > 1) return -1;
    if (p_vkResetFences(g_dev, 1, &g_dma_comp_fences[slot]) != VK_SUCCESS) return -1;
    VkFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &g_dma_sems[slot],
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1, .pCommandBuffers = &g_cmd,
    };
    return (p_vkQueueSubmit(g_queue, 1, &si, g_dma_comp_fences[slot]) == VK_SUCCESS) ? 0 : -1;
}

void goose_vk_shutdown(void) {
    if (!g_dev) return;
    p_vkQueueWaitIdle(g_queue);
    if (g_dma_queue && g_dma_queue != g_queue) p_vkQueueWaitIdle(g_dma_queue);
    for (int i = 0; i < MAX_PIPES; i++) {
        if (g_pipes[i].in_use) {
            if (!g_pipes[i].shared) {
                p_vkDestroyPipeline(g_dev, g_pipes[i].pipe, NULL);
                p_vkDestroyPipelineLayout(g_dev, g_pipes[i].layout, NULL);
                p_vkDestroyDescriptorSetLayout(g_dev, g_pipes[i].dsl_ro, NULL);
                p_vkDestroyDescriptorSetLayout(g_dev, g_pipes[i].dsl_rw, NULL);
            }
            g_pipes[i].in_use = 0;
        }
    }
    for (int c = 0; c < g_pipe_dedup_cnt; c++) {
        p_vkDestroyPipeline(g_dev, g_pipe_dedup[c].pipe, NULL);
        p_vkDestroyPipelineLayout(g_dev, g_pipe_dedup[c].layout, NULL);
        p_vkDestroyDescriptorSetLayout(g_dev, g_pipe_dedup[c].dsl_ro, NULL);
        p_vkDestroyDescriptorSetLayout(g_dev, g_pipe_dedup[c].dsl_rw, NULL);
    }
    g_pipe_dedup_cnt = 0;
    if (g_pipe_cache != VK_NULL_HANDLE) {
        p_vkDestroyPipelineCache(g_dev, g_pipe_cache, NULL);
        g_pipe_cache = VK_NULL_HANDLE;
    }
    if (g_stg_buf != VK_NULL_HANDLE) {
        if (g_stg_mapped) { p_vkUnmapMemory(g_dev, g_stg_mem); g_stg_mapped = NULL; }
        p_vkDestroyBuffer(g_dev, g_stg_buf, NULL);
        p_vkFreeMemory(g_dev, g_stg_mem, NULL);
        g_stg_buf = VK_NULL_HANDLE; g_stg_mem = VK_NULL_HANDLE; g_stg_cap = 0;
    }
    for (int i = 0; i < MAX_BUFS; i++) {
        if (g_bufs[i].in_use) {
            if (g_bufs[i].mapped) { p_vkUnmapMemory(g_dev, g_bufs[i].mem); g_bufs[i].mapped = NULL; }
            p_vkDestroyBuffer(g_dev, g_bufs[i].buf, NULL);
            p_vkFreeMemory(g_dev, g_bufs[i].mem, NULL);
            g_bufs[i].in_use = 0;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (g_dma_sems[i] != VK_NULL_HANDLE) { p_vkDestroySemaphore(g_dev, g_dma_sems[i], NULL); g_dma_sems[i] = VK_NULL_HANDLE; }
        if (g_dma_fences[i] != VK_NULL_HANDLE) { p_vkDestroyFence(g_dev, g_dma_fences[i], NULL); g_dma_fences[i] = VK_NULL_HANDLE; }
        if (g_dma_comp_fences[i] != VK_NULL_HANDLE) { p_vkDestroyFence(g_dev, g_dma_comp_fences[i], NULL); g_dma_comp_fences[i] = VK_NULL_HANDLE; }
    }
    if (g_dma_pool != VK_NULL_HANDLE) { p_vkDestroyCommandPool(g_dev, g_dma_pool, NULL); g_dma_pool = VK_NULL_HANDLE; }
    p_vkDestroyDescriptorPool(g_dev, g_desc_pool, NULL);
    p_vkDestroyCommandPool(g_dev, g_cmd_pool, NULL);
    p_vkDestroyDevice(g_dev, NULL);
    p_vkDestroyInstance(g_inst, NULL);
    g_dev = NULL; g_inst = NULL; g_dma_queue = NULL; g_has_dma_queue = 0;
    if (g_vk_lib) { dlclose(g_vk_lib); g_vk_lib = NULL; }
}

#endif // !__APPLE__
