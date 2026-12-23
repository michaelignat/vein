#define _POSIX_C_SOURCE 200809L
#define VK_NO_PROTOTYPES

#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <vulkan/vulkan.h>

// Lazy runtime Vulkan 1.3 loader for Blood FFI on Linux.
// Avoids a hard DT_NEEDED dependency on libvulkan.so.1 so headless hosts
// (and Nix lld builds without Vulkan rpaths) link and run cleanly, returning
// NULL from vein_gpu_create() when no Vulkan loader or GPU is available.

#define VEIN_VK_FUNCS(X) \
    X(vkAllocateCommandBuffers) \
    X(vkAllocateDescriptorSets) \
    X(vkAllocateMemory) \
    X(vkBeginCommandBuffer) \
    X(vkBindBufferMemory) \
    X(vkBindImageMemory) \
    X(vkCmdBeginRendering) \
    X(vkCmdBindDescriptorSets) \
    X(vkCmdBindPipeline) \
    X(vkCmdBlitImage) \
    X(vkCmdClearDepthStencilImage) \
    X(vkCmdCopyBuffer) \
    X(vkCmdCopyBufferToImage) \
    X(vkCmdCopyImage) \
    X(vkCmdCopyImageToBuffer) \
    X(vkCmdDispatch) \
    X(vkCmdDispatchIndirect) \
    X(vkCmdEndRendering) \
    X(vkCmdFillBuffer) \
    X(vkCmdPipelineBarrier2) \
    X(vkCmdResetQueryPool) \
    X(vkCmdSetScissor) \
    X(vkCmdSetViewport) \
    X(vkCmdUpdateBuffer) \
    X(vkCmdWriteTimestamp2) \
    X(vkCreateBuffer) \
    X(vkCreateCommandPool) \
    X(vkCreateComputePipelines) \
    X(vkCreateDescriptorPool) \
    X(vkCreateDescriptorSetLayout) \
    X(vkCreateDevice) \
    X(vkCreateFence) \
    X(vkCreateGraphicsPipelines) \
    X(vkCreateImage) \
    X(vkCreateImageView) \
    X(vkCreatePipelineLayout) \
    X(vkCreateQueryPool) \
    X(vkCreateSampler) \
    X(vkCreateShaderModule) \
    X(vkDestroyBuffer) \
    X(vkDestroyCommandPool) \
    X(vkDestroyDescriptorPool) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkDestroyDevice) \
    X(vkDestroyFence) \
    X(vkDestroyImage) \
    X(vkDestroyImageView) \
    X(vkDestroyInstance) \
    X(vkDestroyPipeline) \
    X(vkDestroyPipelineLayout) \
    X(vkDestroyQueryPool) \
    X(vkDestroySampler) \
    X(vkDestroyShaderModule) \
    X(vkDeviceWaitIdle) \
    X(vkEndCommandBuffer) \
    X(vkEnumerateDeviceExtensionProperties) \
    X(vkEnumeratePhysicalDevices) \
    X(vkFreeMemory) \
    X(vkGetBufferMemoryRequirements) \
    X(vkGetDeviceProcAddr) \
    X(vkGetDeviceQueue) \
    X(vkGetImageMemoryRequirements) \
    X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetQueryPoolResults) \
    X(vkMapMemory) \
    X(vkQueueSubmit) \
    X(vkResetCommandBuffer) \
    X(vkResetFences) \
    X(vkUnmapMemory) \
    X(vkUpdateDescriptorSets) \
    X(vkWaitForFences)

static PFN_vkCreateInstance vein_pfn_vkCreateInstance = NULL;
#define VEIN_VK_DECL(fn) static PFN_##fn vein_pfn_##fn = NULL;
VEIN_VK_FUNCS(VEIN_VK_DECL)
#undef VEIN_VK_DECL

static pthread_once_t vein_vk_once = PTHREAD_ONCE_INIT;
static int vein_vk_loaded = 0;

static void vein_vk_load_once(void) {
    static const char *const candidates[] = {
        "libvulkan.so.1",
        "libvulkan.so",
        "/run/opengl-driver/lib/libvulkan.so.1",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        void *lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (lib == NULL) {
            continue;
        }

        vein_pfn_vkCreateInstance = (PFN_vkCreateInstance)dlsym(lib, "vkCreateInstance");
        int all_ok = (vein_pfn_vkCreateInstance != NULL);
#define VEIN_VK_LOAD(fn) \
        vein_pfn_##fn = (PFN_##fn)dlsym(lib, #fn); \
        if (vein_pfn_##fn == NULL) { all_ok = 0; }
        VEIN_VK_FUNCS(VEIN_VK_LOAD)
#undef VEIN_VK_LOAD

        if (all_ok) {
            vein_vk_loaded = 1;
            return;
        }

        dlclose(lib);
        vein_pfn_vkCreateInstance = NULL;
#define VEIN_VK_CLEAR(fn) vein_pfn_##fn = NULL;
        VEIN_VK_FUNCS(VEIN_VK_CLEAR)
#undef VEIN_VK_CLEAR
    }
}

static VkResult vein_vk_create_instance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance
) {
    pthread_once(&vein_vk_once, vein_vk_load_once);
    if (!vein_vk_loaded || vein_pfn_vkCreateInstance == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return vein_pfn_vkCreateInstance(pCreateInfo, pAllocator, pInstance);
}

#define vkCreateInstance vein_vk_create_instance
#define vkAllocateCommandBuffers (*vein_pfn_vkAllocateCommandBuffers)
#define vkAllocateDescriptorSets (*vein_pfn_vkAllocateDescriptorSets)
#define vkAllocateMemory (*vein_pfn_vkAllocateMemory)
#define vkBeginCommandBuffer (*vein_pfn_vkBeginCommandBuffer)
#define vkBindBufferMemory (*vein_pfn_vkBindBufferMemory)
#define vkBindImageMemory (*vein_pfn_vkBindImageMemory)
#define vkCmdBeginRendering (*vein_pfn_vkCmdBeginRendering)
#define vkCmdBindDescriptorSets (*vein_pfn_vkCmdBindDescriptorSets)
#define vkCmdBindPipeline (*vein_pfn_vkCmdBindPipeline)
#define vkCmdBlitImage (*vein_pfn_vkCmdBlitImage)
#define vkCmdClearDepthStencilImage (*vein_pfn_vkCmdClearDepthStencilImage)
#define vkCmdCopyBuffer (*vein_pfn_vkCmdCopyBuffer)
#define vkCmdCopyBufferToImage (*vein_pfn_vkCmdCopyBufferToImage)
#define vkCmdCopyImage (*vein_pfn_vkCmdCopyImage)
#define vkCmdCopyImageToBuffer (*vein_pfn_vkCmdCopyImageToBuffer)
#define vkCmdDispatch (*vein_pfn_vkCmdDispatch)
#define vkCmdDispatchIndirect (*vein_pfn_vkCmdDispatchIndirect)
#define vkCmdEndRendering (*vein_pfn_vkCmdEndRendering)
#define vkCmdFillBuffer (*vein_pfn_vkCmdFillBuffer)
#define vkCmdPipelineBarrier2 (*vein_pfn_vkCmdPipelineBarrier2)
#define vkCmdResetQueryPool (*vein_pfn_vkCmdResetQueryPool)
#define vkCmdSetScissor (*vein_pfn_vkCmdSetScissor)
#define vkCmdSetViewport (*vein_pfn_vkCmdSetViewport)
#define vkCmdUpdateBuffer (*vein_pfn_vkCmdUpdateBuffer)
#define vkCmdWriteTimestamp2 (*vein_pfn_vkCmdWriteTimestamp2)
#define vkCreateBuffer (*vein_pfn_vkCreateBuffer)
#define vkCreateCommandPool (*vein_pfn_vkCreateCommandPool)
#define vkCreateComputePipelines (*vein_pfn_vkCreateComputePipelines)
#define vkCreateDescriptorPool (*vein_pfn_vkCreateDescriptorPool)
#define vkCreateDescriptorSetLayout (*vein_pfn_vkCreateDescriptorSetLayout)
#define vkCreateDevice (*vein_pfn_vkCreateDevice)
#define vkCreateFence (*vein_pfn_vkCreateFence)
#define vkCreateGraphicsPipelines (*vein_pfn_vkCreateGraphicsPipelines)
#define vkCreateImage (*vein_pfn_vkCreateImage)
#define vkCreateImageView (*vein_pfn_vkCreateImageView)
#define vkCreatePipelineLayout (*vein_pfn_vkCreatePipelineLayout)
#define vkCreateQueryPool (*vein_pfn_vkCreateQueryPool)
#define vkCreateSampler (*vein_pfn_vkCreateSampler)
#define vkCreateShaderModule (*vein_pfn_vkCreateShaderModule)
#define vkDestroyBuffer (*vein_pfn_vkDestroyBuffer)
#define vkDestroyCommandPool (*vein_pfn_vkDestroyCommandPool)
#define vkDestroyDescriptorPool (*vein_pfn_vkDestroyDescriptorPool)
#define vkDestroyDescriptorSetLayout (*vein_pfn_vkDestroyDescriptorSetLayout)
#define vkDestroyDevice (*vein_pfn_vkDestroyDevice)
#define vkDestroyFence (*vein_pfn_vkDestroyFence)
#define vkDestroyImage (*vein_pfn_vkDestroyImage)
#define vkDestroyImageView (*vein_pfn_vkDestroyImageView)
#define vkDestroyInstance (*vein_pfn_vkDestroyInstance)
#define vkDestroyPipeline (*vein_pfn_vkDestroyPipeline)
#define vkDestroyPipelineLayout (*vein_pfn_vkDestroyPipelineLayout)
#define vkDestroyQueryPool (*vein_pfn_vkDestroyQueryPool)
#define vkDestroySampler (*vein_pfn_vkDestroySampler)
#define vkDestroyShaderModule (*vein_pfn_vkDestroyShaderModule)
#define vkDeviceWaitIdle (*vein_pfn_vkDeviceWaitIdle)
#define vkEndCommandBuffer (*vein_pfn_vkEndCommandBuffer)
#define vkEnumerateDeviceExtensionProperties (*vein_pfn_vkEnumerateDeviceExtensionProperties)
#define vkEnumeratePhysicalDevices (*vein_pfn_vkEnumeratePhysicalDevices)
#define vkFreeMemory (*vein_pfn_vkFreeMemory)
#define vkGetBufferMemoryRequirements (*vein_pfn_vkGetBufferMemoryRequirements)
#define vkGetDeviceProcAddr (*vein_pfn_vkGetDeviceProcAddr)
#define vkGetDeviceQueue (*vein_pfn_vkGetDeviceQueue)
#define vkGetImageMemoryRequirements (*vein_pfn_vkGetImageMemoryRequirements)
#define vkGetPhysicalDeviceFeatures2 (*vein_pfn_vkGetPhysicalDeviceFeatures2)
#define vkGetPhysicalDeviceMemoryProperties (*vein_pfn_vkGetPhysicalDeviceMemoryProperties)
#define vkGetPhysicalDeviceProperties (*vein_pfn_vkGetPhysicalDeviceProperties)
#define vkGetPhysicalDeviceProperties2 (*vein_pfn_vkGetPhysicalDeviceProperties2)
#define vkGetPhysicalDeviceQueueFamilyProperties (*vein_pfn_vkGetPhysicalDeviceQueueFamilyProperties)
#define vkGetQueryPoolResults (*vein_pfn_vkGetQueryPoolResults)
#define vkMapMemory (*vein_pfn_vkMapMemory)
#define vkQueueSubmit (*vein_pfn_vkQueueSubmit)
#define vkResetCommandBuffer (*vein_pfn_vkResetCommandBuffer)
#define vkResetFences (*vein_pfn_vkResetFences)
#define vkUnmapMemory (*vein_pfn_vkUnmapMemory)
#define vkUpdateDescriptorSets (*vein_pfn_vkUpdateDescriptorSets)
#define vkWaitForFences (*vein_pfn_vkWaitForFences)

#include "../../native/gpu/vein_vulkan.c"
