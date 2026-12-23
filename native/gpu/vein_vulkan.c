#include "vein_gpu_abi.h"

#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

struct VeinGpuDevice {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue graphics_queue;
    uint32_t queue_family_index;
    float timestamp_period_ns;
    VeinDeviceCaps caps;
};

static uint32_t find_graphics_compute_queue(VkPhysicalDevice phys) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, NULL);
    if (count == 0) {
        return UINT32_MAX;
    }
    VkQueueFamilyProperties *props = (VkQueueFamilyProperties *)calloc(count, sizeof(VkQueueFamilyProperties));
    if (!props) {
        return UINT32_MAX;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, props);
    uint32_t chosen = UINT32_MAX;
    VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < count; ++i) {
        if ((props[i].queueFlags & want) == want) {
            chosen = i;
            break;
        }
    }
    free(props);
    return chosen;
}

static uint32_t has_device_extension(VkPhysicalDevice phys, const char *ext_name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(count, sizeof(VkExtensionProperties));
    if (!exts) {
        return 0;
    }
    uint32_t found = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(exts[i].extensionName, ext_name) == 0) {
                found = 1;
                break;
            }
        }
    }
    free(exts);
    return found;
}

VeinGpuDevice *vein_gpu_create(VeinDeviceCaps *out_caps) {
    VeinGpuDevice *dev = (VeinGpuDevice *)calloc(1, sizeof(VeinGpuDevice));
    if (!dev) {
        return NULL;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "Vein",
        .applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .pEngineName = "Vein",
        .engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&inst_ci, NULL, &dev->instance) != VK_SUCCESS) {
        free(dev);
        return NULL;
    }

    uint32_t phys_count = 0;
    if (vkEnumeratePhysicalDevices(dev->instance, &phys_count, NULL) != VK_SUCCESS || phys_count == 0) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    VkPhysicalDevice *phys_list = (VkPhysicalDevice *)calloc(phys_count, sizeof(VkPhysicalDevice));
    if (!phys_list) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    vkEnumeratePhysicalDevices(dev->instance, &phys_count, phys_list);

    // Prefer discrete GPU with a graphics+compute queue.
    VkPhysicalDevice best = VK_NULL_HANDLE;
    uint32_t best_q = UINT32_MAX;
    for (uint32_t i = 0; i < phys_count; ++i) {
        uint32_t q = find_graphics_compute_queue(phys_list[i]);
        if (q == UINT32_MAX) {
            continue;
        }
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys_list[i], &props);
        if (best == VK_NULL_HANDLE || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            best = phys_list[i];
            best_q = q;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                break;
            }
        }
    }
    free(phys_list);

    if (best == VK_NULL_HANDLE) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    dev->physical_device = best;
    dev->queue_family_index = best_q;

    VkPhysicalDeviceSubgroupProperties subgroup_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT,
        .pNext = &subgroup_props,
    };
    uint32_t has_mesh_ext = has_device_extension(best, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = has_mesh_ext ? (void *)&mesh_props : (void *)&subgroup_props,
    };
    vkGetPhysicalDeviceProperties2(best, &props2);

    // Query supported features before requesting them on logical device creation.
    VkPhysicalDeviceVulkan13Features avail13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceMeshShaderFeaturesEXT avail_mesh = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        .pNext = &avail13,
    };
    VkPhysicalDeviceFeatures2 avail_feats = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = has_mesh_ext ? (void *)&avail_mesh : (void *)&avail13,
    };
    vkGetPhysicalDeviceFeatures2(best, &avail_feats);

    if (!avail13.synchronization2 || !avail13.dynamicRendering) {
        vein_gpu_destroy(dev);
        return NULL;
    }

    uint32_t mesh_ok = has_mesh_ext &&
        avail_mesh.meshShader == VK_TRUE &&
        mesh_props.maxMeshOutputVertices >= 64u &&
        mesh_props.maxMeshOutputPrimitives >= 124u;

    dev->timestamp_period_ns = props2.properties.limits.timestampPeriod;
    dev->caps.backend = VEIN_BACKEND_VULKAN13;
    dev->caps.supports_mesh_shaders = mesh_ok;
    dev->caps.subgroup_width = subgroup_props.subgroupSize ? subgroup_props.subgroupSize : 32u;
    dev->caps.max_mesh_verts = mesh_ok ? 64u : 0u;
    dev->caps.max_mesh_tris = mesh_ok ? 124u : 0u;
    dev->caps.reverse_z = 1u;
    strncpy(dev->caps.device_name, props2.properties.deviceName, sizeof(dev->caps.device_name) - 1u);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = best_q,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceFeatures enabled_core = {
        .drawIndirectFirstInstance = avail_feats.features.drawIndirectFirstInstance,
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        .pNext = &feat13,
        .meshShader = VK_TRUE,
    };
    const char *exts[1] = { VK_EXT_MESH_SHADER_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = mesh_ok ? (void *)&mesh_feat : (void *)&feat13,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = mesh_ok ? 1u : 0u,
        .ppEnabledExtensionNames = mesh_ok ? exts : NULL,
        .pEnabledFeatures = &enabled_core,
    };
    if (vkCreateDevice(best, &dci, NULL, &dev->device) != VK_SUCCESS) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    vkGetDeviceQueue(dev->device, best_q, 0, &dev->graphics_queue);

    if (out_caps) {
        *out_caps = dev->caps;
    }
    return dev;
}

void vein_gpu_destroy(VeinGpuDevice *dev) {
    if (!dev) {
        return;
    }
    if (dev->device != VK_NULL_HANDLE) {
        vkDestroyDevice(dev->device, NULL);
    }
    if (dev->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(dev->instance, NULL);
    }
    free(dev);
}

int32_t vein_gpu_query_caps(const VeinGpuDevice *dev, VeinDeviceCaps *out_caps) {
    if (!dev || !out_caps) {
        return -1;
    }
    *out_caps = dev->caps;
    return 0;
}
