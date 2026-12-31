#include "vein_gpu_common.h"

#include <vulkan/vulkan.h>

#define VEIN_TS_QUERY_COUNT 20u

typedef struct VkBufAlloc {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
} VkBufAlloc;

typedef struct VkImgAlloc {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t layer_count;
} VkImgAlloc;

struct VeinGpuScene {
    VkBufAlloc instances;
    VkBufAlloc clusters;
    VkBufAlloc work_items;
    VkBufAlloc vertices;
    VkBufAlloc triangles;
    VkBufAlloc visible_out;
    VkBufAlloc mesh_dispatch_args;
    VkBufAlloc indexed_fallback_args;
    VkBufAlloc raw_counter;
    uint32_t instance_count;
    uint32_t instance_capacity;
    uint32_t cluster_count;
    uint32_t work_item_count;
    uint32_t shadow_work_count;
    uint32_t work_capacity;
    uint32_t max_visible_clusters;

    // Optional GPU-driven groundcover resources (vein_gpu_configure_groundcover).
    uint32_t gc_enabled;
    VkImgAlloc gc_terrain_field;
    VkBufAlloc gc_species;
    VkBufAlloc gc_dispatch_args;
    VkBufAlloc gc_counters;
    VeinTerrainMetaUniforms gc_terrain_meta;
    uint32_t gc_instance_base;
    uint32_t gc_work_base;
    uint32_t gc_capacity;
    uint32_t gc_seed;

    // Optional voxel GI bricks + attributes (vein_gpu_upload_voxels).
    VkBufAlloc voxel_bricks;
    VkBufAlloc voxel_attrs;
    VeinVoxelBrickHeader *voxel_bricks_cpu;
    uint32_t voxel_brick_count;
    uint32_t voxel_attr_count;
};

struct VeinGpuDevice {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue graphics_queue;
    uint32_t queue_family_index;
    uint32_t timestamp_valid_bits;
    float timestamp_period_ns;
    VkDeviceSize min_ubo_align;
    uint32_t max_mesh_workgroup_count_x;
    uint32_t max_mesh_workgroup_count_y;
    uint32_t max_mesh_workgroup_total_count;
    VeinDeviceCaps caps;

    PFN_vkCmdDrawMeshTasksIndirectEXT cmd_draw_mesh_tasks_indirect;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence frame_fence;
    VkQueryPool ts_pool;

    VkDescriptorPool desc_pool;
    VkDescriptorSetLayout dsl_cull;
    VkDescriptorSetLayout dsl_vis;
    VkDescriptorSetLayout dsl_hiz;
    VkDescriptorSetLayout dsl_shade;
    VkDescriptorSetLayout dsl_synth_pbr;
    VkDescriptorSetLayout dsl_scatter;
    VkDescriptorSetLayout dsl_taa;
    VkDescriptorSetLayout dsl_voxel_gi_inject;
    VkDescriptorSetLayout dsl_voxel_gi_smooth;
    VkDescriptorSetLayout dsl_froxel_scatter;
    VkDescriptorSetLayout dsl_froxel_accum;
    VkDescriptorSetLayout dsl_bloom_down;
    VkDescriptorSetLayout dsl_bloom_up;
    VkDescriptorSet ds_cull;
    VkDescriptorSet ds_vis;
    VkDescriptorSet ds_hiz[VEIN_MAX_HIZ_MIPS];
    VkDescriptorSet ds_shade;
    VkDescriptorSet ds_synth_pbr;
    VkDescriptorSet ds_scatter;
    VkDescriptorSet ds_taa;
    VkDescriptorSet ds_voxel_gi_inject;
    VkDescriptorSet ds_voxel_gi_smooth;
    VkDescriptorSet ds_froxel_scatter;
    VkDescriptorSet ds_froxel_accum;
    VkDescriptorSet ds_bloom_down[VEIN_BLOOM_MIP_COUNT];
    VkDescriptorSet ds_bloom_up[VEIN_BLOOM_MIP_COUNT - 1u];

    VkPipelineLayout pl_cull;
    VkPipelineLayout pl_vis;
    VkPipelineLayout pl_hiz;
    VkPipelineLayout pl_shade;
    VkPipelineLayout pl_synth_pbr;
    VkPipelineLayout pl_scatter;
    VkPipelineLayout pl_taa;
    VkPipelineLayout pl_voxel_gi_inject;
    VkPipelineLayout pl_voxel_gi_smooth;
    VkPipelineLayout pl_froxel_scatter;
    VkPipelineLayout pl_froxel_accum;
    VkPipelineLayout pl_bloom_down;
    VkPipelineLayout pl_bloom_up;
    VkPipeline pipe_cull;
    VkPipeline pipe_vis;
    VkPipeline pipe_hiz;
    VkPipeline pipe_shade;
    VkPipeline pipe_synth_pbr;
    VkPipeline pipe_shadow;
    VkPipeline pipe_scatter;
    VkPipeline pipe_taa;
    VkPipeline pipe_voxel_gi_inject;
    VkPipeline pipe_voxel_gi_smooth;
    VkPipeline pipe_froxel_scatter;
    VkPipeline pipe_froxel_accum;
    VkPipeline pipe_bloom_down;
    VkPipeline pipe_bloom_up;
    uint32_t pipelines_ready;

    // Small persistent uniform + stats readback buffers.
    VkBufAlloc ubo_cull;
    VkBufAlloc ubo_view;
    VkBufAlloc ubo_hiz;
    VkDeviceSize ubo_hiz_stride;
    VkBufAlloc ubo_shade;
    VkBufAlloc ubo_synth_pbr;
    VkBufAlloc ubo_scatter;
    VkBufAlloc ubo_terrain_meta;
    VkBufAlloc ubo_taa;
    VkBufAlloc ubo_m9;
    VkBufAlloc ubo_bloom;
    VkDeviceSize ubo_bloom_stride;
    VkBufAlloc dummy_scatter_counter;
    VkBufAlloc readback_stats;

    // Persistent M9 fallback textures + optional M9 volumetric/GI/bloom resources.
    VkImgAlloc fallback_3d_zero;
    VkImgAlloc fallback_bloom_zero;
    VkImgAlloc vgi_clipmap_raw;
    VkImgAlloc vgi_clipmap_smooth;
    VkBufAlloc vgi_dummy_bricks;
    VkBufAlloc vgi_dummy_attrs;
    VkBufAlloc vgi_cell_lookup;
    VkBufAlloc vgi_lookup_staging;
    uint32_t vgi_ready;
    VkImgAlloc froxel_scatter[2];
    VkImgAlloc froxel_integrated;
    uint32_t froxel_ready;
    uint32_t froxel_images_initialized;
    VkImgAlloc bloom_down[VEIN_BLOOM_MIP_COUNT];
    VkImgAlloc bloom_up[VEIN_BLOOM_MIP_COUNT - 1u];
    uint32_t bloom_w[VEIN_BLOOM_MIP_COUNT];
    uint32_t bloom_h[VEIN_BLOOM_MIP_COUNT];
    uint32_t bloom_rt_width;
    uint32_t bloom_rt_height;

    // Persistent PBR texture arrays, 3-cascade CSM shadow map array, and samplers.
    VkSampler shadow_cmp_sampler;
    VkSampler material_sampler;
    VkSampler linear_clamp_sampler;
    VkImgAlloc pbr_albedo_ao;
    VkImgAlloc pbr_normal_rh;
    VkImageView pbr_albedo_ao_mip0;
    VkImageView pbr_normal_rh_mip0;
    uint32_t pbr_tex_size;
    uint32_t custom_pbr_loaded;
    VkImgAlloc shadow_map;
    VkImageView shadow_layer_views[VEIN_CSM_CASCADE_COUNT];
    uint32_t shadow_map_size;

    // Cached render targets for headless rendering at (rt_width, rt_height).
    uint32_t rt_width;
    uint32_t rt_height;
    uint32_t hiz_width;
    uint32_t hiz_height;
    uint32_t hiz_mip_count;
    uint32_t hiz_layout_ready;
    uint32_t hiz_history_valid;
    float hiz_prev_view[16];
    float hiz_prev_proj[4];
    uint32_t taa_images_initialized;
    VeinTaaHistoryState taa_state;
    VkImgAlloc rt_vis;
    VkImgAlloc rt_depth;
    VkImgAlloc rt_hiz;
    VkImageView rt_hiz_mips[VEIN_MAX_HIZ_MIPS];
    VkImgAlloc rt_out_hdr;
    VkImgAlloc rt_motion;
    VkImgAlloc rt_history_hdr[2];
    VkImgAlloc rt_prev_depth;
    VkImgAlloc rt_display;
    VkBufAlloc readback_rgba;
};

static VkDeviceSize align_up_size(VkDeviceSize v, VkDeviceSize align) {
    if (align <= 1u) {
        return v;
    }
    return (v + align - 1u) & ~(align - 1u);
}

static uint32_t find_graphics_compute_queue(VkPhysicalDevice phys, uint32_t *out_ts_bits) {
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
            if (out_ts_bits) {
                *out_ts_bits = props[i].timestampValidBits;
            }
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

static uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return UINT32_MAX;
}

static void destroy_buffer(VkDevice device, VkBufAlloc *b) {
    if (!b) {
        return;
    }
    if (b->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, b->buffer, NULL);
    }
    if (b->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, b->memory, NULL);
    }
    memset(b, 0, sizeof(*b));
}

static int32_t create_buffer(
    const VeinGpuDevice *dev,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_props,
    VkBufAlloc *out_buf
) {
    memset(out_buf, 0, sizeof(*out_buf));
    VkDeviceSize alloc_size = size < 16u ? 16u : size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(dev->device, &bci, NULL, &out_buf->buffer) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, out_buf->buffer, &req);
    uint32_t mem_idx = find_memory_type(dev->physical_device, req.memoryTypeBits, mem_props);
    if (mem_idx == UINT32_MAX) {
        destroy_buffer(dev->device, out_buf);
        return -1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(dev->device, &mai, NULL, &out_buf->memory) != VK_SUCCESS) {
        destroy_buffer(dev->device, out_buf);
        return -1;
    }
    if (vkBindBufferMemory(dev->device, out_buf->buffer, out_buf->memory, 0) != VK_SUCCESS) {
        destroy_buffer(dev->device, out_buf);
        return -1;
    }
    out_buf->size = alloc_size;
    return 0;
}

static void destroy_image(VkDevice device, VkImgAlloc *img) {
    if (!img) {
        return;
    }
    if (img->view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, img->view, NULL);
    }
    if (img->image != VK_NULL_HANDLE) {
        vkDestroyImage(device, img->image, NULL);
    }
    if (img->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, img->memory, NULL);
    }
    memset(img, 0, sizeof(*img));
}

static int32_t create_image_2d_array(
    const VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    uint32_t layer_count,
    VkFormat format,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    VkImageViewType view_type,
    VkImgAlloc *out_img
) {
    memset(out_img, 0, sizeof(*out_img));
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { width, height, 1u },
        .mipLevels = mip_levels,
        .arrayLayers = layer_count,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(dev->device, &ici, NULL, &out_img->image) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev->device, out_img->image, &req);
    uint32_t mem_idx = find_memory_type(dev->physical_device, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx == UINT32_MAX) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(dev->device, &mai, NULL, &out_img->memory) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    if (vkBindImageMemory(dev->device, out_img->image, out_img->memory, 0) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out_img->image,
        .viewType = view_type,
        .format = format,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0u,
            .levelCount = mip_levels,
            .baseArrayLayer = 0u,
            .layerCount = layer_count,
        },
    };
    if (vkCreateImageView(dev->device, &ivci, NULL, &out_img->view) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    out_img->format = format;
    out_img->width = width;
    out_img->height = height;
    out_img->depth = 1u;
    out_img->mip_levels = mip_levels;
    out_img->layer_count = layer_count;
    return 0;
}

static int32_t create_image_3d(
    const VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t depth,
    VkFormat format,
    VkImageUsageFlags usage,
    VkImgAlloc *out_img
) {
    memset(out_img, 0, sizeof(*out_img));
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_3D,
        .format = format,
        .extent = { width, height, depth },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(dev->device, &ici, NULL, &out_img->image) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev->device, out_img->image, &req);
    uint32_t mem_idx = find_memory_type(dev->physical_device, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx == UINT32_MAX) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(dev->device, &mai, NULL, &out_img->memory) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    if (vkBindImageMemory(dev->device, out_img->image, out_img->memory, 0) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out_img->image,
        .viewType = VK_IMAGE_VIEW_TYPE_3D,
        .format = format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 1u,
        },
    };
    if (vkCreateImageView(dev->device, &ivci, NULL, &out_img->view) != VK_SUCCESS) {
        destroy_image(dev->device, out_img);
        return -1;
    }
    out_img->format = format;
    out_img->width = width;
    out_img->height = height;
    out_img->depth = depth;
    out_img->mip_levels = 1u;
    out_img->layer_count = 1u;
    return 0;
}

static int32_t create_image_2d(
    const VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    VkFormat format,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    VkImgAlloc *out_img
) {
    return create_image_2d_array(
        dev, width, height, mip_levels, 1u, format, usage, aspect, VK_IMAGE_VIEW_TYPE_2D, out_img);
}

typedef struct VkUploadJob {
    const void *src;
    VkDeviceSize byte_size;
    VkBufferUsageFlags usage;
    VkBufAlloc *dst;
} VkUploadJob;

static int32_t upload_device_buffers_batched(
    VeinGpuDevice *dev,
    const VkUploadJob *jobs,
    uint32_t count
) {
    VkDeviceSize *offsets = (VkDeviceSize *)calloc(count, sizeof(VkDeviceSize));
    if (!offsets) {
        return -1;
    }

    VkDeviceSize total_staging = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (create_buffer(
                dev,
                jobs[i].byte_size,
                jobs[i].usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                jobs[i].dst) != 0) {
            for (uint32_t j = 0u; j < i; ++j) {
                destroy_buffer(dev->device, jobs[j].dst);
            }
            free(offsets);
            return -1;
        }
        if (jobs[i].src && jobs[i].byte_size > 0u) {
            total_staging = align_up_size(total_staging, 16u);
            offsets[i] = total_staging;
            total_staging += jobs[i].byte_size;
        }
    }

    if (total_staging == 0u) {
        free(offsets);
        return 0;
    }

    VkBufAlloc staging = {0};
    int32_t rc = -1;
    if (create_buffer(
            dev,
            total_staging,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &staging) == 0) {
        void *mapped = NULL;
        if (vkMapMemory(dev->device, staging.memory, 0, total_staging, 0, &mapped) == VK_SUCCESS) {
            uint8_t *dst_bytes = (uint8_t *)mapped;
            for (uint32_t i = 0u; i < count; ++i) {
                if (jobs[i].src && jobs[i].byte_size > 0u) {
                    memcpy(dst_bytes + offsets[i], jobs[i].src, (size_t)jobs[i].byte_size);
                }
            }
            vkUnmapMemory(dev->device, staging.memory);

            vkResetFences(dev->device, 1, &dev->frame_fence);
            vkResetCommandBuffer(dev->cmd_buf, 0);
            VkCommandBufferBeginInfo bi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            if (vkBeginCommandBuffer(dev->cmd_buf, &bi) == VK_SUCCESS) {
                for (uint32_t i = 0u; i < count; ++i) {
                    if (jobs[i].src && jobs[i].byte_size > 0u) {
                        VkBufferCopy region = {
                            .srcOffset = offsets[i],
                            .dstOffset = 0u,
                            .size = jobs[i].byte_size,
                        };
                        vkCmdCopyBuffer(dev->cmd_buf, staging.buffer, jobs[i].dst->buffer, 1, &region);
                    }
                }
                if (vkEndCommandBuffer(dev->cmd_buf) == VK_SUCCESS) {
                    VkSubmitInfo si = {
                        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1,
                        .pCommandBuffers = &dev->cmd_buf,
                    };
                    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) == VK_SUCCESS &&
                        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                        rc = 0;
                    }
                }
            }
        }
        destroy_buffer(dev->device, &staging);
    }

    free(offsets);
    if (rc != 0) {
        for (uint32_t i = 0u; i < count; ++i) {
            destroy_buffer(dev->device, jobs[i].dst);
        }
    }
    return rc;
}

static void destroy_pipelines(VeinGpuDevice *dev) {
    if (dev->pipe_cull != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_cull, NULL);
        dev->pipe_cull = VK_NULL_HANDLE;
    }
    if (dev->pipe_vis != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_vis, NULL);
        dev->pipe_vis = VK_NULL_HANDLE;
    }
    if (dev->pipe_hiz != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_hiz, NULL);
        dev->pipe_hiz = VK_NULL_HANDLE;
    }
    if (dev->pipe_shade != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_shade, NULL);
        dev->pipe_shade = VK_NULL_HANDLE;
    }
    if (dev->pipe_synth_pbr != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_synth_pbr, NULL);
        dev->pipe_synth_pbr = VK_NULL_HANDLE;
    }
    if (dev->pipe_shadow != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_shadow, NULL);
        dev->pipe_shadow = VK_NULL_HANDLE;
    }
    if (dev->pipe_scatter != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_scatter, NULL);
        dev->pipe_scatter = VK_NULL_HANDLE;
    }
    if (dev->pipe_taa != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_taa, NULL);
        dev->pipe_taa = VK_NULL_HANDLE;
    }
    if (dev->pipe_voxel_gi_inject != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_voxel_gi_inject, NULL);
        dev->pipe_voxel_gi_inject = VK_NULL_HANDLE;
    }
    if (dev->pipe_voxel_gi_smooth != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_voxel_gi_smooth, NULL);
        dev->pipe_voxel_gi_smooth = VK_NULL_HANDLE;
    }
    if (dev->pipe_froxel_scatter != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_froxel_scatter, NULL);
        dev->pipe_froxel_scatter = VK_NULL_HANDLE;
    }
    if (dev->pipe_froxel_accum != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_froxel_accum, NULL);
        dev->pipe_froxel_accum = VK_NULL_HANDLE;
    }
    if (dev->pipe_bloom_down != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_bloom_down, NULL);
        dev->pipe_bloom_down = VK_NULL_HANDLE;
    }
    if (dev->pipe_bloom_up != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev->device, dev->pipe_bloom_up, NULL);
        dev->pipe_bloom_up = VK_NULL_HANDLE;
    }
    dev->pipelines_ready = 0u;
    dev->hiz_history_valid = 0u;
    vein_taa_history_reset(&dev->taa_state);
}

static void destroy_voxel_gi_resources(VeinGpuDevice *dev) {
    destroy_image(dev->device, &dev->vgi_clipmap_raw);
    destroy_image(dev->device, &dev->vgi_clipmap_smooth);
    destroy_buffer(dev->device, &dev->vgi_dummy_bricks);
    destroy_buffer(dev->device, &dev->vgi_dummy_attrs);
    destroy_buffer(dev->device, &dev->vgi_cell_lookup);
    destroy_buffer(dev->device, &dev->vgi_lookup_staging);
    dev->vgi_ready = 0u;
}

static void destroy_froxel_resources(VeinGpuDevice *dev) {
    destroy_image(dev->device, &dev->froxel_scatter[0]);
    destroy_image(dev->device, &dev->froxel_scatter[1]);
    destroy_image(dev->device, &dev->froxel_integrated);
    dev->froxel_ready = 0u;
    dev->froxel_images_initialized = 0u;
}

static void destroy_bloom_targets(VeinGpuDevice *dev) {
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        destroy_image(dev->device, &dev->bloom_down[i]);
        dev->bloom_w[i] = 0u;
        dev->bloom_h[i] = 0u;
    }
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT - 1u; ++i) {
        destroy_image(dev->device, &dev->bloom_up[i]);
    }
    dev->bloom_rt_width = 0u;
    dev->bloom_rt_height = 0u;
}

static int32_t ensure_bloom_targets(VeinGpuDevice *dev, uint32_t width, uint32_t height) {
    if (dev->bloom_rt_width == width && dev->bloom_rt_height == height &&
        dev->bloom_down[0].image != VK_NULL_HANDLE) {
        return 0;
    }
    if (dev->bloom_down[0].image != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev->device);
    }
    destroy_bloom_targets(dev);

    vein_compute_bloom_mip_sizes(width, height, dev->bloom_w, dev->bloom_h);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        if (create_image_2d(
                dev, dev->bloom_w[i], dev->bloom_h[i], 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
                usage, VK_IMAGE_ASPECT_COLOR_BIT, &dev->bloom_down[i]) != 0) {
            destroy_bloom_targets(dev);
            return -1;
        }
    }
    for (uint32_t i = 0u; i < VEIN_BLOOM_MIP_COUNT - 1u; ++i) {
        if (create_image_2d(
                dev, dev->bloom_w[i], dev->bloom_h[i], 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
                usage, VK_IMAGE_ASPECT_COLOR_BIT, &dev->bloom_up[i]) != 0) {
            destroy_bloom_targets(dev);
            return -1;
        }
    }
    dev->bloom_rt_width = width;
    dev->bloom_rt_height = height;
    return 0;
}

static void destroy_pbr_textures(VeinGpuDevice *dev) {
    if (dev->pbr_albedo_ao_mip0 != VK_NULL_HANDLE) {
        vkDestroyImageView(dev->device, dev->pbr_albedo_ao_mip0, NULL);
        dev->pbr_albedo_ao_mip0 = VK_NULL_HANDLE;
    }
    if (dev->pbr_normal_rh_mip0 != VK_NULL_HANDLE) {
        vkDestroyImageView(dev->device, dev->pbr_normal_rh_mip0, NULL);
        dev->pbr_normal_rh_mip0 = VK_NULL_HANDLE;
    }
    destroy_image(dev->device, &dev->pbr_albedo_ao);
    destroy_image(dev->device, &dev->pbr_normal_rh);
    dev->pbr_tex_size = 0u;
}

static void destroy_shadow_map(VeinGpuDevice *dev) {
    for (uint32_t i = 0u; i < VEIN_CSM_CASCADE_COUNT; ++i) {
        if (dev->shadow_layer_views[i] != VK_NULL_HANDLE) {
            vkDestroyImageView(dev->device, dev->shadow_layer_views[i], NULL);
            dev->shadow_layer_views[i] = VK_NULL_HANDLE;
        }
    }
    destroy_image(dev->device, &dev->shadow_map);
    dev->shadow_map_size = 0u;
}

static void destroy_render_targets(VeinGpuDevice *dev) {
    for (uint32_t i = 0; i < VEIN_MAX_HIZ_MIPS; ++i) {
        if (dev->rt_hiz_mips[i] != VK_NULL_HANDLE) {
            vkDestroyImageView(dev->device, dev->rt_hiz_mips[i], NULL);
            dev->rt_hiz_mips[i] = VK_NULL_HANDLE;
        }
    }
    destroy_image(dev->device, &dev->rt_vis);
    destroy_image(dev->device, &dev->rt_depth);
    destroy_image(dev->device, &dev->rt_hiz);
    destroy_image(dev->device, &dev->rt_out_hdr);
    destroy_image(dev->device, &dev->rt_motion);
    destroy_image(dev->device, &dev->rt_history_hdr[0]);
    destroy_image(dev->device, &dev->rt_history_hdr[1]);
    destroy_image(dev->device, &dev->rt_prev_depth);
    destroy_image(dev->device, &dev->rt_display);
    destroy_buffer(dev->device, &dev->readback_rgba);
    destroy_bloom_targets(dev);
    dev->rt_width = 0u;
    dev->rt_height = 0u;
    dev->hiz_width = 0u;
    dev->hiz_height = 0u;
    dev->hiz_mip_count = 0u;
    dev->hiz_layout_ready = 0u;
    dev->hiz_history_valid = 0u;
    dev->taa_images_initialized = 0u;
    vein_taa_history_reset(&dev->taa_state);
}

static int32_t ensure_render_targets(VeinGpuDevice *dev, uint32_t width, uint32_t height) {
    if (dev->rt_width == width && dev->rt_height == height && dev->rt_vis.image != VK_NULL_HANDLE) {
        return 0;
    }
    if (dev->rt_vis.image != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev->device);
    }
    destroy_render_targets(dev);

    uint32_t hiz_w = width > 1u ? (width >> 1u) : 1u;
    uint32_t hiz_h = height > 1u ? (height >> 1u) : 1u;
    uint32_t hiz_mips = vein_compute_mip_count(hiz_w, hiz_h);

    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_R32_UINT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_vis) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT, &dev->rt_depth) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    if (create_image_2d(
            dev, hiz_w, hiz_h, hiz_mips, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_hiz) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    for (uint32_t m = 0; m < hiz_mips; ++m) {
        VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = dev->rt_hiz.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R32_SFLOAT,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = m,
                .levelCount = 1u,
                .baseArrayLayer = 0u,
                .layerCount = 1u,
            },
        };
        if (vkCreateImageView(dev->device, &ivci, NULL, &dev->rt_hiz_mips[m]) != VK_SUCCESS) {
            destroy_render_targets(dev);
            return -1;
        }
    }
    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_out_hdr) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_R16G16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_motion) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    for (uint32_t h = 0u; h < 2u; ++h) {
        if (create_image_2d(
                dev, width, height, 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_history_hdr[h]) != 0) {
            destroy_render_targets(dev);
            return -1;
        }
    }
    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT, &dev->rt_prev_depth) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    if (create_image_2d(
            dev, width, height, 1u, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->rt_display) != 0) {
        destroy_render_targets(dev);
        return -1;
    }
    // Allocate 8 bytes/pixel so staging buffer handles both RGBA8 (TAA) and RGBA16F (fallback) readback.
    VkDeviceSize readback_bytes = (VkDeviceSize)width * (VkDeviceSize)height * 8u;
    if (create_buffer(
            dev, readback_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &dev->readback_rgba) != 0) {
        destroy_render_targets(dev);
        return -1;
    }

    dev->rt_width = width;
    dev->rt_height = height;
    dev->hiz_width = hiz_w;
    dev->hiz_height = hiz_h;
    dev->hiz_mip_count = hiz_mips;
    dev->hiz_layout_ready = 0u;
    dev->hiz_history_valid = 0u;
    dev->taa_images_initialized = 0u;
    vein_taa_history_reset(&dev->taa_state);
    return 0;
}

static int32_t init_descriptors_and_layouts(VeinGpuDevice *dev) {
    // Pass 1: cull_clusters (bindings 0..9)
    const VkDescriptorSetLayoutBinding cull_b[10] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkShaderStageFlags vis_stage = dev->caps.supports_mesh_shaders
        ? (VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT)
        : (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
    // Pass 2: vis_meshlet & shadow_meshlet (bindings 0..6)
    const VkDescriptorSetLayoutBinding vis_b[7] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, vis_stage, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vis_stage, NULL },
    };
    // Pass 3: hiz_reduce (bindings 0..2)
    const VkDescriptorSetLayoutBinding hiz_b[3] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Pass 4: shade_visibility (bindings 0..19)
    const VkDescriptorSetLayoutBinding shade_b[20] = {
        {  0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 10, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 13, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 15, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 16, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 17, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 18, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 19, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Init pass: synth_pbr_textures (bindings 0..2)
    const VkDescriptorSetLayoutBinding synth_pbr_b[3] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional pass: scatter_groundcover (bindings 0..7)
    const VkDescriptorSetLayoutBinding scatter_b[8] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Pass 5: taa_resolve (bindings 0..9)
    const VkDescriptorSetLayoutBinding taa_b[10] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: voxel_gi_inject (bindings 0, 1, 2, 3, 4, 5, 9, 10)
    const VkDescriptorSetLayoutBinding vgi_inject_b[8] = {
        {  0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 10, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: voxel_gi_smooth (bindings 5, 6)
    const VkDescriptorSetLayoutBinding vgi_smooth_b[2] = {
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: froxel_scatter (bindings 0, 1, 2, 3, 4, 7, 9, 10)
    const VkDescriptorSetLayoutBinding froxel_scatter_b[8] = {
        {  0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  7, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        {  9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 10, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: froxel_accumulate (bindings 1, 2, 5, 6)
    const VkDescriptorSetLayoutBinding froxel_accum_b[4] = {
        { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: bloom_downsample (bindings 0, 1, 3, 4)
    const VkDescriptorSetLayoutBinding bloom_down_b[4] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    // Optional M9: bloom_upsample (bindings 0, 1, 2, 3, 4)
    const VkDescriptorSetLayoutBinding bloom_up_b[5] = {
        { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };

    VkDescriptorSetLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    lci.bindingCount = 10; lci.pBindings = cull_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_cull) != VK_SUCCESS) return -1;
    lci.bindingCount = 7; lci.pBindings = vis_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_vis) != VK_SUCCESS) return -1;
    lci.bindingCount = 3; lci.pBindings = hiz_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_hiz) != VK_SUCCESS) return -1;
    lci.bindingCount = 20; lci.pBindings = shade_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_shade) != VK_SUCCESS) return -1;
    lci.bindingCount = 3; lci.pBindings = synth_pbr_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_synth_pbr) != VK_SUCCESS) return -1;
    lci.bindingCount = 8; lci.pBindings = scatter_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_scatter) != VK_SUCCESS) return -1;
    lci.bindingCount = 10; lci.pBindings = taa_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_taa) != VK_SUCCESS) return -1;
    lci.bindingCount = 8; lci.pBindings = vgi_inject_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_voxel_gi_inject) != VK_SUCCESS) return -1;
    lci.bindingCount = 2; lci.pBindings = vgi_smooth_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_voxel_gi_smooth) != VK_SUCCESS) return -1;
    lci.bindingCount = 8; lci.pBindings = froxel_scatter_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_froxel_scatter) != VK_SUCCESS) return -1;
    lci.bindingCount = 4; lci.pBindings = froxel_accum_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_froxel_accum) != VK_SUCCESS) return -1;
    lci.bindingCount = 4; lci.pBindings = bloom_down_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_bloom_down) != VK_SUCCESS) return -1;
    lci.bindingCount = 5; lci.pBindings = bloom_up_b;
    if (vkCreateDescriptorSetLayout(dev->device, &lci, NULL, &dev->dsl_bloom_up) != VK_SUCCESS) return -1;

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
    };
    plci.pSetLayouts = &dev->dsl_cull;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_cull) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_vis;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_vis) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_hiz;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_hiz) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_shade;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_shade) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_synth_pbr;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_synth_pbr) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_scatter;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_scatter) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_taa;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_taa) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_voxel_gi_inject;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_voxel_gi_inject) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_voxel_gi_smooth;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_voxel_gi_smooth) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_froxel_scatter;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_froxel_scatter) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_froxel_accum;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_froxel_accum) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_bloom_down;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_bloom_down) != VK_SUCCESS) return -1;
    plci.pSetLayouts = &dev->dsl_bloom_up;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &dev->pl_bloom_up) != VK_SUCCESS) return -1;

    const uint32_t total_sets = 10u + VEIN_MAX_HIZ_MIPS + VEIN_BLOOM_PASS_COUNT;
    const VkDescriptorPoolSize pool_sizes[5] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 23u + VEIN_MAX_HIZ_MIPS },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 27u },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  30u + VEIN_MAX_HIZ_MIPS },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  17u + VEIN_MAX_HIZ_MIPS },
        { VK_DESCRIPTOR_TYPE_SAMPLER,        14u },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = total_sets,
        .poolSizeCount = 5,
        .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(dev->device, &dpci, NULL, &dev->desc_pool) != VK_SUCCESS) return -1;

    VkDescriptorSetLayout layouts[10u + VEIN_MAX_HIZ_MIPS + VEIN_BLOOM_PASS_COUNT];
    layouts[0] = dev->dsl_cull;
    layouts[1] = dev->dsl_vis;
    layouts[2] = dev->dsl_shade;
    layouts[3] = dev->dsl_synth_pbr;
    layouts[4] = dev->dsl_scatter;
    layouts[5] = dev->dsl_taa;
    layouts[6] = dev->dsl_voxel_gi_inject;
    layouts[7] = dev->dsl_voxel_gi_smooth;
    layouts[8] = dev->dsl_froxel_scatter;
    layouts[9] = dev->dsl_froxel_accum;
    for (uint32_t i = 0; i < VEIN_MAX_HIZ_MIPS; ++i) {
        layouts[10u + i] = dev->dsl_hiz;
    }
    for (uint32_t i = 0; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        layouts[10u + VEIN_MAX_HIZ_MIPS + i] = dev->dsl_bloom_down;
    }
    for (uint32_t i = 0; i < VEIN_BLOOM_MIP_COUNT - 1u; ++i) {
        layouts[10u + VEIN_MAX_HIZ_MIPS + VEIN_BLOOM_MIP_COUNT + i] = dev->dsl_bloom_up;
    }
    VkDescriptorSet sets[10u + VEIN_MAX_HIZ_MIPS + VEIN_BLOOM_PASS_COUNT];
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dev->desc_pool,
        .descriptorSetCount = total_sets,
        .pSetLayouts = layouts,
    };
    if (vkAllocateDescriptorSets(dev->device, &dsai, sets) != VK_SUCCESS) return -1;
    dev->ds_cull = sets[0];
    dev->ds_vis = sets[1];
    dev->ds_shade = sets[2];
    dev->ds_synth_pbr = sets[3];
    dev->ds_scatter = sets[4];
    dev->ds_taa = sets[5];
    dev->ds_voxel_gi_inject = sets[6];
    dev->ds_voxel_gi_smooth = sets[7];
    dev->ds_froxel_scatter = sets[8];
    dev->ds_froxel_accum = sets[9];
    for (uint32_t i = 0; i < VEIN_MAX_HIZ_MIPS; ++i) {
        dev->ds_hiz[i] = sets[10u + i];
    }
    for (uint32_t i = 0; i < VEIN_BLOOM_MIP_COUNT; ++i) {
        dev->ds_bloom_down[i] = sets[10u + VEIN_MAX_HIZ_MIPS + i];
    }
    for (uint32_t i = 0; i < VEIN_BLOOM_MIP_COUNT - 1u; ++i) {
        dev->ds_bloom_up[i] = sets[10u + VEIN_MAX_HIZ_MIPS + VEIN_BLOOM_MIP_COUNT + i];
    }
    return 0;
}

static void cmd_image_barrier2_layers(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    uint32_t base_mip,
    uint32_t mip_count,
    uint32_t base_layer,
    uint32_t layer_count,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access,
    VkImageLayout old_layout,
    VkImageLayout new_layout
) {
    VkImageMemoryBarrier2 b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = base_mip,
            .levelCount = mip_count,
            .baseArrayLayer = base_layer,
            .layerCount = layer_count,
        },
    };
    VkDependencyInfo dep = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &b,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void cmd_image_barrier2(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    uint32_t base_mip,
    uint32_t mip_count,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access,
    VkImageLayout old_layout,
    VkImageLayout new_layout
) {
    cmd_image_barrier2_layers(
        cmd, image, aspect, base_mip, mip_count, 0u, 1u,
        src_stage, src_access, dst_stage, dst_access, old_layout, new_layout);
}

static int32_t init_samplers(VeinGpuDevice *dev) {
    VkSamplerCreateInfo cmp_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL, // Reverse-Z: zRef + bias >= shadowDepth -> lit
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    if (vkCreateSampler(dev->device, &cmp_ci, NULL, &dev->shadow_cmp_sampler) != VK_SUCCESS) {
        return -1;
    }

    VkSamplerCreateInfo mat_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod = 0.0f,
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    if (vkCreateSampler(dev->device, &mat_ci, NULL, &dev->material_sampler) != VK_SUCCESS) {
        return -1;
    }

    VkSamplerCreateInfo clamp_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    if (vkCreateSampler(dev->device, &clamp_ci, NULL, &dev->linear_clamp_sampler) != VK_SUCCESS) {
        return -1;
    }
    return 0;
}

static int32_t init_fallback_pbr_textures(VeinGpuDevice *dev) {
    destroy_pbr_textures(dev);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (create_image_2d_array(
            dev, 1u, 1u, 1u, VEIN_PBR_LAYER_COUNT, VK_FORMAT_R8G8B8A8_UNORM, usage,
            VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, &dev->pbr_albedo_ao) != 0 ||
        create_image_2d_array(
            dev, 1u, 1u, 1u, VEIN_PBR_LAYER_COUNT, VK_FORMAT_R8G8B8A8_UNORM, usage,
            VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, &dev->pbr_normal_rh) != 0) {
        destroy_pbr_textures(dev);
        return -1;
    }

    uint8_t albedo_texels[VEIN_PBR_LAYER_COUNT][4];
    uint8_t normal_texels[VEIN_PBR_LAYER_COUNT][4];
    vein_fill_fallback_pbr_texels(albedo_texels, normal_texels);

    VkBufAlloc staging = {0};
    const VkDeviceSize layer_bytes = sizeof(albedo_texels);
    const VkDeviceSize total_bytes = layer_bytes * 2u;
    if (create_buffer(
            dev, total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &staging) != 0) {
        destroy_pbr_textures(dev);
        return -1;
    }

    int32_t rc = -1;
    void *mapped = NULL;
    if (vkMapMemory(dev->device, staging.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS) {
        uint8_t *dst = (uint8_t *)mapped;
        memcpy(dst, albedo_texels, layer_bytes);
        memcpy(dst + layer_bytes, normal_texels, layer_bytes);
        vkUnmapMemory(dev->device, staging.memory);

        vkResetFences(dev->device, 1, &dev->frame_fence);
        vkResetCommandBuffer(dev->cmd_buf, 0);
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(dev->cmd_buf, &bi) == VK_SUCCESS) {
            cmd_image_barrier2_layers(
                dev->cmd_buf, dev->pbr_albedo_ao.image, VK_IMAGE_ASPECT_COLOR_BIT,
                0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            cmd_image_barrier2_layers(
                dev->cmd_buf, dev->pbr_normal_rh.image, VK_IMAGE_ASPECT_COLOR_BIT,
                0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkBufferImageCopy copy_a = {
                .bufferOffset = 0u,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, VEIN_PBR_LAYER_COUNT },
                .imageExtent = { 1u, 1u, 1u },
            };
            VkBufferImageCopy copy_n = {
                .bufferOffset = layer_bytes,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, VEIN_PBR_LAYER_COUNT },
                .imageExtent = { 1u, 1u, 1u },
            };
            vkCmdCopyBufferToImage(dev->cmd_buf, staging.buffer, dev->pbr_albedo_ao.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_a);
            vkCmdCopyBufferToImage(dev->cmd_buf, staging.buffer, dev->pbr_normal_rh.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_n);

            cmd_image_barrier2_layers(
                dev->cmd_buf, dev->pbr_albedo_ao.image, VK_IMAGE_ASPECT_COLOR_BIT,
                0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            cmd_image_barrier2_layers(
                dev->cmd_buf, dev->pbr_normal_rh.image, VK_IMAGE_ASPECT_COLOR_BIT,
                0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            if (vkEndCommandBuffer(dev->cmd_buf) == VK_SUCCESS) {
                VkSubmitInfo si = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .commandBufferCount = 1,
                    .pCommandBuffers = &dev->cmd_buf,
                };
                if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) == VK_SUCCESS &&
                    vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                    dev->pbr_tex_size = 1u;
                    rc = 0;
                }
            }
        }
    }
    destroy_buffer(dev->device, &staging);
    if (rc != 0) {
        destroy_pbr_textures(dev);
    }
    return rc;
}

static int32_t ensure_shadow_map(VeinGpuDevice *dev, uint32_t size) {
    if (dev->shadow_map_size == size && dev->shadow_map.image != VK_NULL_HANDLE) {
        return 0;
    }
    destroy_shadow_map(dev);
    if (create_image_2d_array(
            dev, size, size, 1u, VEIN_CSM_CASCADE_COUNT, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, &dev->shadow_map) != 0) {
        destroy_shadow_map(dev);
        return -1;
    }
    for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
        VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = dev->shadow_map.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_D32_SFLOAT,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0u,
                .levelCount = 1u,
                .baseArrayLayer = c,
                .layerCount = 1u,
            },
        };
        if (vkCreateImageView(dev->device, &ivci, NULL, &dev->shadow_layer_views[c]) != VK_SUCCESS) {
            destroy_shadow_map(dev);
            return -1;
        }
    }

    // Clear all 3 Reverse-Z depth layers to 0.0 and leave in SHADER_READ_ONLY_OPTIMAL.
    vkResetFences(dev->device, 1, &dev->frame_fence);
    vkResetCommandBuffer(dev->cmd_buf, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(dev->cmd_buf, &bi) != VK_SUCCESS) {
        destroy_shadow_map(dev);
        return -1;
    }
    cmd_image_barrier2_layers(
        dev->cmd_buf, dev->shadow_map.image, VK_IMAGE_ASPECT_DEPTH_BIT,
        0u, 1u, 0u, VEIN_CSM_CASCADE_COUNT,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearDepthStencilValue clr = { 0.0f, 0u };
    VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, VEIN_CSM_CASCADE_COUNT };
    vkCmdClearDepthStencilImage(dev->cmd_buf, dev->shadow_map.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clr, 1, &rng);
    cmd_image_barrier2_layers(
        dev->cmd_buf, dev->shadow_map.image, VK_IMAGE_ASPECT_DEPTH_BIT,
        0u, 1u, 0u, VEIN_CSM_CASCADE_COUNT,
        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (vkEndCommandBuffer(dev->cmd_buf) != VK_SUCCESS) {
        destroy_shadow_map(dev);
        return -1;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &dev->cmd_buf,
    };
    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) != VK_SUCCESS ||
        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_shadow_map(dev);
        return -1;
    }

    dev->shadow_map_size = size;
    return 0;
}

static int32_t init_fallback_m9_textures(VeinGpuDevice *dev) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (create_image_3d(
            dev, 1u, 1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->fallback_3d_zero) != 0 ||
        create_image_2d(
            dev, 1u, 1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
            VK_IMAGE_ASPECT_COLOR_BIT, &dev->fallback_bloom_zero) != 0) {
        destroy_image(dev->device, &dev->fallback_3d_zero);
        destroy_image(dev->device, &dev->fallback_bloom_zero);
        return -1;
    }

    VkBufAlloc staging = {0};
    if (create_buffer(
            dev, 16u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &staging) != 0) {
        destroy_image(dev->device, &dev->fallback_3d_zero);
        destroy_image(dev->device, &dev->fallback_bloom_zero);
        return -1;
    }

    int32_t rc = -1;
    void *mapped = NULL;
    if (vkMapMemory(dev->device, staging.memory, 0, 16u, 0, &mapped) == VK_SUCCESS) {
        memset(mapped, 0, 16u);
        vkUnmapMemory(dev->device, staging.memory);

        vkResetFences(dev->device, 1, &dev->frame_fence);
        vkResetCommandBuffer(dev->cmd_buf, 0);
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(dev->cmd_buf, &bi) == VK_SUCCESS) {
            cmd_image_barrier2(
                dev->cmd_buf, dev->fallback_3d_zero.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            cmd_image_barrier2(
                dev->cmd_buf, dev->fallback_bloom_zero.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkBufferImageCopy copy_zero = {
                .bufferOffset = 0u,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
                .imageExtent = { 1u, 1u, 1u },
            };
            vkCmdCopyBufferToImage(
                dev->cmd_buf, staging.buffer, dev->fallback_3d_zero.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_zero);
            vkCmdCopyBufferToImage(
                dev->cmd_buf, staging.buffer, dev->fallback_bloom_zero.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_zero);

            cmd_image_barrier2(
                dev->cmd_buf, dev->fallback_3d_zero.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            cmd_image_barrier2(
                dev->cmd_buf, dev->fallback_bloom_zero.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            if (vkEndCommandBuffer(dev->cmd_buf) == VK_SUCCESS) {
                VkSubmitInfo si = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .commandBufferCount = 1,
                    .pCommandBuffers = &dev->cmd_buf,
                };
                if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) == VK_SUCCESS &&
                    vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                    rc = 0;
                }
            }
        }
    }
    destroy_buffer(dev->device, &staging);
    if (rc != 0) {
        destroy_image(dev->device, &dev->fallback_3d_zero);
        destroy_image(dev->device, &dev->fallback_bloom_zero);
    }
    return rc;
}

static int32_t ensure_voxel_gi_resources(VeinGpuDevice *dev) {
    if (dev->vgi_ready && dev->vgi_clipmap_raw.image != VK_NULL_HANDLE) {
        return 0;
    }
    destroy_voxel_gi_resources(dev);

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (create_image_3d(
            dev, VEIN_VOXEL_GI_DIM_XZ, VEIN_VOXEL_GI_DIM_XZ, VEIN_VOXEL_GI_DEPTH,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->vgi_clipmap_raw) != 0 ||
        create_image_3d(
            dev, VEIN_VOXEL_GI_DIM_XZ, VEIN_VOXEL_GI_DIM_XZ, VEIN_VOXEL_GI_DEPTH,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->vgi_clipmap_smooth) != 0 ||
        create_buffer(
            dev, sizeof(VeinVoxelBrickHeader),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->vgi_dummy_bricks) != 0 ||
        create_buffer(
            dev, sizeof(uint32_t) * 2u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->vgi_dummy_attrs) != 0 ||
        create_buffer(
            dev, (VkDeviceSize)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->vgi_cell_lookup) != 0 ||
        create_buffer(
            dev, (VkDeviceSize)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &dev->vgi_lookup_staging) != 0) {
        destroy_voxel_gi_resources(dev);
        return -1;
    }

    vkResetFences(dev->device, 1, &dev->frame_fence);
    vkResetCommandBuffer(dev->cmd_buf, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(dev->cmd_buf, &bi) != VK_SUCCESS) {
        destroy_voxel_gi_resources(dev);
        return -1;
    }
    vkCmdFillBuffer(dev->cmd_buf, dev->vgi_dummy_bricks.buffer, 0u, VK_WHOLE_SIZE, 0u);
    vkCmdFillBuffer(dev->cmd_buf, dev->vgi_dummy_attrs.buffer, 0u, VK_WHOLE_SIZE, 0u);
    vkCmdFillBuffer(dev->cmd_buf, dev->vgi_cell_lookup.buffer, 0u, VK_WHOLE_SIZE, 0xFFFFFFFFu);
    if (vkEndCommandBuffer(dev->cmd_buf) != VK_SUCCESS) {
        destroy_voxel_gi_resources(dev);
        return -1;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &dev->cmd_buf,
    };
    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) != VK_SUCCESS ||
        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_voxel_gi_resources(dev);
        return -1;
    }

    dev->vgi_ready = 1u;
    return 0;
}

static int32_t ensure_froxel_resources(VeinGpuDevice *dev) {
    if (dev->froxel_ready && dev->froxel_integrated.image != VK_NULL_HANDLE) {
        return 0;
    }
    destroy_froxel_resources(dev);

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (create_image_3d(
            dev, VEIN_FROXEL_WIDTH, VEIN_FROXEL_HEIGHT, VEIN_FROXEL_DEPTH,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->froxel_scatter[0]) != 0 ||
        create_image_3d(
            dev, VEIN_FROXEL_WIDTH, VEIN_FROXEL_HEIGHT, VEIN_FROXEL_DEPTH,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->froxel_scatter[1]) != 0 ||
        create_image_3d(
            dev, VEIN_FROXEL_WIDTH, VEIN_FROXEL_HEIGHT, VEIN_FROXEL_DEPTH,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage, &dev->froxel_integrated) != 0) {
        destroy_froxel_resources(dev);
        return -1;
    }

    dev->froxel_ready = 1u;
    dev->froxel_images_initialized = 0u;
    return 0;
}

static void generate_array_mipmaps_cmd(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    uint32_t layer_count,
    VkPipelineStageFlags2 mip0_src_stage,
    VkAccessFlags2 mip0_src_access,
    VkImageLayout mip0_old_layout
) {
    cmd_image_barrier2_layers(
        cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layer_count,
        mip0_src_stage, mip0_src_access,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
        mip0_old_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    if (mip_levels > 1u) {
        cmd_image_barrier2_layers(
            cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 1u, mip_levels - 1u, 0u, layer_count,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }

    int32_t mw = (int32_t)width;
    int32_t mh = (int32_t)height;
    for (uint32_t m = 1u; m < mip_levels; ++m) {
        int32_t nw = mw > 1 ? (mw >> 1) : 1;
        int32_t nh = mh > 1 ? (mh >> 1) : 1;
        VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0u, layer_count },
            .srcOffsets = { { 0, 0, 0 }, { mw, mh, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, layer_count },
            .dstOffsets = { { 0, 0, 0 }, { nw, nh, 1 } },
        };
        vkCmdBlitImage(
            cmd,
            image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &blit, VK_FILTER_LINEAR);
        cmd_image_barrier2_layers(
            cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0u, layer_count,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        cmd_image_barrier2_layers(
            cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, 0u, layer_count,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        mw = nw;
        mh = nh;
    }

    cmd_image_barrier2_layers(
        cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, mip_levels - 1u, 1u, 0u, layer_count,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

static int32_t run_synth_pbr_textures(VeinGpuDevice *dev, uint32_t tex_size) {
    if (dev->pipe_synth_pbr == VK_NULL_HANDLE) {
        return -1;
    }
    destroy_pbr_textures(dev);

    const uint32_t mip_levels = vein_compute_mip_count(tex_size, tex_size);
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    if (create_image_2d_array(
            dev, tex_size, tex_size, mip_levels, VEIN_PBR_LAYER_COUNT,
            VK_FORMAT_R8G8B8A8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, &dev->pbr_albedo_ao) != 0 ||
        create_image_2d_array(
            dev, tex_size, tex_size, mip_levels, VEIN_PBR_LAYER_COUNT,
            VK_FORMAT_R8G8B8A8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, &dev->pbr_normal_rh) != 0) {
        destroy_pbr_textures(dev);
        return -1;
    }

    VkImageViewCreateInfo mip0_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, VEIN_PBR_LAYER_COUNT },
    };
    mip0_ci.image = dev->pbr_albedo_ao.image;
    if (vkCreateImageView(dev->device, &mip0_ci, NULL, &dev->pbr_albedo_ao_mip0) != VK_SUCCESS) {
        destroy_pbr_textures(dev);
        return -1;
    }
    mip0_ci.image = dev->pbr_normal_rh.image;
    if (vkCreateImageView(dev->device, &mip0_ci, NULL, &dev->pbr_normal_rh_mip0) != VK_SUCCESS) {
        destroy_pbr_textures(dev);
        return -1;
    }

    VkDescriptorBufferInfo u_info = { dev->ubo_synth_pbr.buffer, 0u, sizeof(VeinSynthPbrUniforms) };
    VkDescriptorImageInfo img_a = { .imageView = dev->pbr_albedo_ao_mip0, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo img_n = { .imageView = dev->pbr_normal_rh_mip0, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet writes[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_synth_pbr, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_info },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_synth_pbr, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &img_a },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_synth_pbr, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &img_n },
    };
    vkUpdateDescriptorSets(dev->device, 3, writes, 0, NULL);

    VeinSynthPbrUniforms synth_u = { tex_size, VEIN_PBR_LAYER_COUNT, 0u, 0u };
    vkResetFences(dev->device, 1, &dev->frame_fence);
    vkResetCommandBuffer(dev->cmd_buf, 0);
    VkCommandBuffer cmd = dev->cmd_buf;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        destroy_pbr_textures(dev);
        return -1;
    }

    vkCmdUpdateBuffer(cmd, dev->ubo_synth_pbr.buffer, 0, sizeof(synth_u), &synth_u);
    cmd_image_barrier2_layers(
        cmd, dev->pbr_albedo_ao.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    cmd_image_barrier2_layers(
        cmd, dev->pbr_normal_rh.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, VEIN_PBR_LAYER_COUNT,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    {
        VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_synth_pbr);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_synth_pbr, 0, 1, &dev->ds_synth_pbr, 0, NULL);
    vkCmdDispatch(cmd, vein_div_ceil_u32(tex_size, 8u), vein_div_ceil_u32(tex_size, 8u), VEIN_PBR_LAYER_COUNT);

    generate_array_mipmaps_cmd(
        cmd, dev->pbr_albedo_ao.image, tex_size, tex_size, mip_levels, VEIN_PBR_LAYER_COUNT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_GENERAL);
    generate_array_mipmaps_cmd(
        cmd, dev->pbr_normal_rh.image, tex_size, tex_size, mip_levels, VEIN_PBR_LAYER_COUNT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_GENERAL);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        destroy_pbr_textures(dev);
        return -1;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) != VK_SUCCESS ||
        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_pbr_textures(dev);
        return -1;
    }
    dev->pbr_tex_size = tex_size;
    return 0;
}

static VkShaderModule create_shader_module(VkDevice device, VeinShaderBlob blob) {
    if (!blob.data || blob.size == 0 || (blob.size & 3u) != 0u) {
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = blob.size,
        .pCode = (const uint32_t *)blob.data,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, NULL, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

static VkPipeline create_compute_pipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkShaderModule mod,
    const char *entry
) {
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = entry,
        },
        .layout = layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return pipe;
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

    VkPhysicalDevice best = VK_NULL_HANDLE;
    uint32_t best_q = UINT32_MAX;
    uint32_t best_ts_bits = 0;
    for (uint32_t i = 0; i < phys_count; ++i) {
        uint32_t ts_bits = 0;
        uint32_t q = find_graphics_compute_queue(phys_list[i], &ts_bits);
        if (q == UINT32_MAX) {
            continue;
        }
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys_list[i], &props);
        if (best == VK_NULL_HANDLE || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            best = phys_list[i];
            best_q = q;
            best_ts_bits = ts_bits;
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
    dev->timestamp_valid_bits = best_ts_bits;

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
        mesh_props.maxMeshOutputPrimitives >= 124u &&
        mesh_props.maxMeshWorkGroupCount[0] > 0u &&
        mesh_props.maxMeshWorkGroupCount[1] > 0u &&
        mesh_props.maxMeshWorkGroupTotalCount > 0u;

    dev->timestamp_period_ns = props2.properties.limits.timestampPeriod;
    dev->min_ubo_align = props2.properties.limits.minUniformBufferOffsetAlignment;
    dev->max_mesh_workgroup_count_x = mesh_ok ? mesh_props.maxMeshWorkGroupCount[0] : 0u;
    dev->max_mesh_workgroup_count_y = mesh_ok ? mesh_props.maxMeshWorkGroupCount[1] : 0u;
    dev->max_mesh_workgroup_total_count = mesh_ok ? mesh_props.maxMeshWorkGroupTotalCount : 0u;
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
        .shaderStorageImageReadWithoutFormat = avail_feats.features.shaderStorageImageReadWithoutFormat,
        .shaderStorageImageWriteWithoutFormat = avail_feats.features.shaderStorageImageWriteWithoutFormat,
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

    if (mesh_ok) {
        dev->cmd_draw_mesh_tasks_indirect =
            (PFN_vkCmdDrawMeshTasksIndirectEXT)vkGetDeviceProcAddr(dev->device, "vkCmdDrawMeshTasksIndirectEXT");
        if (!dev->cmd_draw_mesh_tasks_indirect) {
            dev->caps.supports_mesh_shaders = 0u;
            dev->caps.max_mesh_verts = 0u;
            dev->caps.max_mesh_tris = 0u;
        }
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = best_q,
    };
    if (vkCreateCommandPool(dev->device, &cpci, NULL, &dev->cmd_pool) != VK_SUCCESS) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = dev->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(dev->device, &cbai, &dev->cmd_buf) != VK_SUCCESS) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(dev->device, &fci, NULL, &dev->frame_fence) != VK_SUCCESS) {
        vein_gpu_destroy(dev);
        return NULL;
    }
    if (dev->timestamp_valid_bits > 0u) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = VEIN_TS_QUERY_COUNT,
        };
        if (vkCreateQueryPool(dev->device, &qpci, NULL, &dev->ts_pool) != VK_SUCCESS) {
            vein_gpu_destroy(dev);
            return NULL;
        }
    }

    if (init_descriptors_and_layouts(dev) != 0) {
        vein_gpu_destroy(dev);
        return NULL;
    }

    VkDeviceSize ubo_align = dev->min_ubo_align > 64u ? dev->min_ubo_align : 64u;
    dev->ubo_hiz_stride = align_up_size(sizeof(VeinHiZUniforms), ubo_align);
    dev->ubo_bloom_stride = align_up_size(sizeof(VeinBloomUniforms), ubo_align);
    VkBufferUsageFlags ubo_usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (create_buffer(dev, sizeof(VeinCullUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_cull) != 0 ||
        create_buffer(dev, sizeof(VeinViewUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_view) != 0 ||
        create_buffer(dev, dev->ubo_hiz_stride * VEIN_MAX_HIZ_MIPS, ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_hiz) != 0 ||
        create_buffer(dev, sizeof(VeinShadeUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_shade) != 0 ||
        create_buffer(dev, sizeof(VeinSynthPbrUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_synth_pbr) != 0 ||
        create_buffer(dev, sizeof(VeinScatterUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_scatter) != 0 ||
        create_buffer(dev, sizeof(VeinTerrainMetaUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_terrain_meta) != 0 ||
        create_buffer(dev, sizeof(VeinTaaUniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_taa) != 0 ||
        create_buffer(dev, sizeof(VeinM9Uniforms), ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_m9) != 0 ||
        create_buffer(dev, dev->ubo_bloom_stride * VEIN_BLOOM_PASS_COUNT, ubo_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dev->ubo_bloom) != 0 ||
        create_buffer(dev, sizeof(uint32_t) * 2u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &dev->dummy_scatter_counter) != 0 ||
        create_buffer(dev, sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &dev->readback_stats) != 0 ||
        init_samplers(dev) != 0 ||
        init_fallback_pbr_textures(dev) != 0 ||
        init_fallback_m9_textures(dev) != 0 ||
        ensure_shadow_map(dev, 1u) != 0) {
        vein_gpu_destroy(dev);
        return NULL;
    }

    {
        void *mapped = NULL;
        if (vkMapMemory(dev->device, dev->dummy_scatter_counter.memory, 0, dev->dummy_scatter_counter.size, 0, &mapped) != VK_SUCCESS) {
            vein_gpu_destroy(dev);
            return NULL;
        }
        memset(mapped, 0, (size_t)dev->dummy_scatter_counter.size);
        vkUnmapMemory(dev->device, dev->dummy_scatter_counter.memory);
    }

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
        vkDeviceWaitIdle(dev->device);
        destroy_render_targets(dev);
        destroy_voxel_gi_resources(dev);
        destroy_froxel_resources(dev);
        destroy_image(dev->device, &dev->fallback_3d_zero);
        destroy_image(dev->device, &dev->fallback_bloom_zero);
        destroy_pbr_textures(dev);
        destroy_shadow_map(dev);
        destroy_pipelines(dev);
        if (dev->shadow_cmp_sampler != VK_NULL_HANDLE) vkDestroySampler(dev->device, dev->shadow_cmp_sampler, NULL);
        if (dev->material_sampler != VK_NULL_HANDLE) vkDestroySampler(dev->device, dev->material_sampler, NULL);
        if (dev->linear_clamp_sampler != VK_NULL_HANDLE) vkDestroySampler(dev->device, dev->linear_clamp_sampler, NULL);
        destroy_buffer(dev->device, &dev->ubo_cull);
        destroy_buffer(dev->device, &dev->ubo_view);
        destroy_buffer(dev->device, &dev->ubo_hiz);
        destroy_buffer(dev->device, &dev->ubo_shade);
        destroy_buffer(dev->device, &dev->ubo_synth_pbr);
        destroy_buffer(dev->device, &dev->ubo_scatter);
        destroy_buffer(dev->device, &dev->ubo_terrain_meta);
        destroy_buffer(dev->device, &dev->ubo_taa);
        destroy_buffer(dev->device, &dev->ubo_m9);
        destroy_buffer(dev->device, &dev->ubo_bloom);
        destroy_buffer(dev->device, &dev->dummy_scatter_counter);
        destroy_buffer(dev->device, &dev->readback_stats);
        if (dev->desc_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev->device, dev->desc_pool, NULL);
        if (dev->pl_cull != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_cull, NULL);
        if (dev->pl_vis != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_vis, NULL);
        if (dev->pl_hiz != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_hiz, NULL);
        if (dev->pl_shade != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_shade, NULL);
        if (dev->pl_synth_pbr != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_synth_pbr, NULL);
        if (dev->pl_scatter != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_scatter, NULL);
        if (dev->pl_taa != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_taa, NULL);
        if (dev->pl_voxel_gi_inject != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_voxel_gi_inject, NULL);
        if (dev->pl_voxel_gi_smooth != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_voxel_gi_smooth, NULL);
        if (dev->pl_froxel_scatter != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_froxel_scatter, NULL);
        if (dev->pl_froxel_accum != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_froxel_accum, NULL);
        if (dev->pl_bloom_down != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_bloom_down, NULL);
        if (dev->pl_bloom_up != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev->device, dev->pl_bloom_up, NULL);
        if (dev->dsl_cull != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_cull, NULL);
        if (dev->dsl_vis != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_vis, NULL);
        if (dev->dsl_hiz != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_hiz, NULL);
        if (dev->dsl_shade != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_shade, NULL);
        if (dev->dsl_synth_pbr != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_synth_pbr, NULL);
        if (dev->dsl_scatter != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_scatter, NULL);
        if (dev->dsl_taa != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_taa, NULL);
        if (dev->dsl_voxel_gi_inject != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_voxel_gi_inject, NULL);
        if (dev->dsl_voxel_gi_smooth != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_voxel_gi_smooth, NULL);
        if (dev->dsl_froxel_scatter != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_froxel_scatter, NULL);
        if (dev->dsl_froxel_accum != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_froxel_accum, NULL);
        if (dev->dsl_bloom_down != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_bloom_down, NULL);
        if (dev->dsl_bloom_up != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev->device, dev->dsl_bloom_up, NULL);
        if (dev->ts_pool != VK_NULL_HANDLE) vkDestroyQueryPool(dev->device, dev->ts_pool, NULL);
        if (dev->frame_fence != VK_NULL_HANDLE) vkDestroyFence(dev->device, dev->frame_fence, NULL);
        if (dev->cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(dev->device, dev->cmd_pool, NULL);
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

int32_t vein_gpu_load_shaders(VeinGpuDevice *dev, const VeinShaderBundleDesc *bundle) {
    if (!dev || !bundle) {
        return -1;
    }
    if (!dev->caps.supports_mesh_shaders || !dev->cmd_draw_mesh_tasks_indirect) {
        return -2;
    }

    vkDeviceWaitIdle(dev->device);
    destroy_pipelines(dev);

    VkShaderModule m_cull = create_shader_module(dev->device, bundle->cull_clusters);
    VkShaderModule m_vis_mesh = create_shader_module(dev->device, bundle->vis_mesh);
    VkShaderModule m_vis_frag = create_shader_module(dev->device, bundle->vis_frag);
    VkShaderModule m_hiz = create_shader_module(dev->device, bundle->hiz_reduce);
    VkShaderModule m_shade = create_shader_module(dev->device, bundle->shade_visibility);

    const uint32_t want_synth = (bundle->synth_pbr_compute.data != NULL && bundle->synth_pbr_compute.size > 0u) ? 1u : 0u;
    const uint32_t want_shadow = (bundle->shadow_mesh.data != NULL && bundle->shadow_mesh.size > 0u) ? 1u : 0u;
    const uint32_t want_scatter = (bundle->scatter_groundcover.data != NULL && bundle->scatter_groundcover.size > 0u) ? 1u : 0u;
    const uint32_t want_taa = (bundle->taa_resolve.data != NULL && bundle->taa_resolve.size > 0u) ? 1u : 0u;
    const uint32_t want_vgi_inject = (bundle->voxel_gi_inject.data != NULL && bundle->voxel_gi_inject.size > 0u) ? 1u : 0u;
    const uint32_t want_vgi_smooth = (bundle->voxel_gi_smooth.data != NULL && bundle->voxel_gi_smooth.size > 0u) ? 1u : 0u;
    const uint32_t want_froxel_scatter = (bundle->froxel_scatter.data != NULL && bundle->froxel_scatter.size > 0u) ? 1u : 0u;
    const uint32_t want_froxel_accum = (bundle->froxel_accumulate.data != NULL && bundle->froxel_accumulate.size > 0u) ? 1u : 0u;
    const uint32_t want_bloom_down = (bundle->bloom_downsample.data != NULL && bundle->bloom_downsample.size > 0u) ? 1u : 0u;
    const uint32_t want_bloom_up = (bundle->bloom_upsample.data != NULL && bundle->bloom_upsample.size > 0u) ? 1u : 0u;

    VkShaderModule m_synth = want_synth ? create_shader_module(dev->device, bundle->synth_pbr_compute) : VK_NULL_HANDLE;
    VkShaderModule m_shadow = want_shadow ? create_shader_module(dev->device, bundle->shadow_mesh) : VK_NULL_HANDLE;
    VkShaderModule m_scatter = want_scatter ? create_shader_module(dev->device, bundle->scatter_groundcover) : VK_NULL_HANDLE;
    VkShaderModule m_taa = want_taa ? create_shader_module(dev->device, bundle->taa_resolve) : VK_NULL_HANDLE;
    VkShaderModule m_vgi_inject = want_vgi_inject ? create_shader_module(dev->device, bundle->voxel_gi_inject) : VK_NULL_HANDLE;
    VkShaderModule m_vgi_smooth = want_vgi_smooth ? create_shader_module(dev->device, bundle->voxel_gi_smooth) : VK_NULL_HANDLE;
    VkShaderModule m_froxel_scatter = want_froxel_scatter ? create_shader_module(dev->device, bundle->froxel_scatter) : VK_NULL_HANDLE;
    VkShaderModule m_froxel_accum = want_froxel_accum ? create_shader_module(dev->device, bundle->froxel_accumulate) : VK_NULL_HANDLE;
    VkShaderModule m_bloom_down = want_bloom_down ? create_shader_module(dev->device, bundle->bloom_downsample) : VK_NULL_HANDLE;
    VkShaderModule m_bloom_up = want_bloom_up ? create_shader_module(dev->device, bundle->bloom_upsample) : VK_NULL_HANDLE;

    int32_t rc = -1;
    if (m_cull && m_vis_mesh && m_vis_frag && m_hiz && m_shade &&
        (!want_synth || m_synth) && (!want_shadow || m_shadow) &&
        (!want_scatter || m_scatter) && (!want_taa || m_taa) &&
        (!want_vgi_inject || m_vgi_inject) && (!want_vgi_smooth || m_vgi_smooth) &&
        (!want_froxel_scatter || m_froxel_scatter) && (!want_froxel_accum || m_froxel_accum) &&
        (!want_bloom_down || m_bloom_down) && (!want_bloom_up || m_bloom_up)) {
        dev->pipe_cull = create_compute_pipeline(dev->device, dev->pl_cull, m_cull, "cullClustersMain");
        dev->pipe_hiz = create_compute_pipeline(dev->device, dev->pl_hiz, m_hiz, "hizReduceMinMain");
        dev->pipe_shade = create_compute_pipeline(dev->device, dev->pl_shade, m_shade, "shadeVisibilityMain");
        if (want_synth) {
            dev->pipe_synth_pbr = create_compute_pipeline(dev->device, dev->pl_synth_pbr, m_synth, "synthPbrMain");
        }
        if (want_scatter) {
            dev->pipe_scatter = create_compute_pipeline(dev->device, dev->pl_scatter, m_scatter, "scatterGroundcoverMain");
        }
        if (want_taa) {
            dev->pipe_taa = create_compute_pipeline(dev->device, dev->pl_taa, m_taa, "taaResolveMain");
        }
        if (want_vgi_inject) {
            dev->pipe_voxel_gi_inject = create_compute_pipeline(dev->device, dev->pl_voxel_gi_inject, m_vgi_inject, "voxelGiInjectMain");
        }
        if (want_vgi_smooth) {
            dev->pipe_voxel_gi_smooth = create_compute_pipeline(dev->device, dev->pl_voxel_gi_smooth, m_vgi_smooth, "voxelGiSmoothMain");
        }
        if (want_froxel_scatter) {
            dev->pipe_froxel_scatter = create_compute_pipeline(dev->device, dev->pl_froxel_scatter, m_froxel_scatter, "froxelScatterMain");
        }
        if (want_froxel_accum) {
            dev->pipe_froxel_accum = create_compute_pipeline(dev->device, dev->pl_froxel_accum, m_froxel_accum, "froxelAccumulateMain");
        }
        if (want_bloom_down) {
            dev->pipe_bloom_down = create_compute_pipeline(dev->device, dev->pl_bloom_down, m_bloom_down, "bloomDownsampleMain");
        }
        if (want_bloom_up) {
            dev->pipe_bloom_up = create_compute_pipeline(dev->device, dev->pl_bloom_up, m_bloom_up, "bloomUpsampleMain");
        }

        const VkPipelineShaderStageCreateInfo vis_stages[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
                .module = m_vis_mesh,
                .pName = "visMeshletMain",
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = m_vis_frag,
                .pName = "visFragmentMain",
            },
        };
        VkPipelineViewportStateCreateInfo vp_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        VkPipelineRasterizationStateCreateInfo rast = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo msaa = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        VkPipelineDepthStencilStateCreateInfo ds = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_GREATER, // Reverse-Z
        };
        VkPipelineColorBlendAttachmentState cb_att = {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT,
        };
        VkPipelineColorBlendStateCreateInfo cb = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cb_att,
        };
        const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dyn = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dyn_states,
        };
        VkFormat vis_fmt = VK_FORMAT_R32_UINT;
        VkPipelineRenderingCreateInfo rend_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 1,
            .pColorAttachmentFormats = &vis_fmt,
            .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
        };
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &rend_ci,
            .stageCount = 2,
            .pStages = vis_stages,
            .pViewportState = &vp_state,
            .pRasterizationState = &rast,
            .pMultisampleState = &msaa,
            .pDepthStencilState = &ds,
            .pColorBlendState = &cb,
            .pDynamicState = &dyn,
            .layout = dev->pl_vis,
        };

        int32_t shadow_ok = 1;
        if (want_shadow) {
            const VkPipelineShaderStageCreateInfo shadow_stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
                .module = m_shadow,
                .pName = "shadowMeshletMain",
            };
            VkPipelineColorBlendStateCreateInfo shadow_cb = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 0,
                .pAttachments = NULL,
            };
            VkPipelineRenderingCreateInfo shadow_rend_ci = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 0,
                .pColorAttachmentFormats = NULL,
                .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
            };
            VkGraphicsPipelineCreateInfo shadow_gpci = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .pNext = &shadow_rend_ci,
                .stageCount = 1,
                .pStages = &shadow_stage,
                .pViewportState = &vp_state,
                .pRasterizationState = &rast,
                .pMultisampleState = &msaa,
                .pDepthStencilState = &ds,
                .pColorBlendState = &shadow_cb,
                .pDynamicState = &dyn,
                .layout = dev->pl_vis,
            };
            shadow_ok = (vkCreateGraphicsPipelines(dev->device, VK_NULL_HANDLE, 1, &shadow_gpci, NULL, &dev->pipe_shadow) == VK_SUCCESS &&
                         dev->pipe_shadow != VK_NULL_HANDLE) ? 1 : 0;
        }

        if (vkCreateGraphicsPipelines(dev->device, VK_NULL_HANDLE, 1, &gpci, NULL, &dev->pipe_vis) == VK_SUCCESS &&
            dev->pipe_cull && dev->pipe_vis && dev->pipe_hiz && dev->pipe_shade &&
            (!want_synth || dev->pipe_synth_pbr) && shadow_ok &&
            (!want_scatter || dev->pipe_scatter) && (!want_taa || dev->pipe_taa) &&
            (!want_vgi_inject || dev->pipe_voxel_gi_inject) && (!want_vgi_smooth || dev->pipe_voxel_gi_smooth) &&
            (!want_froxel_scatter || dev->pipe_froxel_scatter) && (!want_froxel_accum || dev->pipe_froxel_accum) &&
            (!want_bloom_down || dev->pipe_bloom_down) && (!want_bloom_up || dev->pipe_bloom_up)) {
            int32_t aux_ok = 0;
            if (dev->custom_pbr_loaded == 0u) {
                if (want_synth) {
                    aux_ok = run_synth_pbr_textures(dev, VEIN_PBR_TEX_SIZE);
                } else if (dev->pbr_tex_size != 1u) {
                    aux_ok = init_fallback_pbr_textures(dev);
                }
            }
            if (aux_ok == 0) {
                aux_ok = ensure_shadow_map(dev, want_shadow ? VEIN_SHADOW_MAP_SIZE : 1u);
            }
            if (aux_ok == 0) {
                if (want_vgi_inject && want_vgi_smooth) {
                    aux_ok = ensure_voxel_gi_resources(dev);
                } else {
                    destroy_voxel_gi_resources(dev);
                }
            }
            if (aux_ok == 0) {
                if (want_froxel_scatter && want_froxel_accum) {
                    aux_ok = ensure_froxel_resources(dev);
                } else {
                    destroy_froxel_resources(dev);
                }
            }
            if (aux_ok == 0 && !(want_bloom_down && want_bloom_up)) {
                destroy_bloom_targets(dev);
            }
            if (aux_ok == 0) {
                dev->pipelines_ready = 1u;
                rc = 0;
            }
        }
    }

    if (m_cull) vkDestroyShaderModule(dev->device, m_cull, NULL);
    if (m_vis_mesh) vkDestroyShaderModule(dev->device, m_vis_mesh, NULL);
    if (m_vis_frag) vkDestroyShaderModule(dev->device, m_vis_frag, NULL);
    if (m_hiz) vkDestroyShaderModule(dev->device, m_hiz, NULL);
    if (m_shade) vkDestroyShaderModule(dev->device, m_shade, NULL);
    if (m_synth) vkDestroyShaderModule(dev->device, m_synth, NULL);
    if (m_shadow) vkDestroyShaderModule(dev->device, m_shadow, NULL);
    if (m_scatter) vkDestroyShaderModule(dev->device, m_scatter, NULL);
    if (m_taa) vkDestroyShaderModule(dev->device, m_taa, NULL);
    if (m_vgi_inject) vkDestroyShaderModule(dev->device, m_vgi_inject, NULL);
    if (m_vgi_smooth) vkDestroyShaderModule(dev->device, m_vgi_smooth, NULL);
    if (m_froxel_scatter) vkDestroyShaderModule(dev->device, m_froxel_scatter, NULL);
    if (m_froxel_accum) vkDestroyShaderModule(dev->device, m_froxel_accum, NULL);
    if (m_bloom_down) vkDestroyShaderModule(dev->device, m_bloom_down, NULL);
    if (m_bloom_up) vkDestroyShaderModule(dev->device, m_bloom_up, NULL);

    if (rc != 0) {
        destroy_pipelines(dev);
    }
    return rc;
}

int32_t vein_gpu_upload_pbr_textures(
    VeinGpuDevice *dev,
    uint32_t width,
    uint32_t height,
    uint32_t layer_count,
    const uint8_t *albedo_ao_rgba8,
    const uint8_t *normal_rh_rgba8
) {
    if (!dev ||
        vein_validate_pbr_texture_upload(width, height, layer_count, albedo_ao_rgba8, normal_rh_rgba8) != 0) {
        return -1;
    }

    vkDeviceWaitIdle(dev->device);

    const uint32_t mip_levels = vein_compute_mip_count(width, height);
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkImgAlloc new_albedo = {0};
    VkImgAlloc new_normal = {0};
    if (create_image_2d_array(
            dev, width, height, mip_levels, layer_count,
            VK_FORMAT_R8G8B8A8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, &new_albedo) != 0 ||
        create_image_2d_array(
            dev, width, height, mip_levels, layer_count,
            VK_FORMAT_R8G8B8A8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, &new_normal) != 0) {
        destroy_image(dev->device, &new_albedo);
        destroy_image(dev->device, &new_normal);
        return -1;
    }

    const VkDeviceSize array_bytes =
        (VkDeviceSize)width * (VkDeviceSize)height * (VkDeviceSize)layer_count * 4u;
    const VkDeviceSize total_bytes = array_bytes * 2u;

    VkBufAlloc staging = {0};
    if (create_buffer(
            dev, total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &staging) != 0) {
        destroy_image(dev->device, &new_albedo);
        destroy_image(dev->device, &new_normal);
        return -1;
    }

    int32_t rc = -1;
    void *mapped = NULL;
    if (vkMapMemory(dev->device, staging.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS) {
        uint8_t *dst = (uint8_t *)mapped;
        memcpy(dst, albedo_ao_rgba8, (size_t)array_bytes);
        memcpy(dst + array_bytes, normal_rh_rgba8, (size_t)array_bytes);
        vkUnmapMemory(dev->device, staging.memory);

        vkResetFences(dev->device, 1, &dev->frame_fence);
        vkResetCommandBuffer(dev->cmd_buf, 0);
        VkCommandBuffer cmd = dev->cmd_buf;
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS) {
            cmd_image_barrier2_layers(
                cmd, new_albedo.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layer_count,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            cmd_image_barrier2_layers(
                cmd, new_normal.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layer_count,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkBufferImageCopy copy_a = {
                .bufferOffset = 0u,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, layer_count },
                .imageExtent = { width, height, 1u },
            };
            VkBufferImageCopy copy_n = {
                .bufferOffset = array_bytes,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, layer_count },
                .imageExtent = { width, height, 1u },
            };
            vkCmdCopyBufferToImage(
                cmd, staging.buffer, new_albedo.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_a);
            vkCmdCopyBufferToImage(
                cmd, staging.buffer, new_normal.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_n);

            generate_array_mipmaps_cmd(
                cmd, new_albedo.image, width, height, mip_levels, layer_count,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            generate_array_mipmaps_cmd(
                cmd, new_normal.image, width, height, mip_levels, layer_count,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            if (vkEndCommandBuffer(cmd) == VK_SUCCESS) {
                VkSubmitInfo si = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .commandBufferCount = 1,
                    .pCommandBuffers = &cmd,
                };
                if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) == VK_SUCCESS &&
                    vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                    rc = 0;
                }
            }
        }
    }

    destroy_buffer(dev->device, &staging);
    if (rc != 0) {
        destroy_image(dev->device, &new_albedo);
        destroy_image(dev->device, &new_normal);
        return -1;
    }

    destroy_pbr_textures(dev);
    dev->pbr_albedo_ao = new_albedo;
    dev->pbr_normal_rh = new_normal;
    dev->pbr_tex_size = width;
    dev->custom_pbr_loaded = 1u;
    vein_taa_history_reset(&dev->taa_state);
    return 0;
}

VeinGpuScene *vein_gpu_upload_scene(VeinGpuDevice *dev, const VeinSceneUploadDesc *desc) {
    if (!dev || vein_validate_scene_upload(desc) != 0) {
        return NULL;
    }

    const VeinCullWorkItem *work_ptr = NULL;
    uint32_t work_count = 0u;
    VeinCullWorkItem *auto_work = NULL;
    if (vein_prepare_work_items(desc, &work_ptr, &work_count, &auto_work) != 0) {
        return NULL;
    }

    VeinGpuScene *scene = (VeinGpuScene *)calloc(1, sizeof(VeinGpuScene));
    if (!scene) {
        free(auto_work);
        return NULL;
    }

    const uint32_t hw_mesh_cap = vein_compute_mesh_grid_capacity(
        dev->max_mesh_workgroup_count_x,
        dev->max_mesh_workgroup_count_y,
        dev->max_mesh_workgroup_total_count);
    uint32_t max_vis = vein_clamp_max_visible_clusters(
        desc->max_visible_clusters, work_count, hw_mesh_cap);
    scene->instance_count = desc->instance_count;
    scene->instance_capacity = desc->instance_count;
    scene->cluster_count = desc->cluster_count;
    scene->work_item_count = work_count;
    scene->shadow_work_count = vein_compute_shadow_work_prefix(
        desc->instances, desc->instance_count, work_ptr, work_count);
    scene->work_capacity = work_count;
    scene->max_visible_clusters = max_vis;

    const VkUploadJob jobs[5] = {
        { desc->instances, (VkDeviceSize)desc->instance_count * sizeof(VeinInstanceGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &scene->instances },
        { desc->clusters,  (VkDeviceSize)desc->cluster_count * sizeof(VeinClusterHeader), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scene->clusters },
        { work_ptr,        (VkDeviceSize)work_count * sizeof(VeinCullWorkItem),           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &scene->work_items },
        { desc->vertices,  (VkDeviceSize)desc->vertex_count * sizeof(VeinClusterVertex),  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scene->vertices },
        { desc->triangles, (VkDeviceSize)desc->triangle_count * sizeof(uint32_t),         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scene->triangles },
    };

    int32_t err = upload_device_buffers_batched(dev, jobs, 5u);
    err |= create_buffer(dev, (VkDeviceSize)max_vis * sizeof(VeinVisibleCluster),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->visible_out);
    err |= create_buffer(dev, sizeof(VeinDispatchIndirectArgs),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->mesh_dispatch_args);
    // Mesh-only devices never write fallback args (emit_indexed_fallback == 0u), so bind a 1-element dummy buffer.
    err |= create_buffer(dev, sizeof(VeinDrawIndexedIndirectArgs),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->indexed_fallback_args);
    err |= create_buffer(dev, sizeof(uint32_t),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->raw_counter);

    free(auto_work);
    if (err != 0) {
        vein_gpu_destroy_scene(dev, scene);
        return NULL;
    }
    return scene;
}

static void destroy_scene_groundcover(VkDevice device, VeinGpuScene *scene) {
    if (!scene) {
        return;
    }
    destroy_image(device, &scene->gc_terrain_field);
    destroy_buffer(device, &scene->gc_species);
    destroy_buffer(device, &scene->gc_dispatch_args);
    destroy_buffer(device, &scene->gc_counters);
    scene->gc_enabled = 0u;
    scene->gc_instance_base = 0u;
    scene->gc_work_base = 0u;
    scene->gc_capacity = 0u;
    scene->gc_seed = 0u;
    memset(&scene->gc_terrain_meta, 0, sizeof(scene->gc_terrain_meta));
}

static int32_t grow_device_buffer_preserve(
    VeinGpuDevice *dev,
    VkBufAlloc *buf,
    VkDeviceSize old_bytes,
    VkDeviceSize new_bytes,
    VkBufferUsageFlags usage
) {
    VkBufAlloc grown = {0};
    if (create_buffer(
            dev, new_bytes,
            usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &grown) != 0) {
        return -1;
    }
    vkResetFences(dev->device, 1, &dev->frame_fence);
    vkResetCommandBuffer(dev->cmd_buf, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(dev->cmd_buf, &bi) != VK_SUCCESS) {
        destroy_buffer(dev->device, &grown);
        return -1;
    }
    // Zero-fill entire newly allocated buffer so tail bytes past old_bytes are never uninitialized.
    vkCmdFillBuffer(dev->cmd_buf, grown.buffer, 0u, VK_WHOLE_SIZE, 0u);
    if (old_bytes > 0u && buf->buffer != VK_NULL_HANDLE) {
        VkDeviceSize copy_bytes = old_bytes < buf->size ? old_bytes : buf->size;
        VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        };
        VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
        };
        vkCmdPipelineBarrier2(dev->cmd_buf, &dep);
        VkBufferCopy region = { .srcOffset = 0u, .dstOffset = 0u, .size = copy_bytes };
        vkCmdCopyBuffer(dev->cmd_buf, buf->buffer, grown.buffer, 1, &region);
    }
    if (vkEndCommandBuffer(dev->cmd_buf) != VK_SUCCESS) {
        destroy_buffer(dev->device, &grown);
        return -1;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &dev->cmd_buf,
    };
    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) != VK_SUCCESS ||
        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_buffer(dev->device, &grown);
        return -1;
    }
    destroy_buffer(dev->device, buf);
    *buf = grown;
    return 0;
}

int32_t vein_gpu_configure_groundcover(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinGroundcoverDesc *desc
) {
    if (!dev || !scene ||
        vein_validate_groundcover_desc(desc, scene->cluster_count) != 0 ||
        desc->instance_base > scene->instance_count ||
        desc->work_base > scene->work_item_count) {
        return -1;
    }

    vkDeviceWaitIdle(dev->device);
    destroy_scene_groundcover(dev->device, scene);

    const uint32_t species_slots = (desc->species_count < VEIN_SCATTER_MIN_SPECIES)
        ? VEIN_SCATTER_MIN_SPECIES
        : desc->species_count;
    VeinGroundcoverSpecies *species_padded =
        (VeinGroundcoverSpecies *)calloc(species_slots, sizeof(VeinGroundcoverSpecies));
    if (!species_padded) {
        return -1;
    }
    for (uint32_t i = 0u; i < species_slots; ++i) {
        species_padded[i] = desc->species[i % desc->species_count];
    }

    const VkDeviceSize terrain_bytes =
        (VkDeviceSize)desc->terrain_res * (VkDeviceSize)desc->terrain_res * 4u * sizeof(float);
    const VkDeviceSize species_bytes = (VkDeviceSize)species_slots * sizeof(VeinGroundcoverSpecies);

    int32_t rc = -1;
    VkBufAlloc staging = {0};
    if (create_image_2d(
            dev, desc->terrain_res, desc->terrain_res, 1u, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &scene->gc_terrain_field) == 0 &&
        create_buffer(
            dev, species_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->gc_species) == 0 &&
        create_buffer(
            dev, sizeof(VeinDispatchIndirectArgs),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->gc_dispatch_args) == 0 &&
        create_buffer(
            dev, sizeof(uint32_t) * 2u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &scene->gc_counters) == 0) {

        const VkDeviceSize species_off = align_up_size(terrain_bytes, 16u);
        const VkDeviceSize total_staging = species_off + species_bytes;
        if (create_buffer(
                dev, total_staging, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                &staging) == 0) {
            void *mapped = NULL;
            if (vkMapMemory(dev->device, staging.memory, 0, total_staging, 0, &mapped) == VK_SUCCESS) {
                uint8_t *dst = (uint8_t *)mapped;
                memcpy(dst, desc->terrain_height_normals_rgba32f, (size_t)terrain_bytes);
                memcpy(dst + species_off, species_padded, (size_t)species_bytes);
                vkUnmapMemory(dev->device, staging.memory);

                vkResetFences(dev->device, 1, &dev->frame_fence);
                vkResetCommandBuffer(dev->cmd_buf, 0);
                VkCommandBufferBeginInfo bi = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                };
                if (vkBeginCommandBuffer(dev->cmd_buf, &bi) == VK_SUCCESS) {
                    cmd_image_barrier2(
                        dev->cmd_buf, scene->gc_terrain_field.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

                    VkBufferImageCopy img_copy = {
                        .bufferOffset = 0u,
                        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
                        .imageExtent = { desc->terrain_res, desc->terrain_res, 1u },
                    };
                    vkCmdCopyBufferToImage(
                        dev->cmd_buf, staging.buffer, scene->gc_terrain_field.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &img_copy);

                    cmd_image_barrier2(
                        dev->cmd_buf, scene->gc_terrain_field.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

                    VkBufferCopy sp_copy = {
                        .srcOffset = species_off,
                        .dstOffset = 0u,
                        .size = species_bytes,
                    };
                    vkCmdCopyBuffer(dev->cmd_buf, staging.buffer, scene->gc_species.buffer, 1, &sp_copy);

                    if (vkEndCommandBuffer(dev->cmd_buf) == VK_SUCCESS) {
                        VkSubmitInfo si = {
                            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1,
                            .pCommandBuffers = &dev->cmd_buf,
                        };
                        if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) == VK_SUCCESS &&
                            vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                            rc = 0;
                        }
                    }
                }
            }
            destroy_buffer(dev->device, &staging);
        }
    }

    free(species_padded);
    if (rc != 0) {
        destroy_scene_groundcover(dev->device, scene);
        return -1;
    }

    // Ensure scene instance, work-item, and visible-cluster buffers cover desc->capacity.
    if (desc->capacity > scene->instance_capacity) {
        if (grow_device_buffer_preserve(
                dev, &scene->instances,
                (VkDeviceSize)scene->instance_count * sizeof(VeinInstanceGpu),
                (VkDeviceSize)desc->capacity * sizeof(VeinInstanceGpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0) {
            destroy_scene_groundcover(dev->device, scene);
            return -1;
        }
        scene->instance_capacity = desc->capacity;
    }
    if (desc->capacity > scene->work_capacity) {
        if (grow_device_buffer_preserve(
                dev, &scene->work_items,
                (VkDeviceSize)scene->work_item_count * sizeof(VeinCullWorkItem),
                (VkDeviceSize)desc->capacity * sizeof(VeinCullWorkItem),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0) {
            destroy_scene_groundcover(dev->device, scene);
            return -1;
        }
        scene->work_capacity = desc->capacity;
    }
    const uint32_t inst_room = desc->capacity - desc->instance_base;
    const uint32_t work_room = desc->capacity - desc->work_base;
    const uint32_t max_emit = (inst_room < work_room) ? inst_room : work_room;
    const uint32_t max_total_work = desc->work_base + max_emit;
    const uint32_t hw_mesh_cap = vein_compute_mesh_grid_capacity(
        dev->max_mesh_workgroup_count_x,
        dev->max_mesh_workgroup_count_y,
        dev->max_mesh_workgroup_total_count);
    uint32_t needed_max_vis = vein_clamp_max_visible_clusters(
        max_total_work, max_total_work, hw_mesh_cap);
    if (needed_max_vis > scene->max_visible_clusters) {
        VkBufAlloc new_vis = {0};
        if (create_buffer(
                dev, (VkDeviceSize)needed_max_vis * sizeof(VeinVisibleCluster),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &new_vis) != 0) {
            destroy_scene_groundcover(dev->device, scene);
            return -1;
        }
        destroy_buffer(dev->device, &scene->visible_out);
        scene->visible_out = new_vis;
        scene->max_visible_clusters = needed_max_vis;
    }

    vein_fill_terrain_meta_uniforms(
        &scene->gc_terrain_meta, desc->origin_x, desc->origin_z, desc->inv_step, desc->terrain_res);
    scene->gc_instance_base = desc->instance_base;
    scene->gc_work_base = desc->work_base;
    scene->gc_capacity = desc->capacity;
    scene->gc_seed = desc->seed;
    scene->gc_enabled = 1u;
    if (dev->taa_state.last_scene == scene) {
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
    }
    return 0;
}

static void destroy_scene_voxels(VkDevice device, VeinGpuScene *scene) {
    if (!scene) {
        return;
    }
    destroy_buffer(device, &scene->voxel_bricks);
    destroy_buffer(device, &scene->voxel_attrs);
    free(scene->voxel_bricks_cpu);
    scene->voxel_bricks_cpu = NULL;
    scene->voxel_brick_count = 0u;
    scene->voxel_attr_count = 0u;
}

int32_t vein_gpu_upload_voxels(
    VeinGpuDevice *dev,
    VeinGpuScene *scene,
    const VeinVoxelBrickHeader *bricks,
    uint32_t brick_count,
    const uint64_t *attrs,
    uint32_t attr_count
) {
    if (!dev || !scene || vein_validate_voxel_upload(bricks, brick_count, attrs, attr_count) != 0) {
        return -1;
    }

    vkDeviceWaitIdle(dev->device);
    destroy_scene_voxels(dev->device, scene);

    if (brick_count == 0u) {
        if (dev->taa_state.last_scene == scene) {
            dev->hiz_history_valid = 0u;
            vein_taa_history_reset(&dev->taa_state);
        }
        return 0;
    }

    VeinVoxelBrickHeader *cpu_copy =
        (VeinVoxelBrickHeader *)malloc((size_t)brick_count * sizeof(VeinVoxelBrickHeader));
    if (!cpu_copy) {
        return -1;
    }
    memcpy(cpu_copy, bricks, (size_t)brick_count * sizeof(VeinVoxelBrickHeader));

    const VkUploadJob jobs[2] = {
        { bricks, (VkDeviceSize)brick_count * sizeof(VeinVoxelBrickHeader), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scene->voxel_bricks },
        { attrs,  (VkDeviceSize)attr_count * sizeof(uint64_t),              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scene->voxel_attrs },
    };
    if (upload_device_buffers_batched(dev, jobs, 2u) != 0) {
        free(cpu_copy);
        destroy_scene_voxels(dev->device, scene);
        return -1;
    }

    scene->voxel_bricks_cpu = cpu_copy;
    scene->voxel_brick_count = brick_count;
    scene->voxel_attr_count = attr_count;
    if (dev->taa_state.last_scene == scene) {
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
    }
    return 0;
}

void vein_gpu_destroy_scene(VeinGpuDevice *dev, VeinGpuScene *scene) {
    if (!dev || !scene) {
        return;
    }
    vkDeviceWaitIdle(dev->device);
    if (dev->taa_state.last_scene == scene) {
        dev->hiz_history_valid = 0u;
        vein_taa_history_reset(&dev->taa_state);
    }
    destroy_scene_groundcover(dev->device, scene);
    destroy_scene_voxels(dev->device, scene);
    destroy_buffer(dev->device, &scene->instances);
    destroy_buffer(dev->device, &scene->clusters);
    destroy_buffer(dev->device, &scene->work_items);
    destroy_buffer(dev->device, &scene->vertices);
    destroy_buffer(dev->device, &scene->triangles);
    destroy_buffer(dev->device, &scene->visible_out);
    destroy_buffer(dev->device, &scene->mesh_dispatch_args);
    destroy_buffer(dev->device, &scene->indexed_fallback_args);
    destroy_buffer(dev->device, &scene->raw_counter);
    free(scene);
}

static void update_frame_descriptors(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    uint32_t vgi_active,
    uint32_t froxel_active,
    uint32_t bloom_active
) {
    const uint32_t scatter_active = (scene->gc_enabled != 0u && dev->pipe_scatter != VK_NULL_HANDLE) ? 1u : 0u;

    // 0. Optional scatter_groundcover descriptor set (bindings 0..7)
    if (scatter_active != 0u) {
        VkDescriptorBufferInfo sc_bufs[7] = {
            { dev->ubo_scatter.buffer, 0, sizeof(VeinScatterUniforms) },
            { scene->gc_species.buffer, 0, VK_WHOLE_SIZE },
            { scene->instances.buffer, 0, VK_WHOLE_SIZE },
            { scene->work_items.buffer, 0, VK_WHOLE_SIZE },
            { scene->gc_dispatch_args.buffer, 0, VK_WHOLE_SIZE },
            { scene->gc_counters.buffer, 0, VK_WHOLE_SIZE },
            { dev->ubo_terrain_meta.buffer, 0, sizeof(VeinTerrainMetaUniforms) },
        };
        VkDescriptorImageInfo sc_terrain_img = {
            .imageView = scene->gc_terrain_field.view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        VkWriteDescriptorSet sc_w[8] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &sc_bufs[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sc_terrain_img },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sc_bufs[1] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sc_bufs[2] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sc_bufs[3] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sc_bufs[4] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sc_bufs[5] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_scatter, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &sc_bufs[6] },
        };
        vkUpdateDescriptorSets(dev->device, 8, sc_w, 0, NULL);
    }

    // 1. Cull pass descriptor set (bindings 0..9)
    VkDescriptorBufferInfo cull_bufs[9] = {
        { dev->ubo_cull.buffer, 0, sizeof(VeinCullUniforms) },
        { scene->instances.buffer, 0, VK_WHOLE_SIZE },
        { scene->clusters.buffer, 0, VK_WHOLE_SIZE },
        { scene->work_items.buffer, 0, VK_WHOLE_SIZE },
        { scene->visible_out.buffer, 0, VK_WHOLE_SIZE },
        { scene->mesh_dispatch_args.buffer, 0, VK_WHOLE_SIZE },
        { scene->indexed_fallback_args.buffer, 0, VK_WHOLE_SIZE },
        { scene->raw_counter.buffer, 0, VK_WHOLE_SIZE },
        { scatter_active ? scene->gc_counters.buffer : dev->dummy_scatter_counter.buffer, 0, VK_WHOLE_SIZE },
    };
    VkDescriptorImageInfo hiz_full_img = {
        .imageView = dev->rt_hiz.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet cull_w[10] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &cull_bufs[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[3] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &hiz_full_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[4] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[5] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[6] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[7] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_cull, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &cull_bufs[8] },
    };
    vkUpdateDescriptorSets(dev->device, 10, cull_w, 0, NULL);

    // 2. Visibility / shadow mesh pass descriptor set (bindings 0..6)
    VkDescriptorBufferInfo vis_bufs[7] = {
        { dev->ubo_view.buffer, 0, sizeof(VeinViewUniforms) },
        { scene->instances.buffer, 0, VK_WHOLE_SIZE },
        { scene->clusters.buffer, 0, VK_WHOLE_SIZE },
        { scene->visible_out.buffer, 0, VK_WHOLE_SIZE },
        { scene->vertices.buffer, 0, VK_WHOLE_SIZE },
        { scene->triangles.buffer, 0, VK_WHOLE_SIZE },
        { scene->raw_counter.buffer, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet vis_w[7] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &vis_bufs[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[3] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[4] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[5] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_vis, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vis_bufs[6] },
    };
    vkUpdateDescriptorSets(dev->device, 7, vis_w, 0, NULL);

    // 3. Hi-Z reduction mip descriptor sets
    for (uint32_t m = 0; m < dev->hiz_mip_count; ++m) {
        VkDescriptorBufferInfo u_info = {
            .buffer = dev->ubo_hiz.buffer,
            .offset = (VkDeviceSize)m * dev->ubo_hiz_stride,
            .range = sizeof(VeinHiZUniforms),
        };
        VkDescriptorImageInfo src_info = {
            .imageView = (m == 0u) ? dev->rt_depth.view : dev->rt_hiz_mips[m - 1u],
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        VkDescriptorImageInfo dst_info = {
            .imageView = dev->rt_hiz_mips[m],
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        VkWriteDescriptorSet hiz_w[3] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_hiz[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_info },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_hiz[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &src_info },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_hiz[m], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &dst_info },
        };
        vkUpdateDescriptorSets(dev->device, 3, hiz_w, 0, NULL);
    }

    // 4. Shade visibility pass descriptor set (bindings 0..19)
    VkDescriptorBufferInfo shade_bufs[8] = {
        { dev->ubo_shade.buffer, 0, sizeof(VeinShadeUniforms) },
        { scene->instances.buffer, 0, VK_WHOLE_SIZE },
        { scene->clusters.buffer, 0, VK_WHOLE_SIZE },
        { scene->visible_out.buffer, 0, VK_WHOLE_SIZE },
        { scene->vertices.buffer, 0, VK_WHOLE_SIZE },
        { scene->triangles.buffer, 0, VK_WHOLE_SIZE },
        { dev->ubo_taa.buffer, 0, sizeof(VeinTaaUniforms) },
        { dev->ubo_m9.buffer, 0, sizeof(VeinM9Uniforms) },
    };
    VkDescriptorImageInfo vis_img = { .imageView = dev->rt_vis.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo depth_img = { .imageView = dev->rt_depth.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo out_img = { .imageView = dev->rt_out_hdr.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo shadow_img = { .imageView = dev->shadow_map.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo shadow_cmp = { .sampler = dev->shadow_cmp_sampler };
    VkDescriptorImageInfo albedo_img = { .imageView = dev->pbr_albedo_ao.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo normal_img = { .imageView = dev->pbr_normal_rh.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo mat_sampler = { .sampler = dev->material_sampler };
    VkDescriptorImageInfo motion_rw_img = { .imageView = dev->rt_motion.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo vgi_sampled_img = { .imageView = vgi_active ? dev->vgi_clipmap_smooth.view : dev->fallback_3d_zero.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo fog_sampled_img = { .imageView = froxel_active ? dev->froxel_integrated.view : dev->fallback_3d_zero.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo clamp_sampler = { .sampler = dev->linear_clamp_sampler };
    VkWriteDescriptorSet shade_w[20] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vis_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &depth_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &shade_bufs[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &shade_bufs[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &shade_bufs[3] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &shade_bufs[4] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &shade_bufs[5] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &out_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding =  9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &shadow_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &shadow_cmp },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &albedo_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &normal_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 13, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &mat_sampler },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 14, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &motion_rw_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 15, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[6] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 16, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vgi_sampled_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 17, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fog_sampled_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 18, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &clamp_sampler },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_shade, .dstBinding = 19, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[7] },
    };
    vkUpdateDescriptorSets(dev->device, 20, shade_w, 0, NULL);

    // 5. TAA resolve pass descriptor set (bindings 0..9)
    const uint32_t read_hist_idx = dev->taa_state.history_idx & 1u;
    const uint32_t write_hist_idx = read_hist_idx ^ 1u;
    VkDescriptorImageInfo taa_cur_img = { .imageView = dev->rt_out_hdr.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo taa_hist_img = { .imageView = dev->rt_history_hdr[read_hist_idx].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo taa_motion_img = { .imageView = dev->rt_motion.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo taa_clamp_samp = { .sampler = dev->linear_clamp_sampler };
    VkDescriptorImageInfo taa_next_hist_img = { .imageView = dev->rt_history_hdr[write_hist_idx].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo taa_disp_img = { .imageView = dev->rt_display.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo taa_prev_depth_img = { .imageView = dev->rt_prev_depth.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo taa_bloom_img = { .imageView = bloom_active ? dev->bloom_up[0].view : dev->fallback_bloom_zero.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet taa_w[10] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[6] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &taa_cur_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &taa_hist_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &depth_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &taa_motion_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &taa_clamp_samp },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &taa_next_hist_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &taa_disp_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &taa_prev_depth_img },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_taa, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &taa_bloom_img },
    };
    vkUpdateDescriptorSets(dev->device, 10, taa_w, 0, NULL);

    // 6. Optional M9 Voxel GI descriptor sets
    if (vgi_active != 0u) {
        VkDescriptorBufferInfo vgi_bricks_buf = {
            (scene->voxel_brick_count > 0u && scene->voxel_bricks.buffer != VK_NULL_HANDLE)
                ? scene->voxel_bricks.buffer
                : dev->vgi_dummy_bricks.buffer,
            0, VK_WHOLE_SIZE
        };
        VkDescriptorBufferInfo vgi_attrs_buf = {
            (scene->voxel_brick_count > 0u && scene->voxel_attrs.buffer != VK_NULL_HANDLE)
                ? scene->voxel_attrs.buffer
                : dev->vgi_dummy_attrs.buffer,
            0, VK_WHOLE_SIZE
        };
        VkDescriptorBufferInfo vgi_lookup_buf = { dev->vgi_cell_lookup.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorImageInfo vgi_raw_rw = { .imageView = dev->vgi_clipmap_raw.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo vgi_raw_ro = { .imageView = dev->vgi_clipmap_raw.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo vgi_smooth_rw = { .imageView = dev->vgi_clipmap_smooth.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet vgi_inj_w[8] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[7] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vgi_bricks_buf },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vgi_attrs_buf },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vgi_lookup_buf },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &vgi_raw_rw },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding =  9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &shadow_img },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_inject, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &shadow_cmp },
        };
        vkUpdateDescriptorSets(dev->device, 8, vgi_inj_w, 0, NULL);

        VkWriteDescriptorSet vgi_sm_w[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_smooth, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &vgi_smooth_rw },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_voxel_gi_smooth, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &vgi_raw_ro },
        };
        vkUpdateDescriptorSets(dev->device, 2, vgi_sm_w, 0, NULL);
    }

    // 7. Optional M9 Froxel Volumetric Fog descriptor sets
    if (froxel_active != 0u) {
        VkDescriptorImageInfo frox_prev_ro = { .imageView = dev->froxel_scatter[read_hist_idx].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo frox_out_rw = { .imageView = dev->froxel_scatter[write_hist_idx].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo frox_src_ro = { .imageView = dev->froxel_scatter[write_hist_idx].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo frox_int_rw = { .imageView = dev->froxel_integrated.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet frox_sc_w[8] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[7] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[6] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &frox_prev_ro },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &frox_out_rw },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &clamp_sampler },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding =  9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &shadow_img },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_scatter, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &shadow_cmp },
        };
        vkUpdateDescriptorSets(dev->device, 8, frox_sc_w, 0, NULL);

        VkWriteDescriptorSet frox_acc_w[4] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_accum, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[7] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_accum, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shade_bufs[6] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_accum, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &frox_src_ro },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_froxel_accum, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &frox_int_rw },
        };
        vkUpdateDescriptorSets(dev->device, 4, frox_acc_w, 0, NULL);
    }

    // 8. Optional M9 4-mip Karis Bloom descriptor sets
    if (bloom_active != 0u) {
        for (uint32_t m = 0u; m < VEIN_BLOOM_MIP_COUNT; ++m) {
            VkDescriptorBufferInfo bu = {
                .buffer = dev->ubo_bloom.buffer,
                .offset = (VkDeviceSize)m * dev->ubo_bloom_stride,
                .range = sizeof(VeinBloomUniforms),
            };
            VkDescriptorImageInfo src_ro = {
                .imageView = (m == 0u) ? dev->rt_out_hdr.view : dev->bloom_down[m - 1u].view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            VkDescriptorImageInfo dst_rw = {
                .imageView = dev->bloom_down[m].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            VkWriteDescriptorSet bd_w[4] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_down[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bu },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_down[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &src_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_down[m], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &clamp_sampler },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_down[m], .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &dst_rw },
            };
            vkUpdateDescriptorSets(dev->device, 4, bd_w, 0, NULL);
        }
        for (uint32_t m = 0u; m < VEIN_BLOOM_MIP_COUNT - 1u; ++m) {
            const uint32_t ubo_slot = VEIN_BLOOM_MIP_COUNT + (VEIN_BLOOM_MIP_COUNT - 2u - m);
            VkDescriptorBufferInfo bu = {
                .buffer = dev->ubo_bloom.buffer,
                .offset = (VkDeviceSize)ubo_slot * dev->ubo_bloom_stride,
                .range = sizeof(VeinBloomUniforms),
            };
            VkDescriptorImageInfo src_ro = {
                .imageView = (m == VEIN_BLOOM_MIP_COUNT - 2u) ? dev->bloom_down[VEIN_BLOOM_MIP_COUNT - 1u].view : dev->bloom_up[m + 1u].view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            VkDescriptorImageInfo finer_ro = {
                .imageView = dev->bloom_down[m].view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            VkDescriptorImageInfo dst_rw = {
                .imageView = dev->bloom_up[m].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            VkWriteDescriptorSet bu_w[5] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_up[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bu },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_up[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &src_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_up[m], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &finer_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_up[m], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &clamp_sampler },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dev->ds_bloom_up[m], .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &dst_rw },
            };
            vkUpdateDescriptorSets(dev->device, 5, bu_w, 0, NULL);
        }
    }
}

int32_t vein_gpu_render_headless(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinCamera *camera,
    uint32_t width,
    uint32_t height,
    uint32_t debug_view,
    uint8_t *out_rgba8,
    VeinFrameTimings *out_timings
) {
    if (!dev || !scene || !camera || width == 0u || height == 0u || !dev->pipelines_ready) {
        return -1;
    }
    if (ensure_render_targets(dev, width, height) != 0) {
        return -1;
    }

    const uint32_t force_reset = vein_taa_should_reset(&dev->taa_state, camera, scene, debug_view);
    const uint32_t build_hiz = (camera->enable_hiz != 0u && debug_view == 0u) ? 1u : 0u;
    const uint32_t cull_use_hiz =
        (build_hiz != 0u && dev->hiz_history_valid != 0u && force_reset == 0u &&
         vein_hiz_camera_matches(dev->hiz_prev_view, dev->hiz_prev_proj, camera->view, camera->proj_params) != 0u)
            ? 1u
            : 0u;
    const uint32_t enable_csm = (dev->pipe_shadow != VK_NULL_HANDLE) ? 1u : 0u;
    const uint32_t enable_taa = (dev->pipe_taa != VK_NULL_HANDLE) ? 1u : 0u;
    const uint32_t enable_scatter = (scene->gc_enabled != 0u && dev->pipe_scatter != VK_NULL_HANDLE) ? 1u : 0u;
    const uint32_t enable_vgi = (dev->pipe_voxel_gi_inject != VK_NULL_HANDLE &&
                                 dev->pipe_voxel_gi_smooth != VK_NULL_HANDLE &&
                                 dev->vgi_ready != 0u &&
                                 scene->voxel_brick_count > 0u &&
                                 debug_view == 0u) ? 1u : 0u;
    const uint32_t enable_froxel = (dev->pipe_froxel_scatter != VK_NULL_HANDLE &&
                                    dev->pipe_froxel_accum != VK_NULL_HANDLE &&
                                    dev->froxel_ready != 0u &&
                                    debug_view == 0u) ? 1u : 0u;
    const uint32_t enable_bloom = (enable_taa != 0u &&
                                   debug_view == 0u &&
                                   dev->pipe_bloom_down != VK_NULL_HANDLE &&
                                   dev->pipe_bloom_up != VK_NULL_HANDLE) ? 1u : 0u;

    if (enable_bloom != 0u && ensure_bloom_targets(dev, width, height) != 0) {
        return -1;
    }

    update_frame_descriptors(dev, scene, enable_vgi, enable_froxel, enable_bloom);

    const uint32_t hist_reset = force_reset;

    // Automatic 8-frame Halton(2, 3) sub-pixel jitter when TAA is active and caller didn't pre-jitter.
    float cur_jitter[2] = { 0.0f, 0.0f };
    vein_extract_taa_jitter_col_major(camera->view, camera->view_proj, width, height, &cur_jitter[0], &cur_jitter[1]);
    float active_vp[16];
    memcpy(active_vp, camera->view_proj, sizeof(active_vp));
    if (enable_taa != 0u && debug_view == 0u &&
        fabsf(cur_jitter[0]) < 1e-7f && fabsf(cur_jitter[1]) < 1e-7f) {
        const uint32_t jitter_frame_idx = hist_reset ? 0u : dev->taa_state.frame_index;
        vein_halton_jitter_8(jitter_frame_idx, width, height, &cur_jitter[0], &cur_jitter[1]);
        vein_apply_taa_jitter_to_vp_col_major(camera->view_proj, cur_jitter[0], cur_jitter[1], active_vp);
    }

    VeinCsmCascades csm;
    vein_compute_csm_cascades(camera, dev->shadow_map_size, enable_csm, &csm);

    const uint32_t csm_work_limit = enable_scatter ? scene->gc_work_base : scene->work_item_count;
    const uint32_t csm_work_count = (scene->shadow_work_count < csm_work_limit)
        ? scene->shadow_work_count
        : csm_work_limit;
    const uint32_t main_work_count = enable_scatter
        ? (VEIN_CULL_DYNAMIC_WORK_FLAG | scene->gc_work_base)
        : scene->work_item_count;

    VeinCullUniforms cull_u;
    vein_fill_cull_uniforms(
        &cull_u, camera, main_work_count, scene->max_visible_clusters,
        dev->hiz_width, dev->hiz_height, dev->hiz_mip_count, cull_use_hiz, 0u);
    cull_u.disable_normal_cone = 0u;

    VeinViewUniforms view_u;
    // Indirect 2D mesh dispatch executes gMeshDispatchArgs[0].x * y threadgroups;
    // mesh shaders guard trailing partial-row lanes against min(gRawCounter[0], max_visible_clusters).
    vein_fill_view_uniforms(&view_u, camera, scene->max_visible_clusters);
    memcpy(view_u.view_proj, active_vp, sizeof(view_u.view_proj));

    VeinShadeUniforms shade_u;
    vein_fill_shade_uniforms(&shade_u, camera, width, height, debug_view);
    memcpy(shade_u.view_proj, active_vp, sizeof(shade_u.view_proj));
    vein_apply_csm_to_shade_uniforms(&shade_u, &csm);

    VeinTaaUniforms taa_u;
    vein_fill_taa_uniforms(&taa_u, &dev->taa_state, camera, active_vp, cur_jitter, scene, width, height, debug_view);
    taa_u.reset = vein_pack_taa_flags(
        (!enable_taa || (taa_u.reset & VEIN_TAA_RESET_BIT) != 0u) ? 1u : 0u,
        enable_bloom,
        camera->mood);

    const uint32_t m9_reset = hist_reset;
    const uint32_t m9_frame = m9_reset ? 0u : dev->taa_state.frame_index;
    VeinM9Uniforms m9_u;
    vein_fill_m9_uniforms(
        &m9_u, camera, m9_frame,
        enable_vgi,
        enable_froxel,
        m9_reset);

    if (enable_vgi != 0u) {
        void *mapped = NULL;
        const VkDeviceSize lookup_bytes = (VkDeviceSize)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t);
        if (vkMapMemory(dev->device, dev->vgi_lookup_staging.memory, 0, lookup_bytes, 0, &mapped) != VK_SUCCESS) {
            return -1;
        }
        vein_build_voxel_gi_lookup(scene->voxel_bricks_cpu, scene->voxel_brick_count, &m9_u, (uint32_t *)mapped);
        vkUnmapMemory(dev->device, dev->vgi_lookup_staging.memory);
    }

    VeinScatterUniforms scatter_u;
    if (enable_scatter != 0u) {
        vein_fill_scatter_uniforms(
            &scatter_u, camera, scene->gc_instance_base, scene->gc_work_base,
            scene->gc_capacity, scene->gc_seed);
    }

    const VeinDispatchIndirectArgs init_dispatch = { 0u, 1u, 1u };
    const uint32_t zero_counter = 0u;
    const uint32_t zero_scatter_counters[2] = { 0u, 0u };

    vkResetFences(dev->device, 1, &dev->frame_fence);
    vkResetCommandBuffer(dev->cmd_buf, 0);
    VkCommandBuffer cmd = dev->cmd_buf;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        return -1;
    }

    if (dev->ts_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, dev->ts_pool, 0, VEIN_TS_QUERY_COUNT);
    }

    if (!dev->hiz_layout_ready) {
        cmd_image_barrier2(
            cmd, dev->rt_hiz.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, dev->hiz_mip_count,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (!dev->taa_images_initialized) {
        for (uint32_t h = 0u; h < 2u; ++h) {
            cmd_image_barrier2(
                cmd, dev->rt_history_hdr[h].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        cmd_image_barrier2(
            cmd, dev->rt_prev_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (enable_froxel != 0u && !dev->froxel_images_initialized) {
        for (uint32_t f = 0u; f < 2u; ++f) {
            cmd_image_barrier2(
                cmd, dev->froxel_scatter[f].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
    }

    // Pass 0: 3-cascade Reverse-Z CSM depth-only meshlet passes (when shadow_mesh is loaded).
    if (enable_csm != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, dev->ts_pool, 10);
        cmd_image_barrier2_layers(
            cmd, dev->shadow_map.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            0u, 1u, 0u, VEIN_CSM_CASCADE_COUNT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

        for (uint32_t c = 0u; c < VEIN_CSM_CASCADE_COUNT; ++c) {
            VeinCullUniforms csm_cull_u;
            vein_fill_csm_cull_uniforms(&csm_cull_u, &cull_u, &csm, c, csm_work_count);

            VeinViewUniforms csm_view_u = view_u;
            memcpy(csm_view_u.view_proj, csm.light_vp[c], sizeof(csm_view_u.view_proj));

            if (c > 0u) {
                VkMemoryBarrier2 pre_mb = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    .srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                };
                VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &pre_mb };
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            vkCmdUpdateBuffer(cmd, dev->ubo_cull.buffer, 0, sizeof(csm_cull_u), &csm_cull_u);
            vkCmdUpdateBuffer(cmd, dev->ubo_view.buffer, 0, sizeof(csm_view_u), &csm_view_u);
            vkCmdUpdateBuffer(cmd, scene->mesh_dispatch_args.buffer, 0, sizeof(init_dispatch), &init_dispatch);
            vkCmdUpdateBuffer(cmd, scene->raw_counter.buffer, 0, sizeof(zero_counter), &zero_counter);

            {
                VkMemoryBarrier2 mb = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                };
                VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            if (csm_work_count > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_cull);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_cull, 0, 1, &dev->ds_cull, 0, NULL);
                vkCmdDispatch(cmd, vein_div_ceil_u32(csm_work_count, 64u), 1u, 1u);
            }

            {
                VkMemoryBarrier2 mb = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                    .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                };
                VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            VkRenderingAttachmentInfo depth_att = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = dev->shadow_layer_views[c],
                .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = { .depthStencil = { .depth = 0.0f, .stencil = 0u } },
            };
            VkRenderingInfo ri = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { { 0, 0 }, { dev->shadow_map_size, dev->shadow_map_size } },
                .layerCount = 1u,
                .colorAttachmentCount = 0u,
                .pColorAttachments = NULL,
                .pDepthAttachment = &depth_att,
            };
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp = {
                .x = 0.0f,
                .y = (float)dev->shadow_map_size,
                .width = (float)dev->shadow_map_size,
                .height = -(float)dev->shadow_map_size,
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            };
            VkRect2D scissor = { { 0, 0 }, { dev->shadow_map_size, dev->shadow_map_size } };
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev->pipe_shadow);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev->pl_vis, 0, 1, &dev->ds_vis, 0, NULL);
            dev->cmd_draw_mesh_tasks_indirect(cmd, scene->mesh_dispatch_args.buffer, 0, 1u, sizeof(VeinDispatchIndirectArgs));
            vkCmdEndRendering(cmd);
        }
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, dev->ts_pool, 11);

        // Transition all 3 CSM layers for shadeVisibilityMain reads and synchronize UBO/scene reuse.
        VkMemoryBarrier2 post_csm_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            .srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        };
        VkImageMemoryBarrier2 shadow_ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dev->shadow_map.image,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, VEIN_CSM_CASCADE_COUNT },
        };
        VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &post_csm_mb,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &shadow_ib,
        };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Upload main camera uniforms and reset indirect dispatch args & atomic counter.
    vkCmdUpdateBuffer(cmd, dev->ubo_cull.buffer, 0, sizeof(cull_u), &cull_u);
    vkCmdUpdateBuffer(cmd, dev->ubo_view.buffer, 0, sizeof(view_u), &view_u);
    vkCmdUpdateBuffer(cmd, dev->ubo_shade.buffer, 0, sizeof(shade_u), &shade_u);
    vkCmdUpdateBuffer(cmd, dev->ubo_taa.buffer, 0, sizeof(taa_u), &taa_u);
    vkCmdUpdateBuffer(cmd, dev->ubo_m9.buffer, 0, sizeof(m9_u), &m9_u);
    if (enable_vgi != 0u) {
        VkBufferCopy lookup_copy = {
            .srcOffset = 0u,
            .dstOffset = 0u,
            .size = (VkDeviceSize)VEIN_VOXEL_GI_CELLS * sizeof(uint32_t),
        };
        vkCmdCopyBuffer(cmd, dev->vgi_lookup_staging.buffer, dev->vgi_cell_lookup.buffer, 1, &lookup_copy);
    }
    if (enable_bloom != 0u) {
        for (uint32_t m = 0u; m < VEIN_BLOOM_MIP_COUNT; ++m) {
            const uint32_t sw = (m == 0u) ? width : dev->bloom_w[m - 1u];
            const uint32_t sh = (m == 0u) ? height : dev->bloom_h[m - 1u];
            VeinBloomUniforms bu;
            vein_fill_bloom_uniforms(&bu, sw, sh, dev->bloom_w[m], dev->bloom_h[m], (m == 0u) ? 1u : 0u);
            vkCmdUpdateBuffer(cmd, dev->ubo_bloom.buffer, (VkDeviceSize)m * dev->ubo_bloom_stride, sizeof(bu), &bu);
        }
        for (uint32_t m = 0u; m < VEIN_BLOOM_MIP_COUNT - 1u; ++m) {
            const uint32_t ubo_slot = VEIN_BLOOM_MIP_COUNT + (VEIN_BLOOM_MIP_COUNT - 2u - m);
            const uint32_t compute_ev = (m == VEIN_BLOOM_MIP_COUNT - 2u) ? 1u : 0u;
            VeinBloomUniforms bu;
            vein_fill_bloom_uniforms(&bu, dev->bloom_w[m + 1u], dev->bloom_h[m + 1u], dev->bloom_w[m], dev->bloom_h[m], compute_ev);
            vkCmdUpdateBuffer(cmd, dev->ubo_bloom.buffer, (VkDeviceSize)ubo_slot * dev->ubo_bloom_stride, sizeof(bu), &bu);
        }
    }
    if (build_hiz != 0u) {
        uint32_t sw = width;
        uint32_t sh = height;
        for (uint32_t m = 0; m < dev->hiz_mip_count; ++m) {
            uint32_t dw = (m == 0u) ? dev->hiz_width : (sw > 1u ? (sw >> 1u) : 1u);
            uint32_t dh = (m == 0u) ? dev->hiz_height : (sh > 1u ? (sh >> 1u) : 1u);
            VeinHiZUniforms hu = { sw, sh, dw, dh };
            vkCmdUpdateBuffer(cmd, dev->ubo_hiz.buffer, (VkDeviceSize)m * dev->ubo_hiz_stride, sizeof(hu), &hu);
            sw = dw;
            sh = dh;
        }
    }
    vkCmdUpdateBuffer(cmd, scene->mesh_dispatch_args.buffer, 0, sizeof(init_dispatch), &init_dispatch);
    vkCmdUpdateBuffer(cmd, scene->raw_counter.buffer, 0, sizeof(zero_counter), &zero_counter);
    if (enable_scatter != 0u) {
        const VeinDispatchIndirectArgs init_scatter_cull = { (scene->gc_work_base + 63u) / 64u, 1u, 1u };
        vkCmdUpdateBuffer(cmd, dev->ubo_scatter.buffer, 0, sizeof(scatter_u), &scatter_u);
        vkCmdUpdateBuffer(cmd, dev->ubo_terrain_meta.buffer, 0, sizeof(scene->gc_terrain_meta), &scene->gc_terrain_meta);
        vkCmdUpdateBuffer(cmd, scene->gc_dispatch_args.buffer, 0, sizeof(init_scatter_cull), &init_scatter_cull);
        vkCmdUpdateBuffer(cmd, scene->gc_counters.buffer, 0, sizeof(zero_scatter_counters), zero_scatter_counters);
    }

    {
        VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Pass 0.5: GPU-driven micro-groundcover scatter into scene->instances + scene->work_items.
    if (enable_scatter != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 8);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_scatter);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_scatter, 0, 1, &dev->ds_scatter, 0, NULL);
        vkCmdDispatch(cmd, VEIN_SCATTER_THREADGROUPS, 1u, 1u);
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 9);

        VkMemoryBarrier2 sc_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &sc_mb };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Pass 1: cull_clusters (static + GPU-scattered groundcover in one dispatch)
    if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 0);
    if (enable_scatter != 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_cull);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_cull, 0, 1, &dev->ds_cull, 0, NULL);
        vkCmdDispatchIndirect(cmd, scene->gc_dispatch_args.buffer, 0u);
    } else if (scene->work_item_count > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_cull);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_cull, 0, 1, &dev->ds_cull, 0, NULL);
        vkCmdDispatch(cmd, vein_div_ceil_u32(scene->work_item_count, 64u), 1u, 1u);
    }
    if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 1);

    // Barrier: Pass 1 -> Pass 2 (indirect dispatch args + visible clusters + render targets)
    {
        VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                             VK_ACCESS_2_TRANSFER_READ_BIT,
        };
        VkImageMemoryBarrier2 ibs[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = 0,
                .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_vis.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = 0,
                .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_depth.image,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
            },
        };
        VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
            .imageMemoryBarrierCount = 2,
            .pImageMemoryBarriers = ibs,
        };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Pass 2: vis_meshlet (Reverse-Z D32_SFLOAT clear 0.0 + R32_UINT visibility buffer)
    if (dev->ts_pool) {
        VkPipelineStageFlags2 vis_start_stage = dev->caps.supports_mesh_shaders
            ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT
            : VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        vkCmdWriteTimestamp2(cmd, vis_start_stage, dev->ts_pool, 2);
    }
    {
        VkRenderingAttachmentInfo color_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = dev->rt_vis.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .color = { .uint32 = { 0u, 0u, 0u, 0u } } },
        };
        VkRenderingAttachmentInfo depth_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = dev->rt_depth.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = { .depth = 0.0f, .stencil = 0u } },
        };
        VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { width, height } },
            .layerCount = 1u,
            .colorAttachmentCount = 1u,
            .pColorAttachments = &color_att,
            .pDepthAttachment = &depth_att,
        };
        vkCmdBeginRendering(cmd, &ri);
        // Negative viewport height aligns Vulkan NDC +Y up with Metal and cull_clusters Hi-Z UV convention.
        VkViewport vp = {
            .x = 0.0f,
            .y = (float)height,
            .width = (float)width,
            .height = -(float)height,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        VkRect2D scissor = { { 0, 0 }, { width, height } };
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev->pipe_vis);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev->pl_vis, 0, 1, &dev->ds_vis, 0, NULL);
        dev->cmd_draw_mesh_tasks_indirect(cmd, scene->mesh_dispatch_args.buffer, 0, 1u, sizeof(VeinDispatchIndirectArgs));
        vkCmdEndRendering(cmd);
    }
    if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, dev->ts_pool, 3);

    // Barrier: Pass 2 -> Pass 3 (when enabled) & Pass 4
    {
        VkImageMemoryBarrier2 ibs[3] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_depth.image,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_vis.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_hiz.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, dev->hiz_mip_count, 0, 1 },
            },
        };
        VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = build_hiz != 0u ? 3u : 2u,
            .pImageMemoryBarriers = ibs,
        };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Pass 3: hiz_reduce_min mip pyramid (skipped when Hi-Z is disabled)
    if (build_hiz != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 4);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_hiz);
        uint32_t dw = dev->hiz_width;
        uint32_t dh = dev->hiz_height;
        for (uint32_t m = 0; m < dev->hiz_mip_count; ++m) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_hiz, 0, 1, &dev->ds_hiz[m], 0, NULL);
            vkCmdDispatch(cmd, vein_div_ceil_u32(dw, 8u), vein_div_ceil_u32(dh, 8u), 1u);
            cmd_image_barrier2(
                cmd, dev->rt_hiz.image, VK_IMAGE_ASPECT_COLOR_BIT, m, 1u,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dw = dw > 1u ? (dw >> 1u) : 1u;
            dh = dh > 1u ? (dh >> 1u) : 1u;
        }
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 5);
    }

    // Pass 3.5a: Optional M9 2-cascade Voxel GI clipmap injection + 6-neighbor bounce diffusion
    if (enable_vgi != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 12);
        cmd_image_barrier2(
            cmd, dev->vgi_clipmap_raw.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_voxel_gi_inject);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_voxel_gi_inject, 0, 1, &dev->ds_voxel_gi_inject, 0, NULL);
        vkCmdDispatch(
            cmd,
            vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
            vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
            vein_div_ceil_u32(VEIN_VOXEL_GI_DEPTH, 4u));

        cmd_image_barrier2(
            cmd, dev->vgi_clipmap_raw.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        cmd_image_barrier2(
            cmd, dev->vgi_clipmap_smooth.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_voxel_gi_smooth);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_voxel_gi_smooth, 0, 1, &dev->ds_voxel_gi_smooth, 0, NULL);
        vkCmdDispatch(
            cmd,
            vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
            vein_div_ceil_u32(VEIN_VOXEL_GI_DIM_XZ, 4u),
            vein_div_ceil_u32(VEIN_VOXEL_GI_DEPTH, 4u));
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 13);

        cmd_image_barrier2(
            cmd, dev->vgi_clipmap_smooth.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // Pass 3.5b: Optional M9 160x90x64 Froxel volumetric scattering + Beer-Lambert front-to-back integration
    if (enable_froxel != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 14);
        const uint32_t write_froxel_idx = (dev->taa_state.history_idx & 1u) ^ 1u;
        cmd_image_barrier2(
            cmd, dev->froxel_scatter[write_froxel_idx].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_froxel_scatter);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_froxel_scatter, 0, 1, &dev->ds_froxel_scatter, 0, NULL);
        vkCmdDispatch(
            cmd,
            vein_div_ceil_u32(VEIN_FROXEL_WIDTH, 4u),
            vein_div_ceil_u32(VEIN_FROXEL_HEIGHT, 4u),
            vein_div_ceil_u32(VEIN_FROXEL_DEPTH, 4u));

        cmd_image_barrier2(
            cmd, dev->froxel_scatter[write_froxel_idx].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        cmd_image_barrier2(
            cmd, dev->froxel_integrated.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_froxel_accum);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_froxel_accum, 0, 1, &dev->ds_froxel_accum, 0, NULL);
        vkCmdDispatch(
            cmd,
            vein_div_ceil_u32(VEIN_FROXEL_WIDTH, 8u),
            vein_div_ceil_u32(VEIN_FROXEL_HEIGHT, 8u),
            1u);
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 15);

        cmd_image_barrier2(
            cmd, dev->froxel_integrated.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // Pass 4: shade_visibility -> linear RGBA16F HDR + RG16F motion vectors
    cmd_image_barrier2(
        cmd, dev->rt_out_hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    cmd_image_barrier2(
        cmd, dev->rt_motion.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 6);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_shade);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_shade, 0, 1, &dev->ds_shade, 0, NULL);
    vkCmdDispatch(cmd, vein_div_ceil_u32(width, 8u), vein_div_ceil_u32(height, 8u), 1u);
    if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 7);

    // Pass 4.5: Optional M9 4-mip Karis Bloom downsample + 9-tap tent upsample pyramid
    if (enable_bloom != 0u) {
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 16);
        cmd_image_barrier2(
            cmd, dev->rt_out_hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_bloom_down);
        for (uint32_t m = 0u; m < VEIN_BLOOM_MIP_COUNT; ++m) {
            cmd_image_barrier2(
                cmd, dev->bloom_down[m].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_bloom_down, 0, 1, &dev->ds_bloom_down[m], 0, NULL);
            vkCmdDispatch(cmd, vein_div_ceil_u32(dev->bloom_w[m], 8u), vein_div_ceil_u32(dev->bloom_h[m], 8u), 1u);
            cmd_image_barrier2(
                cmd, dev->bloom_down[m].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_bloom_up);
        for (int32_t m = (int32_t)VEIN_BLOOM_MIP_COUNT - 2; m >= 0; --m) {
            cmd_image_barrier2(
                cmd, dev->bloom_up[m].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_bloom_up, 0, 1, &dev->ds_bloom_up[m], 0, NULL);
            vkCmdDispatch(cmd, vein_div_ceil_u32(dev->bloom_w[m], 8u), vein_div_ceil_u32(dev->bloom_h[m], 8u), 1u);
            cmd_image_barrier2(
                cmd, dev->bloom_up[m].image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 17);
    }

    // Pass 5: taa_resolve -> RGBA8 display + ping-ponged linear HDR history + prev depth copy.
    if (enable_taa != 0u) {
        const uint32_t write_hist_idx = (dev->taa_state.history_idx & 1u) ^ 1u;
        VkImageMemoryBarrier2 pre_taa[4];
        uint32_t pre_taa_count = 0u;
        if (enable_bloom == 0u) {
            pre_taa[pre_taa_count++] = (VkImageMemoryBarrier2){
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_out_hdr.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
        }
        pre_taa[pre_taa_count++] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dev->rt_motion.image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        pre_taa[pre_taa_count++] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dev->rt_history_hdr[write_hist_idx].image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        pre_taa[pre_taa_count++] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dev->rt_display.image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        VkDependencyInfo pre_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = pre_taa_count,
            .pImageMemoryBarriers = pre_taa,
        };
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 18);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pipe_taa);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev->pl_taa, 0, 1, &dev->ds_taa, 0, NULL);
        vkCmdDispatch(cmd, vein_div_ceil_u32(width, 8u), vein_div_ceil_u32(height, 8u), 1u);
        if (dev->ts_pool) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, dev->ts_pool, 19);

        VkImageMemoryBarrier2 post_taa[4] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_display.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_history_hdr[write_hist_idx].image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_depth.image,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dev->rt_prev_depth.image,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
            },
        };
        VkDependencyInfo post_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 4,
            .pImageMemoryBarriers = post_taa,
        };
        vkCmdPipelineBarrier2(cmd, &post_dep);

        VkImageCopy depth_copy = {
            .srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u },
            .dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u },
            .extent = { width, height, 1u },
        };
        vkCmdCopyImage(
            cmd,
            dev->rt_depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dev->rt_prev_depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &depth_copy);
        cmd_image_barrier2(
            cmd, dev->rt_prev_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        if (out_rgba8) {
            VkBufferImageCopy img_copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageOffset = { 0, 0, 0 },
                .imageExtent = { width, height, 1u },
            };
            vkCmdCopyImageToBuffer(cmd, dev->rt_display.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev->readback_rgba.buffer, 1, &img_copy);
        }
    } else {
        // Legacy fallback without taa_resolve: copy RGBA16F HDR and convert to AgX sRGB8 on CPU.
        cmd_image_barrier2(
            cmd, dev->rt_out_hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            enable_bloom != 0u ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            enable_bloom != 0u ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

        if (out_rgba8) {
            VkBufferImageCopy img_copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageOffset = { 0, 0, 0 },
                .imageExtent = { width, height, 1u },
            };
            vkCmdCopyImageToBuffer(cmd, dev->rt_out_hdr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev->readback_rgba.buffer, 1, &img_copy);
        }
    }
    {
        VkMemoryBarrier2 stats_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &stats_mb };
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferCopy stats_copy = { .srcOffset = 0, .dstOffset = 0, .size = sizeof(uint32_t) };
        vkCmdCopyBuffer(cmd, scene->raw_counter.buffer, dev->readback_stats.buffer, 1, &stats_copy);
    }
    {
        VkMemoryBarrier2 host_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &host_mb };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        return -1;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    if (vkQueueSubmit(dev->graphics_queue, 1, &si, dev->frame_fence) != VK_SUCCESS ||
        vkWaitForFences(dev->device, 1, &dev->frame_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return -1;
    }

    dev->hiz_layout_ready = 1u;
    if (build_hiz != 0u) {
        memcpy(dev->hiz_prev_view, camera->view, sizeof(dev->hiz_prev_view));
        memcpy(dev->hiz_prev_proj, camera->proj_params, sizeof(dev->hiz_prev_proj));
        dev->hiz_history_valid = 1u;
    } else {
        dev->hiz_history_valid = 0u;
    }
    dev->taa_images_initialized = 1u;
    if (enable_froxel != 0u) {
        dev->froxel_images_initialized = 1u;
    }
    vein_taa_history_commit(
        &dev->taa_state, active_vp, camera, scene, cur_jitter, debug_view,
        (enable_taa != 0u || enable_froxel != 0u || build_hiz != 0u) ? 1u : 0u);

    if (out_rgba8) {
        const uint32_t pixel_count = width * height;
        if (enable_taa != 0u) {
            VkDeviceSize rgba_bytes = (VkDeviceSize)pixel_count * 4u;
            void *mapped = NULL;
            if (vkMapMemory(dev->device, dev->readback_rgba.memory, 0, rgba_bytes, 0, &mapped) != VK_SUCCESS) {
                return -1;
            }
            memcpy(out_rgba8, mapped, (size_t)rgba_bytes);
            vkUnmapMemory(dev->device, dev->readback_rgba.memory);
        } else {
            VkDeviceSize hdr_bytes = (VkDeviceSize)pixel_count * 8u;
            void *mapped = NULL;
            if (vkMapMemory(dev->device, dev->readback_rgba.memory, 0, hdr_bytes, 0, &mapped) != VK_SUCCESS) {
                return -1;
            }
            vein_convert_hdr16f_to_agx_rgba8_mood(
                (const uint16_t *)mapped, out_rgba8, width, height, vein_sanitize_mood(camera->mood));
            vkUnmapMemory(dev->device, dev->readback_rgba.memory);
        }
    }

    if (out_timings) {
        memset(out_timings, 0, sizeof(*out_timings));
        void *stats_mapped = NULL;
        if (vkMapMemory(dev->device, dev->readback_stats.memory, 0, sizeof(uint32_t), 0, &stats_mapped) == VK_SUCCESS) {
            const uint32_t raw_vis = *(const uint32_t *)stats_mapped;
            out_timings->visible_clusters =
                (raw_vis < scene->max_visible_clusters) ? raw_vis : scene->max_visible_clusters;
            vkUnmapMemory(dev->device, dev->readback_stats.memory);
        }
        if (dev->ts_pool != VK_NULL_HANDLE) {
            double ns_per_tick = (double)dev->timestamp_period_ns;
            uint64_t ts_mask = (dev->timestamp_valid_bits >= 64u)
                ? UINT64_MAX
                : ((1ULL << dev->timestamp_valid_bits) - 1ULL);

            const uint32_t pass_active[10] = {
                1u,             // 0: cull (0/1)
                1u,             // 1: vis (2/3)
                build_hiz,      // 2: hiz (4/5)
                1u,             // 3: shade (6/7)
                enable_scatter, // 4: scatter (8/9)
                enable_csm,     // 5: csm (10/11)
                enable_vgi,     // 6: vgi (12/13)
                enable_froxel,  // 7: froxel (14/15)
                enable_bloom,   // 8: bloom (16/17)
                enable_taa,     // 9: taa (18/19)
            };
            uint64_t pass_ns[10] = {0};
            uint64_t pass_t0[10] = {0};
            uint64_t pass_t1[10] = {0};
            uint32_t pass_ok[10] = {0};
            uint64_t sum_ns = 0u;

            for (uint32_t p = 0u; p < 10u; ++p) {
                if (pass_active[p] == 0u) {
                    continue;
                }
                uint64_t pair[2] = {0};
                if (vkGetQueryPoolResults(
                        dev->device, dev->ts_pool, p * 2u, 2u,
                        sizeof(pair), pair, sizeof(uint64_t),
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    pass_t0[p] = pair[0];
                    pass_t1[p] = pair[1];
                    pass_ok[p] = 1u;
                    pass_ns[p] = (uint64_t)((double)((pair[1] - pair[0]) & ts_mask) * ns_per_tick);
                    sum_ns += pass_ns[p];
                }
            }

            out_timings->cull_gpu_ns    = pass_ns[0];
            out_timings->vis_gpu_ns     = pass_ns[1];
            out_timings->hiz_gpu_ns     = pass_ns[2];
            out_timings->shade_gpu_ns   = pass_ns[3];
            out_timings->scatter_gpu_ns = pass_ns[4];
            out_timings->csm_gpu_ns     = pass_ns[5];
            out_timings->vgi_gpu_ns     = pass_ns[6];
            out_timings->froxel_gpu_ns  = pass_ns[7];
            out_timings->bloom_gpu_ns   = pass_ns[8];
            out_timings->taa_gpu_ns     = pass_ns[9];

            // Chronological execution order: csm(5) -> scatter(4) -> cull(0) -> ... -> shade(3) -> bloom(8) -> taa(9).
            static const uint32_t exec_order[10] = { 5u, 4u, 0u, 1u, 2u, 6u, 7u, 3u, 8u, 9u };
            uint32_t has_first = 0u;
            uint64_t first_ts = 0u;
            uint64_t last_ts = 0u;
            for (uint32_t i = 0u; i < 10u; ++i) {
                const uint32_t p = exec_order[i];
                if (pass_ok[p] != 0u) {
                    if (!has_first) {
                        first_ts = pass_t0[p];
                        has_first = 1u;
                    }
                    last_ts = pass_t1[p];
                }
            }
            if (has_first) {
                uint64_t span_ns = (uint64_t)((double)((last_ts - first_ts) & ts_mask) * ns_per_tick);
                out_timings->total_gpu_ns = (span_ns > 0u) ? span_ns : sum_ns;
            } else {
                out_timings->total_gpu_ns = sum_ns;
            }
        }
    }

    return 0;
}

int32_t vein_gpu_run_interactive_viewer(
    VeinGpuDevice *dev,
    const VeinGpuScene *scene,
    const VeinViewerConfig *cfg
) {
    if (!dev || !scene || !cfg) {
        return -1;
    }
    VeinViewerConfig resolved;
    if (vein_validate_viewer_config(cfg, &resolved) != 0) {
        return -1;
    }
    // Interactive live viewport is unsupported on headless Linux Vulkan hosts (zero X11/Wayland deps).
    return -3;
}
