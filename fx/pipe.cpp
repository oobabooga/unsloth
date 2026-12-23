// SPDX-License-Identifier: AGPL-3.0-only
// pipe FILE.spv SUBGROUP SPEC... : gives one compute shader to the real driver and says how long the compile took
#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
#define CK(x) do { VkResult r_ = (x); if (r_ < 0) { printf("FAIL %s = %d\n", #x, r_); return 2; } } while (0)
int main(int argc, char ** argv) {
    std::ifstream f(argv[1], std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(f)), {}); const uint32_t sgs = atoi(argv[2]); std::vector<uint32_t> spec; for (int i = 3; i < argc; i++) spec.push_back(strtoul(argv[i], nullptr, 0));
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3; VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo = &ai; VkInstance inst; CK(vkCreateInstance(&ii, nullptr, &inst));
    uint32_t n = 1; VkPhysicalDevice pd; CK(vkEnumeratePhysicalDevices(inst, &n, &pd)); if (!n) { printf("no device\n"); return 2; } VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; v12.pNext = &v13; VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; v11.pNext = &v12;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &v11; vkGetPhysicalDeviceFeatures2(pd, &f2);
    float pr = 1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueCount = 1; qi.pQueuePriorities = &pr; VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.pNext = &f2; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi; VkDevice d; CK(vkCreateDevice(pd, &di, nullptr, &d));
    std::vector<VkDescriptorSetLayoutBinding> b(10); for (uint32_t i = 0; i < 10; i++) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = 10; dl.pBindings = b.data(); VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(d, &dl, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128}; VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &dsl; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pcr; VkPipelineLayout lay; CK(vkCreatePipelineLayout(d, &pl, nullptr, &lay));
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size(); si.pCode = (const uint32_t *) code.data(); VkShaderModule mod; CK(vkCreateShaderModule(d, &si, nullptr, &mod));
    std::vector<VkSpecializationMapEntry> me; for (uint32_t i = 0; i < spec.size(); i++) me.push_back({i, i * 4, 4}); VkSpecializationInfo sp{(uint32_t) me.size(), me.data(), spec.size() * 4, spec.data()};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; rs.requiredSubgroupSize = sgs;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rs, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &sp}; ci.layout = lay;
    const auto t0 = std::chrono::steady_clock::now(); VkPipeline p; const VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    printf("%s %d, %.0f ms, %s driver %u\n", r == VK_SUCCESS ? "OK" : "ERROR", r, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), pp.deviceName, pp.driverVersion); return r == VK_SUCCESS ? 0 : 3;
}
